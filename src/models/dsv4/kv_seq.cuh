// DSV4 engine: sequence state: snapshots, trim, export / import. Lines 12794-13338 of src/dsv4/dsv4.cu before the R5 split.
// Holds: seq_quiesce, snapshots, trim, SeqHdr (anonymous namespace), seq_save / seq_load / park / unpark, kv_take.
// A piece of engine.cu, included there inside namespace dsv4 after drafter.cuh; not a standalone header.
// [dsv4-srv-pesnap] / [dsv4-srv-stop]: sequence state moves outside a verify pass
// before moving the sequence: no pending / speculative step graph (as reset())
static void seq_quiesce(Engine* E) {
    E->cap_cancel.store(true, std::memory_order_release);
    cap_wait(E);
    E->cap_spec = false;
}
// after moving the sequence to E->pos: no draft block (it was for another position), captured graphs invalid, the
// peers' window rings rebuilt from the owner's window K/V (positions pos - ARING .. pos - 1; generation past pos
// overwrote them), every card idle again
static void seq_moved(Engine* E) {
    E->have_draft = false;
    E->nfwd++;
    E->sv_pass = -1;
    if (E->asplit) ring_sync(E);
    for (auto& c : E->cards) {
        DevGuard dg(c.dev);
        DCK(cudaStreamSynchronize(c.st));
    }
}
// [dsv4-rel2-p1] the window ring holds the last ARING positions written (at most pos + MAXR - 1, a verify pass's
// rows): a continuation at L needs its WIN positions before L there
static int kv_floor(Engine* E) { return g_kring ? E->pos + MAXR - (ARING - WIN) : 0; }
void snap_mark(Engine* E, int P) {
    E->snap_pos = -1;   // the old snapshot is replaced (or dropped when this one cannot be taken)
    E->snap_req = P >= 1 && P >= E->pos ? P : -1;
    for (int& g : E->snap_got) g = 0;
}
// [dsv4-rel2-p1] every window ring (main layers on their owners, drafter stages) to its snapshot ring or back
static void kv_snap(Engine* E, bool save) {
    auto cp = [&](Layer& W) {
        Card& c = E->cards[W.card];
        DevGuard dg(c.dev);
        DCK(cudaMemcpyAsync(save ? W.kvsnap : W.kvw, save ? W.kvw : W.kvsnap, (size_t)ARING * HD * 2,
                            cudaMemcpyDeviceToDevice, c.st));
    };
    for (int l = 0; l < NL; l++) cp(E->L[l]);
    if (E->dspark)
        for (int k = 0; k < 3; k++) cp(E->M[k]);
}
// end of the prefill that ran with a request: the state at snap_req is complete (tail rows copied in compressor())
static void snap_finish(Engine* E) {
    const int P = E->snap_req;
    E->snap_req = -1;
    bool ok = P <= E->pos && P >= E->cone_min && P >= kv_floor(E);
    const int srcs[4] = {2, 8, 14, 20};
    for (int si = 0; si < 4 && ok; si++)
        if (ratio_of(srcs[si]) == 2 && (P & 1)) ok = E->snap_got[si];
    E->snap_pos = ok ? P : -1;
    E->snap_cone = E->cone_min;
    if (g_seedtier) {   // [d14-200-seedtier] the prompt's histogram with the snapshot (it includes the prompt's last row)
        if (ok) E->st_hist_snap = E->st_hist;
        else E->st_hist_snap.clear();
    }
    if (ok && g_kring) kv_snap(E, true);   // [dsv4-rel2-p1] the rings at P (rows past P are rewritten before use)
}
int snap_pos(Engine* E) { return E->snap_pos; }
int engine_pos(Engine* E) { return E->pos; }
const std::vector<int>& engine_tokens(Engine* E) { return E->toks; }
int snap_restore(Engine* E) {
    const int P = E->snap_pos;
    if (P < 0 || P > E->pos || P > (int)E->toks.size()) return -1;
    seq_quiesce(E);
    seq_stats_flush(E);   // review dec4 L6
    const int srcs[4] = {2, 8, 14, 20};
    for (int si = 0; si < 4; si++) {
        if (ratio_of(srcs[si]) == 1) {
            E->tc[si] = P;
            continue;
        }
        E->tc[si] = P / 2;
        E->tail_n[si] = P & 1;
        if (P & 1) {
            Card& c = E->cards[E->L[srcs[si]].card];
            DevGuard dg(c.dev);
            DCK(cudaMemcpyAsync(c.tail_kv[si], c.snap_kv[si], HD * 4, cudaMemcpyDeviceToDevice, c.st));
            DCK(cudaMemcpyAsync(c.tail_sc[si], c.snap_sc[si], HD * 4, cudaMemcpyDeviceToDevice, c.st));
        }
    }
    E->toks.resize(P);
    E->pos = P;
    E->cone_min = E->snap_cone;
    E->xpend_until = 0;
    E->xcone_prev = false;   // [dsv4-xcall] (P is before any pending rows: the snapshot is taken at a complete state)
    if (g_kring) kv_snap(E, false);   // [dsv4-rel2-p1]
    E->mh_n = 0;   // the drafter's K/V below P was written by the prefill that took the snapshot
    // a fresh sequence's DSpark bookkeeping (as reset(): the same state a full re-prefill starts from)
    E->ds_plain = true;
    E->ds_probe = false;
    E->lk_hold = 0;
    E->ds_cnt = 0;
    E->ds_ms_spec = 0;
    E->ds_wms = E->ds_wtok = 0;
    E->ds_ms_plain = 0;
    if (g_seedtier) E->st_hist = E->st_hist_snap;   // [d14-200-seedtier] a reused prefix seeds from its histogram
    seq_moved(E);
    return P;
}
// [dsv4-srv-stop] keep the first L positions (L <= pos) after the reply ended inside a pass (stop string): exact when
// the state at L can be rebuilt: L >= cone_min (the window K/V there is valid), and for an odd L the ratio-2 tail row
// of position L - 1 is at hand (the last verify pass's saved rows, or the snapshot); else 0 and nothing changes
int trim(Engine* E, int L) {
    if (L == E->pos) return 1;
    if (L < 1 || L > E->pos || L < E->cone_min) return 0;
    if (L != E->snap_pos && L < kv_floor(E)) return 0;   // [dsv4-rel2-p1] ring: its window rows were overwritten
    // review dsv4_rel2 M1: the ring keeps rows up to the old pos + MAXR - 1 after the move: a later move back is bounded by
    // this floor, not by the new pos
    const int kfl = kv_floor(E);
    if (L == E->snap_pos) return snap_restore(E) == L;
    seq_quiesce(E);   // review dec4 M1: no capture running while the pass's rows are checked / used
    if (L & 1) {
        if (!E->dspark || E->sv_pass != E->pos) return 0;
        const int srcs[4] = {2, 8, 14, 20};
        for (int si = 0; si < 4; si++) {
            if (ratio_of(srcs[si]) != 2) continue;
            const int row = L - 1 - E->sv_pb[si];
            if (row < 0 || row >= E->sv_pm[si]) return 0;
        }
        for (int si = 0; si < 4; si++) E->sv_base[si] = E->sv_pb[si], E->sv_m[si] = E->sv_pm[si];
    } else {   // no tail row needed (rollback() only reads the saved rows for an odd L)
        for (int& m : E->sv_m) m = 0;
    }
    E->sv_pass = -1;
    rollback(E, L);
    if (E->snap_pos > L) E->snap_pos = -1;
    // drafter main-hidden rows still pending (a one-row step's) below L: into its window first
    if (E->mh_n > 0) {
        E->mh_n = std::max(0, std::min(E->mh_n, L - E->mh_pos0));
        if (E->mh_n) draft_window(E);
    }
    E->mh_n = 0;
    E->cone_min = std::max(E->cone_min, kfl);   // review dsv4_rel2 M1
    seq_moved(E);
    return 1;
}

// [dsv4-rel1-arch] whole-sequence export / import (several conversations through a host archive): everything a
// continuation reads, by absolute position: the src rows [0, tc), the window K/V rows [lo, pos) of every layer and
// DSpark stage in two ranges (review rel1 M1): [pos - ARING, pos) (the window and the peers' rings) and the snapshot's
// [snap_pos - ARING, snap_pos) below it, the ratio-2
// tail and snapshot rows, the drafter's pending main-hidden rows and the scalars. Rows below lo stay whatever the
// cards hold (never read by a continuation at >= lo + ARING: cone_min says so). Load = the same bytes back + seq_moved
// (the path trim / snap_restore take): exact by construction.
namespace {
struct SeqHdr {
    uint32_t magic = 0x31515344u, ver = 5;   // 2: [dsv4-rel2-p1] kring; 3: [dsv4-rel4-p2] park; 4: [dsv4-xcall] xpend; 5: no ds_lam ([dead-flags])
    int pos = 0, lo = 0, slo = 0, shi = 0, cone_min = 0, snap_pos = -1, snap_cone = 0, mh_pos0 = 0, mh_n = 0, ntok = 0, maxctx = 0, dspark = 0;
    int tc[4] = {}, tail_n[4] = {};
    int ds_plain = 0, ds_probe = 0, ds_cnt = 0, lk_hold = 0;
    double ds_ms_spec = 0, ds_ms_plain = 0, ds_wms = 0, ds_wtok = 0;
    int kring = 0;   // [dsv4-rel2-p1] window K/V as rings: the whole ring + the snapshot ring instead of row ranges
    int parked = 0;  // [dsv4-rel4-p2] 1 = seq_park's blob: the src rows stay with the engine (not in the blob)
    int xpend = 0;   // [dsv4-xcall] the last chunk skipped layers 21-39 (Engine::xcone_prev)
    int xpend_until = 0;   // [dsv4-xcall] review M1
};
struct SeqPiece {   // one device range of the blob
    int card;
    void* dev;
    size_t bytes;
};
// the device ranges of the state at h (same order for save and load); src pieces once (their owner card)
void seq_pieces(Engine* E, const SeqHdr& h, std::vector<SeqPiece>& v) {
    const int srcs[4] = {2, 8, 14, 20};
    if (h.kring) {   // [dsv4-rel2-p1] the ring (positions pos - ARING .. pos - 1), the snapshot ring when one is held
        for (int r = 0; r < (h.snap_pos >= 0 ? 2 : 1); r++) {
            for (int l = 0; l < NL; l++)
                v.push_back({E->L[l].card, r ? E->L[l].kvsnap : E->L[l].kvw, (size_t)ARING * HD * 2});
            if (h.dspark)
                for (int k = 0; k < 3; k++)
                    v.push_back({(int)E->cards.size() - 1, r ? E->M[k].kvsnap : E->M[k].kvw, (size_t)ARING * HD * 2});
        }
    }
    for (int r = 0; r < 2 && !h.kring; r++) {   // window rows: [lo, pos), then the snapshot's [slo, shi) (empty: shi <= slo)
        const int a = r ? h.slo : h.lo, n = r ? h.shi - h.slo : h.pos - h.lo;
        if (n <= 0) continue;
        for (int l = 0; l < NL; l++)
            v.push_back({E->L[l].card, E->L[l].kvw + (size_t)a * HD, (size_t)n * HD * 2});
        if (h.dspark)
            for (int k = 0; k < 3; k++)
                v.push_back({(int)E->cards.size() - 1, E->M[k].kvw + (size_t)a * HD, (size_t)n * HD * 2});
    }
    for (int si = 0; si < 4; si++) {
        const int k = E->L[srcs[si]].card;
        Card& c = E->cards[k];
        if (h.tc[si] > 0 && !h.parked) {
            v.push_back({k, c.src[si].ckv, (size_t)h.tc[si] * kv_row_b()});
            v.push_back({k, c.src[si].ik, (size_t)h.tc[si] * ik_row_b()});
        }
        v.push_back({k, c.tail_kv[si], (size_t)HD * 4});
        v.push_back({k, c.tail_sc[si], (size_t)HD * 4});
        v.push_back({k, c.snap_kv[si], (size_t)HD * 4});
        v.push_back({k, c.snap_sc[si], (size_t)HD * 4});
    }
    if (h.dspark && h.mh_n > 0) v.push_back({(int)E->cards.size() - 1, E->cards.back().d_mh, (size_t)h.mh_n * 3 * D * 4});
}
void seq_ranges(Engine* E, SeqHdr& h) {
    h.lo = std::max(0, E->pos - ARING);
    h.slo = h.shi = 0;
    if (E->snap_pos >= 0 && E->snap_pos <= E->pos) {
        h.slo = std::max(0, E->snap_pos - ARING);
        h.shi = std::min(E->snap_pos, h.lo);
    }
}
void seq_sync_all(Engine* E) {
    for (auto& c : E->cards) {
        DevGuard dg(c.dev);
        DCK(cudaDeviceSynchronize());
    }
}
}  // namespace

size_t seq_bytes(Engine* E, bool park) {
    if (E->pos <= 0) return 0;
    SeqHdr h;
    h.parked = park;
    h.pos = E->pos;
    h.snap_pos = E->snap_pos;
    seq_ranges(E, h);
    h.dspark = E->dspark;
    h.kring = g_kring;
    h.mh_n = E->mh_n;
    for (int i = 0; i < 4; i++) h.tc[i] = E->tc[i];
    std::vector<SeqPiece> v;
    seq_pieces(E, h, v);
    size_t b = sizeof(SeqHdr) + E->toks.size() * 4;
    for (auto& p : v) b += p.bytes;
    if (g_seedtier) b += seedtier::blob_bytes(NL, NE);   // [d14-200-seedtier] the histograms' trailer
    return b;
}
static size_t seq_save_i(Engine* E, std::vector<uint8_t>& out, bool park);
size_t seq_save(Engine* E, std::vector<uint8_t>& out) { return seq_save_i(E, out, false); }
static size_t seq_save_i(Engine* E, std::vector<uint8_t>& out, bool park) {
    out.clear();
    if (E->pos <= 0 || E->snap_req >= 0 || (int)E->toks.size() != E->pos) return 0;
    seq_quiesce(E);
    seq_stats_flush(E);
    seq_sync_all(E);
    SeqHdr h;
    h.parked = park;
    h.pos = E->pos;
    seq_ranges(E, h);
    h.cone_min = E->cone_min;
    h.snap_pos = E->snap_pos;
    h.snap_cone = E->snap_cone;
    h.mh_pos0 = E->mh_pos0;
    h.mh_n = E->mh_n;
    h.ntok = (int)E->toks.size();
    h.maxctx = E->o.maxctx;
    h.dspark = E->dspark;
    h.kring = g_kring;
    for (int i = 0; i < 4; i++) h.tc[i] = E->tc[i], h.tail_n[i] = E->tail_n[i];
    h.ds_plain = E->ds_plain;
    h.ds_probe = E->ds_probe;
    h.ds_cnt = E->ds_cnt;
    h.lk_hold = E->lk_hold;
    h.ds_ms_spec = E->ds_ms_spec;
    h.ds_ms_plain = E->ds_ms_plain;
    h.ds_wms = E->ds_wms;
    h.ds_wtok = E->ds_wtok;
    h.xpend = E->xcone_prev;   // [dsv4-xcall]
    h.xpend_until = E->xpend_until;
    std::vector<SeqPiece> v;
    seq_pieces(E, h, v);
    size_t b = sizeof(SeqHdr) + (size_t)h.ntok * 4;
    for (auto& p : v) b += p.bytes;
    const size_t stb = g_seedtier ? seedtier::blob_bytes(NL, NE) : 0;   // [d14-200-seedtier] trailer
    out.resize(b + stb);
    if (stb)   // (review N2: the snapshot's histogram only while there is a snapshot)
        seedtier::blob_write(out.data() + b, NL, NE, E->st_hist, E->snap_pos >= 0 ? E->st_hist_snap : std::vector<int>());
    uint8_t* o = out.data();
    memcpy(o, &h, sizeof h);
    o += sizeof h;
    memcpy(o, E->toks.data(), (size_t)h.ntok * 4);
    o += (size_t)h.ntok * 4;
    for (auto& p : v) {
        DevGuard dg(E->cards[p.card].dev);
        DCK(cudaMemcpy(o, p.dev, p.bytes, cudaMemcpyDeviceToHost));
        o += p.bytes;
    }
    return b + stb;
}
// [dsv4-rel4-p2] the parked id's rows become the active sequence's run: in place when its base leaves room to grow to
// the sequence capacity, else moved on the device (every card) to a picked base, or from the host copy (owner card, then
// the peers as seq_load); parked runs in the way leave VRAM first. false = dropped (no rows anywhere)
// 1 = taken, 0 = dropped (no rows anywhere), -4 = no VRAM to map its rows now (nothing moved: the parked rows stay)
static int kv_take(Engine* E, int rid) {
    auto it = E->kvres.find(rid);
    if (it == E->kvres.end() || it->second.dead) return 0;
    Engine::KvRes& r = it->second;
    bool inpl = false, moved = false;
    if (E->lz) {   // every destination's pages + the rope of its positions mapped first, in one growth (review rel7 L3,
        int top[4] = {-1, -1, -1, -1};   // kb re-review M1': a later source's failure after an earlier one moved)
        for (int si = 0; si < 4; si++)
            if (!(r.np[si] > 0 && r.base[si] + E->kvcap[si] <= E->kvP[si]))
                top[si] = kv_pick(E, si, rid) + std::max((r.tc[si] + KVPG - 1) / KVPG, 1);
        if (!lz_ensure(E, top, r.tc[3])) return -4;
    }
    for (int si = 0; si < 4; si++) {
        const int np = (r.tc[si] + KVPG - 1) / KVPG;
        if (r.np[si] > 0 && r.base[si] + E->kvcap[si] <= E->kvP[si]) {   // in place
            E->ab[si] = r.base[si];
            for (int p = r.base[si]; p < r.base[si] + r.np[si]; p++) E->kvown[si][p] = -1;
            E->ares[si] = r.np[si];
            inpl = true;
            continue;
        }
        const int b = kv_pick(E, si, rid);
        if (E->lz) {   // [dsv4-ctx-lazy] the destination pages mapped first
            int top[4] = {-1, -1, -1, -1};
            top[si] = b + std::max(np, 1);
            // (mapped above already; only when an eviction moved this pick: sources 0..si-1 are taken by then, so a
            // failure drops the entry as before instead of keeping half-taken rows: kb re-review 2 M1'')
            if (!lz_ensure(E, top, -1)) return si > 0 ? 0 : -4;
        }
        for (int p = b; p < b + std::max(np, 1); p++)   // others in the way move away or leave VRAM (own pages stay)
            if (E->kvown[si][p] > 0 && E->kvown[si][p] != rid) kv_move_out(E, E->kvown[si][p], si, b, b + std::max(np, 1));
        if (r.np[si] > 0) {   // device move, every card; dst below src: forward chunks of at most the distance
            const size_t d = (size_t)(r.base[si] - b) * KVPG;
            for (auto& c : E->cards) {
                DevGuard dg(c.dev);
                for (size_t i = 0; i < (size_t)r.tc[si]; i += d) {
                    const size_t m = std::min(d, (size_t)r.tc[si] - i);
                    DCK(cudaMemcpyAsync(kv_rowp(c.src[si].pck, (size_t)b * KVPG + i), kv_rowp(c.src[si].pck, (size_t)r.base[si] * KVPG + i),
                                        m * kv_row_b(), cudaMemcpyDeviceToDevice, c.st));
                    DCK(cudaMemcpyAsync(ik_rowp(c.src[si].pik, (size_t)b * KVPG + i),
                                        ik_rowp(c.src[si].pik, (size_t)r.base[si] * KVPG + i), m * ik_row_b(),
                                        cudaMemcpyDeviceToDevice, c.st));
                }
            }
            for (int p = r.base[si]; p < r.base[si] + r.np[si]; p++)
                if (E->kvown[si][p] == rid) E->kvown[si][p] = 0;
            moved = true;
        }
        for (int p = b; p < b + std::max(np, 1); p++) E->kvown[si][p] = -1;
        E->ab[si] = b;
        E->ares[si] = std::max(np, 1);
        r.np[si] = 0;
    }
    kv_bind(E);
    E->nfwd++;
    if (moved) E->kv_n[1]++;
    else if (inpl) E->kv_n[0]++;
    for (int si = 0; si < 4 && E->lz; si++)   // [dsv4-ctx-lazy]
        if (E->ab[si] + E->ares[si] > E->kvB[si]) E->lz_t_long = clk::now();
    kv_dev_sync(E);   // review rel4 H1: the device moves done before the host rows are written (sync copies, other streams)
    if (!r.host.empty()) {   // [dsv4-rel5-p3] from host: every card's copy straight from the (pinned) buffer, all links at once
        const auto t0 = std::chrono::steady_clock::now();
        const uint8_t* s = r.host.p;
        for (int si = 0; si < 4; si++) {
            if (r.tc[si] <= 0) continue;
            const size_t bk = (size_t)r.tc[si] * kv_row_b(), bi = (size_t)r.tc[si] * ik_row_b();
            if (r.host.pin) {
                for (auto& c : E->cards) {
                    DevGuard dg(c.dev);
                    DCK(cudaMemcpyAsync(c.src[si].ckv, s, bk, cudaMemcpyHostToDevice, c.st));
                    DCK(cudaMemcpyAsync(c.src[si].ik, s + bk, bi, cudaMemcpyHostToDevice, c.st));
                }
            } else {   // review rel5 L3: pageable (pinning failed / off-switch): the owner once, then the peers (as before)
                Card& c = E->cards[E->L[KV_SRCS[si]].card];
                {
                    DevGuard dg(c.dev);
                    DCK(cudaMemcpy(c.src[si].ckv, s, bk, cudaMemcpyHostToDevice));
                    DCK(cudaMemcpy(c.src[si].ik, s + bk, bi, cudaMemcpyHostToDevice));
                }
                for (auto& o2 : E->cards) {
                    if (&o2 == &c) continue;
                    DCK(cudaMemcpyPeer(o2.src[si].ckv, o2.dev, c.src[si].ckv, c.dev, bk));
                    DCK(cudaMemcpyPeer(o2.src[si].ik, o2.dev, c.src[si].ik, c.dev, bi));
                }
            }
            s += bk + bi;
        }
        kv_dev_sync(E);   // the rows are in place before any other stream reads them; the buffer may go back to the cache
        if (g_kvh_log)
            logf_("K/V pool: restored %.1f MB from host (%s) to %d cards in %.2f ms\n", r.host.n / 1e6,
                  r.host.pin ? "pinned" : "pageable", (int)E->cards.size(),
                  std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        E->kv_host -= r.host.size();
        E->kv_n[2]++;
    }
    kvh_put(E, r.host);   // review rel5 L1 (a no-op without a buffer)
    E->kvres.erase(it);
    return 1;
}
static int seq_load_i(Engine* E, const std::vector<uint8_t>& in, int rid);
int seq_load(Engine* E, const std::vector<uint8_t>& in) { return seq_load_i(E, in, 0); }
int seq_park(Engine* E, std::vector<uint8_t>& out) {
    if (seq_save_i(E, out, true) == 0) return 0;
    const int rid = ++E->kv_rid;
    Engine::KvRes& r = E->kvres[rid];
    for (int si = 0; si < 4; si++) {   // the active run (its used pages) changes owner; the rest is free again
        r.base[si] = E->ab[si];
        r.tc[si] = E->tc[si];
        r.np[si] = std::min(E->ares[si], (E->tc[si] + KVPG - 1) / KVPG);
        for (int p = E->ab[si]; p < E->ab[si] + E->ares[si]; p++)
            if (E->kvown[si][p] == -1) E->kvown[si][p] = p < E->ab[si] + r.np[si] ? rid : 0;
        E->ares[si] = 0;
    }
    reset(E);
    return rid;
}
int seq_unpark(Engine* E, const std::vector<uint8_t>& in, int id) {
    if (id <= 0) return -1;
    const int r = seq_load_i(E, in, id);
    if (r < 0 && r != -4) seq_res_free(E, id);   // (-4: no VRAM now, the parked rows stay: kb re-review M1')
    return r;
}
void seq_res_free(Engine* E, int id) {
    auto it = E->kvres.find(id);
    if (it == E->kvres.end()) return;
    for (int si = 0; si < 4; si++)
        for (int p = it->second.base[si]; p < it->second.base[si] + it->second.np[si]; p++)
            if (E->kvown[si][p] == id) E->kvown[si][p] = 0;
    E->kv_host -= it->second.host.size();
    kvh_put(E, it->second.host);   // [dsv4-rel5-p3]
    E->kvres.erase(it);
}
bool seq_res_alive(Engine* E, int id) {
    auto it = E->kvres.find(id);
    return it != E->kvres.end() && !it->second.dead;
}
void seq_res_floor(Engine* E, double gib) { E->kv_floor_gib = gib; }
size_t seq_res_host(Engine* E, int id) {
    auto it = E->kvres.find(id);
    return it == E->kvres.end() ? 0 : it->second.host.size();
}
// [dsv4-rel5-p3] the host buffers: pinned MB held (in use + cache), cache MB, counters reused / new pinned / new pageable
void seq_res_hostinfo(Engine* E, double* pinned_mb, double* cache_mb, long cnt[3]) {
    if (pinned_mb) *pinned_mb = E->kv_pinned / 1e6;
    if (cache_mb) *cache_mb = E->kvfree_b / 1e6;
    if (cnt)
        for (int i = 0; i < 3; i++) cnt[i] = E->kvh_n[i];
}
void seq_res_trim(Engine* E) { kvh_trim(E, 0); }
void seq_res_info(Engine* E, int* nvram, double* vram_mb, double* host_mb, long cnt[5]) {
    int n = 0;
    double vb = 0;
    for (auto& [id, r] : E->kvres) {
        bool in = false;
        for (int si = 0; si < 4; si++) {
            in |= r.np[si] > 0;
            vb += (double)r.np[si] * KVPG * (kv_row_b() + ik_row_b());
        }
        n += in;
    }
    if (nvram) *nvram = n;
    if (vram_mb) *vram_mb = vb / 1e6;
    if (host_mb) *host_mb = E->kv_host / 1e6;
    if (cnt)
        for (int i = 0; i < 5; i++) cnt[i] = E->kv_n[i];
}
static int seq_load_i(Engine* E, const std::vector<uint8_t>& in, int rid) {
    SeqHdr h;
    if (in.size() < sizeof h) return -1;
    memcpy(&h, in.data(), sizeof h);
    if (h.magic != SeqHdr().magic || h.ver != SeqHdr().ver || h.maxctx != E->o.maxctx || h.dspark != (int)E->dspark || h.kring != (int)g_kring ||
        h.pos <= 0 || h.pos > E->o.maxctx || h.ntok != h.pos || h.lo < 0 || h.lo > h.pos || h.slo < 0 || h.shi > h.lo ||
        h.mh_n < 0 || h.mh_n > WIN || h.snap_pos > h.pos)
        return -1;
    for (int si = 0; si < 4; si++)   // review rel1 L: the header's row counts within this engine's buffers
        if (h.tc[si] < 0 || h.tc[si] > (si == 3 ? E->o.maxctx : E->o.maxctx / 2 + 1)) return -1;
    std::vector<SeqPiece> v;
    seq_pieces(E, h, v);
    size_t b = sizeof h + (size_t)h.ntok * 4;
    for (auto& p : v) b += p.bytes;
    // [d14-200-seedtier] with the seed tier on, a blob may carry the histograms' trailer
    const bool sttr = g_seedtier && in.size() == b + seedtier::blob_bytes(NL, NE);
    if ((b != in.size() && !sttr) || h.parked != (rid > 0)) return -1;
    if (rid > 0) {   // [dsv4-rel4-p2] the parked rows: the same counts as the blob's
        auto it = E->kvres.find(rid);
        if (it == E->kvres.end() || it->second.dead) return -1;
        for (int si = 0; si < 4; si++)
            if (it->second.tc[si] != h.tc[si]) return -1;
    }
    reset(E);   // quiesce, counters (the bookkeeping is overwritten below)
    if (rid > 0) {   // review rel7 M3 (a dead entry was refused above)
        const int kt = kv_take(E, rid);
        if (kt <= 0) return kt < 0 ? -4 : -1;   // [kb-dsv4-ctxgrow] -4: the parked rows stay for a later try
    }
    else {
        try {
            kv_reserve_rows(E, h.tc);   // [dsv4-rel4-p2] pages for the rows (the views move to the new base)
        } catch (const CtxNoRoom& ex) {   // [kb-dsv4-ctxgrow] no VRAM for its rows now: a failed restore (the caller re-prefills or fails)
            logf_("WARNING archive: a conversation of %d positions not restored now: %s\n", h.pos, ex.what());
            return -4;   // (review kb M3: the blob is fine; the caller keeps its archive entry)
        }
    }
    v.clear();
    seq_pieces(E, h, v);
    seq_sync_all(E);
    const uint8_t* s = in.data() + sizeof h;
    E->toks.assign((const int*)s, (const int*)s + h.ntok);
    s += (size_t)h.ntok * 4;
    const int srcs[4] = {2, 8, 14, 20};
    for (auto& p : v) {
        DevGuard dg(E->cards[p.card].dev);
        DCK(cudaMemcpy(p.dev, s, p.bytes, cudaMemcpyHostToDevice));
        s += p.bytes;
    }
    // the src rows on every other card (each card attends with the split; without it the later consumers): the same
    // rows the compressor broadcast, copied from the owner
    for (int si = 0; si < 4; si++) {
        if (h.tc[si] <= 0 || h.parked) continue;   // (parked rows: placed by kv_take)
        Card& c = E->cards[E->L[srcs[si]].card];
        for (auto& o2 : E->cards) {
            if (&o2 == &c) continue;
            DCK(cudaMemcpyPeer(o2.src[si].ckv, o2.dev, c.src[si].ckv, c.dev, (size_t)h.tc[si] * kv_row_b()));
            DCK(cudaMemcpyPeer(o2.src[si].ik, o2.dev, c.src[si].ik, c.dev, (size_t)h.tc[si] * ik_row_b()));
        }
    }
    seq_sync_all(E);   // review rel1 H1: cudaMemcpyPeer runs on the legacy stream, the engine's streams do not wait on it
    E->pos = h.pos;
    for (int i = 0; i < 4; i++) E->tc[i] = h.tc[i], E->tail_n[i] = h.tail_n[i];
    // a continuation below pos would read window rows not restored (only the snapshot's rows below lo are): moves back
    // go through the snapshot only
    E->cone_min = h.lo > 0 ? h.pos : h.cone_min;
    E->snap_pos = h.snap_pos;
    E->snap_cone = h.snap_pos >= 0 && h.slo > 0 ? std::max(h.snap_cone, h.snap_pos) : h.snap_cone;
    E->mh_pos0 = h.mh_pos0;
    E->mh_n = h.mh_n;
    E->ds_plain = h.ds_plain;
    E->ds_probe = h.ds_probe;
    E->ds_cnt = h.ds_cnt;
    E->lk_hold = h.lk_hold;
    E->ds_ms_spec = h.ds_ms_spec;
    E->ds_ms_plain = h.ds_ms_plain;
    E->ds_wms = h.ds_wms;
    E->ds_wtok = h.ds_wtok;
    E->xcone_prev = h.xpend != 0;   // [dsv4-xcall]
    E->xpend_until = h.xpend_until;
    if (sttr && !seedtier::blob_read(in.data() + b, in.size() - b, NL, NE, E->st_hist, E->st_hist_snap)) {
        E->st_hist.clear();   // (not a trailer of this shape: no histogram)
        E->st_hist_snap.clear();
    }
    seq_moved(E);
    return E->pos;
}

