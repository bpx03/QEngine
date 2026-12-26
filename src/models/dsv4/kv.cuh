// DSV4 engine: compressed K/V pool. Lines 5948-6691 of src/dsv4/dsv4.cu before the R5 split.
// Holds: K/V pool binding, host K/V buffers (kvh_*), eviction, lazy context growth (lz_*), kv_reserve, reset.
// A piece of engine.cu, included there inside namespace dsv4 after tier.cuh; not a standalone header.
// ---------------------------------------------------------------- [dsv4-rel4-p2] compressed K/V pool
static const int KV_SRCS[4] = {2, 8, 14, 20};
static void seq_quiesce(Engine* E);
// the active sequence's views at its base pages (every card: the same page ids)
static void kv_bind(Engine* E) {
    for (auto& c : E->cards)
        for (int si = 0; si < 4; si++) {
            c.src[si].ckv = kv_rowp(c.src[si].pck, (size_t)E->ab[si] * KVPG);
            c.src[si].ik = ik_rowp(c.src[si].pik, (size_t)E->ab[si] * KVPG);
        }
}
// a base page for a sequence of source si that may grow to kvcap pages: the window [b, b + kvcap) with the fewest pages
// of other parked sequences (lowest b on a tie; self = a parked id whose own pages do not count)
static int kv_pick(Engine* E, int si, int self) {
    const std::vector<int>& own = E->kvown[si];
    const int P = E->kvP[si], W = E->kvcap[si];
    int best = 0, bc = INT32_MAX, cnt = 0;
    for (int p = 0; p < W; p++) cnt += own[p] > 0 && own[p] != self;
    for (int b = 0;; b++) {
        if (cnt < bc) bc = cnt, best = b;
        if (b + W >= P || bc == 0) break;
        cnt += (own[b + W] > 0 && own[b + W] != self) - (own[b] > 0 && own[b] != self);
    }
    return best;
}
static void kv_dev_sync(Engine* E) {
    for (auto& c : E->cards) {
        DevGuard dg(c.dev);
        DCK(cudaDeviceSynchronize());
    }
}
// [dsv4-rel5-p3] host buffers for evicted K/V. A buffer is pinned (anonymous mapping + cudaHostRegister from 32 MiB, the
// R24 path; cudaHostAlloc below; malloc when neither works), so evictions and restores run as async copies on every
// card's link at once. A freed buffer stays in a cache for the next eviction (no allocation per eviction) while the
// cache holds at most min(DSV4_KVH_CACHE_MIB, default 4096, half of MemAvailable above the archive floor); the cache
// goes first under memory pressure (seq_res_trim, and before an eviction that would cross the floor)
static const bool g_kvh_log = getenv("DSV4_KVH_LOG") && atoi(getenv("DSV4_KVH_LOG")) != 0;   // timing lines per copy
static size_t kvh_keep_cap(Engine* E) {
    static const double cap_mib = getenv("DSV4_KVH_CACHE_MIB") ? atof(getenv("DSV4_KVH_CACHE_MIB")) : 4096.0;
    const double av = mem_avail_gib();
    if (av < 0) return 0;
    const double room = (av - E->kv_floor_gib) / 2;
    return room <= 0 ? 0 : (size_t)(std::min(cap_mib / 1024.0, room) * 1073741824.0);
}
static void kvh_release(Engine* E, Engine::HostKv& h) {
    if (!h.p) return;
    if (h.pin) {
        host_free(h.p);
        E->kv_pinned -= h.cap;
    } else {
        free(h.p);
    }
    h = Engine::HostKv();
}
static void kvh_trim(Engine* E, size_t keep) {   // the largest cached buffers go first
    while (E->kvfree_b > keep && !E->kvfree.empty()) {
        auto it = std::prev(E->kvfree.end());
        E->kvfree_b -= it->second.cap;
        kvh_release(E, it->second);
        E->kvfree.erase(it);
    }
}
static void kvh_put(Engine* E, Engine::HostKv& h) {
    if (!h.p) return;
    const size_t keep = kvh_keep_cap(E);
    if (h.pin && E->kvfree_b + h.cap <= keep) {
        h.n = 0;
        E->kvfree_b += h.cap;
        E->kvfree.emplace(h.cap, h);
        h = Engine::HostKv();
    } else {
        kvh_release(E, h);
    }
    kvh_trim(E, keep);
}
// a buffer of b bytes: the smallest cached one that fits (at most 1.5 b + 64 MiB, so a small copy does not hold a big
// buffer), else a new one. false: no host memory
static bool kvh_reuse(Engine* E, Engine::HostKv& h, size_t b) {
    auto it = E->kvfree.lower_bound(b);
    if (it == E->kvfree.end() || it->first > b + b / 2 + (64u << 20)) return false;
    h = it->second;
    E->kvfree_b -= h.cap;
    E->kvfree.erase(it);
    h.n = b;
    E->kvh_n[0]++;
    return true;
}
static bool kvh_get(Engine* E, Engine::HostKv& h, size_t b) {
    if (kvh_reuse(E, h, b)) return true;
    const size_t cap = (b + (2u << 20) - 1) / (2u << 20) * (2u << 20);
    static const bool off = getenv("DSV4_KVH_PINNED") && atoi(getenv("DSV4_KVH_PINNED")) == 0;   // off-switch: pageable
    uint8_t* p = nullptr;
    bool pin = !off;
    if (pin && (g_thp || g_hreg) && cap >= (32u << 20)) p = host_alloc_thp(cap, false);   // review rel5 H1 (host_free)
    if (pin && !p && cudaHostAlloc((void**)&p, cap, cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        p = nullptr;
    }
    if (!p) {
        pin = false;
        p = (uint8_t*)malloc(cap);
        if (!p) return false;
    }
    h.p = p;
    h.n = b;
    h.cap = cap;
    h.pin = pin;
    if (pin) E->kv_pinned += cap;
    E->kvh_n[pin ? 1 : 2]++;
    return true;
}
// a parked sequence leaves VRAM: its rows (owner card) into host RAM when MemAvailable keeps 12 GiB after the copy, else
// dropped (its unpark then fails: the caller re-prefills)
static void kv_evict(Engine* E, int rid) {
    auto it = E->kvres.find(rid);
    if (it == E->kvres.end()) return;
    Engine::KvRes& r = it->second;
    size_t b = 0;
    for (int si = 0; si < 4; si++) b += (size_t)r.tc[si] * (kv_row_b() + ik_row_b());
    const auto t0 = std::chrono::steady_clock::now();
    // review rel5 L4: a fitting cached buffer costs no new memory (no floor check); else the cache goes first when the
    // new buffer would cross the floor
    bool keep = !r.dead && b > 0 && kvh_reuse(E, r.host, b);   // review rel5 L1: nothing to keep for b == 0
    if (!keep && !r.dead && b > 0) {
        double av = mem_avail_gib();
        if (av >= 0 && av - b / 1073741824.0 < E->kv_floor_gib && E->kvfree_b) {   // [dsv4-rel5-p3] the cache goes first
            kvh_trim(E, 0);
            av = mem_avail_gib();
        }
        keep = av >= 0 && av - b / 1073741824.0 >= E->kv_floor_gib && kvh_get(E, r.host, b);   // review rel4 M1
    }
    if (keep) {
        const double t_alloc = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        kv_dev_sync(E);
        const auto t1 = std::chrono::steady_clock::now();
        uint8_t* o = r.host.p;
        for (int si = 0; si < 4; si++) {   // [dsv4-rel5-p3] async on the owner cards' streams (pinned: in parallel)
            if (r.tc[si] <= 0) continue;
            Card& c = E->cards[E->L[KV_SRCS[si]].card];
            DevGuard dg(c.dev);
            DCK(cudaMemcpyAsync(o, kv_rowp(c.src[si].pck, (size_t)r.base[si] * KVPG), (size_t)r.tc[si] * kv_row_b(),
                                cudaMemcpyDeviceToHost, c.st));
            o += (size_t)r.tc[si] * kv_row_b();
            DCK(cudaMemcpyAsync(o, ik_rowp(c.src[si].pik, (size_t)r.base[si] * KVPG), (size_t)r.tc[si] * ik_row_b(),
                                cudaMemcpyDeviceToHost, c.st));
            o += (size_t)r.tc[si] * ik_row_b();
        }
        kv_dev_sync(E);   // the pages are free for others after this
        if (g_kvh_log)
            logf_("K/V pool: evicted %.1f MB to host (%s) in %.2f ms (+ %.2f ms buffer)\n", b / 1e6,
                  r.host.pin ? "pinned" : "pageable",
                  std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count(), t_alloc);
        E->kv_host += r.host.size();
        E->kv_n[3]++;
    } else {
        kvh_release(E, r.host);
        r.dead = true;
        E->kv_n[4]++;
    }
    for (int si = 0; si < 4; si++) {
        for (int p = r.base[si]; p < r.base[si] + r.np[si]; p++)
            if (E->kvown[si][p] == rid) E->kvown[si][p] = 0;
        r.np[si] = 0;
    }
}
// a parked run of source si out of the pages [lo, hi): moved on the device (every card) to the highest free run of its
// length outside them, else the whole parked sequence leaves VRAM (kv_evict)
static void kv_move_out(Engine* E, int rid, int si, int lo, int hi) {
    auto it = E->kvres.find(rid);   // review rel4 L1
    if (it == E->kvres.end()) return;
    Engine::KvRes& r = it->second;
    const int n = r.np[si];
    std::vector<int>& own = E->kvown[si];
    int to = -1;
    for (int e = E->lz ? E->kvM[si] : E->kvP[si], run = 0; e-- > 0;) {   // scan down: run = free pages from e up ([dsv4-ctx-lazy]: mapped ones)
        run = own[e] == 0 && (e >= hi || e < lo) ? run + 1 : 0;
        if (run >= n) { to = e; break; }
    }
    if (to < 0 || n <= 0) {
        kv_evict(E, rid);
        return;
    }
    for (auto& c : E->cards) {
        DevGuard dg(c.dev);
        DCK(cudaMemcpyAsync(kv_rowp(c.src[si].pck, (size_t)to * KVPG), kv_rowp(c.src[si].pck, (size_t)r.base[si] * KVPG),
                            (size_t)r.tc[si] * kv_row_b(), cudaMemcpyDeviceToDevice, c.st));
        DCK(cudaMemcpyAsync(ik_rowp(c.src[si].pik, (size_t)to * KVPG), ik_rowp(c.src[si].pik, (size_t)r.base[si] * KVPG),
                            (size_t)r.tc[si] * ik_row_b(), cudaMemcpyDeviceToDevice, c.st));
    }
    kv_dev_sync(E);   // review rel4 H1 / H2: later writes to the vacated pages (other streams, X1, sync copies) after it
    for (int p = r.base[si]; p < r.base[si] + n; p++)
        if (own[p] == rid) own[p] = 0;
    for (int p = to; p < to + n; p++) own[p] = rid;
    r.base[si] = to;
    E->kv_n[1]++;
}
// ---- [dsv4-ctx-lazy] growth and give-back of the lazily mapped context buffers
// [dsv4-vram-headroom] the free VRAM per card the VRAM guard keeps (memory_guard.cuh vram_guard)
static size_t vram_floor() {
    static const char* fv = getenv("DSV4_VRAM_FLOOR_MB");   // free VRAM per card the guard keeps (MB, 128; 0 = off)
    static const size_t flo = (size_t)(std::max(0.0, fv && *fv ? atof(fv) : 128.0) * 1048576.0);
    return flo;
}
static const double E_lz_hold = getenv("DSV4_CTX_HOLD_S") ? atof(getenv("DSV4_CTX_HOLD_S")) : 30.0;
static size_t lz_pgb(int j) { return j < 4 ? kv_page_b() : ik_page_b(); }
// chunks of zone l on card c that can be lent now (inside its evicted tail slots), counted from the region end
static int lz_avail(Engine* E, const Card& c, int l) {
    if (!c.lz_nmax[l]) return 0;
    const size_t xb = expert_bytes(pool_fmt(E, l));
    const size_t t = lz_up(c.ploff[l] + (size_t)(c.pnl[l] - c.lz_n[l]) * xb), hi = lz_dn(c.ploff[l] + (size_t)c.pnl[l] * xb);
    return hi > t ? std::min(c.lz_c1[l] - c.lz_c0[l], (int)((hi - t) / LZG)) : 0;
}
// pool slot q of layer l's region on card k leaves the tier for the loan: its expert out of the tables (the lane serves
// it), a pending admission into it dropped; marked -4 (lent: neither free nor a victim). false: a static expert sits
// there (not lendable). The caller synced the devices (pending copies done)
static bool lz_evict_slot(Engine* E, int k, int l, int q) {
    Layer& W = E->L[l];
    const int g = k * GS + E->cards[k].ps0[l] + q;
    for (size_t i = 0; i < W.dpool.size(); i++) {
        if (W.dpool[i] != g) continue;
        if (W.pend_job[i] >= 0) {   // a GGUF re-pack admission in flight: let the reader finish, drop it (as gborrow_ws)
            XJob& J = E->cards[W.card].xj[W.pend_job[i]];
            int js;
            for (auto tw = clk::now(); (js = J.state.load(std::memory_order_acquire)) == 1;) {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
                DCHECK(ms_since(tw) < 120000, "GGUF expert re-pack (context loan): no answer for 120 s");
            }
            J.state.store(0, std::memory_order_release);
            W.pend_job[i] = -1;
        }
        if (!W.pend_m.empty() && W.pend_m[i] >= 0) {   // a swap's victim D2H is done (synced): its bytes are its host copy
            W.hx[W.pend_m[i]] = W.pend_h[i];
            W.pend_m[i] = -1;
            W.pend_h[i] = nullptr;
        }
        const int e = W.dyn_e[i];
        if (e >= 0) {
            set_pslot(E, W, e, -1);
            if (!W.inpool.empty()) W.inpool[e] = 0;
            E->lz_ev.push_back({l, g, e});
        }
        W.dyn_e[i] = -1;
        W.pend_e[i] = -4;
        E->lz_cnt[2]++;
        return true;
    }
    for (int e = 0; e < NE; e++)
        if (W.h_dslot[e] == g) return false;
    return true;   // a slot outside the pool lists that holds nothing
}
// the mapped pages / positions every card holds now
static void lz_sync_counts(Engine* E) {
    for (int si = 0; si < 4; si++) {
        size_t m = SIZE_MAX;
        for (auto& c : E->cards)
            if (c.lzb[si].cap) m = std::min({m, c.lzb[si].mapped / lz_pgb(si), c.lzb[4 + si].mapped / lz_pgb(4 + si)});
        E->kvM[si] = (int)std::min<size_t>(E->kvP[si], m);
    }
    size_t m = SIZE_MAX;
    for (auto& c : E->cards)
        for (int t = 8; t < 12; t++)
            if (c.lzb[t].cap) m = std::min(m, c.lzb[t].mapped / (32 * 4));
    E->ropeM = (int)std::min<size_t>(E->o.maxctx, m);
}
// [kb-dsv4-loanmap] (morning list 40) a driver-level map / unmap failure inside a loan or give-back fails that growth (the
// request: -2 / CtxNoRoom) instead of aborting; a chunk that can go neither to the buffer nor back to the pool is lost:
// kLzLost marks it (never lent again, its pool slots stay out of the tier: nothing is written to an unmapped range).
// DSV4_TEST_LZMAPFAIL=n: the n-th map of a loan / give-back fails (test; DSV4_TEST_LZMAPFAIL_ALL=1: that one and all after)
constexpr int kLzLost = 1 << 20;
static bool lz_map_lg(const Card& c, unsigned long long va, size_t b, unsigned long long h) {
    static const int nth = getenv("DSV4_TEST_LZMAPFAIL") ? atoi(getenv("DSV4_TEST_LZMAPFAIL")) : 0;
    static const bool all = getenv("DSV4_TEST_LZMAPFAIL_ALL") && atoi(getenv("DSV4_TEST_LZMAPFAIL_ALL"));
    static int n = 0;
    if (nth > 0 && (++n == nth || (all && n > nth))) {
        logf_("WARNING test: DSV4_TEST_LZMAPFAIL: map %d fails\n", n);
        return false;
    }
    return lz_map(c, va, b, h);
}
// every buffer mapped up to top[si] pages of each source (-1: as is) and rpos rope positions (-1: as is), in steps of at
// least 64 pages / 16,384 positions. Memory: chunks of the loan zones (their slots' experts evicted, round by round one
// more tail slot of every zone, so the loss spreads over the layers), else own memory
static bool lz_ensure(Engine* E, const int top[4], int rpos) {
    if (!E->lz) return true;
    int tp[4];
    bool any = false;
    for (int si = 0; si < 4; si++) {
        tp[si] = E->kvM[si];
        if (top[si] > E->kvM[si]) tp[si] = std::min(E->kvP[si], std::max(top[si], E->kvM[si] + 64)), any = true;
    }
    int rp = E->ropeM;
    if (rpos > E->ropeM) rp = std::min(E->o.maxctx, std::max(rpos, E->ropeM + 16384)), any = true;
    if (!any) return true;
    // [kb-dsv4-ctxgrow] test hook: DSV4_TEST_LZFAIL=N, every growth past N positions fails as if the VRAM were taken
    static const int test_fail = getenv("DSV4_TEST_LZFAIL") ? atoi(getenv("DSV4_TEST_LZFAIL")) : 0;
    if (test_fail > 0 && rp > test_fail) {
        logf_("WARNING context: no VRAM for the K/V of %d positions (DSV4_TEST_LZFAIL): the request fails\n", rp);
        return false;
    }
    bool ok = true;
    const auto t0 = clk::now();
    seq_quiesce(E);
    kv_dev_sync(E);   // pending admission copies into the zones are done
    auto tgt = [&](int j) {
        return j < 8 ? lz_up((size_t)tp[j & 3] * lz_pgb(j)) : lz_up((size_t)rp * 32 * 4);
    };
    int nev = 0, nfresh = 0, nlent = 0;
    const size_t ev0 = E->lz_ev.size();
    for (size_t k = 0; k < E->cards.size(); k++) {   // evict rounds until the zones hold this card's chunks
        Card& c = E->cards[k];
        size_t need = 0;
        for (int j = 0; j < 12; j++) {
            const size_t t = std::min(c.lzb[j].cap, tgt(j));
            if (t > c.lzb[j].mapped) need += (t - c.lzb[j].mapped) / LZG;
        }
        auto avail = [&] {
            size_t n = 0;
            for (int l = 0; l < NL; l++)
                if (c.lz_nmax[l]) {
                    int used = 0;
                    for (int x = c.lz_c0[l]; x < c.lz_c1[l]; x++) used += c.lzc[x].user >= 0;
                    n += (size_t)std::max(0, lz_avail(E, c, l) - used);
                }
            return n;
        };
        while (avail() < need) {
            bool step = false;
            for (int l = 0; l < NL; l++) {
                if (c.lz_n[l] >= c.lz_nmax[l]) continue;
                if (lz_evict_slot(E, (int)k, l, c.pnl[l] - 1 - c.lz_n[l])) {
                    c.lz_n[l]++;
                    nev++;
                    step = true;
                } else {
                    c.lz_nmax[l] = c.lz_n[l];   // a static expert: the zone ends here
                }
            }
            if (!step) break;
        }
    }
    kv_dev_sync(E);   // the table updates ran before the slots' bytes leave the pool
    for (auto& c : E->cards) {
        DevGuard dg(c.dev);
        for (int j = 0; j < 12; j++) {
            Card::LzBuf& b = c.lzb[j];
            const size_t t = std::min(b.cap, tgt(j)), m0 = b.mapped;
            while (b.mapped < t) {
                int x = -1;
                for (int l = 0; l < NL && x < 0; l++) {
                    const int av = lz_avail(E, c, l);
                    for (int y = c.lz_c0[l]; y < c.lz_c0[l] + av && y < c.lz_c1[l]; y++)
                        if (c.lzc[y].user < 0) { x = y; break; }
                }
                if (x >= 0) {
                    Card::LzChunk& ch = c.lzc[x];
                    const CUdeviceptr pv = (CUdeviceptr)(uintptr_t)c.dpool + ch.off;
                    if (lzd().unmap(pv, LZG) != CUDA_SUCCESS) {   // (the chunk stays in the pool)
                        cudaGetLastError();
                        logf_("WARNING card %d: context loan: unmap from the pool failed: the growth fails\n", c.dev);
                        ok = false;
                        break;
                    }
                    if (!lz_map_lg(c, b.va + b.mapped, LZG, ch.h)) {
                        cudaGetLastError();
                        const bool back = lz_map(c, pv, LZG, ch.h);   // back where it was (its slots stay lent until the give-back)
                        if (!back) ch.user = kLzLost;
                        logf_("WARNING card %d: context loan: map failed: the growth fails%s\n", c.dev,
                              back ? "" : " (the chunk is lost: its pool slots stay out of the tier)");
                        ok = false;
                        break;
                    }
                    ch.user = j;
                    b.ch.push_back(x);
                    nlent++;
                } else {   // no zone chunk left: own memory (a card without zones, or a short pool)
                    size_t fr = 0, to = 0;   // [dsv4-vram-headroom] review H1: never below the VRAM guard's floor
                    if (cudaMemGetInfo(&fr, &to) != cudaSuccess || fr < LZG + vram_floor()) {
                        cudaGetLastError();
                        ok = false;
                        break;
                    }
                    unsigned long long h = 0;
                    if (!lz_mk(c, LZG, &h)) { ok = false; break; }
                    if (!lz_map(c, b.va + b.mapped, LZG, h)) {
                        lzd().release((CUmemGenericAllocationHandle)h);
                        ok = false;
                        break;
                    }
                    b.fresh.push_back(h);
                    b.ch.push_back(-(int)b.fresh.size());
                    nfresh++;
                    E->lz_cnt[3]++;
                }
                b.mapped += LZG;
            }
            if (j < 8 && b.mapped > m0 && (lz_zero() & 1))   // review rel7 M1: lent chunks hold expert bytes
                DCK(cudaMemset((void*)(uintptr_t)(b.va + m0), 0, b.mapped - m0));
            if (j >= 8 && b.mapped > m0) {   // the rope values of the new positions
                const size_t hb = std::min(b.mapped, E->lz_rope[j - 8].size() * 4);
                if (hb > m0)
                    DCK(cudaMemcpy((void*)(uintptr_t)(b.va + m0), (const uint8_t*)E->lz_rope[j - 8].data() + m0, hb - m0, cudaMemcpyHostToDevice));
            }
        }
    }
    lz_sync_counts(E);
    E->lz_cnt[0]++;
    if (!ok)
        logf_("WARNING context: no VRAM for the K/V of %d positions on a card without loan room: the request fails "
              "(a smaller --max-ctx avoids it)\n", rp);
    logf_("context: buffers grown to %d positions (K/V pages %d / %d / %d / %d): %d pool slots evicted, %d chunks lent, %d "
          "own (%.1f ms; %zu experts out of VRAM)\n", std::min(E->ropeM, 2 * (E->kvM[0] - (E->kvP[0] - E->kvcap[0])) * KVPG),
          E->kvM[0], E->kvM[1], E->kvM[2], E->kvM[3], nev, nlent, nfresh, ms_since(t0), E->lz_ev.size() - ev0);
    return ok;
}
// the loan back to the pool: the parked runs above the base move below it (or to host RAM), the chunks go back to
// their zones and the evicted experts with a host copy back into their slots (else the slot is free). Not while the
// active run lies above the base; unless force, only DSV4_CTX_HOLD_S (30 s) after the last long sequence was active.
// [dsv4-rel8-giveback] (rel7 review L5) restore false: the evicted experts are not copied back now (their slots are
// free; admissions may refill them): the give-back inside a fresh request's kv_reserve skips that synchronous H2D work
// (hundreds of experts at 262K). lz_ev stays as the to-restore list (review rel8 L1): the server's idle tick (ctx_idle)
// restores what is still missing. --tier-reset (lz_seed, review rel8 M1): the freed slots get their seeds at once, so
// the mode's state does not depend on an earlier long request
// something is mapped above a buffer's base (review kb M2: per buffer, not kvM / ropeM, which are minimums over the
// buffers: a growth that failed half-way leaves some buffers grown while the minimums stay at the base)
// [kb-dsv4-loanmap] the zone slots of layer l a give-back must keep out of the tier: from the lowest one a chunk not in
// the pool (lost, or still lent) lies over, to the top (the zone stays one top range)
static int lz_keep_n(const Engine* E, const Card& c, int l) {
    const size_t xb = expert_bytes(pool_fmt(E, l));
    for (int q = c.pnl[l] - c.lz_n[l]; q < c.pnl[l]; q++) {
        const size_t a0 = c.ploff[l] + (size_t)q * xb, a1 = a0 + xb;
        for (int x = c.lz_c0[l]; x < c.lz_c1[l]; x++)
            if (c.lzc[x].user >= 0 && c.lzc[x].off < a1 && c.lzc[x].off + LZG > a0) return c.pnl[l] - q;
    }
    return 0;
}
static bool lz_lent(const Engine* E) {
    bool lent = E->ropeM > E->ropeB;
    for (int si = 0; si < 4; si++) lent |= E->kvM[si] > E->kvB[si];
    for (auto& c : E->cards) {
        for (auto& b : c.lzb) lent |= b.cap && b.mapped > b.base && !b.ch.empty();
        // re-review 3 L3: zone slots evicted for a growth whose maps all failed (no buffer grew): they go back too
        for (int l = 0; l < NL && !lent; l++) lent |= c.lz_n[l] > 0 && c.lz_n[l] > lz_keep_n(E, c, l);
    }
    return lent;
}
static void lz_shrink(Engine* E, bool force, bool restore) {
    if (!E->lz) return;
    if (!lz_lent(E)) return;
    for (int si = 0; si < 4; si++)
        if (E->ares[si] && E->ab[si] + E->ares[si] > E->kvB[si]) return;
    if (!force && std::chrono::duration<double>(clk::now() - E->lz_t_long).count() < E_lz_hold) return;
    const auto t0 = clk::now();
    seq_quiesce(E);
    for (int si = 0; si < 4; si++)
        for (int p = E->kvB[si]; p < E->kvM[si]; p++) {
            const int o = E->kvown[si][p];
            if (o > 0 && !E->kvres.count(o)) E->kvown[si][p] = 0;   // review rel7 M5: a stale owner
            else if (o > 0) kv_move_out(E, o, si, E->kvB[si], E->kvP[si]);   // below the base, else host RAM
        }
    for (int si = 0; si < 4; si++)
        for (int p = E->kvB[si]; p < E->kvP[si]; p++)
            if (E->kvown[si][p] != 0) {   // review rel7 M5: not given back this time (nothing changed yet)
                logf_("context give-back skipped: page %d of source %d still in use\n", p, si);
                return;
            }
    kv_dev_sync(E);
    int nret = 0;
    for (auto& c : E->cards) {
        DevGuard dg(c.dev);
        for (auto& b : c.lzb) {
            while (b.mapped > b.base && !b.ch.empty()) {   // (review rel7 M2: a load-time full mapping is base)
                const int x = b.ch.back();
                b.ch.pop_back();
                b.mapped -= LZG;
                if (lzd().unmap(b.va + b.mapped, LZG) != CUDA_SUCCESS) {   // it stays in the buffer (lent: a later give-back)
                    cudaGetLastError();
                    b.ch.push_back(x);
                    b.mapped += LZG;
                    logf_("WARNING card %d: context give-back: unmap failed: %zu bytes stay above the base\n", c.dev, b.mapped - b.base);
                    break;
                }
                if (x >= 0) {
                    Card::LzChunk& ch = c.lzc[x];
                    if (lz_map_lg(c, (unsigned long long)(uintptr_t)c.dpool + ch.off, LZG, ch.h)) {
                        vg_chunk_back(c, x);   // (the VRAM guard may take it now)
                        nret++;
                    } else if (cudaGetLastError(), lz_map(c, b.va + b.mapped, LZG, ch.h)) {   // back into the buffer
                        b.ch.push_back(x);
                        b.mapped += LZG;
                        logf_("WARNING card %d: context give-back: map into the pool failed: the chunk stays lent\n", c.dev);
                        break;
                    } else {
                        cudaGetLastError();
                        ch.user = kLzLost;
                        logf_("WARNING card %d: context give-back: a chunk could be mapped neither into the pool nor back: it "
                              "is lost (its pool slots stay out of the tier)\n", c.dev);
                    }
                } else {
                    lzd().release((CUmemGenericAllocationHandle)b.fresh[-1 - x]);
                }
            }
            if (b.ch.empty()) b.fresh.clear();
        }
    }
    lz_sync_counts(E);
    // the slots back to the tier: lent marks cleared, the evicted experts with an exact host copy back where they were
    std::vector<std::pair<int, int>> freed;   // (layer, pool index) of the slots given back
    for (size_t k = 0; k < E->cards.size(); k++) {
        Card& c = E->cards[k];
        for (int l = 0; l < NL; l++) {
            Layer& W = E->L[l];
            // [kb-dsv4-loanmap] a chunk not in the pool (lost, or still lent): the zone keeps every slot from the lowest one
            // over it to the top lent (the zone stays one top range: lz_avail / the next loan count from the top)
            const int keep_n = lz_keep_n(E, c, l);
            for (int q = c.pnl[l] - c.lz_n[l]; q < c.pnl[l] - keep_n; q++) {
                const int g = (int)k * GS + c.ps0[l] + q;
                for (size_t i = 0; i < W.dpool.size(); i++)
                    if (W.dpool[i] == g && W.pend_e[i] == -4) W.pend_e[i] = -1, freed.push_back({l, (int)i});
            }
            c.lz_n[l] = keep_n;
        }
    }
    if (!E->lz_ev_lent.empty() && !freed.empty()) {   // review L9: the slots kept lent before and freed now get theirs back
        std::vector<std::tuple<int, int, int>> still;
        for (const auto& t : E->lz_ev_lent) {
            const auto [l, g, e] = t;
            bool fr = false;
            for (auto [fl, fi] : freed) fr = fr || (fl == l && E->L[l].dpool[fi] == g);
            (fr ? E->lz_ev : still).push_back(t);
        }
        E->lz_ev_lent.swap(still);
    }
    size_t nback = 0;
    if (E->lz_seed) {   // [dsv4-rel8-giveback] review rel8 M1: the seeds, not the eviction-time experts
        nback = lz_seed_fill(E, freed);
        E->lz_ev.clear();
    } else if (restore) {
        nback = lz_restore(E);
    }
    E->lz_cnt[1]++;
    logf_("context: buffers back to the base (%d positions): %d chunks returned to the pool, %zu experts back%s (%.1f ms)\n",
          E->ropeB, nret, nback, E->lz_seed ? " (seeds)" : restore ? "" : " (in a request: the restore waits for an idle tick)",
          ms_since(t0));
}
// [dsv4-rel8-giveback] the experts evicted for a loan (lz_ev) back into their slots, from their exact host copies: only
// slots still free, experts neither resident nor pending (admissions may have refilled them since). Returns how many
static size_t lz_restore(Engine* E) {
    std::vector<std::tuple<int, int, int>> back;   // (layer, pool index, expert)
    std::set<long> done;   // review rel7 L1: an expert evicted twice comes back once
    std::set<long> taken;  // a slot evicted twice (refilled in between) takes one expert back (its dyn_e is set below)
    for (auto [l, g, e] : E->lz_ev) {
        Layer& W = E->L[l];
        if (W.h_dslot[e] >= 0 || !W.hx[e] || W.hfmt[e] != pool_fmt(E, l) || done.count((long)l * NE + e)) continue;
        bool pend = false;
        for (int pe : W.pend_e) pend |= pe == e;
        if (pend) continue;
        for (size_t i = 0; i < W.dpool.size(); i++)
            if (W.dpool[i] == g && W.dyn_e[i] < 0 && W.pend_e[i] == -1 && taken.insert((long)l * (1L << 20) + (long)i).second) {
                Card& sc = E->cards[gs_card(g)];
                DevGuard dg(sc.dev);
                DCK(cudaMemcpyAsync(pool_slot_ptr(E, sc, l, g), W.hx[e], expert_bytes(pool_fmt(E, l)), cudaMemcpyHostToDevice, sc.cp));
                gq8_in(E, l, sc, pool_slot_ptr(E, sc, l, g), sc.cp, "W5 loan return", W.hx[e]);   // [d14-200-i2a-wire]
                back.push_back({l, (int)i, e});
                done.insert((long)l * NE + e);   // review rel re-review L1: only once a slot took it (another loan's entry may still)
                break;
            }
    }
    kv_dev_sync(E);   // the bytes are in before the tables point at them
    for (auto [l, i, e] : back) {
        Layer& W = E->L[l];
        set_pslot(E, W, e, W.dpool[i]);
        if (!W.inpool.empty()) W.inpool[e] = 1;
        W.dyn_e[i] = e;
    }
    kv_dev_sync(E);
    // review L9: the entries of slots kept lent (a lost or still-lent chunk, keep_n) wait for the give-back that frees them
    std::vector<std::tuple<int, int, int>> rest;
    for (auto [l, g, e] : E->lz_ev) {
        const Layer& W = E->L[l];
        if (done.count((long)l * NE + e) || W.h_dslot[e] >= 0) continue;
        bool lent = false;
        for (size_t i = 0; i < W.dpool.size() && !lent; i++) lent = W.dpool[i] == g && W.pend_e[i] == -4;
        if (lent) rest.push_back({l, g, e});
    }
    E->lz_ev_lent.insert(E->lz_ev_lent.end(), rest.begin(), rest.end());
    E->lz_ev.clear();
    return back.size();
}
// [dsv4-rel8-giveback] review rel8 M1 (--tier-reset): the given-back slots get their seed experts (tier_reset's pass 2
// for those slots only): free slots whose seed is neither resident elsewhere nor pending. Returns how many
static size_t lz_seed_fill(Engine* E, const std::vector<std::pair<int, int>>& freed) {
    std::vector<std::pair<int, int>> back;   // (layer, pool index)
    std::vector<uint8_t> tmp;
    for (auto [l, i] : freed) {
        Layer& W = E->L[l];
        if ((size_t)i >= W.seed_e.size()) continue;   // (no tier snapshot in this configuration)
        const int e = W.seed_e[i];
        if (e < 0 || W.dyn_e[i] >= 0 || W.pend_e[i] != -1 || W.h_dslot[e] >= 0) continue;
        bool pend = false;
        for (int pe : W.pend_e) pend |= pe == e;
        if (pend) continue;
        const int g = W.dpool[i];
        Card& sc = E->cards[gs_card(g)];
        DevGuard dg(sc.dev);
        const size_t XB1 = expert_bytes(pool_fmt(E, l));
        if (W.hx[e]) {
            DCK(cudaMemcpyAsync(pool_slot_ptr(E, sc, l, g), W.hx[e], XB1, cudaMemcpyHostToDevice, sc.cp));
            gq8_in(E, l, sc, pool_slot_ptr(E, sc, l, g), sc.cp, "W6 seed fill", W.hx[e]);   // [d14-200-i2a-wire]
        } else {   // a copy-less seed (as tier_reset)
            tmp.resize(XB1);
            gg_repack_expert(E, l, e, tmp.data());
            DCK(cudaMemcpy(pool_slot_ptr(E, sc, l, g), tmp.data(), XB1, cudaMemcpyHostToDevice));
            gq8_in_sync(E, l, sc, pool_slot_ptr(E, sc, l, g), "W6 seed fill (re-pack)", tmp.data());
        }
        back.push_back({l, i});
    }
    kv_dev_sync(E);
    for (auto [l, i] : back) {
        Layer& W = E->L[l];
        set_pslot(E, W, W.seed_e[i], W.dpool[i]);
        if (!W.inpool.empty()) W.inpool[W.seed_e[i]] = 1;
        W.dyn_e[i] = W.seed_e[i];
    }
    kv_dev_sync(E);
    return back.size();
}
int engine_max_ctx(Engine* E) { return E->o.maxctx; }
void set_lz_seed(Engine* E, bool on) { E->lz_seed = on; }
// the held (active) run lies above the base context, so a give-back must wait for it to leave (park); hold = also only
// once DSV4_CTX_HOLD_S passed since the last long step (rel8 open item, dsv4_rel_review re-review M1 long-after-longer)
bool lz_held_above(Engine* E, bool hold) {
    if (!E->lz || !lz_lent(E)) return false;
    // review rel9 L1: the tier reset gives nothing back in these configurations (tier_reset's early return)
    if (!hold && (E->gswap || E->seed_card_nv.empty())) return false;
    if (hold && std::chrono::duration<double>(clk::now() - E->lz_t_long).count() < E_lz_hold) return false;
    for (int si = 0; si < 4; si++)
        if (E->ares[si] && E->ab[si] + E->ares[si] > E->kvB[si]) return true;
    return false;
}
// [dsv4-rel8-giveback] between requests (the server calls it about once a second while nothing is in service or
// queued): a stale loan goes back to the pool here, with the experts restored, instead of inside the next short
// request (rel7 L5). Same rules as the in-request give-back: not while the active run lies above the base,
// DSV4_CTX_HOLD_S after the last long sequence. Once nothing is lent, the experts an in-request give-back left out
// come back (review rel8 L1). Returns 1 if the buffers are at their base afterwards
int ctx_idle(Engine* E) {
    if (!E->lz) return 1;
    lz_shrink(E, false, true);
    const bool lent = lz_lent(E);
    if (!lent && !E->lz_ev.empty() && !E->lz_seed) {
        const auto t0 = clk::now();
        seq_quiesce(E);
        const size_t n = lz_restore(E);
        logf_("context: %zu experts back after an in-request give-back (idle, %.1f ms)\n", n, ms_since(t0));
    }
    return lent ? 0 : 1;
}
// pages [b, b + n) of source si for the active sequence (parked runs there move away or leave VRAM first; the
// active one may grow to [ab, ab + kvcap))
static void kv_claim(Engine* E, int si, int b, int n) {
    for (int p = b; p < b + n; p++) {
        const int o = E->kvown[si][p];
        if (o > 0) {
            seq_quiesce(E);   // no capture or fetch ahead running while the copy syncs the devices (rare: an eviction)
            kv_move_out(E, o, si, E->ab[si], E->ab[si] + E->kvcap[si]);
        }
        E->kvown[si][p] = -1;
    }
}
// the active sequence holds the pages its rows up to rows[si] need (a fresh one first gets its base)
static void kv_reserve_rows(Engine* E, const int rows[4]) {
    bool rebind = false;
    if (E->lz) {   // [dsv4-ctx-lazy] a fresh short sequence gives a stale loan back; the pages it will hold are mapped
        bool fresh = true, fits = rows[3] <= E->ropeB;
        int top[4];
        for (int si = 0; si < 4; si++) {
            const int need = std::min(E->kvcap[si], (std::max(rows[si], 1) + KVPG - 1) / KVPG);
            fresh &= E->ares[si] == 0;
            fits &= need <= E->kvB[si] - (E->kvP[si] - E->kvcap[si]);
        }
        if (fresh && fits) lz_shrink(E, E->lz_seed, false);   // [dsv4-rel8-giveback] no synchronous expert restore here; --tier-reset: no hold (re-review M1)
        for (int si = 0; si < 4; si++) {
            const int need = std::min(E->kvcap[si], (std::max(rows[si], 1) + KVPG - 1) / KVPG);
            top[si] = (E->ares[si] ? E->ab[si] : kv_pick(E, si, 0)) + need;
        }
        if (!lz_ensure(E, top, rows[3]))   // [kb-dsv4-ctxgrow] the request fails, the engine goes on (was a DCHECK abort)
            throw CtxNoRoom("context of " + std::to_string(rows[3]) + " positions: no VRAM for its K/V (a smaller --max-ctx avoids it)");
    }
    for (int si = 0; si < 4; si++) {
        const int need = std::min(E->kvcap[si], (std::max(rows[si], 1) + KVPG - 1) / KVPG);
        if (need <= E->ares[si]) continue;
        if (E->ares[si] == 0) {
            const int b = kv_pick(E, si, 0);
            rebind |= b != E->ab[si];
            E->ab[si] = b;
        }
        kv_claim(E, si, E->ab[si] + E->ares[si], need - E->ares[si]);
        E->ares[si] = need;
    }
    if (rebind) {   // a new base (a fresh sequence only): captured step graphs hold the old views
        kv_bind(E);
        E->nfwd++;
    }
    for (int si = 0; si < 4 && E->lz; si++)
        if (E->ab[si] + E->ares[si] > E->kvB[si]) E->lz_t_long = clk::now();
}
// rows of every source up to position pos_end (+ a margin of 1,024 positions, so captures ahead stay covered)
static void kv_reserve(Engine* E, int pos_end) {
    pos_end = std::min(E->o.maxctx, pos_end + 1024);
    const int rows[4] = {pos_end / 2 + 1, pos_end / 2 + 1, pos_end / 2 + 1, pos_end};
    kv_reserve_rows(E, rows);
}
// the active sequence gives its pages back (reset)
static void kv_release(Engine* E) {
    for (int si = 0; si < 4; si++) {
        for (int p = E->ab[si]; p < E->ab[si] + E->ares[si]; p++)
            if (E->kvown[si][p] == -1) E->kvown[si][p] = 0;
        E->ares[si] = 0;
    }
}

void images_add(Engine* E, const int* ids, const uint16_t* rows, int n) { if (E->img_st) E->images.add(ids, rows, n); }
int images_missing(const Engine* E, const int* ids, int n) {
    const int i = E->images.missing(ids, n);
    return i >= 0 && !E->img_st ? -2 : i;
}
void reset(Engine* E) {
    E->cap_cancel.store(true, std::memory_order_release);   // review r19 L2: cancel a pending capture, do not finish it
    cap_wait(E);
    seq_stats_flush(E);
    E->nfwd++;
    E->pos = 0;
    E->cone_min = 0;   // [dsv4-pf15-cone]
    E->xcone_prev = false;   // [dsv4-xcall]
    E->xpend_until = 0;
    E->have_draft = false;
    E->mh_n = 0;
    // R8 adaptive DSpark: each sequence measures again. R19 [dsv4-r19-specstart]: start with passes; the plain rate
    // is the prior from earlier sequences, else measured by 8 plain steps after the first 8 passes
    E->ds_plain = true;
    E->ds_probe = false;
    E->lk_hold = 0;
    E->ds_cnt = 0;
    E->ds_ms_spec = 0;
    E->ds_wms = E->ds_wtok = 0;
    E->ds_ms_plain = 0;
    E->toks.clear();
    for (int s = 0; s < 4; s++) E->tail_n[s] = E->tc[s] = 0;
    kv_release(E);   // [dsv4-rel4-p2]
    E->snap_req = E->snap_pos = -1;   // [dsv4-srv-pesnap]
    E->sv_pass = -1;
    E->st_hist.clear();   // [d14-200-seedtier] (empty unless DSV4_SEEDTIER)
    E->st_hist_snap.clear();
    if (g_seedtier)
        for (auto& W : E->L) W.st_q.clear();
}

