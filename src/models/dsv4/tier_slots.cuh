// DSV4 engine: expert slots and admissions. Lines 9744-10377 of src/dsv4/dsv4.cu before the R5 split.
// Holds: dset, set_slot, pool helpers, swap / slot checks, dyn_apply, dyn_update, pred_pick.
// A piece of engine.cu, included there inside namespace dsv4 after moe_prefill.cuh; not a standalone header.
// device table write of one entry (stream order on the compute stream; pinned ring source)
static void dset(Card& c, int* dtab, int idx, int val) {
    DevGuard g(c.dev);   // R9: run-ahead calls this with another card current
    k_set_int<<<1, 1, 0, c.est>>>(dtab + idx, val);   // a kernel, not an H2D copy: never queues behind an admission
}
// R9: residency of expert e in FP4 global slot g (-1: none): host mirror, the owner's routing table (any card) and the
// slot card's local table (GEMV kernels), each in stream order of its card
static void set_slot(Engine* E, Layer& W, int e, int g) {
    const int old = W.h_slot[e];
    W.h_slot[e] = g;
    dset(E->cards[W.card], W.d_slot, e, g);
    const int k = g >= 0 ? gs_card(g) : old >= 0 ? gs_card(old) : -1;
    if (old >= 0 && g >= 0 && gs_card(old) != k) dset(E->cards[gs_card(old)], W.d_ls[gs_card(old)], e, -1);
    if (k >= 0) dset(E->cards[k], W.d_ls[k], e, g >= 0 ? gs_idx(g) : -1);
}
static uint8_t* slot_ptr(Engine* E, int g) { return E->cards[gs_card(g)].slots + (size_t)gs_idx(g) * expert_bytes(XF_FP4); }
// R16: non-FP4 pool helpers (the same names as the GGUF branch's): format of layer l's pool, a slot's card and address.
// Pool split: slot ids are global (card * GS + index on that card); else indices into the owner card's pool
static XFmt pool_fmt(const Engine* E, int l) { return E->gg ? E->gg->fmt[l] : E->pfmt; }   // (GGUF mode: per layer)
static Card& pool_card(Engine* E, Card& c, int slot) { return E->psplit ? E->cards[gs_card(slot)] : c; }
// pool split: card k's layer-l region starts at ploff[l]; the GEMV kernels get that base and in-layer indices (d_dls)
static uint8_t* pool_base(Engine* E, Card& k, int l) { return k.dpool + (E->psplit ? k.ploff[l] : 0); }
static int pool_lidx(Engine* E, int l, int slot) { return E->psplit ? gs_idx(slot) - E->cards[gs_card(slot)].ps0[l] : slot; }
static uint8_t* pool_slot_ptr(Engine* E, Card& c, int l, int slot) {
    if (E->gg && !E->psplit) return gg_pool_ptr(E, l, slot);   // R16 [dsv4-gguf-iq]: per-layer regions of the owner
    const size_t xb = expert_bytes(pool_fmt(E, l));
    return E->psplit ? pool_base(E, E->cards[gs_card(slot)], l) + (size_t)pool_lidx(E, l, slot) * xb : c.dpool + (size_t)slot * xb;
}
// residency of expert e in pool slot g (-1: none): host mirror, the owner's routing table and (pool split) the slot
// card's local table, each in stream order of its card (as set_slot)
static void set_pslot(Engine* E, Layer& W, int e, int g) {
    const int old = W.h_dslot[e];
    W.h_dslot[e] = g;
    dset(E->cards[W.card], W.d_dslot, e, g);
    if (!E->psplit) return;
    const int k = g >= 0 ? gs_card(g) : old >= 0 ? gs_card(old) : -1;
    if (old >= 0 && g >= 0 && gs_card(old) != k) dset(E->cards[gs_card(old)], W.d_dls[gs_card(old)], e, -1);
    if (k >= 0) dset(E->cards[k], W.d_dls[k], e, g >= 0 ? pool_lidx(E, W.lid, g) : -1);
}
// R14 swap verifier (DSV4_SWAPCHK=1): FP4 bytes of (l, e) as stored in the checkpoint vs a host buffer
static const bool g_swapchk = getenv("DSV4_SWAPCHK") != nullptr;
static long g_chk_n = 0, g_chk_bad = 0;
static void swap_check(Engine* E, int l, int e, const uint8_t* got, const char* what, int g = -1) {
    std::string px = "layers." + std::to_string(E->L[l].lid) + ".ffn.experts." + std::to_string(e) + ".";
    size_t off = 0;
    bool ok = true;
    for (const char* wn : {"w1", "w3", "w2"})
        for (const char* kn : {".weight", ".scale"}) {
            const TensorInfo& t = E->stf.get(px + wn + kn);
            ok &= memcmp(got + off, t.data, t.nbytes) == 0;
            off += t.nbytes;
        }
    g_chk_n++;
    if (!ok) {   // stop at the first one (coordinator): expert, slot, step
        g_chk_bad++;
        logf_("SWAPCHK MISMATCH %s: layer %d expert %d slot %d (card %d index %d) pos %d pass %d after %ld checks\n", what, l, e,
              g, g >= 0 ? gs_card(g) : -1, g >= 0 ? gs_idx(g) : -1, E->pos, E->pass_clock, g_chk_n);
        DCHECK(false, "swap verifier: bytes differ from the checkpoint");
    }
}
static void slot_check(Engine* E, int l, int e, int g, const char* what) {   // read the slot back (sync) and compare
    static std::vector<uint8_t> buf(expert_bytes(XF_FP4));
    Card& k = E->cards[gs_card(g)];
    DevGuard dg(k.dev);
    DCK(cudaStreamSynchronize(k.cp));
    DCK(cudaMemcpy(buf.data(), slot_ptr(E, g), buf.size(), cudaMemcpyDeviceToHost));
    swap_check(E, l, e, buf.data(), what, g);
}
// finished copies become visible (before this layer's kernels of the step)
// R21 [dsv4-r21-adm1]: minage = passes from the decision (spec_commit at the end of pass p, pend_t = p) to visibility:
// 2 (every caller) = at the boundary of pass p + 2 (1, at the boundary of pass p + 1, was the removed DSV4_ADM1)
static void dyn_apply(Engine* E, Card& c, Layer& W, int ahead = 0, int minage = 2) {   // ahead: called one step early (R10)
    const size_t XB = expert_bytes(XF_FP4);
    for (size_t i = 0; i < W.dpool.size(); i++) {
        int e = W.pend_e[i];
        if (e < 0) continue;
        if (W.pend_job[i] >= 0) {   // FP4 bytes from the checkpoint: copy at decision + 2 tokens, visible at + 3
            XJob& J = c.xj[W.pend_job[i]];
            const int age = E->pass_clock + ahead - W.pend_t[i];   // in passes (review r7 M2): a DSpark pass is one step
            if (J.state.load(std::memory_order_acquire) != 3) {
                if (age < 2) continue;
                int js;
                for (auto tw = clk::now(); (js = J.state.load(std::memory_order_acquire)) != 2 && js != 4;) {
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                    DCHECK(ms_since(tw) < 120000, "NVMe expert read (admission): no answer for 120 s");   // review r10 L4
                }
                if (js == 4) {   // read failed (review r6 M3): drop the admission, the slot stays free, lane serves e
                    J.state.store(0, std::memory_order_release);
                    W.pend_job[i] = -1;
                    W.pend_e[i] = -1;
                    if (++E->nv_fail >= 8 && !E->nv_off) {   // 8 failures in a row (reset on success, review r7 L10)
                        E->nv_off = true;
                        fprintf(stderr, "warning: %ld checkpoint expert reads failed: NVMe admissions off\n", E->nv_fail.load());
                    }
                    continue;
                }
                if (J.prep) {   // [dsv4-rel-ram]: the re-packed GGUF expert into its pool slot, one copy
                    Card& sc = pool_card(E, c, W.dpool[i]);
                    DevGuard dg(sc.dev);
                    DCK(cudaEventRecord(sc.ev_dyn, sc.est));
                    DCK(cudaStreamWaitEvent(sc.cp, sc.ev_dyn, 0));
                    DCK(cudaMemcpyAsync(pool_slot_ptr(E, c, W.lid, W.dpool[i]), J.buf, expert_bytes(pool_fmt(E, W.lid)),
                                        cudaMemcpyHostToDevice, sc.cp));
                    gq8_in(E, W.lid, sc, pool_slot_ptr(E, c, W.lid, W.dpool[i]), sc.cp, "W8 re-pack admission", J.buf);   // [d14-200-i2a-wire]
                    DCK(cudaEventRecord(W.pend_ev[i], sc.cp));
                    J.state.store(3, std::memory_order_release);
                    continue;
                }
                Card& sc = E->cards[gs_card(W.dpool[i])];   // R9: the slot's card
                DevGuard dg(sc.dev);
                DCK(cudaEventRecord(sc.ev_dyn, sc.est));   // after the victim's last reads (it was invalidated earlier)
                DCK(cudaStreamWaitEvent(sc.cp, sc.ev_dyn, 0));
                uint8_t* dst = slot_ptr(E, W.dpool[i]);
                size_t o2 = 0;
                for (int j = 0; j < 6; j++) {
                    DCK(cudaMemcpyAsync(dst + o2, J.buf + J.boff[j] + J.delta[j], J.len[j], cudaMemcpyHostToDevice, sc.cp));
                    o2 += J.len[j];
                }
                DCK(cudaEventRecord(W.pend_ev[i], sc.cp));
                J.state.store(3, std::memory_order_release);
                continue;
            }
            if (age < 3) continue;
            DCK(cudaEventSynchronize(W.pend_ev[i]));
            E->nv_fail = 0;
            J.state.store(0, std::memory_order_release);
            W.pend_job[i] = -1;
        } else if (!W.pend_m.empty() && W.pend_m[i] >= 0) {
            // R13 swap, phase 1: the victim's bytes are in its new home after 2 passes: the victim moves to the lane,
            // then the candidate's copy into the slot (as an ordinary admission: visible 2 passes later)
            if (E->pass_clock + ahead - W.pend_t[i] < 2) continue;
            DCK(cudaEventSynchronize(W.pend_ev[i]));
            const int ve = W.pend_m[i];
            if (E->gswap) {   // [dsv4-rel-xswap]: the victim's bytes are its host copy now; then the candidate's copy
                W.hx[ve] = W.pend_h[i];
                set_pslot(E, W, ve, -1);
                W.dyn_e[i] = -1;
                W.pend_m[i] = -1;
                W.pend_h[i] = nullptr;
                Card& sc = pool_card(E, c, W.dpool[i]);
                DevGuard dg(sc.dev);
                DCK(cudaEventRecord(sc.ev_dyn, sc.est));   // after the victim's last reads
                DCK(cudaStreamWaitEvent(sc.cp, sc.ev_dyn, 0));
                const size_t PB = expert_bytes(pool_fmt(E, W.lid));
                const uint8_t* src = W.hx[e];
                if (!src) {   // a candidate without a copy: re-packed from the GGUF (synchronous; rare: the RAM path)
                    static uint8_t* tmp = nullptr;
                    static size_t tmpb = 0;
                    if (tmpb < PB) { if (tmp) cudaFreeHost(tmp); DCK(cudaHostAlloc((void**)&tmp, PB, cudaHostAllocPortable)); tmpb = PB; }
                    DCK(cudaStreamSynchronize(sc.cp));
                    gg_repack_expert(E, W.lid, e, tmp);
                    src = tmp;
                }
                DCK(cudaMemcpyAsync(pool_slot_ptr(E, c, W.lid, W.dpool[i]), src, PB, cudaMemcpyHostToDevice, sc.cp));
                gq8_in(E, W.lid, sc, pool_slot_ptr(E, c, W.lid, W.dpool[i]), sc.cp, "W9 xswap candidate", src);   // [d14-200-i2a-wire]
                if (src != W.hx[e]) DCK(cudaStreamSynchronize(sc.cp));   // the re-pack buffer is reused
                DCK(cudaEventRecord(W.pend_ev[i], sc.cp));
                W.pend_t[i] = E->pass_clock + ahead;
                if (E->tm) E->tm->host_bytes += PB;
                continue;
            }
            if (g_swapchk) swap_check(E, W.lid, ve, W.pend_h[i], "home after D2H");
            W.hx[ve] = W.pend_h[i];
            W.hfmt[ve] = XF_FP4;
            set_slot(E, W, ve, -1);
            W.inpool[ve] = 0;
            W.dyn_e[i] = -1;
            W.pend_m[i] = -1;
            W.pend_h[i] = nullptr;
            Card& sc = E->cards[gs_card(W.dpool[i])];
            DevGuard dg(sc.dev);
            DCK(cudaEventRecord(sc.ev_dyn, sc.est));   // after the victim's last reads
            DCK(cudaStreamWaitEvent(sc.cp, sc.ev_dyn, 0));
            DCK(cudaMemcpyAsync(slot_ptr(E, W.dpool[i]), W.hx[e], XB, cudaMemcpyHostToDevice, sc.cp));
            DCK(cudaEventRecord(W.pend_ev[i], sc.cp));
            W.pend_t[i] = E->pass_clock + ahead;
            if (g_admlog) logf_("adm swap move pc %d ahead %d l %d e %d victim %d slot %zu\n", E->pass_clock, ahead, W.lid, e, ve, i);
            if (E->tm) E->tm->host_bytes += XB;
            continue;
        } else {
            // R10 graph: dyn_apply runs at the step boundary, right after the step whose tier update issued the copy
            // (it starts when that step's graph ends): visible one step later, so the boundary never waits on a copy
            // review r10 M1: the same 2-pass rule without the graph (DSV4_NOGRAPH=1 stays an exact reference)
            if (E->pass_clock + ahead - W.pend_t[i] < minage) continue;
            DCK(cudaEventSynchronize(W.pend_ev[i]));   // done long ago (one token later); waiting keeps runs deterministic
        }
        W.pend_e[i] = -1;
        W.dyn_e[i] = e;
        if (g_admlog) logf_("adm apply pc %d ahead %d l %d e %d slot %zu\n", E->pass_clock, ahead, W.lid, e, i);
        if (E->dyn_fp4) {
            if (g_swapchk) slot_check(E, W.lid, e, W.dpool[i], "slot at visibility");
            set_slot(E, W, e, W.dpool[i]);
            W.inpool[e] = 1;
            // R13 swap: a resident FP4-host expert gives its host buffer to the free homes (the lane no longer reads it:
            // the tables say resident from here; prefetch workers only ever read). Not in the borrowable tail.
            bool dup = false;   // review r13 H1 (guard): never recycle the copy of an expert listed in another entry
            for (size_t k = 0; k < W.dyn_e.size(); k++) dup |= k != i && W.dyn_e[k] == e;
            if (E->swap && W.hx[e] && W.hfmt[e] == XF_FP4 && !in_tail(E, W.dpool[i]) && !dup && is_pinned(W.hx[e])) {
                E->hfree.push_back({(uint8_t*)W.hx[e], !W.own.empty() && W.own[e]});
                W.hx[e] = nullptr;
                W.hfmt[e] = -1;
                if (!W.own.empty()) W.own[e] = 0;
                E->nrecyc++;
            }
        } else {
            set_pslot(E, W, e, W.dpool[i]);
            // [dsv4-rel-xswap]: a resident expert's host copy becomes a free home (not in the borrowable tail: a
            // borrow restores from the copy or the file; not if another entry lists it; pinned only, for async D2H)
            bool dup = false;
            for (size_t k = 0; k < W.dyn_e.size(); k++) dup |= k != i && W.dyn_e[k] == e;
            if (E->gswap && W.hx[e] && !in_gtail(E, W.dpool[i]) && !dup && is_pinned(W.hx[e])) {
                E->ghome[expert_bytes(pool_fmt(E, W.lid))].push_back((uint8_t*)W.hx[e]);
                W.hx[e] = nullptr;
                E->ngrecyc++;
            }
        }
    }
}
// policy after the step's routing of this layer: LFU with decay, admit on the second miss within the window
// [d14-200-seedtier] W14 (review L4): the next queued host-copy seed of this layer, if the plan still wants it now
// (victim not used by this pass's rows), as a W10 admission: async on the slot card's cp, visible 2 passes later
static void st_host_one(Engine* E, Card& c, Layer& W, const int* ids, int n) {
    const int e = W.st_q.front();
    W.st_q.erase(W.st_q.begin());
    if (E->st_hist.size() != (size_t)NL * NE || !W.hx[e] || W.h_dslot[e] >= 0 || W.h_slot[e] >= 0 ||
        W.hfmt[e] != pool_fmt(E, W.lid) || (!W.bor.empty() && W.bor[e]))
        return;
    for (int pe : W.pend_e)
        if (pe == e) return;
    std::vector<int> busy(NE, 0);
    for (int i = 0; i < n; i++)
        if (ids[i] >= 0) busy[ids[i]] = 1;
    std::vector<uint8_t> cand(NE, 0);
    cand[e] = 1;
    const int* h = E->st_hist.data() + (size_t)W.lid * NE;
    const std::vector<float> sc = st_scores(E, W);
    const auto pr = seedtier::plan(NE, h, sc.data(), cand.data(), nullptr, st_slots(E, W, busy.data()), false, g_st_min, 1);
    if (pr.empty()) return;
    const int j = pr[0].j, ve = W.dyn_e[j];
    if (ve >= 0) {   // invalidated in stream order before the copy may overwrite it (as W10)
        set_pslot(E, W, ve, -1);
        W.dyn_e[j] = -1;
    }
    Card& sc2 = pool_card(E, c, W.dpool[j]);
    DevGuard dg(sc2.dev);
    DCK(cudaEventRecord(sc2.ev_dyn, sc2.est));
    DCK(cudaStreamWaitEvent(sc2.cp, sc2.ev_dyn, 0));
    const size_t PB = expert_bytes(pool_fmt(E, W.lid));
    uint8_t* dst = pool_slot_ptr(E, c, W.lid, W.dpool[j]);
    DCK(cudaMemcpyAsync(dst, W.hx[e], PB, cudaMemcpyHostToDevice, sc2.cp));
    gq8_in(E, W.lid, sc2, dst, sc2.cp, "W14 seed tier (host)", W.hx[e]);
    DCK(cudaEventRecord(W.pend_ev[j], sc2.cp));
    W.pend_e[j] = e;
    W.pend_job[j] = -1;
    W.pend_t[j] = E->pass_clock;
    W.score[e] = std::max(sc[e], 1.f);   // (its prompt count put it here; the LFU takes over)
    W.score_t[e] = E->dyn_clock;
    E->st_btot[1] += (double)PB;
    if (E->tm) {
        E->tm->nadmit++;
        E->tm->host_bytes += PB;
    }
}
static void dyn_update(Engine* E, Card& c, Layer& W, const int* ids, int n) {
    const int t = E->dyn_clock;
    auto sc = [&](int e) { return W.score[e] * powf(E->o.dyn_decay, (float)(t - W.score_t[e])); };
    for (int i = 0; i < n; i++) {
        int e = ids[i];
        if (e < 0) continue;   // R8: left out by adaptive top-k
        W.score[e] = sc(e) + 1.f;
        W.score_t[e] = t;
    }
    if (W.dpool.empty()) return;
    if (!W.st_q.empty()) st_host_one(E, c, W, ids, n);   // [d14-200-seedtier] review L4 (empty unless DSV4_SEEDTIER_HOST)
    for (int i = 0; i < n; i++) {
        int e = ids[i];
        if (e < 0) continue;
        const XFmt pf = E->dyn_fp4 ? XF_FP4 : pool_fmt(E, W.lid);   // format of the pool slots (review r16 L1)
        // [dsv4-rel-ram]: a GGUF expert without a host copy is admitted from the file (re-packed by a reader thread)
        const bool ngg = E->gm && !W.hx[e] && W.hfmt[e] >= 0;
        if (W.h_slot[e] >= 0 || W.h_dslot[e] >= 0 || (!W.hx[e] && !ngg)) continue;
        if (!W.bor.empty() && W.bor[e]) continue;   // review r13 H1: evicted for the prefill only, restored after it
        const bool nv = (E->dyn_fp4 && W.hfmt[e] != XF_FP4) || ngg;   // FP4 bytes from the checkpoint / GGUF re-pack
        if (!E->dyn_fp4 && W.hfmt[e] != pf) continue;
        int jf = -1;
        if (nv) {
            if (E->nv_off) continue;
            for (int j = 0; j < XJ_PER_CARD; j++)
                if (c.xj[j].state.load(std::memory_order_acquire) == 0) { jf = j; break; }
            if (jf < 0) continue;   // all checkpoint reads of this card busy: stays on the lane
        }
        bool dup = false;   // rows of one pass that share an expert are one miss (review r6 M1)
        for (int k = 0; k < i; k++) dup |= ids[k] == e;
        if (dup) continue;
        bool pending = false;
        for (int pe : W.pend_e) pending |= pe == e;
        if (pending) continue;
        bool second = t - W.miss_t[e] <= E->o.dyn_window;
        W.miss_t[e] = t;
        if (!second) continue;
        if (nv && E->o.nv_cap > 0) {   // rate cap (NVMe bandwidth, R7 plan), burst of 4 tokens; split evenly over the
            // cards so that the first layers do not spend the whole engine's credit (review r7 M3)
            const float cap = E->o.nv_cap / (float)E->cards.size();
            c.nv_credit = std::min(4.f * cap + 1.f, c.nv_credit + cap * (float)(t - c.nv_t));
            c.nv_t = t;
            if (c.nv_credit < 1.f) continue;
        }
        // victim: a free slot, else the lowest score not used by this step and not being copied
        // R13 swap tier: a victim without a host copy needs a free home (and an FP4-host candidate: not the NVMe path)
        bool homes = E->swap && !nv && !E->hfree.empty();
        std::vector<uint8_t*>* gh = nullptr;   // [dsv4-rel-xswap]: this layer's size class of free homes
        if (E->gswap) {
            auto it = E->ghome.find(expert_bytes(pool_fmt(E, W.lid)));
            if (it != E->ghome.end() && !it->second.empty()) { gh = &it->second; homes = true; }
        }
        if (homes && E->o.swap_cap > 0) {   // R13: rate cap of the swaps (PCIe beside the LL12 exchanges)
            E->swap_credit = std::min(4.f * E->o.swap_cap + 1.f, E->swap_credit + E->o.swap_cap * (float)(t - E->swap_t));
            E->swap_t = t;
            homes = E->swap_credit >= 1.f;
        }
        int v = -1;
        float best = 1e30f;
        for (size_t j = 0; j < W.dpool.size(); j++) {
            if (W.pend_e[j] != -1) continue;   // copying, or borrowed (-2)
            int ve = W.dyn_e[j];
            if (ve < 0) { v = (int)j; break; }
            // [dsv4-rel-ram]: a GGUF victim without a copy falls back to the file, except the seeds that never had one
            // (static: evicting them would move the whole VRAM set onto NVMe reads)
            // [dsv4-rel-xswap]: with the exclusive swap a copy-less victim waits for a free home (never the file path)
            if (!W.hx[ve] && !homes && (!E->gm || E->gswap || (!W.pin.empty() && W.pin[ve]))) continue;
            bool used = false;
            for (int k = 0; k < n; k++) used |= ids[k] == ve;
            if (used) continue;
            float s2 = sc(ve);
            if (s2 < best) { best = s2; v = (int)j; }
        }
        // replace only a colder resident: always replacing (the G2' simulation's rule) thrashed: 1.7 admissions per
        // token-layer, 13.8 MB each, and the copies cost more than the hits saved (R2-6)
        // review r13 L10: the cb3 / non-swap tiers keep the old rule. R20 [dsv4-r20-ggmargin]: the GGUF pool (every expert
        // has a host copy, no swap needed) takes the margin when --dyn-margin is given (A/B; default unchanged until measured)
        const float mg = E->swap || (E->gg && E->o.dyn_margin_set) ? E->o.dyn_margin : 0.f;
        if (v < 0 || (W.dyn_e[v] >= 0 && best + mg >= sc(e))) continue;
        if (W.dyn_e[v] >= 0 && !W.hx[W.dyn_e[v]] && E->gm && gh && homes) {   // [dsv4-rel-xswap]: GGUF pool swap
            const int ve = W.dyn_e[v];
            uint8_t* hb = gh->back();
            gh->pop_back();
            Card& vc = pool_card(E, c, W.dpool[v]);
            DevGuard dg(vc.dev);
            DCK(cudaEventRecord(vc.ev_dyn, vc.est));   // after the victim's last reads issued so far
            DCK(cudaStreamWaitEvent(vc.cpd, vc.ev_dyn, 0));
            if (gq8_on(E)) {   // [d14-200-i2a-wire] review M3: the slot stays R4s (still read until phase 1); the
                // victim's host copy must be GGUF order: slot -> scratch, unpack there, D2H (all on cpd, in order)
                uint8_t* scr = vc.d_gq8scr;
                DCHECK(scr, "gq8: no xswap scratch on card %d", vc.dev);
                DCK(cudaMemcpyAsync(scr, pool_slot_ptr(E, c, W.lid, W.dpool[v]), expert_bytes(pool_fmt(E, W.lid)),
                                    cudaMemcpyDeviceToDevice, vc.cpd));
                gq8_out(E, W.lid, vc, scr, vc.cpd);
                DCK(cudaMemcpyAsync(hb, scr, expert_bytes(pool_fmt(E, W.lid)), cudaMemcpyDeviceToHost, vc.cpd));
            } else
            DCK(cudaMemcpyAsync(hb, pool_slot_ptr(E, c, W.lid, W.dpool[v]), expert_bytes(pool_fmt(E, W.lid)),
                                cudaMemcpyDeviceToHost, vc.cpd));
            DCK(cudaEventRecord(W.pend_ev[v], vc.cpd));
            W.pend_m[v] = ve;
            W.pend_h[v] = hb;
            W.pend_e[v] = e;
            W.pend_t[v] = E->pass_clock;
            E->ngswap++;
            E->swap_credit -= 1.f;
            if (g_admlog) logf_("adm issue gswap pc %d l %d e %d victim %d slot %d\n", E->pass_clock, W.lid, e, ve, v);
            if (E->tm) {
                E->tm->nadmit++;
                E->tm->host_bytes += expert_bytes(pool_fmt(E, W.lid));   // the D2H write
            }
            continue;
        }
        if (W.dyn_e[v] >= 0 && !W.hx[W.dyn_e[v]] && !E->gm) {   // R13 swap: the victim's slot bytes to a free home first
            const int ve = W.dyn_e[v];
            auto hh = E->hfree.back();
            E->hfree.pop_back();
            if (g_swapchk)   // R14 verifier: a free home must not still be some expert's host copy
                for (int l2 = 0; l2 < NL; l2++)
                    for (int x = 0; x < NE; x++)
                        DCHECK(E->L[l2].hx[x] != hh.first, "swap verifier: free home is the host copy of layer %d expert %d", l2, x);
            Card& vc = E->cards[gs_card(W.dpool[v])];
            DevGuard dg(vc.dev);
            DCK(cudaMemcpyAsync(hh.first, slot_ptr(E, W.dpool[v]), expert_bytes(XF_FP4), cudaMemcpyDeviceToHost, vc.cpd));
            DCK(cudaEventRecord(W.pend_ev[v], vc.cpd));
            W.pend_m[v] = ve;
            W.pend_h[v] = hh.first;
            if (W.own.empty()) W.own.assign(NE, 0);
            W.own[ve] = hh.second;   // carried with the buffer (the memory guard frees only own allocations)
            W.pend_e[v] = e;
            W.pend_t[v] = E->pass_clock;
            E->nswap++;
            E->swap_credit -= 1.f;
            if (g_admlog) logf_("adm issue swap pc %d l %d e %d victim %d slot %d\n", E->pass_clock, W.lid, e, ve, v);
            if (E->tm) {
                E->tm->nadmit++;
                E->tm->host_bytes += expert_bytes(XF_FP4);   // the D2H write (the H2D read is counted at its issue)
            }
            continue;
        }
        if (W.dyn_e[v] >= 0) {   // invalidate the victim in stream order, before the copy may overwrite it
            const int ve = W.dyn_e[v];
            if (E->dyn_fp4) {
                set_slot(E, W, ve, -1);
                W.inpool[ve] = 0;
            } else {
                set_pslot(E, W, ve, -1);
            }
            W.dyn_e[v] = -1;
        }
        if (nv && ngg) {   // [dsv4-rel-ram]
            XJob& J = c.xj[jf];
            J.prep = [](XJob* j) { gg_repack_expert((const Engine*)j->ctx, j->pl, j->pe, j->buf); };
            J.ctx = E;
            J.pl = W.lid;
            J.pe = e;
            J.state.store(1, std::memory_order_release);
            E->xr.push(&J);
            c.nv_credit -= 1.f;   // review rel L1: a re-pack reads the file too (page cache or NVMe): charged like nv
            W.pend_job[v] = jf;
            W.pend_t[v] = E->pass_clock;
            W.pend_e[v] = e;
            if (E->tm) {
                E->tm->nadmit++;
                E->tm->host_bytes += 2.0 * expert_bytes(pf);
            }
            continue;
        }
        if (nv) {
            XJob& J = c.xj[jf];
            J.prep = nullptr;
            std::string px = "layers." + std::to_string(W.lid) + ".ffn.experts." + std::to_string(e) + ".";
            size_t bo = 0;
            int j = 0;
            bool nofile = false;
            for (const char* wn : {"w1", "w3", "w2"})
                for (const char* kn : {".weight", ".scale"}) {
                    if (nofile) continue;
                    const TensorInfo& t = E->stf.get(px + wn + kn);
                    size_t off = 0;
                    std::string path = E->stf.file_of(t.data, &off);
                    auto it = E->xfd.find(path);
                    if (it == E->xfd.end()) {
                        int fd = open(path.c_str(), O_RDONLY | O_DIRECT);
                        if (fd < 0) {   // review r6 M3: no O_DIRECT here (tmpfs, FUSE): buffered reads, else no admissions
                            fprintf(stderr, "warning: O_DIRECT open %s: %s; buffered reads\n", path.c_str(), strerror(errno));
                            fd = open(path.c_str(), O_RDONLY);
                        }
                        if (fd < 0) {
                            fprintf(stderr, "warning: cannot open %s: NVMe admissions off\n", path.c_str());
                            E->nv_off = true;
                            nofile = true;   // review r7 L10: the slot stays free; the layer's RAM admissions go on
                            continue;
                        }
                        it = E->xfd.emplace(path, fd).first;
                    }
                    J.fd[j] = it->second;
                    J.off[j] = off;
                    J.len[j] = (int)t.nbytes;
                    J.boff[j] = bo;
                    bo += ((off + t.nbytes + 4095) & ~(size_t)4095) - (off & ~(size_t)4095);
                    j++;
                }
            if (nofile) continue;
            DCHECK(bo <= XJ_BYTES, "expert bounce %zu", bo);
            J.state.store(1, std::memory_order_release);
            E->xr.push(&J);
            c.nv_credit -= 1.f;
            W.pend_job[v] = jf;
            W.pend_t[v] = E->pass_clock;
            if (g_admlog) logf_("adm issue nv pc %d l %d e %d slot %d\n", E->pass_clock, W.lid, e, v);
            W.pend_e[v] = e;
            if (E->tm) {
                E->tm->nadmit++;
                E->tm->host_bytes += 2.0 * expert_bytes(XF_FP4);   // DMA into the bounce buffer, then out of it
            }
            continue;
        }
        Card& sc = E->dyn_fp4 ? E->cards[gs_card(W.dpool[v])] : pool_card(E, c, W.dpool[v]);   // R9 / R16: the slot's card
        DevGuard dg(sc.dev);
        const size_t PB = expert_bytes(pf);
        uint8_t* dst = E->dyn_fp4 ? slot_ptr(E, W.dpool[v]) : pool_slot_ptr(E, c, W.lid, W.dpool[v]);
        // [d14-200-i1-link] an expert held in a link-lane ring slot: VRAM -> VRAM (no host read), else the host copy
        const bool lkv = !E->dyn_fp4 && lk_adm(E, W, e, sc, dst, PB, W.pend_ev[v]);
        if (!lkv) {
        DCK(cudaEventRecord(sc.ev_dyn, sc.est));
        DCK(cudaStreamWaitEvent(sc.cp, sc.ev_dyn, 0));
        DCK(cudaMemcpyAsync(dst, W.hx[e], PB, cudaMemcpyHostToDevice, sc.cp));
        if (!E->dyn_fp4) gq8_in(E, W.lid, sc, dst, sc.cp, "W10 admission", W.hx[e]);   // [d14-200-i2a-wire]
        DCK(cudaEventRecord(W.pend_ev[v], sc.cp));
        }
        W.pend_e[v] = e;
        W.pend_job[v] = -1;   // review rel H1 (guard): a host-copy admission never inherits a stale re-pack job
        W.pend_t[v] = E->pass_clock;
        if (g_admlog) logf_("adm issue %s pc %d l %d e %d slot %d\n", lkv ? "vram" : "ram", E->pass_clock, W.lid, e, v);
        if (E->tm) {
            E->tm->nadmit++;
            if (!lkv) E->tm->host_bytes += PB;
        }
    }
}

static int pred_pick(Engine* E, Layer& W, int l, int R, CpuJob* xs, std::vector<int>& pref,
                     const volatile int* hp, int nmax) {
    int ce[PRED_STRIDE], cn[PRED_STRIDE], m = 0;
    if (!hp) hp = E->hpred;
    if (nmax < 0) nmax = E->o.prefetch;
    for (int i = 0; i < R * TOPK; i++) {
        int e = hp[l * PRED_STRIDE + i];
        if (e < 0 || e >= NE || W.h_slot[e] >= 0 || W.h_dslot[e] >= 0 || !W.hx[e]) continue;
        int j = 0;
        while (j < m && ce[j] != e) j++;
        if (j == m) { ce[m] = e; cn[m++] = 0; }
        cn[j]++;
    }
    int nx = 0;
    while (nx < nmax && nx < TOPK) {   // stable: ties keep the order of first use (row 0 first)
        int b = -1;
        for (int j = 0; j < m; j++)
            if (cn[j] > 0 && (b < 0 || cn[j] > cn[b])) b = j;
        if (b < 0) break;
        xs[nx++] = {W.hx[ce[b]], (uint8_t)W.hfmt[ce[b]], 0, 0.f};
        pref.push_back(ce[b]);
        cn[b] = 0;
    }
    return nx;
}
