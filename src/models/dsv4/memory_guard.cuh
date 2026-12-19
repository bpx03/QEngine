// DSV4 engine: host memory guard. Lines 13339-13416 of src/dsv4/dsv4.cu before the R5 split.
// Holds: mem_guard, vram_guard.
// A piece of engine.cu, included there inside namespace dsv4 after kv_seq.cuh; not a standalone header.
// memory guard (decode thread, between steps): when MemAvailable falls below 8 GiB (other processes or our growth),
// the K/V host cache goes first, then the DSV4_SPARSE w2T arena (sp_shed: dense lane reads for those experts), then
// the host copies of resident pool experts are freed (they stay in VRAM as static experts, admissions over them stop) until 12 GiB are free again, before the kernel's OOM killer has to act. Safe here: the lane is idle, the
// prefetch only reads cold experts, pending admissions read the admitted expert's copy, not these.
static void vram_guard(Engine* E, bool force);
static bool vg_in_tail(const Engine* E, const Layer& W, int g);   // [dsv4-vram-headroom] (below)
static void mem_guard(Engine* E, bool force) {
    if (!force) vram_guard(E, false);   // [dsv4-vram-headroom] decode cadence (its own counter; not at the load's end)
    if (!force && ++E->guard_t < 32) return;
    E->guard_t = 0;
    static const double lo = getenv("DSV4_GUARD_GIB") ? atof(getenv("DSV4_GUARD_GIB")) : 8.0, hi = lo + 4.0;
    double av = mem_avail_gib();
    // review r13 M2: with the swap tier the free homes are the first thing to give back (own allocations, down to a
    // floor that keeps the tier moving); the latch only holds while no such home is left
    const size_t HFLOOR = 8;
    auto own_homes = [&] {
        size_t n = 0;
        for (auto& h : E->hfree) n += h.second;
        return n;
    };
    if (E->guard_empty && own_homes() > HFLOOR) E->guard_empty = false;
    if (av >= 0 && av < lo && E->kvfree_b) {   // review rel5 M1: the K/V host cache goes before any expert copy
        logf_("memory guard: MemAvailable %.2f GiB: K/V host cache released (%.2f GiB)\n", av, E->kvfree_b / 1073741824.0);
        kvh_trim(E, 0);
        av = mem_avail_gib();
    }
    // R8 review M4 (merge review M1): the S1 w2T arena (DSV4_SPARSE) next, before any expert copy: its experts go back to
    // the dense lane reads (exact path, more bytes per token), the pages to the kernel; the lane is idle here
    if (av >= 0 && av < lo && E->sp && E->sp->ncov > 0) {
        const int n0 = E->sp->ncov;
        const size_t got = sp_shed(E->sp->ent, E->sp->ncov, E->sp->w2t, E->sp->arena, (size_t)((hi - av) * 1073741824.0));
        av = mem_avail_gib();
        logf_("memory guard: DSV4_SPARSE w2T arena: %d of %d experts released (%.2f GiB; dense lane reads for them; %d "
              "of %zu still covered), MemAvailable %.2f GiB\n", n0 - E->sp->ncov, n0, got / 1073741824.0, E->sp->ncov,
              E->sp->ent.size(), av);
    }
    if (av < 0 || av >= lo || E->guard_empty) return;
    logf_("WARNING memory guard: MemAvailable %.2f GiB < %.1f GiB: dropping host copies of resident pool experts\n", av, lo);
    int nd = 0, nh = 0;
    double freed = 0;
    size_t nown = own_homes();
    double hfreed = 0;
    for (size_t j = E->hfree.size(); j-- > 0 && av < hi && nown > HFLOOR;) {
        if (!E->hfree[j].second) continue;   // arena slices cannot be freed one by one
        host_free(E->hfree[j].first);
        E->hfree.erase(E->hfree.begin() + j);
        nown--;
        hfreed += expert_bytes(XF_FP4);
        if (++nh % 16 == 0) av = mem_avail_gib();
    }
    if (nh || !E->hfree.empty())   // re-review N4 / R1: homes apart from copies; slice homes cannot be given back
        logf_("memory guard: %d free swap homes released (%.2f GiB); free homes left %zu own + %zu arena slices (not "
              "releasable)\n", nh, hfreed / 1073741824.0, nown, E->hfree.size() - nown);
    av = mem_avail_gib();
    int ntail = 0;   // review r20 L4: copies kept because their slot is in the borrowable tail (logged)
    for (int l = 0; l < NL && av < hi; l++) {
        Layer& W = E->L[l];
        if (W.own.empty() || W.inpool.empty()) continue;
        for (size_t j = 0; j < W.dyn_e.size() && av < hi;) {
            int e = W.dyn_e[j];
            // review r16 M1: the M23 pool (non-FP4) too: a resident expert with its own host copy gives the copy back
            // and stays static in its slot (the lane never reads a resident expert; no admission can evict it)
            const bool res = e >= 0 && (E->dyn_fp4 ? W.h_slot[e] >= 0 : W.h_dslot[e] >= 0);
            const bool cand = e >= 0 && W.pend_e[j] < 0 && W.own[e] && res && W.hx[e];
            const bool tail = (E->dyn_fp4 && in_tail(E, W.dpool[j])) || in_gtail(E, W.dpool[j]) || vg_in_tail(E, W, W.dpool[j]);
            if (cand && tail) ntail++;
            if (!cand || tail) { j++; continue; }   // review r19 H1: nor the split pool's borrowable tail
            W.dpool.erase(W.dpool.begin() + j);
            W.dyn_e.erase(W.dyn_e.begin() + j);
            W.pend_e.erase(W.pend_e.begin() + j);
            W.pend_job.erase(W.pend_job.begin() + j);
            W.pend_t.erase(W.pend_t.begin() + j);
            if (!W.pend_m.empty()) { W.pend_m.erase(W.pend_m.begin() + j); W.pend_h.erase(W.pend_h.begin() + j); }
            DCK(cudaEventDestroy(W.pend_ev[j]));
            W.pend_ev.erase(W.pend_ev.begin() + j);
            W.inpool[e] = 0;
            if (!nd) lk_quiesce(E);   // [d14-200-i1-link] no pull copy may still read a host copy freed here
            host_free((void*)W.hx[e]);
            W.hx[e] = nullptr;
            W.own[e] = 0;
            freed += expert_bytes((XFmt)W.hfmt[e]);
            nd++;
            if (nd % 16 == 0) av = mem_avail_gib();
        }
    }
    av = mem_avail_gib();
    if (!nd && !nh) E->guard_empty = true;
    logf_("memory guard: %d pool copies dropped (%.2f GiB, those slots are static now), %d kept (slot in the borrowable "
          "tail), MemAvailable %.2f GiB%s\n", nd, freed / 1073741824.0, ntail, av, nd || nh ? "" : " - nothing left to drop");
}


// [dsv4-vram-headroom] VRAM guard (decode thread, at a prefill's start and with the memory guard's cadence): a card whose
// free VRAM fell under DSV4_VRAM_FLOOR_MB (default 128; another process, e.g. a desktop, took it after the load) gives
// pool memory back to the driver, because the step path still allocates lazily (cuBLAS kernel modules and workspaces,
// streams, events) and those failures aborted the engine. With the lazy context (VMM pool) the top slots of the layers'
// loan zones are evicted (their experts run on the CPU lane, as for a context loan) and the zone chunks above them are
// unmapped and released for good (kLzLost: the slots stay out of the tier, a give-back and the tier reset skip them),
// until the card has the floor + 256 MB free. Without peer access (no lazy context) the split pool gets its own
// zones for this (vg_zones: VG_ZONE slots per layer, 2 MB handles, no loans). Otherwise only a warning.
// [dsv4-vram-headroom] pool slot g lies in a zone the VRAM guard can give back (the lazy context's loan zones, or
// without peer access the guard's own: the top VG_ZONE slots of each layer region): mem_guard keeps its copy then, so
// the chunk can still go back
static bool vg_in_tail(const Engine* E, const Layer& W, int g) {
    (void)W;
    if (!E->psplit || g < 0) return false;
    const Card& k = E->cards[gs_card(g)];
    if (!k.lz_vmm) return false;
    const int idx = gs_idx(g);
    for (int l = 0; l < NL; l++)
        if (idx >= k.ps0[l] && idx < k.ps0[l] + k.pnl[l]) return k.lz_nmax[l] > 0 && idx - k.ps0[l] >= k.pnl[l] - k.lz_nmax[l];
    return false;
}
static void vram_guard(Engine* E, bool force) {
    if (!force && ++E->vg_t < 32) return;
    E->vg_t = 0;
    const size_t flo = vram_floor();
    if (!flo) return;
    for (size_t k = 0; k < E->cards.size(); k++) {
        Card& c = E->cards[k];
        DevGuard dg(c.dev);
        size_t fr = 0, tot = 0;
        if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) { cudaGetLastError(); continue; }
        if (fr >= flo) {
            c.vg_said = false;   // (above the floor again: a later shortage is reported and handled again)
            continue;
        }
        if (c.vg_said) continue;   // review M: nothing (more) to give back: warned once, no quiesce on every call
        if (!c.lz_vmm || c.lzc.empty()) {   // (the zones: the lazy context's, or the guard's own without peer access)
            if (!c.vg_said) logf_("WARNING card %d: %.0f MB VRAM free (another process took it after the load), below the %.0f MB "
                                  "floor; no pool memory can be given back in this configuration (no lazy context): a "
                                  "later allocation may fail\n", c.dev, fr / 1048576.0, flo / 1048576.0);
            c.vg_said = true;
            continue;
        }
        const size_t want = flo + ((size_t)256 << 20) - fr;
        seq_quiesce(E);
        kv_dev_sync(E);   // nothing in flight reads or writes the pool
        int nev = 0, nrel = 0;
        const size_t got = vg_release(c, NL, want, LZG, kLzLost, [&](int l) { return lz_avail(E, c, l); },
            [&](int l) {
                if (!lz_evict_slot(E, (int)k, l, c.pnl[l] - 1 - c.lz_n[l])) return false;
                kv_dev_sync(E);   // the table update ran before the bytes leave the pool
                return true;
            },
            [&](Card::LzChunk& ch) {
                if (lzd().unmap((CUdeviceptr)(uintptr_t)c.dpool + ch.off, LZG) != CUDA_SUCCESS) {
                    cudaGetLastError();
                    return false;
                }
                lzd().release((CUmemGenericAllocationHandle)ch.h);
                return true;
            }, nev, nrel);
        if (E->lz) lz_sync_counts(E);   // (the guard's own zones: no context buffers)
        if (!nrel) {   // the zones are used up: say so once (until the card is above the floor again)
            c.vg_said = true;
            logf_("WARNING card %d: %.0f MB VRAM free, below the %.0f MB floor, and no pool memory left to give back: a later "
                  "allocation may fail\n", c.dev, fr / 1048576.0, flo / 1048576.0);
            continue;
        }
        size_t fr2 = 0;
        cudaMemGetInfo(&fr2, &tot);
        logf_("WARNING card %d: %.0f MB VRAM free (another process took it after the load): %d pool slots evicted, %d chunks "
              "(%.0f MB) given back to the driver for good; %.0f MB free now\n", c.dev, fr / 1048576.0, nev, nrel,
              got / 1048576.0, fr2 / 1048576.0);
    }
}
