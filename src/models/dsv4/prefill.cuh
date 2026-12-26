// DSV4 engine: prefill(). Lines 12368-12518 of src/dsv4/dsv4.cu before the R5 split.
// Holds: prefill.
// A piece of engine.cu, included there inside namespace dsv4 after memory_borrow.cuh; not a standalone header.
static void vram_guard(Engine* E, bool force);   // [dsv4-vram-headroom] (memory_guard.cuh)
int prefill(Engine* E, const std::vector<int>& ids, std::vector<float>* nll, std::vector<int>* am_all, int follow) {
    follow = std::max(0, follow);
    // [dsv4-xcall] a pending held state continues only through a coned prefill of >= xcone_need() rows (this call + the
    // rows later calls still feed); else it is completed first
    if (E->pos < E->xpend_until && (nll || !E->o.dump.empty() || E->pos + ids.size() + (size_t)follow < (size_t)E->xpend_until))
        xcone_flush(E, "short continuation");
    g_instr_ms = 0;
    E->sv_pass = -1;   // [dsv4-srv-stop]
    E->cap_cancel.store(true, std::memory_order_release);   // review r19 L2: cancel a pending capture, do not finish it
    cap_wait(E);
    kv_reserve(E, E->pos + (int)ids.size());   // [dsv4-rel4-p2]
    vram_guard(E, true);   // [dsv4-vram-headroom] after the context growth: the prefill's lazy allocations need free VRAM
    int out = -1;
    E->dump_step = -1;
    // [dsv4-pf-pprof]: prefill profile (opt-in), chunked prompts only (a short prompt runs on the decode path)
    if (g_pprof > 0 && (int)ids.size() > E->o.small_prefill && E->o.dump.empty()) pf_begin(E, (int)ids.size());
    auto pf_t0 = clk::now();
    // short prompts: rows of MAXR through the decode path (hot experts on the GPU, cold on the CPU lane) instead of
    // streaming every touched cold expert over PCIe (a 15-token prompt streamed ~68 GB: 1.25 s)
    auto pick_step = [&]() {
    int step = (int)ids.size() <= E->o.small_prefill && E->o.dump.empty() ? MAXR : E->o.chunk;   // review r4 M6
    // R9 borrowing (review r9 M2): the carve sized by this prompt; not evictable (H1 check): rows of MAXR this time
    // review r20 L3: a prompt of <= MAXR rows runs on the decode path anyway: no borrow (it was restored at once)
    {
    const auto tb = clk::now();
    if (step > MAXR && (int)ids.size() > MAXR && (E->borrow || E->gborrow) && !E->cards[0].big &&
        !borrow_ws(E, true, (int)std::min<size_t>(ids.size(), (size_t)E->o.chunk)))
        step = MAXR;
    if (pf_on()) g_pf.borrow_on += ms_since(tb);
    }
    bool allbig = true;
    for (auto& c : E->cards) allbig &= c.big;
    if (step > MAXR && !allbig) step = MAXR;   // review r19 M1: no chunk buffers (degraded load): rows of MAXR
    if (E->cards[0].big && E->borrow_rows) step = std::min(step, E->borrow_rows);
    return step;
    };
    int step = pick_step();
    bool aborted = false;   // [srv-disconnect]
    size_t ab_at = 0;
    // [dsv4-xcall] rows of MAXR (no cone; review M1: also a call of <= MAXR rows): the pending state completed first
    if (E->pos < E->xpend_until && (step <= MAXR || (int)ids.size() <= MAXR)) {
        xcone_flush(E, step <= MAXR && (int)ids.size() > MAXR ? "no chunk buffers" : "rows of MAXR");
        kv_reserve(E, E->pos + (int)ids.size());
        // xcall review L2: the flush's prefill ran a profile of its own (this call's starts again here) and released
        // the held K/V in its reset: this call's borrow is tried once more
        if (g_pprof > 0 && (int)ids.size() > E->o.small_prefill && E->o.dump.empty()) {
            pf_begin(E, (int)ids.size());
            pf_t0 = clk::now();   // review rel9 L5: the total without the flush
        }
        if (step <= MAXR && (int)ids.size() > MAXR) step = pick_step();
    }
    for (size_t s0 = 0; s0 < ids.size(); s0 += step) {
        // [srv-disconnect] the client left: stop before this chunk (the latency is one chunk, not the whole prompt)
        if (E->pf_abort && __atomic_load_n(E->pf_abort, __ATOMIC_ACQUIRE)) {
            aborted = true;
            ab_at = s0;
            break;
        }
        int n = (int)std::min<size_t>(step, ids.size() - s0);
        // review r19 M2: a final chunk of <= MAXR rows runs on the decode path: give the borrowed slots back first (their
        // experts would go to the CPU lane: inexact vs no borrowing, and slower)
        if (n <= MAXR && E->borrow_rows && (E->borrow || E->gborrow)) borrow_ws(E, false);
        DCHECK(E->pos + n <= E->o.maxctx, "context %d > maxctx %d", E->pos + n, E->o.maxctx);
        for (int i = 0; i < n; i++) DCHECK((ids[s0 + i] >= 0 && ids[s0 + i] < V) || ids[s0 + i] >= IMG_TOKEN, "token id %d", ids[s0 + i]);
        E->toks.insert(E->toks.end(), ids.begin() + s0, ids.begin() + s0 + n);
        for (int i = (int)E->toks.size() - n; i < (int)E->toks.size(); i++) DCHECK(E->toks[i] < IMG_TOKEN || E->images.row(E->toks.data(), i), "position %d is of an image whose rows are not here", i);   // [dsv4-images]
        auto tf = clk::now();
        if (pf_on()) g_pf.nchunk++;
        E->cone_ok = !nll && E->o.dump.empty();   // [dsv4-pf15-cone] teacher-forced rows / layer dumps need every row (review L3)
        // [dsv4-ctx2-xcone] a chunk followed (in this call) by at least XCONE_NEED more rows: layers 21-39 read none of
        // its rows (the last chunk's cone at layer 21 starts past them with a zeroed window), so it stops after layer
        // 20's K/V; no head row, no drafter window (the last chunk writes both)
        const bool lo = E->cone_ok && E_cone && !E_xcone_off && n > MAXR && ids.size() + (size_t)follow - (s0 + n) >= (size_t)xcone_need();
        E->cone_lo = lo;
        forward(E, E->pos, n);
        E->cone_ok = false;
        E->cone_lo = false;
        E->xcone_prev = lo;
        if (lo) {
            if (pf_on()) g_pf.fwd += ms_since(tf);
            E->cone_min = std::max(E->cone_min, E->pos + n);   // review ctx1 L2: layers 21-39 hold none of these rows
            E->pos += n;
            E->xpend_until = E->pos + xcone_need();   // [dsv4-xcall] review M1
            continue;
        }
        const int nr = E->fwd_rows;   // rows the last card holds (the last one = the chunk's last position)
        if (pf_on()) { g_pf.fwd += ms_since(tf); tf = clk::now(); }
        if (E->dspark) {
            draft_window(E);   // the captured tail of this chunk (last <= 128 positions)
            g_dn = -1;         // R22 drafter profile: not a draft call
            E->have_draft = false;
        }
        if (pf_on()) { g_pf.draft += ms_since(tf); tf = clk::now(); }
        if (nll) {
            std::vector<int> tgt(n), am(n);
            std::vector<float> nl(n);
            for (int i = 0; i < n; i++) tgt[i] = s0 + i + 1 < ids.size() ? ids[s0 + i + 1] : 0;
            head_rows(E, 0, n, am.data(), tgt.data(), nl.data());
            nll->insert(nll->end(), nl.begin(), nl.end());
            if (am_all) am_all->insert(am_all->end(), am.begin(), am.end());
            out = am[n - 1];
        } else {
            head_rows(E, nr - 1, 1, &out, nullptr, nullptr);
        }
        if (pf_on()) {
            g_pf.head += ms_since(tf);
            tf = clk::now();
            Card& cl = E->cards.back();
            pf_rec(E, (int)E->cards.size() - 1, 0, cl.st, -1, PK_TAIL);
        }
        E->pos += n;
        if (n > MAXR) ring_sync(E);
        if (pf_on()) g_pf.ring += ms_since(tf);
        static const bool pfh = getenv("DSV4_PFHASH") != nullptr;   // [dsv4-pf] exactness check: prompt-end state hash
        if (pfh) {
            Card& cl = E->cards.back();
            DevGuard dg(cl.dev);
            DCK(cudaDeviceSynchronize());
            const auto th = clk::now();   // [dsv4-pf6-net]: the hash's D2H + host loop, reported apart (after the sync: review pf6 L1)
            std::vector<uint32_t> hb((size_t)nr * HC * D);   // [dsv4-pf15-cone]: the rows held (all rows without the cone)
            DCK(cudaMemcpy(hb.data(), cl.h, hb.size() * 4, cudaMemcpyDeviceToHost));
            uint64_t h = 1469598103934665603ull, hl = h;
            for (size_t i = 0; i < hb.size(); i++) { h ^= hb[i]; h *= 1099511628211ull; }
            for (size_t i = (size_t)(nr - 1) * HC * D; i < hb.size(); i++) { hl ^= hb[i]; hl *= 1099511628211ull; }
            logf_("pfhash chunk at %d, %d rows: h all rows %016llx, last row %016llx, first token %d%s\n", E->pos - n, n,
                  (unsigned long long)h, (unsigned long long)hl, out, nr < n ? " (cone: rows held only)" : "");   // review pf15c L2
            g_instr_ms += ms_since(th);
        }
    }
    {
    const auto tb = clk::now();
    if (E->cards[0].big && (E->borrow || E->gborrow)) borrow_ws(E, false);
    if (pf_on()) {
        g_pf.borrow_off += ms_since(tb);
        const long long td = E->egr.tdone_ns.load();
        if (td) g_pf.egdone = (td - std::chrono::duration_cast<std::chrono::nanoseconds>(g_pf.h0.time_since_epoch()).count()) / 1e6;
        const auto te = clk::now();
        pf_end(E, ms_since(pf_t0));
        g_instr_ms += ms_since(te);
    }
    }
    if (g_seedtier) {   // [d14-200-seedtier] (after the borrowed slots came back)
        if (aborted) st_call_end(E);   // review L3: the next call's counters start clean
        else st_end(E, (int)ids.size());
    }
    if (aborted) {   // [srv-disconnect] (the chunk workspace is back above; the caller resets the partial sequence)
        logf_("prefill cancelled after %zu of %zu rows (the client left)\n", ab_at, ids.size());
        throw PrefillAborted("prefill cancelled");
    }
    if (E->snap_req >= 0) snap_finish(E);   // [dsv4-srv-pesnap]
    return out;
}

