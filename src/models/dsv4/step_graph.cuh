// DSV4 engine: R10 whole-step decode graph. Lines 11474-11734 of src/dsv4/dsv4.cu before the R5 split.
// Holds: enq_layer, cap_step, cap_inst, cap_wait, eg_stage, decode_graph.
// A piece of engine.cu, included there inside namespace dsv4 after step_layer.cuh; not a standalone header.
// ---------------------------------------------------------------- R10 whole-step decode graph
// One CUDA graph per decode step over the cards (multi-device capture from card 0's stream): embedding H2D, the 40
// layers (attention split, expert split, LL12 exchanges, predictor side streams, lane handshakes on mapped flags),
// output head split and argmax D2H. Host-side work of a step runs at the boundary on the decode thread: the embedding
// row into pinned memory, Engram rows (NVMe, staged after the launch; the graph waits for a mapped flag), tier updates
// (dyn_apply), and the lane as before. The graph of step s + 1 is captured while step s runs (enqueue thread); its
// per-step parameters (position, tags, seq, compressor offsets, grids) come from the capture and go into the exec of
// its parity through cudaGraphExecUpdate (instantiate when the topology changed).
static void enq_layer(Engine* E, int l, int s, int n, int* selk) {
    Layer& W = E->L[l];
    Card& c = E->cards[W.card];
    DCK(cudaSetDevice(c.dev));
    if (l == c.l0 && W.card > 0 && tl_cap) {   // per-card graphs: the hand-off as LL12 words (no cross-card event)
        Card& p = E->cards[W.card - 1];
        const unsigned tag = (E->xseq * 64u + (unsigned)l) * 8u + 6u;
        const int ldc = E->o.maxctx / CAND_BS + 1;
        XSeg g1p = xseg({{p.h, HC * D, HC * D, 0, -1}, {p.pre, HC, HC, 0, -1}, {p.sel, ITOPK, ITOPK, 0, -1}});
        XSeg g2p = xseg({{p.cand, (ldc + 3) / 4, (ldc + 3) / 4, 0, -1}});
        {
            DevGuard dg(p.dev);
            xlog(p, "before the hand-off push", tag);
            xpush(p, g1p, 1, c.rxh, nullptr, tag);
            xpush(p, g2p, 1, c.rxc, nullptr, tag);
        }
        xpull2(c, xseg({{c.h, HC * D, HC * D, 0, -1}, {c.pre, HC, HC, 0, -1}, {c.sel, ITOPK, ITOPK, 0, -1}}), c.rxh,
               xseg({{c.cand, (ldc + 3) / 4, (ldc + 3) / 4, 0, -1}}), c.rxc, 1, tag);
        xlog(c, "hand-off pull", tag);
        layer_fwd(E, l, s, n, selk);
        return;
    }
    if (l == c.l0 && W.card > 0) {
        Card& p = E->cards[W.card - 1];
        DCK(cudaEventRecord(p.ev, p.st));
        DCK(cudaStreamWaitEvent(c.st, p.ev, 0));
        hand_off(E, c, p, n);
        DCK(cudaEventRecord(c.ev, c.st));
        DCK(cudaStreamWaitEvent(p.st, c.ev, 0));
    }
    layer_fwd(E, l, s, n, selk);
}
static void head_gemv(Engine* E, const float* x, int m, bool draft = false);
// capture the step at position s (token row from E->h_emb) into gs[s & 1]; host state of the step (compressor offsets)
// is computed and then restored: decode commits it at the launch
static void cap_step(Engine* E, int s, bool async) {
    Engine::GSlot& G = E->gs[s & 1];
    const int NC = (int)E->cards.size();
    G.ready = false;
    for (int k = 0; k < NC; k++)
        if (G.pend[k]) {
            DCK(cudaGraphDestroy(G.pend[k]));
            G.pend[k] = nullptr;
        }
    for (int i = 0; i < 4; i++) { G.tc0[i] = E->tc[i]; G.tn0[i] = E->tail_n[i]; }
    G.s = s;
    G.nfwd = E->nfwd;
    E->cseq = E->seq + 1;
    G.seq = E->cseq;
    tl_cap = true;
    for (auto& c : E->cards) { std::swap(c.st, c.cst); std::swap(c.st2, c.cst2); }
    // one capture per card (no cross-card events in the decode path: hand-off, head and exchanges are device words)
    for (auto& c : E->cards) {
        DevGuard dg(c.dev);
        DCK(cudaStreamBeginCapture(c.st, cudaStreamCaptureModeRelaxed));
    }
    Card& c0 = E->cards[0];
    DCK(cudaSetDevice(c0.dev));
    E->xseq++;
    if (E_embm_off) DCK(cudaMemcpyAsync(c0.d_embrow, E->h_emb, (size_t)D * 2, cudaMemcpyHostToDevice, c0.st));
    k_embed<<<cdiv((size_t)D, 256), 256, 0, c0.st>>>(E_embm_off ? c0.d_embrow : E->h_emb, 1, c0.h, c0.pre);   // R17
    E->ra_on = true;
    E->ra_R = 1;
    int selk = 0;
    bool cancelled = false;
    for (int l = 0; l < NL; l++) {
        if (async && E->cap_cancel.load(std::memory_order_acquire)) { cancelled = true; break; }
        enq_layer(E, l, s, 1, &selk);
    }
    if (!cancelled) {   // head split: x to the other cards as LL12 words, their rows written into the last card's logits, then a flag
        Card& c = E->cards.back();
        const int last = NC - 1;
        const unsigned tag = (E->xseq * 64u + 63u) * 8u + 1u;
        DCK(cudaSetDevice(c.dev));
        float* xx = c.f32tmp2;
        k_hc_pre<<<cdiv((size_t)D, 256), 256, 0, c.st>>>(c.h, c.pre, 1, xx);
        rms(c.st, xx, D, E->fnorm, xx, D, 1, D);
        if (E->hsplit) {
            // (R10-9: plain remote logits stores + a flag were not ordered over PCIe: a stale slice now and then; each peer
            // reduces its slice to (max, index) and sends one LL12 word instead)
            PeerDst dst;
            for (int k = 0; k < last; k++) dst.add(E->cards[k].rxx);
            xpush_all(c, xseg({{xx, D, D, 0, -1}}), 1, dst, tag);
            for (int k = 0; k < last; k++) {
                Card& pk = E->cards[k];
                DevGuard dg(pk.dev);
                xpull(pk, xseg({{pk.d_hx, D, D, 0, -1}}), 1, pk.rxx, tag);
                const int N = E->hr[k + 1] - E->hr[k];
                if (E->head_qk[k].sq) linq(pk, E->head_qk[k], pk.d_hx, D, 1, pk.d_logits + E->hr[k], V);   // [dsv4-rel-q8]
                else k_gemv_bf16<1><<<cdiv(N, 8), 256, 0, pk.st>>>(E->head_k[k], N, D, pk.d_hx, D, pk.d_logits + E->hr[k], V);
                k_argmax_put<<<1, 1024, 0, pk.st>>>(pk.d_logits, E->hr[k], E->hr[k + 1], c.rxx + 1 + k, tag + 1);
                xgate_push(pk, c.rxx + 1 + k, tag + 1);
            }
            const int N = V - E->hr[last];
            if (E->head_qk[last].sq) linq(c, E->head_qk[last], xx, D, 1, c.d_logits + E->hr[last], V);
            else k_gemv_bf16<1><<<cdiv(N, 8), 256, 0, c.st>>>(E->head_k[last], N, D, xx, D, c.d_logits + E->hr[last], V);
            if (last <= 2) {   // [dsv4-pd2] NC=2 (last == 1): one peer; c.rxx + 2 is never written then, and ll_wait
                               // on it would never return -- pass nullptr (the kernel skips it)
                k_argmax_comb<<<1, 1024, 0, c.st>>>(c.d_logits, E->hr[last], V, c.rxx + 1, last > 1 ? c.rxx + 2 : nullptr, tag + 1, c.d_tok);
            }
            else for (int k = 0; k < last; k++) xgate_pull(c, c.rxx + 1 + k, tag + 1);
            if (last > 2) k_argmax_comb_n<<<1, 1024, 0, c.st>>>(c.d_logits, E->hr[last], V, c.rxx + 1, last, tag + 1, c.d_tok);
        } else {
            head_gemv(E, xx, 1);
            k_argmax<<<1, 1024, 0, c.st>>>(c.d_logits, V, c.d_tok);
        }
        DCK(cudaMemcpyAsync(E->h_tok, c.d_tok, 4, cudaMemcpyDeviceToHost, c.st));
    }
    cudaGraph_t g[MAXCARDS] = {};
    for (int k = 0; k < NC; k++) {
        Card& c = E->cards[k];
        DevGuard dg(c.dev);
        DCK(cudaStreamEndCapture(c.st, &g[k]));
    }
    for (auto& c : E->cards) { std::swap(c.st, c.cst); std::swap(c.st2, c.cst2); }
    tl_cap = false;
    for (int i = 0; i < 4; i++) {
        G.tc1[i] = E->tc[i];
        G.tn1[i] = E->tail_n[i];
        E->tc[i] = G.tc0[i];
        E->tail_n[i] = G.tn0[i];
    }
    if (cancelled) {   // R19: a partial capture: nothing launched, the slot stays not ready
        for (int k = 0; k < NC; k++)
            if (g[k]) DCK(cudaGraphDestroy(g[k]));
        E->g_cancel++;
        return;
    }
    for (int k = 0; k < NC; k++) {
        DevGuard dg(E->cards[k].dev);
        bool ok = false;
        if (G.ex[k]) {
            cudaGraphExecUpdateResultInfo info;
            const cudaError_t ue = cudaGraphExecUpdate(G.ex[k], g[k], &info);
            ok = ue == cudaSuccess;
            // review r10 L7: only a refused update (topology / node change) falls back to instantiation
            DCHECK(ok || ue == cudaErrorGraphExecUpdateFailure, "graph update card %d: %s", k, cudaGetErrorString(ue));
            if (!ok) cudaGetLastError();
        }
        if (ok) {
            E->g_upd++;
            DCK(cudaGraphDestroy(g[k]));
            if (async && !E_gup_off) DCK(cudaGraphUpload(G.ex[k], E->cards[k].est));   // behind the running step: the launch
                                                                                     // then only submits
        } else if (async) {
            G.pend[k] = g[k];   // topology changed (e.g. the attention split count): instantiate at the boundary
        } else {
            if (G.ex[k]) DCK(cudaGraphExecDestroy(G.ex[k]));
            DCK(cudaGraphInstantiate(&G.ex[k], g[k], 0));
            E->g_inst++;
            DCK(cudaGraphDestroy(g[k]));
        }
    }
    G.ready = true;
}
static void cap_inst(Engine* E, Engine::GSlot& G) {   // decode thread, no step graph running
    for (size_t k = 0; k < E->cards.size(); k++) {
        if (!G.pend[k]) continue;
        DevGuard dg(E->cards[k].dev);
        if (G.ex[k]) DCK(cudaGraphExecDestroy(G.ex[k]));
        DCK(cudaGraphInstantiate(&G.ex[k], G.pend[k], 0));
        DCK(cudaGraphDestroy(G.pend[k]));
        G.pend[k] = nullptr;
        E->g_inst++;
    }
}
static void cap_wait(Engine* E) {   // the capture job given to the enqueue thread is done
    if (!E->cap_pending) return;
    // (forward() sets cap_cancel first: a speculative capture then stops at its next layer)
    hspin(E, (const volatile int*)&E->enq_done, 1, "step graph capture");
    std::atomic_thread_fence(std::memory_order_acquire);
    E->cap_pending = false;
    E->cap_spec = false;   // review r19 L1: a waited-for capture is no longer the speculative one
}
// Engram rows of the step's token (both layers) into the pinned staging, then the flags the graph waits on
static void eg_stage(Engine* E, int seq) {
    E->egr.wait();
    for (int li = 0; li < 2; li++)
        for (int j = 0; j < 24; j++)
            memcpy(E->h_egrows + ((size_t)li * 24 + j) * 264, E->h_egraw + (size_t)E->eg_map[(size_t)li * 24 + j] * 264, 264);
    std::atomic_thread_fence(std::memory_order_release);
    for (int li = 0; li < 2; li++) E->egflag[li * 16] = seq;
}
// one decode step through the step graph; returns the greedy token
static double g_gb[5] = {};   // R10 boundary timers (ms summed): entry -> launch, launch, Engram staging, lane loop, head wait
static long g_gbn = 0;
static int decode_graph(Engine* E, int t) {
    const int s = E->pos;
    auto tb0 = clk::now();
    static const bool dbg = getenv("DSV4_GDBG") != nullptr;
    if (dbg) logf_("graph step pos %d seq %d t %.3f\n", s, E->seq, std::chrono::duration<double>(clk::now().time_since_epoch()).count());
    emb_row(E, t, E->h_emb);   // read in place by the graph's k_embed (R17); the previous
    // step's head wait ordered the previous step's k_embed before this write
    eg_prefetch(E, s, 1);
    cap_wait(E);
    Engine::GSlot& G = E->gs[s & 1];
    bool same = G.ready && G.s == s && G.nfwd == E->nfwd && G.seq == E->seq + 1;
    for (int i = 0; i < 4 && same; i++) same = G.tc0[i] == E->tc[i] && G.tn0[i] == E->tail_n[i];
    if (!same) cap_step(E, s, false);   // first step after a prefill, or the state changed: capture here
    else cap_inst(E, G);
    if (E->o.dyn && !E->dyn_early)
        for (int l = 0; l < NL; l++) {
            Layer& W = E->L[l];
            Card& c = E->cards[W.card];
            DevGuard dg(c.dev);
            dyn_apply(E, c, W);
        }
    E->dyn_early = false;
    for (int i = 0; i < 4; i++) { E->tc[i] = G.tc1[i]; E->tail_n[i] = G.tn1[i]; }
    E->seq = G.seq;
    G.ready = false;
    g_rec_s = s;
    auto tb1 = clk::now();
    for (int k = 0; k < (int)E->cards.size(); k++) {   // each card's graph on its own eager stream (tier updates
        DevGuard dg(E->cards[k].dev);                        // of that card stay in stream order around it)
        // R19 (review r18 N1): cap_wait above restored st from the capture swap, so st == est here and the eager work
        // queued since the last graph (drafter window, rollback copies, tier work) precedes the launch in stream order
        DCHECK(E->cards[k].st == E->cards[k].est, "card %d: st != est at the graph launch", k);
        DCK(cudaGraphLaunch(G.ex[k], E->cards[k].est));
    }
    auto tb2 = clk::now();
    // the next step's graph is captured while this one runs
    if (s + 1 < E->o.maxctx) {
        E->enq_job = [E, s] { cap_step(E, s + 1, true); };
        E->cap_cancel.store(false, std::memory_order_release);   // (R19: only an eager forward cancels)
        E->enq_done.store(0, std::memory_order_relaxed);
        E->cap_pending = true;
        E->enq_go.fetch_add(1, std::memory_order_release);
        E->enq_go.notify_one();
    }
    auto tb3 = clk::now();
    lk_pass(E, s, 1);   // [d14-200-i1-link]
    for (int l = 0; l < NL; l++) {
        moe_process(E, l);
        if (l == 0) eg_stage(E, E->seq);   // (first Engram layer is 1: the NVMe wait hides behind layer 0)
    }
    if (E->o.dyn && !E_eapp_off) {   // the next step's tier apply while the head runs (its table writes queue behind
        for (int l = 0; l < NL; l++) {   // this step's graph on every card, before the next launch)
            Layer& W = E->L[l];
            Card& c = E->cards[W.card];
            DevGuard dg(c.dev);
            dyn_apply(E, c, W, 1);
        }
        E->dyn_early = true;
    }
    auto tb4 = clk::now();
    {
        NvR nh("head wait");
        DCK(cudaStreamSynchronize(E->cards.back().est));
    }
    auto tb5 = clk::now();
    auto dd = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    g_gb[0] += dd(tb0, tb1); g_gb[1] += dd(tb1, tb2); g_gb[2] += dd(tb2, tb3); g_gb[3] += dd(tb3, tb4); g_gb[4] += dd(tb4, tb5);
    g_gbn++;
    DCK(cudaSetDevice(E->cards.back().dev));
    if (g_htrace != -1 && (g_htrace == -2 || s == g_htrace) && g_hh)
        for (int l = 0; l < NL; l++)
            logf_("htrace pos %d layer %2d h %016llx lane-in %016llx lane-out %016llx ids %d %d %d %d %d %d\n", s, l, g_hh[l],
                  g_lx[l], g_ly[l], g_lid[l][0], g_lid[l][1], g_lid[l][2], g_lid[l][3], g_lid[l][4], g_lid[l][5]);
    return *(volatile int*)E->h_tok;
}

