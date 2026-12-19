// DSV4 engine: LM head. Lines 11735-11874 of src/dsv4/dsv4.cu before the R5 split.
// Holds: head_gemv (incl. tensor-core drafter rows), head_rows.
// A piece of engine.cu, included there inside namespace dsv4 after step_graph.cuh; not a standalone header.
// logits of rows [0, n) of the last card's final streams (rows idx) -> argmax / nll
// logits [m][V] of the normed rows x [m][5120] on the last card into its d_logits; R9 head split: the other cards get x
// (peer copy), run their rows and write them straight into the last card's buffer
// R22 [dsv4-r22-hmma]: the drafter's head rows (draft = true, m = 5) on the tensor cores; DSV4_NOHMMA=1 off
static const bool g_hmma = getenv("DSV4_NOHMMA") == nullptr;
static void head_gemv(Engine* E, const float* x, int m, bool draft) {
    Card& c = E->cards.back();
    const bool tc = draft && g_hmma && m == 5;
    HProf* hq = nullptr;   // R23 DSV4_HPROF
    if (E_hprof && !tl_cap && E->hsplit) {
        hq = &g_hp[g_hpi];
        g_hpi ^= 1;
        hp_read(*hq);   // the call before the previous one: long done
        hq->kind = draft ? 1 : 0;
        hq->m = m;
        hq->nc = (int)E->cards.size();
        for (int k = 0; k < hq->nc; k++)
            if (!hq->e[k][0]) {
                DevGuard dg(E->cards[k].dev);
                DCK(cudaEventCreate(&hq->e[k][0]));
                DCK(cudaEventCreate(&hq->e[k][1]));
            }
    }
    if (E->head_q.sq || E->head_qk[0].sq) {   // [dsv4-rel-q8]: Q8_0 head, dp4a (x int8 per 32)
        if (!E->hsplit) {
            linq(c, E->head_q, x, D, m, c.d_logits, V);
            return;
        }
        const int NCq = (int)E->cards.size(), lastq = NCq - 1;
        static const bool nohosthead = getenv("DSV4_NOHOSTHEAD") != nullptr;   // repro switch (race hunt)
        if (E->hostx && !nohosthead) {   // [dsv4-rel-hostx]: no staged peer copies (each one blocks): x to mapped host memory, read in
            // place by the other cards; their slices D2H, then H2D into the last card's logits (all async)
            if (!E->h_hx) {
                DCK(cudaHostAlloc((void**)&E->h_hx, (size_t)MAXR * D * 4, cudaHostAllocPortable | cudaHostAllocMapped));
                for (int k = 0; k < lastq; k++)
                    DCK(cudaHostAlloc((void**)&E->h_hl[k], (size_t)MAXR * (E->hr[k + 1] - E->hr[k]) * 4, cudaHostAllocPortable));
            }
            DCK(cudaMemcpyAsync(E->h_hx, x, (size_t)m * D * 4, cudaMemcpyDeviceToHost, c.st));
            DCK(cudaEventRecord(E->ev_hx, c.st));
            for (int k = 0; k < lastq; k++) {
                Card& p = E->cards[k];
                DevGuard dg(p.dev);
                DCK(cudaStreamWaitEvent(p.st, E->ev_hx, 0));
                const int N = E->hr[k + 1] - E->hr[k];
                linq(p, E->head_qk[k], E->h_hx, D, m, p.d_logits, N);
                DCK(cudaMemcpyAsync(E->h_hl[k], p.d_logits, (size_t)m * N * 4, cudaMemcpyDeviceToHost, p.st));
                DCK(cudaEventRecord(E->ev_hd[k], p.st));
            }
            linq(c, E->head_qk[lastq], x, D, m, c.d_logits + E->hr[lastq], V);
            for (int k = 0; k < lastq; k++) {
                const int N = E->hr[k + 1] - E->hr[k];
                DCK(cudaStreamWaitEvent(c.st, E->ev_hd[k], 0));
                DCK(cudaMemcpy2DAsync(c.d_logits + E->hr[k], (size_t)V * 4, E->h_hl[k], (size_t)N * 4, (size_t)N * 4, m,
                                      cudaMemcpyHostToDevice, c.st));
            }
            return;
        }
        for (int k = 0; k < lastq; k++)
            DCK(cudaMemcpyAsync(E->cards[k].d_hx, x, (size_t)m * D * 4, cudaMemcpyDefault, c.st));
        DCK(cudaEventRecord(E->ev_hx, c.st));
        for (int k = 0; k < lastq; k++) {   // slices computed on their card, then whole rows copied (no 4 B remote stores)
            Card& p = E->cards[k];
            DevGuard dg(p.dev);
            DCK(cudaStreamWaitEvent(p.st, E->ev_hx, 0));
            const int N = E->hr[k + 1] - E->hr[k];
            if (hq) DCK(cudaEventRecord(hq->e[k][0], p.st));
            linq(p, E->head_qk[k], p.d_hx, D, m, p.d_logits, N);
            DCK(cudaMemcpy2DAsync(c.d_logits + E->hr[k], (size_t)V * 4, p.d_logits, (size_t)N * 4, (size_t)N * 4, m,
                                  cudaMemcpyDefault, p.st));
            if (hq) DCK(cudaEventRecord(hq->e[k][1], p.st));
            DCK(cudaEventRecord(E->ev_hd[k], p.st));
        }
        if (hq) DCK(cudaEventRecord(hq->e[lastq][0], c.st));
        linq(c, E->head_qk[lastq], x, D, m, c.d_logits + E->hr[lastq], V);
        if (hq) DCK(cudaEventRecord(hq->e[lastq][1], c.st));
        for (int k = 0; k < lastq; k++) DCK(cudaStreamWaitEvent(c.st, E->ev_hd[k], 0));
        return;
    }
    if (!E->hsplit) {
        if (tc) head_mma_launch<5>(E->head, V, x, c.d_logits, V, c.st);
        else
        GEMV_DISPATCH(k_gemv_bf16, m, cdiv(V, 8), c.st, E->head, V, D, x, D, c.d_logits, V);
        return;
    }
    const int NC = (int)E->cards.size(), last = NC - 1;
    for (int k = 0; k < last; k++)
        DCK(cudaMemcpyAsync(E->cards[k].d_hx, x, (size_t)m * D * 4, cudaMemcpyDefault, c.st));
    DCK(cudaEventRecord(E->ev_hx, c.st));
    for (int k = 0; k < last; k++) {
        Card& p = E->cards[k];
        DevGuard dg(p.dev);
        DCK(cudaStreamWaitEvent(p.st, E->ev_hx, 0));
        const int N = E->hr[k + 1] - E->hr[k];
        // R23 (review r22 M1): drafter heads only, never inside a capture (target heads / the look-ahead graph)
        const bool hp = draft && !tl_cap && g_dn >= 0;
        if (hp) {
            if (!g_dhe[k][0]) { DCK(cudaEventCreate(&g_dhe[k][0])); DCK(cudaEventCreate(&g_dhe[k][1])); }
            DCK(cudaEventRecord(g_dhe[k][0], p.st));
            g_dhon = true;
        }
        if (hq) DCK(cudaEventRecord(hq->e[k][0], p.st));
        if (tc) head_mma_launch<5>(E->head_k[k], N, p.d_hx, c.d_logits + E->hr[k], V, p.st);
        else head_rows_gemv(m, E->head_k[k], N, p.d_hx, c.d_logits + E->hr[k], p.st);
        if (hq) DCK(cudaEventRecord(hq->e[k][1], p.st));
        if (hp) DCK(cudaEventRecord(g_dhe[k][1], p.st));
        DCK(cudaEventRecord(E->ev_hd[k], p.st));
    }
    const int N = V - E->hr[last];
    if (hq) DCK(cudaEventRecord(hq->e[last][0], c.st));
    if (tc) head_mma_launch<5>(E->head_k[last], N, x, c.d_logits + E->hr[last], V, c.st);
    else head_rows_gemv(m, E->head_k[last], N, x, c.d_logits + E->hr[last], c.st);
    if (hq) DCK(cudaEventRecord(hq->e[last][1], c.st));
    for (int k = 0; k < last; k++) DCK(cudaStreamWaitEvent(c.st, E->ev_hd[k], 0));
}
static void head_rows(Engine* E, int row0, int n, int* argmax_out, const int* tgt, float* nll) {
    Card& c = E->cards.back();
    DCK(cudaSetDevice(c.dev));
    for (int i0 = 0; i0 < n; i0 += MAXR) {
        int m = std::min(MAXR, n - i0);
        float* xx = c.f32tmp2;
        k_hc_pre<<<cdiv((size_t)m * D, 256), 256, 0, c.st>>>(c.h + (size_t)(row0 + i0) * HC * D,
                                                              c.pre + (size_t)(row0 + i0) * HC, m, xx);
        rms(c.st, xx, D, E->fnorm, xx, D, m, D);
        head_gemv(E, xx, m);
        if (argmax_out && E->samp_on && !nll) {   // [dsv4-rel-sample]: one sampled token per row
            samp_rows(E->samp, c.d_logits, V, m, c.d_tok, c.st);
            DCK(cudaMemcpyAsync(argmax_out + i0, c.d_tok, m * 4, cudaMemcpyDeviceToHost, c.st));
        } else if (argmax_out) {
            k_argmax<<<m, 1024, 0, c.st>>>(c.d_logits, V, c.d_tok);
            DCK(cudaMemcpyAsync(argmax_out + i0, c.d_tok, m * 4, cudaMemcpyDeviceToHost, c.st));
        }
        if (nll) {
            DCK(cudaMemcpyAsync(c.d_tok + MAXR, tgt + i0, m * 4, cudaMemcpyHostToDevice, c.st));
            k_nll<<<m, 1024, 0, c.st>>>(c.d_logits, V, c.d_tok + MAXR, c.d_nll);
            DCK(cudaMemcpyAsync(nll + i0, c.d_nll, m * 4, cudaMemcpyDeviceToHost, c.st));
        }
        DCK(cudaStreamSynchronize(c.st));
    }
}

