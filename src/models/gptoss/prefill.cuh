// gpt-oss engine: prefill. Lines 1229-1779 of src/gptoss/gptoss.cu before the split.
// Holds: gemm_bf16, grid_of, Impl::ar_rows, Lane, Impl::ar_lane, Impl::prefill_chunk.
// A piece of engine.cu, included there inside namespace gptoss after step_launch.cuh; not a standalone header.
// ---------------------------------------------------------------- prefill
static void gemm_bf16(cublasHandle_t h, const bf16* X, int ldx, const bf16* W, int ldw, float* C, int ldc, int n, int N, int K) {
    // C [n][N] (row-major) = X [n][K] . W [N][K]^T, fp32 accumulation
    const float alpha = 1.f, beta = 0.f;
    CB(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, N, n, K, &alpha, W, CUDA_R_16BF, ldw, X, CUDA_R_16BF, ldx, &beta, C,
                    CUDA_R_32F, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}
static inline unsigned grid_of(size_t n, int per = 256) { return (unsigned)((n + per - 1) / per); }

// all-reduce of T rows as a reduce-scatter + all-gather over the copy engine (peer to peer), fp32, exact:
// rank g owns rows [T g / n, T (g + 1) / n). (A) every rank pulls the peers' partials of its own rows and sums them
// in rank order; (B) every rank pulls the other owners' sums. 4/3 T rows come in per rank instead of 2 T, and every
// card holds bit-identical sums. Barriers: partials complete / owners' sums complete. A rank reaches the next
// collective's first barrier only after its (B) pulls are done, so SUM and part are never overwritten early.
// GPTOSS_PF_AR=pull: the first form (every rank pulls both peers' full partials; same sums).
void Impl::ar_rows(Rank& r, int T, const bf16* nw) {
    drain(r.st);
    meet(r);
    const float* p[4] = {nullptr, nullptr, nullptr, nullptr};
    if (!cfg.pf_rs) {
        int k = 0;
        for (int g = 0; g < ngpu; g++) {
            if (g == r.rank)
                p[g] = r.part;
            else {
                CU(cudaMemcpyPeerAsync(r.PP[k], r.dev, R[g].part, R[g].dev, (size_t)T * H * 4, r.st));
                p[g] = r.PP[k++];
            }
        }
        k_resnorm<<<T, 960, 0, r.st>>>(r.Hs, p[0], p[1], p[2], p[3], nw, r.XN, H);
        drain(r.st);
        meet(r);
        return;
    }
    auto lo = [&](int g) { return (size_t)((long long)T * g / ngpu); };
    const size_t o0 = lo(r.rank) * H, on = (lo(r.rank + 1) - lo(r.rank)) * H;
    if (on) {
        int k = 0;
        for (int g = 0; g < ngpu; g++) {
            if (g == r.rank)
                p[g] = r.part + o0;
            else {
                CU(cudaMemcpyPeerAsync(r.PP[k], r.dev, R[g].part + o0, R[g].dev, on * 4, r.st));   // own rows only, from the buffer's start
                p[g] = r.PP[k++];
            }
        }
        k_sum_parts<<<grid_of(on), 256, 0, r.st>>>(r.SUM + o0, p[0], p[1], p[2], p[3], on);
    }
    drain(r.st);
    meet(r);
    for (int g = 0; g < ngpu; g++) {
        const size_t go = lo(g) * H, gn = (lo(g + 1) - lo(g)) * H;
        if (g != r.rank && gn) CU(cudaMemcpyPeerAsync(r.SUM + go, r.dev, R[g].SUM + go, R[g].dev, gn * 4, r.st));
    }
    k_resnorm<<<T, 960, 0, r.st>>>(r.Hs, r.SUM, nullptr, nullptr, nullptr, nw, r.XN, H);
}

// One lane = a contiguous part of the chunk's rows that runs through the layers as a unit. With two lanes the
// collective of one lane (peer copies on the card's second stream, ordered by events) runs beside the other lane's
// compute: per layer attn(a), attn(b), experts(a), experts(b) on the compute stream and coll(a) .. coll(b) on the copy
// stream. Lane b's keys include lane a's rows of the same layer, written earlier on the same stream. The row-indexed
// buffers (residual, normed rows, partials, sums) are used at the lane's row offset; the rest of the scratch is used
// by one compute step at a time. Without GPTOSS_PF_LANES: one lane with host-synchronised collectives (first form).
struct Lane {
    int idx, t0, T, pos0;
    bool one = false;   // the call's last row alone (last-layer skip): the events of lane idx, its own staging rows
};

// collective of one lane on the copy stream: (A) wait for every card's partial, pull the peers' partials of the own
// rows, sum in rank order; (B) wait for every owner's sums, pull them, residual add + next norm. The host threads
// only meet at barriers so that every event is recorded before a peer waits on it; no stream is synchronised.
void Impl::ar_lane(Rank& r, const Lane& ln, const bf16* nw, int tap) {
    const int T = ln.T, l = ln.idx;
    float *part = r.part + (size_t)ln.t0 * H, *SUM = r.SUM + (size_t)ln.t0 * H;
    // row-owner form (default): a row's residual lives on its owner only, the owner norms it and the peers pull the
    // normed bf16 row (the same bits every card computed for itself before): 3/4 of the link bytes. The check hooks
    // read the whole residual on card 0, so a pass with a dump runs the first form (sums to every card).
    const bool owner = cfg.pf_owner && !dump.layers && !dump.hfinal;
    auto lo = [&](int g) { return (size_t)((long long)T * g / ngpu); };
    const size_t o0 = lo(r.rank) * H, on = (lo(r.rank + 1) - lo(r.rank)) * H;
    // [gptoss-rel2-hostpf] no peer access: the copy engines move the rows through pinned host memory. A sender stages
    // the peers' rows of its partial (D2H on its copy stream, beside the other lanes' compute), the owners upload them
    // (H2D); then an owner stages its rows' result in the rows of its buffer the partial left free. The same waits as
    // the peer form, one event more (evH: staged). A buffer is written again only after every card's evD of this
    // collective: the sender's next compute step of the lane waits for its own evD, which follows every card's evS (all
    // uploads of the partial queued before it on the readers' streams), and the next collective of the same lane
    // stages its results only after every card's next partial of that lane, so after every card's evD.
    // The one-row lane of the last-layer skip has another row split than lane idx, whose staged rows the peers may
    // still be uploading: it stages in a region of its own, the one after the lanes' (review rel2 H1).
    const bool hst = !p2p;
    const size_t hreg = (size_t)(ln.one ? nlanes(cfg.chunk) : l) * std::max(lane_cap, MAXR) * H;
    float* hs = hst ? r.hstage + hreg : nullptr;
    auto hs_of = [&](int g) { return R[g].hstage + hreg; };
    CU(cudaEventRecord(r.evP[l], r.st));
    if (hst) {
        CU(cudaStreamWaitEvent(r.st2, r.evP[l], 0));
        const size_t e0 = o0 + on, tn = (size_t)T * H;
        if (o0) CU(cudaMemcpyAsync(hs, part, o0 * 4, cudaMemcpyDeviceToHost, r.st2));
        if (tn > e0) CU(cudaMemcpyAsync(hs + e0, part + e0, (tn - e0) * 4, cudaMemcpyDeviceToHost, r.st2));
        CU(cudaEventRecord(r.evH[l], r.st2));
    }
    meet(r);
    for (int g = 0; g < ngpu; g++) CU(cudaStreamWaitEvent(r.st2, hst ? R[g].evH[l] : R[g].evP[l], 0));
    const float* p[4] = {nullptr, nullptr, nullptr, nullptr};
    if (on) {
        int k = 0;
        for (int g = 0; g < ngpu; g++) {
            if (g == r.rank)
                p[g] = part + o0;
            else {
                float* dst = r.PP[k++] + (size_t)l * pp_lane * H;   // the lane's region: its own rows only
                if (hst)
                    CU(cudaMemcpyAsync(dst, hs_of(g) + o0, on * 4, cudaMemcpyHostToDevice, r.st2));
                else
                    CU(cudaMemcpyPeerAsync(dst, r.dev, R[g].part + (size_t)ln.t0 * H + o0, R[g].dev, on * 4, r.st2));
                p[g] = dst;
            }
        }
        if (owner)   // row-owner form: residual add + norm of the own rows only
        {
            k_resnorm<<<(unsigned)(on / H), 960, 0, r.st2>>>(r.Hs + (size_t)ln.t0 * H + o0, p[0], p[1], p[2], p[3], nw, r.XN + (size_t)ln.t0 * H + o0, H);
            // [gptoss-r15-dflash] the drafter's tap of the own rows (their residual lives on this card only)
            if (tap >= 0 && r.df && r.df->ptap)
                k_df_ptap<<<(unsigned)(on / H), 960, 0, r.st2>>>(r.Hs + (size_t)ln.t0 * H + o0, r.df->ptap + (size_t)tap * H, r.df->pbase[l], r.df->pnh[l],
                                                                 r.df->ps0[l], r.df->pcap);
        }
        else
            k_sum_parts<<<grid_of(on), 256, 0, r.st2>>>(SUM + o0, p[0], p[1], p[2], p[3], on);
        if (hst && owner)   // the own rows' normed bf16 rows (half the bytes), else their fp32 sums
            CU(cudaMemcpyAsync(hs + o0, r.XN + (size_t)ln.t0 * H + o0, on * 2, cudaMemcpyDeviceToHost, r.st2));
        else if (hst)
            CU(cudaMemcpyAsync(hs + o0, SUM + o0, on * 4, cudaMemcpyDeviceToHost, r.st2));
    }
    CU(cudaEventRecord(r.evS[l], r.st2));
    meet(r);
    // every card's phase A is done before any card goes on (and later overwrites its partials)
    for (int g = 0; g < ngpu; g++) CU(cudaStreamWaitEvent(r.st2, R[g].evS[l], 0));
    if (owner) {   // (B) pull the other owners' normed rows (bf16: half the bytes of the sums)
        for (int g = 0; g < ngpu; g++) {
            const size_t go = lo(g) * H, gn = (lo(g + 1) - lo(g)) * H;
            if (g == r.rank || !gn) continue;
            if (hst)
                CU(cudaMemcpyAsync(r.XN + (size_t)ln.t0 * H + go, hs_of(g) + go, gn * 2, cudaMemcpyHostToDevice, r.st2));
            else
                CU(cudaMemcpyPeerAsync(r.XN + (size_t)ln.t0 * H + go, r.dev, R[g].XN + (size_t)ln.t0 * H + go, R[g].dev, gn * 2, r.st2));
        }
        CU(cudaEventRecord(r.evD[l], r.st2));
        return;
    }
    for (int g = 0; g < ngpu; g++) {
        const size_t go = lo(g) * H, gn = (lo(g + 1) - lo(g)) * H;
        if (g == r.rank || !gn) continue;
        if (hst)
            CU(cudaMemcpyAsync(SUM + go, hs_of(g) + go, gn * 4, cudaMemcpyHostToDevice, r.st2));
        else
            CU(cudaMemcpyPeerAsync(SUM + go, r.dev, R[g].SUM + (size_t)ln.t0 * H + go, R[g].dev, gn * 4, r.st2));
    }
    k_resnorm<<<T, 960, 0, r.st2>>>(r.Hs + (size_t)ln.t0 * H, SUM, nullptr, nullptr, nullptr, nw, r.XN + (size_t)ln.t0 * H, H);
    CU(cudaEventRecord(r.evD[l], r.st2));
}

void Impl::prefill_chunk(Rank& r, int pos0c, int Tc, bool last, int call_pos0) {
    cudaStream_t st = r.st;
    const size_t kvrow = (size_t)r.kvn * HD;
    const float one = 1.f, zero = 0.f;
    const bool evs = lanes_on();
    const int nl = nlanes(Tc);
    const bool dev_route = evs && cfg.pf_route && cfg.pf_gemm >= 3;
    r.rsig_host[0] = 0;
    Lane lanes[MAXLN];
    for (int l = 0; l < nl; l++) {
        const int a = (int)((long long)Tc * l / nl), b = (int)((long long)Tc * (l + 1) / nl);
        lanes[l] = Lane{l, a, b - a, pos0c + a};
        GCHECK(b - a <= std::max(lane_cap, MAXR), "prefill lane of %d rows, the scratch holds %d", b - a, lane_cap);
    }
    if (r.df && r.df->ptap) df_prefill_plan(r, lanes, nl, pos0c, Tc);   // [gptoss-r15-dflash] which own rows keep their taps
    CU(cudaMemcpyAsync(r.Hs, sh_h, (size_t)Tc * H * 4, cudaMemcpyHostToDevice, st));
    if (dev_route) CU(cudaMemsetAsync(r.rsig, 0, 16, st));
    k_resnorm<<<Tc, 960, 0, st>>>(r.Hs, nullptr, nullptr, nullptr, nullptr, r.L[0].n1, r.XN, H);
    bool pending[MAXLN] = {};   // the lane's collective is on the copy stream: its next compute step waits for it
    auto coll = [&](const Lane& ln, const bf16* nw, int tap = -1) {
        if (!evs) {
            ar_rows(r, ln.T, nw);
            return;
        }
        ar_lane(r, ln, nw, tap);
        pending[ln.idx] = true;
    };
    auto ready = [&](const Lane& ln) {
        if (pending[ln.idx]) CU(cudaStreamWaitEvent(st, r.evD[ln.idx], 0));
        pending[ln.idx] = false;
    };
    // ---- experts, routing on the device: every card routes its own copy of the (bit-identical) normed rows
    // and builds the lane's route record; nothing here waits for a stream or a peer. A peer copy of card
    // 0's record was tried first: it queued behind the other lane's collective copies (10K 8,560 -> 7,000)
    auto experts_dev = [&](const Lane& ln, int L) {
        const LayerW& w = r.L[L];
        const int T = ln.T, l = ln.idx;
        bf16* XN = r.XN + (size_t)ln.t0 * H;
        float* part = r.part + (size_t)ln.t0 * H;
        const int n4 = 4 * T;
        const int plan = cfg.pf_gemm >= 5 ? 5 : 4;
        const RouteLay y = route_lay(T, plan);
        int* rt = r.rt + (size_t)l * rt_stride;
        gemm_bf16(r.blas, XN, H, w.wr, H, r.rlog, NE, T, NE, H);
        k_bias_rows<<<grid_of((size_t)T * NE), 256, 0, st>>>(r.rlog, w.br, T, NE);
        k_top4<<<T, 128, 0, st>>>(r.rlog, r.ids, r.rw);
        k_route_plan<<<1, 1024, 0, st>>>(r.ids, r.rw, n4, rt, r.roff, rt + y.units, y.ub[1], y.ub[2], y.ub[3], r.rsig, plan, y.ub[4]);
        k_route_fill<<<NE, 256, 0, st>>>(r.ids, r.rw, n4, r.roff, rt + y.row, (float*)(rt + y.w), rt + y.exp, rt + y.inv);
        const float* pw = (const float*)(rt + y.w);
        k_gather_rows_p<<<grid_of((size_t)n4 * 360), 256, 0, st>>>(XN, rt + y.row, n4, r.G);
        auto g3 = [&](const uint8_t* cod, int NRW, int KB, const bf16* X, int ldx, float* out, const bf16* ebias = nullptr) {
            const int* un = rt + y.units;
            for (int c : {4, 0, 1, 2, 3}) launch_gemm(cfg.pf_gemm, c, y.bound[c], st, cod, NRW, KB, X, ldx, un + 3 * y.ub[c], out, rt + c, ebias, pw);
        };
        if (plan == 5 && cfg.pf_gu_ep)   // gate_up with the SwiGLU epilogue: the bf16 activations come out of the GEMM
            g3(w.guc, r.NR, NBLK, r.G, H, (float*)r.A, w.bgu);
        else {
            g3(w.guc, r.NR, NBLK, r.G, H, r.GU);
            k_act_all_p<<<grid_of((size_t)n4 * r.NR / 2), 256, 0, st>>>(r.GU, w.bgu, rt + y.exp, pw, n4, r.NR, r.A);
        }
        g3(w.dnc, H, r.KB, r.A, r.NR / 2, r.O);
        k_sum4<<<grid_of((size_t)T * H), 256, 0, st>>>(r.O, rt + y.inv, r.ids, r.rw, r.rank == 0 ? w.bdn : nullptr, T, part);
        coll(ln, L + 1 < NL ? r.L[L + 1].n1 : r.nf, df_tapi(L));
    };
    const size_t ls8 = ((size_t)cfg.max_ctx + KV8_PAD) * kvrow;   // 8-bit store: layer stride (bytes of K or V)
    auto attn_pf = [&](const float* Q, int T, int pos0, int kpos_of_row0, int row_lo, int row_hi, int sliding, const bf16* Kd, const bf16* Vd,
                       const float* sinks, const uint32_t* Sd = nullptr, const uint32_t* K4d = nullptr) {
        if (Sd && K4d) {   // a full layer over the 12-bit K + 8-bit V store
#define APF_ARGS Q, r.nq, Kd, Vd, r.kvn, T, pos0, kpos_of_row0, row_lo, row_hi, sliding, sinks, r.AO, r.ncol, Sd, K4d
            if (cfg.pf_attn == 1) k_attn_pf<1, 0, 0, 2><<<dim3((T + 15) / 16, r.kvn), 256, 0, st>>>(APF_ARGS);
            if (cfg.pf_attn == 2) k_attn_pf<2, 0, 0, 2><<<dim3((T + 31) / 32, r.kvn), 512, 0, st>>>(APF_ARGS);
            if (cfg.pf_attn == 3) k_attn_pf<1, 1, 0, 2><<<dim3((T + 15) / 16, r.kvn), 256, 0, st>>>(APF_ARGS);
            if (cfg.pf_attn == 4) k_attn_pf<1, 1, 1, 2><<<dim3((T + 15) / 16, r.kvn), 256, 0, st>>>(APF_ARGS);
#undef APF_ARGS
            return;
        }
        if (Sd) {   // a full layer over the 8-bit store
#define APF_ARGS Q, r.nq, Kd, Vd, r.kvn, T, pos0, kpos_of_row0, row_lo, row_hi, sliding, sinks, r.AO, r.ncol, Sd
            if (cfg.pf_attn == 1) k_attn_pf<1, 0, 0, 1><<<dim3((T + 15) / 16, r.kvn), 256, 0, st>>>(APF_ARGS);
            if (cfg.pf_attn == 2) k_attn_pf<2, 0, 0, 1><<<dim3((T + 31) / 32, r.kvn), 512, 0, st>>>(APF_ARGS);
            if (cfg.pf_attn == 3) k_attn_pf<1, 1, 0, 1><<<dim3((T + 15) / 16, r.kvn), 256, 0, st>>>(APF_ARGS);
            if (cfg.pf_attn == 4) k_attn_pf<1, 1, 1, 1><<<dim3((T + 15) / 16, r.kvn), 256, 0, st>>>(APF_ARGS);
#undef APF_ARGS
            return;
        }
#define APF_ARGS Q, r.nq, Kd, Vd, r.kvn, T, pos0, kpos_of_row0, row_lo, row_hi, sliding, sinks, r.AO, r.ncol
        if (cfg.pf_attn == 1) k_attn_pf<1, 0, 0><<<dim3((T + 15) / 16, r.kvn), 256, 0, st>>>(APF_ARGS);
        if (cfg.pf_attn == 2) k_attn_pf<2, 0, 0><<<dim3((T + 31) / 32, r.kvn), 512, 0, st>>>(APF_ARGS);
        if (cfg.pf_attn == 3) k_attn_pf<1, 1, 0><<<dim3((T + 15) / 16, r.kvn), 256, 0, st>>>(APF_ARGS);
        if (cfg.pf_attn == 4) k_attn_pf<1, 1, 1><<<dim3((T + 15) / 16, r.kvn), 256, 0, st>>>(APF_ARGS);
#undef APF_ARGS
    };
    // last-layer skip (plan P6): the residual after the last layer is read for one row only, the call's last one (the
    // head), and by the check hooks. Without a dump the last layer computes q / k / v and stores K/V for every row
    // (later rows and decode steps read them), and runs attention, o_proj, experts and both collectives for that one
    // row as a one-row lane; in a chunk that is not the call's last it stops after the K/V store. The last layer is a
    // full-attention layer (no ring).
    static_assert((NL - 1) % 2 == 1, "the last layer must be a full-attention layer for the skip");
    // Row-owner form: the one-row lane's owner is the last card (lo(g) = T g / n with T = 1), which is also the owner
    // of the last row of lane nl - 1, so that row's residual is where the collective looks for it (review r4b L1).
    const bool skip_last = cfg.pf_skip && dev_route && cfg.pf_attn != 0 && !dump.layers && !dump.hfinal;
    // One layer for the lanes in the masks: `ma` = the lanes whose attention step runs, `mx` = the lanes whose expert
    // step runs; `tail` = the part of a skipped last layer behind the lanes' q / k / v (the call's last row).
    auto layer_part = [&](int L, unsigned ma, unsigned mx, bool tail) {
        const LayerW& w = r.L[L];
        const int sliding = L % 2 == 0, li = L / 2;
        if (L == NL - 1 && skip_last) {
            const bool f8 = kvq(cfg.kv8);
            int8_t *K8 = f8 ? r.K8 + (size_t)li * ls8 : nullptr, *V8 = f8 ? r.V8 + (size_t)li * ls8 : nullptr;
            uint32_t* S8 = f8 ? r.S8 + (size_t)li * (ls8 / HD) : nullptr;
            uint32_t* K4 = r.K4 ? r.K4 + (size_t)li * (ls8 / 8) : nullptr;
            const bf16 *Kd = f8 ? (const bf16*)K8 : r.Kf + (size_t)li * cfg.max_ctx * kvrow, *Vd = f8 ? (const bf16*)V8 : r.Vf + (size_t)li * cfg.max_ctx * kvrow;
            for (int l = 0; l < nl; l++) {
                if (!(ma >> l & 1)) continue;
                const Lane& ln = lanes[l];
                ready(ln);
                gemm_bf16(r.blas, r.XN + (size_t)ln.t0 * H, H, w.wqkv, H, r.Y, r.nrows, ln.T, r.nrows, H);
                if (f8) {   // bf16 rows to the chunk scratch, then rotated and packed into the store (q rotated in place)
                    k_qkv_rows<<<grid_of((size_t)ln.T * (r.nq + 2 * r.kvn) * 32), 256, 0, st>>>(r.Y, w.bqkv, ln.T, r.nq, r.kvn, ln.pos0, r.invf, att, r.Qf, r.Ksc, r.Vsc, 0);
                    // K / V only (nq = 0); of the q rows only the call's last one is used here: rotated below (review r11 L6)
                    k_kv_pack<<<grid_of((size_t)ln.T * 2 * r.kvn * 32), 256, 0, st>>>(r.Ksc, r.Vsc, nullptr, 0, r.kvn, nullptr, 0, ln.pos0, ln.T, K8, V8, S8, K4);
                    if (last && l == nl - 1)
                        k_kv_pack<<<grid_of((size_t)r.nq * 32), 256, 0, st>>>(nullptr, nullptr, r.Qf + (size_t)(ln.T - 1) * r.ncol, r.nq, 0, nullptr, 0, 0, 1, nullptr, nullptr, nullptr);
                    continue;
                }
                k_qkv_rows<<<grid_of((size_t)ln.T * (r.nq + 2 * r.kvn) * 32), 256, 0, st>>>(r.Y, w.bqkv, ln.T, r.nq, r.kvn, ln.pos0, r.invf, att, r.Qf, (bf16*)Kd, (bf16*)Vd, ln.pos0);
                if (cfg.kv8 == 2) k_kv_sim<<<(ln.T * r.kvn * 2 + 7) / 8, 256, 0, st>>>((bf16*)Kd, (bf16*)Vd, r.kvn, nullptr, ln.pos0, ln.T, cfg.kv8_sim);
            }
            if (!last || !tail) return;
            // the call's last row: its q is the last lane's last row in the q scratch
            const Lane one{nl - 1, Tc - 1, 1, pos0c + Tc - 1, true};
            attn_pf(r.Qf + (size_t)(lanes[nl - 1].T - 1) * r.ncol, 1, one.pos0, 0, 0, one.pos0 + 1, 0, Kd, Vd, w.sinks, f8 ? S8 : nullptr, K4);
            float* part1 = r.part + (size_t)one.t0 * H;
            gemm_bf16(r.blas, r.AO, r.ncol, w.wo, r.ncol, part1, H, 1, H, r.ncol);
            if (r.rank == 0) k_bias_rows<<<grid_of((size_t)H), 256, 0, st>>>(part1, w.bo, 1, H);
            coll(one, w.n2);
            ready(one);
            experts_dev(one, L);
            return;
        }
        for (int l = 0; l < nl; l++) {
            if (!(ma >> l & 1)) continue;
            const Lane& ln = lanes[l];
            const int T = ln.T, pos0 = ln.pos0;
            bf16* XN = r.XN + (size_t)ln.t0 * H;
            float* part = r.part + (size_t)ln.t0 * H;
            ready(ln);
            // ---- attention
            gemm_bf16(r.blas, XN, H, w.wqkv, H, r.Y, r.nrows, T, r.nrows, H);
            bf16 *Kd, *Vd;
            int krow0, nprev = 0;
            if (sliding) {
                Kd = r.Ksc;
                Vd = r.Vsc;
                krow0 = 127;
                nprev = std::min(127, pos0);
                if (nprev) {
                    bf16* kr = r.Kr + (size_t)li * 256 * kvrow;
                    bf16* vr = r.Vr + (size_t)li * 256 * kvrow;
                    k_ring_copy<<<grid_of((size_t)nprev * r.kvn * 8), 256, 0, st>>>(kr, r.Ksc + (127 - nprev) * kvrow, r.kvn, pos0 - nprev, nprev, 0);
                    k_ring_copy<<<grid_of((size_t)nprev * r.kvn * 8), 256, 0, st>>>(vr, r.Vsc + (127 - nprev) * kvrow, r.kvn, pos0 - nprev, nprev, 0);
                }
            } else if (kvq(cfg.kv8)) {
                Kd = r.Ksc;   // staging; the store is filled by k_kv_pack below
                Vd = r.Vsc;
                krow0 = 0;
            } else {
                Kd = r.Kf + (size_t)li * cfg.max_ctx * kvrow;
                Vd = r.Vf + (size_t)li * cfg.max_ctx * kvrow;
                krow0 = pos0;
            }
            k_qkv_rows<<<grid_of((size_t)T * (r.nq + 2 * r.kvn) * 32), 256, 0, st>>>(r.Y, w.bqkv, T, r.nq, r.kvn, pos0, r.invf, att, r.Qf, Kd, Vd, krow0);
            const uint32_t *S8 = nullptr, *K4 = nullptr;
            if (!sliding && kvq(cfg.kv8)) {
                int8_t *K8 = r.K8 + (size_t)li * ls8, *V8 = r.V8 + (size_t)li * ls8;
                uint32_t* s8 = r.S8 + (size_t)li * (ls8 / HD);
                uint32_t* k4 = r.K4 ? r.K4 + (size_t)li * (ls8 / 8) : nullptr;
                K4 = k4;
                k_kv_pack<<<grid_of((size_t)T * (r.nq + 2 * r.kvn) * 32), 256, 0, st>>>(Kd, Vd, r.Qf, r.nq, r.kvn, nullptr, 0, pos0, T, K8, V8, s8, k4);
                Kd = (bf16*)K8;
                Vd = (bf16*)V8;
                S8 = s8;
            }
            if (!sliding && cfg.kv8 == 2) k_kv_sim<<<(T * r.kvn * 2 + 7) / 8, 256, 0, st>>>(Kd, Vd, r.kvn, nullptr, krow0, T, cfg.kv8_sim);
            const int row_lo = sliding ? 127 - nprev : 0;              // first valid key row (scratch / full index)
            const int row_hi = sliding ? 127 + T : pos0 + T;
            const int kpos_of_row0 = sliding ? pos0 - 127 : 0;         // key position of row index 0
            attn_pf(r.Qf, T, pos0, kpos_of_row0, row_lo, row_hi, sliding, Kd, Vd, w.sinks, S8, K4);
            for (int kh = 0; kh < (cfg.pf_attn ? 0 : r.kvn); kh++) {
                GCHECK((size_t)row_hi <= (size_t)pf_rows + cfg.chunk + 128, "sgemm prefill attention: row %d is beyond the %d rows of one conversation its scratch holds", row_hi, pf_rows);
                k_kv_f32<<<grid_of((size_t)(row_hi - row_lo) * 64), 256, 0, st>>>(Kd + row_lo * kvrow, r.kvn, kh, row_hi - row_lo, r.Kg + (size_t)row_lo * HD);
                k_kv_f32<<<grid_of((size_t)(row_hi - row_lo) * 64), 256, 0, st>>>(Vd + row_lo * kvrow, r.kvn, kh, row_hi - row_lo, r.Vg + (size_t)row_lo * HD);
                const int nt_max = sliding ? std::min(T, 1024) : (int)std::max<size_t>(1, std::min<size_t>(T, smax / 8 / (size_t)(pos0 + T)));
                for (int t0 = 0; t0 < T; t0 += nt_max) {
                    const int nt = std::min(nt_max, T - t0), t1 = t0 + nt;
                    const int j_lo = sliding ? std::max(row_lo, t0) : 0;
                    const int j_hi = sliding ? 127 + t1 : pos0 + t1;
                    const int Lk = j_hi - j_lo;
                    GCHECK((size_t)8 * nt * Lk <= smax, "score scratch");
                    k_gather_q<<<grid_of((size_t)nt * 512), 256, 0, st>>>(r.Qf, r.nq, kh, t0, nt, r.Qg);
                    CB(cublasSgemm(r.blas, CUBLAS_OP_T, CUBLAS_OP_N, Lk, 8 * nt, HD, &one, r.Kg + (size_t)j_lo * HD, HD, r.Qg, HD, &zero, r.S, Lk));
                    k_softmax_rows<<<8 * nt, 256, 0, st>>>(r.S, Lk, kpos_of_row0 + j_lo, pos0 + t0, sliding, w.sinks + kh * 8, r.rinv);
                    CB(cublasSgemm(r.blas, CUBLAS_OP_N, CUBLAS_OP_N, HD, 8 * nt, Lk, &one, r.Vg + (size_t)j_lo * HD, HD, r.S, Lk, &zero, r.Og, HD));
                    k_scatter_ao<<<grid_of((size_t)nt * 512), 256, 0, st>>>(r.Og, r.rinv, r.ncol, kh, t0, nt, r.AO);
                }
            }
            if (sliding) {
                const int nin = std::min(T, 256);
                bf16* kr = r.Kr + (size_t)li * 256 * kvrow;
                bf16* vr = r.Vr + (size_t)li * 256 * kvrow;
                k_ring_copy<<<grid_of((size_t)nin * r.kvn * 8), 256, 0, st>>>(kr, r.Ksc + (size_t)(127 + T - nin) * kvrow, r.kvn, pos0 + T - nin, nin, 1);
                k_ring_copy<<<grid_of((size_t)nin * r.kvn * 8), 256, 0, st>>>(vr, r.Vsc + (size_t)(127 + T - nin) * kvrow, r.kvn, pos0 + T - nin, nin, 1);
            }
            gemm_bf16(r.blas, r.AO, r.ncol, w.wo, r.ncol, part, H, T, H, r.ncol);
            if (r.rank == 0) k_bias_rows<<<grid_of((size_t)T * H), 256, 0, st>>>(part, w.bo, T, H);
            coll(ln, w.n2);
        }
        for (int l = 0; l < nl; l++) {
            if (!(mx >> l & 1)) continue;
            const Lane& ln = lanes[l];
            const int T = ln.T;
            bf16* XN = r.XN + (size_t)ln.t0 * H;
            float* part = r.part + (size_t)ln.t0 * H;
            int *ids_h = sh_ids + 4 * ln.t0, *rows_h = sh_rows + 4 * ln.t0, *exp_h = sh_exp + 4 * ln.t0, *inv_h = sh_inv + 4 * ln.t0;
            float *rw_h = sh_rw + 4 * ln.t0, *w_h = sh_w + 4 * ln.t0;
            int* units = sh_units + (size_t)3 * (cfg.chunk * 4 / 32 + NE) * l;
            int& nun = sh_nunits[l];
            int* ncl = sh_ncls[l];
            ready(ln);
            if (dev_route) {
                experts_dev(ln, L);
                continue;
            }
            // ---- experts: rank 0 routes and shares the row lists (one routing for all cards)
            if (r.rank == 0) {
                gemm_bf16(r.blas, XN, H, w.wr, H, r.rlog, NE, T, NE, H);
                k_bias_rows<<<grid_of((size_t)T * NE), 256, 0, st>>>(r.rlog, w.br, T, NE);
                k_top4<<<T, 128, 0, st>>>(r.rlog, r.ids, r.rw);
                CU(cudaMemcpyAsync(ids_h, r.ids, (size_t)T * 16, cudaMemcpyDeviceToHost, st));
                CU(cudaMemcpyAsync(rw_h, r.rw, (size_t)T * 16, cudaMemcpyDeviceToHost, st));
                drain(st);
                int cnt[NE] = {};
                for (int i = 0; i < 4 * T; i++) {
                    GCHECK(ids_h[i] >= 0 && ids_h[i] < NE, "router index");
                    cnt[ids_h[i]]++;
                }
                sh_off[0] = 0;
                for (int e = 0; e < NE; e++) sh_off[e + 1] = sh_off[e] + cnt[e];
                int fill[NE];
                for (int e = 0; e < NE; e++) fill[e] = sh_off[e];
                for (int t = 0; t < T; t++)
                    for (int k = 0; k < 4; k++) {
                        const int e = ids_h[t * 4 + k], o = fill[e]++;
                        rows_h[o] = t;
                        w_h[o] = rw_h[t * 4 + k];
                        if (cfg.pf_fused) {
                            exp_h[o] = e;
                            inv_h[t * 4 + k] = o;
                        }
                    }
                if (cfg.pf_fused) {
                    nun = 0;
                    const int us = cfg.pf_gemm >= 3 ? 64 : 32;   // form 3: 64-row units, then the remainders of <= 32 rows
                    for (int e = 0; e < NE; e++)
                        for (int o = sh_off[e]; o < sh_off[e + 1]; o += us) {
                            const int n = sh_off[e + 1] - o;
                            if (us == 64 && n <= 32) break;
                            int* u = units + 3 * nun++;
                            u[0] = e;
                            u[1] = o;
                            u[2] = std::min(us, n);
                        }
                    ncl[0] = nun;
                    // form 3: the experts' remainders (<= 32 rows) go to 32- / 16- / 8-token blocks by size
                    for (int c = 1; c < 4; c++) {
                        const int hi = 64 >> c, lo = c == 3 ? 0 : hi / 2;
                        if (us == 64)
                            for (int e = 0; e < NE; e++) {
                                const int n = (sh_off[e + 1] - sh_off[e]) % 64;
                                if (n <= lo || n > hi) continue;
                                int* u = units + 3 * nun++;
                                u[0] = e;
                                u[1] = sh_off[e + 1] - n;
                                u[2] = n;
                            }
                        ncl[c] = nun;
                    }
                }
            }
            meet(r);
            CU(cudaMemcpyAsync(r.prow, rows_h, (size_t)T * 16, cudaMemcpyHostToDevice, st));
            CU(cudaMemcpyAsync(r.pw, w_h, (size_t)T * 16, cudaMemcpyHostToDevice, st));
            if (cfg.pf_fused && cfg.pf_gemm >= 3)
                k_gather_rows_p<<<grid_of((size_t)4 * T * 360), 256, 0, st>>>(XN, r.prow, 4 * T, r.G);
            else
                k_gather_rows<<<grid_of((size_t)4 * T * 360), 256, 0, st>>>(XN, r.prow, 4 * T, r.G);
            if (cfg.pf_fused) {
                const int nu = nun, n4 = 4 * T;
                CU(cudaMemcpyAsync(r.pexp, exp_h, (size_t)T * 16, cudaMemcpyHostToDevice, st));
                CU(cudaMemcpyAsync(r.pinv, inv_h, (size_t)T * 16, cudaMemcpyHostToDevice, st));
                CU(cudaMemcpyAsync(r.punits, units, (size_t)nu * 12, cudaMemcpyHostToDevice, st));
                if (r.rank) {
                    CU(cudaMemcpyAsync(r.ids, ids_h, (size_t)T * 16, cudaMemcpyHostToDevice, st));
                    CU(cudaMemcpyAsync(r.rw, rw_h, (size_t)T * 16, cudaMemcpyHostToDevice, st));
                }
                if (cfg.pf_gemm >= 3) {
                    const int* nc = ncl;   // units by class: [0, nc[0]) 64 tokens, then 32, 16, 8
                    auto g3 = [&](const uint8_t* cod, int NRW, int KB, const bf16* X, int ldx, float* out) {
                        launch_gemm(cfg.pf_gemm, 0, nc[0], st, cod, NRW, KB, X, ldx, r.punits, out, nullptr);
                        for (int c = 1; c < 4; c++) launch_gemm(cfg.pf_gemm, c, nc[c] - nc[c - 1], st, cod, NRW, KB, X, ldx, r.punits + 3 * nc[c - 1], out, nullptr);
                    };
                    g3(w.guc, r.NR, NBLK, r.G, H, r.GU);
                    k_act_all_p<<<grid_of((size_t)n4 * r.NR / 2), 256, 0, st>>>(r.GU, w.bgu, r.pexp, r.pw, n4, r.NR, r.A);
                    g3(w.dnc, H, r.KB, r.A, r.NR / 2, r.O);
                } else if (cfg.pf_gemm == 2) {
                    k_mx_gemm2<<<dim3((r.NR + 127) / 128, nu), 256, 0, st>>>(w.guc, r.NR, NBLK, r.G, H, r.punits, r.GU, r.NR);
                    k_act_all<<<grid_of((size_t)n4 * r.NR / 2), 256, 0, st>>>(r.GU, w.bgu, r.pexp, r.pw, n4, r.NR, r.A);
                    k_mx_gemm2<<<dim3((H + 127) / 128, nu), 256, 0, st>>>(w.dnc, H, r.KB, r.A, r.NR / 2, r.punits, r.O, H);
                } else {
                    k_mx_gemm<<<dim3((r.NR + 127) / 128, nu), 256, 0, st>>>(w.guc, r.NR, NBLK, r.G, H, r.punits, r.GU, r.NR);
                    k_act_all<<<grid_of((size_t)n4 * r.NR / 2), 256, 0, st>>>(r.GU, w.bgu, r.pexp, r.pw, n4, r.NR, r.A);
                    k_mx_gemm<<<dim3((H + 127) / 128, nu), 256, 0, st>>>(w.dnc, H, r.KB, r.A, r.NR / 2, r.punits, r.O, H);
                }
                k_sum4<<<grid_of((size_t)T * H), 256, 0, st>>>(r.O, r.pinv, r.ids, r.rw, r.rank == 0 ? w.bdn : nullptr, T, part);
            } else {
                CU(cudaMemsetAsync(part, 0, (size_t)T * H * 4, st));
                for (int e = 0; e < NE; e++) {
                    const int o = sh_off[e], n = sh_off[e + 1] - o;
                    if (!n) continue;
                    k_deq<<<grid_of((size_t)r.NR * NBLK), 256, 0, st>>>(w.guc + (size_t)e * r.NR * mx_rs(NBLK), r.NR, NBLK, r.Wd);
                    gemm_bf16(r.blas, r.G + (size_t)o * H, H, r.Wd, H, r.GU, r.NR, n, r.NR, H);
                    k_act_rows<<<grid_of((size_t)n * r.NR / 2), 256, 0, st>>>(r.GU, w.bgu + (size_t)e * r.NR, r.pw + o, n, r.NR, r.A);
                    k_deq<<<grid_of((size_t)H * r.KB), 256, 0, st>>>(w.dnc + (size_t)e * H * mx_rs(r.KB), H, r.KB, r.Dd);
                    gemm_bf16(r.blas, r.A, r.NR / 2, r.Dd, r.KB * 32, r.O, H, n, H, r.NR / 2);
                    k_scatter_add<<<grid_of((size_t)n * H), 256, 0, st>>>(r.O, r.prow + o, r.pw + o, r.rank == 0 ? w.bdn + (size_t)e * H : nullptr, n, part);
                }
            }
            coll(ln, L + 1 < NL ? r.L[L + 1].n1 : r.nf, df_tapi(L));
        }
        const int pos0 = pos0c, T = Tc;
        if (r.rank == 0 && dump.layers && pos0 - call_pos0 < dump.rows) {   // every chunk's rows, up to dump.rows of the call
            for (int l = 0; l < nl; l++) ready(lanes[l]);
            if (evs) drain(r.st2);
            const int off = pos0 - call_pos0;
            int di = L;
            if (dump.taps) {   // [gptoss-r15-dflash] only the drafter's 5 tap layers, as [5][rows][H]
                di = -1;
                for (int i = 0; i < DF_NTAP; i++)
                    if (DF_TAP_LAYER[i] == L) di = i;
            }
            if (di >= 0)
                CU(cudaMemcpy(dump.layers + ((size_t)di * dump.rows + off) * H, r.Hs, (size_t)std::min(T, dump.rows - off) * H * 4, cudaMemcpyDeviceToHost));
        }
    };
    // Step order. Up to two lanes (and every pass with a layer dump): layer by layer, attention of every lane, then
    // the experts of every lane (rounds 3-13). Three or more lanes: lane l runs one step (attention, experts,
    // attention, ...) per round and is l steps behind lane 0, so between two steps of a lane the other lanes run an
    // attention step AND an expert step: the lane's collective (0.9 ms of copies per 2,048 rows) always has an expert
    // step beside it, also in the sliding layers whose attention step is ~0.5 ms. A lane's attention at layer L still
    // runs after the earlier lanes' attention at L (their K/V rows, the sliding ring).
    const unsigned all = (1u << nl) - 1;
    if (nl <= 2 || cfg.pf_stagger == 0 || dump.layers) {
        for (int L = 0; L < NL; L++) layer_part(L, all, all, true);
    } else {
        for (int k = 0; k < 2 * NL + nl - 1; k++)
            for (int l = 0; l < nl; l++) {
                const int sidx = k - l;
                if (sidx < 0 || sidx >= 2 * NL) continue;
                if (sidx & 1) layer_part(sidx / 2, 0, 1u << l, false);
                else layer_part(sidx / 2, 1u << l, 0, false);
            }
        if (skip_last) layer_part(NL - 1, 0, 0, true);   // the call's last row (the last lane's q is still in the scratch)
    }
    const int pos0 = pos0c, T = Tc;
    for (int l = 0; l < nl; l++) ready(lanes[l]);
    if (evs) drain(r.st2);
    if (r.rank == 0 && dump.hfinal)
        CU(cudaMemcpy(dump.hfinal + (size_t)(pos0 - call_pos0) * H, r.Hs, (size_t)T * H * 4, cudaMemcpyDeviceToHost));
    if (dev_route) CU(cudaMemcpyAsync(r.rsig_host, r.rsig, 4, cudaMemcpyDeviceToHost, st));
    if (last) {
        k_gemv<4><<<(r.vn + 31) / 32, 256, 0, st>>>(r.lm, r.vn, H, r.XN + (size_t)(T - 1) * H, nullptr, r.logits, 1, H, r.vn);
        k_argmax<<<1, 1024, 0, st>>>(r.logits, r.vn, r.v0, r.res);
        CU(cudaMemcpyAsync(r.res_host, r.res, 8, cudaMemcpyDeviceToHost, st));
        if (dump.logits) CU(cudaMemcpyAsync(dump.logits + r.v0, r.logits, (size_t)r.vn * 4, cudaMemcpyDeviceToHost, st));
    }
    if (df_pf_live()) df_prefill_ctx(r, lanes, nl, pos0c, Tc);   // [gptoss-r15-dflash] the chunk's rows into the drafter context
    drain(st);
}


