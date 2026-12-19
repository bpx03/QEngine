// gpt-oss engine: decode step launch order of one card. Lines 1016-1228 of src/gptoss/gptoss.cu before the split.
// Holds: Impl::launch_step (R rows of one step: layers, head, sampled head).
// A piece of engine.cu, included there inside namespace gptoss after load.cuh; not a standalone header.
// ---------------------------------------------------------------- decode step (one row), launch order of one card
// R rows of one sequence at positions *pos .. *pos + R - 1 (R > 1: a token plus drafts to verify). Every kernel treats
// a row exactly as the single-row step does, so a row's result does not depend on R.
void Impl::launch_step(Rank& r, bool dumping, int R, int smode, int nsg) {
    const bool sampled = smode != 0;
    GCHECK(R >= 1 && R <= MAXR, "1..%d rows per decode step", MAXR);
    GCHECK(!(sampled && dumping), "a sampled step does not dump");   // [srv-gptoss-capi]
    cudaStream_t st = r.st;
    CU(cudaMemcpyAsync(r.Hs, r.h_host, (size_t)R * H * 4, cudaMemcpyHostToDevice, st));
    CU(cudaMemcpyAsync(r.pos, r.pos_host, (3 * MAXR + 1) * 4, cudaMemcpyHostToDevice, st));   // [3 MAXR]: the drafter's tap ring row of step row 0
    if (sampled) CU(cudaMemcpyAsync(r.sp, r.sp_host, (size_t)R * sizeof(SampParam), cudaMemcpyHostToDevice, st));   // [srv-gptoss-capi]
    k_begin<<<1, 1, 0, st>>>(r.step);
    k_resnorm<<<R, 960, 0, st>>>(r.Hs, nullptr, nullptr, nullptr, nullptr, r.L[0].n1, r.XN, H);
    const size_t kvrow = (size_t)r.kvn * HD;
    const bool art = cfg.ar_trail > 0 && R >= cfg.ar_trail;   // the same on every card: the two forms do not mix
    // push target of the kernel that makes collective idx's partial (n = 0: none; then the collective sends the words)
    auto push_of = [&](int idx) {
        ArPush ps{};
        if (art && (cfg.ar_push >> (idx & 1) & 1) && !(p2p && cfg.ar_split))
            for (int g = 0; g < r.ar.nw; g++)   // (no peer access: the one shared host buffer)
                if (g != r.rank || r.ar.sh) {
                    // (ArPush holds 3 targets: at most 4 cards, make_plan's check; the kernels loop over ps.n: review r9 L6)
                    GCHECK(ps.n < 3, "all-reduce push: more than 3 peers");
                    ps.d[ps.n++] = (float*)((uint4*)r.ar.wr[g] + ((size_t)(idx % AR_SLOTS) * ngpu + r.rank) * MAXR * ARW);
                }
        return ps;
    };
    for (int L = 0; L < NL; L++) {
        const LayerW& w = r.L[L];
        const int sliding = L % 2 == 0, li = L / 2;
        const bool f8 = !sliding && kvq(cfg.kv8);   // 8-bit store: q/k/v write staging rows, k_kv_pack fills the store
        bf16* Kd = sliding ? r.Kr + (size_t)li * 256 * kvrow : f8 ? r.Kq : r.Kf + (size_t)li * cfg.max_ctx * kvrow;
        bf16* Vd = sliding ? r.Vr + (size_t)li * 256 * kvrow : f8 ? r.Vq : r.Vf + (size_t)li * cfg.max_ctx * kvrow;
        const int kvi = f8 ? 2 : sliding;   // row index mode of the q/k/v kernels
        const size_t ls8 = ((size_t)cfg.max_ctx + KV8_PAD) * kvrow;
        const bool dmma = !cfg.dense12 && (cfg.dense_mma == 1 || (cfg.dense_mma == 2 && R > 1));
        const int dw = dm_warps(H), dwo = dm_warps(r.ncol);
        if (cfg.dense12)
            k_qkv12<<<(r.nq + 2 * r.kvn) * 4, 256, 0, st>>>(w.qkv12, w.bqkv, r.XN, r.nq, r.kvn, r.pos, r.invf, att, r.q, Kd, Vd, kvi);
        else if (dmma && R <= 8)
            k_qkv_m<1><<<(r.nq + 2 * r.kvn) * 4, 32 * dw, dm_smem(1, dw), st>>>(w.wqkv, w.bqkv, r.XN, r.nq, r.kvn, r.pos, r.invf, att, r.q, Kd, Vd, kvi, R);
        else if (dmma)
            k_qkv_m<2><<<(r.nq + 2 * r.kvn) * 4, 32 * dw, dm_smem(2, dw), st>>>(w.wqkv, w.bqkv, r.XN, r.nq, r.kvn, r.pos, r.invf, att, r.q, Kd, Vd, kvi, R);
        else
            k_qkv<<<(r.nq + 2 * r.kvn) * 4, 256, 0, st>>>(w.wqkv, w.bqkv, r.XN, r.nq, r.kvn, r.pos, r.invf, att, r.q, Kd, Vd, kvi, R);
        if (!sliding && cfg.kv8 == 2) k_kv_sim<<<(R * r.kvn * 2 + 7) / 8, 256, 0, st>>>(Kd, Vd, r.kvn, r.pos, 0, R, cfg.kv8_sim);
        if (f8) {
            int8_t *K8 = r.K8 + (size_t)li * ls8, *V8 = r.V8 + (size_t)li * ls8;
            uint32_t* S8 = r.S8 + (size_t)li * (ls8 / HD);
            uint32_t* K4 = r.K4 ? r.K4 + (size_t)li * (ls8 / 8) : nullptr;   // 8 words per (row, KV head)
            k_kv_pack<<<(R * (r.nq + 2 * r.kvn) + 7) / 8, 256, 0, st>>>(Kd, Vd, r.q, r.nq, r.kvn, r.pos, 0, 0, R, K8, V8, S8, K4);
            if (K4)
                k_attn8<1><<<dim3(r.kvn, nsg, R), 256, 0, st>>>(r.q, K8, V8, S8, r.kvn, r.pos, r.apart, K4);
            else
                k_attn8<0><<<dim3(r.kvn, nsg, R), 256, 0, st>>>(r.q, K8, V8, S8, r.kvn, r.pos, r.apart);
            k_attn_comb8<<<dim3(r.nq, R), 64, 0, st>>>(r.apart, w.sinks, r.pos, r.AO);
        } else if (sliding && cfg.attn_win) {
            k_attn_win<<<r.kvn, 256, 0, st>>>(r.q, Kd, Vd, r.kvn, r.pos, w.sinks, r.AO);
        } else {
            const dim3 ag(r.kvn, sliding ? SSPLIT : nsg, R), cg(r.nq, R);
            const void* cpf = cfg.tailpf ? (const void*)w.wo : nullptr;
            const size_t cpb = std::min<size_t>(cfg.tailpf, (size_t)H * r.ncol * 2);
            if (cfg.attn_ep) {
                k_attn<1><<<ag, 256, 0, st>>>(r.q, Kd, Vd, r.kvn, r.pos, sliding, r.apart);
                k_attn_comb<1><<<cg, 64, 0, st>>>(r.apart, w.sinks, r.pos, sliding, r.AO, cpf, cpb);
            } else {
                k_attn<0><<<ag, 256, 0, st>>>(r.q, Kd, Vd, r.kvn, r.pos, sliding, r.apart);
                k_attn_comb<0><<<cg, 64, 0, st>>>(r.apart, w.sinks, r.pos, sliding, r.AO, cpf, cpb);
            }
        }
        const ArPush pa = dmma ? push_of(2 * L) : ArPush{};
        // the slot order is made with the top-4 when the new router kernels run and the per-row expert path wants it
        const bool ord_here = cfg.router_r && !(p2p && cfg.ar_split) && R > 1 && cfg.slot_order && !cfg.row_union;
        static_assert(H == 4 * ARP, "a pushed row is the payload of k_ar_t: H floats, 4 per word");
        if (dmma && R <= 8 && pa.n)
            k_gemv_m<1, 2, 1><<<H / 16, 32 * dwo, dm_smem(1, dwo), st>>>(w.wo, H, r.ncol, r.AO, r.ncol, R, r.rank == 0 ? w.bo : nullptr, r.part, H, pa);
        else if (dmma && pa.n)
            k_gemv_m<2, 2, 1><<<H / 16, 32 * dwo, dm_smem(2, dwo), st>>>(w.wo, H, r.ncol, r.AO, r.ncol, R, r.rank == 0 ? w.bo : nullptr, r.part, H, pa);
        else if (dmma && R <= 8)
            k_gemv_m<1><<<H / 16, 32 * dwo, dm_smem(1, dwo), st>>>(w.wo, H, r.ncol, r.AO, r.ncol, R, r.rank == 0 ? w.bo : nullptr, r.part, H, pa);
        else if (dmma)
            k_gemv_m<2><<<H / 16, 32 * dwo, dm_smem(2, dwo), st>>>(w.wo, H, r.ncol, r.AO, r.ncol, R, r.rank == 0 ? w.bo : nullptr, r.part, H, pa);
        else if (cfg.dense12)
            k_gemv12<<<(H + 15) / 16, 256, 0, st>>>(w.wo12, H, r.ncol, r.AO, r.rank == 0 ? w.bo : nullptr, r.part);
        else
            k_gemv<1><<<(H + 7) / 8, 256, 0, st>>>(w.wo, H, r.ncol, r.AO, r.rank == 0 ? w.bo : nullptr, r.part, R, r.ncol, H);
        if (p2p && cfg.ar_split) {
            k_ar1<<<137, 128, 0, st>>>(r.part, r.Hs, w.n2, r.XN, r.ar, r.rank, ngpu, r.step, 2 * L, r.aux, w.wr, w.br, r.ids, r.rw);
        } else {
            if (art)   // (without peer access: the same kernel on the shared host words, [gptoss-rel2-hostar])
                k_ar_t<<<R, 960, 0, st>>>(r.part, r.Hs, w.n2, r.XN, r.ar, r.rank, ngpu, r.step, 2 * L, cfg.tailpf ? (const void*)w.wr : nullptr,
                                          std::min<size_t>(cfg.tailpf, (size_t)NE * H * 2), pa.n > 0);
            else if (p2p)
                k_ar<<<R, 960, 0, st>>>(r.part, r.Hs, w.n2, r.XN, r.ar, r.rank, ngpu, r.step, 2 * L, cfg.tailpf ? (const void*)w.wr : nullptr,
                                        std::min<size_t>(cfg.tailpf, (size_t)NE * H * 2));
            else
                k_ar_host<<<R, 960, 0, st>>>(r.part, r.Hs, w.n2, r.XN, r.ar, r.rank, ngpu, r.step, 2 * L);
            if (cfg.router_r) {
                k_router_r<4><<<NE, 256, 0, st>>>(w.wr, r.XN, w.br, r.rlog, R);
                k_top4_ord<<<1, 32 * R, 0, st>>>(r.rlog, r.ids, r.rw, R, ord_here, r.ord);
            } else {
                k_router<<<dim3(NE, R), 256, 0, st>>>(w.wr, r.XN, w.br, r.rlog);
                k_top4<<<R, 128, 0, st>>>(r.rlog, r.ids, r.rw);
            }
        }
        ArPush pd{};   // set by the down kernel that pushes its sums
        if (R > 1 && cfg.row_union) {   // distinct experts of the step: each read once, every user served from it
            const bf16* db = r.rank == 0 ? w.bdn : nullptr;
            k_jobs<<<1, 64, 0, st>>>(r.ids, R, r.jobs);
            k_gu_u<<<dim3((r.NR + 31) / 32, 4 * R), 256, 0, st>>>(w.guc, w.bgu, r.NR, r.XN, r.jobs, r.rw, r.act);
            if (R <= 4)
                k_dn_u<4><<<(H + 7) / 8, 256, 0, st>>>(w.dnc, r.KB, r.act, r.ids, r.rw, db, r.part, r.jobs, R);
            else
                k_dn_u<MAXR><<<(H + 7) / 8, 256, 0, st>>>(w.dnc, r.KB, r.act, r.ids, r.rw, db, r.part, r.jobs, R);
        } else {
            const bf16* db = r.rank == 0 ? w.bdn : nullptr;
            // several rows: the slots in expert order, so a shared expert's second reader finds its records in L2
            // (round 8; GPTOSS_SLOT_ORDER=0: as routed). A slot's sums do not depend on its place.
            const bool so = R > 1 && cfg.slot_order;
            if (so && !ord_here) k_order<<<1, 64, 0, st>>>(r.ids, 4 * R, r.ord);
            if (R == 1 && cfg.pf_dn)
                k_gu<1><<<dim3((r.NR + 31) / 32, 4 * R), 256, 0, st>>>(w.guc, w.bgu, r.NR, r.XN, r.ids, r.rw, r.act, w.dnc, (size_t)H * mx_rs(r.KB), cfg.pf_dn, r.ident);
            else if (cfg.xreg && R >= 2 && R <= 4)   // inputs held in registers across a warp's two pairs (the same sums)
                k_gu_x<2><<<dim3((r.NR + 31) / 32, 4 * R), 256, 0, st>>>(w.guc, w.bgu, r.NR, r.XN, r.ids, r.rw, r.act, so ? r.ord : r.ident);
            else
                k_gu<0><<<dim3((r.NR + 31) / 32, 4 * R), 256, 0, st>>>(w.guc, w.bgu, r.NR, r.XN, r.ids, r.rw, r.act, nullptr, 0, 0, so ? r.ord : r.ident);
            // unrolled down (round 6, the same sums); GPTOSS_DN_OLD=1 or the tail prefetch take k_dn (load_rank allows KB <= 45
            // only, so k_dn_n<2> covers every plan's KB > 32: the KB > 64 case cannot occur, review r6 L7)
            if (cfg.xreg && R >= 8 && !cfg.dn_old && !cfg.tailpf_dn && r.KB <= 32) {   // activations held across a warp's two rows (the same sums)
                pd = push_of(2 * L + 1);
                if (pd.n)
                    k_dn_x<2, 1><<<dim3(R, (H + 7) / 8), 128, 0, st>>>(w.dnc, r.KB, r.act, r.ids, r.rw, db, r.part, pd);
                else
                    k_dn_x<2><<<dim3(R, (H + 7) / 8), 128, 0, st>>>(w.dnc, r.KB, r.act, r.ids, r.rw, db, r.part, pd);
            }
            else if (!cfg.dn_old && !cfg.tailpf_dn && r.KB <= 32)
                k_dn_n<1><<<dim3(R, (H + 7) / 8), 256, 0, st>>>(w.dnc, r.KB, r.act, r.ids, r.rw, db, r.part);
            else if (!cfg.dn_old && !cfg.tailpf_dn && r.KB <= 64)
                k_dn_n<2><<<dim3(R, (H + 7) / 8), 256, 0, st>>>(w.dnc, r.KB, r.act, r.ids, r.rw, db, r.part);
            else
                k_dn<<<dim3((H + 7) / 8, R), 256, 0, st>>>(w.dnc, r.KB, r.act, r.ids, r.rw, db, r.part,
                                                     cfg.tailpf_dn && L + 1 < NL ? (const void*)r.L[L + 1].wqkv : nullptr, cfg.tailpf_dn);
        }
        const bf16* nxt = L + 1 < NL ? r.L[L + 1].n1 : r.nf;
        if (p2p && cfg.ar_split)
            k_ar2<<<8, 128, 0, st>>>(r.part, r.Hs, nxt, r.XN, r.ar, r.rank, ngpu, r.step, 2 * L + 1, r.aux);
        else if (art)
            k_ar_t<<<R, 960, 0, st>>>(r.part, r.Hs, nxt, r.XN, r.ar, r.rank, ngpu, r.step, 2 * L + 1,
                                      cfg.tailpf ? (L + 1 < NL ? (const void*)r.L[L + 1].wqkv : (const void*)(r.s8 ? (const void*)r.s8 : (const void*)r.lm)) : nullptr,
                                      std::min<size_t>(cfg.tailpf, (size_t)r.nrows * H * 2), pd.n > 0);
        else if (p2p)
            k_ar<<<R, 960, 0, st>>>(r.part, r.Hs, nxt, r.XN, r.ar, r.rank, ngpu, r.step, 2 * L + 1,
                                    cfg.tailpf ? (L + 1 < NL ? (const void*)r.L[L + 1].wqkv : (const void*)(r.s8 ? (const void*)r.s8 : (const void*)r.lm)) : nullptr,
                                    std::min<size_t>(cfg.tailpf, (size_t)r.nrows * H * 2));
        else
            k_ar_host<<<R, 960, 0, st>>>(r.part, r.Hs, nxt, r.XN, r.ar, r.rank, ngpu, r.step, 2 * L + 1);
        if (dumping && r.rank == 0 && dump.layers && dump.rows > 0)
            CU(cudaMemcpyAsync(dump.layers + (size_t)L * dump.rows * H, r.Hs, H * 4, cudaMemcpyDeviceToHost, st));
        if (r.df) df_tap(r, L, R);   // [gptoss-r15-dflash] residual taps of the step's rows
    }
    if (smode == 2) {
        // [gptoss-r15-samp2] screen -> score bounds with each row's noise -> threshold of all cards -> exact logits of the
        // candidates into the logit rows -> the full head's draw kernels over them (kernels/sample_head.cuh)
        const int nb = (r.vn + 31) / 32, nbg = (r.vn + 1023) / 1024, nbs = (r.vn + SAMP_ROWS - 1) / SAMP_ROWS;
        const bool scm = R > 1 && cfg.lm_screen_mma;
        k_xmax<<<R, 960, 0, st>>>(r.XN, r.xmax);
        if (R == 1)
            k_lm_screen1<<<nb, 256, 0, st>>>(r.s8, r.s8base, r.XN, r.xmax, r.vn, r.lmlo, r.lmhi, r.lomax);
        else if (scm && R <= 8)
            k_lm_screen_m<1><<<(r.vn + 127) / 128, 256, 0, st>>>(r.s8, r.s8base, r.XN, r.xmax, r.vn, r.lmlo, r.lmhi, r.lomax, R);
        else if (scm)
            k_lm_screen_m<2><<<(r.vn + 127) / 128, 256, 0, st>>>(r.s8, r.s8base, r.XN, r.xmax, r.vn, r.lmlo, r.lmhi, r.lomax, R);
        else
            k_lm_screen<<<nb, 256, 0, st>>>(r.s8, r.s8base, r.XN, r.xmax, r.vn, r.lmlo, r.lmhi, r.lomax, R);
        k_lm_gnoise<<<dim3(nbg, R), 1024, 0, st>>>(r.lmlo, r.lmhi, r.vn, r.v0, r.sp, r.pos, r.lomax, r.pen);   // lomax: now of the score bounds
        k_lm_thr<<<R, 1024, 0, st>>>(r.lomax, nbg, r.tb, r.rank, ngpu, r.step, r.thr);
        k_lm_rescore_w<<<dim3((nb + 7) / 8, R), 256, 0, st>>>(r.lm, r.XN, r.lmhi, r.thr, r.vn, r.logits);
        k_samp_a<<<dim3(nbs, R), 1024, 0, st>>>(r.logits, r.vn, r.v0, r.sp, r.pos, r.sblk, r.pen);
        k_samp_b<<<R, 1024, 0, st>>>(r.sblk, nbs, r.sp, r.sout, r.res);
    } else if (sampled) {   // [srv-gptoss-capi] full head, then per row the Gumbel draw (or argmax) + the 64 largest (kernels/sample_head.cuh)
        const int nb = (r.vn + SAMP_ROWS - 1) / SAMP_ROWS;
        k_gemv<4><<<(r.vn + 31) / 32, 256, 0, st>>>(r.lm, r.vn, H, r.XN, nullptr, r.logits, R, H, r.vn);
        k_samp_a<<<dim3(nb, R), 1024, 0, st>>>(r.logits, r.vn, r.v0, r.sp, r.pos, r.sblk, r.pen);
        k_samp_b<<<R, 1024, 0, st>>>(r.sblk, nb, r.sp, r.sout, r.res);
        CU(cudaMemcpyAsync(r.sout_host, r.sout, (size_t)R * SAMP_OUT * 4, cudaMemcpyDeviceToHost, st));
        k_samp_copy<<<64, 256, 0, st>>>(r.logits, r.vn, r.sp, r.slog_host, r.v0, r.pen);   // mapped host memory (row 0, cands only)
    } else if (r.s8 && !(dumping && dump.logits)) {
        const int nb = (r.vn + 31) / 32;
        // screen: bounds only (the result is the exact rescoring), so its form may differ between row counts. One row:
        // the scalar screen (234 us on card A); more rows: one pass with the rows as tensor-core columns (~400 us for
        // 2..16 rows; the scalar row loop costs 240 us per row). GPTOSS_LM_SCREEN=scalar keeps the row loop.
        const bool scm = R > 1 && cfg.lm_screen_mma;
        const int nbs = scm ? (r.vn + 127) / 128 : nb;   // blocks of the screen = entries of lomax per row
        k_xmax<<<R, 960, 0, st>>>(r.XN, r.xmax);
        if (R == 1)
            k_lm_screen1<<<nb, 256, 0, st>>>(r.s8, r.s8base, r.XN, r.xmax, r.vn, r.lmlo, r.lmhi, r.lomax);
        else if (scm && R <= 8)
            k_lm_screen_m<1><<<nbs, 256, 0, st>>>(r.s8, r.s8base, r.XN, r.xmax, r.vn, r.lmlo, r.lmhi, r.lomax, R);
        else if (scm)
            k_lm_screen_m<2><<<nbs, 256, 0, st>>>(r.s8, r.s8base, r.XN, r.xmax, r.vn, r.lmlo, r.lmhi, r.lomax, R);
        else
            k_lm_screen<<<nb, 256, 0, st>>>(r.s8, r.s8base, r.XN, r.xmax, r.vn, r.lmlo, r.lmhi, r.lomax, R);
        k_lm_thr<<<R, 1024, 0, st>>>(r.lomax, nbs, r.tb, r.rank, ngpu, r.step, r.thr);
        k_lm_rescore<<<dim3((nb + 7) / 8, R), 256, 0, st>>>(r.lm, r.XN, r.lmhi, r.thr, r.vn, r.lbv, r.lbi);
        k_argbest<<<R, 1024, 0, st>>>(r.lbv, r.lbi, ((nb + 7) / 8) * 8, r.v0, r.res);
    } else {
        k_gemv<4><<<(r.vn + 31) / 32, 256, 0, st>>>(r.lm, r.vn, H, r.XN, nullptr, r.logits, R, H, r.vn);
        k_argmax<<<R, 1024, 0, st>>>(r.logits, r.vn, r.v0, r.res);
    }
    CU(cudaMemcpyAsync(r.res_host, r.res, (size_t)R * 8, cudaMemcpyDeviceToHost, st));
    if (dumping && dump.logits) CU(cudaMemcpyAsync(dump.logits + r.v0, r.logits, (size_t)r.vn * 4, cudaMemcpyDeviceToHost, st));
}

