// GLM engine: MLA + DSA indexer layer. Lines 1079-1225 of src/glm/glm.cu before the split.
// Holds: Worker::mla.
// A piece of engine.cu, included there inside namespace glm after attention_kda.cuh; not a standalone header.
void Worker::mla(int l, int T, int n0) {
    Layer& Y = L[l];
    const int nh = p.nh();
    const int ldq = nh * DN + IH * ID;
    float* proj = big;
    float* wi = proj + (size_t)T * MLA_IN;
    float* qq = wi + (size_t)T * IH;
    float* qlat = qq + (size_t)T * ldq;
    float* ctx = qlat + (size_t)T * nh * KVLR;
    float* ov = ctx + (size_t)T * nh * KVLR;
    float* sc = ov + (size_t)T * nh * DV;
    bf16* qr = bigb;
    lin(Y.mw_in, xf, xb, proj, T);
    mla_prep(proj, Y.q_a_ln, Y.kv_a_ln, Y.ik_w, Y.ik_b, qr, Y.kc, Y.ki, Y.gsc, wi, n0, T, st, nullptr, E->kring);
    lin(Y.mw_q, nullptr, qr, qq, T);
    const int p0 = n0 / POOL, p1 = (n0 + T) / POOL;
    pool_keys(Y.ki, Y.gsc, Y.ape, Y.pk, p0, p1, st, E->kring);
    // indexer + top-k of the query rows split over the cards (pool lists exchanged peer to peer, then expanded on every
    // card): the scores are O(T x pools) and were replicated on every card
    const bool split = E->idx_split && p.ngpu > 1 && p1 > TOPB && T >= 64 * p.ngpu && psel;
    const int q0 = split ? T * p.rank / p.ngpu : 0, q1 = split ? T * (p.rank + 1) / p.ngpu : T;
    int* ps = split ? psel + (size_t)sel_par * mxa * TOPB : nullptr;
    int* pn = split ? pnsel + (size_t)sel_par * mxa : nullptr;
    if (p1 > TOPB) {
        const size_t room = big_n - (size_t)(sc - big);
        const int tb = (int)std::max<size_t>(1, std::min<size_t>(T, room / (size_t)p1));
        for (int t0 = q0; t0 < q1; t0 += tb) {
            const int nt = std::min(tb, q1 - t0);
            if (env_int("GLM_IDX_TC", 1))
                idx_score_tc(qq + (size_t)t0 * ldq + nh * DN, ldq, wi + (size_t)t0 * IH, Y.pk, sc, p1, n0 + t0, nt, st);
            else
                idx_score(qq + (size_t)t0 * ldq + nh * DN, ldq, wi + (size_t)t0 * IH, Y.pk, sc, p1, n0 + t0, nt, st);
            if (split) select_tokens(sc, p1, n0 + t0, d_sel + (size_t)t0 * MAXSEL, pn + t0, nt, st, nullptr, ps + (size_t)t0 * TOPB);
            else select_tokens(sc, p1, n0 + t0, d_sel + (size_t)t0 * MAXSEL, d_nsel + t0, nt, st);
        }
        if (split) {
            for (auto& wp : E->W) {
                Worker& o = *wp;
                if (o.p.rank == p.rank) continue;
                const size_t off = (size_t)sel_par;
                CUDA_CHECK(cudaMemcpyPeerAsync(o.psel + off * o.mxa * TOPB + (size_t)q0 * TOPB, o.dev, ps + (size_t)q0 * TOPB, dev,
                                               (size_t)(q1 - q0) * TOPB * 4, st));
                CUDA_CHECK(cudaMemcpyPeerAsync(o.pnsel + off * o.mxa + q0, o.dev, pn + q0, dev, (size_t)(q1 - q0) * 4, st));
            }
            CUDA_CHECK(cudaEventRecord(ev_sel, st));
            E->host_barrier();  // every card has recorded its event
            for (auto& wp : E->W)
                if (wp->p.rank != p.rank) CUDA_CHECK(cudaStreamWaitEvent(st, wp->ev_sel, 0));
            E->host_barrier();  // nobody re-records its event before the others waited on it
            sel_expand(ps, pn, n0, d_sel, d_nsel, T, st);
            sel_par ^= 1;
        }
    } else {
        CUDA_CHECK(cudaMemsetAsync(d_nsel, 0xff, (size_t)T * 4, st));
    }
    // q_lat[t][h] = q[t][h] . WUK[h]
    const float one = 1.f, zero = 0.f;
    const bool ubf = E->pf_ubf && Y.wuk_b && Y.wuv_b && T > MR;  // round 10: bf16 tensor cores (GLM_PF_UBF=0: fp32 SGEMM)
    if (ubf) {
        bf16* qqb = bigb;  // qr is consumed
        f2b_rows(qq, ldq, qqb, nh * DN, T, st);
        CUBLAS_CHECK(cublasGemmStridedBatchedEx(cb, CUBLAS_OP_N, CUBLAS_OP_N, KVLR, T, DN, &one, Y.wuk_b, CUDA_R_16BF, KVLR,
                                                (long long)DN * KVLR, qqb, CUDA_R_16BF, nh * DN, DN, &zero, qlat, CUDA_R_32F,
                                                nh * KVLR, KVLR, nh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    } else
        CUBLAS_CHECK(cublasSgemmStridedBatched(cb, CUBLAS_OP_N, CUBLAS_OP_N, KVLR, T, DN, &one, wuk32(Y, st), KVLR,
                                               (long long)DN * KVLR, qq, ldq, DN, &zero, qlat, nh * KVLR, KVLR, nh));
    if (T >= 64 && env_int("GLM_MLA_TC", 1)) {  // tensor cores: per block of queries, GEMMs over the union of their keys
        const float one_ = 1.f, zero_ = 0.f;
        int fb0 = 0, fb1 = 0;  // pending run of fallback query blocks [fb0, fb1)
        auto flush_fb = [&]() {
            if (fb1 > fb0) mla_attn_tc(qlat, Y.kc, d_sel, d_nsel, ctx, nh, n0, fb0, fb1 - fb0, 1.f / 16.f, st);
            fb0 = fb1 = 0;
        };
        // r12 (prefill review F1 fix A): the unions of every query block of this call in one pass and one D2H + sync
        // (was one per 64-query block: 512 syncs per layer at 32K); GLM_PF_UBATCH=0: per block as before
        const bool ubatch = E->pf_ubatch;
        const int nw_all = (n0 + T + 31) / 32 + 1;
        if (ubatch) {
            CHECK((T + UQB - 1) / UQB <= ublk_n && nw_all <= uw, "MLA union batch: %d blocks / %d words", (T + UQB - 1) / UQB, nw_all);
            mla_union_all(d_sel, d_nsel, T, UQB, n0, nw_all, uw, ubits, upre, d_u, st);
            CUDA_CHECK(cudaMemcpyAsync(h_ublk, d_u, (size_t)((T + UQB - 1) / UQB) * 4, cudaMemcpyDeviceToHost, st));
            const auto t0 = std::chrono::steady_clock::now();
            CUDA_CHECK(cudaStreamSynchronize(st));
            hw_mla_us += glm_us_since(t0);
        }
        for (int t0 = 0; t0 < T; t0 += UQB) {
            const int nb = std::min(UQB, T - t0);
            int U = 0;
            const unsigned* bb = ubits;
            const int* pb = upre;
            if (ubatch) {
                U = h_ublk[t0 / UQB];
                bb = ubits + (size_t)(t0 / UQB) * uw;
                pb = upre + (size_t)(t0 / UQB) * uw;
            } else {
                mla_union(d_sel, d_nsel, t0, nb, n0, E->ctx, ubits, upre, ukeys, d_u, st);
                CUDA_CHECK(cudaMemcpyAsync(&U, d_u, 4, cudaMemcpyDeviceToHost, st));
                CUDA_CHECK(cudaStreamSynchronize(st));
            }
            const int Up = (U + 7) & ~7;
            if (Up > ucap) {  // a huge union (sparse queries at depth): per-query tensor-core kernel (GLM_MLA_SPTC=0: CUDA cores)
                // round 10: consecutive fallback blocks go out as one launch after the loop (a 64-CTA grid per block
                // left most SMs idle; GLM_PF_SPB=0: per block)
                if (E->pf_spb && env_int("GLM_MLA_SPTC", 1)) {
                    if (fb1 == t0) fb1 = t0 + nb;
                    else { flush_fb(); fb0 = t0; fb1 = t0 + nb; }
                    continue;
                }
                if (env_int("GLM_MLA_SPTC", 1))
                    mla_attn_tc(qlat, Y.kc, d_sel, d_nsel, ctx, nh, n0, t0, nb, 1.f / 16.f, st);
                else
                    mla_attn(qlat + (size_t)t0 * nh * KVLR, Y.kc, d_sel + (size_t)t0 * MAXSEL, d_nsel + t0,
                             ctx + (size_t)t0 * nh * KVLR, nh, n0 + t0, nb, 1.f / 16.f, st);
                continue;
            }
            if (ubatch) mla_ukeys(bb, pb, (n0 + t0 + nb + 31) / 32 + 1, ukeys, st);
            CUDA_CHECK(cudaMemsetAsync(umask, 0, (size_t)nb * Up, st));
            CUDA_CHECK(cudaMemsetAsync(ukb + (size_t)U * KVLR, 0, (size_t)(Up - U) * KVLR * 2 + 16, st));
            mla_union_rest(Y.kc, d_sel, d_nsel, bb, pb, ukeys, U, t0, nb, n0, ukb, umask, st);
            qscale(qlat + (size_t)t0 * nh * KVLR, uqb, (size_t)nb * nh * KVLR, 1.f / 16.f, st);
            gemm_bf16(ukb, uqb, uS, Up, nb * nh, KVLR);
            usoftmax(uS, umask, Up, nh, nb * nh, uP, st);
            CUBLAS_CHECK(cublasGemmEx(cb, CUBLAS_OP_N, CUBLAS_OP_N, KVLR, nb * nh, Up, &one_, ukb, CUDA_R_16BF, KVLR, uP,
                                      CUDA_R_16BF, Up, &zero_, ctx + (size_t)t0 * nh * KVLR, CUDA_R_32F, KVLR,
                                      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        }
        flush_fb();
    } else {
        mla_attn(qlat, Y.kc, d_sel, d_nsel, ctx, nh, n0, T, 1.f / 16.f, st);
    }
    // ov[t][h] = WUV[h] . ctx[t][h]
    bf16* ovb = bigb;
    if (ubf) {  // ctx -> bf16 into the (free) qlat rows, ov straight to bf16
        bf16* ctxb = reinterpret_cast<bf16*>(qlat);
        f2b(ctx, ctxb, (size_t)T * nh * KVLR, st);
        CUBLAS_CHECK(cublasGemmStridedBatchedEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, DV, T, KVLR, &one, Y.wuv_b, CUDA_R_16BF, KVLR,
                                                (long long)DV * KVLR, ctxb, CUDA_R_16BF, nh * KVLR, KVLR, &zero, ovb,
                                                CUDA_R_16BF, nh * DV, DV, nh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    } else {
        CUBLAS_CHECK(cublasSgemmStridedBatched(cb, CUBLAS_OP_T, CUBLAS_OP_N, DV, T, KVLR, &one, wuv32(Y, st), KVLR,
                                               (long long)DV * KVLR, ctx, nh * KVLR, KVLR, &zero, ov, nh * DV, DV, nh));
        f2b(ov, ovb, (size_t)T * nh * DV, st);
    }
    lin(Y.mo, nullptr, ovb, part, T);
}

