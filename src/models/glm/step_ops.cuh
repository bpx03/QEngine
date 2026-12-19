// GLM engine: worker GEMM / projection wrappers, all-reduce, mHC pre / merge, L2 prefetch. Lines 865-988 of src/glm/glm.cu before the split.
// Holds: Worker::gemm_f16, Worker::gemm_bf16, Worker::lin, Worker::sgemm, Worker::allreduce, Worker::mhc_pre, Worker::pmerge and more (each top-level name is in the piece).
// A piece of engine.cu, included there inside namespace glm after memory_acts.cuh; not a standalone header.
void Worker::gemm_f16(const __half* Wt, const __half* X, __half* Y, int N, int T, int K) {
    const __half one = __float2half(1.f), zero = __float2half(0.f);
    CUBLAS_CHECK(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &one, Wt, CUDA_R_16F, K, X, CUDA_R_16F, K, &zero,
                              Y, CUDA_R_16F, N, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT));
}
void Worker::gemm_bf16(const bf16* Wt, const bf16* X, float* Y, int N, int T, int K, int ldy, float beta) {
    const float one = 1.f;
    CUBLAS_CHECK(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &one, Wt, CUDA_R_16BF, K, X, CUDA_R_16BF, K, &beta,
                              Y, CUDA_R_32F, ldy < 0 ? N : ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}
void Worker::lin(const W8& w, const float* xf32, const bf16* xb16, float* Y, int T, int ldy, bool acc, int ldx,
                 const int* dp, int nskip) {
    if (ldy < 0) ldy = w.N;
    if (T <= MAXR) {
        if (E->w8a8) {  // two-pass int8 activations + dp4a (the fp32 path is instruction-bound for several rows)
            const int lx = ldx < 0 ? w.K : ldx;
            if (xf32) quant_x<float>(xf32, lx, w.K, T, qx, qxs, st);
            else quant_x<bf16>(xb16, lx, w.K, T, qx, qxs, st);
            if (w.q4) gemv4q(w.q4, w.s, w.N, w.K, qx, qxs, Y, ldy, T, acc, st);
            else gemv8q(w.q, w.s, w.N, w.K, qx, qxs, Y, ldy, T, acc, st, dp, nskip);
        } else {
            CHECK(!w.q4, "INT4 weights need GLM_W8A8=1");
            gemv8(w.q, w.s, w.N, w.K, xf32, xb16, ldx < 0 ? w.K : ldx, Y, ldy, T, acc, st);
        }
        return;
    }
    CHECK(xb16 && ldx < 0, "lin: GEMM path needs bf16 rows");
    const int rows = (int)(deq_n / w.K);
    for (int n0 = 0; n0 < w.N; n0 += rows) {
        const int nc = std::min(rows, w.N - n0);
        if (w.q4) dequant4(w.q4 + (size_t)n0 * (w.K / 2), w.s + (size_t)n0 * (w.K / 128), nc, w.K, deq, st);
        else dequant8(w.q + (size_t)n0 * w.K, w.s + (size_t)n0 * (w.K / 128), nc, w.K, deq, st);
        gemm_bf16(deq, xb16, Y + n0, nc, T, w.K, ldy, acc ? 1.f : 0.f);
    }
}

void Worker::sgemm(const float* Wt, const float* X, float* Y, int N, int T, int K, int ldw, int ldx, int ldy) {
    const float one = 1.f, zero = 0.f;
    CUBLAS_CHECK(cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &one, Wt, ldw < 0 ? K : ldw, X, ldx < 0 ? K : ldx,
                             &zero, Y, ldy < 0 ? N : ldy));
}

void Worker::allreduce(int T) {
    if (p.ngpu == 1) {
        CUDA_CHECK(cudaMemcpyAsync(sum, part, (size_t)T * H * 4, cudaMemcpyDeviceToDevice, st));
        return;
    }
    if (ar_idx >= 0 && T <= MAXR) {
        if (E->ar_ll && E->ar_ll12) ar_ll12(part, sum, T * H, par, p.rank, p.ngpu, ar_seq ? ar_seq : d_seq, ar_idx++, st);
        else if (E->ar_ll) ar_ll(part, sum, T * H, par, p.rank, p.ngpu, ar_seq ? ar_seq : d_seq, ar_idx++, st);
        else ar_p2p(part, sum, T * H, par, p.rank, p.ngpu, ar_seq ? ar_seq : d_seq, ar_idx++, st);
        return;
    }
    CUDA_CHECK(cudaMemsetAsync(sum, 0, (size_t)T * H * 4, st));
    // prefill rows in blocks of E->ar_rows (the comm buffers stay small: they are not lent from the slab)
    for (int r0 = 0; r0 < T; r0 += E->ar_rows) {
        const int nr = std::min(E->ar_rows, T - r0);
        allreduce_add(sum + (size_t)r0 * H, part + (size_t)r0 * H, nr, H, E->comm, p.rank, ctr, st, nullptr, 0.f, nullptr,
                      ll_idx >= 0 && nr <= kMaxBatchRows ? ll_idx++ : -1);
    }
}

void Worker::mhc_pre(int l, int blk, int T, bool have_mix) {
    Layer& Y = L[l];
    if (!have_mix && E->pf_mm && T > MR && E->dump_dir.empty()) {  // mixes + sum of squares in one pass over R
        merge_mix_pf(R, post, comb, nullptr, Y.hc_fn[blk], mixp, T, st);
        have_mix = true;
    }
    if (have_mix) {  // partials mixp[t][16][25] of the merge (fixed summation order in k_mhc_pre)
        if (E->pf_mhc2) mhc_pre_pf(R, Y.hc_base[blk], Y.hc_scale[blk], blk ? Y.post_ln : Y.in_ln, post, comb, xf, xb, T, mixp,
                                   merge_mix_pf_parts(), st);
        else glm::mhc_pre(R, mix, Y.hc_base[blk], Y.hc_scale[blk], blk ? Y.post_ln : Y.in_ln, post, comb, xf, xb, T, st, true,
                          nullptr, mixp, merge_mix_pf_parts());
        return;
    }
    sgemm(Y.hc_fn[blk], R, mix, NMIX, T, RW, -1, -1, MIXS);
    // after a merge (every block but the first after the embedding) its partial sums of squares replace a pass over R
    glm::mhc_pre(R, mix, Y.hc_base[blk], Y.hc_scale[blk], blk ? Y.post_ln : Y.in_ln, post, comb, xf, xb, T, st, false,
                 E->pf_ss && (l > 0 || blk == 1) ? ssp : nullptr);
}
bool Worker::pmerge(int l, int blk, int T) {
    // [glm-steer] the write merged here: block 1's input = layer l's attention output, block 0's = layer l - 1's MLP
    if (blk) steer_w(l, 0, T, cur_seq);
    else steer_w(l - 1, 1, T, cur_seq);
    if (E->pf_mm && l < E->nl && T > MR && E->dump_dir.empty()) {
        merge_mix_pf(R, post, comb, sum, L[l].hc_fn[blk], mixp, T, st);
        return true;
    }
    glm::merge(R, post, comb, sum, T, st, ssp);
    return false;
}
