// Shared ops kernels (27B, Flash-Next / Qwen4, GLM): host wrappers. Lines 1371-1487 of ops.cu before the shared-kernels split.
// Holds: set_image_table, embed_gather, rmsnorm, attn_prep, attention_init / attention, rope tables, dn_conv, dn_prefill(_fused).
// Piece of ops.cu, included there at file scope in the old order; not a standalone file.
void set_image_table(const bf16* table) {
    CUDA_CHECK(cudaMemcpyToSymbol(g_img_table, &table, sizeof(table)));
}

void embed_gather(const bf16* table, const int* tokens, int m, int hidden, float* resid,
                  cudaStream_t st) {
    CHECK(hidden % 8 == 0, "embed hidden");
    embed_kernel<<<m, 640, 0, st>>>(table, tokens, hidden, resid);
}

void rmsnorm(const float* x, const bf16* w, int m, int n, float eps, bf16* out, cudaStream_t st,
             __half* xh) {
    rmsnorm_kernel<<<m, 512, 0, st>>>(x, w, n, eps, out, xh);
}

void attn_prep(const float* proj, int ld, const AttnShape& s, const bf16* qn_w, const bf16* kn_w,
               float eps, const float* inv_freq, const int* pos, int m, bf16* q_out, void* kc,
               void* vc, cudaStream_t st) {
    attn_prep_kernel<<<dim3(m, s.nq + 2 * s.nkv), 256, 0, st>>>(proj, ld, s, qn_w, kn_w, eps,
                                                               inv_freq, pos, q_out, kc, vc);
}

size_t attn_work_floats(const AttnShape& s) {
    return (size_t)s.nkv * kAttnSplits * kMaxGroup * (256 + 2);
}

constexpr size_t kAttnSmem =
    kMaxGroup * 256 * 2 + kTile * kKPad * 2 + kMaxGroup * kTile * 4 + 3 * kMaxGroup * 4;

void attention_init() {
    attention_decode_tc_init();
    CUDA_CHECK(cudaFuncSetAttribute(attn_split_kernel<8>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kAttnSmem));
    CUDA_CHECK(cudaFuncSetAttribute(attn_split_kernel<16>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kAttnSmem));
    CUDA_CHECK(cudaFuncSetAttribute(attn_split_kernel<24>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kAttnSmem));
    CUDA_CHECK(cudaFuncSetAttribute(attn_split_kernel<48>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kAttnSmem));
}

void attention(const bf16* q, const void* kc_, const void* vc_, const AttnShape& s,
               const float* proj, int ld, const int* pos, int m, float* work, bf16* out,
               cudaStream_t st, __half* xh) {
    const bf16* kc = (const bf16*)kc_;  // bf16 view for the CUDA-core fallback
    const bf16* vc = (const bf16*)vc_;
    int G = 0;
    for (int k = 0; k < s.nkv; k++) G = std::max(G, (s.kv_qe[k] - s.kv_qb[k]) * m);
    CHECK(G <= kMaxGroup, "attention group too large");
    static const bool use_cuda_cores = env_int("QE_ATTN_CC", 0);
    CHECK(!use_cuda_cores || s.fp8 || s.split == 0, "the CUDA-core attention has no shared-prefix path");
    const dim3 grid(s.nkv, kAttnSplits);
    for (int j = 0; j < s.nkv; j++)
        CHECK(!use_cuda_cores || s.fp8 || pm_full(s.kv_pm[j]), "the CUDA-core attention has no position-split path");
    if (!use_cuda_cores || s.fp8)
        attention_decode_tc(q, kc_, vc_, s, pos, m, work, G, st);
    else if (G <= 8)
        attn_split_kernel<8><<<grid, 256, kAttnSmem, st>>>(q, kc, vc, s, pos, m, work);
    else if (G <= 16)
        attn_split_kernel<16><<<grid, 256, kAttnSmem, st>>>(q, kc, vc, s, pos, m, work);
    else if (G <= 24)
        attn_split_kernel<24><<<grid, 256, kAttnSmem, st>>>(q, kc, vc, s, pos, m, work);
    else
        attn_split_kernel<48><<<grid, 256, kAttnSmem, st>>>(q, kc, vc, s, pos, m, work);
    const bool dec8 = s.fp8 && attention_dec8_enabled();
    if (xchg_on(s)) attn_stats_kernel<<<stats_blocks(s, m), 256, 0, st>>>(work, s, pos, m, dec8);
    attn_combine_kernel<<<dim3(m, s.nq), 256, 0, st>>>(work, s, proj, ld, m, out, pos, dec8, xh);
}

void rope_table(const AttnShape& s, const int* pos, int m, const float* inv_freq, double2* tab, cudaStream_t st) {
    rope_table_kernel<<<m, 32, 0, st>>>(s, pos, inv_freq, tab);
}

void rope_table_seg(const AttnSegs& g, const AttnShape& s, const float* inv_freq, double2* tab, cudaStream_t st) {
    (void)s;
    rope_table_seg_kernel<<<dim3(g.max_m, g.n), 32, 0, st>>>(g, inv_freq, tab);
}

void dn_conv(const float* proj, int ld, int ch, const bf16* conv_w, bf16* hist, const int* pos,
             int m, float* out, cudaStream_t st) {
    if (m <= kMaxGemvW4Tokens) {  // prefill / single path only (batched steps use dn_conv_seg)
        dn_conv_kernel<<<(ch + 255) / 256, 256, 0, st>>>(proj, ld, ch, conv_w, hist, pos, m, out);
        return;
    }
    dn_conv_par_kernel<<<dim3((ch + 255) / 256, m), 256, 0, st>>>(proj, ld, ch, conv_w, hist, pos, m, out);
    dn_conv_hist_kernel<<<(ch + 255) / 256, 256, 0, st>>>(proj, ld, ch, hist, pos, m);
}

bool dn_prefill_fused(int m) {
    const bool on = env_int("QE_DN_CQK", 1) != 0;
    return on && dn_chunk_min() > 0 && m >= dn_chunk_min() && m > kMaxGemvW4Tokens;
}

void dn_prefill(const float* proj, int ld, int ch, const bf16* conv_w, bf16* hist, const int* pos,
                const DeltaShape& s, const float* ab, const float* A, const float* dt_bias, float* S,
                size_t slot_floats, const int* cur, int m, float* cv, float* qk, float* gb, float* o,
                cudaStream_t st, int slot_off) {
    if (env_int("QE_DN_PREPF", 0)) {  // the chunk prep computes the front end itself (no qk / cv / gb)
        const DnConvIn ci{proj, ld, conv_w, hist, pos, ab, A, dt_bias};
        dn_core_chunked(cv, ch, s, qk, gb, S, slot_floats, cur, m, o, st, slot_off, false, &ci);
        dn_conv_hist_kernel<<<(ch + 255) / 256, 256, 0, st>>>(proj, ld, ch, hist, pos, m);
        return;
    }
    const bool h16 = env_int("QE_DN_H16", 0) != 0 && env_int("QE_DN_CQKW", 0) != 0;
    if (h16)  // windowed, fp16 q / k / v for the chunk prep
        dn_convqk_win_kernel<true><<<dim3((m + kConvTW - 1) / kConvTW, 2 * s.nk + s.nv + 1), 128, 0, st>>>(
            proj, ld, ch, conv_w, hist, pos, m, cv, s, ab, A, dt_bias, qk, gb);
    else if (env_int("QE_DN_CQKW", 0))  // windowed: proj read once per value
        dn_convqk_win_kernel<false><<<dim3((m + kConvTW - 1) / kConvTW, 2 * s.nk + s.nv + 1), 128, 0, st>>>(
            proj, ld, ch, conv_w, hist, pos, m, cv, s, ab, A, dt_bias, qk, gb);
    else
        dn_convqk_par_kernel<<<dim3(m, 2 * s.nk + s.nv + 1), 128, 0, st>>>(proj, ld, ch, conv_w, hist, pos, cv, s,
                                                                       ab, A, dt_bias, qk, gb);
    dn_conv_hist_kernel<<<(ch + 255) / 256, 256, 0, st>>>(proj, ld, ch, hist, pos, m);
    dn_core_chunked(cv, ch, s, qk, gb, S, slot_floats, cur, m, o, st, slot_off, h16);
}

