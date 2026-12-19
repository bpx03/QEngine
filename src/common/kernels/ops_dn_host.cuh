// Shared ops kernels (27B, Flash-Next / Qwen4, GLM): DeltaNet host wrappers. Lines 2195-2494 of ops.cu before the shared-kernels split.
// Holds: dn_core, dn_replay, attention_seg, dn_conv_seg, dn_core_seq, convqk, dn_core_only, dn_single_begin, dn_trim, defer / direct switches, stash / flush / commit, dn_out, silu_mul, argmax_local / argmax_final.
// Piece of ops.cu, included there at file scope in the old order; not a standalone file.
void dn_core(const float* conv_out, int ch, const DeltaShape& s, const float* ab, const float* A,
             const float* dt_bias, float* S, size_t slot_floats, const int* cur, int m,
             bool write_all, float* qk, float* gb, float* o, cudaStream_t st, int slot_off,
             const int* pn, const float* pend) {
    dn_qk_kernel<<<dim3(m, s.nk + 1), 128, 0, st>>>(conv_out, ch, s, ab, A, dt_bias, qk, gb);
    const int cmin = dn_chunk_min();
    if (!write_all && cmin > 0 && m >= cmin) {  // prefill: chunked form on tensor cores
        dn_core_chunked(conv_out, ch, s, qk, gb, S, slot_floats, cur, m, o, st, slot_off);
        return;
    }
    if (dn_core2(conv_out, ch, s, qk, gb, S, slot_floats, cur, m, write_all, o, slot_off, pn, pend, st)) return;
    dn_core_kernel<<<dim3(s.nv, 8), 128, 0, st>>>(conv_out, ch, s, qk, gb, S, slot_floats, cur, m,
                                                  write_all, o, slot_off, pn, pend);
}

__global__ void add_int_kernel(int* dst, const int* src, int off) { QE_IDLE_PROBE_SITE; *dst = *src + off; }
void add_int(int* dst, const int* src, int off, cudaStream_t st) {
    add_int_kernel<<<1, 1, 0, st>>>(dst, src, off);
}

__global__ void copy_int_kernel(int* dst, const int* src) { QE_IDLE_PROBE_SITE; *dst = *src; }
void copy_int(int* dst, const int* src, cudaStream_t st) { copy_int_kernel<<<1, 1, 0, st>>>(dst, src); }

void dn_replay(const DnReplay& r, int ch, const DeltaShape& s, size_t slot_floats, const int* cur,
               const int* acc, cudaStream_t st) {
    CHECK(kStateSlots == 2, "replay assumes ping-pong slots");
    dn_replay_kernel<<<dim3(r.n, s.nv, 8), 128, 0, st>>>(r, ch, s, slot_floats, cur, acc);
}

void attention_seg(const AttnSegs& g, const AttnShape& s, int ld, const bf16* qn_w,
                   const bf16* kn_w, float eps, const float* inv_freq, cudaStream_t st) {
    if (!(s.fp8 && attention_dec8_enabled())) {  // other kernels: one call per sequence
        // (the stats exchange has one flag value and receive slot per launch: several sequences
        // through attention() would share them, so split heads need the batched fp8 path)
        CHECK(!xchg_on(s), "position-split heads need the fp8 batched attention (QE_KV_FP8=1, QE_MTP_FP8=1)");
        for (int z = 0; z < g.n; z++) {
            const AttnSeg& c = g.c[z];
            AttnShape a = s;
            a.max_t = c.max_t;
            a.split = c.split;
            a.kc2 = c.kc2;
            a.vc2 = c.vc2;
            a.xrow0 = seg_row0(g, z);
            a.rdelta = c.rdelta;  // [gh49] this sequence's RoPE shift and no prompt-chunk rows, as seq_view(c)
            a.rpos3 = nullptr;
            attn_prep_kernel<<<dim3(c.m, s.nq + 2 * s.nkv), 256, 0, st>>>(c.proj, ld, a, qn_w, kn_w, eps,
                                                                       inv_freq, c.pos, c.q, c.kc, c.vc);
            // [gh49] c.xh too: the o projection after a batched step reads the XH copy on the H16 path
            attention(c.q, c.kc, c.vc, a, c.proj, ld, c.pos, c.m, c.work, c.out, st, c.xh);
        }
        return;
    }
    attn_prep_seg_kernel<<<dim3(g.max_m, s.nq + 2 * s.nkv, g.n), 256, 0, st>>>(g, ld, s, qn_w, kn_w, eps,
                                                                           inv_freq);
    CUDA_CHECK(cudaGetLastError());
    int G = 0;
    for (int k = 0; k < s.nkv; k++) G = std::max(G, (s.kv_qe[k] - s.kv_qb[k]) * g.max_m);
    CHECK(G <= kMaxGroup, "attention group too large");
    attention_dec8_seg(g, s, G, st);
    CUDA_CHECK(cudaGetLastError());
    if (xchg_on(s)) attn_stats_seg_kernel<<<dim3(stats_blocks(s, g.max_m), 1, g.n), 256, 0, st>>>(g, s, true);
    attn_combine_seg_kernel<<<dim3(g.max_m, s.nq, g.n), 256, 0, st>>>(g, s, ld, true);
    CUDA_CHECK(cudaGetLastError());
}

void dn_conv_seg(const DnSegs& g, const float* proj, int ld, int ch, const bf16* conv_w, float* out,
                 cudaStream_t st) {
    dn_conv_seg_kernel<<<dim3((ch + 255) / 256, g.n), 256, 0, st>>>(g, proj, ld, ch, conv_w, out);
}

void dn_core_seq(const float* conv_out, int ch, const DeltaShape& s, const float* ab, const float* A,
                 const float* dt_bias, float* S, size_t slot_floats, const int* cur, int m,
                 float* qk, float* gb, float* o, cudaStream_t st) {
    dn_qk_kernel<<<dim3(m, s.nk + 1), 128, 0, st>>>(conv_out, ch, s, ab, A, dt_bias, qk, gb);
    dn_core_kernel<<<dim3(s.nv, 8), 128, 0, st>>>(conv_out, ch, s, qk, gb, S, slot_floats, cur, m,
                                                  false, o, 0, nullptr, nullptr);
}
bool dn_fuse_on() {
    static const bool on = env_int("QE_DN_FUSE", 1);
    return on;
}
void dn_convqk(const float* proj, int ld, int ch, const bf16* conv_w, bf16* hist, const int* pos,
               int m, float* cv, const DeltaShape& s, const float* ab, const float* A,
               const float* dt_bias, float* qk, float* gb, cudaStream_t st, const int* sib) {
    const int nb = s.nk + (s.nv * 128 + 255) / 256 + 1;
    CHECK(m <= 13, "dn_convqk m=%d", m);
    CHECK(!sib || m == 8, "dn_convqk: tree steps have 8 rows (%d)", m);
    dn_convqk_kernel<<<dim3(nb, m), 256, 0, st>>>(proj, ld, ch, conv_w, hist, pos, cv, s, ab, A, dt_bias, qk, gb, sib);
}
void dn_convqk_seg(const DnSegs& g, const float* proj, int ld, int ch, const bf16* conv_w, float* cv,
                   const DeltaShape& s, const float* ab, const float* A, const float* dt_bias,
                   float* qk, float* gb, cudaStream_t st) {
    const int nb = s.nk + (s.nv * 128 + 255) / 256 + 1;
    int mx = 1;
    for (int i = 0; i < g.n; i++) mx = std::max(mx, g.m[i]);
    CHECK(mx <= 13, "dn_convqk_seg m=%d", mx);
    dn_convqk_seg_kernel<<<dim3(nb, mx, g.n), 256, 0, st>>>(g, proj, ld, ch, conv_w, cv, s, ab, A, dt_bias, qk, gb);
}
// recurrence only (q / k / decay / beta already computed)
void dn_core_only(const float* conv_out, int ch, const DeltaShape& s, float* S, size_t slot_floats,
                  const int* cur, int m, bool write_all, const float* qk, const float* gb, float* o,
                  cudaStream_t st, const int* pn, const float* pend, const int* sib) {
    // [q27-dn-core4-1card] single-sequence verification (write_all): dn_core4, CPT value columns per thread group (bit
    // identical to dn_core_kernel). 48 layers x 8 rows, core only: 1 card 1130 -> 575 us (CPT 4), TP2 540 -> 370 (4),
    // TP3 407 -> 340 (2); padded rows below ([q27-dn-core4-occ]). QE_DN_SINGLE_CPT: 0 off (dn_core_kernel), 2 / 4 the
    // unpadded CPT 2 / 4, 3 / 5 / 6 padded CPT 2 / 4 / 1
    static const int scpt = env_int("QE_DN_SINGLE_CPT", -1);
    const int sc = g_dn_single_cpt >= 0 ? g_dn_single_cpt : scpt;  // (tests force the reference: dn_single_cpt_set)
    // [q27-dn-core4-occ] default: padded k / q rows (KS 20, no 4-way bank conflict on the 128-bit loads), CPT 4 at 24 heads
    // (TP2) and CPT 2 otherwise; microbench 48 layers x 8 rows: 1 card 579 -> 490 us, TP2 375 -> 338, TP3 342 -> 281
    // (bit-identical). QE_DN_SINGLE_CPT 2 / 4: the unpadded kernels (as before), 3 / 5 / 6: padded CPT 2 / 4 / 1
    const int cpt = sc >= 0 ? sc : (s.nv > 16 && s.nv < 32) ? 5 : 3;
    // [q27-dn-core4-occ] 3 / 5: CPT 2 / 4 with the padded shared-memory k / q rows (KS 20)
    const int pc0 = pn ? dn_pcap(s) : 0;
    const size_t sm4 = cpt == 2 ? DnCore4<2>::smem(m, pc0) : cpt == 4 ? DnCore4<4>::smem(m, pc0)
                     : cpt == 3 ? DnCore4<2, 20>::smem(m, pc0) : cpt == 6 ? DnCore4<1, 20>::smem(m, pc0)
                     : cpt == 5 ? DnCore4<4, 20>::smem(m, pc0) : (size_t)-1;  // (other values: not this kernel; review L4)
    if (write_all && (cpt == 2 || cpt == 4 || cpt == 3 || cpt == 5 || cpt == 6) && m <= kPendRows && !g_dn_core2_forced() && sm4 <= 48 * 1024) {  // (review L3: larger lazy windows keep the old kernel)
        DnSegs g{};
        g.n = 1;
        g.r0[0] = 0;
        g.m[0] = m;
        g.S[0] = S;
        g.cur[0] = cur;
        g.pn[0] = pn;
        g.pend[0] = pend;
        g.fin[0] = false;
        const int pc = pn ? dn_pcap(s) : 0;  // (no pending rows: no room for them)
        g_dn_ran.store(cpt, std::memory_order_relaxed);
        g.sib = sib;
        if (sib) {  // [q27-sib] tree steps: the padded default kernels only
            CHECK(cpt == 3 || cpt == 5, "dn_core_only: tree steps need QE_DN_SINGLE_CPT 3 / 5 (%d)", cpt);
            if (cpt == 3)
                dn_core4_seg_kernel<2, 20, true><<<dim3(s.nv, 4, 1), 128, DnCore4<2, 20>::smem(m, pc), st>>>(g, conv_out, ch, s, qk, gb, slot_floats, o);
            else
                dn_core4_seg_kernel<4, 20, true><<<dim3(s.nv, 2, 1), 128, DnCore4<4, 20>::smem(m, pc), st>>>(g, conv_out, ch, s, qk, gb, slot_floats, o);
            return;
        }
        if (cpt == 2)
            dn_core4_seg_kernel<2><<<dim3(s.nv, 4, 1), 128, DnCore4<2>::smem(m, pc), st>>>(g, conv_out, ch, s, qk, gb, slot_floats, o);
        else if (cpt == 4)
            dn_core4_seg_kernel<4><<<dim3(s.nv, 2, 1), 128, DnCore4<4>::smem(m, pc), st>>>(g, conv_out, ch, s, qk, gb, slot_floats, o);
        else if (cpt == 6)
            dn_core4_seg_kernel<1, 20><<<dim3(s.nv, 8, 1), 128, DnCore4<1, 20>::smem(m, pc), st>>>(g, conv_out, ch, s, qk, gb, slot_floats, o);
        else if (cpt == 3)
            dn_core4_seg_kernel<2, 20><<<dim3(s.nv, 4, 1), 128, DnCore4<2, 20>::smem(m, pc), st>>>(g, conv_out, ch, s, qk, gb, slot_floats, o);
        else {
            CHECK(cpt == 5, "dn_core_only: variant %d", cpt);
            dn_core4_seg_kernel<4, 20><<<dim3(s.nv, 2, 1), 128, DnCore4<4, 20>::smem(m, pc), st>>>(g, conv_out, ch, s, qk, gb, slot_floats, o);
        }
        return;
    }
    CHECK(!sib, "dn_core_only: a tree step took another kernel");
    if (dn_core2(conv_out, ch, s, qk, gb, S, slot_floats, cur, m, write_all, o, 0, pn, pend, st)) return;
    g_dn_ran.store(0, std::memory_order_relaxed);
    dn_core_kernel<<<dim3(s.nv, 8), 128, 0, st>>>(conv_out, ch, s, qk, gb, S, slot_floats, cur, m,
                                                  write_all, o, 0, pn, pend);
}

__global__ void dn_single_begin_kernel(int* cur, int* save, int* pn) { QE_IDLE_PROBE_SITE;
    *save = *cur;
    pn[1] = 0;
}
void dn_single_begin(int* cur, int* save, int* pn, cudaStream_t st) {
    dn_single_begin_kernel<<<1, 1, 0, st>>>(cur, save, pn);
}
__global__ void dn_trim_kernel(int* cur, const int* save, int* pn, int r) { QE_IDLE_PROBE_SITE;
    if (r == 0) {
        *cur = *save;
        pn[0] = pn[1];
    } else {
        pn[0] = pn[1] + r;
    }
}
void dn_trim(int* cur, const int* save, int* pn, int r, cudaStream_t st) {
    dn_trim_kernel<<<1, 1, 0, st>>>(cur, save, pn, r);
}
bool dn_defer1_on() {
    static const bool on = env_int("QE_DN_DEFER1", 0);
    return on;
}
bool dn_direct_on() {
    static const bool on = env_int("QE_DN_DIRECT", 1);
    return on;
}
bool dn_defer_on() {
    // default OFF until the verifier case C2 (heisenbug with dn_core2 plain + defer) is explained
    static const bool on = env_set("QE_DN_DEFER") ? env_int("QE_DN_DEFER", true) != 0 : true;  // default on (night-merge gates: shared_prefix, spec, batch, archive PASS; n=1 4K/19.5K unchanged)
    return on;
}
void dn_stash_seg(const DnStashSegs& r, int nlayers, int ch, const DeltaShape& s, cudaStream_t st) {
    dn_stash_seg_kernel<<<dim3(nlayers, r.n), 256, 0, st>>>(r, ch, s);
}
void dn_flush(const DnFlush& r, int nlayers, const DeltaShape& s, size_t slot_floats, cudaStream_t st) {
    CHECK(kStateSlots == 2, "deferred commit assumes ping-pong slots");
    dn_flush_kernel<<<dim3(nlayers, s.nv, 8), 128, 0, st>>>(r, s, slot_floats);
    dn_pend_commit_kernel<<<1, 1, 0, st>>>(r.cur, r.pn);
}

void dn_qk_rows(const float* conv_out, int ch, const DeltaShape& s, const float* ab, const float* A,
                const float* dt_bias, int m, float* qk, float* gb, cudaStream_t st) {
    dn_qk_kernel<<<dim3(m, s.nk + 1), 128, 0, st>>>(conv_out, ch, s, ab, A, dt_bias, qk, gb);
}

void dn_core_seg(const DnSegs& g, const float* conv_out, int ch, const DeltaShape& s,
                 const float* qk, const float* gb, size_t slot_floats, float* o, cudaStream_t st) {
    if (dn_core4_seg(g, conv_out, ch, s, qk, gb, slot_floats, o, st)) return;  // (default since [q27-dn-core3-pad])
    if (dn_core2_lanes(g.n) && dn_core3_seg(g, conv_out, ch, s, qk, gb, slot_floats, o, st)) return;
    if (dn_core2_seg(g, conv_out, ch, s, qk, gb, slot_floats, o, st)) return;
    g_dn_ran.store(0, std::memory_order_relaxed);
    dn_core_seg_kernel<<<dim3(s.nv, 8, g.n), 128, 0, st>>>(g, conv_out, ch, s, qk, gb, slot_floats, o);
}

void dn_replay_seg(const DnReplaySegs& r, int nlayers, int ch, const DeltaShape& s,
                   size_t slot_floats, cudaStream_t st) {
    dn_replay_seg_kernel<<<dim3(nlayers, s.nv, 8 * r.n), 128, 0, st>>>(r, ch, s, slot_floats);
    dn_commit_seg_kernel<<<1, 32, 0, st>>>(r);
}

void dn_commit(int* cur, const int* adv, int adv_const, cudaStream_t st) {
    dn_commit_kernel<<<1, 1, 0, st>>>(cur, adv, adv_const);
}

int gemm_i8_variant();  // gemm.cu
// Prefill: dn_out + the int8 input of the W4A8 out_proj (x_to_i8_kernel's layouts, group G, from the
// bf16-rounded outputs: identical to quantizing `out` afterwards); the bf16 rows are not written.
template <int G>
__global__ void __launch_bounds__(128) dn_out_i8_kernel(const float* __restrict__ o, const float* __restrict__ z,
                                                        int ldz, const bf16* __restrict__ w, int nv, float eps,
                                                        int8_t* __restrict__ xq, float* __restrict__ xsc, bool v2) { QE_IDLE_PROBE_SITE;
    __shared__ float sh[128];
    const int mi = blockIdx.x, h = blockIdx.y, t = threadIdx.x;
    const size_t idx = ((size_t)mi * nv + h) * 128 + t;
    const float x = o[idx];
    const float r = rsqrtf(block_sum(x * x) / 128.f + eps);
    const float zz = z[(size_t)mi * ldz + h * 128 + t];
    const float v = __bfloat162float(w[t]) * (x * r) * silu(zz);
    sh[t] = __bfloat162float(__float2bfloat16(v));
    __syncthreads();
    if (t >= 32) return;
    // warp 0: lane = float4 index within the head (ar_finish_kernel's quantization of 4 k per lane)
    constexpr int L = G / 4;
    const int K = nv * 128, col = h * 128 + 4 * t, i = col / 4;
    const float2 f0 = make_float2(sh[4 * t], sh[4 * t + 1]), f1 = make_float2(sh[4 * t + 2], sh[4 * t + 3]);
    float mx = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
#pragma unroll
    for (int d = 1; d < L; d <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
    const float sc = mx > 0.f ? __uint_as_float(__float_as_uint(mx / 127.f) & ~3u) : 1.f;
    const float inv = mx > 0.f ? __frcp_rn(sc) : 0.f;
    const int q0 = __float2int_rn(f0.x * inv), q1 = __float2int_rn(f0.y * inv);
    const int q2 = __float2int_rn(f1.x * inv), q3 = __float2int_rn(f1.y * inv);
    int sum = q0 + q1 + q2 + q3;
#pragma unroll
    for (int d = 1; d < L; d <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
    constexpr int NREC = (128 / G + 1) / 2;
    if ((i % L) == 0 && v2) {  // gemm_i8v_kernel records (gemm.cu i8v_rec_store<G, false>), row mi of the call
        constexpr int SUB = 128 / G;
        float2* p = reinterpret_cast<float2*>(reinterpret_cast<float4*>(xsc) +
                                              ((size_t)(mi >> 4) * (K / 128) + col / 128) * (SUB * 2 * 8) +
                                              ((col % 128) / G) * 2 * 8 + (mi & 7)) + ((mi >> 3) & 1);
        const float cz = __int_as_float((int)0x4B400000 - 8 * sum);
        p[0] = make_float2(cz, cz);
        p[16] = make_float2(sc, -12582912.f * sc);
    } else if ((i % L) == 0) {
        const int sub = (col % 128) / G;
        *reinterpret_cast<float2*>(xsc + (((size_t)mi * (K / 128) + col / 128) * NREC + sub / 2) * 4 + (sub & 1) * 2) =
            make_float2(sc, __int_as_float((int)0x4B400000 - 8 * sum));
    }
    const uint32_t a = (uint32_t)(q0 & 0xFF) | ((uint32_t)(q1 & 0xFF) << 8) | ((uint32_t)(q2 & 0xFF) << 16) |
                       ((uint32_t)(q3 & 0xFF) << 24);
    const uint32_t b = __shfl_xor_sync(0xffffffffu, a, 2);
    const int ip = i & 3;
    uint32_t out;
    if ((ip & 2) == 0) out = (a & 0xFF) | ((b & 0xFF) << 8) | (((a >> 8) & 0xFF) << 16) | (((b >> 8) & 0xFF) << 24);
    else out = ((b >> 16) & 0xFF) | (((a >> 16) & 0xFF) << 8) | (((b >> 24) & 0xFF) << 16) | ((a >> 24) << 24);
    const int j = 2 * (ip & 1) + (ip >> 1);
    reinterpret_cast<uint32_t*>(xq + (size_t)mi * K + (col & ~15))[j] = out;
}

void dn_out(const float* o, const float* z, int ldz, const bf16* w, int nv, float eps, int m,
            bf16* out, cudaStream_t st, __half* xh, int8_t* xq, float* xsc, int G) {
    if (xq && G == 64) dn_out_i8_kernel<64><<<dim3(m, nv), 128, 0, st>>>(o, z, ldz, w, nv, eps, xq, xsc, gemm_i8_variant() >= 2);
    else if (xq && G == 32) dn_out_i8_kernel<32><<<dim3(m, nv), 128, 0, st>>>(o, z, ldz, w, nv, eps, xq, xsc, gemm_i8_variant() >= 2);
    else if (xq && G == 128) dn_out_i8_kernel<128><<<dim3(m, nv), 128, 0, st>>>(o, z, ldz, w, nv, eps, xq, xsc, gemm_i8_variant() >= 2);
    else dn_out_kernel<<<dim3(m, nv), 128, 0, st>>>(o, z, ldz, w, nv, eps, out, xh);
}

void silu_mul(const float* gu, int ld, int inter, int m, bf16* out, cudaStream_t st, __half* xh) {
    silu_mul_kernel<<<(inter * m + 255) / 256, 256, 0, st>>>(gu, ld, inter, m, out, xh);
}

void argmax_local(const float* logits, int v, int m, int vocab_off, float* out_pairs,
                  cudaStream_t st, const int* map) {
    argmax_local_kernel<<<m, 1024, 0, st>>>(logits, v, vocab_off, out_pairs, map);
}

void argmax_final(const float* pairs, int ngpu, int m, int* tokens, cudaStream_t st) {
    argmax_final_kernel<<<1, m > 32 ? 64 : 32, 0, st>>>(pairs, ngpu, m, tokens);  // thread per row (<= 64)
}

