// Flash-Next / Qwen4 kernels: MoE prefill W4A8 GEMMs (INT8 activations x INT4 / NF4 / kf / INT6 / INT8 expert weights). Lines 199-858 of kernels/prefill_quant.cuh before refactor/role-renames.
// Holds: mb_wait, gu_q_job / gu_q_any, k_moe_gu_q (gate_up), k_act_to_q (down input), dn_q_job, k_moe_dn_q, dn2_job, k_moe_dn_q2 (down). The weight dequant helpers (q_dequant*, kQW16, kNf4Pf, kI6Pf) stay in prefill_quant.cuh above.
// A piece of kernels/prefill_quant.cuh, included there inside namespace flash after k_agq_unpack; not a standalone header.
// MoE prefill gate_up, W4A8: one block (8 warps) per job, one pass over K for all the job's rows (<= 64 tokens, NTT
// token tiles of 8: the job body is instantiated per tile count, a predicated-off MMA still costs the tensor pipe);
// warp w owns the 16-row tiles 2w, 2w + 1 (8 gate + 8 up rows each, GLU-interleaved). The tokens' XQ rows are staged
// per 128-k step in shared memory by cp.async (NST stages; 16-byte pieces XOR-swizzled by row parity: conflict-free
// fragment loads), the weights and their scales go straight to registers two steps ahead. act[aoff + t][128] (XH
// layout) = silu(g) * u * w, as k_moe_gu_pf2. Jobs run largest index first (the shared expert's 64-row jobs are last).
constexpr int GQ_TT = 64, GQ_KS = 128, GQ_NST = 4;
__device__ __forceinline__ void mb_wait(unsigned bar, unsigned par) {
    uint32_t ok;
    do {
        asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                     : "=r"(ok) : "r"(bar), "r"(par) : "memory");
    } while (!ok);
}
// MB ([q4g-gumb]): the activation stages guarded by mbarriers at bar (full[NST]: every thread's cp.async arrives,
// empty[NST]: one arrive per warp) instead of one block barrier per 128-k step; the refill of the buffer of step
// ks - 1 is issued after this warp's step ks. Same MMAs / flush per output: bit-identical.
// [q4g-gu128] L128: one LDS.128 per (token tile, 64-k chunk) instead of two LDS.64 (same MMAs in the same order:
// bit-identical). Default on only in the Qwen4 build, where it was measured; QFN keeps its measured kernels (review2 M1)
#ifdef QE_Q35
constexpr bool kGuL128 = true;
#else
constexpr bool kGuL128 = false;
#endif
// WJ ([q35-nf4]): the job's weights: 0 INT4 (u = w + 8), 1 NF4 (q_dequant_nf4, scale x 8 / 127), 2 the INT8 shared-expert
// record (W8 layout, bf16 scales; 4 uint4 per lane and 128-k step), 3 ([q35-kf]) kf (q_dequant_kf, scale x 8 / 127),
// 4 INT6 ([q35-int6]: q_dequant_i6, + a high-bit uint2 per uint4, scale / 4)
template <int G, int NTT, int WT, bool MB = false, bool L128 = kGuL128, int WJ = 0>  // WT: 16-row tiles per warp (2: the whole group in one block, 1: half, rh)
__device__ __forceinline__ void gu_q_job(const PfJob& pj, int rh, const int* __restrict__ tl, const float* __restrict__ wl,
                                         const int8_t* __restrict__ xq, const float2* __restrict__ xqs,
                                         __half* __restrict__ act, int8_t (*xs)[GQ_TT][GQ_KS],
                                         float2 (*ss)[GQ_TT][GQ_KS / G], unsigned bar = 0) {
    constexpr int KS = GQ_KS, NKS = H / KS, NST = GQ_NST, SUB = KS / G, chunks = H >> 6, groups = H >> 7;
    const int m = pj.n;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    // staging: thread -> token row st_r (0..63), 16-byte pieces 2 st_h, 2 st_h + 1 of the 128-byte step slice
    const int st_r = threadIdx.x >> 2, st_h = threadIdx.x & 3;
    const int8_t* xrow = xq + (size_t)tl[pj.off + (st_r < m ? st_r : m - 1)] * XQ_LD;
    const float2* srow = xqs + (size_t)tl[pj.off + ((int)threadIdx.x < m ? (int)threadIdx.x : m - 1)] * XQS_LD;
    auto stage = [&](int ks) {
        const int b = ks % NST;
        if (st_r < 8 * NTT) {
#pragma unroll
            for (int p2 = 0; p2 < 2; p2++) {
                const int p = 2 * st_h + p2, ps = p ^ ((st_r & 1) << 2);
                const unsigned dst = (unsigned)__cvta_generic_to_shared(&xs[b][st_r][ps * 16]);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(xrow + ks * KS + p * 16));
            }
        }
        // the token's scales: L2 only (.cg / ld.cg), never L1. They live in the XH rows k_xh_to_q quantized in place
        // just before; an L1 line of the old fp16 row (an SM that read those rows earlier, e.g. k_xh_to_x on the comm
        // stream) returned stale scales through cp.async.ca: a few tokens' activations garbage now and then
        // (rc3_fixes_2026-10-27: 4-6 / 10 det 16K repeats differ, gate_up run twice on the same inputs differed)
        if ((int)threadIdx.x < 8 * NTT) {
            if constexpr (SUB == 2) {
                const unsigned dst = (unsigned)__cvta_generic_to_shared(&ss[b][threadIdx.x][0]);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(srow + ks * SUB));
            } else {
#pragma unroll
                for (int s = 0; s < SUB; s++) ss[b][threadIdx.x][s] = __ldcg(srow + ks * SUB + s);
            }
        }
        if (MB) asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(bar + 8 * b) : "memory");
        else asm volatile("cp.async.commit_group;");
    };
    static_assert(!MB || G == 64, "MB: the scales go by cp.async (SUB == 2)");
    if (MB) {
        __syncthreads();  // the previous job of this block is done with the buffers and barriers
        if (threadIdx.x == 0)
            for (int b = 0; b < NST; b++) {
                asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar + 8 * b), "r"(256));
                asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar + 8 * (NST + b)), "r"(8));
            }
        __syncthreads();
    }
    const int tw0 = WT == 2 ? 2 * warp : 8 * rh + warp;  // first 16-row tile of the warp
    const uint4* qp[WT];
    const uint2* hp[WT];  // [q35-int6] WJ 4: the high-bit words (same index as qp)
    const __half* sp[WT];
    constexpr int NW = WJ == 2 ? 4 : 2;  // uint4 per lane and 128-k step
#pragma unroll
    for (int a = 0; a < WT; a++) {
        if constexpr (WJ == 2) qp[a] = job_untag(pj.w.gq) + (size_t)(tw0 + a) * (H / 32) * 32 + lane;
        else qp[a] = pj.w.gq + (size_t)(tw0 + a) * chunks * 32 + lane;
        if constexpr (WJ == 4) hp[a] = reinterpret_cast<const uint2*>(reinterpret_cast<const char*>(pj.w.gq) + I6_GH_OFF) + (size_t)(tw0 + a) * chunks * 32 + lane;
        else hp[a] = nullptr;
        sp[a] = pj.w.gs + (size_t)(tw0 + a) * groups * 16;
    }
    float acc[WT][NTT][4];
#pragma unroll
    for (int a = 0; a < WT; a++)
#pragma unroll
        for (int j = 0; j < NTT; j++) acc[a][j][0] = acc[a][j][1] = acc[a][j][2] = acc[a][j][3] = 0.f;
#pragma unroll
    for (int s = 0; s < NST - 1; s++) stage(s);
    uint4 wn[WT][NW], wn2[WT][NW];  // weights of the next two steps
    uint2 hn[WT][2], hn2[WT][2];    // [q35-int6] WJ 4: their high-bit words
    __half sn[WT][2], sn2[WT][2];  // weight scales (rows g, g + 8) of the next two steps
#pragma unroll
    for (int a = 0; a < WT; a++) {
#pragma unroll
        for (int i = 0; i < NW; i++) { wn[a][i] = __ldg(qp[a] + (size_t)i * 32); wn2[a][i] = __ldg(qp[a] + (size_t)(NW + i) * 32); }
        if constexpr (WJ == 4) {
#pragma unroll
            for (int i = 0; i < 2; i++) { hn[a][i] = __ldg(hp[a] + (size_t)i * 32); hn2[a][i] = __ldg(hp[a] + (size_t)(2 + i) * 32); }
        } else {
#pragma unroll
            for (int i = 0; i < 2; i++) hn[a][i] = hn2[a][i] = make_uint2(0u, 0u);
        }
        sn[a][0] = sp[a][g]; sn[a][1] = sp[a][g + 8];
        sn2[a][0] = sp[a][16 + g]; sn2[a][1] = sp[a][24 + g];
    }
    for (int ks = 0; ks < NKS; ks++) {
        const int b = ks % NST;
        uint4 w[WT][NW];
        uint2 hw[WT][2];
        float sw0[WT], sw8[WT];
#pragma unroll
        for (int a = 0; a < WT; a++) {
#pragma unroll
            for (int i = 0; i < NW; i++) { w[a][i] = wn[a][i]; wn[a][i] = wn2[a][i]; }
#pragma unroll
            for (int i = 0; i < 2; i++) { hw[a][i] = hn[a][i]; hn[a][i] = hn2[a][i]; }
            if constexpr (WJ == 2) {
                sw0[a] = __bfloat162float(__ushort_as_bfloat16(__half_as_ushort(sn[a][0])));
                sw8[a] = __bfloat162float(__ushort_as_bfloat16(__half_as_ushort(sn[a][1])));
            } else {
                sw0[a] = __half2float(sn[a][0]); sw8[a] = __half2float(sn[a][1]);
            }
            if constexpr (WJ == 1 || WJ == 3) { sw0[a] *= kNf4Pf; sw8[a] *= kNf4Pf; }
            else if constexpr (WJ == 4) { sw0[a] *= kI6Pf; sw8[a] *= kI6Pf; }
            else if constexpr (kQW16 && WJ == 0) { sw0[a] *= 0.0625f; sw8[a] *= 0.0625f; }
            sn[a][0] = sn2[a][0]; sn[a][1] = sn2[a][1];
            if (ks + 2 < NKS) {
#pragma unroll
                for (int i = 0; i < NW; i++) wn2[a][i] = __ldg(qp[a] + (size_t)(NW * (ks + 2) + i) * 32);
                if constexpr (WJ == 4) {
#pragma unroll
                    for (int i = 0; i < 2; i++) hn2[a][i] = __ldg(hp[a] + (size_t)(2 * (ks + 2) + i) * 32);
                }
                sn2[a][0] = sp[a][(ks + 2) * 16 + g]; sn2[a][1] = sp[a][(ks + 2) * 16 + g + 8];
            }
        }
        if (MB) mb_wait(bar + 8 * b, (ks / NST) & 1);
        else {
            asm volatile("cp.async.wait_group %0;" ::"n"(NST - 2));
            __syncthreads();
            if (ks + NST - 1 < NKS) stage(ks + NST - 1);
            else asm volatile("cp.async.commit_group;");  // keep the group count in step
        }
        uint32_t ci[WT][NTT][4];  // integer sums of the current activation group (+ M)
#pragma unroll
        for (int c = 0; c < 2; c++) {  // 64-k chunk c of the step
            uint32_t A[WT][2][4];      // [tile][k32 step][fragment]
#pragma unroll
            for (int a = 0; a < WT; a++) {
                if constexpr (WJ == 2) {
                    q_dequant_w8(w[a][2 * c], A[a][0]);
                    q_dequant_w8(w[a][2 * c + 1], A[a][1]);
                } else if constexpr (WJ == 1) {
                    q_dequant_nf4(w[a][c].x, w[a][c].y, A[a][0]);
                    q_dequant_nf4(w[a][c].z, w[a][c].w, A[a][1]);
                } else if constexpr (WJ == 3) {
                    q_dequant_kf(w[a][c].x, w[a][c].y, A[a][0]);
                    q_dequant_kf(w[a][c].z, w[a][c].w, A[a][1]);
                } else if constexpr (WJ == 4) {
                    q_dequant_i6(w[a][c].x, w[a][c].y, hw[a][c].x, A[a][0]);
                    q_dequant_i6(w[a][c].z, w[a][c].w, hw[a][c].y, A[a][1]);
                } else if constexpr (kQW16) {
                    q_dequant16(w[a][c].x, w[a][c].y, A[a][0]);
                    q_dequant16(w[a][c].z, w[a][c].w, A[a][1]);
                } else {
                    q_dequant(w[a][c].x, w[a][c].y, A[a][0]);
                    q_dequant(w[a][c].z, w[a][c].w, A[a][1]);
                }
            }
            const bool first = c == 0 || G == 64;
            // [q4g-gu128] one LDS.128 per (token tile, 64-k chunk) for both k32 steps (was two LDS.64); each
            // accumulator still sees step 0 then step 1
            if constexpr (L128) {
#pragma unroll
                for (int j = 0; j < NTT; j++) {
                    const int row = 8 * j + g, pc = (c * 4 + t4) ^ ((row & 1) << 2);
                    const uint4 bq4 = *reinterpret_cast<const uint4*>(&xs[b][row][pc * 16]);
#pragma unroll
                    for (int s2 = 0; s2 < 2; s2++) {
                        const uint32_t b0 = s2 ? bq4.z : bq4.x, b1 = s2 ? bq4.w : bq4.y;
#pragma unroll
                        for (int a = 0; a < WT; a++) {
                            if (s2 == 0 && first) q_mma_init(ci[a][j], A[a][0], b0, b1);
                            else q_mma(ci[a][j], A[a][s2], b0, b1);
                        }
                    }
                }
            } else {  // (the pre-[q4g-gu128] loop, QFN's measured kernel)
#pragma unroll
                for (int s2 = 0; s2 < 2; s2++) {
#pragma unroll
                    for (int j = 0; j < NTT; j++) {
                        const int row = 8 * j + g, pc = (c * 4 + t4) ^ ((row & 1) << 2);
                        const uint2 bq = *reinterpret_cast<const uint2*>(&xs[b][row][pc * 16 + 8 * s2]);
#pragma unroll
                        for (int a = 0; a < WT; a++) {
                            if (s2 == 0 && first) q_mma_init(ci[a][j], A[a][0], bq.x, bq.y);
                            else q_mma(ci[a][j], A[a][s2], bq.x, bq.y);
                        }
                    }
                }
            }
            if (G == 128 && c == 0) continue;
            // flush the group's integer sums: (f - M) * sx per token, then * sw per row
            const int sg = G == 64 ? c : 0;
#pragma unroll
            for (int j = 0; j < NTT; j++) {
                const float2 x0 = ss[b][8 * j + 2 * t4][sg], x1 = ss[b][8 * j + 2 * t4 + 1][sg];
#pragma unroll
                for (int a = 0; a < WT; a++) {
                    const float f0 = __fmaf_rn(__uint_as_float(ci[a][j][0]), x0.x, x0.y);
                    const float f1 = __fmaf_rn(__uint_as_float(ci[a][j][1]), x1.x, x1.y);
                    const float f2 = __fmaf_rn(__uint_as_float(ci[a][j][2]), x0.x, x0.y);
                    const float f3 = __fmaf_rn(__uint_as_float(ci[a][j][3]), x1.x, x1.y);
                    const float s0 = sw0[a], s8 = sw8[a];
                    acc[a][j][0] = __fmaf_rn(f0, s0, acc[a][j][0]);
                    acc[a][j][1] = __fmaf_rn(f1, s0, acc[a][j][1]);
                    acc[a][j][2] = __fmaf_rn(f2, s8, acc[a][j][2]);
                    acc[a][j][3] = __fmaf_rn(f3, s8, acc[a][j][3]);
                }
            }
        }
        if (MB) {
            __syncwarp();
            if (lane == 0) asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(bar + 8 * (NST + b)) : "memory");
            if (ks + NST - 1 < NKS) {
                if (ks >= 1) mb_wait(bar + 8 * (NST + (ks - 1) % NST), ((ks - 1) / NST) & 1);
                stage(ks + NST - 1);
            }
        }
    }
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();  // the next job of this block restages the buffers
#pragma unroll
    for (int a = 0; a < WT; a++) {
        const int col = (tw0 + a) * 8 + g;
#pragma unroll
        for (int j = 0; j < NTT; j++) {
            const int n0 = 8 * j + 2 * t4, n1 = n0 + 1;
            if (n0 < m) store_xh(act + (size_t)(pj.aoff + n0) * GRP, col, silu(acc[a][j][0]) * acc[a][j][2] * wl[pj.off + n0]);
            if (n1 < m) store_xh(act + (size_t)(pj.aoff + n1) * GRP, col, silu(acc[a][j][1]) * acc[a][j][3] * wl[pj.off + n1]);
        }
    }
}
// one job's body per token-tile count
template <int G, int WT, bool MB, bool L128, int WJ>
__device__ __forceinline__ void gu_q_any(const PfJob& pj, int rh, const int* __restrict__ tl, const float* __restrict__ wl,
                                         const int8_t* __restrict__ xq, const float2* __restrict__ xqs, __half* __restrict__ act,
                                         int8_t (*xs)[GQ_TT][GQ_KS], float2 (*ss)[GQ_TT][GQ_KS / G], unsigned bar) {
    switch ((pj.n + 7) >> 3) {
        case 1: gu_q_job<G, 1, WT, MB, L128, WJ>(pj, rh, tl, wl, xq, xqs, act, xs, ss, bar); break;
        case 2: gu_q_job<G, 2, WT, MB, L128, WJ>(pj, rh, tl, wl, xq, xqs, act, xs, ss, bar); break;
        case 3: gu_q_job<G, 3, WT, MB, L128, WJ>(pj, rh, tl, wl, xq, xqs, act, xs, ss, bar); break;
        case 4: gu_q_job<G, 4, WT, MB, L128, WJ>(pj, rh, tl, wl, xq, xqs, act, xs, ss, bar); break;
        case 5: gu_q_job<G, 5, WT, MB, L128, WJ>(pj, rh, tl, wl, xq, xqs, act, xs, ss, bar); break;
        case 6: gu_q_job<G, 6, WT, MB, L128, WJ>(pj, rh, tl, wl, xq, xqs, act, xs, ss, bar); break;
        case 7: gu_q_job<G, 7, WT, MB, L128, WJ>(pj, rh, tl, wl, xq, xqs, act, xs, ss, bar); break;
        default: gu_q_job<G, 8, WT, MB, L128, WJ>(pj, rh, tl, wl, xq, xqs, act, xs, ss, bar); break;
    }
}
// WF ([q35-nf4]): 1 = NF4 routed jobs, INT8 shared-expert records (always the half-group body, both halves when WT = 2);
// 4 = INT6 routed jobs ([q35-int6], WJ 4), 5 = kf routed jobs ([q35-kf], WJ 3), the same records
template <int G, int WT = 2, bool MB = false, bool L128 = kGuL128, int WF = 0>  // WT = 1: two blocks per job (row halves), ~half the registers (2 blocks / SM)
__global__ void __launch_bounds__(256, WT == 2 ? 1 : 2) k_moe_gu_q(const PfJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                     const int* __restrict__ tl, const float* __restrict__ wl,
                                                     const int8_t* __restrict__ xq, const float2* __restrict__ xqs,
                                                     __half* __restrict__ act) {
    static_assert(G == 64 || G == 128, "G");
    __shared__ __align__(16) int8_t xs[GQ_NST][GQ_TT][GQ_KS];
    __shared__ __align__(16) float2 ss[GQ_NST][GQ_TT][GQ_KS / G];
    __shared__ __align__(8) unsigned long long gbar[MB ? 2 * GQ_NST : 1];
    const unsigned bar = (unsigned)__cvta_generic_to_shared(gbar);
    const int nj = *njobs;
    for (int jb = (int)blockIdx.x; jb < nj * (3 - WT); jb += gridDim.x) {
        const int job = nj - 1 - jb / (3 - WT), rh = jb % (3 - WT);
        const PfJob pj = jobs[job];
        if constexpr (wf_has_rec(WF)) {
            if (job_s8<WF>(pj.w.gq)) {
                for (int h = WT == 2 ? 0 : rh; h < (WT == 2 ? 2 : rh + 1); h++) gu_q_any<G, 1, MB, L128, 2>(pj, h, tl, wl, xq, xqs, act, xs, ss, bar);
            } else {
                gu_q_any<G, WT, MB, L128, WF == 5 ? 3 : WF == 4 ? 4 : 1>(pj, rh, tl, wl, xq, xqs, act, xs, ss, bar);
            }
            continue;
        }
        switch ((pj.n + 7) >> 3) {
            case 1: gu_q_job<G, 1, WT, MB, L128>(pj, rh, tl, wl, xq, xqs, act, xs, ss, bar); break;
            case 2: gu_q_job<G, 2, WT, MB, L128>(pj, rh, tl, wl, xq, xqs, act, xs, ss, bar); break;
            case 3: gu_q_job<G, 3, WT, MB, L128>(pj, rh, tl, wl, xq, xqs, act, xs, ss, bar); break;
            case 4: gu_q_job<G, 4, WT, MB, L128>(pj, rh, tl, wl, xq, xqs, act, xs, ss, bar); break;
            case 5: gu_q_job<G, 5, WT, MB, L128>(pj, rh, tl, wl, xq, xqs, act, xs, ss, bar); break;
            case 6: gu_q_job<G, 6, WT, MB, L128>(pj, rh, tl, wl, xq, xqs, act, xs, ss, bar); break;
            case 7: gu_q_job<G, 7, WT, MB, L128>(pj, rh, tl, wl, xq, xqs, act, xs, ss, bar); break;
            default: gu_q_job<G, 8, WT, MB, L128>(pj, rh, tl, wl, xq, xqs, act, xs, ss, bar); break;
        }
    }
}

// MoE prefill down, W4A8 (prefill-r3). k_act_to_q quantizes the gate_up output rows in place (fp16 XH 256 bytes per
// row -> XQ 128 bytes + {sx, -M sx} at byte 128: one scale per (token, group) = the down GEMM's 128-k group); then
// k_moe_dn_q as k_moe_dn_slot (grid (H / 128, jobs), 4 warps x 2 16-row output tiles, the first job of an expert runs
// all its local groups) with s8 MMA and one pass over the job's tokens (<= 64, body per 8-token tile count).
__global__ void __launch_bounds__(256) k_act_to_q(__half* __restrict__ act, int rows) {
    const int idx = blockIdx.x * 256 + threadIdx.x, r = idx >> 3, i = idx & 7;  // 8 threads per row
    if (r >= rows) return;  // (rows of 8 threads: whole octets exit together)
    unsigned char* row = reinterpret_cast<unsigned char*>(act + (size_t)r * GRP);
    const uint4* src = reinterpret_cast<const uint4*>(row + 32 * i);
    const uint4 p0 = src[0], p1 = src[1];
    const uint32_t w[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
    float v[16];
    float mx = 0.f;
#pragma unroll
    for (int e = 0; e < 8; e++) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&w[e]));
        v[2 * e] = f.x; v[2 * e + 1] = f.y;
        mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const float sc = q_scale(mx), inv = mx > 0.f ? __frcp_rn(sc) : 0.f;
    uint32_t o4[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {  // XH {2t, 2t+1, 2t+8, 2t+9} -> XQ {2t, 2t+8, 2t+1, 2t+9}
        const int q0 = __float2int_rn(v[4 * j] * inv), q1 = __float2int_rn(v[4 * j + 2] * inv);
        const int q2 = __float2int_rn(v[4 * j + 1] * inv), q3 = __float2int_rn(v[4 * j + 3] * inv);
        o4[j] = (uint32_t)(q0 & 0xFF) | ((uint32_t)(q1 & 0xFF) << 8) | ((uint32_t)(q2 & 0xFF) << 16) | ((uint32_t)(q3 & 0xFF) << 24);
    }
    __syncwarp();  // in place: the row's 8 threads (one warp) have read it
    *reinterpret_cast<uint4*>(row + 16 * i) = make_uint4(o4[0], o4[1], o4[2], o4[3]);
    if (i == 0) { const float sxv = sc * kXhScale; *reinterpret_cast<float2*>(row + GRP) = make_float2(sxv, -kQMagic * sxv); }
}
template <int NTT, int TT, bool PK = true>  // TT: 16-row output tiles per warp (block: 4 x TT tiles); PK: half2 slot stores
__device__ __forceinline__ void dn_q_job(const PfJob* __restrict__ jobs, int job, int ngj, const __half* __restrict__ act,
                                         SlotBuf slots) {
    const int pn = jobs[job].n, poff = jobs[job].off;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const int rb = (blockIdx.x * 4 + warp) * TT;
    const unsigned char* actb = reinterpret_cast<const unsigned char*>(act);
    float acc[TT][NTT][4];
#pragma unroll
    for (int a = 0; a < TT; a++)
#pragma unroll
        for (int j = 0; j < NTT; j++) acc[a][j][0] = acc[a][j][1] = acc[a][j][2] = acc[a][j][3] = 0.f;
    for (int k = 0; k < ngj; k++) {
        const PfJob pj = jobs[job + k];
        uint4 w[TT][2];
        float s0[TT], s8[TT];
#pragma unroll
        for (int a = 0; a < TT; a++) {
            const uint4* qp = pj.w.dq + (size_t)(rb + a) * 2 * 32 + lane;
            w[a][0] = __ldg(qp); w[a][1] = __ldg(qp + 32);
            s0[a] = __half2float(pj.w.ds[(rb + a) * 16 + g]);
            s8[a] = __half2float(pj.w.ds[(rb + a) * 16 + g + 8]);
            if constexpr (kQW16) { s0[a] *= 0.0625f; s8[a] *= 0.0625f; }  // [pfs-w16] (q_dequant16 below)
        }
        uint4 bq[NTT][2];
        float2 x0[NTT], x1[NTT];
#pragma unroll
        for (int j = 0; j < NTT; j++) {
            const int li = 8 * j + g < pn ? 8 * j + g : 0;
            const unsigned char* rr = actb + (size_t)(pj.aoff + li) * GRP * 2;
            bq[j][0] = *reinterpret_cast<const uint4*>(rr + t4 * 16);
            bq[j][1] = *reinterpret_cast<const uint4*>(rr + 64 + t4 * 16);
            const int n0 = 8 * j + 2 * t4;
            x0[j] = *reinterpret_cast<const float2*>(actb + (size_t)(pj.aoff + (n0 < pn ? n0 : 0)) * GRP * 2 + GRP);
            x1[j] = *reinterpret_cast<const float2*>(actb + (size_t)(pj.aoff + (n0 + 1 < pn ? n0 + 1 : 0)) * GRP * 2 + GRP);
        }
        uint32_t ci[TT][NTT][4];
#pragma unroll
        for (int c = 0; c < 2; c++) {
            uint32_t A[TT][2][4];
#pragma unroll
            for (int a = 0; a < TT; a++) {
                if constexpr (kQW16) {
                    q_dequant16(w[a][c].x, w[a][c].y, A[a][0]);
                    q_dequant16(w[a][c].z, w[a][c].w, A[a][1]);
                } else {
                    q_dequant(w[a][c].x, w[a][c].y, A[a][0]);
                    q_dequant(w[a][c].z, w[a][c].w, A[a][1]);
                }
            }
#pragma unroll
            for (int s2 = 0; s2 < 2; s2++)
#pragma unroll
                for (int j = 0; j < NTT; j++) {
                    const uint32_t b0 = s2 ? bq[j][c].z : bq[j][c].x, b1 = s2 ? bq[j][c].w : bq[j][c].y;
#pragma unroll
                    for (int a = 0; a < TT; a++) {
                        if (c == 0 && s2 == 0) q_mma_init(ci[a][j], A[a][0], b0, b1);
                        else q_mma(ci[a][j], A[a][s2], b0, b1);
                    }
                }
        }
#pragma unroll
        for (int j = 0; j < NTT; j++)
#pragma unroll
            for (int a = 0; a < TT; a++) {
                acc[a][j][0] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[a][j][0]), x0[j].x, x0[j].y), s0[a], acc[a][j][0]);
                acc[a][j][1] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[a][j][1]), x1[j].x, x1[j].y), s0[a], acc[a][j][1]);
                acc[a][j][2] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[a][j][2]), x0[j].x, x0[j].y), s8[a], acc[a][j][2]);
                acc[a][j][3] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[a][j][3]), x1[j].x, x1[j].y), s8[a], acc[a][j][3]);
            }
    }
    if constexpr (PK) {
        // [qfn-moe-ncu] lane pairs g, g ^ 1 swap one rounded half each (shuffle of the fp16 bits): the even lane writes
        // token n0's columns g, g + 1 (and g + 8, g + 9), the odd lane token n0 + 1's g - 1, g (and g + 7, g + 8): one
        // 4-byte store per lane instead of two 2-byte ones (ncu: lg-throttle stalls); the stored halves are the same
        const bool ev = (g & 1) == 0;
#pragma unroll
        for (int j = 0; j < NTT; j++) {
            const int n0 = 8 * j + 2 * t4;
#pragma unroll
            for (int a = 0; a < TT; a++) {
                const int row0 = (rb + a) * 16;
                const __half h0 = __float2half_rn(acc[a][j][0] * (1.f / kSlotScale));
                const __half h1 = __float2half_rn(acc[a][j][1] * (1.f / kSlotScale));
                const __half h2 = __float2half_rn(acc[a][j][2] * (1.f / kSlotScale));
                const __half h3 = __float2half_rn(acc[a][j][3] * (1.f / kSlotScale));
                const unsigned s0 = __half_as_ushort(ev ? h1 : h0), s1 = __half_as_ushort(ev ? h3 : h2);
                const unsigned r = __shfl_xor_sync(0xffffffffu, s0 | (s1 << 16), 4);
                const __half q0 = __ushort_as_half((unsigned short)(r & 0xffffu)), q1 = __ushort_as_half((unsigned short)(r >> 16));
                const int n = ev ? n0 : n0 + 1, c0 = row0 + (g & ~1);
                if (n < pn) {
                    __half* o = slots.row(poff + n) + c0;
                    *reinterpret_cast<__half2*>(o) = ev ? __halves2half2(h0, q0) : __halves2half2(q0, h1);
                    *reinterpret_cast<__half2*>(o + 8) = ev ? __halves2half2(h2, q1) : __halves2half2(q1, h3);
                }
            }
        }
        return;
    }
#pragma unroll
    for (int j = 0; j < NTT; j++) {
        const int n0 = 8 * j + 2 * t4;
#pragma unroll
        for (int a = 0; a < TT; a++) {
            const int row0 = (rb + a) * 16;
            if (n0 < pn) {
                __half* o = slots.row(poff + n0) + row0 + g;
                o[0] = __float2half_rn(acc[a][j][0] * (1.f / kSlotScale));
                o[8] = __float2half_rn(acc[a][j][2] * (1.f / kSlotScale));
            }
            if (n0 + 1 < pn) {
                __half* o = slots.row(poff + n0 + 1) + row0 + g;
                o[0] = __float2half_rn(acc[a][j][1] * (1.f / kSlotScale));
                o[8] = __float2half_rn(acc[a][j][3] * (1.f / kSlotScale));
            }
        }
    }
}
template <int TT = 2, bool PK = true, int MINB = 1>  // grid (H / 16 / 4 / TT, jobs)
__global__ void __launch_bounds__(128, MINB) k_moe_dn_q(const PfJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                  const __half* __restrict__ act, SlotBuf slots) {
    const int job = blockIdx.y;
    if (job >= *njobs) return;
    const int ngj = jobs[job].ng;
    if (ngj == 0) return;
    SlotBuf sb = slots;
    if (sb.cut) {  // slot window: only the jobs whose slots lie in [cut[p], cut[p + 1]) (a job never straddles a cut)
        const int lo = sb.cut[sb.p], o = jobs[job].off;
        if (o < lo || o >= sb.cut[sb.p + 1]) return;
        sb.lo = lo;
    }
    switch ((jobs[job].n + 7) >> 3) {
        case 1: dn_q_job<1, TT, PK>(jobs, job, ngj, act, sb); break;
        case 2: dn_q_job<2, TT, PK>(jobs, job, ngj, act, sb); break;
        case 3: dn_q_job<3, TT, PK>(jobs, job, ngj, act, sb); break;
        case 4: dn_q_job<4, TT, PK>(jobs, job, ngj, act, sb); break;
        case 5: dn_q_job<5, TT, PK>(jobs, job, ngj, act, sb); break;
        case 6: dn_q_job<6, TT, PK>(jobs, job, ngj, act, sb); break;
        case 7: dn_q_job<7, TT, PK>(jobs, job, ngj, act, sb); break;
        default: dn_q_job<8, TT, PK>(jobs, job, ngj, act, sb); break;
    }
}

// [q4g-dn2] MoE prefill down v2: one 8-warp block per job (an expert's token chunk, all its ngj local groups). The
// job's activation rows of every group (XQ 128 B, 16-byte pieces XOR-swizzled by row & 7, + {sx, -M sx}) are staged
// in shared memory once (k_moe_dn_q: each of the 16 row blocks loaded them from global memory, one dependent load
// round per group); warp w then walks the output tiles w, w + 8, ... (H / 16 tiles), per tile the groups in order,
// with the weights + scales of the next (tile, group) step already in registers. Per output the same MMAs, flush and
// group order as k_moe_dn_q<1 or 2, PK = true>: bit-identical slot rows.
constexpr int DN2_TT = 64;  // tokens per job (<= 64)
template <int NTT, int WJ = 0>  // WJ: as gu_q_job ([q35-nf4])
__device__ __forceinline__ void dn2_job(const PfJob* __restrict__ jobs, int job, int ngj, const __half* __restrict__ act,
                                        const SlotBuf& slots, unsigned char* xs, float4* xsc, const PfJob* pjs) {
    const int pn = jobs[job].n, poff = jobs[job].off;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const unsigned char* actb = reinterpret_cast<const unsigned char*>(act);
    constexpr int R = 8 * NTT;  // staged rows per group (rows >= pn hold token 0, as k_moe_dn_q's clamped loads)
    for (int i = threadIdx.x; i < ngj * R * 8; i += blockDim.x) {
        const int k = i / (R * 8), r = (i >> 3) % R, p = i & 7;
        const unsigned char* src = actb + (size_t)(pjs[k].aoff + (r < pn ? r : 0)) * GRP * 2 + p * 16;
        const unsigned dst = (unsigned)__cvta_generic_to_shared(xs + (k * DN2_TT + r) * 128 + ((p ^ (r & 7)) * 16));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src));
    }
    for (int i = threadIdx.x; i < ngj * R; i += blockDim.x) {
        const int k = i / R, r = i % R;
        const unsigned char* src = actb + (size_t)(pjs[k].aoff + (r < pn ? r : 0)) * GRP * 2 + GRP;
        const unsigned dst = (unsigned)__cvta_generic_to_shared(xsc + k * DN2_TT + r);
        // (review2 L3) the 8 scale bytes through L2 only (.cg, 16-byte slot, src-size 8: the rest zero-filled): the row was
        // fp16 activations until k_act_to_q rewrote it in place, so an L1 line of the old bytes must not serve it
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 8;" ::"r"(dst), "l"(src));
    }
    asm volatile("cp.async.commit_group;");
    // first step's weights while the activations land
    constexpr int NT = H / 16, TPW = NT / 8;  // tiles, tiles per warp
    const int nst = TPW * ngj;
    uint4 wx2 = make_uint4(0, 0, 0, 0), wx3 = wx2, wn2 = wx2, wn3 = wx2;  // [q35-nf4] INT8 records: chunk 1's two uint4
    uint2 hx0 = make_uint2(0u, 0u), hx1 = hx0, hm0 = hx0, hm1 = hx0;  // [q35-int6] WJ 4: high-bit words of w0 / w1 (current, next)
    auto ldw = [&](int it, uint4& w0, uint4& w1, uint4& w2, uint4& w3, float& s0, float& s8) {
        const int tile = warp + 8 * (it / ngj), k = it % ngj;
        if constexpr (WJ == 2) {
            const uint4* qp = pjs[k].w.dq + (size_t)tile * 4 * 32 + lane;
            w0 = __ldg(qp); w1 = __ldg(qp + 32); w2 = __ldg(qp + 64); w3 = __ldg(qp + 96);
            const bf16* sb = reinterpret_cast<const bf16*>(pjs[k].w.ds);
            s0 = __bfloat162float(sb[tile * 16 + g]);
            s8 = __bfloat162float(sb[tile * 16 + g + 8]);
        } else {
            (void)w2; (void)w3;
            const uint4* qp = pjs[k].w.dq + (size_t)tile * 2 * 32 + lane;
            w0 = __ldg(qp); w1 = __ldg(qp + 32);
            s0 = __half2float(pjs[k].w.ds[tile * 16 + g]);
            s8 = __half2float(pjs[k].w.ds[tile * 16 + g + 8]);
            if constexpr (WJ == 1 || WJ == 3) { s0 *= kNf4Pf; s8 *= kNf4Pf; }
            else if constexpr (WJ == 4) {
                s0 *= kI6Pf; s8 *= kI6Pf;
                const uint2* hq = reinterpret_cast<const uint2*>(reinterpret_cast<const char*>(pjs[k].w.dq) + I6_DH_OFF) + (size_t)tile * 2 * 32 + lane;
                hm0 = __ldg(hq); hm1 = __ldg(hq + 32);
            }
            else if constexpr (kQW16) { s0 *= 0.0625f; s8 *= 0.0625f; }
        }
    };
    uint4 wn0, wn1;
    float sn0, sn8;
    ldw(0, wn0, wn1, wn2, wn3, sn0, sn8);
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    float acc[NTT][4];
    for (int it = 0; it < nst; it++) {
        const int k = it % ngj;
        const uint4 w0 = wn0, w1 = wn1;
        if constexpr (WJ == 2) { wx2 = wn2; wx3 = wn3; }
        if constexpr (WJ == 4) { hx0 = hm0; hx1 = hm1; }
        const float s0 = sn0, s8 = sn8;
        if (it + 1 < nst) ldw(it + 1, wn0, wn1, wn2, wn3, sn0, sn8);
        if (k == 0)
#pragma unroll
            for (int j = 0; j < NTT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
        const unsigned char* xk = xs + k * DN2_TT * 128;
        uint32_t ci[NTT][4];
#pragma unroll
        for (int c = 0; c < 2; c++) {
            uint32_t A[2][4];
            if constexpr (WJ == 2) {
                q_dequant_w8(c ? wx2 : w0, A[0]);
                q_dequant_w8(c ? wx3 : w1, A[1]);
            } else if constexpr (WJ == 1) {
                q_dequant_nf4(c ? w1.x : w0.x, c ? w1.y : w0.y, A[0]);
                q_dequant_nf4(c ? w1.z : w0.z, c ? w1.w : w0.w, A[1]);
            } else if constexpr (WJ == 3) {
                q_dequant_kf(c ? w1.x : w0.x, c ? w1.y : w0.y, A[0]);
                q_dequant_kf(c ? w1.z : w0.z, c ? w1.w : w0.w, A[1]);
            } else if constexpr (WJ == 4) {
                q_dequant_i6(c ? w1.x : w0.x, c ? w1.y : w0.y, c ? hx1.x : hx0.x, A[0]);
                q_dequant_i6(c ? w1.z : w0.z, c ? w1.w : w0.w, c ? hx1.y : hx0.y, A[1]);
            } else if constexpr (kQW16) {
                q_dequant16(c ? w1.x : w0.x, c ? w1.y : w0.y, A[0]);
                q_dequant16(c ? w1.z : w0.z, c ? w1.w : w0.w, A[1]);
            } else {
                q_dequant(c ? w1.x : w0.x, c ? w1.y : w0.y, A[0]);
                q_dequant(c ? w1.z : w0.z, c ? w1.w : w0.w, A[1]);
            }
#pragma unroll
            for (int j = 0; j < NTT; j++) {
                const uint4 bq = *reinterpret_cast<const uint4*>(xk + (8 * j + g) * 128 + (((4 * c + t4) ^ g) * 16));
#pragma unroll
                for (int s2 = 0; s2 < 2; s2++) {
                    const uint32_t b0 = s2 ? bq.z : bq.x, b1 = s2 ? bq.w : bq.y;
                    if (c == 0 && s2 == 0) q_mma_init(ci[j], A[0], b0, b1);
                    else q_mma(ci[j], A[s2], b0, b1);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NTT; j++) {
            const float4 x0 = xsc[k * DN2_TT + 8 * j + 2 * t4], x1 = xsc[k * DN2_TT + 8 * j + 2 * t4 + 1];
            acc[j][0] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[j][0]), x0.x, x0.y), s0, acc[j][0]);
            acc[j][1] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[j][1]), x1.x, x1.y), s0, acc[j][1]);
            acc[j][2] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[j][2]), x0.x, x0.y), s8, acc[j][2]);
            acc[j][3] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[j][3]), x1.x, x1.y), s8, acc[j][3]);
        }
        if (k == ngj - 1) {  // the tile's slot halves (k_moe_dn_q's PK store)
            const int row0 = (warp + 8 * (it / ngj)) * 16;
            const bool ev = (g & 1) == 0;
#pragma unroll
            for (int j = 0; j < NTT; j++) {
                const int n0 = 8 * j + 2 * t4;
                const __half h0 = __float2half_rn(acc[j][0] * (1.f / kSlotScale));
                const __half h1 = __float2half_rn(acc[j][1] * (1.f / kSlotScale));
                const __half h2 = __float2half_rn(acc[j][2] * (1.f / kSlotScale));
                const __half h3 = __float2half_rn(acc[j][3] * (1.f / kSlotScale));
                const unsigned u0 = __half_as_ushort(ev ? h1 : h0), u1 = __half_as_ushort(ev ? h3 : h2);
                const unsigned r = __shfl_xor_sync(0xffffffffu, u0 | (u1 << 16), 4);
                const __half q0 = __ushort_as_half((unsigned short)(r & 0xffffu)), q1 = __ushort_as_half((unsigned short)(r >> 16));
                const int n = ev ? n0 : n0 + 1, c0 = row0 + (g & ~1);
                if (n < pn) {
                    __half* o = slots.row(poff + n) + c0;
                    *reinterpret_cast<__half2*>(o) = ev ? __halves2half2(h0, q0) : __halves2half2(q0, h1);
                    *reinterpret_cast<__half2*>(o + 8) = ev ? __halves2half2(h2, q1) : __halves2half2(q1, h3);
                }
            }
        }
    }
}
template <int MINB = 2, int WF = 0>  // grid (jobs); WF ([q35-nf4]) 1: NF4 routed jobs, INT8 shared-expert records; 4 ([q35-int6]) INT6, 5 ([q35-kf]) kf
__global__ void __launch_bounds__(256, MINB) k_moe_dn_q2(const PfJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                     const __half* __restrict__ act, SlotBuf slots) {
    __shared__ __align__(16) unsigned char xs[NGRP * DN2_TT * 128];
    __shared__ __align__(16) float4 xsc[NGRP * DN2_TT];  // ({sx, -M sx, 0, 0}: 16-byte .cg slots, review2 L3)
    __shared__ PfJob pjs[NGRP];
    const int job = blockIdx.x;
    if (job >= *njobs) return;
    const int ngj = jobs[job].ng;
    if (ngj == 0) return;
    SlotBuf sb = slots;
    if (sb.cut) {
        const int lo = sb.cut[sb.p], o = jobs[job].off;
        if (o < lo || o >= sb.cut[sb.p + 1]) return;
        sb.lo = lo;
    }
    if (threadIdx.x < ngj) pjs[threadIdx.x] = jobs[job + threadIdx.x];
    __syncthreads();
    if constexpr (wf_has_rec(WF)) {  // NF4 (WJ 1), [q35-int6] INT6 (WF 4, WJ 4), [q35-kf] kf (WF 5, WJ 3)
        const bool q8 = job_s8<WF>(pjs[0].w.gq);  // (an expert's groups share the format)
        constexpr int WJ = WF == 5 ? 3 : WF == 4 ? 4 : 1;
#define QE_DN2_CASE(n) case n: if (q8) dn2_job<n, 2>(jobs, job, ngj, act, sb, xs, xsc, pjs); else dn2_job<n, WJ>(jobs, job, ngj, act, sb, xs, xsc, pjs); break;
        switch ((jobs[job].n + 7) >> 3) {
            QE_DN2_CASE(1) QE_DN2_CASE(2) QE_DN2_CASE(3) QE_DN2_CASE(4) QE_DN2_CASE(5) QE_DN2_CASE(6) QE_DN2_CASE(7)
            default: if (q8) dn2_job<8, 2>(jobs, job, ngj, act, sb, xs, xsc, pjs); else dn2_job<8, WJ>(jobs, job, ngj, act, sb, xs, xsc, pjs); break;
        }
#undef QE_DN2_CASE
        return;
    }
    switch ((jobs[job].n + 7) >> 3) {
        case 1: dn2_job<1>(jobs, job, ngj, act, sb, xs, xsc, pjs); break;
        case 2: dn2_job<2>(jobs, job, ngj, act, sb, xs, xsc, pjs); break;
        case 3: dn2_job<3>(jobs, job, ngj, act, sb, xs, xsc, pjs); break;
        case 4: dn2_job<4>(jobs, job, ngj, act, sb, xs, xsc, pjs); break;
        case 5: dn2_job<5>(jobs, job, ngj, act, sb, xs, xsc, pjs); break;
        case 6: dn2_job<6>(jobs, job, ngj, act, sb, xs, xsc, pjs); break;
        case 7: dn2_job<7>(jobs, job, ngj, act, sb, xs, xsc, pjs); break;
        default: dn2_job<8>(jobs, job, ngj, act, sb, xs, xsc, pjs); break;
    }
}

// ------------------------------------------------------------------ Native W8A16 MoE prefill W8A8 kernels (BF16 scales)
template <int Bits>
__device__ __forceinline__ void q_expert_fragment(const uint4* w, int c, uint32_t a[2][4]) {
    if constexpr (Bits == 4) {
        q_dequant(w[c].x, w[c].y, a[0]);
        q_dequant(w[c].z, w[c].w, a[1]);
    } else {
#pragma unroll
        for (int s = 0; s < 2; s++) {
            const uint4 u = w[2 * c + s];
            a[s][0] = __byte_perm(u.x, u.y, 0x5140);
            a[s][1] = __byte_perm(u.x, u.y, 0x7362);
            a[s][2] = __byte_perm(u.z, u.w, 0x5140);
            a[s][3] = __byte_perm(u.z, u.w, 0x7362);
        }
    }
}

template <int Bits, int G, int NTT, int WT>
__device__ __forceinline__ void gu_q_job_w8(const PfJob& pj, int rh, const int* __restrict__ tl, const float* __restrict__ wl,
                                            const int8_t* __restrict__ xq, const float2* __restrict__ xqs,
                                            __half* __restrict__ act, int8_t (*xs)[GQ_TT][GQ_KS],
                                            float2 (*ss)[GQ_TT][GQ_KS / G]) {
    static_assert(Bits == 4 || Bits == 8, "Bits");
    constexpr int KS = GQ_KS, NKS = H / KS, NST = GQ_NST, SUB = KS / G, chunks = (H >> 6) * (Bits / 4), groups = H >> 7;
    constexpr int NW = Bits / 2;
    const int m = pj.n;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const int st_r = threadIdx.x >> 2, st_h = threadIdx.x & 3;
    const int8_t* xrow = xq + (size_t)tl[pj.off + (st_r < m ? st_r : m - 1)] * XQ_LD;
    const float2* srow = xqs + (size_t)tl[pj.off + ((int)threadIdx.x < m ? (int)threadIdx.x : m - 1)] * XQS_LD;
    auto stage = [&](int ks) {
        const int b = ks % NST;
        if (st_r < 8 * NTT) {
#pragma unroll
            for (int p2 = 0; p2 < 2; p2++) {
                const int p = 2 * st_h + p2, ps = p ^ ((st_r & 1) << 2);
                const unsigned dst = (unsigned)__cvta_generic_to_shared(&xs[b][st_r][ps * 16]);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(xrow + ks * KS + p * 16));
            }
        }
        if ((int)threadIdx.x < 8 * NTT) {
            if constexpr (SUB == 2) {
                const unsigned dst = (unsigned)__cvta_generic_to_shared(&ss[b][threadIdx.x][0]);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(srow + ks * SUB));
            } else {
#pragma unroll
                for (int s = 0; s < SUB; s++) ss[b][threadIdx.x][s] = __ldcg(srow + ks * SUB + s);
            }
        }
        asm volatile("cp.async.commit_group;");
    };
    const int tw0 = WT == 2 ? 2 * warp : 8 * rh + warp;
    const uint4* qp[WT];
    const void* sp[WT];
#pragma unroll
    for (int a = 0; a < WT; a++) {
        qp[a] = pj.w.gq + (size_t)(tw0 + a) * chunks * 32 + lane;
        sp[a] = reinterpret_cast<const char*>(pj.w.gs) + (size_t)(tw0 + a) * groups * 16 * 2;
    }
    float acc[WT][NTT][4];
#pragma unroll
    for (int a = 0; a < WT; a++)
#pragma unroll
        for (int j = 0; j < NTT; j++) acc[a][j][0] = acc[a][j][1] = acc[a][j][2] = acc[a][j][3] = 0.f;
#pragma unroll
    for (int s = 0; s < NST - 1; s++) stage(s);
    uint4 wn[WT][NW], wn2[WT][NW];
    typename ScaleRaw<Bits>::type sn[WT][2], sn2[WT][2];
#pragma unroll
    for (int a = 0; a < WT; a++) {
#pragma unroll
        for (int q = 0; q < NW; q++) {
            wn[a][q] = __ldg(qp[a] + (size_t)q * 32);
            wn2[a][q] = __ldg(qp[a] + (size_t)(NW + q) * 32);
        }
        sn[a][0] = gs_raw<Bits>(sp[a], g); sn[a][1] = gs_raw<Bits>(sp[a], g + 8);
        sn2[a][0] = gs_raw<Bits>(sp[a], 16 + g); sn2[a][1] = gs_raw<Bits>(sp[a], 24 + g);
    }
    for (int ks = 0; ks < NKS; ks++) {
        const int b = ks % NST;
        uint4 w[WT][NW];
        float sw0[WT], sw8[WT];
#pragma unroll
        for (int a = 0; a < WT; a++) {
#pragma unroll
            for (int q = 0; q < NW; q++) { w[a][q] = wn[a][q]; wn[a][q] = wn2[a][q]; }
            sw0[a] = gs_f<Bits>(sn[a][0]); sw8[a] = gs_f<Bits>(sn[a][1]);
            sn[a][0] = sn2[a][0]; sn[a][1] = sn2[a][1];
            if (ks + 2 < NKS) {
#pragma unroll
                for (int q = 0; q < NW; q++) wn2[a][q] = __ldg(qp[a] + (size_t)((ks + 2) * NW + q) * 32);
                sn2[a][0] = gs_raw<Bits>(sp[a], (ks + 2) * 16 + g);
                sn2[a][1] = gs_raw<Bits>(sp[a], (ks + 2) * 16 + g + 8);
            }
        }
        asm volatile("cp.async.wait_group %0;" ::"n"(NST - 2));
        __syncthreads();
        if (ks + NST - 1 < NKS) stage(ks + NST - 1);
        else asm volatile("cp.async.commit_group;");
        uint32_t ci[WT][NTT][4];
#pragma unroll
        for (int c = 0; c < 2; c++) {
            uint32_t A[WT][2][4];
#pragma unroll
            for (int a = 0; a < WT; a++) q_expert_fragment<Bits>(w[a], c, A[a]);
            const bool first = c == 0 || G == 64;
#pragma unroll
            for (int s2 = 0; s2 < 2; s2++) {
#pragma unroll
                for (int j = 0; j < NTT; j++) {
                    const int row = 8 * j + g, pc = (c * 4 + t4) ^ ((row & 1) << 2);
                    const uint2 bq = *reinterpret_cast<const uint2*>(&xs[b][row][pc * 16 + 8 * s2]);
#pragma unroll
                    for (int a = 0; a < WT; a++) {
                        if (s2 == 0 && first) q_mma_init(ci[a][j], A[a][0], bq.x, bq.y);
                        else q_mma(ci[a][j], A[a][s2], bq.x, bq.y);
                    }
                }
            }
            if (G == 128 && c == 0) continue;
            const int sg = G == 64 ? c : 0;
#pragma unroll
            for (int j = 0; j < NTT; j++) {
                const float2 x0 = ss[b][8 * j + 2 * t4][sg], x1 = ss[b][8 * j + 2 * t4 + 1][sg];
#pragma unroll
                for (int a = 0; a < WT; a++) {
                    const float f0 = __fmaf_rn(__uint_as_float(ci[a][j][0]), x0.x, x0.y);
                    const float f1 = __fmaf_rn(__uint_as_float(ci[a][j][1]), x1.x, x1.y);
                    const float f2 = __fmaf_rn(__uint_as_float(ci[a][j][2]), x0.x, x0.y);
                    const float f3 = __fmaf_rn(__uint_as_float(ci[a][j][3]), x1.x, x1.y);
                    const float s0 = sw0[a], s8 = sw8[a];
                    acc[a][j][0] = __fmaf_rn(f0, s0, acc[a][j][0]);
                    acc[a][j][1] = __fmaf_rn(f1, s0, acc[a][j][1]);
                    acc[a][j][2] = __fmaf_rn(f2, s8, acc[a][j][2]);
                    acc[a][j][3] = __fmaf_rn(f3, s8, acc[a][j][3]);
                }
            }
        }
    }
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
#pragma unroll
    for (int a = 0; a < WT; a++) {
        const int col = (tw0 + a) * 8 + g;
#pragma unroll
        for (int j = 0; j < NTT; j++) {
            const int n0 = 8 * j + 2 * t4, n1 = n0 + 1;
            if (n0 < m) store_xh(act + (size_t)(pj.aoff + n0) * GRP, col, silu(acc[a][j][0]) * acc[a][j][2] * wl[pj.off + n0]);
            if (n1 < m) store_xh(act + (size_t)(pj.aoff + n1) * GRP, col, silu(acc[a][j][1]) * acc[a][j][3] * wl[pj.off + n1]);
        }
    }
}
template <int Bits, int G, int WT = 2>
__global__ void __launch_bounds__(256, WT == 2 ? 1 : 2) k_moe_gu_q_w8(const PfJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                     const int* __restrict__ tl, const float* __restrict__ wl,
                                                     const int8_t* __restrict__ xq, const float2* __restrict__ xqs,
                                                     __half* __restrict__ act) {
    static_assert(G == 64 || G == 128, "G");
    __shared__ __align__(16) int8_t xs[GQ_NST][GQ_TT][GQ_KS];
    __shared__ __align__(16) float2 ss[GQ_NST][GQ_TT][GQ_KS / G];
    const int nj = *njobs;
    for (int jb = (int)blockIdx.x; jb < nj * (3 - WT); jb += gridDim.x) {
        const int job = nj - 1 - jb / (3 - WT), rh = jb % (3 - WT);
        const PfJob pj = jobs[job];
        switch ((pj.n + 7) >> 3) {
            case 1: gu_q_job_w8<Bits, G, 1, WT>(pj, rh, tl, wl, xq, xqs, act, xs, ss); break;
            case 2: gu_q_job_w8<Bits, G, 2, WT>(pj, rh, tl, wl, xq, xqs, act, xs, ss); break;
            case 3: gu_q_job_w8<Bits, G, 3, WT>(pj, rh, tl, wl, xq, xqs, act, xs, ss); break;
            case 4: gu_q_job_w8<Bits, G, 4, WT>(pj, rh, tl, wl, xq, xqs, act, xs, ss); break;
            case 5: gu_q_job_w8<Bits, G, 5, WT>(pj, rh, tl, wl, xq, xqs, act, xs, ss); break;
            case 6: gu_q_job_w8<Bits, G, 6, WT>(pj, rh, tl, wl, xq, xqs, act, xs, ss); break;
            case 7: gu_q_job_w8<Bits, G, 7, WT>(pj, rh, tl, wl, xq, xqs, act, xs, ss); break;
            default: gu_q_job_w8<Bits, G, 8, WT>(pj, rh, tl, wl, xq, xqs, act, xs, ss); break;
        }
    }
}

template <int Bits, int NTT, int TT, bool PK = true>
__device__ __forceinline__ void dn_q_job_w8(const PfJob* __restrict__ jobs, int job, int ngj, const __half* __restrict__ act,
                                            SlotBuf slots) {
    static_assert(Bits == 4 || Bits == 8, "Bits");
    constexpr int NW = Bits / 2;
    const int pn = jobs[job].n, poff = jobs[job].off;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const int rb = (blockIdx.x * 4 + warp) * TT;
    const unsigned char* actb = reinterpret_cast<const unsigned char*>(act);
    float acc[TT][NTT][4];
#pragma unroll
    for (int a = 0; a < TT; a++)
#pragma unroll
        for (int j = 0; j < NTT; j++) acc[a][j][0] = acc[a][j][1] = acc[a][j][2] = acc[a][j][3] = 0.f;
    for (int k = 0; k < ngj; k++) {
        const PfJob pj = jobs[job + k];
        uint4 w[TT][NW];
        float s0[TT], s8[TT];
#pragma unroll
        for (int a = 0; a < TT; a++) {
            const uint4* qp = pj.w.dq + (size_t)(rb + a) * NW * 32 + lane;
#pragma unroll
            for (int q = 0; q < NW; q++) w[a][q] = __ldg(qp + (size_t)q * 32);
            s0[a] = moe_scale<Bits>(pj.w.ds, (size_t)(rb + a) * 16 + g);
            s8[a] = moe_scale<Bits>(pj.w.ds, (size_t)(rb + a) * 16 + g + 8);
        }
        uint4 bq[NTT][2];
        float2 x0[NTT], x1[NTT];
#pragma unroll
        for (int j = 0; j < NTT; j++) {
            const int r = 8 * j + g < pn ? 8 * j + g : 0;
            const unsigned char* ap = actb + (size_t)(pj.aoff + r) * GRP * 2;
            bq[j][0] = *reinterpret_cast<const uint4*>(ap + t4 * 16);
            bq[j][1] = *reinterpret_cast<const uint4*>(ap + (4 + t4) * 16);
            const int n0 = 8 * j + 2 * t4, n1 = n0 + 1;
            x0[j] = *reinterpret_cast<const float2*>(actb + (size_t)(pj.aoff + (n0 < pn ? n0 : 0)) * GRP * 2 + GRP);
            x1[j] = *reinterpret_cast<const float2*>(actb + (size_t)(pj.aoff + (n1 < pn ? n1 : 0)) * GRP * 2 + GRP);
        }
        uint32_t ci[TT][NTT][4];
#pragma unroll
        for (int c = 0; c < 2; c++) {
            uint32_t A[TT][2][4];
#pragma unroll
            for (int a = 0; a < TT; a++) q_expert_fragment<Bits>(w[a], c, A[a]);
#pragma unroll
            for (int s2 = 0; s2 < 2; s2++)
#pragma unroll
                for (int j = 0; j < NTT; j++) {
                    const uint32_t b0 = s2 ? bq[j][c].z : bq[j][c].x, b1 = s2 ? bq[j][c].w : bq[j][c].y;
#pragma unroll
                    for (int a = 0; a < TT; a++) {
                        if (c == 0 && s2 == 0) q_mma_init(ci[a][j], A[a][0], b0, b1);
                        else q_mma(ci[a][j], A[a][s2], b0, b1);
                    }
                }
        }
#pragma unroll
        for (int a = 0; a < TT; a++)
#pragma unroll
            for (int j = 0; j < NTT; j++) {
                acc[a][j][0] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[a][j][0]), x0[j].x, x0[j].y), s0[a], acc[a][j][0]);
                acc[a][j][1] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[a][j][1]), x1[j].x, x1[j].y), s0[a], acc[a][j][1]);
                acc[a][j][2] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[a][j][2]), x0[j].x, x0[j].y), s8[a], acc[a][j][2]);
                acc[a][j][3] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[a][j][3]), x1[j].x, x1[j].y), s8[a], acc[a][j][3]);
            }
    }
    if constexpr (PK) {
        const bool ev = (g & 1) == 0;
#pragma unroll
        for (int j = 0; j < NTT; j++) {
            const int n0 = 8 * j + 2 * t4;
#pragma unroll
            for (int a = 0; a < TT; a++) {
                const int row0 = (rb + a) * 16;
                const __half h0 = __float2half_rn(acc[a][j][0] * (1.f / kSlotScale));
                const __half h1 = __float2half_rn(acc[a][j][1] * (1.f / kSlotScale));
                const __half h2 = __float2half_rn(acc[a][j][2] * (1.f / kSlotScale));
                const __half h3 = __float2half_rn(acc[a][j][3] * (1.f / kSlotScale));
                const unsigned s0 = __half_as_ushort(ev ? h1 : h0), s1 = __half_as_ushort(ev ? h3 : h2);
                const unsigned r = __shfl_xor_sync(0xffffffffu, s0 | (s1 << 16), 4);
                const __half q0 = __ushort_as_half((unsigned short)(r & 0xffffu)), q1 = __ushort_as_half((unsigned short)(r >> 16));
                const int n = ev ? n0 : n0 + 1, c0 = row0 + (g & ~1);
                if (n < pn) {
                    __half* o = slots.row(poff + n) + c0;
                    *reinterpret_cast<__half2*>(o) = ev ? __halves2half2(h0, q0) : __halves2half2(q0, h1);
                    *reinterpret_cast<__half2*>(o + 8) = ev ? __halves2half2(h2, q1) : __halves2half2(q1, h3);
                }
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < NTT; j++) {
            const int n0 = 8 * j + 2 * t4, n1 = n0 + 1;
            if (n0 < pn) {
                __half* p = slots.row(poff + n0);
#pragma unroll
                for (int a = 0; a < TT; a++) {
                    const int row0 = (rb + a) * 16;
                    p[row0 + g] = __float2half_rn(acc[a][j][0] * (1.f / kSlotScale));
                    p[row0 + g + 8] = __float2half_rn(acc[a][j][2] * (1.f / kSlotScale));
                }
            }
            if (n1 < pn) {
                __half* p = slots.row(poff + n1);
#pragma unroll
                for (int a = 0; a < TT; a++) {
                    const int row0 = (rb + a) * 16;
                    p[row0 + g] = __float2half_rn(acc[a][j][1] * (1.f / kSlotScale));
                    p[row0 + g + 8] = __float2half_rn(acc[a][j][3] * (1.f / kSlotScale));
                }
            }
        }
    }
}
template <int Bits, int TT = 2, bool PK = true, int MINB = 1>
__global__ void __launch_bounds__(128, MINB) k_moe_dn_q_w8(const PfJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                           const __half* __restrict__ act, SlotBuf slots) {
    const int job = blockIdx.y;
    if (job >= *njobs) return;
    const int ngj = jobs[job].ng;
    if (ngj == 0) return;
    SlotBuf sb = slots;
    if (slots.cut) {
        const int lo = slots.cut[slots.p], hi = slots.cut[slots.p + 1];
        if (jobs[job].off < lo || jobs[job].off >= hi) return;
        sb.lo = lo;
    }
    switch ((jobs[job].n + 7) >> 3) {
        case 1: dn_q_job_w8<Bits, 1, TT, PK>(jobs, job, ngj, act, sb); break;
        case 2: dn_q_job_w8<Bits, 2, TT, PK>(jobs, job, ngj, act, sb); break;
        case 3: dn_q_job_w8<Bits, 3, TT, PK>(jobs, job, ngj, act, sb); break;
        case 4: dn_q_job_w8<Bits, 4, TT, PK>(jobs, job, ngj, act, sb); break;
        case 5: dn_q_job_w8<Bits, 5, TT, PK>(jobs, job, ngj, act, sb); break;
        case 6: dn_q_job_w8<Bits, 6, TT, PK>(jobs, job, ngj, act, sb); break;
        case 7: dn_q_job_w8<Bits, 7, TT, PK>(jobs, job, ngj, act, sb); break;
        default: dn_q_job_w8<Bits, 8, TT, PK>(jobs, job, ngj, act, sb); break;
    }
}

template <int Bits, int NTT>
__device__ __forceinline__ void dn2_job_w8(const PfJob* __restrict__ jobs, int job, int ngj, const __half* __restrict__ act,
                                           const SlotBuf& slots, unsigned char* xs, float4* xsc, const PfJob* pjs) {
    static_assert(Bits == 4 || Bits == 8, "Bits");
    constexpr int NW = Bits / 2;
    const int pn = jobs[job].n, poff = jobs[job].off;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const unsigned char* actb = reinterpret_cast<const unsigned char*>(act);
    constexpr int R = 8 * NTT;
    for (int i = threadIdx.x; i < ngj * R * 8; i += blockDim.x) {
        const int k = i / (R * 8), r = (i >> 3) % R, p = i & 7;
        const unsigned char* src = actb + (size_t)(pjs[k].aoff + (r < pn ? r : 0)) * GRP * 2 + p * 16;
        const unsigned dst = (unsigned)__cvta_generic_to_shared(xs + (k * DN2_TT + r) * 128 + ((p ^ (r & 7)) * 16));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src));
    }
    for (int i = threadIdx.x; i < ngj * R; i += blockDim.x) {
        const int k = i / R, r = i % R;
        const unsigned char* src = actb + (size_t)(pjs[k].aoff + (r < pn ? r : 0)) * GRP * 2 + GRP;
        const unsigned dst = (unsigned)__cvta_generic_to_shared(xsc + k * DN2_TT + r);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 8;" ::"r"(dst), "l"(src));
    }
    asm volatile("cp.async.commit_group;");
    constexpr int NT = H / 16, TPW = NT / 8;
    const int nst = TPW * ngj;
    auto ldw = [&](int it, uint4 w[NW], float& s0, float& s8) {
        const int tile = warp + 8 * (it / ngj), k = it % ngj;
        const uint4* qp = pjs[k].w.dq + (size_t)tile * NW * 32 + lane;
#pragma unroll
        for (int q = 0; q < NW; q++) w[q] = __ldg(qp + (size_t)q * 32);
        s0 = moe_scale<Bits>(pjs[k].w.ds, (size_t)tile * 16 + g);
        s8 = moe_scale<Bits>(pjs[k].w.ds, (size_t)tile * 16 + g + 8);
    };
    uint4 wn[NW];
    float sn0, sn8;
    ldw(0, wn, sn0, sn8);
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    float acc[NTT][4];
    for (int it = 0; it < nst; it++) {
        const int k = it % ngj;
        uint4 w[NW];
#pragma unroll
        for (int q = 0; q < NW; q++) w[q] = wn[q];
        const float s0 = sn0, s8 = sn8;
        if (it + 1 < nst) ldw(it + 1, wn, sn0, sn8);
        if (k == 0)
#pragma unroll
            for (int j = 0; j < NTT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
        uint32_t ci[NTT][4];
        const unsigned char* xk = xs + k * DN2_TT * 128;
#pragma unroll
        for (int c = 0; c < 2; c++) {
            uint32_t A[2][4];
            q_expert_fragment<Bits>(w, c, A);
#pragma unroll
            for (int j = 0; j < NTT; j++) {
                const int r = 8 * j + g;
                const uint4 bq = *reinterpret_cast<const uint4*>(xk + r * 128 + (((c * 4 + t4) ^ (r & 7)) * 16));
                if (c == 0) q_mma_init(ci[j], A[0], bq.x, bq.y);
                else q_mma(ci[j], A[0], bq.x, bq.y);
                q_mma(ci[j], A[1], bq.z, bq.w);
            }
        }
        const float4* sk = xsc + k * DN2_TT;
#pragma unroll
        for (int j = 0; j < NTT; j++) {
            const float4 x0 = sk[8 * j + 2 * t4], x1 = sk[8 * j + 2 * t4 + 1];
            acc[j][0] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[j][0]), x0.x, x0.y), s0, acc[j][0]);
            acc[j][1] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[j][1]), x1.x, x1.y), s0, acc[j][1]);
            acc[j][2] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[j][2]), x0.x, x0.y), s8, acc[j][2]);
            acc[j][3] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[j][3]), x1.x, x1.y), s8, acc[j][3]);
        }
        if (k == ngj - 1) {
            const int row0 = (warp + 8 * (it / ngj)) * 16;
            const bool ev = (g & 1) == 0;
#pragma unroll
            for (int j = 0; j < NTT; j++) {
                const int n0 = 8 * j + 2 * t4;
                const __half h0 = __float2half_rn(acc[j][0] * (1.f / kSlotScale));
                const __half h1 = __float2half_rn(acc[j][1] * (1.f / kSlotScale));
                const __half h2 = __float2half_rn(acc[j][2] * (1.f / kSlotScale));
                const __half h3 = __float2half_rn(acc[j][3] * (1.f / kSlotScale));
                const unsigned u0 = __half_as_ushort(ev ? h1 : h0), u1 = __half_as_ushort(ev ? h3 : h2);
                const unsigned r = __shfl_xor_sync(0xffffffffu, u0 | (u1 << 16), 4);
                const __half q0 = __ushort_as_half((unsigned short)(r & 0xffffu)), q1 = __ushort_as_half((unsigned short)(r >> 16));
                const int n = ev ? n0 : n0 + 1, c0 = row0 + (g & ~1);
                if (n < pn) {
                    __half* o = slots.row(poff + n) + c0;
                    *reinterpret_cast<__half2*>(o) = ev ? __halves2half2(h0, q0) : __halves2half2(q0, h1);
                    *reinterpret_cast<__half2*>(o + 8) = ev ? __halves2half2(h2, q1) : __halves2half2(q1, h3);
                }
            }
        }
    }
}
template <int Bits, int MINB = 2>
__global__ void __launch_bounds__(256, MINB) k_moe_dn_q2_w8(const PfJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                            const __half* __restrict__ act, SlotBuf slots) {
    __shared__ __align__(16) unsigned char xs[NGRP * DN2_TT * 128];
    __shared__ __align__(16) float4 xsc[NGRP * DN2_TT];
    __shared__ PfJob pjs[NGRP];
    const int job = blockIdx.x;
    if (job >= *njobs) return;
    const int ngj = jobs[job].ng;
    if (ngj == 0) return;
    SlotBuf sb = slots;
    if (slots.cut) {
        const int lo = slots.cut[slots.p], hi = slots.cut[slots.p + 1];
        if (jobs[job].off < lo || jobs[job].off >= hi) return;
        sb.lo = lo;
    }
    if (threadIdx.x < ngj) pjs[threadIdx.x] = jobs[job + threadIdx.x];
    __syncthreads();
    switch ((jobs[job].n + 7) >> 3) {
        case 1: dn2_job_w8<Bits, 1>(jobs, job, ngj, act, sb, xs, xsc, pjs); break;
        case 2: dn2_job_w8<Bits, 2>(jobs, job, ngj, act, sb, xs, xsc, pjs); break;
        case 3: dn2_job_w8<Bits, 3>(jobs, job, ngj, act, sb, xs, xsc, pjs); break;
        case 4: dn2_job_w8<Bits, 4>(jobs, job, ngj, act, sb, xs, xsc, pjs); break;
        case 5: dn2_job_w8<Bits, 5>(jobs, job, ngj, act, sb, xs, xsc, pjs); break;
        case 6: dn2_job_w8<Bits, 6>(jobs, job, ngj, act, sb, xs, xsc, pjs); break;
        case 7: dn2_job_w8<Bits, 7>(jobs, job, ngj, act, sb, xs, xsc, pjs); break;
        default: dn2_job_w8<Bits, 8>(jobs, job, ngj, act, sb, xs, xsc, pjs); break;
    }
}
