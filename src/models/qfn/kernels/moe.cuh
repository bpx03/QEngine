// Flash-Next / Qwen4 kernels: MoE expert GEMV (decode). Lines 6429-7191 of flash_kernels.cuh before the R4 split.
// Holds: k_i6_hi (QE_Q35 INT6 repack), NF4 table macros, k_moe_gu, k_moe_dn, k_moe_gu_g, k_moe_dn_g.
// A piece of kernels.cuh, included there inside namespace flash after kernels/router.cuh; not a standalone header.
#ifdef QE_Q35
// [q35-int6] high bits of an INT6 matrix [N][K] (2-bit fields, 16 per word in column order) -> one uint2 per uint4 of the
// repack_w4 layout (the low words): word x of the uint2 holds the uint4's words 0 (A) / 1 (B), y words 2 / 3; slot n of a
// low word (repack_w4: nibble n) gets its 2 bits at, A: 4 + 2n (n < 4) / 20 + 2 (n - 4), B: {0, 2, 12, 14}[n & 3] + 16 (n >> 2)
// (gemv_h16.cuh xh_dequant_i6, kernels/prefill_quant.cuh q_dequant_i6)
__device__ __forceinline__ uint32_t i6_src_hi(const uint32_t* q, int K, int row, int k) {
    return (q[(size_t)row * (K >> 4) + (k >> 4)] >> (2 * (k & 15))) & 3u;
}
__global__ void k_i6_hi(const uint32_t* __restrict__ src, int N, int K, uint2* __restrict__ dst) {
    const size_t u = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (u >= (size_t)N * K / 32) return;
    uint32_t out[2] = {0u, 0u};
    const int chunks = K >> 6;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const size_t idx = 4 * u + j;  // the low word's index (repack_w4_kernel)
        const int lane = (idx >> 2) & 31;
        const size_t chunk_id = idx >> 7;
        const int r = chunk_id / chunks, c = chunk_id % chunks;
        const int g = lane >> 2, t = lane & 3;
        const int k0 = c * 64 + j * 16 + 2 * t, row = r * 16 + g;
        const uint32_t sl[8] = {i6_src_hi(src, K, row, k0), i6_src_hi(src, K, row + 8, k0), i6_src_hi(src, K, row, k0 + 8),
                                i6_src_hi(src, K, row + 8, k0 + 8), i6_src_hi(src, K, row, k0 + 1), i6_src_hi(src, K, row + 8, k0 + 1),
                                i6_src_hi(src, K, row, k0 + 9), i6_src_hi(src, K, row + 8, k0 + 9)};
        constexpr int pb[4] = {0, 2, 12, 14};
        uint32_t o = 0;
#pragma unroll
        for (int n = 0; n < 8; n++) o |= sl[n] << ((j & 1) == 0 ? (n < 4 ? 4 + 2 * n : 20 + 2 * (n - 4)) : pb[n & 3] + 16 * (n >> 2));
        out[j >> 1] |= o;
    }
    dst[u] = make_uint2(out[0], out[1]);
}
#endif
// [q35-nf4] WF 2 / 3: the NF4 pair table in shared memory (built by the block; nullptr / no code for the other formats)
#define QE_NF4_TABLE_NOSYNC                     \
    uint32_t* nf4t = nullptr;                   \
    if constexpr (WF == 2 || WF == 3) {        \
        __shared__ uint32_t nf4t_s[256];        \
        nf4_table_init(nf4t_s);                 \
        nf4t = nf4t_s;                          \
    }                                           \
    (void)nf4t
#define QE_NF4_TABLE      \
    QE_NF4_TABLE_NOSYNC;  \
    if constexpr (WF == 2 || WF == 3) __syncthreads()
// gate_up of every job: one block per (16-row tile of the group's 256 GLU-interleaved rows, job), 4 warps split
// K = 2560; NT 8-token tiles. Epilogue: act = silu(gate) * up * jw[job][t] -> XH acth[job][t][128]. H16 numerics.
template <int NT, int WF = 0>  // WF: weight format (xh_dequant_w; 1 = NF4, QE_Q35 "nf4" checkpoints)
// [qfn-moedec-ld] min blocks per SM: same code, a ptxas schedule that is faster (mb_moedec 49 jobs: gu 22.2 -> 22.0 us,
// dn 15.5 -> 13.3 us; any min-blocks bound gives the dn schedule); bit-identical. NT = 1 only (the default m <= 8 path):
// NT 2..4 (FLASH_MOE_G=0, FX gate config) keep their master registers, no spills (review L3 / L4)
// [q35-int6-rev M1] WF 4 (INT6, + 16 registers of preloaded high words): 8 blocks capped it at 64 registers with an 8 B
// spill; 5 blocks = 90 registers, no spill (mb_i6dec pair 49 jobs m 1 41.2 -> 40.3 us, m 4 42.6 -> 41.4, 66 jobs level;
// 7 / 6 blocks lose at 66 jobs)
__global__ void __launch_bounds__(128, NT == 1 ? (WF == 4 ? 5 : 8) : 0) k_moe_gu(const MoeJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                const float* __restrict__ jw, const __half* __restrict__ x,
                                                __half* __restrict__ acth, int m) { QE_IDLE_PROBE_SITE;
    const int job = blockIdx.y;
    if (job >= *njobs) return;
    const MoeJob jb = jobs[job];
    const int r = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarps = 4;
    const int g = lane >> 2, t4 = lane & 3;
    constexpr int groups = H >> 7, chunks = H >> 6;
    const int gb = warp * groups / nwarps, ge = (warp + 1) * groups / nwarps;
    const uint4* qp = jb.gq + (size_t)r * chunks * 32 + lane;
    const __half* sp = jb.gs + (size_t)r * groups * 16;
    const uint4* xr[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) {
        const int tok = 8 * j + g < m ? 8 * j + g : 0;
        xr[j] = reinterpret_cast<const uint4*>(x + (size_t)tok * H + t4 * 16);
    }
    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    if (job_s8<WF>(jb.gq)) {  // [q35-nf4] INT8 shared-expert record (W8 layout; weights loaded per group)
        const uint4* q8 = job_untag(jb.gq) + (size_t)r * (H / 32) * 32 + lane;
        const bf16* s8 = reinterpret_cast<const bf16*>(jb.gs) + (size_t)r * groups * 16;
        // the next group's 4 uint4 + scales in flight while this one computes (a dependent load per chunk made the
        // shared-expert blocks the kernel's tail)
        uint4 nw[4];
        bf16 ns0 = bf16(0.f), ns8 = bf16(0.f);
        if (gb < ge) {
#pragma unroll
            for (int i = 0; i < 4; i++) nw[i] = __ldg(q8 + (size_t)(4 * gb + i) * 32);
            ns0 = s8[gb * 16 + g]; ns8 = s8[gb * 16 + g + 8];
        }
        for (int gi = gb; gi < ge; gi++) {
            const uint4 cw[4] = {nw[0], nw[1], nw[2], nw[3]};
            const float sg = __bfloat162float(ns0) * (16.f * kXhScale);
            const float sg8 = __bfloat162float(ns8) * (16.f * kXhScale);
            if (gi + 1 < ge) {
#pragma unroll
                for (int i = 0; i < 4; i++) nw[i] = __ldg(q8 + (size_t)(4 * (gi + 1) + i) * 32);
                ns0 = s8[(gi + 1) * 16 + g]; ns8 = s8[(gi + 1) * 16 + g + 8];
            }
#pragma unroll
            for (int c = 0; c < 2; c++) {
                const int ch = 2 * gi + c;
                const uint4 wa = cw[2 * c], wb = cw[2 * c + 1];
                uint32_t hacc[NT][2];
                uint4 b0[NT], b1[NT];
#pragma unroll
                for (int j = 0; j < NT; j++) { hacc[j][0] = hacc[j][1] = 0u; b0[j] = xr[j][(size_t)ch * 8]; b1[j] = xr[j][(size_t)ch * 8 + 1]; }
                const uint32_t w8[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    uint32_t a[4];
                    xh_dequant_w8(w8[2 * q], w8[2 * q + 1], a);
#pragma unroll
                    for (int j = 0; j < NT; j++) {
                        const uint4& bb = (q >> 1) ? b1[j] : b0[j];
                        xh_mma(hacc[j], a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                    }
                }
#pragma unroll
                for (int j = 0; j < NT; j++) xh_flush(acc[j], hacc[j], sg, sg8);
            }
        }
    } else {
    // all of the warp's weights and scales first (5 groups): one memory round trip, which matters for cold groups
    // read over PCIe from host memory
    constexpr int GW = groups / 4;
    uint4 wv[GW][2];
    uint2 hv[GW][2];  // [q35-int6] WF 4: the high-bit words of wv (same index in the group's gate_up high plane)
    float sgv[GW][2];
#pragma unroll
    for (int a2 = 0; a2 < GW; a2++) {
        const int gi = gb + a2;
        wv[a2][0] = __ldg(qp + (size_t)(2 * gi) * 32);
        wv[a2][1] = __ldg(qp + (size_t)(2 * gi + 1) * 32);
        if constexpr (WF == 4) {
            const uint2* hp = reinterpret_cast<const uint2*>(reinterpret_cast<const char*>(jb.gq) + I6_GH_OFF) + (size_t)r * chunks * 32 + lane;
            hv[a2][0] = __ldg(hp + (size_t)(2 * gi) * 32);
            hv[a2][1] = __ldg(hp + (size_t)(2 * gi + 1) * 32);
        } else {
            hv[a2][0] = hv[a2][1] = make_uint2(0u, 0u);
        }
        sgv[a2][0] = __half2float(sp[gi * 16 + g]) * (kXhScale * wf_scale<WF>());
        sgv[a2][1] = __half2float(sp[gi * 16 + g + 8]) * (kXhScale * wf_scale<WF>());
    }
    QE_NF4_TABLE;
#pragma unroll
    for (int a2 = 0; a2 < GW; a2++) {
        const int gi = gb + a2;
        const float sg = sgv[a2][0], sg8 = sgv[a2][1];
        const uint4 w0 = wv[a2][0], w1 = wv[a2][1];
#pragma unroll
        for (int c = 0; c < 2; c++) {
            const int ch = 2 * gi + c;
            const uint4 wc = c ? w1 : w0;
            const uint2 hc = c ? hv[a2][1] : hv[a2][0];
            uint32_t hacc[NT][2];
            uint4 b0[NT], b1[NT];
#pragma unroll
            for (int j = 0; j < NT; j++) { hacc[j][0] = hacc[j][1] = 0u; b0[j] = xr[j][(size_t)ch * 8]; b1[j] = xr[j][(size_t)ch * 8 + 1]; }
            const uint32_t words[4] = {wc.x, wc.y, wc.z, wc.w};
#pragma unroll
            for (int q = 0; q < 4; q++) {
                uint32_t a[4];
                xh_dequant_wh<WF>(words[q], hc, a, nf4t, q);
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    const uint4& bb = (q >> 1) ? b1[j] : b0[j];
                    xh_mma(hacc[j], a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                }
            }
#pragma unroll
            for (int j = 0; j < NT; j++) xh_flush(acc[j], hacc[j], sg, sg8);
        }
    }
    }
    __shared__ float red[4][NT][32][4];
#pragma unroll
    for (int j = 0; j < NT; j++)
#pragma unroll
        for (int i = 0; i < 4; i++) red[warp][j][lane][i] = acc[j][i];
    __syncthreads();
    if (warp != 0) return;
    __half* ab = acth + (size_t)job * MAXM * GRP;
    const int col = r * 8 + g;
#pragma unroll
    for (int j = 0; j < NT; j++) {
        for (int w2 = 1; w2 < nwarps; w2++)
#pragma unroll
            for (int i = 0; i < 4; i++) acc[j][i] += red[w2][j][lane][i];
        const int n0 = 8 * j + 2 * t4, n1 = n0 + 1;
        if (n0 < m) store_xh(ab + (size_t)n0 * GRP, col, silu(acc[j][0]) * acc[j][2] * jw[job * MAXM + n0]);
        if (n1 < m) store_xh(ab + (size_t)n1 * GRP, col, silu(acc[j][1]) * acc[j][3] * jw[job * MAXM + n1]);
    }
}
#ifdef QE_Q35
// Interleave four routed jobs in the grid so their weight tiles reach the SMs together.
__global__ void __launch_bounds__(128, 6) k_moe_gu_kf_single(
        const MoeJob* __restrict__ jobs, const int* __restrict__ njobs, const float* __restrict__ jw,
        const __half* __restrict__ x, __half* __restrict__ acth, const float* __restrict__ shared_tmp) {
    static_assert(H == 2048 && GRP == 128 && NGRP == 4 && TOPK == 8);
    const int r = blockIdx.x;
    if (r >= TOPK * NGRP * (2 * GRP / 16)) {
        const int g = r - TOPK * NGRP * (2 * GRP / 16), d = threadIdx.x, job = *njobs - NGRP + g;
        store_xh(acth + (size_t)job * MAXM * GRP, d, shared_tmp[g * GRP + d] * jw[job * MAXM]);
        return;
    }
    const int job = (r & 3) + (r / 64) * 4, tile = (r / 4) & 15;
    if (job >= *njobs - NGRP) return;
    const MoeJob jb = jobs[job];
    const int lane = threadIdx.x & 31, g = lane >> 2, warp = threadIdx.x >> 5;
    const int first = tile * 16 + warp * 4;
    const uint4* w = jb.gq + first * (H / 32) + lane;
    const uint4* b = reinterpret_cast<const uint4*>(x + (lane & 3) * 16 + warp * 512);
    uint4 weights[8];
    float scales[4][2];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint4& v = weights[i];
        asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(w + i * 32));
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        scales[i][0] = __half2float(jb.gs[(first + i) * 16 + g]) * kXhScale;
        scales[i][1] = __half2float(jb.gs[(first + i) * 16 + g + 8]) * kXhScale;
    }
    float a[4] = {};
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        const uint4 b0 = b[8 * c], b1 = b[8 * c + 1], v = weights[c];
        const uint32_t words[4] = {v.x, v.y, v.z, v.w};
        uint32_t h[2] = {};
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            uint32_t u[4];
            xh_dequant_kf(words[f], u);
            const uint4 input = f < 2 ? b0 : b1;
            xh_mma(h, u, f & 1 ? input.z : input.x, f & 1 ? input.w : input.y);
        }
        xh_flush(a, h, scales[c / 2][0], scales[c / 2][1]);
    }
    __shared__ float4 parts[4][32];
    parts[warp][lane] = make_float4(a[0], a[1], a[2], a[3]);
    __syncthreads();
    if (warp) return;
    const float4 v = parts[0][lane];
    float gate = v.x, up = v.z;
#pragma unroll
    for (int w2 = 1; w2 < 4; ++w2) {
        const float4 p = parts[w2][lane];
        gate += p.x; up += p.z;
    }
    const unsigned word = (lane & 3) ? 0u : __half_as_ushort(to_xh(silu(gate) * up * jw[job * MAXM]));
    const unsigned other = __shfl_xor_sync(0xffffffffu, word, 4);
    const int col = tile * 8 + g;
    if (!(lane & 3) && !(col & 1)) {
        auto* dst = reinterpret_cast<unsigned*>(acth + (size_t)job * MAXM * GRP + xh_pos(col));
        *dst = __byte_perm(word, other, 0x5410);
    }
}

// The shared gate can run while the router constructs the routed job list.
struct KfShared4 {
    const char* p[NGRP];
};
constexpr int kKfSharedTmpJob = (TOPK + 1) * NGRP;
static_assert(MAXJOB >= kKfSharedTmpJob + NGRP);

__global__ void __launch_bounds__(256) k_moe_gu_shared_pre(
        KfShared4 groups, const __half* __restrict__ x, float* __restrict__ tmp) {
    static_assert(H == 2048 && GRP == 128 && NGRP == 4);
    const char* p = groups.p[blockIdx.y];
    const auto* q = reinterpret_cast<const uint4*>(p);
    const auto* s = reinterpret_cast<const bf16*>(p + SH8_GQ);
    const int lane = threadIdx.x & 31, g = lane >> 2, warp = threadIdx.x >> 5;
    const int wi = warp & 3, z = warp >> 2, first = blockIdx.x * 16 + wi * 4;
    const uint4* w = q + first * 128 + lane;
    const uint4* b = reinterpret_cast<const uint4*>(x + (lane & 3) * 16 + wi * 512);
    uint4 weights[8], inputs[8];
    float scales[4][2];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int k = (i / 2 * 2 + z) * 2 + i % 2;
        weights[i] = __ldg(w + k * 32);
        inputs[i] = __ldg(b + (k / 2) * 8 + k % 2);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        scales[i][0] = __bfloat162float(s[(first + i) * 16 + g]) * (16.f * kXhScale);
        scales[i][1] = __bfloat162float(s[(first + i) * 16 + g + 8]) * (16.f * kXhScale);
    }
    __shared__ uint2 carry[4 * 8 * 32];
    __shared__ float4 red[4][32];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        uint32_t h[2] = {};
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            const uint4 v = weights[c * 2 + f / 2], a = inputs[c * 2 + f / 2];
            uint32_t u[4];
            xh_dequant_w8(f & 1 ? v.z : v.x, f & 1 ? v.w : v.y, u);
            xh_mma(h, u, f & 1 ? a.z : a.x, f & 1 ? a.w : a.y);
        }
        carry[(wi * 8 + c * 2 + z) * 32 + lane] = make_uint2(h[0], h[1]);
    }
    __syncthreads();
    if (!z) {
        float a[4] = {};
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const uint2 v = carry[(wi * 8 + c) * 32 + lane];
            uint32_t h[2] = {v.x, v.y};
            xh_flush(a, h, scales[c / 2][0], scales[c / 2][1]);
        }
        red[wi][lane] = make_float4(a[0], a[1], a[2], a[3]);
    }
    __syncthreads();
    if (warp || (lane & 3)) return;
    const float4 v = red[0][lane];
    float gate = v.x, up = v.z;
#pragma unroll
    for (int w2 = 1; w2 < 4; ++w2) {
        const float4 a = red[w2][lane];
        gate += a.x; up += a.z;
    }
    tmp[blockIdx.y * GRP + blockIdx.x * 8 + g] = silu(gate) * up;
}

#endif

// decode MoE down sums in exact fixed point ([qfn-boot-det] M1): every job's per-row term (h x sg, as xh_flush) is
// rounded once to a multiple of 2^-30 and added as an integer, so the sum of a row is independent of the job order and of
// how the jobs are split over warps (the job list is the union of all rows' experts); one conversion back at the end
constexpr float kDnFx = 1073741824.f, kDnFxInv = 1.f / 1073741824.f;
// nf: t x 0 summed = 0 while every term is finite, NaN after an inf / NaN term (the integer sums would hide it as a
// finite value): the kernels poison their outputs with it, so the non-finite guards still see a fault
__device__ __forceinline__ void xh_flush_fx(long long acc[4], uint32_t h[2], float sg, float sg8, float& nf) {
    const float2 lo = __half22float2(*reinterpret_cast<__half2*>(&h[0]));
    const float2 hi = __half22float2(*reinterpret_cast<__half2*>(&h[1]));
    const float t0 = lo.x * sg, t1 = lo.y * sg, t2 = hi.x * sg8, t3 = hi.y * sg8;
    acc[0] += __float2ll_rn(t0 * kDnFx);
    acc[1] += __float2ll_rn(t1 * kDnFx);
    acc[2] += __float2ll_rn(t2 * kDnFx);
    acc[3] += __float2ll_rn(t3 * kDnFx);
    nf += ((t0 * 0.f + t1 * 0.f) + (t2 * 0.f + t3 * 0.f));
    h[0] = h[1] = 0u;
}
template <bool FX, typename A>
__device__ __forceinline__ void dn_flush(A acc[4], uint32_t h[2], float sg, float sg8, float& nf) {
    if constexpr (FX) xh_flush_fx(acc, h, sg, sg8, nf);
    else xh_flush(acc, h, sg, sg8);
}
__device__ __forceinline__ float dn_out(float v) { return v; }
__device__ __forceinline__ float dn_out(long long v) { return __ll2float_rn(v) * kDnFxInv; }
// down of all jobs as ONE GEMV: N = 2560, K = 128 x njobs (job j's K slice = its 128 activations, already weighted).
// One block per 16-row tile, 8 warps split the jobs; partial sums -> part[t][2560] directly.
// debug FLASH_MOE_DN_1W=1: warp 0 sums every job in list order (a row's sum independent of the other rows' jobs)
__device__ int g_moe_dn_1w = 0;
// FX ([qfn-boot-det] M1, FLASH_ATTN_CHUNK=1 = full batch invariance): exact fixed-point sums (xh_flush_fx); FX = false:
// float sums, the default (a row's sum then depends on how the job list falls on the 8 warps)
// PUSH ([q35-fzar], NT = 1; no launch since FLASH_FZAR was removed 2026-12-16, kept so the default instances keep their SASS): the finished tile also goes to the peers' fused all-reduce words (fz_push_tile)
// [q35-kf] k_moe_dn WF 1 / 5: routed jobs and the INT8 shared-expert records (the list's tail) in two loops (QE_DN_SPLIT=0 at
// build time: the mixed per-job loop)
#ifndef QE_DN_SPLIT
#define QE_DN_SPLIT 1
#endif
constexpr bool kDnSplit = QE_DN_SPLIT != 0;
template <int NT, bool FX = false, bool PUSH = false, int WF = 0>
__global__ void __launch_bounds__(256, NT == 1 ? 2 : 0) k_moe_dn(const MoeJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                const __half* __restrict__ acth, float* __restrict__ part, int m,
                                                const FzAr fz = FzAr()) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarps = 8;
    const int g = lane >> 2, t4 = lane & 3;
    const int nj = *njobs;
    // the 8 warps split the job list evenly; the sums are exact fixed point (xh_flush_fx), so a row's result does not
    // depend on how the list (the union of every row's experts) falls on the warps ([qfn-boot-det] M1)
    const int nwj = g_moe_dn_1w ? 1 : nwarps;
    const int jb0 = warp < nwj ? warp * nj / nwj : 0, jb1 = warp < nwj ? (warp + 1) * nj / nwj : 0;
    using Acc = typename std::conditional<FX, long long, float>::type;
    float nf = 0.f;  // FX: non-finite flag (xh_flush_fx)
    __shared__ float nfb;
    if (FX && threadIdx.x == 0) nfb = 0.f;
    QE_NF4_TABLE_NOSYNC;
    if (FX || WF == 2 || WF == 3) __syncthreads();
    Acc acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0;
    if constexpr (kDnSplit && wf_has_rec(WF) && WF != 4) {  // (INT6 keeps the mixed loop below: its routed words need the high-bit plane)
    // [q35-kf] the INT8 shared-expert records are the tail of the job list (every job builder emits the shared expert's
    // groups last; FLASH_JOBCHK=1 checks it per launch, k_jobtail in engine.cu): the warp's routed jobs run a pipeline without the per-job format branch (no record registers), then
    // its records; same jobs in the same order with the same arithmetic as the mixed loop below (bit-identical)
    int rs = jb1;
    while (rs > jb0 && job_s8<WF>(jobs[rs - 1].gq)) rs--;
    uint4 nw0 = make_uint4(0, 0, 0, 0), nw1 = nw0;
    float ns0 = 0.f, ns8 = 0.f;
    if (jb0 < rs) {
        const MoeJob jb = jobs[jb0];
        const uint4* qp = jb.dq + (size_t)r * 2 * 32 + lane;
        nw0 = __ldg(qp); nw1 = __ldg(qp + 32);
        ns0 = __half2float(jb.ds[r * 16 + g]) * kXhScale; ns8 = __half2float(jb.ds[r * 16 + g + 8]) * kXhScale;
    }
    for (int jj = jb0; jj < rs; jj++) {
        const uint4 w0 = nw0, w1 = nw1;
        const float sg = ns0, sg8 = ns8;
        if (jj + 1 < rs) {
            const MoeJob jn = jobs[jj + 1];
            const uint4* qn = jn.dq + (size_t)r * 2 * 32 + lane;
            nw0 = __ldg(qn); nw1 = __ldg(qn + 32);
            ns0 = __half2float(jn.ds[r * 16 + g]) * kXhScale; ns8 = __half2float(jn.ds[r * 16 + g + 8]) * kXhScale;
        }
#pragma unroll
        for (int c = 0; c < 2; c++) {
            const uint4 wc = c ? w1 : w0;
            uint32_t hacc[NT][2];
            uint4 b0[NT], b1[NT];
#pragma unroll
            for (int j = 0; j < NT; j++) {
                const int tok = 8 * j + g < m ? 8 * j + g : 0;
                const uint4* xr = reinterpret_cast<const uint4*>(acth + ((size_t)jj * MAXM + tok) * GRP + t4 * 16);
                hacc[j][0] = hacc[j][1] = 0u;
                b0[j] = xr[c * 8];
                b1[j] = xr[c * 8 + 1];
            }
            const uint32_t words[4] = {wc.x, wc.y, wc.z, wc.w};
#pragma unroll
            for (int q = 0; q < 4; q++) {
                uint32_t a[4];
                xh_dequant_w<WF>(words[q], a, nf4t, q);
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    const uint4& bb = (q >> 1) ? b1[j] : b0[j];
                    xh_mma(hacc[j], a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                }
            }
#pragma unroll
            for (int j = 0; j < NT; j++) dn_flush<FX>(acc[j], hacc[j], sg, sg8, nf);
        }
    }
    for (int jj = rs; jj < jb1; jj++) {  // records (<= NGRP per list)
        const MoeJob jr = jobs[jj];
        const uint4* q8n = jr.dq + (size_t)r * 4 * 32 + lane;
        const uint4 cw[4] = {__ldg(q8n), __ldg(q8n + 32), __ldg(q8n + 64), __ldg(q8n + 96)};
        const bf16* s8n = reinterpret_cast<const bf16*>(jr.ds);
        const float tg = __bfloat162float(s8n[r * 16 + g]) * (16.f * kXhScale), tg8 = __bfloat162float(s8n[r * 16 + g + 8]) * (16.f * kXhScale);
#pragma unroll
        for (int c = 0; c < 2; c++) {
            const uint4 wa = cw[2 * c], wb = cw[2 * c + 1];
            uint32_t hacc[NT][2];
            uint4 b0[NT], b1[NT];
#pragma unroll
            for (int j = 0; j < NT; j++) {
                const int tok = 8 * j + g < m ? 8 * j + g : 0;
                const uint4* xr = reinterpret_cast<const uint4*>(acth + ((size_t)jj * MAXM + tok) * GRP + t4 * 16);
                hacc[j][0] = hacc[j][1] = 0u;
                b0[j] = xr[c * 8];
                b1[j] = xr[c * 8 + 1];
            }
            const uint32_t w8[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
            for (int q = 0; q < 4; q++) {
                uint32_t a[4];
                xh_dequant_w8(w8[2 * q], w8[2 * q + 1], a);
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    const uint4& bb = (q >> 1) ? b1[j] : b0[j];
                    xh_mma(hacc[j], a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                }
            }
#pragma unroll
            for (int j = 0; j < NT; j++) dn_flush<FX>(acc[j], hacc[j], tg, tg8, nf);
        }
    }
    } else {
    // software pipeline over the jobs: the next job's weights / scales are loaded while this one computes
    uint4 nw0 = make_uint4(0, 0, 0, 0), nw1 = nw0;
    float ns0 = 0.f, ns8 = 0.f;
    bool nq8 = false;  // [q35-nf4] the next job is an INT8 shared-expert record (WF 1): nw0, nw1, nx2, nx3 its 4 uint4
    uint4 nx2 = nw0, nx3 = nw0;
    uint2 nh0 = make_uint2(0u, 0u), nh1 = nh0;  // [q35-int6] WF 4: the high-bit words of nw0 / nw1
    if (jb0 < jb1) {
        const MoeJob jb = jobs[jb0];
        nq8 = job_s8<WF>(jb.gq);
        if (nq8) {
            const uint4* q8n = jb.dq + (size_t)r * 4 * 32 + lane;
            nw0 = __ldg(q8n); nw1 = __ldg(q8n + 32); nx2 = __ldg(q8n + 64); nx3 = __ldg(q8n + 96);
            const bf16* s8n = reinterpret_cast<const bf16*>(jb.ds);
            ns0 = __bfloat162float(s8n[r * 16 + g]) * (16.f * kXhScale); ns8 = __bfloat162float(s8n[r * 16 + g + 8]) * (16.f * kXhScale);
        } else {
        const uint4* qp = jb.dq + (size_t)r * 2 * 32 + lane;
        nw0 = __ldg(qp); nw1 = __ldg(qp + 32);
        if constexpr (WF == 4) {
            const uint2* hp = reinterpret_cast<const uint2*>(reinterpret_cast<const char*>(jb.dq) + I6_DH_OFF) + (size_t)r * 2 * 32 + lane;
            nh0 = __ldg(hp); nh1 = __ldg(hp + 32);
        }
        ns0 = __half2float(jb.ds[r * 16 + g]) * (kXhScale * wf_scale<WF>()); ns8 = __half2float(jb.ds[r * 16 + g + 8]) * (kXhScale * wf_scale<WF>());
        }
    }
    for (int jj = jb0; jj < jb1; jj++) {
        const uint4 w0 = nw0, w1 = nw1, x2 = nx2, x3 = nx3;
        const uint2 h0 = nh0, h1 = nh1;
        const float sg = ns0, sg8 = ns8;
        const bool q8 = nq8;
        if (jj + 1 < jb1) {
            const MoeJob jn = jobs[jj + 1];
            const uint4* qn = jn.dq + (size_t)r * 2 * 32 + lane;
            nq8 = job_s8<WF>(jn.gq);
            if (nq8) {  // [q35-nf4] INT8 record: its W8 down tile (4 uint4 per lane), bf16 scales x 16
                const uint4* q8n = jn.dq + (size_t)r * 4 * 32 + lane;
                nw0 = __ldg(q8n); nw1 = __ldg(q8n + 32); nx2 = __ldg(q8n + 64); nx3 = __ldg(q8n + 96);
                const bf16* s8n = reinterpret_cast<const bf16*>(jn.ds);
                ns0 = __bfloat162float(s8n[r * 16 + g]) * (16.f * kXhScale); ns8 = __bfloat162float(s8n[r * 16 + g + 8]) * (16.f * kXhScale);
            } else {
            nw0 = __ldg(qn); nw1 = __ldg(qn + 32);
            if constexpr (WF == 4) {
                const uint2* hn = reinterpret_cast<const uint2*>(reinterpret_cast<const char*>(jn.dq) + I6_DH_OFF) + (size_t)r * 2 * 32 + lane;
                nh0 = __ldg(hn); nh1 = __ldg(hn + 32);
            }
            ns0 = __half2float(jn.ds[r * 16 + g]) * (kXhScale * wf_scale<WF>()); ns8 = __half2float(jn.ds[r * 16 + g + 8]) * (kXhScale * wf_scale<WF>());
            }
        }
        if (q8) {  // [q35-nf4] INT8 shared-expert record (weights / scales prefetched as above)
            const float tg = sg, tg8 = sg8;
            const uint4 cw[4] = {w0, w1, x2, x3};
#pragma unroll
            for (int c = 0; c < 2; c++) {
                const uint4 wa = cw[2 * c], wb = cw[2 * c + 1];
                uint32_t hacc[NT][2];
                uint4 b0[NT], b1[NT];
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    const int tok = 8 * j + g < m ? 8 * j + g : 0;
                    const uint4* xr = reinterpret_cast<const uint4*>(acth + ((size_t)jj * MAXM + tok) * GRP + t4 * 16);
                    hacc[j][0] = hacc[j][1] = 0u;
                    b0[j] = xr[c * 8];
                    b1[j] = xr[c * 8 + 1];
                }
                const uint32_t w8[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    uint32_t a[4];
                    xh_dequant_w8(w8[2 * q], w8[2 * q + 1], a);
#pragma unroll
                    for (int j = 0; j < NT; j++) {
                        const uint4& bb = (q >> 1) ? b1[j] : b0[j];
                        xh_mma(hacc[j], a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                    }
                }
#pragma unroll
                for (int j = 0; j < NT; j++) dn_flush<FX>(acc[j], hacc[j], tg, tg8, nf);
            }
            continue;
        }
#pragma unroll
        for (int c = 0; c < 2; c++) {
            const uint4 wc = c ? w1 : w0;
            const uint2 hc = c ? h1 : h0;
            uint32_t hacc[NT][2];
            uint4 b0[NT], b1[NT];
#pragma unroll
            for (int j = 0; j < NT; j++) {
                const int tok = 8 * j + g < m ? 8 * j + g : 0;
                const uint4* xr = reinterpret_cast<const uint4*>(acth + ((size_t)jj * MAXM + tok) * GRP + t4 * 16);
                hacc[j][0] = hacc[j][1] = 0u;
                b0[j] = xr[c * 8];
                b1[j] = xr[c * 8 + 1];
            }
            const uint32_t words[4] = {wc.x, wc.y, wc.z, wc.w};
#pragma unroll
            for (int q = 0; q < 4; q++) {
                uint32_t a[4];
                xh_dequant_wh<WF>(words[q], hc, a, nf4t, q);
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    const uint4& bb = (q >> 1) ? b1[j] : b0[j];
                    xh_mma(hacc[j], a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                }
            }
#pragma unroll
            for (int j = 0; j < NT; j++) dn_flush<FX>(acc[j], hacc[j], sg, sg8, nf);
        }
    }
    }
    __shared__ Acc red[8][NT][32][4];
    if (FX && nf != 0.f) nfb = nf;  // (any thread: NaN)
#pragma unroll
    for (int j = 0; j < NT; j++)
#pragma unroll
        for (int i = 0; i < 4; i++) red[warp][j][lane][i] = acc[j][i];
    __syncthreads();
    if (warp != 0) {
        if constexpr (PUSH && NT == 1) { if (fz.tail) fz_tail(fz, m); else if (fz.sig) fz_signal(fz); }  // [q35-arl] / [q35-ear]
        return;
    }
    const int row0 = r * 16;
#pragma unroll
    for (int j = 0; j < NT; j++) {
        for (int w2 = 1; w2 < nwarps; w2++)
#pragma unroll
            for (int i = 0; i < 4; i++) acc[j][i] += red[w2][j][lane][i];
        const int n0 = 8 * j + 2 * t4, n1 = n0 + 1;
        const float pz = FX ? nfb : 0.f;  // NaN after a non-finite term in this block, else 0
        if (n0 < m) { part[(size_t)n0 * H + row0 + g] = dn_out(acc[j][0]) + pz; part[(size_t)n0 * H + row0 + g + 8] = dn_out(acc[j][2]) + pz; }
        if (n1 < m) { part[(size_t)n1 * H + row0 + g] = dn_out(acc[j][1]) + pz; part[(size_t)n1 * H + row0 + g + 8] = dn_out(acc[j][3]) + pz; }
        if constexpr (PUSH && NT == 1)
            if (!fz.tail && !fz.sig) fz_push_tile(fz, r, m, dn_out(acc[j][0]) + pz, dn_out(acc[j][1]) + pz, dn_out(acc[j][2]) + pz, dn_out(acc[j][3]) + pz);
    }
    if constexpr (PUSH && NT == 1) { if (fz.tail) fz_tail(fz, m); else if (fz.sig) fz_signal(fz); }  // [q35-arl] / [q35-ear]
}

#ifdef QE_Q35
// The KF small-row path uses the same two MMA flushes and warp reduction as k_moe_dn.
template<bool Shared>
struct KfDownFrag {
    uint4 w[Shared ? 4 : 2], x[4];
    float s0, s8;

    __device__ __forceinline__ void load(const uint4* dq, const __half* row, int r, int lane) {
        const int g = lane >> 2;
        const uint4* q = dq + r * (Shared ? 128 : 64) + lane;
#pragma unroll
        for (int i = 0; i < (Shared ? 4 : 2); ++i) {
            w[i] = __ldg(q + i * 32);
        }
        if constexpr (Shared) {
            const bf16* s = reinterpret_cast<const bf16*>(dq + SH8_DQ / 16) + r * 16 + g;
            s0 = __bfloat162float(s[0]) * (16.f * kXhScale);
            s8 = __bfloat162float(s[8]) * (16.f * kXhScale);
        } else {
            const __half* s = reinterpret_cast<const __half*>(dq + GD_Q / 16) + r * 16 + g;
            s0 = __half2float(s[0]) * kXhScale;
            s8 = __half2float(s[8]) * kXhScale;
        }
        const uint4* a = reinterpret_cast<const uint4*>(row + (lane & 3) * 16);
        x[0] = a[0]; x[1] = a[1]; x[2] = a[8]; x[3] = a[9];
    }

    __device__ __forceinline__ void accumulate(float sum[4]) const {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            uint32_t h[2] = {};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t a[4];
                if constexpr (Shared) {
                    const uint4 p = w[2 * c + i / 2];
                    xh_dequant_w8(i % 2 ? p.z : p.x, i % 2 ? p.w : p.y, a);
                } else {
                    const uint4 p = w[c];
                    const uint32_t q[4] = {p.x, p.y, p.z, p.w};
                    xh_dequant_kf(q[i], a);
                }
                const uint4 b = x[2 * c + i / 2];
                xh_mma(h, a, i % 2 ? b.z : b.x, i % 2 ? b.w : b.y);
            }
            xh_flush(sum, h, s0, s8);
        }
    }
};

template<int Depth, bool Shared>
__device__ __forceinline__ void kf_down_span(const MoeJob* jobs, const __half* act, int begin, int end,
                                            int r, int lane, float sum[4]) {
    for (int j = begin; j < end; j += Depth) {
        KfDownFrag<Shared> f[Depth];
#pragma unroll
        for (int i = 0; i < Depth; ++i)
            if (j + i < end) f[i].load(jobs[j + i].dq, act + (size_t)(j + i) * MAXM * GRP, r, lane);
#pragma unroll
        for (int i = 0; i < Depth; ++i)
            if (j + i < end) f[i].accumulate(sum);
    }
}

// A full, single-rank route has 8 * 4 KF jobs followed by 4 shared INT8 jobs.
__global__ void __launch_bounds__(256, 3) k_moe_dn_kf_sm86(
        const MoeJob* __restrict__ jobs, const int* __restrict__ count,
        const __half* __restrict__ act, float* __restrict__ out) { QE_IDLE_PROBE_SITE;
    static_assert(H == 2048 && GRP == 128 && NGRP == 4 && TOPK == 8);
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2;
    float sum[4] = {};
    const int n = *count;
    if (n == 36) {
        const int begin = warp * 36 / 8;
        const int end = warp == 7 ? 32 : (warp + 1) * 36 / 8;
        kf_down_span<2, false>(jobs, act, begin, end, r, lane, sum);
        if (warp == 7) kf_down_span<1, true>(jobs, act, 32, 36, r, lane, sum);
    } else {
        // The router coalesces repeated picks. Keep the ordinary warp boundaries on a short list.
        const int begin = warp * n / 8, end = (warp + 1) * n / 8;
        const int split = min(end, max(begin, n - NGRP));
        kf_down_span<2, false>(jobs, act, begin, split, r, lane, sum);
        kf_down_span<1, true>(jobs, act, split, end, r, lane, sum);
    }
    __shared__ float2 part[8][8];
    if (!(lane & 3)) part[warp][g] = make_float2(sum[0], sum[2]);
    __syncthreads();
    if (warp || (lane & 3)) return;
#pragma unroll
    for (int w = 1; w < 8; ++w) {
        const float2 v = part[w][g];
        sum[0] += v.x; sum[2] += v.y;
    }
    out[r * 16 + g] = sum[0] + 0.f;
    out[r * 16 + g + 8] = sum[2] + 0.f;
}
#endif

#ifdef QE_Q35
__device__ __forceinline__ int ld_nc_opaque(const int* p) {  // [q35-gug-spill] a load the compiler cannot hoist or CSE
    int v;
    asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
#endif
// Grouped MoE for batched steps (m > 8): a job computes only the rows that picked its expert (jrow[job] = {count,
// rows...}), in 8-row tiles (up to 4, the tiles past the count skipped), instead of all m rows with zero weights.
// acth[job][slot][128] holds the job's rows compacted (slot = index in its row list). Per row the arithmetic is the
// same as k_moe_gu / k_moe_dn (same k order, same per-chunk fp16 sums and fp32 flushes, jobs in list order; a skipped
// job added +0 there), so with FLASH_MOE_DN_1W=1 a row's result does not depend on the other rows.
// NT: the 8-row tiles a job can have at the step's row count ([q4-gug-nt2]: 9 to 16 rows take 2, 17 to 24 take 3: fewer sums
// held in registers, more blocks per SM; the tiles, the order and every sum are the same)
template <int WF = 0, int NT = 4>
__global__ void __launch_bounds__(128) k_moe_gu_g(const MoeJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                  const int* __restrict__ jrow, const float* __restrict__ jw,
                                                  const __half* __restrict__ x, __half* __restrict__ acth) { QE_IDLE_PROBE_SITE;
    QE_NF4_TABLE;
#ifdef QE_Q35
    // [q35-gug-spill] the job count re-read per loop test (opaque load, not hoisted): held across the job body it was
    // the kernel's one spilled register (H 2048: 96 regs, 8 B stack); QFN (H 2560) does not spill and keeps the held form
    for (int job = blockIdx.y; job < ld_nc_opaque(njobs); job += gridDim.y) {  // grid y below the job bound: blocks loop
#else
    const int nj = *njobs;
    for (int job = blockIdx.y; job < nj; job += gridDim.y) {  // grid y below the job bound: blocks loop
#endif
    const MoeJob jb = jobs[job];
    const int* rl = jrow + job * (MAXM + 1);
    const int cnt = rl[0], nt = (cnt + 7) >> 3;
    const int r = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarps = 4;
    const int g = lane >> 2, t4 = lane & 3;
    constexpr int groups = H >> 7, chunks = H >> 6;
    const int gb = warp * groups / nwarps;
    const uint4* qp = jb.gq + (size_t)r * chunks * 32 + lane;
    const __half* sp = jb.gs + (size_t)r * groups * 16;
    const uint4* xr[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) {
        const int sl = 8 * j + g;
        const int tok = sl < cnt ? rl[1 + sl] : rl[1];
        xr[j] = reinterpret_cast<const uint4*>(x + (size_t)tok * H + t4 * 16);
    }
    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    if (job_s8<WF>(jb.gq)) {  // [q35-nf4] INT8 shared-expert record (as k_moe_gu)
        const uint4* q8 = job_untag(jb.gq) + (size_t)r * (H / 32) * 32 + lane;
        const bf16* s8 = reinterpret_cast<const bf16*>(jb.gs) + (size_t)r * groups * 16;
        const int ge = (warp + 1) * groups / nwarps;
        // the next group's 4 uint4 + scales in flight while this one computes (a dependent load per chunk made the
        // shared-expert blocks the kernel's tail)
        uint4 nw[4];
        bf16 ns0 = bf16(0.f), ns8 = bf16(0.f);
        if (gb < ge) {
#pragma unroll
            for (int i = 0; i < 4; i++) nw[i] = __ldg(q8 + (size_t)(4 * gb + i) * 32);
            ns0 = s8[gb * 16 + g]; ns8 = s8[gb * 16 + g + 8];
        }
#pragma unroll 1
        for (int gi = gb; gi < ge; gi++) {
            const uint4 cw[4] = {nw[0], nw[1], nw[2], nw[3]};
            const float sg = __bfloat162float(ns0) * (16.f * kXhScale);
            const float sg8 = __bfloat162float(ns8) * (16.f * kXhScale);
            if (gi + 1 < ge) {
#pragma unroll
                for (int i = 0; i < 4; i++) nw[i] = __ldg(q8 + (size_t)(4 * (gi + 1) + i) * 32);
                ns0 = s8[(gi + 1) * 16 + g]; ns8 = s8[(gi + 1) * 16 + g + 8];
            }
#pragma unroll
            for (int c = 0; c < 2; c++) {
                const int ch = 2 * gi + c;
                const uint4 wa = cw[2 * c], wb = cw[2 * c + 1];
                uint32_t hacc[NT][2];
                uint4 b0[NT], b1[NT];
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    hacc[j][0] = hacc[j][1] = 0u;
                    if (j < nt) { b0[j] = xr[j][(size_t)ch * 8]; b1[j] = xr[j][(size_t)ch * 8 + 1]; }
                }
                const uint32_t w8[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    uint32_t a[4];
                    xh_dequant_w8(w8[2 * q], w8[2 * q + 1], a);
#pragma unroll
                    for (int j = 0; j < NT; j++)
                        if (j < nt) {
                            const uint4& bb = (q >> 1) ? b1[j] : b0[j];
                            xh_mma(hacc[j], a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                        }
                }
#pragma unroll
                for (int j = 0; j < NT; j++) if (j < nt) xh_flush(acc[j], hacc[j], sg, sg8);
            }
        }
    } else {
    constexpr int GW = groups / 4;
    uint4 wv[GW][2];
    uint2 hv[GW][2];  // [q35-int6] WF 4: the high-bit words of wv (same index in the group's gate_up high plane)
    float sgv[GW][2];
#pragma unroll
    for (int a2 = 0; a2 < GW; a2++) {
        const int gi = gb + a2;
        wv[a2][0] = __ldg(qp + (size_t)(2 * gi) * 32);
        wv[a2][1] = __ldg(qp + (size_t)(2 * gi + 1) * 32);
        if constexpr (WF == 4) {
            const uint2* hp = reinterpret_cast<const uint2*>(reinterpret_cast<const char*>(jb.gq) + I6_GH_OFF) + (size_t)r * chunks * 32 + lane;
            hv[a2][0] = __ldg(hp + (size_t)(2 * gi) * 32);
            hv[a2][1] = __ldg(hp + (size_t)(2 * gi + 1) * 32);
        } else {
            hv[a2][0] = hv[a2][1] = make_uint2(0u, 0u);
        }
        sgv[a2][0] = __half2float(sp[gi * 16 + g]) * (kXhScale * wf_scale<WF>());
        sgv[a2][1] = __half2float(sp[gi * 16 + g + 8]) * (kXhScale * wf_scale<WF>());
    }
#pragma unroll
    for (int a2 = 0; a2 < GW; a2++) {
        const int gi = gb + a2;
        const float sg = sgv[a2][0], sg8 = sgv[a2][1];
        const uint4 w0 = wv[a2][0], w1 = wv[a2][1];
#pragma unroll
        for (int c = 0; c < 2; c++) {
            const int ch = 2 * gi + c;
            const uint4 wc = c ? w1 : w0;
            const uint2 hc = c ? hv[a2][1] : hv[a2][0];
            uint32_t hacc[NT][2];
            uint4 b0[NT], b1[NT];
#pragma unroll
            for (int j = 0; j < NT; j++) {
                hacc[j][0] = hacc[j][1] = 0u;
                if (j < nt) { b0[j] = xr[j][(size_t)ch * 8]; b1[j] = xr[j][(size_t)ch * 8 + 1]; }
            }
            const uint32_t words[4] = {wc.x, wc.y, wc.z, wc.w};
#pragma unroll
            for (int q = 0; q < 4; q++) {
                uint32_t a[4];
                xh_dequant_wh<WF>(words[q], hc, a, nf4t, q);
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    if (j < nt) {
                        const uint4& bb = (q >> 1) ? b1[j] : b0[j];
                        xh_mma(hacc[j], a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < NT; j++) if (j < nt) xh_flush(acc[j], hacc[j], sg, sg8);
        }
    }
    }
    __shared__ float red[4][NT][32][4];
#pragma unroll
    for (int j = 0; j < NT; j++)
        if (j < nt)
#pragma unroll
            for (int i = 0; i < 4; i++) red[warp][j][lane][i] = acc[j][i];
    __syncthreads();
    if (warp == 0) {
    __half* ab = acth + (size_t)job * MAXM * GRP;
    const int col = r * 8 + g;
#pragma unroll
    for (int j = 0; j < NT; j++) {
        if (j >= nt) break;
        for (int w2 = 1; w2 < nwarps; w2++)
#pragma unroll
            for (int i = 0; i < 4; i++) acc[j][i] += red[w2][j][lane][i];
        const int n0 = 8 * j + 2 * t4, n1 = n0 + 1;
        if (n0 < cnt) store_xh(ab + (size_t)n0 * GRP, col, silu(acc[j][0]) * acc[j][2] * jw[job * MAXM + n0]);
        if (n1 < cnt) store_xh(ab + (size_t)n1 * GRP, col, silu(acc[j][1]) * acc[j][3] * jw[job * MAXM + n1]);
    }
    }
    __syncthreads();
    }
}
// down: one block per 16 output rows, 8 warps split the job list (as k_moe_dn); each job's tiles cover only its rows,
// the fp32 sums live in shared memory per (warp, batch row) and are added over the warps in order at the end
template <bool FX = false, int WF = 0>  // FX: exact fixed-point sums (as k_moe_dn)
__global__ void __launch_bounds__(256) k_moe_dn_g(const MoeJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                  const int* __restrict__ jrow, const __half* __restrict__ acth,
                                                  float* __restrict__ part, int m) { QE_IDLE_PROBE_SITE;
    using Acc = typename std::conditional<FX, long long, float>::type;
    __shared__ Acc sacc[8][DECM][16];
    __shared__ float nfb;  // FX: NaN after a non-finite term (xh_flush_fx), else 0
    float nf = 0.f;
    if (threadIdx.x == 0) nfb = 0.f;
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarps = 8;
    const int g = lane >> 2, t4 = lane & 3;
    for (int i = threadIdx.x; i < 8 * DECM * 16; i += 256) (&sacc[0][0][0])[i] = 0;
    QE_NF4_TABLE_NOSYNC;
    __syncthreads();
    const int nj = *njobs;
    // the 8 warps split the job list evenly; the sums are exact fixed point (xh_flush_fx), so a row's result does not
    // depend on how the list (the union of every row's experts) falls on the warps ([qfn-boot-det] M1)
    const int nwj = g_moe_dn_1w ? 1 : nwarps;
    const int jb0 = warp < nwj ? warp * nj / nwj : 0, jb1 = warp < nwj ? (warp + 1) * nj / nwj : 0;
    Acc (*sa)[16] = sacc[warp];
    // software pipeline: the next job's weights, scales, row count, first-tile rows and activations are loaded while
    // this one computes (the activation slot g is read even past the count: those MMA columns are discarded)
    struct Pre { uint4 w0, w1, w2, w3, b[4]; uint2 h0, h1; float s0, s8; int cnt, r0, r1; bool q8; };  // h0 / h1: [q35-int6] WF 4
    auto load = [&](int jj, Pre& p) {
        const MoeJob jb = jobs[jj];
        p.q8 = job_s8<WF>(jb.gq);
        if (p.q8) {  // [q35-nf4] INT8 shared-expert record: W8 down tile r (4 uint4 per lane), bf16 scales x 16
            const uint4* q8p = jb.dq + (size_t)r * 4 * 32 + lane;
            p.w0 = __ldg(q8p); p.w1 = __ldg(q8p + 32); p.w2 = __ldg(q8p + 64); p.w3 = __ldg(q8p + 96);
            const bf16* s8p = reinterpret_cast<const bf16*>(jb.ds);
            p.s0 = __bfloat162float(s8p[r * 16 + g]) * (16.f * kXhScale); p.s8 = __bfloat162float(s8p[r * 16 + g + 8]) * (16.f * kXhScale);
        } else {
        const uint4* qp = jb.dq + (size_t)r * 2 * 32 + lane;
        p.w0 = __ldg(qp); p.w1 = __ldg(qp + 32);
        if constexpr (WF == 4) {
            const uint2* hp = reinterpret_cast<const uint2*>(reinterpret_cast<const char*>(jb.dq) + I6_DH_OFF) + (size_t)r * 2 * 32 + lane;
            p.h0 = __ldg(hp); p.h1 = __ldg(hp + 32);
        } else {
            p.h0 = p.h1 = make_uint2(0u, 0u);
        }
        p.s0 = __half2float(jb.ds[r * 16 + g]) * (kXhScale * wf_scale<WF>()); p.s8 = __half2float(jb.ds[r * 16 + g + 8]) * (kXhScale * wf_scale<WF>());
        }
        const int* rl = jrow + jj * (MAXM + 1);
        p.cnt = rl[0]; p.r0 = rl[1 + 2 * t4]; p.r1 = rl[2 + 2 * t4];
        const uint4* xr = reinterpret_cast<const uint4*>(acth + ((size_t)jj * MAXM + g) * GRP + t4 * 16);
        p.b[0] = xr[0]; p.b[1] = xr[1]; p.b[2] = xr[8]; p.b[3] = xr[9];
    };
    auto tile = [&](const Pre& pw, float sg, float sg8, const uint4* bb4, int cnt, int t0, int row0, int row1) {
        const uint4& w0 = pw.w0;
        const uint4& w1 = pw.w1;
        const int n0 = t0 + 2 * t4, n1 = n0 + 1;
        if (n0 >= cnt) row0 = -1;
        if (n1 >= cnt) row1 = -1;
        Acc acc[4];
        acc[0] = row0 >= 0 ? sa[row0][g] : 0;
        acc[2] = row0 >= 0 ? sa[row0][g + 8] : 0;
        acc[1] = row1 >= 0 ? sa[row1][g] : 0;
        acc[3] = row1 >= 0 ? sa[row1][g + 8] : 0;
#pragma unroll
        for (int c = 0; c < 2; c++) {
            const uint4 wc = c ? w1 : w0;
            uint32_t hacc[2] = {0u, 0u};
            const uint4 b0 = bb4[c * 2], b1 = bb4[c * 2 + 1];
            if (wf_has_rec(WF) && pw.q8) {
                const uint4 wa = c ? pw.w2 : pw.w0, wb = c ? pw.w3 : pw.w1;
                const uint32_t w8[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    uint32_t a[4];
                    xh_dequant_w8(w8[2 * q], w8[2 * q + 1], a);
                    const uint4& bb = (q >> 1) ? b1 : b0;
                    xh_mma(hacc, a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                }
            } else {
            const uint32_t words[4] = {wc.x, wc.y, wc.z, wc.w};
            const uint2 hc = c ? pw.h1 : pw.h0;
#pragma unroll
            for (int q = 0; q < 4; q++) {
                uint32_t a[4];
                xh_dequant_wh<WF>(words[q], hc, a, nf4t, q);
                const uint4& bb = (q >> 1) ? b1 : b0;
                xh_mma(hacc, a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
            }
            }
            dn_flush<FX>(acc, hacc, sg, sg8, nf);
        }
        if (row0 >= 0) { sa[row0][g] = acc[0]; sa[row0][g + 8] = acc[2]; }
        if (row1 >= 0) { sa[row1][g] = acc[1]; sa[row1][g + 8] = acc[3]; }
        __syncwarp();
    };
    Pre cur, nxt;
    if (jb0 < jb1) load(jb0, nxt);
    for (int jj = jb0; jj < jb1; jj++) {
        cur = nxt;
        if (jj + 1 < jb1) load(jj + 1, nxt);
        tile(cur, cur.s0, cur.s8, cur.b, cur.cnt, 0, cur.r0, cur.r1);
        for (int t0 = 8; t0 < cur.cnt; t0 += 8) {  // further tiles (shared expert, popular experts): direct loads
            const int* rl = jrow + jj * (MAXM + 1);
            const int sl = t0 + g < cur.cnt ? t0 + g : 0;
            const uint4* xr = reinterpret_cast<const uint4*>(acth + ((size_t)jj * MAXM + sl) * GRP + t4 * 16);
            uint4 bb4[4] = {xr[0], xr[1], xr[8], xr[9]};
            const int n0 = t0 + 2 * t4;
            tile(cur, cur.s0, cur.s8, bb4, cur.cnt, t0, n0 < cur.cnt ? rl[1 + n0] : -1, n0 + 1 < cur.cnt ? rl[2 + n0] : -1);
        }
    }
    if (FX && nf != 0.f) nfb = nf;
    __syncthreads();
    for (int i = threadIdx.x; i < m * 16; i += 256) {
        const int t = i >> 4, c = i & 15;
        Acc v = sacc[0][t][c];
        for (int w2 = 1; w2 < nwarps; w2++) v += sacc[w2][t][c];
        part[(size_t)t * H + r * 16 + c] = FX ? dn_out(v) + nfb : dn_out(v);
    }
}

