// Shared GEMV kernels (27B, Flash-Next / Qwen4): fp16-accumulate GEMV, W16, W8 kernels. Lines 295-1037 of gemv.cu before the shared-kernels split.
// Holds: gemv_w4h / w4hw, xh_pack, gemv_w16(h), repack kernels, w16_to_h, gemv_w8 / w8h / w8v / w8p.
// Piece of gemv.cu, included there inside the anonymous namespace; not a standalone file.
// ---------------------------------------------------------------- fp16-accumulate INT4 GEMV (XH input)
// One block per 16-row tile, nw warps split K exactly like gemv_w4_kernel; NT n8 tiles cover tokens
// [0, 8 NT). x comes in the XH layout (gemv_h16.cuh): per chunk a lane loads its 32 bytes of the token
// row directly (two 16-byte loads). Used for m <= 8 (NT = 1): <= 64 registers like the bf16 kernel, so the
// blocks per SM and the wave structure stay the same.
template <int NT>
__global__ void __launch_bounds__(256, 4) gemv_w4h_kernel(const uint4* __restrict__ q, const bf16* __restrict__ s, int K,
                const __half* __restrict__ xh, int ldx, float* __restrict__ y, int ldy, int m, bool glu,
                __half* __restrict__ yh, int ldyh, int pack = 1, int ntiles = 0) { QE_IDLE_PROBE_SITE;
    // pack > 1 ([q27-gemv-pack]): `pack` tiles per block, each warp one whole tile (the nw = 1 arithmetic, bit-identical):
    // more resident warps where 16 blocks / SM cap a one-warp-per-block grid
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = pack > 1 ? blockIdx.x * pack + warp : blockIdx.x;
    if (pack > 1 && r >= ntiles) return;  // (no block-wide sync on the pack > 1 path)
    const int nwarps = pack > 1 ? 1 : blockDim.x >> 5;
    const int wk = pack > 1 ? 0 : warp;
    const int g = lane >> 2, t = lane & 3;
    const int groups = K >> 7, chunks = K >> 6;
    const int gb = wk * groups / nwarps, ge = (wk + 1) * groups / nwarps;
    const uint4* qp = q + (size_t)r * chunks * 32 + lane;
    const bf16* sp = s + (size_t)r * groups * 16;
    const uint4* xr[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) {
        const int tok = 8 * j + g < m ? 8 * j + g : 0;   // padding rows read row 0 (results discarded)
        xr[j] = reinterpret_cast<const uint4*>(xh + (size_t)tok * ldx + t * 16);
    }
    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    // NT == 1 (DRAM-bound): the next group's weights and scales are in flight while the current group
    // is computed, as in gemv_w4_kernel. NT >= 2: loads per chunk (fewer registers -> more warps per SM,
    // which the activation re-reads need more than the prefetch)
    constexpr bool kPrefetch = true;
    uint4 w0, w1;
    bf16 s0 = __float2bfloat16(0.f), s8 = s0;
    if (kPrefetch && gb < ge) {
        w0 = ldg_stream(qp + (size_t)(2 * gb) * 32);
        w1 = ldg_stream(qp + (size_t)(2 * gb + 1) * 32);
        s0 = sp[gb * 16 + g];
        s8 = sp[gb * 16 + g + 8];
    }
    for (int gi = gb; gi < ge; gi++) {
        uint4 n0, n1;
        bf16 ns0, ns8;
        if (kPrefetch) {
            n0 = w0; n1 = w1; ns0 = s0; ns8 = s8;
            if (gi + 1 < ge) {
                n0 = ldg_stream(qp + (size_t)(2 * gi + 2) * 32);
                n1 = ldg_stream(qp + (size_t)(2 * gi + 3) * 32);
                ns0 = sp[(gi + 1) * 16 + g];
                ns8 = sp[(gi + 1) * 16 + g + 8];
            }
        } else {
            s0 = sp[gi * 16 + g];
            s8 = sp[gi * 16 + g + 8];
        }
        const float sg = xh_scale(s0), sg8 = xh_scale(s8);
        uint32_t h[NT][2];
#pragma unroll
        for (int nt = 0; nt < NT; nt++) h[nt][0] = h[nt][1] = 0u;
#pragma unroll
        for (int c = 0; c < 2; c++) {
            const int ch = 2 * gi + c;
            const uint4 wc = kPrefetch ? (c ? w1 : w0) : ldg_stream(qp + (size_t)ch * 32);
            const uint32_t words[4] = {wc.x, wc.y, wc.z, wc.w};
            uint4 b[NT][2];
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                b[nt][0] = xr[nt][(size_t)ch * 8];
                b[nt][1] = xr[nt][(size_t)ch * 8 + 1];
            }
#pragma unroll
            for (int j = 0; j < 4; j++) {
                uint32_t a[4];
                xh_dequant(words[j], a);
#pragma unroll
                for (int nt = 0; nt < NT; nt++) {
                    const uint4& bb = b[nt][j >> 1];
                    xh_mma(h[nt], a, (j & 1) ? bb.z : bb.x, (j & 1) ? bb.w : bb.y);
                }
            }
#pragma unroll
            for (int nt = 0; nt < NT; nt++) xh_flush(acc[nt], h[nt], sg, sg8);
        }
        if (kPrefetch) { w0 = n0; w1 = n1; s0 = ns0; s8 = ns8; }
    }
    reduce_store_nt<NT>(acc, nwarps, y, ldy, m, r * 16, glu, yh, ldyh);
}


// 9..32 rows: same math, no weight prefetch (per-chunk loads) - the activation re-reads (NT x 8 token
// rows per chunk) want warps more than loads in flight (measured: the prefetch structure above costs
// 85-136 registers at NT >= 2 and is 20-30% slower here).
// H16 caps the K slices at 5 for <= 512 tiles and wider matrices get <= 4 (pick_warps), so blocks have
// <= 160 threads and the reduction buffer is sized for 5 warps (10 KB at NT = 4 instead of 16 KB).
// Register budgets per NT: NT = 2 free (58), NT = 3 capped at 5 blocks/SM
// (72; dn_in's 352 tiles then run in one wave: 24 rows 38 -> 26 us), NT = 4 at 4 blocks/SM (96 instead of
// 80: down/qkv/dn_in at 27-32 rows -20%); NT = 3 uses the uncapped kernel (82) unless the cap saves a
// wave (see gemv_w4h).
constexpr int kW4hwMaxWarps = 5;
template <int NT>
__device__ __forceinline__ void w4hw_body(const uint4* __restrict__ q, const bf16* __restrict__ s, int K,
                                 const __half* __restrict__ xh, int ldx, float* __restrict__ y, int ldy,
                                 int m, bool glu, __half* __restrict__ yh, int ldyh) {
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int groups = K >> 7, chunks = K >> 6;
    const int gb = warp * groups / nwarps, ge = (warp + 1) * groups / nwarps;
    const uint4* qp = q + (size_t)r * chunks * 32 + lane;
    const bf16* sp = s + (size_t)r * groups * 16;
    const uint4* xr[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) {
        const int tok = 8 * j + g < m ? 8 * j + g : 0;
        xr[j] = reinterpret_cast<const uint4*>(xh + (size_t)tok * ldx + t * 16);
    }
    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    for (int gi = gb; gi < ge; gi++) {
        const float sg = xh_scale(sp[gi * 16 + g]), sg8 = xh_scale(sp[gi * 16 + g + 8]);
#pragma unroll
        for (int c = 0; c < 2; c++) {
            const int ch = 2 * gi + c;
            const uint4 w = ldg_stream(qp + (size_t)ch * 32);
            uint4 b[NT][2];
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                b[nt][0] = xr[nt][(size_t)ch * 8];
                b[nt][1] = xr[nt][(size_t)ch * 8 + 1];
            }
            const uint32_t words[4] = {w.x, w.y, w.z, w.w};
            uint32_t h[NT][2];
#pragma unroll
            for (int nt = 0; nt < NT; nt++) h[nt][0] = h[nt][1] = 0u;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                uint32_t a[4];
                xh_dequant(words[j], a);
#pragma unroll
                for (int nt = 0; nt < NT; nt++) {
                    const uint4& bb = b[nt][j >> 1];
                    xh_mma(h[nt], a, (j & 1) ? bb.z : bb.x, (j & 1) ? bb.w : bb.y);
                }
            }
#pragma unroll
            for (int nt = 0; nt < NT; nt++) xh_flush(acc[nt], h[nt], sg, sg8);
        }
    }
    reduce_store_nt<NT, kW4hwMaxWarps>(acc, nwarps, y, ldy, m, r * 16, glu, yh, ldyh);
}

// register budget per token-tile count (QE_W4HW_ATTR2/3/4 override, experiments only)
#if __has_include("w4hw_tune.h")
#include "w4hw_tune.h"
#endif
#ifndef QE_W4HW_ATTR2
#define QE_W4HW_ATTR2
#endif
#ifndef QE_W4HW_ATTR3
#define QE_W4HW_ATTR3 __launch_bounds__(kW4hwMaxWarps * 32, 5)
#endif
#ifndef QE_W4HW_ATTR4
#define QE_W4HW_ATTR4 __launch_bounds__(kW4hwMaxWarps * 32, 4)
#endif
#define QE_W4HW_KERNEL(NAME_, NT_, ATTR_)                                                                        \
    __global__ void ATTR_ gemv_w4hw##NAME_(const uint4* __restrict__ q, const bf16* __restrict__ s, int K,   \
                                         const __half* __restrict__ xh, int ldx, float* __restrict__ y,     \
                                         int ldy, int m, bool glu, __half* __restrict__ yh, int ldyh) { QE_IDLE_PROBE_SITE;      \
        w4hw_body<NT_>(q, s, K, xh, ldx, y, ldy, m, glu, yh, ldyh);                                          \
    }
QE_W4HW_KERNEL(2, 2, QE_W4HW_ATTR2)
QE_W4HW_KERNEL(3, 3, QE_W4HW_ATTR3)
QE_W4HW_KERNEL(4, 4, QE_W4HW_ATTR4)
QE_W4HW_KERNEL(3w, 3, )  // NT = 3 without the cap, for matrices with more tiles than 5 blocks/SM hold
#undef QE_W4HW_KERNEL

// XH packing of a bf16 activation matrix (fallback for inputs whose producer does not write XH)
__global__ void xh_pack_kernel(const bf16* __restrict__ x, int ldx, int K, int m, __half* __restrict__ xh,
                               int ldxh) { QE_IDLE_PROBE_SITE;
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)m * K) return;
    const int tok = i / K, k = i % K;
    store_xh(xh + (size_t)tok * ldxh, k, __bfloat162float(x[(size_t)tok * ldx + k]));
}

uint4* g_xpack[16] = {};
template <int NT>
__global__ void gemv_w16_kernel(const uint4* __restrict__ w, int K, const bf16* __restrict__ x,
                                int ldx, float* __restrict__ y, int ldy, int m, size_t ystride) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int steps = K >> 4;
    const int part = warp + blockIdx.y * nwarps, nparts = nwarps * gridDim.y;
    const int sb = part * steps / nparts, se = (part + 1) * steps / nparts;
    y += blockIdx.y * ystride;

    const uint4* wp = w + (size_t)r * steps * 32 + lane;
    bool act[NT];
    const bf16* xr[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) {
        act[j] = 8 * j + g < m;
        xr[j] = x + (size_t)(act[j] ? 8 * j + g : 0) * ldx + 2 * t;
    }

    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
#pragma unroll 4
    for (int st = sb; st < se; st++) {
        const uint4 v = ldg_stream(wp + (size_t)st * 32);
        const uint32_t a[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < NT; j++)
            mma_bf16(acc[j], a, load_x2(xr[j] + st * 16, act[j]), load_x2(xr[j] + st * 16 + 8, act[j]));
    }
    if (NT == 1) reduce_store(acc[0], nwarps, y, ldy, m, r * 16);
    else reduce_store_nt<NT>(acc, nwarps, y, ldy, m, r * 16, false);
}


__device__ __forceinline__ uint32_t src_nib(const int32_t* q, int K, int row, int k) {
    return ((uint32_t)q[(size_t)row * (K >> 3) + (k >> 3)] >> (4 * (k & 7))) & 15u;
}

__global__ void repack_w4_kernel(const int32_t* __restrict__ src, int N, int K,
                                 uint32_t* __restrict__ dst) { QE_IDLE_PROBE_SITE;
    const size_t idx = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    const size_t total = (size_t)N * K / 8;
    if (idx >= total) return;
    const int j = idx & 3, lane = (idx >> 2) & 31;
    const size_t chunk_id = idx >> 7;  // r * (K/64) + c
    const int chunks = K >> 6;
    const int r = chunk_id / chunks, c = chunk_id % chunks;
    const int g = lane >> 2, t = lane & 3;
    const int k0 = c * 64 + j * 16 + 2 * t;
    const int row = r * 16 + g;
    // nibble slot -> (row offset, k offset); see dequant_w4: slot j low half, slot j+4 high half
    const uint32_t a0 = src_nib(src, K, row, k0), a1 = src_nib(src, K, row, k0 + 1);
    const uint32_t a2 = src_nib(src, K, row + 8, k0), a3 = src_nib(src, K, row + 8, k0 + 1);
    const uint32_t a4 = src_nib(src, K, row, k0 + 8), a5 = src_nib(src, K, row, k0 + 9);
    const uint32_t a6 = src_nib(src, K, row + 8, k0 + 8), a7 = src_nib(src, K, row + 8, k0 + 9);
    dst[idx] = a0 | (a2 << 4) | (a4 << 8) | (a6 << 12) | (a1 << 16) | (a3 << 20) | (a5 << 24) |
               (a7 << 28);
}

__global__ void repack_scales_kernel(const bf16* __restrict__ src, int N, int K,
                                     bf16* __restrict__ dst) { QE_IDLE_PROBE_SITE;
    const size_t idx = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    const int groups = K >> 7;
    if (idx >= (size_t)N * groups) return;
    const int i = idx & 15;
    const size_t rg = idx >> 4;
    const int r = rg / groups, gi = rg % groups;
    dst[idx] = src[(size_t)(r * 16 + i) * groups + gi];
}

__global__ void repack_w16_kernel(const bf16* __restrict__ src, int N, int K,
                                  uint32_t* __restrict__ dst) { QE_IDLE_PROBE_SITE;
    const size_t idx = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    const size_t total = (size_t)N * K / 2;
    if (idx >= total) return;
    const int j = idx & 3, lane = (idx >> 2) & 31;
    const size_t step_id = idx >> 7;
    const int steps = K >> 4;
    const int r = step_id / steps, s = step_id % steps;
    const int g = lane >> 2, t = lane & 3;
    const int row = r * 16 + g + ((j & 1) ? 8 : 0);
    const int k = s * 16 + 2 * t + ((j & 2) ? 8 : 0);
    dst[idx] = *reinterpret_cast<const uint32_t*>(src + (size_t)row * K + k);
}

__device__ __forceinline__ void mma_f16(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}


// bf16 W16 GEMV reading the XH activations (QE_GEMV_H16): the weights are an fp16 copy of the bf16
// fragments (exact), x comes as fp16 x/16 (exact), products accumulate in fp32 like gemv_w16_kernel - the
// results differ from the bf16 path only through the clamp and sub-normal fp16 values of |x| < 2e-4.
// Same warp / split structure as gemv_w16_kernel.
template <int NT>
__global__ void gemv_w16h_kernel(const uint4* __restrict__ w, int K, const __half* __restrict__ xh,
                                 int ldx, float* __restrict__ y, int ldy, int m, size_t ystride) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int steps = K >> 4;
    const int part = warp + blockIdx.y * nwarps, nparts = nwarps * gridDim.y;
    const int sb = part * steps / nparts, se = (part + 1) * steps / nparts;
    y += blockIdx.y * ystride;

    const uint4* wp = w + (size_t)r * steps * 32 + lane;
    const __half* xr[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) {
        const int tok = 8 * j + g < m ? 8 * j + g : 0;
        xr[j] = xh + (size_t)tok * ldx + 16 * t;
    }
    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
#pragma unroll 4
    for (int st = sb; st < se; st++) {
        const uint4 v = ldg_stream(wp + (size_t)st * 32);
        const uint32_t a[4] = {v.x, v.y, v.z, v.w};
        const int off = (st >> 2) * 64 + (st & 3) * 4;   // XH: chunk st/4, k-step st%4 -> 8 contiguous bytes
#pragma unroll
        for (int j = 0; j < NT; j++) {
            const uint2 b = *reinterpret_cast<const uint2*>(xr[j] + off);
            mma_f16(acc[j], a, b.x, b.y);
        }
    }
#pragma unroll
    for (int j = 0; j < NT; j++)
#pragma unroll
        for (int i = 0; i < 4; i++) acc[j][i] *= kXhScale;
    if (NT == 1) reduce_store(acc[0], nwarps, y, ldy, m, r * 16);
    else reduce_store_nt<NT>(acc, nwarps, y, ldy, m, r * 16, false);
}

__global__ void w16_to_h_kernel(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst, size_t n) { QE_IDLE_PROBE_SITE;
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t v = src[i];
    const float2 f = __bfloat1622float2(*reinterpret_cast<const bf162*>(&v));
    const __half2 h = __floats2half2_rn(f.x, f.y);
    dst[i] = *reinterpret_cast<const uint32_t*>(&h);
}

// Two signed bytes (low bytes of the 16-bit lanes after byte_perm) -> exact fp16 integers:
// (b ^ 0x80) is b + 128 in 0..255; OR into 1024.0 and subtract 1152.
__device__ __forceinline__ uint32_t s8x2_to_f16x2(uint32_t t) {
    uint32_t v = ((t ^ 0x00800080u) & 0x00FF00FFu) | 0x64006400u;
    __half2 h = __hsub2(*reinterpret_cast<__half2*>(&v), __float2half2_rn(1152.f));
    return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t load_x2_f16(const bf16* p, bool ok) {
    if (!ok) return 0u;
    const float2 f = __bfloat1622float2(*reinterpret_cast<const bf162*>(p));
    __half2 h = __floats2half2_rn(f.x, f.y);
    return *reinterpret_cast<uint32_t*>(&h);
}

// INT8 GEMV (lm_head): fp16 tensor-core math on exact integer weights, per-group fp32 scaling.
__global__ void gemv_w8_kernel(const uint4* __restrict__ q, const bf16* __restrict__ s, int K,
                               const bf16* __restrict__ x, int ldx, float* __restrict__ y, int ldy,
                               int m) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int groups = K >> 7;
    const int gb = warp * groups / nwarps, ge = (warp + 1) * groups / nwarps;
    const uint4* qp = q + (size_t)r * (K >> 5) * 32 + lane;
    const bf16* sp = s + (size_t)r * groups * 16;
    const bool act = g < m;
    const bf16* xr = x + (size_t)(act ? g : 0) * ldx + 2 * t;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    // [q27-w8-prefetch] short slices (<= 5 groups: the drafter's kernel projections at nw 8) load every group up front;
    // longer ones keep the next group's 64 bytes per lane in flight while this group computes (same arithmetic)
    if (ge - gb <= 5) {
        uint4 wa[5][4];
#pragma unroll
        for (int x = 0; x < 5; x++)
            if (gb + x < ge)
#pragma unroll
                for (int i = 0; i < 4; i++) wa[x][i] = ldg_stream(qp + (size_t)((gb + x) * 4 + i) * 32);
#pragma unroll
        for (int x = 0; x < 5; x++) {
            const int gi = gb + x;
            if (gi >= ge) break;
            const float sg = __bfloat162float(sp[gi * 16 + g]);
            const float sg8 = __bfloat162float(sp[gi * 16 + g + 8]);
            float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const uint32_t ws[4] = {wa[x][i].x, wa[x][i].y, wa[x][i].z, wa[x][i].w};
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int k0 = gi * 128 + (i * 2 + h) * 16;
                    const uint32_t lo = ws[h * 2], hi = ws[h * 2 + 1];
                    uint32_t a[4];
                    a[0] = s8x2_to_f16x2(__byte_perm(lo, 0, 0x4140));
                    a[1] = s8x2_to_f16x2(__byte_perm(lo, 0, 0x4342));
                    a[2] = s8x2_to_f16x2(__byte_perm(hi, 0, 0x4140));
                    a[3] = s8x2_to_f16x2(__byte_perm(hi, 0, 0x4342));
                    mma_f16(c, a, load_x2_f16(xr + k0, act), load_x2_f16(xr + k0 + 8, act));
                }
            }
            acc[0] += c[0] * sg;
            acc[1] += c[1] * sg;
            acc[2] += c[2] * sg8;
            acc[3] += c[3] * sg8;
        }
        reduce_store(acc, nwarps, y, ldy, m, r * 16);
        return;
    }
    uint4 wn[4];
    if (gb < ge)
#pragma unroll
        for (int i = 0; i < 4; i++) wn[i] = ldg_stream(qp + (size_t)(gb * 4 + i) * 32);
    for (int gi = gb; gi < ge; gi++) {
        uint4 w[4];
#pragma unroll
        for (int i = 0; i < 4; i++) w[i] = wn[i];
        if (gi + 1 < ge)
#pragma unroll
            for (int i = 0; i < 4; i++) wn[i] = ldg_stream(qp + (size_t)((gi + 1) * 4 + i) * 32);
        const float sg = __bfloat162float(sp[gi * 16 + g]);
        const float sg8 = __bfloat162float(sp[gi * 16 + g + 8]);
        float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const uint32_t ws[4] = {w[i].x, w[i].y, w[i].z, w[i].w};
#pragma unroll
            for (int h = 0; h < 2; h++) {  // two k-steps per 16 bytes
                const int k0 = gi * 128 + (i * 2 + h) * 16;
                const uint32_t lo = ws[h * 2], hi = ws[h * 2 + 1];
                uint32_t a[4];
                a[0] = s8x2_to_f16x2(__byte_perm(lo, 0, 0x4140));
                a[1] = s8x2_to_f16x2(__byte_perm(lo, 0, 0x4342));
                a[2] = s8x2_to_f16x2(__byte_perm(hi, 0, 0x4140));
                a[3] = s8x2_to_f16x2(__byte_perm(hi, 0, 0x4342));
                mma_f16(c, a, load_x2_f16(xr + k0, act), load_x2_f16(xr + k0 + 8, act));
            }
        }
        acc[0] += c[0] * sg;
        acc[1] += c[1] * sg;
        acc[2] += c[2] * sg8;
        acc[3] += c[3] * sg8;
    }
    reduce_store(acc, nwarps, y, ldy, m, r * 16);
}

// [q35-w8hoist] gemv_w8_kernel with the loads hoisted (waste audit D1): every group's scales and the next group's
// activations are loaded one group ahead, with its weights, instead of after the previous group's MMAs; the short
// path (<= 5 groups) loads all scales up front. Same MMAs in the same order, same flush: bit-identical.
__device__ __forceinline__ uint32_t x2_raw(const bf16* p, bool ok) { return ok ? *reinterpret_cast<const uint32_t*>(p) : 0u; }
__device__ __forceinline__ uint32_t raw_to_f16x2(uint32_t v, bool ok) {
    if (!ok) return 0u;
    const float2 f = __bfloat1622float2(*reinterpret_cast<const bf162*>(&v));
    __half2 h = __floats2half2_rn(f.x, f.y);
    return *reinterpret_cast<uint32_t*>(&h);
}
__global__ void gemv_w8h_kernel(const uint4* __restrict__ q, const bf16* __restrict__ s, int K,
                                const bf16* __restrict__ x, int ldx, float* __restrict__ y, int ldy,
                                int m) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int groups = K >> 7;
    const int gb = warp * groups / nwarps, ge = (warp + 1) * groups / nwarps;
    const uint4* qp = q + (size_t)r * (K >> 5) * 32 + lane;
    const bf16* sp = s + (size_t)r * groups * 16;
    const bool act = g < m;
    const bf16* xr = x + (size_t)(act ? g : 0) * ldx + 2 * t;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    if (ge - gb <= 5) {
        uint4 wa[5][4];
        float sa[5], sa8[5];
#pragma unroll
        for (int xg = 0; xg < 5; xg++)
            if (gb + xg < ge) {
#pragma unroll
                for (int i = 0; i < 4; i++) wa[xg][i] = ldg_stream(qp + (size_t)((gb + xg) * 4 + i) * 32);
                sa[xg] = __bfloat162float(sp[(gb + xg) * 16 + g]);
                sa8[xg] = __bfloat162float(sp[(gb + xg) * 16 + g + 8]);
            }
        uint32_t xn[16];
#pragma unroll
        for (int u = 0; u < 16; u++) xn[u] = x2_raw(xr + gb * 128 + (u >> 1) * 16 + (u & 1) * 8, act);
#pragma unroll
        for (int xg = 0; xg < 5; xg++) {
            const int gi = gb + xg;
            if (gi >= ge) break;
            uint32_t xc[16];
#pragma unroll
            for (int u = 0; u < 16; u++) xc[u] = xn[u];
            if (gi + 1 < ge)
#pragma unroll
                for (int u = 0; u < 16; u++) xn[u] = x2_raw(xr + (gi + 1) * 128 + (u >> 1) * 16 + (u & 1) * 8, act);
            float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const uint32_t ws[4] = {wa[xg][i].x, wa[xg][i].y, wa[xg][i].z, wa[xg][i].w};
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int u = (i * 2 + h) * 2;
                    const uint32_t lo = ws[h * 2], hi = ws[h * 2 + 1];
                    uint32_t a[4];
                    a[0] = s8x2_to_f16x2(__byte_perm(lo, 0, 0x4140));
                    a[1] = s8x2_to_f16x2(__byte_perm(lo, 0, 0x4342));
                    a[2] = s8x2_to_f16x2(__byte_perm(hi, 0, 0x4140));
                    a[3] = s8x2_to_f16x2(__byte_perm(hi, 0, 0x4342));
                    mma_f16(c, a, raw_to_f16x2(xc[u], act), raw_to_f16x2(xc[u + 1], act));
                }
            }
            acc[0] += c[0] * sa[xg];
            acc[1] += c[1] * sa[xg];
            acc[2] += c[2] * sa8[xg];
            acc[3] += c[3] * sa8[xg];
        }
        reduce_store(acc, nwarps, y, ldy, m, r * 16);
        return;
    }
    uint4 wn[4];
    float sn = 0.f, sn8 = 0.f;
    uint32_t xn[16];
    if (gb < ge) {
#pragma unroll
        for (int i = 0; i < 4; i++) wn[i] = ldg_stream(qp + (size_t)(gb * 4 + i) * 32);
        sn = __bfloat162float(sp[gb * 16 + g]);
        sn8 = __bfloat162float(sp[gb * 16 + g + 8]);
#pragma unroll
        for (int u = 0; u < 16; u++) xn[u] = x2_raw(xr + gb * 128 + (u >> 1) * 16 + (u & 1) * 8, act);
    }
    for (int gi = gb; gi < ge; gi++) {
        uint4 w[4];
        uint32_t xc[16];
#pragma unroll
        for (int i = 0; i < 4; i++) w[i] = wn[i];
#pragma unroll
        for (int u = 0; u < 16; u++) xc[u] = xn[u];
        const float sg = sn, sg8 = sn8;
        if (gi + 1 < ge) {
#pragma unroll
            for (int i = 0; i < 4; i++) wn[i] = ldg_stream(qp + (size_t)((gi + 1) * 4 + i) * 32);
            sn = __bfloat162float(sp[(gi + 1) * 16 + g]);
            sn8 = __bfloat162float(sp[(gi + 1) * 16 + g + 8]);
#pragma unroll
            for (int u = 0; u < 16; u++) xn[u] = x2_raw(xr + (gi + 1) * 128 + (u >> 1) * 16 + (u & 1) * 8, act);
        }
        float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const uint32_t ws[4] = {w[i].x, w[i].y, w[i].z, w[i].w};
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int u = (i * 2 + h) * 2;
                const uint32_t lo = ws[h * 2], hi = ws[h * 2 + 1];
                uint32_t a[4];
                a[0] = s8x2_to_f16x2(__byte_perm(lo, 0, 0x4140));
                a[1] = s8x2_to_f16x2(__byte_perm(lo, 0, 0x4342));
                a[2] = s8x2_to_f16x2(__byte_perm(hi, 0, 0x4140));
                a[3] = s8x2_to_f16x2(__byte_perm(hi, 0, 0x4342));
                mma_f16(c, a, raw_to_f16x2(xc[u], act), raw_to_f16x2(xc[u + 1], act));
            }
        }
        acc[0] += c[0] * sg;
        acc[1] += c[1] * sg;
        acc[2] += c[2] * sg8;
        acc[3] += c[3] * sg8;
    }
    reduce_store(acc, nwarps, y, ldy, m, r * 16);
}

// [q35-w8v] gemv_w8_kernel's K split on fewer physical warps: the block keeps nv virtual warps (the same group ranges
// warp * groups / nv, the same per-group arithmetic and per-virtual-warp sums); physical warp p runs the virtual warps
// [p * nv / npw, (p + 1) * nv / npw) over their contiguous groups with D groups of weights in flight, keeps each virtual
// partial apart, and warp 0 sums them in the virtual order as reduce_store does: bit-identical to gemv_w8_kernel at nv.
// CONV ([q35-dnconvf], decode m <= 8): tiles below cv.ch also run the DeltaNet causal conv of their 16 channels over the m
// rows (k_dn_conv_d's per-channel code: deferred commit of the pending rows, history, pending raw inputs, silu output)
// PUSH ([q35-fzar]): the finished tile is also pushed to the peers' fused all-reduce words (fz_push_tile)
template <int D, bool CONV = false, bool PUSH = false>
__global__ void gemv_w8v_kernel(const uint4* __restrict__ q, const bf16* __restrict__ s, int K,
                                const bf16* __restrict__ x, int ldx, float* __restrict__ y, int ldy, int m, int nv,
                                W8ConvArgs cv = W8ConvArgs(), const FzAr fz = FzAr()) {
    __shared__ float red[kMaxWarps][32][4];
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int npw = blockDim.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int groups = K >> 7;
    const int v0 = warp * nv / npw, v1 = (warp + 1) * nv / npw;
    const int gb = v0 * groups / nv, gend = v1 * groups / nv;
    int v = v0, vend = (v0 + 1) * groups / nv;
    const uint4* qp = q + (size_t)r * (K >> 5) * 32 + lane;
    const bf16* sp = s + (size_t)r * groups * 16;
    const bool act = g < m;
    const bf16* xr = x + (size_t)(act ? g : 0) * ldx + 2 * t;
    uint4 wq[D][4];
#pragma unroll
    for (int j = 0; j < D; j++)
        if (gb + j < gend)
#pragma unroll
            for (int i = 0; i < 4; i++) wq[j][i] = ldg_stream(qp + (size_t)((gb + j) * 4 + i) * 32);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int gi = gb; gi < gend; gi++) {
        uint4 w[4];
#pragma unroll
        for (int i = 0; i < 4; i++) w[i] = wq[0][i];
#pragma unroll
        for (int j = 0; j + 1 < D; j++)
#pragma unroll
            for (int i = 0; i < 4; i++) wq[j][i] = wq[j + 1][i];
        if (gi + D < gend)
#pragma unroll
            for (int i = 0; i < 4; i++) wq[D - 1][i] = ldg_stream(qp + (size_t)((gi + D) * 4 + i) * 32);
        const float sg = __bfloat162float(sp[gi * 16 + g]);
        const float sg8 = __bfloat162float(sp[gi * 16 + g + 8]);
        float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const uint32_t ws[4] = {w[i].x, w[i].y, w[i].z, w[i].w};
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int k0 = gi * 128 + (i * 2 + h) * 16;
                const uint32_t lo = ws[h * 2], hi = ws[h * 2 + 1];
                uint32_t a[4];
                a[0] = s8x2_to_f16x2(__byte_perm(lo, 0, 0x4140));
                a[1] = s8x2_to_f16x2(__byte_perm(lo, 0, 0x4342));
                a[2] = s8x2_to_f16x2(__byte_perm(hi, 0, 0x4140));
                a[3] = s8x2_to_f16x2(__byte_perm(hi, 0, 0x4342));
                mma_f16(c, a, load_x2_f16(xr + k0, act), load_x2_f16(xr + k0 + 8, act));
            }
        }
        acc[0] += c[0] * sg;
        acc[1] += c[1] * sg;
        acc[2] += c[2] * sg8;
        acc[3] += c[3] * sg8;
        if (gi + 1 == vend) {  // this virtual warp's groups are done: park its partial
#pragma unroll
            for (int i = 0; i < 4; i++) { red[v][lane][i] = acc[i]; acc[i] = 0.f; }
            v++;
            vend = (v + 1) * groups / nv;
        }
    }
    __syncthreads();
    if (warp != 0) {
        if constexpr (PUSH) { if (fz.tail) fz_tail(fz, m); else if (fz.sig) fz_signal(fz); }  // [q35-arl] / [q35-ear]
        return;
    }
#pragma unroll
    for (int i = 0; i < 4; i++) acc[i] = red[0][lane][i];
    for (int w = 1; w < nv; w++)
#pragma unroll
        for (int i = 0; i < 4; i++) acc[i] += red[w][lane][i];
    const int n0 = 2 * t, n1 = 2 * t + 1, row0 = r * 16;
    if (n0 < m) {
        y[(size_t)n0 * ldy + row0 + g] = acc[0];
        y[(size_t)n0 * ldy + row0 + g + 8] = acc[2];
    }
    if (n1 < m) {
        y[(size_t)n1 * ldy + row0 + g] = acc[1];
        y[(size_t)n1 * ldy + row0 + g + 8] = acc[3];
    }
    if constexpr (PUSH) {
        if (fz.tail) fz_tail(fz, m);  // [q35-arl] (the block's stores are done)
        else if (fz.sig) fz_signal(fz);  // [q35-ear]
        else fz_push_tile(fz, r, m, acc[0], acc[1], acc[2], acc[3]);
    }
    if constexpr (CONV) {
        if (row0 >= cv.ch) return;
        __shared__ float tile[16][9];
        if (n0 < m) { tile[g][n0] = acc[0]; tile[g + 8][n0] = acc[2]; }
        if (n1 < m) { tile[g][n1] = acc[1]; tile[g + 8][n1] = acc[3]; }
        __syncwarp();
        if (lane >= 16) return;
        const int c = row0 + lane, ch = cv.ch;
        float* hist = cv.hist;
        float* pend = cv.pend;
        float h0 = hist[c], h1 = hist[ch + c], h2 = hist[2 * ch + c];
        const int n = *cv.pn;
        for (int r2 = 0; r2 < n; r2++) {
            const float xv = pend[(size_t)r2 * ch + c];
            h0 = h1; h1 = h2; h2 = xv;
        }
        hist[c] = h0; hist[ch + c] = h1; hist[2 * ch + c] = h2;
        const float w0 = __bfloat162float(cv.cw[c * 4]), w1 = __bfloat162float(cv.cw[c * 4 + 1]);
        const float w2 = __bfloat162float(cv.cw[c * 4 + 2]), w3 = __bfloat162float(cv.cw[c * 4 + 3]);
        for (int tk = 0; tk < m; tk++) {
            const float xv = tile[lane][tk];
            pend[(size_t)tk * ch + c] = xv;
            cv.out[(size_t)tk * ch + c] = silu_f(w0 * h0 + w1 * h1 + w2 * h2 + w3 * xv);
            h0 = h1; h1 = h2; h2 = xv;
        }
    }
}

// INT8 GEMV for 9..8*NT tokens with fp16-packed activations (xpack layout).
// ystride > 0 ([qfn-bdec-rks] K split over gridDim.y blocks): block y sums the y-th slice of the groups and writes its
// partial at y + blockIdx.y * ystride (the caller sums the slices); gridDim.y == 1: the former kernel exactly
template <int NT>
__global__ void gemv_w8p_kernel(const uint4* __restrict__ q, const bf16* __restrict__ s, int K,
                                const uint4* __restrict__ xp, float* __restrict__ y, int ldy, int m, size_t ystride = 0) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;
    const int g = lane >> 2;
    const int groups_all = K >> 7, kps = K >> 5;
    const int sg0 = blockIdx.y * groups_all / gridDim.y, groups = (blockIdx.y + 1) * groups_all / gridDim.y - sg0;
    y += blockIdx.y * ystride;
    const int gb = sg0 + warp * groups / nwarps, ge = sg0 + (warp + 1) * groups / nwarps;
    const uint4* qp = q + (size_t)r * (K >> 5) * 32 + lane;
    const bf16* sp = s + (size_t)r * groups_all * 16;
    const uint4* xl = xp + lane;
    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    for (int gi = gb; gi < ge; gi++) {
        uint4 w[4];
#pragma unroll
        for (int i = 0; i < 4; i++) w[i] = ldg_stream(qp + (size_t)(gi * 4 + i) * 32);
        const float sg = __bfloat162float(sp[gi * 16 + g]);
        const float sg8 = __bfloat162float(sp[gi * 16 + g + 8]);
        float c[NT][4];
#pragma unroll
        for (int j = 0; j < NT; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) {  // 16 bytes of weights = two k-steps = one packed x pair
            uint4 b[NT];
#pragma unroll
            for (int nt = 0; nt < NT; nt++) b[nt] = xl[((size_t)nt * kps + gi * 4 + i) * 32];
            const uint32_t ws[4] = {w[i].x, w[i].y, w[i].z, w[i].w};
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const uint32_t lo = ws[h * 2], hi = ws[h * 2 + 1];
                uint32_t a[4];
                a[0] = s8x2_to_f16x2(__byte_perm(lo, 0, 0x4140));
                a[1] = s8x2_to_f16x2(__byte_perm(lo, 0, 0x4342));
                a[2] = s8x2_to_f16x2(__byte_perm(hi, 0, 0x4140));
                a[3] = s8x2_to_f16x2(__byte_perm(hi, 0, 0x4342));
#pragma unroll
                for (int nt = 0; nt < NT; nt++)
                    mma_f16(c[nt], a, h ? b[nt].z : b[nt].x, h ? b[nt].w : b[nt].y);
            }
        }
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            acc[nt][0] += c[nt][0] * sg; acc[nt][1] += c[nt][1] * sg;
            acc[nt][2] += c[nt][2] * sg8; acc[nt][3] += c[nt][3] * sg8;
        }
    }
    reduce_store_nt<NT>(acc, nwarps, y, ldy, m, r * 16, false);
}

