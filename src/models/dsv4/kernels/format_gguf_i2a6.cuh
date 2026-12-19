#pragma once
// [d14-200-i2a-gq6] pool GEMV on a repacked code layout ("R4"), int8-x class (k_q8x activations).
// Why: load skeletons (tests/test_gguf_i2a.cu 80-98) read the pool bytes at 1.05-1.09x the floor only when each lane
// loads 16 B and consecutive lanes read consecutive 16 B over long spans; the per-lane 4 / 2 / 1-byte loads that the
// GGUF block layout forces (gq2 .. gq5) run at 1.2-1.3x before any decode.
// R4 layout of one matrix [N][K] (lossless re-pack of the engine layout's codes, same bytes; d unchanged): items of
// RB rows (RB = 32 / gcd(2 K / 256, 32): 4 for K = 5120, 16 for K = 2304); inside an item the half blocks (groups
// of 4 sub-blocks = 128 weights) g = row_in_item x 2 nb + half, stored structure-of-arrays:
//   IQ2_S    [ng][16] qs | [ng][16] sign bytes | [ng][8] (qh, scale) byte pairs of the 4 sub-blocks   (40 B / group)
//   IQ3_XXS  [ng][16] qs 0-15 | [ng][16] qs 16-31 | [ng][16] aux words                               (48 B / group)
//   IQ2_XXS  [ng][16] bytes 0-15 | [ng][16] bytes 16-31 of the half block                             (32 B / group)
// (every load instruction of a warp reads one contiguous 512-B or 256-B segment)
// k_moe_gq6: persistent blocks; the routed choices' x (int8 + scales) staged once per block in shared memory, each
// 128-value group's eight 16-B pieces rotated by the group index (conflict-free LDS.128 for 32 lanes on 32 groups);
// warp item = RB rows; lane = groups lane, lane + 32, ... (KG = RB x 2 nb / 32 of them), each group's codes by
// 16-byte loads, the next group's loads issued before the current group's decode (gq3 decode: PRMT sign select,
// dp4a); per-row partial sums by compile-time row ranges, warp-reduced per row at the item's end (fixed order).
// R = 1 (decode) only: R > 1 stays on gq3 / gq4.
#include <type_traits>

#include "format_gguf_i2a.cuh"

namespace dsv4 {

__host__ __device__ constexpr int gq6_gcd(int a, int b) { return b ? gq6_gcd(b, a % b) : a; }
__host__ __device__ constexpr int gq6_rb(int nb) { return 32 / gq6_gcd(2 * nb, 32); }
__host__ __device__ constexpr bool gq6_fmt_ok(int mf) { return mf == XF_IQ2S || mf == XF_IQ3XXS || mf == XF_IQ2XXS; }

// codes of one matrix (engine layout: N rows x nb blocks x CB bytes) -> R4 (same byte count). N % RB == 0.
inline bool gq6_repack(int mf, const uint8_t* in, int N, int K, uint8_t* out) {
    const int nb = K / 256, RB = gq6_rb(nb), CB = gg_cbytes(mf), ng = RB * 2 * nb;
    if (!gq6_fmt_ok(mf) || N % RB) return false;
    const size_t IB = (size_t)RB * nb * CB;
    for (int it = 0; it < N / RB; it++) {
        const uint8_t* src = in + it * IB;
        uint8_t* dst = out + it * IB;
        for (int g = 0; g < ng; g++) {
            const int r = g / (2 * nb), hb = g % (2 * nb), b = hb / 2, h = hb & 1;
            const uint8_t* c = src + ((size_t)r * nb + b) * CB;
            if (mf == XF_IQ2S) {
                memcpy(dst + 16 * g, c + 16 * h, 16);
                memcpy(dst + 16 * ng + 16 * g, c + 32 + 16 * h, 16);
                for (int k = 0; k < 4; k++) {
                    dst[32 * ng + 8 * g + 2 * k] = c[64 + 4 * h + k];
                    dst[32 * ng + 8 * g + 2 * k + 1] = c[72 + 4 * h + k];
                }
            } else if (mf == XF_IQ3XXS) {
                memcpy(dst + 16 * g, c + 32 * h, 16);
                memcpy(dst + 16 * ng + 16 * g, c + 32 * h + 16, 16);
                memcpy(dst + 32 * ng + 16 * g, c + 64 + 16 * h, 16);
            } else {
                memcpy(dst + 16 * g, c + 32 * h, 16);
                memcpy(dst + 16 * ng + 16 * g, c + 32 * h + 16, 16);
            }
        }
    }
    return true;
}

template <int MF>
struct Gq6G {   // one lane's codes of one group (4 sub-blocks)
    static_assert(is_iq4(MF), "R16 i-quant formats only (review types L1: IQ1_S / IQ2_XS / Q2_K have their own kernels)");
    uint4 a, b;   // IQ2_S: qs, signs; IQ3_XXS / IQ2_XXS: the 32 code bytes
    uint4 c;      // IQ2_S: (qh, scale) pairs in .x / .y; IQ3_XXS: aux words
    __half d;
};
template <int MF, int NBK>
__device__ __forceinline__ void gq6_ld(const uint8_t* item, const __half* ds, int g, Gq6G<MF>& r) {
    static_assert(is_iq4(MF), "R16 i-quant formats only (review types L1: IQ1_S / IQ2_XS / Q2_K have their own kernels)");
    constexpr int RB = gq6_rb(NBK), NG = RB * 2 * NBK;
    r.d = ds[(g / (2 * NBK)) * NBK + (g % (2 * NBK)) / 2];
    if constexpr (MF == XF_IQ2S) {
        r.a = *(const uint4*)(item + 16 * g);
        r.b = *(const uint4*)(item + 16 * NG + 16 * g);
        const uint2 h = *(const uint2*)(item + 32 * NG + 8 * g);
        r.c = make_uint4(h.x, h.y, 0, 0);
    } else if constexpr (MF == XF_IQ3XXS) {
        r.a = *(const uint4*)(item + 16 * g);
        r.b = *(const uint4*)(item + 16 * NG + 16 * g);
        r.c = *(const uint4*)(item + 32 * NG + 16 * g);
    } else {
        r.a = *(const uint4*)(item + 16 * g);
        r.b = *(const uint4*)(item + 16 * NG + 16 * g);
    }
}
__device__ __forceinline__ uint32_t gq6_w(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
// sub-block c (0..3) of the group as gq3 raw words
template <int MF>
__device__ __forceinline__ Gq3Raw gq6_raw(const Gq6G<MF>& r, int c) {
    Gq3Raw o;
    o.d = r.d;
    if constexpr (MF == XF_IQ2S) {
        o.a = gq6_w(r.a, c);
        o.b = gq6_w(r.b, c);
        o.c = ((c < 2 ? r.c.x : r.c.y) >> (16 * (c & 1))) & 0xffffu;
    } else if constexpr (MF == XF_IQ3XXS) {
        o.a = gq6_w(c < 2 ? r.a : r.b, 2 * (c & 1));
        o.b = gq6_w(c < 2 ? r.a : r.b, 2 * (c & 1) + 1);
        o.c = gq6_w(r.c, c);
    } else {
        o.a = gq6_w(c < 2 ? r.a : r.b, 2 * (c & 1));
        o.b = gq6_w(c < 2 ? r.a : r.b, 2 * (c & 1) + 1);
        o.c = 0;
    }
    return o;
}

// ---- decode v2 (DV = 1): fewer shared-memory wavefronts per weight (gq6 v1 ncu: the shared pipe 71 % busy on
// IQ2_S gate / up, half of it bank conflicts of the random LDS.64 grid and sign-LUT lookups)
//   IQ2_S / IQ2_XXS: the grid values are {8, 25, 43} only, so a grid entry is stored as 8 nibble codes 0..2 (4 B,
//     LDS.32); the selector nibble j = code_j | 4 sign_j picks the signed byte from the constant words
//     P = {8, 25, 43, 0} and N = {-8, -25, -43, 0} by one PRMT per 4 weights. IQ2_S sign bits come from two
//     16-entry tables (sign nibble -> bits 2, 6, 10, 14, and the same << 16): conflict-free; IQ2_XXS's 7-bit + parity
//     fields from a 128-entry table of the spread 8 bits
//   IQ3_XXS: a signed grid, entry (index, 4 sign bits) -> 4 signed bytes (4096 x 4 B = 16 KB): one LDS.32 and one
//     dp4a per 4 weights; the sign byte's parity bit by POPC
struct Gq6None { uint32_t x; };
template <int MF>
struct Gq6T;   // shared tables of v2
template <>
struct Gq6T<XF_IQ2S> { uint32_t gn[1024], sl[16], sh[16]; };
template <>
struct Gq6T<XF_IQ2XXS> { uint32_t gn[256], sp[128]; };
template <>
struct Gq6T<XF_IQ3XXS> { uint32_t sg[4096]; };

__device__ __forceinline__ uint32_t gq6_spread4(uint32_t n) {   // bit j of n -> bit 4 j + 2
    return ((n & 1u) << 2) | ((n & 2u) << 5) | ((n & 4u) << 8) | ((n & 8u) << 11);
}
__device__ __forceinline__ uint32_t gq6_nib8(uint64_t g) {   // 8 grid bytes in {8, 25, 43} -> 8 nibble codes
    uint32_t r = 0;
    for (int j = 0; j < 8; j++) {
        const uint32_t v = (uint32_t)(g >> (8 * j)) & 255u;
        r |= (v == 8 ? 0u : v == 25 ? 1u : 2u) << (4 * j);
    }
    return r;
}
template <int MF>
__device__ __forceinline__ void gq6_tables(const uint8_t* grids, Gq6T<MF>& T) {
    if constexpr (MF == XF_IQ2S || MF == XF_IQ2XXS) {
        constexpr int NE = MF == XF_IQ2S ? 1024 : 256;
        const uint2* g = (const uint2*)(grids + gg_grid_off(MF));
        for (int i = threadIdx.x; i < NE; i += blockDim.x) {
            const uint2 v = g[i];
            T.gn[i] = gq6_nib8((uint64_t)v.x | ((uint64_t)v.y << 32));
        }
        if constexpr (MF == XF_IQ2S) {
            for (int i = threadIdx.x; i < 16; i += blockDim.x) { T.sl[i] = gq6_spread4(i); T.sh[i] = gq6_spread4(i) << 16; }
        } else {
            for (int i = threadIdx.x; i < 128; i += blockDim.x) {
                const uint32_t s = gg_sign8(i);
                T.sp[i] = gq6_spread4(s & 15) | (gq6_spread4(s >> 4) << 16);
            }
        }
    } else {
        const uint32_t* g = (const uint32_t*)(grids + gg_grid_off(MF));
        for (int i = threadIdx.x; i < 4096; i += blockDim.x) {
            const uint32_t e = g[i >> 4], n = i & 15;
            uint32_t r = 0;
            for (int j = 0; j < 4; j++) {
                const uint32_t b = (e >> (8 * j)) & 255u;
                r |= (((n >> j) & 1) ? (256u - b) & 255u : b) << (8 * j);
            }
            T.sg[i] = r;
        }
    }
}
constexpr uint32_t GQ6_P = 0x002b1908u, GQ6_N = 0x00d5e7f8u;
// signed int sum of one sub-block (scale folded as gq3_dot)
template <int MF>
__device__ __forceinline__ int gq6_dot2(const Gq3Raw& r, const int* xw, const Gq6T<MF>& T) {
    if constexpr (MF == XF_IQ2S) {
        const uint32_t qh = r.c & 255, sc = (r.c >> 8) & 255;
        const uint32_t tE = (r.b << 2) & 0x3c3c3c3cu, tO = (r.b >> 2) & 0x3c3c3c3cu;   // sign nibble x 4 per byte
        int sa = 0, sb = 0;
#pragma unroll
        for (int l = 0; l < 4; l++) {
            const uint32_t gi = __byte_perm(r.a, 0, 0x4440 | l) | (((qh >> (2 * l)) & 3u) << 8);
            const uint32_t sel = T.gn[gi] | *(const uint32_t*)((const uint8_t*)T.sl + __byte_perm(tE, 0, 0x4440 | l)) |
                                 *(const uint32_t*)((const uint8_t*)T.sh + __byte_perm(tO, 0, 0x4440 | l));
            const int w0 = (int)__byte_perm(GQ6_P, GQ6_N, sel), w1 = (int)__byte_perm(GQ6_P, GQ6_N, sel >> 16);
            int& t = l < 2 ? sa : sb;
            t = __dp4a(w1, xw[2 * l + 1], __dp4a(w0, xw[2 * l], t));
        }
        return sa * (2 * (int)(sc & 15) + 1) + sb * (2 * (int)(sc >> 4) + 1);
    } else if constexpr (MF == XF_IQ2XXS) {
        int s = 0;
#pragma unroll
        for (int l = 0; l < 4; l++) {
            const uint32_t sel = T.gn[__byte_perm(r.a, 0, 0x4440 | l)] | T.sp[(r.b >> (7 * l)) & 127];
            const int w0 = (int)__byte_perm(GQ6_P, GQ6_N, sel), w1 = (int)__byte_perm(GQ6_P, GQ6_N, sel >> 16);
            s = __dp4a(w1, xw[2 * l + 1], __dp4a(w0, xw[2 * l], s));
        }
        return s * (2 * (int)(r.b >> 28) + 1);
    } else {   // IQ3_XXS
        int s = 0;
#pragma unroll
        for (int l = 0; l < 4; l++) {
            const uint32_t v7 = (r.c >> (7 * l)) & 127u, s8 = v7 | ((__popc(v7) & 1u) << 7);
            const uint32_t q = l < 2 ? r.a : r.b;
            const uint32_t i0 = (__byte_perm(q, 0, 0x4440 | (2 * (l & 1))) << 4) | (s8 & 15u);
            const uint32_t i1 = (__byte_perm(q, 0, 0x4440 | (2 * (l & 1) + 1)) << 4) | (s8 >> 4);
            s = __dp4a((int)T.sg[i1], xw[2 * l + 1], __dp4a((int)T.sg[i0], xw[2 * l], s));
        }
        return s * (2 * (int)(r.c >> 28) + 1);
    }
}

template <int MF, int NBK, int MINB, int DV = 0, int PD = 1>
__global__ void __launch_bounds__(256, MINB) k_moe_gq6(const int8_t* xq, const float* xs, int which, const int* ids,
                                                        const int* dslot, const uint8_t* pool, int s0, size_t xbytes,
                                                        uint8_t xfmt, const uint8_t* grids, float* out) {
    constexpr int K = NBK * 256, GPR = 2 * NBK, RB = gq6_rb(NBK), NG = RB * GPR, KG = NG / 32, CB = gg_cb(MF);
    constexpr int IB = RB * NBK * CB;
    static_assert(NG % 32 == 0, "groups per item");
    extern __shared__ __align__(16) uint8_t dsm[];   // x int8 [nx][K] (pieces rotated) | scales float [nx][K / 32]
    constexpr bool V2 = DV == 1;
    __shared__ __align__(16) uint32_t sgrid[V2 ? 1 : gg_grid_bytes(MF) / 4];
    __shared__ uint2 slut[V2 ? 1 : gq3_s7<MF> ? 128 : 256];
    using TT = std::conditional_t<V2, Gq6T<MF>, Gq6None>;
    __shared__ __align__(16) TT T;
    const int nx = which ? TOPK : 1;   // staged x rows (R = 1)
    int8_t* sx = (int8_t*)dsm;
    float* ssc = (float*)(dsm + nx * K);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gw = blockIdx.x * 8 + warp, nw = gridDim.x * 8;
    // on-card routed choices, per warp (no barrier): unit u = the u-th of them
    const int slq = lane < TOPK ? dslot[ids[lane]] : -1;
    const unsigned onm = __ballot_sync(0xffffffffu, slq >= 0);
    const int nu = __popc(onm);
    const int NRm = which ? D : INTER, nmat = which ? 1 : 2, ngm = NRm / RB, items = nu * nmat * ngm;
    MatView mv0[3];
    expert_views((XFmt)xfmt, nullptr, mv0);
    const size_t oqa = (size_t)mv0[which ? 2 : 0].q, osa = (size_t)mv0[which ? 2 : 0].s;
    const size_t oqb = (size_t)mv0[1].q, osb = (size_t)mv0[1].s;
    auto choice = [&](int u) { return (int)__fns(onm, 0, u + 1); };
    auto ptrs = [&](int it, const uint8_t*& cq, const __half*& cd) {
        const int u = it / (nmat * ngm), mm = it / ngm % nmat, gi = it % ngm;
        const int sl = __shfl_sync(0xffffffffu, slq, choice(u));
        const uint8_t* eb = pool + (size_t)(sl - s0) * xbytes;
        cq = eb + (mm ? oqb : oqa) + (size_t)gi * IB;
        cd = (const __half*)(eb + (mm ? osb : osa)) + (size_t)gi * RB * NBK;
    };
    // the first weight loads go out before the block prologue (x staging, tables, barrier)
    const uint8_t* cq = pool;
    const __half* cd = (const __half*)pool;
    Gq6G<MF> cur, nxt, nx2;   // PD = 2: nx2 holds the group after nxt
    if (gw < items) {
        ptrs(gw, cq, cd);
        gq6_ld<MF, NBK>(cq, cd, lane, cur);
        if constexpr (PD == 2) gq6_ld<MF, NBK>(cq, cd, lane + 32, nxt);
    }
    // stage x: 16-B piece j of group p (of row q) at 128 p + 16 ((j + p) & 7)
    for (int i = threadIdx.x; i < nx * K / 16; i += blockDim.x) {
        const int q = i / (K / 16), w = i % (K / 16), p = w >> 3, j = w & 7;
        *(uint4*)(sx + (size_t)q * K + 128 * p + 16 * ((j + p) & 7)) = __ldg((const uint4*)(xq + (size_t)q * K) + w);
    }
    for (int i = threadIdx.x; i < nx * K / 32; i += blockDim.x) ssc[i] = __ldg(xs + i);
    if constexpr (V2) {
        gq6_tables<MF>(grids, T);
        __syncthreads();
    } else
        gq3_load<MF>(grids, sgrid, slut);   // ends with __syncthreads
    if (gw >= items) return;
    for (int it = gw; it < items; it += nw) {
        const int u = it / (nmat * ngm), mm = it / ngm % nmat, gi = it % ngm, qc = choice(u);
        const int8_t* xrow = sx + (which ? (size_t)qc * K : 0);
        const float* srow = ssc + (which ? (size_t)qc * (K / 32) : 0);
        const uint8_t* cqn = cq;
        const __half* cdn = cd;
        const bool more = it + nw < items;
        if (more) ptrs(it + nw, cqn, cdn);
        float acc[RB];
#pragma unroll
        for (int r = 0; r < RB; r++) acc[r] = 0.f;
#pragma unroll
        for (int k = 0; k < KG; k++) {
            {   // load the group PD steps ahead (this item or the next one)
                Gq6G<MF>& dst = PD == 2 ? nx2 : nxt;
                if (k + PD < KG) gq6_ld<MF, NBK>(cq, cd, lane + 32 * (k + PD), dst);
                else if (more) gq6_ld<MF, NBK>(cqn, cdn, lane + 32 * (k + PD - KG), dst);
            }
            const int g = lane + 32 * k, hb = g % GPR;   // half block inside the row = group index p in x
            const float4 sc4 = *(const float4*)(srow + 4 * hb);
            const float scv[4] = {sc4.x, sc4.y, sc4.z, sc4.w};
            float v = 0.f;
#pragma unroll
            for (int c = 0; c < 4; c++) {
                const int8_t* xp = xrow + 128 * hb;
                const uint4 x0 = *(const uint4*)(xp + 16 * ((2 * c + hb) & 7));
                const uint4 x1 = *(const uint4*)(xp + 16 * ((2 * c + 1 + hb) & 7));
                const int xw[1][8] = {{(int)x0.x, (int)x0.y, (int)x0.z, (int)x0.w, (int)x1.x, (int)x1.y, (int)x1.z, (int)x1.w}};
                int s[1];
#ifdef GQ6_SKEL   // test hook: loads + x reads, no decode
                { const Gq3Raw rr = gq6_raw<MF>(cur, c); s[0] = (int)(rr.a ^ rr.b ^ rr.c) ^ xw[0][0] ^ xw[0][7]; }
                if (false)
#endif
                if constexpr (V2) s[0] = gq6_dot2<MF>(gq6_raw<MF>(cur, c), xw[0], T);
                else gq3_dot<MF, 1>(gq6_raw<MF>(cur, c), 0, xw, sgrid, slut, s);
                v = fmaf((float)s[0], scv[c], v);
            }
            v *= __half2float(cur.d);
            // rows of this k: g / GPR in [32 k / GPR, (32 k + 31) / GPR] (compile-time range)
            const int rg = g / GPR;
#pragma unroll
            for (int r = (32 * k) / GPR; r <= (32 * k + 31) / GPR; r++) acc[r] += rg == r ? v : 0.f;
            cur = nxt;
            if constexpr (PD == 2) nxt = nx2;
        }
#pragma unroll
        for (int r = 0; r < RB; r++) {
            float a = acc[r];
#pragma unroll
            for (int off = 16; off; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
            if (lane == 0) {
                const int row = gi * RB + r;
                float* o = which ? out + (size_t)qc * D + row : out + (size_t)qc * 2 * INTER + mm * INTER + row;
                *o = a * gq3_fc(MF);
            }
        }
        cq = cqn;
        cd = cdn;
    }
}

// launch (R = 1, the R4 pool); false when the format / R is not covered (caller keeps gq3 / gq4)
template <int MINB, int DV = 0, int PD = 1>
inline bool gq6_launch(int which, int mf, const int8_t* xq, const float* xs, const int* ids, const int* dslot,
                       const uint8_t* pool, int s0, size_t xbytes, uint8_t xf, const uint8_t* grids, float* out, int R,
                       cudaStream_t st) {
    if (R != 1 || !gq6_fmt_ok(mf)) return false;
    static int nblk[3][2] = {};
    const int K = which ? INTER : D, nxr = which ? TOPK : 1;
    const int smem = nxr * K + nxr * (K / 32) * 4;
    const int fi = mf == XF_IQ2S ? 0 : mf == XF_IQ3XXS ? 1 : 2;
    auto go = [&](auto kern) {
        if (!nblk[fi][which]) {
            int dev, nsm, per = 0;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, kern, 256, smem);
            nblk[fi][which] = nsm * (per > 0 ? per : 1);   // (equal items per warp by fewer warps measured worse)
        }
        kern<<<nblk[fi][which], 256, smem, st>>>(xq, xs, which, ids, dslot, pool, s0, xbytes, xf, grids, out);
    };
    if (which) {
        if (mf == XF_IQ2S) go(k_moe_gq6<XF_IQ2S, INTER / 256, MINB, DV, PD>);
        else if (mf == XF_IQ3XXS) go(k_moe_gq6<XF_IQ3XXS, INTER / 256, MINB, DV, PD>);
        else go(k_moe_gq6<XF_IQ2XXS, INTER / 256, MINB, DV, PD>);
    } else {
        if (mf == XF_IQ2S) go(k_moe_gq6<XF_IQ2S, D / 256, MINB, DV, PD>);
        else if (mf == XF_IQ3XXS) go(k_moe_gq6<XF_IQ3XXS, D / 256, MINB, DV, PD>);
        else go(k_moe_gq6<XF_IQ2XXS, D / 256, MINB, DV, PD>);
    }
    return true;
}

}  // namespace dsv4
