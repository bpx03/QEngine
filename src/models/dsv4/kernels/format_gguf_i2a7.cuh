#pragma once
// [d14-200-i2a-gq7] k_moe_gq7: gq6 v2 (int8-x class) on a step-major repacked layout "R4s".
// Why: the gq6 load skeleton ran down at 1.41x the floor (gate/up 1.18x) although every load is a 512-B contiguous
// warp segment: each warp streams 3 separate arrays of its own 6.4-13.8 KB item, one 512-B piece per step, so each
// DRAM page is opened several times at different moments by ~2000 independent streams. R4s keeps gq6's per-lane
// group (half block, 16-B loads) but orders the bytes so that the 8 warps of a block, at the same step, read one
// contiguous span: super-item = 8 x RB rows; inside it, for step k, for warp w: the segment of sub-item w (RB rows)
// at step k (IQ2_S: qs [32][16] | signs [32][16] | (qh, sc) [32][8] = 1280 B; IQ3_XXS: qs 0-15 [32][16] |
// qs 16-31 [32][16] | aux [32][16] = 1536 B; IQ2_XXS: bytes 0-15 | 16-31 = 1024 B). Lossless, same bytes, d unchanged.
// Also: the v2 tables come precomputed from global memory (gq7_tables_host, uploaded once), the first weight loads
// go out before the block prologue, x is staged per block (pieces rotated, as gq6).
#include "format_gguf_i2a6.cuh"
#include <vector>

#include "../format_gguf_iq.h"   // grids, gg_ksign (host table build)

namespace dsv4 {

constexpr int GQ7_T_IQ2S = 0, GQ7_T_IQ2XXS = 1056, GQ7_T_IQ3XXS = 1440, GQ7_T_WORDS = 5536;   // blob offsets (words)
__host__ __device__ constexpr int gq7_toff(int mf) { return mf == XF_IQ2S ? GQ7_T_IQ2S : mf == XF_IQ2XXS ? GQ7_T_IQ2XXS : GQ7_T_IQ3XXS; }
__host__ __device__ constexpr int gq7_gb(int mf) { return mf == XF_IQ2S ? 40 : mf == XF_IQ3XXS ? 48 : 32; }   // bytes per group

// the v2 tables (Gq6T of the three formats) back to back
inline void gq7_tables_host(uint32_t* t) {
    auto spread4 = [](uint32_t n) { return ((n & 1u) << 2) | ((n & 2u) << 5) | ((n & 4u) << 8) | ((n & 8u) << 11); };
    auto nib8 = [](uint64_t g) {
        uint32_t r = 0;
        for (int j = 0; j < 8; j++) {
            const uint32_t v = (uint32_t)(g >> (8 * j)) & 255u;
            r |= (v == 8 ? 0u : v == 25 ? 1u : 2u) << (4 * j);
        }
        return r;
    };
    for (int i = 0; i < 1024; i++) t[GQ7_T_IQ2S + i] = nib8(gg_iq2s_grid[i]);
    for (int i = 0; i < 16; i++) { t[GQ7_T_IQ2S + 1024 + i] = spread4(i); t[GQ7_T_IQ2S + 1040 + i] = spread4(i) << 16; }
    for (int i = 0; i < 256; i++) t[GQ7_T_IQ2XXS + i] = nib8(gg_iq2xxs_grid[i]);
    for (int i = 0; i < 128; i++) {
        const uint32_t s = gg_ksign(i);
        t[GQ7_T_IQ2XXS + 256 + i] = spread4(s & 15) | (spread4(s >> 4) << 16);
    }
    for (int i = 0; i < 4096; i++) {
        const uint32_t e = gg_iq3xxs_grid[i >> 4], n = i & 15;
        uint32_t r = 0;
        for (int j = 0; j < 4; j++) {
            const uint32_t b = (e >> (8 * j)) & 255u;
            r |= (((n >> j) & 1) ? (256u - b) & 255u : b) << (8 * j);
        }
        t[GQ7_T_IQ3XXS + i] = r;
    }
}

// codes of one matrix (engine layout) -> R4s (same byte count); false when not covered
// ed: the d of each segment's 16 blocks appended to the segment (32 B; R4sd): the matrix's codes and d become one
// stream at the codes' address (same total bytes; in_d = the engine layout's d array)
// lm: lane mapping of the segments: 0 = group 32 k + lane, 1 = group lane x KG + k (a lane's KG groups are
// consecutive half blocks of one row)
inline bool gq7_repack(int mf, const uint8_t* in, const uint8_t* in_d, int N, int K, uint8_t* out, bool ed = false,
                       bool lm = false, bool wl = false) {   // wl: warp-linear segments (w KG + k), else step-major
    const int nb = K / 256, RB = gq6_rb(nb), CB = gg_cbytes(mf), ng = RB * 2 * nb, KG = ng / 32, GB = gq7_gb(mf);
    if (!gq6_fmt_ok(mf) || N % (8 * RB) || (lm && ((2 * nb) % KG || ed))) return false;
    const size_t IB = (size_t)RB * nb * CB, SEG = 32 * GB, SEGD = SEG + (ed ? 32 : 0), IBD = (size_t)KG * SEGD;
    std::vector<uint8_t> dcopy(ed ? (size_t)N * nb * 2 : 0);   // in_d may alias out (in place)
    if (ed) memcpy(dcopy.data(), in_d, dcopy.size());
    std::vector<uint8_t> tmp((size_t)N * nb * CB + dcopy.size());
    uint8_t* o = tmp.data();
    for (int si = 0; si < N / (8 * RB); si++)
        for (int w = 0; w < 8; w++) {
            const uint8_t* src = in + ((size_t)si * 8 + w) * IB;
            for (int g = 0; g < ng; g++) {
                const int k = lm ? g % KG : g / 32, j = lm ? g / KG : g % 32;
                uint8_t* seg = o + (size_t)si * 8 * IBD + (wl ? (size_t)w * KG + k : (size_t)k * 8 + w) * SEGD;
                if (ed && (j & 1) == 0) {
                    const int r0 = g / (2 * nb), b0 = (g % (2 * nb)) / 2;
                    memcpy(seg + SEG + j, dcopy.data() + (((size_t)si * 8 + w) * RB + r0) * nb * 2 + 2 * b0, 2);
                }
                const int r = g / (2 * nb), hb = g % (2 * nb), b = hb / 2, h = hb & 1;
                const uint8_t* c = src + ((size_t)r * nb + b) * CB;
                if (mf == XF_IQ2S) {
                    memcpy(seg + 16 * j, c + 16 * h, 16);
                    memcpy(seg + 512 + 16 * j, c + 32 + 16 * h, 16);
                    for (int q = 0; q < 4; q++) {
                        seg[1024 + 8 * j + 2 * q] = c[64 + 4 * h + q];
                        seg[1024 + 8 * j + 2 * q + 1] = c[72 + 4 * h + q];
                    }
                } else if (mf == XF_IQ3XXS) {
                    memcpy(seg + 16 * j, c + 32 * h, 16);
                    memcpy(seg + 512 + 16 * j, c + 32 * h + 16, 16);
                    memcpy(seg + 1024 + 16 * j, c + 64 + 16 * h, 16);
                } else {
                    memcpy(seg + 16 * j, c + 32 * h, 16);
                    memcpy(seg + 512 + 16 * j, c + 32 * h + 16, 16);
                }
            }
        }
    memcpy(out, tmp.data(), tmp.size());
    return true;
}

// one lane's group from its step segment
template <int MF>
__device__ __forceinline__ void gq7_ld(const uint8_t* seg, const __half* d, int lane, Gq6G<MF>& r) {
    r.d = *d;
    if constexpr (MF == XF_IQ2S) {
        r.a = *(const uint4*)(seg + 16 * lane);
        r.b = *(const uint4*)(seg + 512 + 16 * lane);
        const uint2 h = *(const uint2*)(seg + 1024 + 8 * lane);
        r.c = make_uint4(h.x, h.y, 0, 0);
    } else if constexpr (MF == XF_IQ3XXS) {
        r.a = *(const uint4*)(seg + 16 * lane);
        r.b = *(const uint4*)(seg + 512 + 16 * lane);
        r.c = *(const uint4*)(seg + 1024 + 16 * lane);
    } else {
        r.a = *(const uint4*)(seg + 16 * lane);
        r.b = *(const uint4*)(seg + 512 + 16 * lane);
    }
}

template <int MF, int NBK, int MINB, int PD, int ED, int LM = 0, int DV = 1, int UNR = 16>
__global__ void __launch_bounds__(256, MINB) k_moe_gq7(const int8_t* xq, const float* xs, int which, const int* ids,
                                                        const int* dslot, const uint8_t* pool, int s0, size_t xbytes,
                                                        uint8_t xfmt, const uint8_t* grids, const uint32_t* tabs,
                                                        float* out) {
    constexpr int K = NBK * 256, GPR = 2 * NBK, RB = gq6_rb(NBK), NG = RB * GPR, KG = NG / 32, CB = gg_cb(MF);
    constexpr int IB = RB * NBK * CB, SEG = 32 * gq7_gb(MF), SEGD = SEG + (ED ? 32 : 0), IBD = KG * SEGD;
    static_assert(NG % 32 == 0 && IB == KG * SEG, "geometry");
    static_assert(!LM || (GPR % KG == 0 && !ED), "LM 1: a lane's groups inside one row, d from the d array");
    constexpr int LPR = LM ? GPR / KG : 1;   // LM 1: lanes per row
    extern __shared__ __align__(16) uint8_t dsm[];   // x int8 [nx][K] (pieces rotated) | scales float [nx][K / 32]
    // DV 1: the v2 tables (copied from the blob); DV 0: gq3's grid + sign LUT (built here; small for IQ3_XXS)
    using TT = std::conditional_t<DV == 1, Gq6T<MF>, Gq6None>;
    __shared__ __align__(16) TT T;
    __shared__ __align__(16) uint32_t sgrid[DV == 1 ? 1 : gg_grid_bytes(MF) / 4];
    __shared__ uint2 slut[DV == 1 ? 1 : gq3_s7<MF> ? 128 : 256];
    int8_t* sx = (int8_t*)dsm;              // the x row of the current routed choice (one row staged)
    float* ssc = (float*)(dsm + K);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int slq = lane < TOPK ? dslot[ids[lane]] : -1;
    const unsigned onm = __ballot_sync(0xffffffffu, slq >= 0);
    const int nu = __popc(onm);
    const int NRm = which ? D : INTER, nmat = which ? 1 : 2, nsm_ = NRm / (8 * RB), nsi = nu * nmat * nsm_;
    MatView mv0[3];
    expert_views((XFmt)xfmt, nullptr, mv0);
    const size_t oqa = (size_t)mv0[which ? 2 : 0].q, osa = (size_t)mv0[which ? 2 : 0].s;
    const size_t oqb = (size_t)mv0[1].q, osb = (size_t)mv0[1].s;
    auto choice = [&](int u) { return (int)__fns(onm, 0, u + 1); };
    // super-item si -> this warp's sub-item: segment base of step 0 and its d (row-major [rows][NBK])
    auto ptrs = [&](int si, const uint8_t*& cq, const __half*& cd) {
        const int u = si / (nmat * nsm_), mm = si / nsm_ % nmat, gi = si % nsm_;
        const int sl = __shfl_sync(0xffffffffu, slq, choice(u));
        const uint8_t* eb = pool + (size_t)(sl - s0) * xbytes;
        cq = eb + (mm ? oqb : oqa) + (size_t)gi * 8 * IBD + (size_t)warp * SEGD;
        cd = (const __half*)(eb + (mm ? osb : osa)) + ((size_t)gi * 8 + warp) * RB * NBK;
    };
    auto gof = [&](int k) { return LM ? lane * KG + k : lane + 32 * k; };
    auto dof = [&](int k) { const int g = gof(k); return (g / GPR) * NBK + (g % GPR) / 2; };
    // d of the lane's group: embedded (ED: the segment's tail, pair lane / 2) or the engine's d array
    auto dptr = [&](const uint8_t* seg, const __half* cdb, int k) {
        return ED ? (const __half*)(seg + SEG) + (lane >> 1) : cdb + dof(k);
    };
    const uint8_t* cq = pool;
    const __half* cd = (const __half*)pool;
    Gq6G<MF> cur, nxt, nx2;
    const int si0 = blockIdx.x;
    if (si0 < nsi) {   // first loads before the prologue
        ptrs(si0, cq, cd);
        gq7_ld<MF>(cq, dptr(cq, cd, 0), lane, cur);
        if constexpr (PD == 2) gq7_ld<MF>(cq + 8 * SEGD, dptr(cq + 8 * SEGD, cd, 1), lane, nxt);
    }
    auto stage = [&](int q) {   // block-wide: x row q (pieces rotated) + its scales
        const int8_t* src = xq + (size_t)q * K;
        for (int i = threadIdx.x; i < K / 16; i += blockDim.x) {
            const int p = i >> 3, j = i & 7;
            *(uint4*)(sx + 128 * p + 16 * ((j + p) & 7)) = __ldg((const uint4*)src + i);
        }
        for (int i = threadIdx.x; i < K / 32; i += blockDim.x) ssc[i] = __ldg(xs + (size_t)q * (K / 32) + i);
    };
    int staged = -1;
    if (si0 < nsi) {
        staged = which ? choice(si0 / (nmat * nsm_)) : 0;
        stage(staged);
    }
    if constexpr (DV == 1) {
        const uint4* src = (const uint4*)(tabs + gq7_toff(MF));
        for (int i = threadIdx.x; i < (int)sizeof(Gq6T<MF>) / 16; i += blockDim.x) ((uint4*)&T)[i] = __ldg(src + i);
        __syncthreads();
    } else
        gq3_load<MF>(grids, sgrid, slut);   // ends with __syncthreads
    for (int si = si0; si < nsi; si += gridDim.x) {
        const int u = si / (nmat * nsm_), mm = si / nsm_ % nmat, gi = si % nsm_, qc = choice(u);
        if (which && qc != staged) {   // block-uniform
            __syncthreads();
            stage(qc);
            staged = qc;
            __syncthreads();
        }
        const int8_t* xrow = sx;
        const float* srow = ssc;
        const uint8_t* cqn = cq;
        const __half* cdn = cd;
        const bool more = si + (int)gridDim.x < nsi;
        if (more) ptrs(si + gridDim.x, cqn, cdn);
        float acc[RB];
#pragma unroll
        for (int r = 0; r < RB; r++) acc[r] = 0.f;
        // LM 1 needs no compile-time k: UNR-fold unroll bounds the registers (full unroll of KG = 9 spilled at 80)
#pragma unroll UNR
        for (int k = 0; k < KG; k++) {
            {
                Gq6G<MF>& dst = PD == 2 ? nx2 : nxt;
                if (k + PD < KG) {
                    const uint8_t* sg = cq + (size_t)(k + PD) * 8 * SEGD;
                    gq7_ld<MF>(sg, dptr(sg, cd, k + PD), lane, dst);
                } else if (more) {
                    const uint8_t* sg = cqn + (size_t)(k + PD - KG) * 8 * SEGD;
                    gq7_ld<MF>(sg, dptr(sg, cdn, k + PD - KG), lane, dst);
                }
            }
            const int g = gof(k), hb = g % GPR;
            const float4 sc4 = *(const float4*)(srow + 4 * hb);
            const float scv[4] = {sc4.x, sc4.y, sc4.z, sc4.w};
            float v = 0.f;
#pragma unroll
            for (int c = 0; c < 4; c++) {
                const int8_t* xp = xrow + 128 * hb;
                const uint4 x0 = *(const uint4*)(xp + 16 * ((2 * c + hb) & 7));
                const uint4 x1 = *(const uint4*)(xp + 16 * ((2 * c + 1 + hb) & 7));
                const int xw[8] = {(int)x0.x, (int)x0.y, (int)x0.z, (int)x0.w, (int)x1.x, (int)x1.y, (int)x1.z, (int)x1.w};
#ifdef GQ7_SKEL   // test hook: loads + x reads, no decode
                const Gq3Raw rr = gq6_raw<MF>(cur, c);
                const int s = (int)(rr.a ^ rr.b ^ rr.c) ^ xw[0] ^ xw[7];
#else
                int s;
                if constexpr (DV == 1) s = gq6_dot2<MF>(gq6_raw<MF>(cur, c), xw, T);
                else {
                    const int xw1[1][8] = {{xw[0], xw[1], xw[2], xw[3], xw[4], xw[5], xw[6], xw[7]}};
                    gq3_dot<MF, 1>(gq6_raw<MF>(cur, c), 0, xw1, sgrid, slut, &s);
                }
#endif
                v = fmaf((float)s, scv[c], v);
            }
            v *= __half2float(cur.d);
            if constexpr (LM) acc[0] += v;
            else {
                const int rg = g / GPR;
#pragma unroll
                for (int r = (32 * k) / GPR; r <= (32 * k + 31) / GPR; r++) acc[r] += rg == r ? v : 0.f;
            }
            cur = nxt;
            if constexpr (PD == 2) nxt = nx2;
        }
        if constexpr (LM) {   // LPR lanes per row (consecutive): fixed-order tree
            float a = acc[0];
#pragma unroll
            for (int off = LPR / 2; off; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
            if (lane % LPR == 0) {
                const int row = (gi * 8 + warp) * RB + lane / LPR;
                float* o = which ? out + (size_t)qc * D + row : out + (size_t)qc * 2 * INTER + mm * INTER + row;
                *o = a * gq3_fc(MF);
            }
        }
#pragma unroll
        for (int r = 0; r < (LM ? 0 : RB); r++) {
            float a = acc[r];
#pragma unroll
            for (int off = 16; off; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
            if (lane == 0) {
                const int row = (gi * 8 + warp) * RB + r;
                float* o = which ? out + (size_t)qc * D + row : out + (size_t)qc * 2 * INTER + mm * INTER + row;
                *o = a * gq3_fc(MF);
            }
        }
        cq = cqn;
        cd = cdn;
    }
}

// R = 1 on the R4s pool with the gq7 table blob; false when not covered (format / R)
// DVU / DVD: decode of gate / up and of down (1 = v2 tables, 0 = gq3 grid + sign LUT)
template <int MINB, int PD = 1, int ED = 0, int LM = 0, int DVU = 1, int DVD = 1, int UNR = 16>
inline bool gq7_launch(int which, int mf, const int8_t* xq, const float* xs, const int* ids, const int* dslot,
                       const uint8_t* pool, int s0, size_t xbytes, uint8_t xf, const uint8_t* grids,
                       const uint32_t* tabs, float* out, int R, cudaStream_t st) {
    if (R != 1 || !gq6_fmt_ok(mf)) return false;
    static int nblk[3][2] = {};
    const int K = which ? INTER : D, nxr = which ? TOPK : 1;
    const int smem = K + (K / 32) * 4;
    (void)nxr;
    const int fi = mf == XF_IQ2S ? 0 : mf == XF_IQ3XXS ? 1 : 2;
    auto go = [&](auto kern) {
        if (!nblk[fi][which]) {
            int dev, nsm, per = 0;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, kern, 256, smem);
            nblk[fi][which] = nsm * (per > 0 ? per : 1);
        }
        kern<<<nblk[fi][which], 256, smem, st>>>(xq, xs, which, ids, dslot, pool, s0, xbytes, xf, grids, tabs, out);
    };
    if (which) {
        if (mf == XF_IQ2S) go(k_moe_gq7<XF_IQ2S, INTER / 256, MINB, PD, ED, LM, DVD, UNR>);
        else if (mf == XF_IQ3XXS) go(k_moe_gq7<XF_IQ3XXS, INTER / 256, MINB, PD, ED, LM, DVD, UNR>);
        else go(k_moe_gq7<XF_IQ2XXS, INTER / 256, MINB, PD, ED, LM, DVD, UNR>);
    } else {
        if (mf == XF_IQ2S) go(k_moe_gq7<XF_IQ2S, D / 256, MINB, PD, ED, LM, DVU, UNR>);
        else if (mf == XF_IQ3XXS) go(k_moe_gq7<XF_IQ3XXS, D / 256, MINB, PD, ED, LM, DVU, UNR>);
        else go(k_moe_gq7<XF_IQ2XXS, D / 256, MINB, PD, ED, LM, DVU, UNR>);
    }
    return true;
}

}  // namespace dsv4
