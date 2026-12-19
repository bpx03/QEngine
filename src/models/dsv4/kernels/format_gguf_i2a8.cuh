#pragma once
// [d14-200-i2a-gq8] k_moe_gq8: the I2a round-2 candidate. gq7's structure (R4s pool layout with lane mapping 1,
// persistent blocks, one group = 128 weights per lane per step by 16-byte loads, next step loaded before the current
// decode, x staged per block in shared memory) generalised to R = 1..4 token rows: a unit = one distinct on-card
// expert of the pass with the NM token rows that chose it; the expert's bytes are read once per pass, the signed
// weight bytes of a sub-block are formed once and dotted with each token's x.
// Decode per matrix format: IQ2_S / IQ2_XXS v2 (nibble grid + PRMT from the constant value words, sign bits from
// conflict-free tables), IQ3_XXS v1 (1 KB grid + 128-entry sign LUT, PRMT select of g / -g; measured faster than the
// 16 KB signed grid in this structure). Int8-x class (k_q8x activations): integer dots exact, one fp32 rounding per
// sub-block product and fp32 sums in a fixed order (deterministic). Not bit-identical to k_moe_gg / k_moe_gq2.
// Pool layout: every matrix of the expert repacked by gq7_repack(mf, codes, d, N, K, codes, false, true) (lossless,
// same bytes, d array unchanged); formats IQ2_S, IQ3_XXS, IQ2_XXS (IQ3_S: not covered, caller keeps k_moe_gq2).
#include "format_gguf_i2a7.cuh"

namespace dsv4 {

// signed weight words (8 x 4 weights) of one sub-block + integer scale factors (f0: words 0-3, f1: words 4-7)
template <int MF, int DV>
__device__ __forceinline__ void gq8_w(const Gq3Raw& r, const void* tabs_s, const uint32_t* sgrid, const uint2* slut,
                                      uint32_t* w, int& f0, int& f1) {
    if constexpr (MF == XF_IQ2S) {
        const Gq6T<XF_IQ2S>& T = *(const Gq6T<XF_IQ2S>*)tabs_s;
        const uint32_t qh = r.c & 255, sc = (r.c >> 8) & 255;
        const uint32_t tE = (r.b << 2) & 0x3c3c3c3cu, tO = (r.b >> 2) & 0x3c3c3c3cu;
#pragma unroll
        for (int l = 0; l < 4; l++) {
            const uint32_t gi = __byte_perm(r.a, 0, 0x4440 | l) | (((qh >> (2 * l)) & 3u) << 8);
            const uint32_t sel = T.gn[gi] | *(const uint32_t*)((const uint8_t*)T.sl + __byte_perm(tE, 0, 0x4440 | l)) |
                                 *(const uint32_t*)((const uint8_t*)T.sh + __byte_perm(tO, 0, 0x4440 | l));
            w[2 * l] = __byte_perm(GQ6_P, GQ6_N, sel);
            w[2 * l + 1] = __byte_perm(GQ6_P, GQ6_N, sel >> 16);
        }
        f0 = 2 * (int)(sc & 15) + 1;
        f1 = 2 * (int)(sc >> 4) + 1;
    } else if constexpr (MF == XF_IQ2XXS) {
        const Gq6T<XF_IQ2XXS>& T = *(const Gq6T<XF_IQ2XXS>*)tabs_s;
#pragma unroll
        for (int l = 0; l < 4; l++) {
            const uint32_t sel = T.gn[__byte_perm(r.a, 0, 0x4440 | l)] | T.sp[(r.b >> (7 * l)) & 127];
            w[2 * l] = __byte_perm(GQ6_P, GQ6_N, sel);
            w[2 * l + 1] = __byte_perm(GQ6_P, GQ6_N, sel >> 16);
        }
        f0 = f1 = 2 * (int)(r.b >> 28) + 1;
    } else if constexpr (DV == 1) {   // IQ3_XXS, signed grid
        const Gq6T<XF_IQ3XXS>& T = *(const Gq6T<XF_IQ3XXS>*)tabs_s;
#pragma unroll
        for (int l = 0; l < 4; l++) {
            const uint32_t v7 = (r.c >> (7 * l)) & 127u, s8 = v7 | ((__popc(v7) & 1u) << 7);
            const uint32_t q = l < 2 ? r.a : r.b;
            w[2 * l] = T.sg[(__byte_perm(q, 0, 0x4440 | (2 * (l & 1))) << 4) | (s8 & 15u)];
            w[2 * l + 1] = T.sg[(__byte_perm(q, 0, 0x4440 | (2 * (l & 1) + 1)) << 4) | (s8 >> 4)];
        }
        f0 = f1 = 2 * (int)(r.c >> 28) + 1;
    } else {   // IQ3_XXS, gq3 grid + sign LUT
#pragma unroll
        for (int l = 0; l < 4; l++) {
            const uint32_t q = l < 2 ? r.a : r.b;
            const uint32_t g0 = sgrid[(q >> (16 * (l & 1))) & 255], g1 = sgrid[(q >> (16 * (l & 1) + 8)) & 255];
            const uint2 sel = slut[(r.c >> (7 * l)) & 127];
            w[2 * l] = (uint32_t)gq3_sw(g0, sel.x);
            w[2 * l + 1] = (uint32_t)gq3_sw(g1, sel.y);
        }
        f0 = f1 = 2 * (int)(r.c >> 28) + 1;
    }
}

template <int MF, int NBK, int MINB, int DV, int NM, int WL = 0, int EQ = 1, int PD = 1, int UNR = 1>
__global__ void __launch_bounds__(256, MINB) k_moe_gq8(const int8_t* xq, const float* xs, int which, const int* ids,
                                                        const int* dslot, const uint8_t* pool, int s0, size_t xbytes,
                                                        uint8_t xfmt, const uint8_t* grids, const uint32_t* tabs,
                                                        float* out, int R) {
    constexpr int K = NBK * 256, GPR = 2 * NBK, RB = gq6_rb(NBK), NG = RB * GPR, KG = NG / 32, CB = gg_cb(MF);
    constexpr int IB = RB * NBK * CB, SEG = 32 * gq7_gb(MF), LPR = GPR / KG;
    static_assert(NG % 32 == 0 && IB == KG * SEG && GPR % KG == 0, "geometry");
    constexpr bool TB = MF != XF_IQ3XXS || DV == 1;   // decode from the v2 tables
    extern __shared__ __align__(16) uint8_t dsm[];      // x int8 [NM][K] (pieces rotated) | scales float [NM][K / 32]
    using TT = std::conditional_t<TB, Gq6T<MF>, Gq6None>;
    __shared__ __align__(16) TT T;
    __shared__ __align__(16) uint32_t sgrid[TB ? 1 : gg_grid_bytes(MF) / 4];
    __shared__ uint2 slut[TB ? 1 : gq3_s7<MF> ? 128 : 256];
    int8_t* sx = (int8_t*)dsm;
    float* ssc = (float*)(dsm + NM * K);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    // units: the distinct on-card experts of the pass in first-choice order (per warp, no barrier)
    const int nq = R * TOPK;
    const int eq = lane < nq ? ids[lane] : -1;
    const int slq = lane < nq ? dslot[eq] : -1;
    bool first = slq >= 0;
    for (int p = 0; p < nq; p++) {
        const int ep = __shfl_sync(0xffffffffu, eq, p);
        if (p < lane && ep == eq) first = false;
    }
    const unsigned onm = __ballot_sync(0xffffffffu, first);
    const int nu = __popc(onm);
    const int NRm = which ? D : INTER, nmat = which ? 1 : 2, nsm_ = NRm / (8 * RB), nsi = nu * nmat * nsm_;
    MatView mv0[3];
    expert_views((XFmt)xfmt, nullptr, mv0);
    const size_t oqa = (size_t)mv0[which ? 2 : 0].q, osa = (size_t)mv0[which ? 2 : 0].s;
    const size_t oqb = (size_t)mv0[1].q, osb = (size_t)mv0[1].s;
    auto lead = [&](int u) { return (int)__fns(onm, 0, u + 1); };   // first choice (lane) of unit u
    auto tmask = [&](int u) {   // the choices of unit u's expert (bit q)
        const int e = __shfl_sync(0xffffffffu, eq, lead(u));
        return __ballot_sync(0xffffffffu, lane < nq && eq == e);
    };
    auto ptrs = [&](int si, const uint8_t*& cq, const __half*& cd) {
        const int u = si / (nmat * nsm_), mm = si / nsm_ % nmat, gi = si % nsm_;
        const int sl = __shfl_sync(0xffffffffu, slq, lead(u));
        const uint8_t* eb = pool + (size_t)(sl - s0) * xbytes;
        cq = eb + (mm ? oqb : oqa) + (size_t)gi * 8 * IB + (size_t)warp * (WL ? KG : 1) * SEG;
        cd = (const __half*)(eb + (mm ? osb : osa)) + ((size_t)gi * 8 + warp) * RB * NBK;
    };
    auto dof = [&](int k) { const int g = lane * KG + k; return (g / GPR) * NBK + (g % GPR) / 2; };
    const uint8_t* cq = pool;
    const __half* cd = (const __half*)pool;
    Gq6G<MF> cur, nxt, nx2;   // PD 2: nx2 = two steps ahead
    // EQ: the same number of super-items per block (the last round full): ipb = ceil(nsi / grid), stride nbe
    const int ipb = (nsi + gridDim.x - 1) / gridDim.x, nbe = EQ ? (nsi + ipb - 1) / ipb : (int)gridDim.x;
    const int si0 = (int)blockIdx.x < nbe ? (int)blockIdx.x : nsi;   // blocks past nbe: no work
    if (si0 < nsi) {   // first loads before the prologue
        ptrs(si0, cq, cd);
        gq7_ld<MF>(cq, cd + dof(0), lane, cur);
        if constexpr (PD == 2) gq7_ld<MF>(cq + (size_t)(WL ? 1 : 8) * SEG, cd + dof(1), lane, nxt);
    }
    auto stage = [&](unsigned tm) {   // block-wide: x rows of the unit's tokens (pieces rotated) + scales
        const int n = __popc(tm);
        for (int i = threadIdx.x; i < n * (K / 16); i += blockDim.x) {
            const int m = i / (K / 16), w = i % (K / 16), p = w >> 3, j = w & 7;
            const int q = (int)__fns(tm, 0, m + 1), xr = which ? q : q / TOPK;
            *(uint4*)(sx + (size_t)m * K + 128 * p + 16 * ((j + p) & 7)) = __ldg((const uint4*)(xq + (size_t)xr * K) + w);
        }
        for (int i = threadIdx.x; i < n * (K / 32); i += blockDim.x) {
            const int m = i / (K / 32), w = i % (K / 32);
            const int q = (int)__fns(tm, 0, m + 1), xr = which ? q : q / TOPK;
            ssc[(size_t)m * (K / 32) + w] = __ldg(xs + (size_t)xr * (K / 32) + w);
        }
    };
    // the staged x rows' signature: gate / up = the token rows (bit q / TOPK), down = the choices (bit q)
    auto xsig = [&](unsigned tm) {
        if (which) return tm;
        unsigned r = 0;
        for (unsigned m = tm; m; m &= m - 1) r |= 1u << ((__ffs(m) - 1) / TOPK);
        return r;
    };
    unsigned ssig = 0xffffffffu;   // (no valid signature has all bits: nq <= 24)
    if (si0 < nsi) {
        const unsigned tm0 = tmask(si0 / (nmat * nsm_));
        ssig = xsig(tm0);
        stage(tm0);
    }
    if constexpr (TB) {
        const uint4* src = (const uint4*)(tabs + gq7_toff(MF));
        for (int i = threadIdx.x; i < (int)sizeof(Gq6T<MF>) / 16; i += blockDim.x) ((uint4*)&T)[i] = __ldg(src + i);
        __syncthreads();
    } else
        gq3_load<MF>(grids, sgrid, slut);   // ends with __syncthreads
    for (int si = si0; si < nsi; si += nbe) {
        const int u = si / (nmat * nsm_), mm = si / nsm_ % nmat, gi = si % nsm_;
        const unsigned tm = tmask(u);
        const int nm = __popc(tm);
        if (xsig(tm) != ssig) {   // block-uniform
            __syncthreads();
            stage(tm);
            ssig = xsig(tm);
            __syncthreads();
        }
        const uint8_t* cqn = cq;
        const __half* cdn = cd;
        const bool more = si + nbe < nsi;
        if (more) ptrs(si + nbe, cqn, cdn);
        float acc[NM];
#pragma unroll
        for (int m = 0; m < NM; m++) acc[m] = 0.f;
#pragma unroll UNR
        for (int k = 0; k < KG; k++) {
            {
                Gq6G<MF>& dst = PD == 2 ? nx2 : nxt;
                if (k + PD < KG) gq7_ld<MF>(cq + (size_t)(k + PD) * (WL ? 1 : 8) * SEG, cd + dof(k + PD), lane, dst);
                else if (more) gq7_ld<MF>(cqn + (size_t)(k + PD - KG) * (WL ? 1 : 8) * SEG, cdn + dof(k + PD - KG), lane, dst);
            }
            const int hb = (lane * KG + k) % GPR;
            float v[NM];
#pragma unroll
            for (int m = 0; m < NM; m++) v[m] = 0.f;
#pragma unroll
            for (int c = 0; c < 4; c++) {
                uint32_t w[8];
                int f0, f1;
                gq8_w<MF, DV>(gq6_raw<MF>(cur, c), &T, sgrid, slut, w, f0, f1);
#pragma unroll
                for (int m = 0; m < NM; m++) {
                    if (m >= nm) break;
                    const int8_t* xp = sx + (size_t)m * K + 128 * hb;
                    const uint4 x0 = *(const uint4*)(xp + 16 * ((2 * c + hb) & 7));
                    const uint4 x1 = *(const uint4*)(xp + 16 * ((2 * c + 1 + hb) & 7));
                    int sa = __dp4a((int)w[0], (int)x0.x, 0);
                    sa = __dp4a((int)w[1], (int)x0.y, sa);
                    sa = __dp4a((int)w[2], (int)x0.z, sa);
                    sa = __dp4a((int)w[3], (int)x0.w, sa);
                    int sb = __dp4a((int)w[4], (int)x1.x, 0);
                    sb = __dp4a((int)w[5], (int)x1.y, sb);
                    sb = __dp4a((int)w[6], (int)x1.z, sb);
                    sb = __dp4a((int)w[7], (int)x1.w, sb);
                    const float sc = ssc[(size_t)m * (K / 32) + 4 * hb + c];
                    v[m] = fmaf((float)(sa * f0 + sb * f1), sc, v[m]);
                }
            }
            const float d = __half2float(cur.d);
#pragma unroll
            for (int m = 0; m < NM; m++) acc[m] = fmaf(v[m], d, acc[m]);
            cur = nxt;
            if constexpr (PD == 2) nxt = nx2;
        }
#pragma unroll
        for (int m = 0; m < NM; m++) {
            if (m >= nm) break;
            float a = acc[m];
#pragma unroll
            for (int off = LPR / 2; off; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
            if (lane % LPR == 0) {
                const int q = (int)__fns(tm, 0, m + 1), row = (gi * 8 + warp) * RB + lane / LPR;
                float* o = which ? out + (size_t)q * D + row : out + (size_t)q * 2 * INTER + mm * INTER + row;
                *o = a * gq3_fc(MF);
            }
        }
        cq = cqn;
        cd = cdn;
    }
}

// [d14-200-i2a-gq10] gq8 without register moves of in-flight loads: gq8's `cur = nxt` at the end of each step (the
// k loop is not unrolled) is a MOV of registers whose loads are still in flight, so every step waited for the next
// step's loads (ncu: the top long_scoreboard stall is the PRMT that moves nxt.d). gq10 unrolls the item's KG steps
// with two buffers in static ping-pong roles (KG odd: the start buffer alternates per item).
template <int MF, int NBK, int MINB, int DV, int NM>
__global__ void __launch_bounds__(256, MINB) k_moe_gq10(const int8_t* xq, const float* xs, int which, const int* ids,
                                                        const int* dslot, const uint8_t* pool, int s0, size_t xbytes,
                                                        uint8_t xfmt, const uint8_t* grids, const uint32_t* tabs,
                                                        float* out, int R) {
    constexpr int K = NBK * 256, GPR = 2 * NBK, RB = gq6_rb(NBK), NG = RB * GPR, KG = NG / 32, CB = gg_cb(MF);
    constexpr int IB = RB * NBK * CB, SEG = 32 * gq7_gb(MF), LPR = GPR / KG;
    static_assert(NG % 32 == 0 && IB == KG * SEG && GPR % KG == 0, "geometry");
    constexpr bool TB = MF != XF_IQ3XXS || DV == 1;   // decode from the v2 tables
    extern __shared__ __align__(16) uint8_t dsm[];      // x int8 [NM][K] (pieces rotated) | scales float [NM][K / 32]
    using TT = std::conditional_t<TB, Gq6T<MF>, Gq6None>;
    __shared__ __align__(16) TT T;
    __shared__ __align__(16) uint32_t sgrid[TB ? 1 : gg_grid_bytes(MF) / 4];
    __shared__ uint2 slut[TB ? 1 : gq3_s7<MF> ? 128 : 256];
    int8_t* sx = (int8_t*)dsm;
    float* ssc = (float*)(dsm + NM * K);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    // units: the distinct on-card experts of the pass in first-choice order (per warp, no barrier)
    const int nq = R * TOPK;
    const int eq = lane < nq ? ids[lane] : -1;
    const int slq = lane < nq ? dslot[eq] : -1;
    bool first = slq >= 0;
    for (int p = 0; p < nq; p++) {
        const int ep = __shfl_sync(0xffffffffu, eq, p);
        if (p < lane && ep == eq) first = false;
    }
    const unsigned onm = __ballot_sync(0xffffffffu, first);
    const int nu = __popc(onm);
    const int NRm = which ? D : INTER, nmat = which ? 1 : 2, nsm_ = NRm / (8 * RB), nsi = nu * nmat * nsm_;
    MatView mv0[3];
    expert_views((XFmt)xfmt, nullptr, mv0);
    const size_t oqa = (size_t)mv0[which ? 2 : 0].q, osa = (size_t)mv0[which ? 2 : 0].s;
    const size_t oqb = (size_t)mv0[1].q, osb = (size_t)mv0[1].s;
    auto lead = [&](int u) { return (int)__fns(onm, 0, u + 1); };   // first choice (lane) of unit u
    auto tmask = [&](int u) {   // the choices of unit u's expert (bit q)
        const int e = __shfl_sync(0xffffffffu, eq, lead(u));
        return __ballot_sync(0xffffffffu, lane < nq && eq == e);
    };
    auto ptrs = [&](int si, const uint8_t*& cq, const __half*& cd) {
        const int u = si / (nmat * nsm_), mm = si / nsm_ % nmat, gi = si % nsm_;
        const int sl = __shfl_sync(0xffffffffu, slq, lead(u));
        const uint8_t* eb = pool + (size_t)(sl - s0) * xbytes;
        cq = eb + (mm ? oqb : oqa) + (size_t)gi * 8 * IB + (size_t)warp * 1 * SEG;
        cd = (const __half*)(eb + (mm ? osb : osa)) + ((size_t)gi * 8 + warp) * RB * NBK;
    };
    auto dof = [&](int k) { const int g = lane * KG + k; return (g / GPR) * NBK + (g % GPR) / 2; };
    const uint8_t* cq = pool;
    const __half* cd = (const __half*)pool;
    Gq6G<MF> bA, bB;   // ping-pong: the roles are static in the unrolled item body (no moves of in-flight registers)
    // EQ: the same number of super-items per block (the last round full): ipb = ceil(nsi / grid), stride nbe
    const int nbe = gridDim.x;
    const int si0 = (int)blockIdx.x < nbe ? (int)blockIdx.x : nsi;   // blocks past nbe: no work
    if (si0 < nsi) {   // first loads before the prologue
        ptrs(si0, cq, cd);
        gq7_ld<MF>(cq, cd + dof(0), lane, bA);
    }
    auto stage = [&](unsigned tm) {   // block-wide: x rows of the unit's tokens (pieces rotated) + scales
        const int n = __popc(tm);
        for (int i = threadIdx.x; i < n * (K / 16); i += blockDim.x) {
            const int m = i / (K / 16), w = i % (K / 16), p = w >> 3, j = w & 7;
            const int q = (int)__fns(tm, 0, m + 1), xr = which ? q : q / TOPK;
            *(uint4*)(sx + (size_t)m * K + 128 * p + 16 * ((j + p) & 7)) = __ldg((const uint4*)(xq + (size_t)xr * K) + w);
        }
        for (int i = threadIdx.x; i < n * (K / 32); i += blockDim.x) {
            const int m = i / (K / 32), w = i % (K / 32);
            const int q = (int)__fns(tm, 0, m + 1), xr = which ? q : q / TOPK;
            ssc[(size_t)m * (K / 32) + w] = __ldg(xs + (size_t)xr * (K / 32) + w);
        }
    };
    // the staged x rows' signature: gate / up = the token rows (bit q / TOPK), down = the choices (bit q)
    auto xsig = [&](unsigned tm) {
        if (which) return tm;
        unsigned r = 0;
        for (unsigned m = tm; m; m &= m - 1) r |= 1u << ((__ffs(m) - 1) / TOPK);
        return r;
    };
    unsigned ssig = 0xffffffffu;   // (no valid signature has all bits: nq <= 24)
    if (si0 < nsi) {
        const unsigned tm0 = tmask(si0 / (nmat * nsm_));
        ssig = xsig(tm0);
        stage(tm0);
    }
    if constexpr (TB) {
        const uint4* src = (const uint4*)(tabs + gq7_toff(MF));
        for (int i = threadIdx.x; i < (int)sizeof(Gq6T<MF>) / 16; i += blockDim.x) ((uint4*)&T)[i] = __ldg(src + i);
        __syncthreads();
    } else
        gq3_load<MF>(grids, sgrid, slut);   // ends with __syncthreads
    // one item; the item's step k uses buffer (k even ? P : Q) and loads the following step into the other one
    auto item = [&](int si, Gq6G<MF>& P, Gq6G<MF>& Q) {
        const int u = si / (nmat * nsm_), mm = si / nsm_ % nmat, gi = si % nsm_;
        const unsigned tm = tmask(u);
        const int nm = __popc(tm);
        if (xsig(tm) != ssig) {   // block-uniform
            __syncthreads();
            stage(tm);
            ssig = xsig(tm);
            __syncthreads();
        }
        const uint8_t* cqn = cq;
        const __half* cdn = cd;
        const bool more = si + nbe < nsi;
        if (more) ptrs(si + nbe, cqn, cdn);
        float acc[NM];
#pragma unroll
        for (int m = 0; m < NM; m++) acc[m] = 0.f;
#pragma unroll
        for (int k = 0; k < KG; k++) {
            Gq6G<MF>& cur = (k & 1) ? Q : P;
            Gq6G<MF>& nx = (k & 1) ? P : Q;
            if (k + 1 < KG) gq7_ld<MF>(cq + (size_t)(k + 1) * 8 * SEG, cd + dof(k + 1), lane, nx);
            else if (more) gq7_ld<MF>(cqn, cdn + dof(0), lane, nx);
            const int hb = (lane * KG + k) % GPR;
            float v[NM];
#pragma unroll
            for (int m = 0; m < NM; m++) v[m] = 0.f;
#pragma unroll
            for (int c = 0; c < 4; c++) {
                uint32_t w[8];
                int f0, f1;
                gq8_w<MF, DV>(gq6_raw<MF>(cur, c), &T, sgrid, slut, w, f0, f1);
#pragma unroll
                for (int m = 0; m < NM; m++) {
                    if (m >= nm) break;
                    const int8_t* xp = sx + (size_t)m * K + 128 * hb;
                    const uint4 x0 = *(const uint4*)(xp + 16 * ((2 * c + hb) & 7));
                    const uint4 x1 = *(const uint4*)(xp + 16 * ((2 * c + 1 + hb) & 7));
                    int sa = __dp4a((int)w[0], (int)x0.x, 0);
                    sa = __dp4a((int)w[1], (int)x0.y, sa);
                    sa = __dp4a((int)w[2], (int)x0.z, sa);
                    sa = __dp4a((int)w[3], (int)x0.w, sa);
                    int sb = __dp4a((int)w[4], (int)x1.x, 0);
                    sb = __dp4a((int)w[5], (int)x1.y, sb);
                    sb = __dp4a((int)w[6], (int)x1.z, sb);
                    sb = __dp4a((int)w[7], (int)x1.w, sb);
                    const float sc = ssc[(size_t)m * (K / 32) + 4 * hb + c];
                    v[m] = fmaf((float)(sa * f0 + sb * f1), sc, v[m]);
                }
            }
            const float d = __half2float(cur.d);
#pragma unroll
            for (int m = 0; m < NM; m++) acc[m] = fmaf(v[m], d, acc[m]);
        }
#pragma unroll
        for (int m = 0; m < NM; m++) {
            if (m >= nm) break;
            float a = acc[m];
#pragma unroll
            for (int off = LPR / 2; off; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
            if (lane % LPR == 0) {
                const int q = (int)__fns(tm, 0, m + 1), row = (gi * 8 + warp) * RB + lane / LPR;
                float* o = which ? out + (size_t)q * D + row : out + (size_t)q * 2 * INTER + mm * INTER + row;
                *o = a * gq3_fc(MF);
            }
        }
        cq = cqn;
        cd = cdn;
    };
    // KG odd: the next item's first step lands in the other buffer, so the start buffer alternates per item
    for (int si = si0; si < nsi; si += nbe) {
        item(si, bA, bB);
        if constexpr (KG % 2 == 1) {
            si += nbe;
            if (si >= nsi) break;
            item(si, bB, bA);
        }
    }
}

template <int NM, int MINB, int DVD>
inline void gq10_launch_nm(int which, int mf, const int8_t* xq, const float* xs, const int* ids, const int* dslot,
                           const uint8_t* pool, int s0, size_t xbytes, uint8_t xf, const uint8_t* grids,
                           const uint32_t* tabs, float* out, int R, cudaStream_t st) {
    static int nblk[3][2] = {};
    const int K = which ? INTER : D;
    const int smem = NM * (K + (K / 32) * 4);
    const int fi = mf == XF_IQ2S ? 0 : mf == XF_IQ3XXS ? 1 : 2;
    auto go = [&](auto kern) {
        if (!nblk[fi][which]) {
            int dev, nsm, per = 0;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, kern, 256, smem);
            nblk[fi][which] = nsm * (per > 0 ? per : 1);
        }
        kern<<<nblk[fi][which], 256, smem, st>>>(xq, xs, which, ids, dslot, pool, s0, xbytes, xf, grids, tabs, out, R);
    };
    if (which) {
        if (mf == XF_IQ2S) go(k_moe_gq10<XF_IQ2S, INTER / 256, MINB, 1, NM>);
        else if (mf == XF_IQ3XXS) go(k_moe_gq10<XF_IQ3XXS, INTER / 256, MINB, DVD, NM>);
        else go(k_moe_gq10<XF_IQ2XXS, INTER / 256, MINB, 1, NM>);
    } else {
        if (mf == XF_IQ2S) go(k_moe_gq10<XF_IQ2S, D / 256, MINB, 1, NM>);
        else if (mf == XF_IQ3XXS) go(k_moe_gq10<XF_IQ3XXS, D / 256, MINB, DVD, NM>);
        else go(k_moe_gq10<XF_IQ2XXS, D / 256, MINB, 1, NM>);
    }
}
template <int MINB = 2, int DVD = 0>
inline bool gq10_launch(int which, int mf, const int8_t* xq, const float* xs, const int* ids, const int* dslot,
                        const uint8_t* pool, int s0, size_t xbytes, uint8_t xf, const uint8_t* grids,
                        const uint32_t* tabs, float* out, int R, cudaStream_t st) {
    if (R < 1 || R > 4 || !gq6_fmt_ok(mf)) return false;
    if (R == 1) gq10_launch_nm<1, MINB, DVD>(which, mf, xq, xs, ids, dslot, pool, s0, xbytes, xf, grids, tabs, out, R, st);
    else if (R == 2) gq10_launch_nm<2, MINB, DVD>(which, mf, xq, xs, ids, dslot, pool, s0, xbytes, xf, grids, tabs, out, R, st);
    else gq10_launch_nm<4, MINB, DVD>(which, mf, xq, xs, ids, dslot, pool, s0, xbytes, xf, grids, tabs, out, R, st);
    return true;
}

// [d14-200-i2a-gq9] gq8 with PD steps in flight per warp: the gq8 load skeleton sat at 1.21x with one 1.3-KB step
// per warp in flight (more resident warps always helped, equal rounds per block did not): the bytes in flight per SM
// are the limit. The block's (super-item, step) sequence is one flat stream t = item x KG + k; the loads of step
// t + PD go out before step t is decoded, through a ring of PD + 1 register sets (static indices: the stream loop is
// unrolled PD + 1 times). Item boundaries (x restaging, row sums) are block-uniform points of the stream.
template <int MF, int NBK, int MINB, int DV, int NM, int PD>
__global__ void __launch_bounds__(256, MINB) k_moe_gq9(const int8_t* xq, const float* xs, int which, const int* ids,
                                                        const int* dslot, const uint8_t* pool, int s0, size_t xbytes,
                                                        uint8_t xfmt, const uint8_t* grids, const uint32_t* tabs,
                                                        float* out, int R) {
    constexpr int K = NBK * 256, GPR = 2 * NBK, RB = gq6_rb(NBK), NG = RB * GPR, KG = NG / 32, CB = gg_cb(MF);
    constexpr int IB = RB * NBK * CB, SEG = 32 * gq7_gb(MF), LPR = GPR / KG;
    static_assert(NG % 32 == 0 && IB == KG * SEG && GPR % KG == 0, "geometry");
    constexpr bool TB = MF != XF_IQ3XXS || DV == 1;
    extern __shared__ __align__(16) uint8_t dsm[];
    using TT = std::conditional_t<TB, Gq6T<MF>, Gq6None>;
    __shared__ __align__(16) TT T;
    __shared__ __align__(16) uint32_t sgrid[TB ? 1 : gg_grid_bytes(MF) / 4];
    __shared__ uint2 slut[TB ? 1 : gq3_s7<MF> ? 128 : 256];
    int8_t* sx = (int8_t*)dsm;
    float* ssc = (float*)(dsm + NM * K);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nq = R * TOPK;
    const int eq = lane < nq ? ids[lane] : -1;
    const int slq = lane < nq ? dslot[eq] : -1;
    bool first = slq >= 0;
    for (int p = 0; p < nq; p++) {
        const int ep = __shfl_sync(0xffffffffu, eq, p);
        if (p < lane && ep == eq) first = false;
    }
    const unsigned onm = __ballot_sync(0xffffffffu, first);
    const int nu = __popc(onm);
    const int NRm = which ? D : INTER, nmat = which ? 1 : 2, nsm_ = NRm / (8 * RB), nsi = nu * nmat * nsm_;
    MatView mv0[3];
    expert_views((XFmt)xfmt, nullptr, mv0);
    const size_t oqa = (size_t)mv0[which ? 2 : 0].q, osa = (size_t)mv0[which ? 2 : 0].s;
    const size_t oqb = (size_t)mv0[1].q, osb = (size_t)mv0[1].s;
    auto lead = [&](int u) { return (int)__fns(onm, 0, u + 1); };
    auto tmask = [&](int u) {
        const int e = __shfl_sync(0xffffffffu, eq, lead(u));
        return __ballot_sync(0xffffffffu, lane < nq && eq == e);
    };
    auto dof = [&](int k) { const int g = lane * KG + k; return (g / GPR) * NBK + (g % GPR) / 2; };
    const int si0 = blockIdx.x, nbe = gridDim.x;
    const int nit = si0 < nsi ? (nsi - 1 - si0) / nbe + 1 : 0, Tn = nit * KG;
    auto ldt = [&](int t, Gq6G<MF>& b) {   // stream step t -> its loads
        if (t >= Tn) return;
        const int si = si0 + (t / KG) * nbe, k = t % KG;
        const int u = si / (nmat * nsm_), mm = si / nsm_ % nmat, gi = si % nsm_;
        const int sl = __shfl_sync(0xffffffffu, slq, lead(u));
        const uint8_t* eb = pool + (size_t)(sl - s0) * xbytes;
        const uint8_t* cq = eb + (mm ? oqb : oqa) + (size_t)gi * 8 * IB + (size_t)warp * SEG + (size_t)k * 8 * SEG;
        const __half* cd = (const __half*)(eb + (mm ? osb : osa)) + ((size_t)gi * 8 + warp) * RB * NBK;
        gq7_ld<MF>(cq, cd + dof(k), lane, b);
    };
    Gq6G<MF> buf[PD + 1];
#pragma unroll
    for (int j = 0; j < PD; j++) ldt(j, buf[j]);   // before the prologue
    auto stage = [&](unsigned tm) {
        const int n = __popc(tm);
        for (int i = threadIdx.x; i < n * (K / 16); i += blockDim.x) {
            const int m = i / (K / 16), w = i % (K / 16), p = w >> 3, j = w & 7;
            const int q = (int)__fns(tm, 0, m + 1), xr = which ? q : q / TOPK;
            *(uint4*)(sx + (size_t)m * K + 128 * p + 16 * ((j + p) & 7)) = __ldg((const uint4*)(xq + (size_t)xr * K) + w);
        }
        for (int i = threadIdx.x; i < n * (K / 32); i += blockDim.x) {
            const int m = i / (K / 32), w = i % (K / 32);
            const int q = (int)__fns(tm, 0, m + 1), xr = which ? q : q / TOPK;
            ssc[(size_t)m * (K / 32) + w] = __ldg(xs + (size_t)xr * (K / 32) + w);
        }
    };
    int su = -1;
    if (Tn) {
        su = si0 / (nmat * nsm_);
        stage(tmask(su));
    }
    if constexpr (TB) {
        const uint4* src = (const uint4*)(tabs + gq7_toff(MF));
        for (int i = threadIdx.x; i < (int)sizeof(Gq6T<MF>) / 16; i += blockDim.x) ((uint4*)&T)[i] = __ldg(src + i);
        __syncthreads();
    } else
        gq3_load<MF>(grids, sgrid, slut);   // ends with __syncthreads
    float acc[NM];
    unsigned tm = 0;
    int nm = 0, mm = 0, gi = 0;
    for (int t0 = 0; t0 < Tn; t0 += PD + 1) {
#pragma unroll
        for (int j = 0; j <= PD; j++) {
            const int t = t0 + j;
            if (t >= Tn) break;   // block-uniform
            ldt(t + PD, buf[(j + PD) % (PD + 1)]);
            const int k = t % KG;
            if (k == 0) {   // item start (block-uniform)
                const int si = si0 + (t / KG) * nbe, u = si / (nmat * nsm_);
                mm = si / nsm_ % nmat;
                gi = si % nsm_;
                tm = tmask(u);
                nm = __popc(tm);
                if (u != su) {
                    __syncthreads();
                    stage(tm);
                    su = u;
                    __syncthreads();
                }
#pragma unroll
                for (int m = 0; m < NM; m++) acc[m] = 0.f;
            }
            const Gq6G<MF>& cur = buf[j];
            const int hb = (lane * KG + k) % GPR;
            float v[NM];
#pragma unroll
            for (int m = 0; m < NM; m++) v[m] = 0.f;
#pragma unroll
            for (int c = 0; c < 4; c++) {
                uint32_t w[8];
                int f0, f1;
#ifdef GQ9_SKEL
                { const Gq3Raw rr = gq6_raw<MF>(cur, c); for (int i = 0; i < 8; i++) w[i] = rr.a ^ (rr.b << i) ^ rr.c; f0 = f1 = 1; }
#else
                gq8_w<MF, DV>(gq6_raw<MF>(cur, c), &T, sgrid, slut, w, f0, f1);
#endif
#pragma unroll
                for (int m = 0; m < NM; m++) {
                    if (m >= nm) break;
                    const int8_t* xp = sx + (size_t)m * K + 128 * hb;
                    const uint4 x0 = *(const uint4*)(xp + 16 * ((2 * c + hb) & 7));
                    const uint4 x1 = *(const uint4*)(xp + 16 * ((2 * c + 1 + hb) & 7));
                    int sa = __dp4a((int)w[0], (int)x0.x, 0);
                    sa = __dp4a((int)w[1], (int)x0.y, sa);
                    sa = __dp4a((int)w[2], (int)x0.z, sa);
                    sa = __dp4a((int)w[3], (int)x0.w, sa);
                    int sb = __dp4a((int)w[4], (int)x1.x, 0);
                    sb = __dp4a((int)w[5], (int)x1.y, sb);
                    sb = __dp4a((int)w[6], (int)x1.z, sb);
                    sb = __dp4a((int)w[7], (int)x1.w, sb);
                    const float sc = ssc[(size_t)m * (K / 32) + 4 * hb + c];
                    v[m] = fmaf((float)(sa * f0 + sb * f1), sc, v[m]);
                }
            }
            const float d = __half2float(cur.d);
#pragma unroll
            for (int m = 0; m < NM; m++) acc[m] = fmaf(v[m], d, acc[m]);
            if (k == KG - 1) {   // item end: rows of this warp's sub-item
#pragma unroll
                for (int m = 0; m < NM; m++) {
                    if (m >= nm) break;
                    float a = acc[m];
#pragma unroll
                    for (int off = LPR / 2; off; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
                    if (lane % LPR == 0) {
                        const int q = (int)__fns(tm, 0, m + 1), row = (gi * 8 + warp) * RB + lane / LPR;
                        float* o = which ? out + (size_t)q * D + row : out + (size_t)q * 2 * INTER + mm * INTER + row;
                        *o = a * gq3_fc(MF);
                    }
                }
            }
        }
    }
}
template <int NM, int MINB, int DVD, int PD>
inline void gq9_launch_nm(int which, int mf, const int8_t* xq, const float* xs, const int* ids, const int* dslot,
                          const uint8_t* pool, int s0, size_t xbytes, uint8_t xf, const uint8_t* grids,
                          const uint32_t* tabs, float* out, int R, cudaStream_t st) {
    static int nblk[3][2] = {};
    const int K = which ? INTER : D;
    const int smem = NM * (K + (K / 32) * 4);
    const int fi = mf == XF_IQ2S ? 0 : mf == XF_IQ3XXS ? 1 : 2;
    auto go = [&](auto kern) {
        if (!nblk[fi][which]) {
            int dev, nsm, per = 0;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, kern, 256, smem);
            nblk[fi][which] = nsm * (per > 0 ? per : 1);
        }
        kern<<<nblk[fi][which], 256, smem, st>>>(xq, xs, which, ids, dslot, pool, s0, xbytes, xf, grids, tabs, out, R);
    };
    if (which) {
        if (mf == XF_IQ2S) go(k_moe_gq9<XF_IQ2S, INTER / 256, MINB, 1, NM, PD>);
        else if (mf == XF_IQ3XXS) go(k_moe_gq9<XF_IQ3XXS, INTER / 256, MINB, DVD, NM, PD>);
        else go(k_moe_gq9<XF_IQ2XXS, INTER / 256, MINB, 1, NM, PD>);
    } else {
        if (mf == XF_IQ2S) go(k_moe_gq9<XF_IQ2S, D / 256, MINB, 1, NM, PD>);
        else if (mf == XF_IQ3XXS) go(k_moe_gq9<XF_IQ3XXS, D / 256, MINB, DVD, NM, PD>);
        else go(k_moe_gq9<XF_IQ2XXS, D / 256, MINB, 1, NM, PD>);
    }
}
template <int MINB = 2, int PD = 2, int DVD = 0>
inline bool gq9_launch(int which, int mf, const int8_t* xq, const float* xs, const int* ids, const int* dslot,
                       const uint8_t* pool, int s0, size_t xbytes, uint8_t xf, const uint8_t* grids,
                       const uint32_t* tabs, float* out, int R, cudaStream_t st) {
    if (R < 1 || R > 4 || !gq6_fmt_ok(mf)) return false;
    if (R == 1) gq9_launch_nm<1, MINB, DVD, PD>(which, mf, xq, xs, ids, dslot, pool, s0, xbytes, xf, grids, tabs, out, R, st);
    else if (R == 2) gq9_launch_nm<2, MINB, DVD, PD>(which, mf, xq, xs, ids, dslot, pool, s0, xbytes, xf, grids, tabs, out, R, st);
    else gq9_launch_nm<4, MINB, DVD, PD>(which, mf, xq, xs, ids, dslot, pool, s0, xbytes, xf, grids, tabs, out, R, st);
    return true;
}

// the pool must hold the matrices in R4s lane mapping 1 (gq8_repack); tabs = the gq7_tables_host blob on the card,
// grids = gg_grids_upload's copy. Returns false when not covered (format IQ3_S, or R outside 1 .. MAXR): the caller
// keeps k_moe_gq2 (gg_moe checks that a refused matrix is one the pool holds in GGUF order).
inline bool gq8_repack(int mf, const uint8_t* codes, const uint8_t* d, int N, int K, uint8_t* out, bool wl = false) {
    return gq7_repack(mf, codes, d, N, K, out, false, true, wl);
}
template <int NM, int MINB, int DVD, int WL, int EQ, int PD = 1, int UNR = 1>
inline void gq8_launch_nm(int which, int mf, const int8_t* xq, const float* xs, const int* ids, const int* dslot,
                          const uint8_t* pool, int s0, size_t xbytes, uint8_t xf, const uint8_t* grids,
                          const uint32_t* tabs, float* out, int R, cudaStream_t st) {
    static int nblk[3][2] = {};
    const int K = which ? INTER : D;
    const int smem = NM * (K + (K / 32) * 4);
    const int fi = mf == XF_IQ2S ? 0 : mf == XF_IQ3XXS ? 1 : 2;
    auto go = [&](auto kern) {
        if (!nblk[fi][which]) {
            int dev, nsm, per = 0;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, kern, 256, smem);
            nblk[fi][which] = nsm * (per > 0 ? per : 1);
        }
        kern<<<nblk[fi][which], 256, smem, st>>>(xq, xs, which, ids, dslot, pool, s0, xbytes, xf, grids, tabs, out, R);
    };
    if (which) {
        if (mf == XF_IQ2S) go(k_moe_gq8<XF_IQ2S, INTER / 256, MINB, 1, NM, WL, EQ, PD, UNR>);
        else if (mf == XF_IQ3XXS) go(k_moe_gq8<XF_IQ3XXS, INTER / 256, MINB, DVD, NM, WL, EQ, PD, UNR>);
        else go(k_moe_gq8<XF_IQ2XXS, INTER / 256, MINB, 1, NM, WL, EQ, PD, UNR>);
    } else {
        if (mf == XF_IQ2S) go(k_moe_gq8<XF_IQ2S, D / 256, MINB, 1, NM, WL, EQ, PD, UNR>);
        else if (mf == XF_IQ3XXS) go(k_moe_gq8<XF_IQ3XXS, D / 256, MINB, DVD, NM, WL, EQ, PD, UNR>);
        else go(k_moe_gq8<XF_IQ2XXS, D / 256, MINB, 1, NM, WL, EQ, PD, UNR>);
    }
}
template <int MINB = 3, int DVD = 0, int WL = 0, int EQ = 1, int PD = 1, int UNR = 1>
inline bool gq8_launch(int which, int mf, const int8_t* xq, const float* xs, const int* ids, const int* dslot,
                       const uint8_t* pool, int s0, size_t xbytes, uint8_t xf, const uint8_t* grids,
                       const uint32_t* tabs, float* out, int R, cudaStream_t st) {
    if (R < 1 || R > MAXR || !gq6_fmt_ok(mf)) return false;
    if (R > 4) {   // [d14-200-i2a-wire]: rows 0-3, then the rest (the pool is in R4s for every R: no GGUF-order fallback)
        gq8_launch<MINB, DVD, WL, EQ, PD, UNR>(which, mf, xq, xs, ids, dslot, pool, s0, xbytes, xf, grids, tabs, out, 4, st);
        const size_t xo = which ? (size_t)4 * TOPK * INTER : (size_t)4 * D;
        const size_t oo = (size_t)4 * TOPK * (which ? D : 2 * INTER);
        return gq8_launch<MINB, DVD, WL, EQ, PD, UNR>(which, mf, xq + xo, xs + xo / 32, ids + 4 * TOPK, dslot, pool, s0,
                                                      xbytes, xf, grids, tabs, out + oo, R - 4, st);
    }
    if (R == 1) gq8_launch_nm<1, MINB, DVD, WL, EQ, PD, UNR>(which, mf, xq, xs, ids, dslot, pool, s0, xbytes, xf, grids, tabs, out, R, st);
    else if (R == 2) gq8_launch_nm<2, MINB, DVD, WL, EQ, PD, UNR>(which, mf, xq, xs, ids, dslot, pool, s0, xbytes, xf, grids, tabs, out, R, st);
    else gq8_launch_nm<4, MINB, DVD, WL, EQ, PD, UNR>(which, mf, xq, xs, ids, dslot, pool, s0, xbytes, xf, grids, tabs, out, R, st);
    return true;
}

}  // namespace dsv4
