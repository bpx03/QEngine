#pragma once
// [d14-200-i2a] round 2: the int8-x pool GEMV (k_q8x activations, as k_moe_gq2) with a cheaper per-weight decode.
//   k_moe_gq3    a lane = one 32-weight sub-block of RPW rows (x of the sub-block loaded once, reused by the RPW rows
//                and by the NM token rows that chose the expert). Signed weight bytes by one PRMT per 4 weights: the
//                grid bytes are 1..62 (< 128, never 0), so -g bytewise = 0x01010100 - g (no borrows); a 256-entry
//                shared LUT turns the 8 sign bits of an 8-weight group into two PRMT selectors (nibble j = j, or
//                j + 4 for a negative weight); the 7-bit + parity sign fields of IQ2_XXS / IQ3_XXS index a 128-entry
//                LUT with the parity folded in. The dot is dp4a on signed bytes; an integer sum per sub-block (the
//                IQ2_S scales per 16 folded in as integer factors 2 n + 1), one I2F and one FFMA per sub-block.
// Exactness class: the int8-x class of k_moe_gq2 (x rounded per 32 to int8; weights exact; integer dots exact; the
// float part: one rounding per sub-block product and the fp32 sums). Not bit-identical to k_moe_gg / k_moe_gq2.
#include "format_gguf_stage.cuh"   // gg_cb

namespace dsv4 {

template <int MF>
constexpr bool gq3_s7 = MF == XF_IQ2XXS || MF == XF_IQ3XXS;   // 7-bit sign fields (+ parity)

__device__ __forceinline__ uint32_t gq3_sel4(uint32_t s4) {
    uint32_t r = 0x3210u;
#pragma unroll
    for (int j = 0; j < 4; j++) r += ((s4 >> j) & 1u) << (4 * j + 2);
    return r;
}
// grid of the format + sign selector LUT into shared memory
template <int MF>
__device__ __forceinline__ void gq3_load(const uint8_t* grids, uint32_t* sg, uint2* slut) {
    static_assert(is_iq4(MF), "R16 i-quant formats only (review types L1: IQ1_S / IQ2_XS / Q2_K have their own kernels)");
    constexpr int NB = gg_grid_bytes(MF), NS = gq3_s7<MF> ? 128 : 256;
    const uint32_t* g = (const uint32_t*)(grids + gg_grid_off(MF));
    for (int i = threadIdx.x; i < NB / 4; i += blockDim.x) sg[i] = g[i];
    for (int i = threadIdx.x; i < NS; i += blockDim.x) {
        const uint32_t s = gq3_s7<MF> ? gg_sign8(i) : (uint32_t)i;
        slut[i] = make_uint2(gq3_sel4(s & 15), gq3_sel4(s >> 4));
    }
    __syncthreads();
}
// signed weight bytes of 4 grid bytes g (1..127) under selector sel
__device__ __forceinline__ int gq3_sw(uint32_t g, uint32_t sel) { return (int)__byte_perm(g, 0x01010100u - g, sel); }

// raw bytes of one sub-block (lane) of one row
struct Gq3Raw { uint32_t a, b, c; __half d; };

template <int MF>
__device__ __forceinline__ void gq3_ld(const uint8_t* c, const __half* ds, int bb, int kk, Gq3Raw& r) {
    static_assert(is_iq4(MF), "R16 i-quant formats only (review types L1: IQ1_S / IQ2_XS / Q2_K have their own kernels)");
    r.d = ds[bb];
    c += (size_t)bb * gg_cb(MF);
    if constexpr (MF == XF_IQ2XXS) {
        const uint2 v = *(const uint2*)(c + 8 * kk); r.a = v.x; r.b = v.y; r.c = 0;
    } else if constexpr (MF == XF_IQ3XXS) {
        const uint2 v = *(const uint2*)(c + 8 * kk); r.a = v.x; r.b = v.y;
        r.c = *(const uint32_t*)(c + 64 + 4 * kk);
    } else if constexpr (MF == XF_IQ2S) {
        r.a = *(const uint32_t*)(c + 4 * kk);
        r.b = *(const uint32_t*)(c + 32 + 4 * kk);
        r.c = (uint32_t)c[64 + kk] | ((uint32_t)c[72 + kk] << 8);
    } else {   // IQ3_S: a, b = 8 index bytes, c = sign word (qh byte and scale nibble: the caller's extra word)
        r.a = *(const uint32_t*)(c + 8 * kk);
        r.b = *(const uint32_t*)(c + 8 * kk + 4);
        r.c = *(const uint32_t*)(c + 72 + 4 * kk);
    }
}

// signed int sum of one sub-block's 32 weights x NM token rows (xw[m][8] = 32 int8 x), the integer scale factor
// folded in; returns via s[m]. The float factor (format constant) is applied by the caller at the end.
template <int MF, int NM>
__device__ __forceinline__ void gq3_dot(const Gq3Raw& r, uint32_t extra, const int (*xw)[8], const uint32_t* grid,
                                        const uint2* slut, int* s) {
    if constexpr (MF == XF_IQ2S) {
        const uint2* G = (const uint2*)grid;
        const uint32_t qh = r.c & 255, sc = (r.c >> 8) & 255;
        int sa[NM], sb[NM];
#pragma unroll
        for (int m = 0; m < NM; m++) sa[m] = sb[m] = 0;
#pragma unroll
        for (int l = 0; l < 4; l++) {
            const uint2 g = G[((r.a >> (8 * l)) & 255) | (((qh >> (2 * l)) & 3) << 8)];
            const uint2 sel = slut[(r.b >> (8 * l)) & 255];
            const int w0 = gq3_sw(g.x, sel.x), w1 = gq3_sw(g.y, sel.y);
#pragma unroll
            for (int m = 0; m < NM; m++) {
                int& t = l < 2 ? sa[m] : sb[m];
                t = __dp4a(w1, xw[m][2 * l + 1], __dp4a(w0, xw[m][2 * l], t));
            }
        }
        const int f0 = 2 * (int)(sc & 15) + 1, f1 = 2 * (int)(sc >> 4) + 1;
#pragma unroll
        for (int m = 0; m < NM; m++) s[m] = sa[m] * f0 + sb[m] * f1;
    } else if constexpr (MF == XF_IQ2XXS) {
        const uint2* G = (const uint2*)grid;
#pragma unroll
        for (int m = 0; m < NM; m++) s[m] = 0;
#pragma unroll
        for (int l = 0; l < 4; l++) {
            const uint2 g = G[(r.a >> (8 * l)) & 255];
            const uint2 sel = slut[(r.b >> (7 * l)) & 127];
            const int w0 = gq3_sw(g.x, sel.x), w1 = gq3_sw(g.y, sel.y);
#pragma unroll
            for (int m = 0; m < NM; m++) s[m] = __dp4a(w1, xw[m][2 * l + 1], __dp4a(w0, xw[m][2 * l], s[m]));
        }
        const int f = 2 * (int)(r.b >> 28) + 1;
#pragma unroll
        for (int m = 0; m < NM; m++) s[m] *= f;
    } else if constexpr (MF == XF_IQ3XXS) {
        const uint32_t* G = grid;
#pragma unroll
        for (int m = 0; m < NM; m++) s[m] = 0;
#pragma unroll
        for (int l = 0; l < 4; l++) {
            const uint32_t q = l < 2 ? r.a : r.b;
            const uint32_t g0 = G[(q >> (16 * (l & 1))) & 255], g1 = G[(q >> (16 * (l & 1) + 8)) & 255];
            const uint2 sel = slut[(r.c >> (7 * l)) & 127];
            const int w0 = gq3_sw(g0, sel.x), w1 = gq3_sw(g1, sel.y);
#pragma unroll
            for (int m = 0; m < NM; m++) s[m] = __dp4a(w1, xw[m][2 * l + 1], __dp4a(w0, xw[m][2 * l], s[m]));
        }
        const int f = 2 * (int)(r.c >> 28) + 1;
#pragma unroll
        for (int m = 0; m < NM; m++) s[m] *= f;
    } else {   // IQ3_S: extra = qh byte | scale nibble << 8
        const uint32_t* G = grid;
        const uint32_t qh = extra & 255;
#pragma unroll
        for (int m = 0; m < NM; m++) s[m] = 0;
#pragma unroll
        for (int l = 0; l < 4; l++) {
            const uint32_t q = l < 2 ? r.a : r.b;
            const uint32_t i0 = ((q >> (16 * (l & 1))) & 255) | (((qh >> (2 * l)) & 1) << 8);
            const uint32_t i1 = ((q >> (16 * (l & 1) + 8)) & 255) | (((qh >> (2 * l + 1)) & 1) << 8);
            const uint2 sel = slut[(r.c >> (8 * l)) & 255];
            const int w0 = gq3_sw(G[i0], sel.x), w1 = gq3_sw(G[i1], sel.y);
#pragma unroll
            for (int m = 0; m < NM; m++) s[m] = __dp4a(w1, xw[m][2 * l + 1], __dp4a(w0, xw[m][2 * l], s[m]));
        }
        const int f = 2 * (int)((extra >> 8) & 15) + 1;
#pragma unroll
        for (int m = 0; m < NM; m++) s[m] *= f;
    }
}
// format constant applied once per output: IQ2_XXS / IQ2_S (0.5 + n) / 4 = (2n + 1) / 8, IQ3_XXS (2n + 1) / 4,
// IQ3_S (2n + 1)
__host__ __device__ constexpr float gq3_fc(int mf) { return mf == XF_IQ3XXS ? 0.25f : mf == XF_IQ3S ? 1.f : 0.125f; }

// which 0: gate/up rows of x [R][D] -> out [R][TOPK][2 INTER]; which 1: down rows of x [R][TOPK][INTER] ->
// out [R][TOPK][D] (k_moe_gq2's contract; xq / xs from k_q8x). NM > 1: the block of the first routed choice of an
// expert also serves every later row's choice of that expert (up to NM; each expert read once per pass)
template <int MF, int RPW, int U, int NM>
__global__ void __launch_bounds__(256) k_moe_gq3(const int8_t* xq, const float* xs, int which, const int* ids,
                                                  const int* dslot, const uint8_t* pool, int s0, size_t xbytes,
                                                  uint8_t xfmt, const uint8_t* grids, float* out, int R) {
    __shared__ __align__(16) uint32_t sgrid[gg_grid_bytes(MF) / 4];
    __shared__ uint2 slut[gq3_s7<MF> ? 128 : 256];
    const int k = blockIdx.y % TOPK, r = blockIdx.y / TOPK;
    const int e = ids[r * TOPK + k];
    const int sl = dslot[e];
    if (sl < 0) return;
    int mo[NM];
    int nm = 1;
    mo[0] = r * TOPK + k;
    if constexpr (NM > 1) {
        for (int q = 0; q < r * TOPK; q++)
            if (ids[q] == e) return;   // an earlier row's block does this expert
        for (int q = (r + 1) * TOPK; q < R * TOPK && nm < NM; q++)
            if (ids[q] == e) mo[nm++] = q;
    }
    gq3_load<MF>(grids, sgrid, slut);
    const int K = which ? INTER : D;
    const int NR = which ? D : 2 * INTER;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * 8 * RPW + warp * RPW;
    if (row0 >= NR) return;
    const int8_t* xr[NM];
    const float* sr[NM];
#pragma unroll
    for (int m = 0; m < NM; m++) {
        const int q = m < nm ? mo[m] : mo[0];
        const size_t xo = which ? (size_t)q * INTER : (size_t)(q / TOPK) * D;
        xr[m] = xq + xo;
        sr[m] = xs + xo / 32;
    }
    MatView mv[3];
    expert_views((XFmt)xfmt, pool + (size_t)(sl - s0) * xbytes, mv);
    constexpr int CB = gg_cb(MF);
    const int nb = K / 256, ns = nb * 8;
    const uint8_t* q[RPW];
    const __half* ds[RPW];
#pragma unroll
    for (int j = 0; j < RPW; j++) {
        const int row = min(row0 + j, NR - 1);
        const int mi = which ? 2 : (row < INTER ? 0 : 1), rr = which ? row : row % INTER;
        q[j] = mv[mi].q + (size_t)rr * nb * CB;
        ds[j] = (const __half*)mv[mi].s + (size_t)rr * nb;
    }
    float acc[NM][RPW];
#pragma unroll
    for (int m = 0; m < NM; m++)
#pragma unroll
        for (int j = 0; j < RPW; j++) acc[m][j] = 0.f;
    for (int t0 = 0; t0 < ns; t0 += 32 * U) {
        Gq3Raw raw[U][RPW];
        uint32_t ex[U][RPW];
#pragma unroll
        for (int u = 0; u < U; u++) {
            const int t = min(t0 + 32 * u + lane, ns - 1), bb = t >> 3, kk = t & 7;
#pragma unroll
            for (int j = 0; j < RPW; j++) {
                gq3_ld<MF>(q[j], ds[j], bb, kk, raw[u][j]);
                ex[u][j] = 0;
                if constexpr (MF == XF_IQ3S) {
                    const uint8_t* c = q[j] + (size_t)bb * CB;
                    ex[u][j] = (uint32_t)c[64 + kk] | ((uint32_t)((c[104 + kk / 2] >> (4 * (kk & 1))) & 15) << 8);
                }
            }
        }
#pragma unroll
        for (int u = 0; u < U; u++) {
            const int t = t0 + 32 * u + lane;
            if (t >= ns) break;
            int xw[NM][8];
            float dx[NM];
#pragma unroll
            for (int m = 0; m < NM; m++) {
                const uint4 x0 = __ldg((const uint4*)(xr[m] + t * 32)), x1 = __ldg((const uint4*)(xr[m] + t * 32 + 16));
                xw[m][0] = (int)x0.x; xw[m][1] = (int)x0.y; xw[m][2] = (int)x0.z; xw[m][3] = (int)x0.w;
                xw[m][4] = (int)x1.x; xw[m][5] = (int)x1.y; xw[m][6] = (int)x1.z; xw[m][7] = (int)x1.w;
                dx[m] = __ldg(sr[m] + t);
            }
#pragma unroll
            for (int j = 0; j < RPW; j++) {
                int s[NM];
                gq3_dot<MF, NM>(raw[u][j], ex[u][j], xw, sgrid, slut, s);
                const float d = __half2float(raw[u][j].d);
#pragma unroll
                for (int m = 0; m < NM; m++) acc[m][j] = fmaf((float)s[m], d * dx[m], acc[m][j]);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < NM; m++) {
        if (m >= nm) break;
#pragma unroll
        for (int j = 0; j < RPW; j++) {
            float a = acc[m][j];
#pragma unroll
            for (int off = 16; off; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
            const int row = row0 + j;
            if (lane == 0 && row < NR) {
                float* o = which ? out + (size_t)mo[m] * D + row : out + (size_t)mo[m] * 2 * INTER + row;
                *o = a * gq3_fc(MF);
            }
        }
    }
}

template <int RPW, int U, int NM>
inline void gq3_launch_nm(int which, int mf, const int8_t* xq, const float* xs, const int* ids, const int* dslot,
                          const uint8_t* pool, int s0, size_t xbytes, uint8_t xf, const uint8_t* grids, float* out, int R,
                          cudaStream_t st) {
    const int NR = which ? D : 2 * INTER;
    const dim3 g((NR + 8 * RPW - 1) / (8 * RPW), TOPK * R);
    if (!is_iq4(mf)) {   // review types L1: an R16-only dispatcher (the IQ3_S default would decode a new type wrongly)
        fprintf(stderr, "%s: matrix format %d is not an R16 i-quant\n", __func__, mf);
        abort();
    }
    switch (mf) {
        case XF_IQ2XXS: k_moe_gq3<XF_IQ2XXS, RPW, U, NM><<<g, 256, 0, st>>>(xq, xs, which, ids, dslot, pool, s0, xbytes, xf, grids, out, R); break;
        case XF_IQ3XXS: k_moe_gq3<XF_IQ3XXS, RPW, U, NM><<<g, 256, 0, st>>>(xq, xs, which, ids, dslot, pool, s0, xbytes, xf, grids, out, R); break;
        case XF_IQ2S: k_moe_gq3<XF_IQ2S, RPW, U, NM><<<g, 256, 0, st>>>(xq, xs, which, ids, dslot, pool, s0, xbytes, xf, grids, out, R); break;
        default: k_moe_gq3<XF_IQ3S, RPW, U, NM><<<g, 256, 0, st>>>(xq, xs, which, ids, dslot, pool, s0, xbytes, xf, grids, out, R); break;
    }
}
// R rows -> NM (tokens served per expert read): 1, 2, 4, MAXR
template <int RPW, int U>
inline void gq3_launch(int which, int mf, const int8_t* xq, const float* xs, const int* ids, const int* dslot,
                       const uint8_t* pool, int s0, size_t xbytes, uint8_t xf, const uint8_t* grids, float* out, int R,
                       cudaStream_t st) {
    if (R <= 1) return gq3_launch_nm<RPW, U, 1>(which, mf, xq, xs, ids, dslot, pool, s0, xbytes, xf, grids, out, R, st);
    if (R <= 2) return gq3_launch_nm<RPW, U, 2>(which, mf, xq, xs, ids, dslot, pool, s0, xbytes, xf, grids, out, R, st);
    if (R <= 4) return gq3_launch_nm<RPW, U, 4>(which, mf, xq, xs, ids, dslot, pool, s0, xbytes, xf, grids, out, R, st);
    return gq3_launch_nm<RPW, U, MAXR>(which, mf, xq, xs, ids, dslot, pool, s0, xbytes, xf, grids, out, R, st);
}

// [d14-200-i2a-gq4] the latency structure: gq3 (and gq2) blocks live for ~5 load round trips after a dependent
// ids -> dslot -> grid-load chain, 2.6 waves; ncu: 71 % of the warp samples in long_scoreboard, issue 41 % busy.
// k_moe_gq4: persistent blocks (gridDim.x = SMs x blocks per SM), the pass's distinct on-card experts listed once per
// block in shared memory (with the token rows that chose each, up to NM), each warp walks a contiguous range of items
// (expert, group of RPW rows, step of 32 sub-blocks) and loads item i + 1 (codes, d, x) before decoding item i.
// Same decode and arithmetic as gq3 (outputs identical to gq3 for the same NM).
template <int MF, int RPW>
struct Gq4Item {   // the bytes one lane needs for one item
    Gq3Raw raw[RPW];
    uint32_t ex[RPW];
};
template <int MF, int RPW, int NM, int MINB, int IL>
__global__ void __launch_bounds__(256, MINB) k_moe_gq4(const int8_t* xq, const float* xs, int which, const int* ids,
                                                  const int* dslot, const uint8_t* pool, int s0, size_t xbytes,
                                                  uint8_t xfmt, const uint8_t* grids, float* out, int R) {
    __shared__ __align__(16) uint32_t sgrid[gg_grid_bytes(MF) / 4];
    __shared__ uint2 slut[gq3_s7<MF> ? 128 : 256];
    __shared__ int ue[MAXR * TOPK], unm[MAXR * TOPK], umo[MAXR * TOPK][NM], nu_s, firstf[MAXR * TOPK];
    const int nq = R * TOPK;
    // distinct on-card experts in choice order; for each, the choices (token rows) that use it (up to NM)
    if (threadIdx.x < nq) {
        const int q = threadIdx.x, e = ids[q];
        bool first = dslot[e] >= 0;
        if (NM > 1)
            for (int p = 0; p < q && first; p++) first = ids[p] != e;
        firstf[q] = first;
    }
    gq3_load<MF>(grids, sgrid, slut);   // ends with __syncthreads
    if (threadIdx.x < nq && firstf[threadIdx.x]) {
        const int q = threadIdx.x, e = ids[q];
        int rank = 0;
        for (int p = 0; p < q; p++) rank += firstf[p];
        ue[rank] = dslot[e] - s0;
        int n = 1;
        umo[rank][0] = q;
        if (NM > 1)
            for (int p = q + 1; p < nq && n < NM; p++)
                if (ids[p] == e) umo[rank][n++] = p;
        unm[rank] = n;
    }
    if (threadIdx.x == 0) {
        int n = 0;
        for (int p = 0; p < nq; p++) n += firstf[p];
        nu_s = n;
    }
    __syncthreads();
    const int nu = nu_s;
    const int K = which ? INTER : D, NR = which ? D : 2 * INTER;
    constexpr int CB = gg_cb(MF);
    const int nb = K / 256, ns = nb * 8, nst = (ns + 31) / 32;   // sub-blocks per row, steps per row group
    const int ngr = NR / RPW;                                     // row groups per expert (NR % RPW == 0)
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gw = blockIdx.x * 8 + warp, nw = gridDim.x * 8;
    const long G = (long)nu * ngr;   // groups in all
    // IL 1: warp gw takes groups gw, gw + nw, ... (the GPU sweeps the bytes as one window, k_read's DRAM pattern);
    // IL 0: a contiguous range of groups per warp
    const long g0 = IL ? gw : G * gw / nw, g1 = IL ? G : G * (gw + 1) / nw, gstep = IL ? nw : 1;
    if (g0 >= g1) return;
    // matrix offsets inside an expert (codes, scales) for the rows of this launch
    MatView mv0[3];
    expert_views((XFmt)xfmt, nullptr, mv0);
    const size_t oq0 = (size_t)mv0[which ? 2 : 0].q, os0 = (size_t)mv0[which ? 2 : 0].s;
    const size_t oq1 = (size_t)mv0[1].q, os1 = (size_t)mv0[1].s;
    // item = (group g, step st); loads of one item into a register set
    auto load = [&](long g, int st, Gq4Item<MF, RPW>& it) {
        const int u = (int)(g / ngr), row0 = (int)(g % ngr) * RPW;
        const uint8_t* eb = pool + (size_t)ue[u] * xbytes;
        const int t = min(st * 32 + lane, ns - 1), bb = t >> 3, kk = t & 7;
#pragma unroll
        for (int j = 0; j < RPW; j++) {
            const int row = row0 + j;
            const bool hi = !which && row >= INTER;
            const int rr = hi ? row - INTER : row;
            const uint8_t* qb = eb + (hi ? oq1 : oq0) + (size_t)rr * nb * CB;
            const __half* db = (const __half*)(eb + (hi ? os1 : os0)) + (size_t)rr * nb;
            gq3_ld<MF>(qb, db, bb, kk, it.raw[j]);
            it.ex[j] = 0;
            if constexpr (MF == XF_IQ3S) {
                const uint8_t* c = qb + (size_t)bb * CB;
                it.ex[j] = (uint32_t)c[64 + kk] | ((uint32_t)((c[104 + kk / 2] >> (4 * (kk & 1))) & 15) << 8);
            }
        }
    };
    auto xload = [&](long g, int st, int (*xw)[8], float* dx) {
        const int u = (int)(g / ngr), n = unm[u];
        const int t = min(st * 32 + lane, ns - 1);
#pragma unroll
        for (int m = 0; m < NM; m++) {
            const int q = umo[u][m < n ? m : 0];
            const size_t xo = which ? (size_t)q * INTER : (size_t)(q / TOPK) * D;
            const uint4 x0 = __ldg((const uint4*)(xq + xo + t * 32)), x1 = __ldg((const uint4*)(xq + xo + t * 32 + 16));
            xw[m][0] = (int)x0.x; xw[m][1] = (int)x0.y; xw[m][2] = (int)x0.z; xw[m][3] = (int)x0.w;
            xw[m][4] = (int)x1.x; xw[m][5] = (int)x1.y; xw[m][6] = (int)x1.z; xw[m][7] = (int)x1.w;
            dx[m] = __ldg(xs + xo / 32 + t);
        }
    };
    Gq4Item<MF, RPW> cur, nxt;
    int xc[NM][8], xn[NM][8];
    float dc[NM], dn[NM];
    float acc[NM][RPW];
#pragma unroll
    for (int m = 0; m < NM; m++)
#pragma unroll
        for (int j = 0; j < RPW; j++) acc[m][j] = 0.f;
    long g = g0;
    int st = 0;
    load(g, st, cur);
    xload(g, st, xc, dc);
    while (true) {
        // next item
        long g2 = g;
        int st2 = st + 1;
        if (st2 == nst) { st2 = 0; g2 += gstep; }
        const bool more = g2 < g1;
        if (more) {
            load(g2, st2, nxt);
            xload(g2, st2, xn, dn);
        }
        // decode + dot of the current item
        if (st * 32 + lane < ns) {
#pragma unroll
            for (int j = 0; j < RPW; j++) {
                int s[NM];
#ifdef GQ4_SKEL   // test hook: the loads without the decode (load-pattern floor)
#pragma unroll
                for (int m = 0; m < NM; m++) s[m] = (int)(cur.raw[j].a ^ cur.raw[j].b ^ cur.raw[j].c) ^ xc[m][0] ^ xc[m][7];
#else
                gq3_dot<MF, NM>(cur.raw[j], cur.ex[j], xc, sgrid, slut, s);
#endif
                const float d = __half2float(cur.raw[j].d);
#pragma unroll
                for (int m = 0; m < NM; m++) acc[m][j] = fmaf((float)s[m], d * dc[m], acc[m][j]);
            }
        }
        if (st == nst - 1) {   // group done: reduce, store, reset
            const int u = (int)(g / ngr), row0 = (int)(g % ngr) * RPW, n = unm[u];
#pragma unroll
            for (int m = 0; m < NM; m++) {
#pragma unroll
                for (int j = 0; j < RPW; j++) {
                    float a = acc[m][j];
#pragma unroll
                    for (int off = 16; off; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
                    acc[m][j] = 0.f;
                    if (lane == 0 && m < n) {
                        const int q = umo[u][m], row = row0 + j;
                        float* o = which ? out + (size_t)q * D + row : out + (size_t)q * 2 * INTER + row;
                        *o = a * gq3_fc(MF);
                    }
                }
            }
        }
        if (!more) break;
        g = g2;
        st = st2;
        cur = nxt;
#pragma unroll
        for (int m = 0; m < NM; m++) {
            dc[m] = dn[m];
#pragma unroll
            for (int i = 0; i < 8; i++) xc[m][i] = xn[m][i];
        }
    }
}

// grid = SMs x resident blocks per SM (occupancy query, once per instantiation): every block is resident
template <int MF, int RPW, int NM, int MINB, int IL>
inline void gq4_launch_k(int which, const int8_t* xq, const float* xs, const int* ids, const int* dslot,
                         const uint8_t* pool, int s0, size_t xbytes, uint8_t xf, const uint8_t* grids, float* out, int R,
                         cudaStream_t st) {
    static int nblk = 0;
    if (!nblk) {
        int dev, nsm, per = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, k_moe_gq4<MF, RPW, NM, MINB, IL>, 256, 0);
        nblk = nsm * (per > 0 ? per : 1);
    }
    k_moe_gq4<MF, RPW, NM, MINB, IL><<<nblk, 256, 0, st>>>(xq, xs, which, ids, dslot, pool, s0, xbytes, xf, grids, out, R);
}
template <int RPW, int NM, int MINB, int IL>
inline void gq4_launch_nm(int which, int mf, const int8_t* xq, const float* xs, const int* ids, const int* dslot,
                          const uint8_t* pool, int s0, size_t xbytes, uint8_t xf, const uint8_t* grids, float* out, int R,
                          cudaStream_t st) {
    if (!is_iq4(mf)) {   // review types L1: an R16-only dispatcher (the IQ3_S default would decode a new type wrongly)
        fprintf(stderr, "%s: matrix format %d is not an R16 i-quant\n", __func__, mf);
        abort();
    }
    switch (mf) {
        case XF_IQ2XXS: return gq4_launch_k<XF_IQ2XXS, RPW, NM, MINB, IL>(which, xq, xs, ids, dslot, pool, s0, xbytes, xf, grids, out, R, st);
        case XF_IQ3XXS: return gq4_launch_k<XF_IQ3XXS, RPW, NM, MINB, IL>(which, xq, xs, ids, dslot, pool, s0, xbytes, xf, grids, out, R, st);
        case XF_IQ2S: return gq4_launch_k<XF_IQ2S, RPW, NM, MINB, IL>(which, xq, xs, ids, dslot, pool, s0, xbytes, xf, grids, out, R, st);
        default: return gq4_launch_k<XF_IQ3S, RPW, NM, MINB, IL>(which, xq, xs, ids, dslot, pool, s0, xbytes, xf, grids, out, R, st);
    }
}
template <int RPW, int MINB, int IL = 1>
inline void gq4_launch(int which, int mf, const int8_t* xq, const float* xs, const int* ids, const int* dslot,
                       const uint8_t* pool, int s0, size_t xbytes, uint8_t xf, const uint8_t* grids, float* out, int R,
                       cudaStream_t st) {
    if (R <= 1) return gq4_launch_nm<RPW, 1, MINB, IL>(which, mf, xq, xs, ids, dslot, pool, s0, xbytes, xf, grids, out, R, st);
    if (R <= 2) return gq4_launch_nm<RPW, 2, MINB, IL>(which, mf, xq, xs, ids, dslot, pool, s0, xbytes, xf, grids, out, R, st);
    if (R <= 4) return gq4_launch_nm<RPW, 4, MINB, IL>(which, mf, xq, xs, ids, dslot, pool, s0, xbytes, xf, grids, out, R, st);
    return gq4_launch_nm<RPW, MAXR, MINB, IL>(which, mf, xq, xs, ids, dslot, pool, s0, xbytes, xf, grids, out, R, st);
}

// [d14-200-i2a-gq5] the DRAM pattern: load skeletons (gguf_i2a_test 94-98) read the same bytes at 1.09x the floor
// when a warp's loads are 16 B per lane over consecutive addresses of a long contiguous span (32 rows), 1.19x for
// 8-row spans, but 1.9x when each lane streams its own row (16 B at a 1600 B lane stride) and ~1.3x for the per-lane
// 4 / 1-byte loads of gq3 / gq4. k_moe_gq5: persistent blocks; a block item = RB consecutive rows of one matrix
// (codes contiguous, then their d), copied into shared memory by 16-byte cp.async (consecutive lanes, consecutive
// 16 B), double-buffered across the block's items (interleaved over the grid: the GPU sweeps the matrix bytes as one
// window); warp w decodes rows w RB / 8 .. of the staged item (lane = sub-block, gq3 decode, x from global / L1).
template <int MF, int RB, int NM, int MINB>
__global__ void __launch_bounds__(256, MINB) k_moe_gq5(const int8_t* xq, const float* xs, int which, const int* ids,
                                                        const int* dslot, const uint8_t* pool, int s0, size_t xbytes,
                                                        uint8_t xfmt, const uint8_t* grids, float* out, int R) {
    static_assert(RB % 8 == 0, "RB: a multiple of the 8 warps");
    constexpr int RPWw = RB / 8;   // rows per warp per item
    extern __shared__ __align__(16) uint8_t dsm[];
    __shared__ __align__(16) uint32_t sgrid[gg_grid_bytes(MF) / 4];
    __shared__ uint2 slut[gq3_s7<MF> ? 128 : 256];
    __shared__ int ue[MAXR * TOPK], unm[MAXR * TOPK], umo[MAXR * TOPK][NM], nu_s, firstf[MAXR * TOPK];
    const int nq = R * TOPK;
    if (threadIdx.x < nq) {
        const int q = threadIdx.x, e = ids[q];
        bool first = dslot[e] >= 0;
        if (NM > 1)
            for (int p = 0; p < q && first; p++) first = ids[p] != e;
        firstf[q] = first;
    }
    gq3_load<MF>(grids, sgrid, slut);   // ends with __syncthreads
    if (threadIdx.x < nq && firstf[threadIdx.x]) {
        const int q = threadIdx.x, e = ids[q];
        int rank = 0;
        for (int p = 0; p < q; p++) rank += firstf[p];
        ue[rank] = dslot[e] - s0;
        int n = 1;
        umo[rank][0] = q;
        if (NM > 1)
            for (int p = q + 1; p < nq && n < NM; p++)
                if (ids[p] == e) umo[rank][n++] = p;
        unm[rank] = n;
    }
    if (threadIdx.x == 0) {
        int n = 0;
        for (int p = 0; p < nq; p++) n += firstf[p];
        nu_s = n;
    }
    __syncthreads();
    const int nu = nu_s;
    const int K = which ? INTER : D, NRm = which ? D : INTER, nmat = which ? 1 : 2;
    constexpr int CB = gg_cb(MF);
    const int nb = K / 256, ns = nb * 8, ROWB = nb * CB, IB = RB * ROWB, DB = RB * nb * 2, SB = IB + ((DB + 15) & ~15);
    const int ngm = NRm / RB, items = nu * nmat * ngm;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    MatView mv0[3];
    expert_views((XFmt)xfmt, nullptr, mv0);
    const size_t oqa = (size_t)mv0[which ? 2 : 0].q, osa = (size_t)mv0[which ? 2 : 0].s;
    const size_t oqb = (size_t)mv0[1].q, osb = (size_t)mv0[1].s;
    auto issue = [&](int it, int buf) {
        const int u = it / (nmat * ngm), mm = it / ngm % nmat, gi = it % ngm;
        const uint8_t* eb = pool + (size_t)ue[u] * xbytes;
        const uint8_t* cq = eb + (mm ? oqb : oqa) + (size_t)gi * IB;
        const uint8_t* cd = eb + (mm ? osb : osa) + (size_t)gi * DB;
        uint8_t* dst = dsm + buf * SB;
        for (int c = threadIdx.x; c < IB / 16; c += 256) __pipeline_memcpy_async(dst + 16 * c, cq + 16 * c, 16);
        for (int c = threadIdx.x; c < DB / 16; c += 256) __pipeline_memcpy_async(dst + IB + 16 * c, cd + 16 * c, 16);
        __pipeline_commit();
    };
    int buf = 0;
    if ((int)blockIdx.x < items) issue(blockIdx.x, 0);
    for (int it = blockIdx.x; it < items; it += gridDim.x) {
        const int nx = it + gridDim.x;
        if (nx < items) {
            issue(nx, buf ^ 1);
            __pipeline_wait_prior(1);
        } else
            __pipeline_wait_prior(0);
        __syncthreads();
        const int u = it / (nmat * ngm), mm = it / ngm % nmat, gi = it % ngm, n = unm[u];
        const uint8_t* sq = dsm + buf * SB;
        const __half* sd = (const __half*)(sq + IB);
        const int8_t* xr[NM];
        const float* sr[NM];
#pragma unroll
        for (int m = 0; m < NM; m++) {
            const int q = umo[u][m < n ? m : 0];
            const size_t xo = which ? (size_t)q * INTER : (size_t)(q / TOPK) * D;
            xr[m] = xq + xo;
            sr[m] = xs + xo / 32;
        }
        float acc[NM][RPWw];
#pragma unroll
        for (int m = 0; m < NM; m++)
#pragma unroll
            for (int j = 0; j < RPWw; j++) acc[m][j] = 0.f;
#pragma unroll 2
        for (int t = lane; t < ns; t += 32) {
            int xw[NM][8];
            float dx[NM];
#pragma unroll
            for (int m = 0; m < NM; m++) {
                const uint4 x0 = __ldg((const uint4*)(xr[m] + t * 32)), x1 = __ldg((const uint4*)(xr[m] + t * 32 + 16));
                xw[m][0] = (int)x0.x; xw[m][1] = (int)x0.y; xw[m][2] = (int)x0.z; xw[m][3] = (int)x0.w;
                xw[m][4] = (int)x1.x; xw[m][5] = (int)x1.y; xw[m][6] = (int)x1.z; xw[m][7] = (int)x1.w;
                dx[m] = __ldg(sr[m] + t);
            }
            const int bb = t >> 3, kk = t & 7;
#pragma unroll
            for (int j = 0; j < RPWw; j++) {
                const int rl = warp * RPWw + j;   // row inside the item
                Gq3Raw r;
                uint32_t ex = 0;
                gq3_ld<MF>(sq + (size_t)rl * ROWB, sd + rl * nb, bb, kk, r);
                if constexpr (MF == XF_IQ3S) {
                    const uint8_t* c = sq + (size_t)rl * ROWB + bb * CB;
                    ex = (uint32_t)c[64 + kk] | ((uint32_t)((c[104 + kk / 2] >> (4 * (kk & 1))) & 15) << 8);
                }
                int s[NM];
                gq3_dot<MF, NM>(r, ex, xw, sgrid, slut, s);
                const float d = __half2float(r.d);
#pragma unroll
                for (int m = 0; m < NM; m++) acc[m][j] = fmaf((float)s[m], d * dx[m], acc[m][j]);
            }
        }
#pragma unroll
        for (int m = 0; m < NM; m++) {
#pragma unroll
            for (int j = 0; j < RPWw; j++) {
                float a = acc[m][j];
#pragma unroll
                for (int off = 16; off; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
                if (lane == 0 && m < n) {
                    const int q = umo[u][m], row = gi * RB + warp * RPWw + j + (which ? 0 : mm * INTER);
                    float* o = which ? out + (size_t)q * D + row : out + (size_t)q * 2 * INTER + row;
                    *o = a * gq3_fc(MF);
                }
            }
        }
        __syncthreads();   // the buffer is refilled by the next issue
        buf ^= 1;
    }
}
template <int MF, int RB, int NM, int MINB>
inline void gq5_launch_k(int which, const int8_t* xq, const float* xs, const int* ids, const int* dslot,
                         const uint8_t* pool, int s0, size_t xbytes, uint8_t xf, const uint8_t* grids, float* out, int R,
                         cudaStream_t st) {
    static int nblk[2] = {0, 0};
    const int K = which ? INTER : D, nb = K / 256;
    const int smem = 2 * (RB * nb * gg_cb(MF) + ((RB * nb * 2 + 15) & ~15));
    if (!nblk[which]) {
        int dev, nsm, per = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
        cudaFuncSetAttribute(k_moe_gq5<MF, RB, NM, MINB>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, k_moe_gq5<MF, RB, NM, MINB>, 256, smem);
        nblk[which] = nsm * (per > 0 ? per : 1);
    }
    k_moe_gq5<MF, RB, NM, MINB><<<nblk[which], 256, smem, st>>>(xq, xs, which, ids, dslot, pool, s0, xbytes, xf, grids, out, R);
}
template <int RB, int NM, int MINB>
inline void gq5_launch_nm(int which, int mf, const int8_t* xq, const float* xs, const int* ids, const int* dslot,
                          const uint8_t* pool, int s0, size_t xbytes, uint8_t xf, const uint8_t* grids, float* out, int R,
                          cudaStream_t st) {
    if (!is_iq4(mf)) {   // review types L1: an R16-only dispatcher (the IQ3_S default would decode a new type wrongly)
        fprintf(stderr, "%s: matrix format %d is not an R16 i-quant\n", __func__, mf);
        abort();
    }
    switch (mf) {
        case XF_IQ2XXS: return gq5_launch_k<XF_IQ2XXS, RB, NM, MINB>(which, xq, xs, ids, dslot, pool, s0, xbytes, xf, grids, out, R, st);
        case XF_IQ3XXS: return gq5_launch_k<XF_IQ3XXS, RB, NM, MINB>(which, xq, xs, ids, dslot, pool, s0, xbytes, xf, grids, out, R, st);
        case XF_IQ2S: return gq5_launch_k<XF_IQ2S, RB, NM, MINB>(which, xq, xs, ids, dslot, pool, s0, xbytes, xf, grids, out, R, st);
        default: return gq5_launch_k<XF_IQ3S, RB, NM, MINB>(which, xq, xs, ids, dslot, pool, s0, xbytes, xf, grids, out, R, st);
    }
}
template <int RB, int MINB>
inline void gq5_launch(int which, int mf, const int8_t* xq, const float* xs, const int* ids, const int* dslot,
                       const uint8_t* pool, int s0, size_t xbytes, uint8_t xf, const uint8_t* grids, float* out, int R,
                       cudaStream_t st) {
    if (R <= 1) return gq5_launch_nm<RB, 1, MINB>(which, mf, xq, xs, ids, dslot, pool, s0, xbytes, xf, grids, out, R, st);
    if (R <= 2) return gq5_launch_nm<RB, 2, MINB>(which, mf, xq, xs, ids, dslot, pool, s0, xbytes, xf, grids, out, R, st);
    if (R <= 4) return gq5_launch_nm<RB, 4, MINB>(which, mf, xq, xs, ids, dslot, pool, s0, xbytes, xf, grids, out, R, st);
    return gq5_launch_nm<RB, MAXR, MINB>(which, mf, xq, xs, ids, dslot, pool, s0, xbytes, xf, grids, out, R, st);
}

}  // namespace dsv4
