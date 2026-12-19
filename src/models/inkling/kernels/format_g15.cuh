// Inkling engine: lossless 12-bit BF16 (G15) GEMV and its decode / load checks. Lines 2360-2637 of src/inkling/ink.cu before the split.
// Holds: epilogue, G12Args, dec_pair, A_gemv12, b_gemv12, k_gemv12, A_gemv12r1, b_gemv12r1, k_gemv12r1, k_dec12, k_cmp_u32.
// A piece of engine.cu, included there inside namespace ink after step_gemv.cuh; not a standalone header.
// ---- lossless 12-bit BF16 ("G15", [ink-exp12], user decision 2026-11-22): kernels from the exp12 branch
// (tools/inkling_exp12/gemv12.cu), bit-identical outputs to k_gemv; encoder: encode12() on the host at load.
// shared epilogue: per-warp rows -> y (+conv), block max
template <int R>
__device__ __forceinline__ void epilogue(const GemvArgs& a, const float* acc, int r0, int lane, int w, int bx) {
    __shared__ float bm[8];
    __shared__ int bi[8];
    if (lane == 0) {
        float m = -INFINITY;
        int mi = 0;
#pragma unroll
        for (int r = 0; r < R; r++) {
            const int row = r0 + r;
            if (row >= a.N) continue;
            float v = acc[r];
            if (a.cst) v = conv1(v, row, a.cst, a.cw, a.add);
            a.y[row] = v;
            if (v > m) {
                m = v;
                mi = row;
            }
        }
        bm[w] = m;
        bi[w] = mi;
    }
    if (a.bmax) {
        BSYNC(256);
        if (threadIdx.x == 0) {
            float m = bm[0];
            int mi = bi[0];
            for (int j = 1; j < 8; j++)
                if (bm[j] > m) {
                    m = bm[j];
                    mi = bi[j];
                }
            a.bmax[2 * bx] = m;
            a.bmax[2 * bx + 1] = __int_as_float(mi);
        }
    }
}
// ---- 12-bit GEMV. Group g = 2 rows = one warp. Planes: sm [G][NC][32] uint4, idx [G] 32 * 2NC words (NF full
// uint4 units unit-major + a tail of TL words per lane), meta [G] 16 B, fallback rows raw.
struct G12Args {
    GemvArgs a;
    const uint4* sm;
    const uint32_t* idx;
    const uint4* meta;
    const bf16* fb;
    int i8 = 0;   // [ink-n4-int8] INT8 g128 planes (sm = codes, idx = scales; kernels/format_g15_tc.cuh)
    int ks = 0;   // [ink-vp-qs] K parts of the fragment order when not tcr_S<K> (the qkv planes: tcr_SQ)
};
// one BF16 pair word (elements 2k, 2k+1 of a chunk) from the sign|mantissa word, the index word, the row's base and
// escape exponents (both pre-shifted to bits 7 / 23)
template <int k>
__device__ __forceinline__ uint32_t dec_pair(uint32_t smw, uint32_t I, uint32_t B, uint32_t ESC) {
    const uint32_t x2 = __byte_perm(smw, 0u, (k & 1) ? 0x4342 : 0x4140);
    const uint32_t f = (x2 | (x2 << 8)) & 0x807f807fu;
    const uint32_t E = (k == 0 ? (I << 7) : k == 1 ? (I << 3) : k == 2 ? (I >> 1) : (I >> 5)) & 0x07800780u;
    const uint32_t X = E + B;
    const uint32_t M = (((E + 0x00800080u) >> 4) & 0x00800080u) * 0xffu;   // 0x7f80 in each escaped half
    return f | (X & ~M) | (ESC & M);
}
struct A_gemv12 {
    G12Args ga;
};
template <int K, bool ESCOPS>
#ifndef EXP12_MINB
#define EXP12_MINB 1
#endif
__device__ __forceinline__ void b_gemv12(const A_gemv12& A_, const dim3 bid_, const dim3 gdim_) {
    const auto& ga = A_.ga;

    constexpr int NC = K / 256, WD = 2 * NC, NF = WD / 4, TL = WD % 4;
    const GemvArgs& a = ga.a;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int g = bid_.x * 8 + w;
    const int r0 = g * 2;
    const int G = (a.N + 1) / 2;
    const bf16* xp = r0 < a.r1 ? a.x0 : r0 < a.r2 ? a.x1 : a.x2;
    uint4 sv[NC], qv[NF + (TL ? 1 : 0)], m = make_uint4(0, 0, 0, 0);
    if (g < G) {
#pragma unroll
        for (int i = 0; i < NC; i++) sv[i] = ga.sm[((size_t)g * NC + i) * 32 + lane];
        const uint32_t* ip = ga.idx + (size_t)g * 32 * WD;
#pragma unroll
        for (int i = 0; i < NF; i++) qv[i] = *(const uint4*)(ip + (i * 32 + lane) * 4);
        if (TL) {
            const uint2 t = *(const uint2*)(ip + NF * 128 + lane * 2);
            qv[NF] = make_uint4(t.x, t.y, 0, 0);
        }
        m = ga.meta[g];
    }
    uint4 xv[NC];
#pragma unroll
    for (int c = 0; c < NC; c++) xv[c] = *(const uint4*)(xp + (c * 32 + lane) * 8);
    float acc[2];
    const uint32_t n = (m.x >> 16) & 0xff;
    if (n == 255) {   // fallback group (warp-uniform): raw BF16 rows, the port's code
        const bf16* W = ga.fb + (size_t)m.y * 2 * K;
#pragma unroll 1
        for (int r = 0; r < 2; r++) {   // one row at a time (rare path, keeps the register budget of the hot path)
            uint4 wv[NC];
#pragma unroll
            for (int c = 0; c < NC; c++) wv[c] = *(const uint4*)(W + (size_t)r * K + (c * 32 + lane) * 8);
            float s = 0.f;
#pragma unroll
            for (int c = 0; c < NC; c++) {
                const uint32_t ww[4] = {wv[c].x, wv[c].y, wv[c].z, wv[c].w};
                const uint32_t xx[4] = {xv[c].x, xv[c].y, xv[c].z, xv[c].w};
#pragma unroll
                for (int k = 0; k < 4; k++)
                    s += __uint_as_float(ww[k] << 16) * __uint_as_float(xx[k] << 16) +
                         __uint_as_float(ww[k] & 0xffff0000u) * __uint_as_float(xx[k] & 0xffff0000u);
            }
            const float t = warp_sum(s);
            if (r == 0) acc[0] = t; else acc[1] = t;
        }
    } else {
        const uint32_t b0 = m.x & 0xff, b1 = (m.x >> 8) & 0xff;
        const uint32_t Bv[2] = {(b0 << 7) | (b0 << 23), (b1 << 7) | (b1 << 23)};
        uint32_t ESC[2] = {0u, 0u};
        if (ESCOPS) {
            const uint32_t ent[6] = {m.y & 0xffff, m.y >> 16, m.z & 0xffff, m.z >> 16, m.w & 0xffff, m.w >> 16};
#pragma unroll
            for (int s = 0; s < 6; s++) {
                const uint32_t e = ent[s], ex = e >> 6;
                const bool mine = s < (int)n && (e & 31) == (uint32_t)lane;
                const uint32_t v = (ex << 7) | (ex << 23);
                if ((e >> 5) & 1) ESC[1] = mine ? v : ESC[1];
                else ESC[0] = mine ? v : ESC[0];
            }
        }
        const uint32_t* sw = (const uint32_t*)sv;
        const uint32_t* iw = (const uint32_t*)qv;
#pragma unroll
        for (int r = 0; r < 2; r++) {
            float s = 0.f;
#pragma unroll
            for (int c = 0; c < NC; c++) {
                const int t = r * NC + c;
                const uint32_t s0 = sw[2 * t], s1 = sw[2 * t + 1], I = iw[t];
                const uint32_t ww[4] = {dec_pair<0>(s0, I, Bv[r], ESC[r]), dec_pair<1>(s0, I, Bv[r], ESC[r]),
                                        dec_pair<2>(s1, I, Bv[r], ESC[r]), dec_pair<3>(s1, I, Bv[r], ESC[r])};
                const uint32_t xx[4] = {xv[c].x, xv[c].y, xv[c].z, xv[c].w};
#pragma unroll
                for (int k = 0; k < 4; k++)
                    s += __uint_as_float(ww[k] << 16) * __uint_as_float(xx[k] << 16) +
                         __uint_as_float(ww[k] & 0xffff0000u) * __uint_as_float(xx[k] & 0xffff0000u);
            }
            acc[r] = warp_sum(s);
        }
    }
    epilogue<2>(a, acc, r0, lane, w, bid_.x);
}
template <int K, bool ESCOPS>
#ifndef EXP12_MINB
#define EXP12_MINB 1
#endif
__global__ void __launch_bounds__(256, EXP12_MINB) k_gemv12(const __grid_constant__ A_gemv12 A_) { b_gemv12<K, ESCOPS>(A_, blockIdx, gridDim); }

// one row per warp (K % 1024 == 0, e.g. wo K = 3072): the warp pair (2g, 2g+1) shares group g; a warp loads only its
// row's units, so the register budget is half and the grid has twice the warps
struct A_gemv12r1 {
    G12Args ga;
};
template <int K, bool ESCOPS>
__device__ __forceinline__ void b_gemv12r1(const A_gemv12r1& A_, const dim3 bid_, const dim3 gdim_) {
    const auto& ga = A_.ga;

    constexpr int NC = K / 256, WD = 2 * NC, US = NC / 2, UI = NC / 4;
    static_assert(NC % 4 == 0, "row-aligned units");
    const GemvArgs& a = ga.a;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int row = bid_.x * 8 + w, g = row >> 1, r = row & 1;
    const bf16* xp = row < a.r1 ? a.x0 : row < a.r2 ? a.x1 : a.x2;
    uint4 sv[US], qv[UI], m = make_uint4(0, 0, 0, 0);
    if (row < a.N) {
#pragma unroll
        for (int i = 0; i < US; i++) sv[i] = ga.sm[((size_t)g * NC + r * US + i) * 32 + lane];
        const uint32_t* ip = ga.idx + (size_t)g * 32 * WD;
#pragma unroll
        for (int i = 0; i < UI; i++) qv[i] = *(const uint4*)(ip + ((r * UI + i) * 32 + lane) * 4);
        m = ga.meta[g];
    }
    uint4 xv[NC];
#pragma unroll
    for (int c = 0; c < NC; c++) xv[c] = *(const uint4*)(xp + (c * 32 + lane) * 8);
    float acc[1];
    const uint32_t n = (m.x >> 16) & 0xff;
    float s = 0.f;
    if (n == 255) {
        const bf16* W = ga.fb + (size_t)m.y * 2 * K + (size_t)r * K;
        uint4 wv[NC];
#pragma unroll
        for (int c = 0; c < NC; c++) wv[c] = *(const uint4*)(W + (c * 32 + lane) * 8);
#pragma unroll
        for (int c = 0; c < NC; c++) {
            const uint32_t ww[4] = {wv[c].x, wv[c].y, wv[c].z, wv[c].w};
            const uint32_t xx[4] = {xv[c].x, xv[c].y, xv[c].z, xv[c].w};
#pragma unroll
            for (int k = 0; k < 4; k++)
                s += __uint_as_float(ww[k] << 16) * __uint_as_float(xx[k] << 16) +
                     __uint_as_float(ww[k] & 0xffff0000u) * __uint_as_float(xx[k] & 0xffff0000u);
        }
    } else {
        const uint32_t b = r ? (m.x >> 8) & 0xff : m.x & 0xff;
        const uint32_t Bv = (b << 7) | (b << 23);
        uint32_t ESC = 0u;
        if (ESCOPS) {
            const uint32_t ent[6] = {m.y & 0xffff, m.y >> 16, m.z & 0xffff, m.z >> 16, m.w & 0xffff, m.w >> 16};
#pragma unroll
            for (int j = 0; j < 6; j++) {
                const uint32_t e = ent[j], ex = e >> 6;
                const bool mine = j < (int)n && (e & 31) == (uint32_t)lane && ((e >> 5) & 1) == (uint32_t)r;
                ESC = mine ? ((ex << 7) | (ex << 23)) : ESC;
            }
        }
        const uint32_t* sw = (const uint32_t*)sv;
        const uint32_t* iw = (const uint32_t*)qv;
#pragma unroll
        for (int c = 0; c < NC; c++) {
            const uint32_t s0 = sw[2 * c], s1 = sw[2 * c + 1], I = iw[c];
            const uint32_t ww[4] = {dec_pair<0>(s0, I, Bv, ESC), dec_pair<1>(s0, I, Bv, ESC), dec_pair<2>(s1, I, Bv, ESC),
                                    dec_pair<3>(s1, I, Bv, ESC)};
            const uint32_t xx[4] = {xv[c].x, xv[c].y, xv[c].z, xv[c].w};
#pragma unroll
            for (int k = 0; k < 4; k++)
                s += __uint_as_float(ww[k] << 16) * __uint_as_float(xx[k] << 16) +
                     __uint_as_float(ww[k] & 0xffff0000u) * __uint_as_float(xx[k] & 0xffff0000u);
        }
    }
    acc[0] = warp_sum(s);
    epilogue<1>(a, acc, row, lane, w, bid_.x);
}
template <int K, bool ESCOPS>
__global__ void __launch_bounds__(256) k_gemv12r1(const __grid_constant__ A_gemv12r1 A_) { b_gemv12r1<K, ESCOPS>(A_, blockIdx, gridDim); }

// decode-only check: writes the BF16 words of every non-fallback group (fallback groups: copies the raw rows)
template <int K>
__global__ void k_dec12(G12Args ga, uint32_t* out) {
    constexpr int NC = K / 256, WD = 2 * NC, NF = WD / 4, TL = WD % 4;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int g = blockIdx.x * 8 + w;
    if (g >= (ga.a.N + 1) / 2) return;
    uint4 sv[NC], qv[NF + 1];
    for (int i = 0; i < NC; i++) sv[i] = ga.sm[((size_t)g * NC + i) * 32 + lane];
    const uint32_t* ip = ga.idx + (size_t)g * 32 * WD;
    for (int i = 0; i < NF; i++) qv[i] = *(const uint4*)(ip + (i * 32 + lane) * 4);
    if (TL) qv[NF] = make_uint4(ip[NF * 128 + lane * 2], ip[NF * 128 + lane * 2 + 1], 0, 0);
    const uint4 m = ga.meta[g];
    const uint32_t n = (m.x >> 16) & 0xff;
    const uint32_t b0 = m.x & 0xff, b1 = (m.x >> 8) & 0xff;
    const uint32_t Bv[2] = {(b0 << 7) | (b0 << 23), (b1 << 7) | (b1 << 23)};
    uint32_t ESC[2] = {0u, 0u};
    const uint32_t ent[6] = {m.y & 0xffff, m.y >> 16, m.z & 0xffff, m.z >> 16, m.w & 0xffff, m.w >> 16};
    for (int s = 0; s < 6; s++)
        if (s < (int)n && n != 255 && (ent[s] & 31) == (uint32_t)lane) ESC[(ent[s] >> 5) & 1] = ((ent[s] >> 6) << 7) | ((ent[s] >> 6) << 23);
    const uint32_t* sw = (const uint32_t*)sv;
    const uint32_t* iw = (const uint32_t*)qv;
    for (int r = 0; r < 2; r++)
        for (int c = 0; c < NC; c++) {
            const int t = r * NC + c;
            uint32_t* o = out + ((size_t)(2 * g + r) * K + (c * 32 + lane) * 8) / 2;
            if (n == 255) {
                const uint32_t* f = (const uint32_t*)(ga.fb + (size_t)m.y * 2 * K + (size_t)r * K + (c * 32 + lane) * 8);
                for (int k = 0; k < 4; k++) o[k] = f[k];
            } else   // one 16 B store per lane ([ink-pf-rowfuse]: 4 x 4 B stores before)
                *(uint4*)o = make_uint4(dec_pair<0>(sw[2 * t], iw[t], Bv[r], ESC[r]), dec_pair<1>(sw[2 * t], iw[t], Bv[r], ESC[r]),
                                        dec_pair<2>(sw[2 * t + 1], iw[t], Bv[r], ESC[r]), dec_pair<3>(sw[2 * t + 1], iw[t], Bv[r], ESC[r]));
        }
}

// load-time check of a G15 matrix: decoded words vs the original BF16 words (review L: round trip at load)
__global__ void k_cmp_u32(const uint32_t* a, const uint32_t* b, size_t n, unsigned long long* bad) {
    unsigned long long c = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) c += a[i] != b[i];
    if (c) atomicAdd(bad, c);
}
