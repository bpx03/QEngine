#pragma once
// [d14-200-s1t7k] dsv4_200 section 5: S1 + T7 sparse reads of a routed expert on the CPU lane (AVX-512, Zen 4).
//
// Expert a(x) = w2 . (silu(w1 x) * (w3 x)). Two cuts of the bytes read, both by fixed per-expert thresholds fitted
// offline (tools/dsv4/d200_t7thr.py; no per-token sort):
//   T7  w3 rows: after w1, keep row i when |silu(min(g_i, CLAMP))| >= t3 (rows of w3 are contiguous: a row list over
//       the unchanged row-major matrix, k_ggv_list; bit-identical per row to k_ggv_any).
//   S1  w2 neurons: keep neuron i when |h_i| ||w2_i|| >= t2 (h = the GLU output the lane feeds the down projection).
//       w2 is stored neuron-major (w2T [INTER][D], the transpose; same IQ type, 256-weight blocks along the D outputs,
//       engine layout "codes then d" of a [INTER][D] matrix), so a neuron is one contiguous run and a skipped neuron is
//       ~2 KB never read. The down product is a column form: y[c] = sum over the kept neurons i (list order) of
//       fma(w_ic, coef_ib, y[c]) with w_ic = +-grid magnitude (exact integer) and coef = h_i x (d x sub-block factor)
//       (one fp32 rounding). Threshold 0 = every neuron: exact against the dense fp32 product of the same weights up
//       to the summation order (the order is fixed: list order, the same in the scalar reference and the kernels).
// The fp32 form keeps a 256-column tile of y in 16 zmm across the neuron list (IQ3_XXS: plane lookups, the tile in
// plane order, un-permuted once per tile); NR rows that share an expert walk the union list once (a row that did not
// pick a neuron gets coef 0: fma(w, 0, acc) = acc, so each row is bit-identical to its own one-row run).
#include <immintrin.h>

#include <cmath>
#include <cstdint>
#include <cstring>

#include "tier_lane_gguf.h"

namespace dsv4 {
namespace cf {

// [d14-200-ud-types] the column form covers the four R16 i-quants only: IQ1_S (w = factor x (grid + delta)) and Q2_K
// (w = d sc q - dmin m) are not +-magnitude x factor, and IQ2_XS has no column kernel; experts with those matrices
// keep the dense lane path (k_ggv_any / k_ggv_nat: all rows, no S1 / T7 cut). A caller wiring S1 / T7 checks this.
inline bool cf_fmt_ok(int mf) { return is_iq4(mf); }

// sub-block factor of a 256-weight block: w = factor[group] x (+-magnitude); 16 groups of 16 weights (IQ2_S has a
// scale per 16, the others per 32 = two equal groups). All factors are exact in fp32 (d: 11 bits, the rest <= 5).
static inline void block_factors(int mf, const uint8_t* c, float d, float f[16]) {
    if (mf == XF_IQ2XXS) {
        for (int k = 0; k < 8; k++) {
            uint32_t aux;
            memcpy(&aux, c + 8 * k + 4, 4);
            f[2 * k] = f[2 * k + 1] = d * (float)(2 * (aux >> 28) + 1) * 0.125f;
        }
    } else if (mf == XF_IQ3XXS) {
        for (int k = 0; k < 8; k++) {
            uint32_t aux;
            memcpy(&aux, c + 64 + 4 * k, 4);
            f[2 * k] = f[2 * k + 1] = d * (float)(2 * (aux >> 28) + 1) * 0.25f;
        }
    } else if (mf == XF_IQ2S) {
        const uint8_t* sc = c + 72;
        for (int k = 0; k < 8; k++) {
            f[2 * k] = d * (float)(2 * (sc[k] & 15) + 1) * 0.125f;
            f[2 * k + 1] = d * (float)(2 * (sc[k] >> 4) + 1) * 0.125f;
        }
    } else {   // IQ3_S
        const uint8_t* sc = c + 104;
        for (int k = 0; k < 8; k++) f[2 * k] = f[2 * k + 1] = d * (float)(1 + 2 * ((sc[k / 2] >> (4 * (k & 1))) & 15));
    }
}
// signed grid magnitudes of a block in weight order (|w| <= 62: int8)
static inline void block_mags(int mf, const uint8_t* c, int8_t w[256]) {
    if (mf == XF_IQ2XXS) {
        for (int k = 0; k < 8; k++) {
            uint32_t aux;
            memcpy(&aux, c + 8 * k + 4, 4);
            for (int l = 0; l < 4; l++) {
                const uint64_t g = gg_iq2xxs_grid[c[8 * k + l]];
                const uint8_t sg = gg_ksign((aux >> (7 * l)) & 127);
                for (int j = 0; j < 8; j++) {
                    const int m = (int)((g >> (8 * j)) & 255);
                    w[32 * k + 8 * l + j] = (int8_t)((sg >> j) & 1 ? -m : m);
                }
            }
        }
    } else if (mf == XF_IQ3XXS) {
        for (int k = 0; k < 8; k++) {
            uint32_t aux;
            memcpy(&aux, c + 64 + 4 * k, 4);
            for (int l = 0; l < 4; l++) {
                const uint8_t sg = gg_ksign((aux >> (7 * l)) & 127);
                const uint32_t g1 = gg_iq3xxs_grid[c[8 * k + 2 * l]], g2 = gg_iq3xxs_grid[c[8 * k + 2 * l + 1]];
                for (int j = 0; j < 4; j++) {
                    const int m1 = (int)((g1 >> (8 * j)) & 255), m2 = (int)((g2 >> (8 * j)) & 255);
                    w[32 * k + 8 * l + j] = (int8_t)((sg >> j) & 1 ? -m1 : m1);
                    w[32 * k + 8 * l + 4 + j] = (int8_t)((sg >> (j + 4)) & 1 ? -m2 : m2);
                }
            }
        }
    } else if (mf == XF_IQ2S) {
        const uint8_t *qs = c, *sg = c + 32, *qh = c + 64;
        for (int k = 0; k < 8; k++)
            for (int l = 0; l < 4; l++) {
                const uint64_t g = gg_iq2s_grid[qs[4 * k + l] | (((qh[k] >> (2 * l)) & 3) << 8)];
                const uint8_t s = sg[4 * k + l];
                for (int j = 0; j < 8; j++) {
                    const int m = (int)((g >> (8 * j)) & 255);
                    w[32 * k + 8 * l + j] = (int8_t)((s >> j) & 1 ? -m : m);
                }
            }
    } else {
        const uint8_t *qs = c, *qh = c + 64, *sg = c + 72;
        for (int k = 0; k < 8; k++)
            for (int i = 0; i < 8; i++) {
                const uint32_t g = gg_iq3s_grid[qs[8 * k + i] | (((qh[k] >> i) & 1) << 8)];
                const uint8_t s = sg[4 * k + i / 2];
                for (int j = 0; j < 4; j++) {
                    const int m = (int)((g >> (8 * j)) & 255);
                    w[32 * k + 4 * i + j] = (int8_t)((s >> (4 * (i & 1) + j)) & 1 ? -m : m);
                }
            }
    }
}

// ---------------------------------------------------------------- selection (fixed thresholds)

// T7: rows of w3 to read. g = w1 x (the lane's phase-1a output). Returns the count; rows ascending.
static inline int sel_w3(const float* g, int n, float t3, float clamp, int* rows) {
    int k = 0;
    for (int i = 0; i < n; i++) {
        const float gg = std::min(g[i], clamp);
        if (std::fabs(gg / (1.f + std::exp(-gg))) >= t3) rows[k++] = i;
    }
    return k;
}
// S1: neurons of w2T to read among cand (ascending; nullptr = 0..n-1): |h_i| x norm_i >= t2
static inline int sel_w2(const float* h, const float* norm, const int* cand, int n, float t2, int* out) {
    int k = 0;
    for (int t = 0; t < n; t++) {
        const int i = cand ? cand[t] : t;
        if (std::fabs(h[i]) * norm[i] >= t2) out[k++] = i;
    }
    return k;
}
// sorted union of two ascending lists -> out (count)
static inline int list_union(const int* a, int na, const int* b, int nb, int* out) {
    int i = 0, j = 0, k = 0;
    while (i < na || j < nb) {
        if (j >= nb || (i < na && a[i] < b[j])) out[k++] = a[i++];
        else if (i >= na || b[j] < a[i]) out[k++] = b[j++];
        else { out[k++] = a[i++]; j++; }
    }
    return k;
}

// ---------------------------------------------------------------- reference (scalar, the kernels' exact order)

// y[r][c] for tiles [t0, t1) of 256 columns; w2T [NI][D] engine layout (q codes, s fp16 d); list idx[0..nl) of
// neurons; coefficient source h[r][i] (0 for a row that does not pick neuron i: the caller zeroes it via hm)
static inline void down_ref(int mf, const uint8_t* q, const uint16_t* s, int D, int t0, int t1, const int* idx,
                            int nl, int nr, const float* const* h, float* const* y) {
    if (!cf::cf_fmt_ok(mf)) abort();   // review types L2: the column form knows the R16 formats only
    const int nb = D / 256, cb = gg_cbytes(mf);
    for (int t = t0; t < t1; t++)
        for (int r = 0; r < nr; r++) {
            float acc[256] = {};
            for (int u = 0; u < nl; u++) {
                const int i = idx[u];
                const uint8_t* c = q + ((size_t)i * nb + t) * cb;
                float f[16];
                int8_t w[256];
                block_factors(mf, c, gg_h2f(s[(size_t)i * nb + t]), f);
                block_mags(mf, c, w);
                for (int e = 0; e < 256; e++) acc[e] = std::fma((float)w[e], h[r][i] * f[e / 16], acc[e]);
            }
            memcpy(y[r] + (size_t)t * 256, acc, sizeof acc);
        }
}

// ---------------------------------------------------------------- AVX-512 fp32 form

// review L1: _mm512_extracti32x4_epi32 needs a constant lane (an unrolled loop variable fails at -O0 / -O1)
static inline __m128i ext4(__m512i v, int m) {
    switch (m) {
        case 0: return _mm512_extracti32x4_epi32(v, 0);
        case 1: return _mm512_extracti32x4_epi32(v, 1);
        case 2: return _mm512_extracti32x4_epi32(v, 2);
        default: return _mm512_extracti32x4_epi32(v, 3);
    }
}
// IQ3_XXS, one (neuron, tile) block into NR plane-order accumulators. acc[r][4 j + m]: plane j, entries 16 m..16 m + 15
// (entry e = weights 4 e .. 4 e + 3; plane j lane e = weight 4 e + j). coef[r][k]: sub-block k (32 weights = entries
// 8 k .. 8 k + 7)
template <int NR>
static inline void blk_p3(const uint8_t* c, const float (*coef)[8], __m512 (*acc)[16]) {
    const gl::Planes& P = gl::planes();
    const __m512i ctrl = _mm512_set1_epi64((long long)(0ull | (0ull << 8) | (7ull << 16) | (7ull << 24) | (14ull << 32) |
                                                       (14ull << 40) | (21ull << 48) | (21ull << 56)));
    const __m512i idx = _mm512_loadu_si512(c);
    const __mmask64 top = _mm512_movepi8_mask(idx);
    const __m512i sw = _mm512_cvtepu32_epi64(_mm256_loadu_si256((const __m256i*)(c + 64)));
    __m512i sg = gl::parity7(_mm512_multishift_epi64_epi8(ctrl, sw));
    // byte e (entry e): bits 0..3 = signs of its 4 weights (the row kernel's layout)
    sg = _mm512_mask_blend_epi8((__mmask64)0xAAAAAAAAAAAAAAAAull, sg,
                                _mm512_and_si512(_mm512_srli_epi16(sg, 4), _mm512_set1_epi8(0x0f)));
    __m512 cf[NR][4];
    for (int r = 0; r < NR; r++)
        for (int m = 0; m < 4; m++) cf[r][m] = gl::two(coef[r][2 * m], coef[r][2 * m + 1]);
#pragma GCC unroll 4
    for (int j = 0; j < 4; j++) {
        const __m512i mag = gl::plane_lookup(P.p3[j], idx, top);
        const __mmask64 sm = _mm512_test_epi8_mask(sg, _mm512_set1_epi8((char)(1 << j)));
        const __m512i sv = _mm512_mask_sub_epi8(mag, sm, _mm512_setzero_si512(), mag);   // |mag| <= 62: no wrap
#pragma GCC unroll 4
        for (int m = 0; m < 4; m++) {
            const __m512 v = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(ext4(sv, m)));
            for (int r = 0; r < NR; r++) acc[r][4 * j + m] = _mm512_fmadd_ps(v, cf[r][m], acc[r][4 * j + m]);
        }
    }
}
// generic: scalar decode to int8 (weight order), vector FMAs; acc[r][g] = weights 16 g .. 16 g + 15
template <int NR>
static inline void blk_gen(int mf, const uint8_t* c, const float (*coef)[16], __m512 (*acc)[16]) {
    alignas(64) int8_t w[256];
    block_mags(mf, c, w);
    for (int g = 0; g < 16; g++) {
        const __m512 v = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_load_si128((const __m128i*)(w + 16 * g))));
        for (int r = 0; r < NR; r++) acc[r][g] = _mm512_fmadd_ps(v, _mm512_set1_ps(coef[r][g]), acc[r][g]);
    }
}

template <int NR>
static inline void down_tiles(int mf, const uint8_t* q, const uint16_t* s, int D, int t0, int t1, const int* idx,
                              int nl, const float* const* h, float* const* y, int pfd) {
    if (!cf::cf_fmt_ok(mf)) abort();   // review types L2: the column form knows the R16 formats only
    const int nb = D / 256, cb = gg_cbytes(mf);
    const bool p3 = mf == XF_IQ3XXS && gg_planes_on();
    for (int t = t0; t < t1; t++) {
        __m512 acc[NR][16];
        for (int r = 0; r < NR; r++)
            for (int a = 0; a < 16; a++) acc[r][a] = _mm512_setzero_ps();
        for (int u = 0; u < nl; u++) {
            const int i = idx[u];
            const size_t bi = (size_t)i * nb + t;
            const uint8_t* c = q + bi * cb;
            if (pfd && u + pfd < nl) {
                const uint8_t* pc = q + ((size_t)idx[u + pfd] * nb + t) * cb;
                _mm_prefetch((const char*)pc, _MM_HINT_T0);
                _mm_prefetch((const char*)pc + 64, _MM_HINT_T0);
            }
            const float d = gg_h2f(s[bi]);
            float f[16];
            block_factors(mf, c, d, f);
            if (p3) {
                float co[NR][8];
                for (int r = 0; r < NR; r++)
                    for (int k = 0; k < 8; k++) co[r][k] = h[r][i] * f[2 * k];
                blk_p3<NR>(c, co, acc);
            } else {
                float co[NR][16];
                for (int r = 0; r < NR; r++)
                    for (int g = 0; g < 16; g++) co[r][g] = h[r][i] * f[g];
                blk_gen<NR>(mf, c, co, acc);
            }
        }
        for (int r = 0; r < NR; r++) {
            float* yo = y[r] + (size_t)t * 256;
            if (p3) {   // plane order -> weight order: plane j lane e -> 4 e + j
                alignas(64) float tmp[4][64];
                for (int j = 0; j < 4; j++)
                    for (int m = 0; m < 4; m++) _mm512_store_ps(tmp[j] + 16 * m, acc[r][4 * j + m]);
                for (int e = 0; e < 64; e++)
                    for (int j = 0; j < 4; j++) yo[4 * e + j] = tmp[j][e];
            } else
                for (int g = 0; g < 16; g++) _mm512_storeu_ps(yo + 16 * g, acc[r][g]);
        }
    }
}

// DSV4_CFPFD=<neurons> software prefetch distance along the list (0 = off)
static inline int cf_pfd() {
    static const int v = getenv("DSV4_CFPFD") ? std::max(0, atoi(getenv("DSV4_CFPFD"))) : 4;   // review L2: >= 0
    return v;
}

// ---------------------------------------------------------------- AVX-512 int8 form (IQ3_XXS)
constexpr int CF_TMAX = 20;   // tiles per down_tiles_i8 call (D 5120); the dispatcher splits larger ranges
// DSV4_CFSPF=0: no segment-ahead L2 prefetch in the int8 form (A/B; results unchanged)
static inline bool cf_spf() {
    static const bool v = !getenv("DSV4_CFSPF") || atoi(getenv("DSV4_CFSPF")) != 0;
    return v;
}
// The lane's precision class (today's down feeds h as int8 per 128 neurons): coefficient c_ik = h_i x f_ik (f = d x
// sub-block factor of neuron i's block in this tile) as int8 with one fp32 scale per (row, sub-block k, neuron-id block
// i / 128); the weights +128 as u8 (|w| <= 62), 4 neurons interleaved per dword, vpdpbusd sums along the neurons;
// -128 x sum(qc) corrects the bias. Integer sums are exact and converted once per neuron-id block, so a row's result
// depends only on its own picks (a union walk adds zeros): bit-identical per row across R.
struct I8Map {   // after the 4-neuron byte interleave (unpack epi8 then epi16): vector v, dword lane d -> entry E
    int E[4][16];
    alignas(64) int32_t K[4][16];   // sub-block of that entry (E / 8)
    I8Map() {
        alignas(64) uint8_t a[64];
        for (int i = 0; i < 64; i++) a[i] = (uint8_t)i;
        const __m512i A = _mm512_load_si512(a), z = _mm512_setzero_si512();
        const __m512i ab0 = _mm512_unpacklo_epi8(A, z), ab1 = _mm512_unpackhi_epi8(A, z);
        __m512i o[4] = {_mm512_unpacklo_epi16(ab0, z), _mm512_unpackhi_epi16(ab0, z), _mm512_unpacklo_epi16(ab1, z),
                        _mm512_unpackhi_epi16(ab1, z)};
        for (int v = 0; v < 4; v++) {
            alignas(64) int32_t t[16];
            _mm512_store_si512(t, o[v]);
            for (int d = 0; d < 16; d++) { E[v][d] = t[d] & 255; K[v][d] = E[v][d] / 8; }
        }
    }
};
static const I8Map& i8map() {
    static const I8Map M;
    return M;
}

// one neuron's IQ3_XXS block: index vector, top mask, sign bytes (entry e: bits 0..3)
struct Dec3 {
    __m512i idx, sg;
    __mmask64 top;
};
static inline Dec3 dec3(const uint8_t* c) {
    const __m512i ctrl = _mm512_set1_epi64((long long)(0ull | (0ull << 8) | (7ull << 16) | (7ull << 24) | (14ull << 32) |
                                                       (14ull << 40) | (21ull << 48) | (21ull << 56)));
    Dec3 r;
    r.idx = _mm512_loadu_si512(c);
    r.top = _mm512_movepi8_mask(r.idx);
    const __m512i sw = _mm512_cvtepu32_epi64(_mm256_loadu_si256((const __m256i*)(c + 64)));
    __m512i sg = gl::parity7(_mm512_multishift_epi64_epi8(ctrl, sw));
    r.sg = _mm512_mask_blend_epi8((__mmask64)0xAAAAAAAAAAAAAAAAull, sg,
                                  _mm512_and_si512(_mm512_srli_epi16(sg, 4), _mm512_set1_epi8(0x0f)));
    return r;
}
// plane j of a decoded block: signed weight + 128 as u8
static inline __m512i plane_u8(const gl::Planes& P, const Dec3& b, int j) {
    const __m512i mag = gl::plane_lookup(P.p3[j], b.idx, b.top);
    const __mmask64 sm = _mm512_test_epi8_mask(b.sg, _mm512_set1_epi8((char)(1 << j)));
    const __m512i sv = _mm512_mask_sub_epi8(mag, sm, _mm512_setzero_si512(), mag);
    return _mm512_xor_si512(sv, _mm512_set1_epi8((char)0x80));
}

template <int NR, int JP>
static inline void down_tiles_i8(const uint8_t* q, const uint16_t* s, int D, int t0, int t1, const int* idx, int nl,
                                 const float* const* h, float* const* y, int pfd) {
    constexpr int CB = 96;
    const int nb = D / 256;
    const gl::Planes& P = gl::planes();
    const I8Map& M = i8map();
    __m512i kv[4];
    for (int v = 0; v < 4; v++) kv[v] = _mm512_load_si512(M.K[v]);
    alignas(64) float tall[CF_TMAX][NR][16][16];   // fp32 tile accumulators per tile [plane j x 4 + v][lane d]
    alignas(64) float cf[NR][128][8];        // coefficients of one segment
    alignas(64) int8_t qa[NR][136][8];       // int8 coefficients (+ slack: 64-byte reads of a lone last quad)
    alignas(64) int32_t aq[NR][32][16];      // per quad: dword k = 4 neurons' qa at k (lanes 0..7)
    alignas(64) int32_t corr[NR][16];        // 128 x sum qa per k (lanes 0..7)
    alignas(64) float scl[NR][16];           // scale per k (lanes 0..7)
    int mem[128];
    alignas(64) static const uint8_t qperm[64] = {   // 2 quads x 32 B: byte 4 k + m <- byte 8 m + k
        0, 8, 16, 24, 1, 9, 17, 25, 2, 10, 18, 26, 3, 11, 19, 27, 4, 12, 20, 28, 5, 13, 21, 29, 6, 14, 22, 30, 7, 15, 23, 31,
        32, 40, 48, 56, 33, 41, 49, 57, 34, 42, 50, 58, 35, 43, 51, 59, 36, 44, 52, 60, 37, 45, 53, 61, 38, 46, 54, 62, 39, 47, 55, 63};
    const __m512i qp = _mm512_load_si512(qperm);
    // [d14-200-s1t7-wire] segment-major: each segment (list entries of one 128-id block) runs every tile of [t0, t1) before
    // the next one, so a neuron's blocks of the range (contiguous in w2T) are read together and the next segment's spans
    // are prefetched into L2 a segment ahead (a tile-major walk read 98 B at a 1,920 B stride: DRAM latency bound).
    // Per tile the segments add in list order as before: the same arithmetic, bit-identical outputs
    memset(tall, 0, sizeof(tall[0]) * (t1 - t0));
    const bool spf = cf_spf();
    auto seg_pf = [&](int a, int e) {   // L2 prefetch of the codes + d of list entries [a, e), tiles [t0, t1)
        for (int u = a; u < e; u++) {
            const char* c0 = (const char*)(q + ((size_t)idx[u] * nb + t0) * CB);
            const char* c1 = (const char*)(q + ((size_t)idx[u] * nb + t1) * CB);
            for (const char* pc = (const char*)((uintptr_t)c0 & ~(uintptr_t)63); pc < c1; pc += 64) _mm_prefetch(pc, _MM_HINT_T1);
            _mm_prefetch((const char*)(s + (size_t)idx[u] * nb + t0), _MM_HINT_T1);
        }
    };
    for (int u0 = 0; u0 < nl;) {
        const int us = u0, blk = idx[u0] >> 7;
        int n = 0;
        while (u0 < nl && n < 128 && (idx[u0] >> 7) == blk) mem[n++] = idx[u0++];   // review M2: bounded
        const int nq = (n + 3) / 4;
        for (int p = n; p < nq * 4; p++) mem[p] = -1;   // pad: coefficient 0, weights of mem[0]
        if (spf) {
            if (us == 0) seg_pf(us, u0);
            int ue = u0;
            while (ue < nl && ue - u0 < 128 && (idx[ue] >> 7) == (idx[u0] >> 7)) ue++;
            seg_pf(u0, ue);
        }
        for (int t = t0; t < t1; t++) {
            float (*tacc)[16][16] = tall[t - t0];
            // coefficients, scales, int8, quads
            for (int p = 0; p < nq * 4; p++) {
                if (mem[p] < 0) {
                    for (int r = 0; r < NR; r++) _mm256_store_ps(cf[r][p], _mm256_setzero_ps());
                    continue;
                }
                const size_t bi = (size_t)mem[p] * nb + t;
                const __m256i aux = _mm256_loadu_si256((const __m256i*)(q + bi * CB + 64));
                const __m256 fk = _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_slli_epi32(_mm256_srli_epi32(aux, 28), 1),
                                                                      _mm256_set1_epi32(1)));
                const float d4 = gg_h2f(s[bi]) * 0.25f;
                for (int r = 0; r < NR; r++) _mm256_store_ps(cf[r][p], _mm256_mul_ps(fk, _mm256_set1_ps(d4 * h[r][mem[p]])));
            }
            for (int r = 0; r < NR; r++) {
                __m512 mx = _mm512_setzero_ps();
                for (int p = 0; p < nq * 4; p += 2) mx = _mm512_max_ps(mx, _mm512_abs_ps(_mm512_load_ps(cf[r][p])));
                const __m256 m8 = _mm256_max_ps(_mm512_castps512_ps256(mx), _mm512_extractf32x8_ps(mx, 1));
                const __m256 sc = _mm256_mul_ps(m8, _mm256_set1_ps(1.f / 127.f));
                const __m256 inv = _mm256_blendv_ps(_mm256_div_ps(_mm256_set1_ps(127.f), m8), _mm256_setzero_ps(),
                                                    _mm256_cmp_ps(m8, _mm256_setzero_ps(), _CMP_EQ_OQ));
                _mm256_store_ps(scl[r], sc);
                const __m512 iv = _mm512_insertf32x8(_mm512_castps256_ps512(inv), inv, 1);
                __m512i sum = _mm512_setzero_si512();
                for (int p = 0; p < nq * 4; p += 2) {
                    const __m512i qi = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_load_ps(cf[r][p]), iv));
                    sum = _mm512_add_epi32(sum, qi);
                    _mm_store_si128((__m128i*)qa[r][p], _mm512_cvtepi32_epi8(qi));
                }
                const __m256i s8 = _mm256_add_epi32(_mm512_castsi512_si256(sum), _mm512_extracti32x8_epi32(sum, 1));
                _mm256_store_si256((__m256i*)corr[r], _mm256_slli_epi32(s8, 7));
                for (int qd = 0; qd < nq; qd += 2) {   // 2 quads per 64 B (a lone last quad reads the next 32 B: unused)
                    const __m512i v = _mm512_permutexvar_epi8(qp, _mm512_load_si512(qa[r][4 * qd]));
                    _mm256_store_si256((__m256i*)aq[r][qd], _mm512_castsi512_si256(v));
                    if (qd + 1 < nq) _mm256_store_si256((__m256i*)aq[r][qd + 1], _mm512_extracti32x8_epi32(v, 1));
                }
            }
            // integer walk over the quads, JP planes per pass (fewer live accumulators at NR >= 2; the block's index /
            // sign decode is repeated per pass, the plane lookups are not)
            for (int j0 = 0; j0 < 4; j0 += JP) {
            __m512i acc[NR][4 * JP];
            for (int r = 0; r < NR; r++)
                for (int a = 0; a < 4 * JP; a++) acc[r][a] = _mm512_setzero_si512();
            for (int qd = 0; qd < nq; qd++) {
                const uint8_t* c[4];
                for (int m = 0; m < 4; m++) {
                    const int i = mem[4 * qd + m] < 0 ? mem[0] : mem[4 * qd + m];
                    c[m] = q + ((size_t)i * nb + t) * CB;
                }
                if (pfd && j0 == 0 && qd + 1 < nq)
                    for (int m = 0; m < 4; m++) {
                        const int i = mem[4 * qd + 4 + m] < 0 ? mem[0] : mem[4 * qd + 4 + m];
                        const char* pc = (const char*)(q + ((size_t)i * nb + t) * CB);
                        _mm_prefetch(pc, _MM_HINT_T0);
                        _mm_prefetch(pc + 64, _MM_HINT_T0);
                    }
                const Dec3 b0 = dec3(c[0]), b1 = dec3(c[1]), b2 = dec3(c[2]), b3 = dec3(c[3]);
                constexpr bool JIT = NR >= 3;   // activation vectors per use (register pressure) or once per quad
                __m512i av[JIT ? 1 : NR][4];
                if (!JIT)
                    for (int r = 0; r < NR; r++) {
                        const __m512i a8 = _mm512_castsi256_si512(_mm256_load_si256((const __m256i*)aq[r][qd]));
                        for (int v = 0; v < 4; v++) av[r][v] = _mm512_permutexvar_epi32(kv[v], a8);
                    }
#pragma GCC unroll 4
                for (int jj = 0; jj < JP; jj++) {
                    const int j = j0 + jj;
                    const __m512i A = plane_u8(P, b0, j), B = plane_u8(P, b1, j), C = plane_u8(P, b2, j), Dd = plane_u8(P, b3, j);
                    const __m512i ab0 = _mm512_unpacklo_epi8(A, B), ab1 = _mm512_unpackhi_epi8(A, B);
                    const __m512i cd0 = _mm512_unpacklo_epi8(C, Dd), cd1 = _mm512_unpackhi_epi8(C, Dd);
                    const __m512i o[4] = {_mm512_unpacklo_epi16(ab0, cd0), _mm512_unpackhi_epi16(ab0, cd0),
                                          _mm512_unpacklo_epi16(ab1, cd1), _mm512_unpackhi_epi16(ab1, cd1)};
                    for (int r = 0; r < NR; r++) {
                        if (JIT) {
                            const __m512i a8 = _mm512_castsi256_si512(_mm256_load_si256((const __m256i*)aq[r][qd]));
                            for (int v = 0; v < 4; v++)
                                acc[r][4 * jj + v] = _mm512_dpbusd_epi32(acc[r][4 * jj + v], o[v], _mm512_permutexvar_epi32(kv[v], a8));
                        } else
                            for (int v = 0; v < 4; v++) acc[r][4 * jj + v] = _mm512_dpbusd_epi32(acc[r][4 * jj + v], o[v], av[JIT ? 0 : r][v]);
                    }
                }
            }
            // segment end: fp32 tile += (int - 128 sum qa) x scale
            for (int r = 0; r < NR; r++) {
                const __m512i c8 = _mm512_castsi256_si512(_mm256_load_si256((const __m256i*)corr[r]));
                const __m512 s8 = _mm512_castps256_ps512(_mm256_load_ps(scl[r]));
                for (int v = 0; v < 4; v++) {
                    const __m512i cv = _mm512_permutexvar_epi32(kv[v], c8);
                    const __m512 sv = _mm512_permutexvar_ps(kv[v], s8);
                    for (int jj = 0; jj < JP; jj++) {
                        float* ta = tacc[r][4 * (j0 + jj) + v];
                        _mm512_store_ps(ta, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(acc[r][4 * jj + v], cv)), sv,
                                                            _mm512_load_ps(ta)));
                    }
                }
            }
            }
        }
    }
    for (int t = t0; t < t1; t++)
        for (int r = 0; r < NR; r++) {   // (plane j, vector v, lane d) -> column 4 E + j
            float* yo = y[r] + (size_t)t * 256;
            for (int j = 0; j < 4; j++)
                for (int v = 0; v < 4; v++)
                    for (int d = 0; d < 16; d++) yo[4 * M.E[v][d] + j] = tall[t - t0][r][4 * j + v][d];
        }
}

}  // namespace cf

// int8 form (IQ3_XXS w2T): the lane's precision class, bit-identical per row across R. Other types: fp32 form
static inline void k_cf_down_i8(int mf, const uint8_t* q, const uint16_t* s, int D, int t0, int t1, const int* idx,
                                int nl, int nr, const float* const* h, float* const* y) {
    if (!cf::cf_fmt_ok(mf)) abort();   // review types L2: the column form knows the R16 formats only
    if (nr <= 0) return;   // review M1: chunks of 4 rows (per row bit-identical, the rule of the int8 form)
    if (nr > 4) {
        k_cf_down_i8(mf, q, s, D, t0, t1, idx, nl, 4, h, y);
        k_cf_down_i8(mf, q, s, D, t0, t1, idx, nl, nr - 4, h + 4, y + 4);
        return;
    }
    if (t1 - t0 > cf::CF_TMAX) {   // (tiles are independent)
        k_cf_down_i8(mf, q, s, D, t0, t0 + cf::CF_TMAX, idx, nl, nr, h, y);
        k_cf_down_i8(mf, q, s, D, t0 + cf::CF_TMAX, t1, idx, nl, nr, h, y);
        return;
    }
    const int pfd = cf::cf_pfd();
    if (mf != XF_IQ3XXS) {
        switch (nr) {
            case 1: cf::down_tiles<1>(mf, q, s, D, t0, t1, idx, nl, h, y, pfd); break;
            case 2: cf::down_tiles<2>(mf, q, s, D, t0, t1, idx, nl, h, y, pfd); break;
            case 3: cf::down_tiles<3>(mf, q, s, D, t0, t1, idx, nl, h, y, pfd); break;
            default: cf::down_tiles<4>(mf, q, s, D, t0, t1, idx, nl, h, y, pfd); break;
        }
        return;
    }
    // planes per pass by NR (DSV4_CFJP=1|2|4 forces one; outputs are identical for any JP)
    static const int jpf = getenv("DSV4_CFJP") ? atoi(getenv("DSV4_CFJP")) : 0;
    const int jp = jpf ? jpf : nr == 1 ? 4 : nr == 2 ? 2 : 1;
#define CF_I8(NR_)                                                                                    \
    (jp == 4 ? cf::down_tiles_i8<NR_, 4>(q, s, D, t0, t1, idx, nl, h, y, pfd)                          \
     : jp == 2 ? cf::down_tiles_i8<NR_, 2>(q, s, D, t0, t1, idx, nl, h, y, pfd)                        \
               : cf::down_tiles_i8<NR_, 1>(q, s, D, t0, t1, idx, nl, h, y, pfd))
    switch (nr) {
        case 1: CF_I8(1); break;
        case 2: CF_I8(2); break;
        case 3: CF_I8(3); break;
        default: CF_I8(4); break;
    }
#undef CF_I8
}

// Column-form down over a neuron list: tiles [t0, t1) of 256 outputs of nr (1..4) rows; each row's h[r] holds 0 for
// the list's neurons it did not pick (union lists). Output overwritten.
// Lists must be strictly ascending (sel_w3 / sel_w2 / list_union of ascending lists); nr >= 1, any count (chunks of 4).
static inline void k_cf_down(int mf, const uint8_t* q, const uint16_t* s, int D, int t0, int t1, const int* idx, int nl,
                             int nr, const float* const* h, float* const* y) {
    if (!cf::cf_fmt_ok(mf)) abort();   // review types L2: the column form knows the R16 formats only
    if (nr <= 0) return;   // review M1
    if (nr > 4) {
        k_cf_down(mf, q, s, D, t0, t1, idx, nl, 4, h, y);
        k_cf_down(mf, q, s, D, t0, t1, idx, nl, nr - 4, h + 4, y + 4);
        return;
    }
    const int pfd = cf::cf_pfd();
    switch (nr) {
        case 1: cf::down_tiles<1>(mf, q, s, D, t0, t1, idx, nl, h, y, pfd); break;
        case 2: cf::down_tiles<2>(mf, q, s, D, t0, t1, idx, nl, h, y, pfd); break;
        case 3: cf::down_tiles<3>(mf, q, s, D, t0, t1, idx, nl, h, y, pfd); break;
        default: cf::down_tiles<4>(mf, q, s, D, t0, t1, idx, nl, h, y, pfd); break;
    }
}

// T7 row list over an unchanged row-major matrix [N][K]: y[rows[t]] for t < n; bit-identical per row to k_ggv_any
static inline void k_ggv_list(int mf, const uint8_t* q, const uint16_t* s, int K, const int* rows, int n,
                              const int8_t* a, const float* ascl, float* y, const int8_t* ap = nullptr) {
    if (!cf::cf_fmt_ok(mf)) abort();   // review types L2: the column form knows the R16 formats only
    alignas(64) int8_t loc[GG_PERM_MAXK];
    const int kind = gg_plane_kind(mf, K);
    if (kind && !ap) {
        gg_perm_act(kind, a, K, loc);
        ap = loc;
    }
    for (int t = 0; t < n; t++) k_ggv_any(mf, q, s, K, rows[t], rows[t] + 1, a, ascl, y, ap);
}

// w2T column norms ||w2_i|| (fp32 of the dequantized neuron run) for the S1 rule; one pass at load / admission
static inline void cf_norms(int mf, const uint8_t* q, const uint16_t* s, int NI, int D, float* norm) {
    if (!cf::cf_fmt_ok(mf)) abort();   // review types L2: the column form knows the R16 formats only
    const int nb = D / 256, cb = gg_cbytes(mf);
    float y[256];
    for (int i = 0; i < NI; i++) {
        double e = 0;
        for (int t = 0; t < nb; t++) {
            gg_deq_block((XFmt)mf, q + ((size_t)i * nb + t) * cb, gg_h2f(s[(size_t)i * nb + t]), y);
            for (int c = 0; c < 256; c++) e += (double)y[c] * y[c];
        }
        norm[i] = (float)std::sqrt(e);
    }
}

}  // namespace dsv4
