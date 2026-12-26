#pragma once
// AVX-512BW GGUF i-quant lane kernels for Skylake-SP / Cascade Lake / Cooper Lake
// (AVX-512F/DQ/CD/BW/VL only; no VNNI, VBMI, BITALG, GFNI, or vpgather).
//   - Plain activation order (gg_perm_act copies in order; keeps LMR multi-row k_ggv_rows active).
//   - Scalar-to-ZMM L1 table blk_decode512, __mmask64 _mm512_mask_subs_epi8, and vpmaddubsw/vpmaddwd dot4_512.
//   - 4-row unrolled single-activation GEMV (gg_row4_dot_*) for activation reuse and memory-level parallelism.
//   - Same 16-lane FP32 accumulation and _mm512_reduce_add_ps order as AVX2 (0-ULP bit-exact).
//   - All symbols have internal linkage so the three tier objects never collide.
#include <immintrin.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "format_gguf_iq.h"

namespace dsv4 {

namespace gl_skx {
namespace {
static inline float h2f(uint16_t h) { return _cvtsh_ss(h); }
static inline uint32_t ld32(const uint8_t* p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}
static inline __m512 two(float a, float b) {
    return _mm512_insertf32x8(_mm512_set1_ps(a), _mm256_set1_ps(b), 1);
}

static inline void signs32(__m512i v, int off, uint64_t sm[4]) {
    const __m512i d = off ? _mm512_srli_epi64(v, off) : v;
    const __m512i f01 = _mm512_or_si512(_mm512_and_si512(d, _mm512_set1_epi64(0x0000007full)),
                                        _mm512_and_si512(_mm512_slli_epi64(d, 1), _mm512_set1_epi64(0x00007f00ull)));
    const __m512i f23 = _mm512_or_si512(_mm512_and_si512(_mm512_slli_epi64(d, 2), _mm512_set1_epi64(0x007f0000ull)),
                                        _mm512_and_si512(_mm512_slli_epi64(d, 3), _mm512_set1_epi64(0x7f000000ull)));
    __m512i f = _mm512_or_si512(f01, f23);
    const __m512i lut = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4));
    const __m512i m4 = _mm512_set1_epi8(0x0f);
    const __m512i pc = _mm512_add_epi8(_mm512_shuffle_epi8(lut, _mm512_and_si512(f, m4)),
                                       _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(f, 4), m4)));
    f = _mm512_or_si512(f, _mm512_and_si512(_mm512_slli_epi16(pc, 7), _mm512_set1_epi8((char)0x80)));
    _mm256_storeu_si256((__m256i*)sm, _mm512_cvtepi64_epi32(f));
}

static inline __m512i dot4_512(__m512i g, __m512i av, uint64_t m) {
    const __m512i sa = _mm512_mask_subs_epi8(av, (__mmask64)m, _mm512_setzero_si512(), av);
    return _mm512_madd_epi16(_mm512_maddubs_epi16(g, sa), _mm512_set1_epi16(1));
}

template <int MF>
static inline void blk_decode512(const uint8_t* c, __m512i g[4], uint64_t sm[4]) {
    if constexpr (MF == XF_IQ2XXS) {
        for (int m = 0; m < 4; m++) {
            const uint8_t* q = c + 16 * m;
            const __m256i lo = _mm256_setr_epi64x((long long)gg_iq2xxs_grid[q[0]], (long long)gg_iq2xxs_grid[q[1]],
                                                  (long long)gg_iq2xxs_grid[q[2]], (long long)gg_iq2xxs_grid[q[3]]);
            const __m256i hi = _mm256_setr_epi64x((long long)gg_iq2xxs_grid[q[8]], (long long)gg_iq2xxs_grid[q[9]],
                                                  (long long)gg_iq2xxs_grid[q[10]], (long long)gg_iq2xxs_grid[q[11]]);
            g[m] = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
        }
        signs32(_mm512_loadu_si512(c), 32, sm);
    } else if constexpr (MF == XF_IQ3XXS) {
        for (int m = 0; m < 4; m++) {
            const uint8_t* q = c + 16 * m;
            const __m256i lo = _mm256_setr_epi32(
                (int)gg_iq3xxs_grid[q[0]], (int)gg_iq3xxs_grid[q[1]], (int)gg_iq3xxs_grid[q[2]], (int)gg_iq3xxs_grid[q[3]],
                (int)gg_iq3xxs_grid[q[4]], (int)gg_iq3xxs_grid[q[5]], (int)gg_iq3xxs_grid[q[6]], (int)gg_iq3xxs_grid[q[7]]);
            const __m256i hi = _mm256_setr_epi32(
                (int)gg_iq3xxs_grid[q[8]], (int)gg_iq3xxs_grid[q[9]], (int)gg_iq3xxs_grid[q[10]], (int)gg_iq3xxs_grid[q[11]],
                (int)gg_iq3xxs_grid[q[12]], (int)gg_iq3xxs_grid[q[13]], (int)gg_iq3xxs_grid[q[14]], (int)gg_iq3xxs_grid[q[15]]);
            g[m] = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
        }
        signs32(_mm512_cvtepu32_epi64(_mm256_loadu_si256((const __m256i*)(c + 64))), 0, sm);
    } else if constexpr (MF == XF_IQ2S) {
        for (int m = 0; m < 4; m++) {
            const uint8_t* q = c + 8 * m;
            const uint32_t h0 = c[64 + 2 * m], h1 = c[64 + 2 * m + 1];
            const __m256i lo = _mm256_setr_epi64x(
                (long long)gg_iq2s_grid[q[0] | ((h0 & 3u) << 8)],
                (long long)gg_iq2s_grid[q[1] | (((h0 >> 2) & 3u) << 8)],
                (long long)gg_iq2s_grid[q[2] | (((h0 >> 4) & 3u) << 8)],
                (long long)gg_iq2s_grid[q[3] | (((h0 >> 6) & 3u) << 8)]);
            const __m256i hi = _mm256_setr_epi64x(
                (long long)gg_iq2s_grid[q[4] | ((h1 & 3u) << 8)],
                (long long)gg_iq2s_grid[q[5] | (((h1 >> 2) & 3u) << 8)],
                (long long)gg_iq2s_grid[q[6] | (((h1 >> 4) & 3u) << 8)],
                (long long)gg_iq2s_grid[q[7] | (((h1 >> 6) & 3u) << 8)]);
            g[m] = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
        }
        memcpy(sm, c + 32, 32);
    } else {   // XF_IQ3S
        for (int m = 0; m < 4; m++) {
            const uint8_t* q = c + 16 * m;
            const uint32_t h0 = c[64 + 2 * m], h1 = c[64 + 2 * m + 1];
            auto G = [&](int i, uint32_t h) { return (int)gg_iq3s_grid[q[i] | (((h >> (i & 7)) & 1u) << 8)]; };
            const __m256i lo = _mm256_setr_epi32(G(0, h0), G(1, h0), G(2, h0), G(3, h0), G(4, h0), G(5, h0), G(6, h0), G(7, h0));
            const __m256i hi = _mm256_setr_epi32(G(8, h1), G(9, h1), G(10, h1), G(11, h1), G(12, h1), G(13, h1), G(14, h1), G(15, h1));
            g[m] = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
        }
        memcpy(sm, c + 72, 32);
    }
}

static inline __m512i hsum_p3(const __m512i dv[4]) {
    __m512i s2[4];
    for (int m = 0; m < 4; m++) {
        const __m512i s1 = _mm512_add_epi32(dv[m], _mm512_shuffle_epi32(dv[m], (_MM_PERM_ENUM)0x4E));
        s2[m] = _mm512_add_epi32(s1, _mm512_shuffle_epi32(s1, (_MM_PERM_ENUM)0xB1));
    }
    const __m512i p01 = _mm512_permutex2var_epi32(
        s2[0], _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 0, 0, 0, 0, 0, 0, 0, 0), s2[1]);
    const __m512i p23 = _mm512_permutex2var_epi32(
        s2[2], _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 8, 12, 16, 20, 24, 28), s2[3]);
    return _mm512_mask_blend_epi32((__mmask16)0xFF00, p01, p23);
}

static inline __m512i hsum_p2(const __m512i dv0[4], const __m512i dv1[4]) {
    const __m512i p = hsum_p3(dv0);
    const __m512i q = hsum_p3(dv1);
    const __m512i ev = _mm512_permutex2var_epi32(
        p, _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30), q);
    const __m512i od = _mm512_permutex2var_epi32(
        p, _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31), q);
    return _mm512_add_epi32(ev, od);
}

static inline void blk_dots_vec(const __m512i g[4], const uint64_t sm[4], const __m512i av[4], __m512i dv[4]) {
    for (int m = 0; m < 4; m++) dv[m] = dot4_512(g[m], av[m], sm[m]);
}

static inline __m512 iq2xxs_p2_scale(const uint8_t* c0, const uint8_t* c1, const uint16_t* ds, int p, int DS, const float* ascl) {
    const __m256i aux0 = _mm256_setr_epi32((int)ld32(c0 + 4), (int)ld32(c0 + 12), (int)ld32(c0 + 20), (int)ld32(c0 + 28),
                                           (int)ld32(c0 + 36), (int)ld32(c0 + 44), (int)ld32(c0 + 52), (int)ld32(c0 + 60));
    const __m256i aux1 = _mm256_setr_epi32((int)ld32(c1 + 4), (int)ld32(c1 + 12), (int)ld32(c1 + 20), (int)ld32(c1 + 28),
                                           (int)ld32(c1 + 36), (int)ld32(c1 + 44), (int)ld32(c1 + 52), (int)ld32(c1 + 60));
    const __m512i aux = _mm512_inserti64x4(_mm512_castsi256_si512(aux0), aux1, 1);
    const __m512 sc = _mm512_cvtepi32_ps(_mm512_add_epi32(_mm512_slli_epi32(_mm512_srli_epi32(aux, 28), 1), _mm512_set1_epi32(1)));
    const float d0 = h2f(ds[2 * p * DS]) * 0.125f, d1 = h2f(ds[(2 * p + 1) * DS]) * 0.125f;
    const float f0 = d0 * ascl[4 * p], f1 = d0 * ascl[4 * p + 1], f2 = d1 * ascl[4 * p + 2], f3 = d1 * ascl[4 * p + 3];
    const __m512 fv = _mm512_permutexvar_ps(_mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3),
                                            _mm512_broadcast_f32x4(_mm_setr_ps(f0, f1, f2, f3)));
    return _mm512_mul_ps(sc, fv);
}

static inline __m512 iq3xxs_p3_scale(const uint8_t* c, uint16_t d16, float as0, float as1) {
    const __m512i sw = _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(c + 64)));
    const __m512i sc = _mm512_srli_epi32(_mm512_permutexvar_epi32(
        _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7), sw), 28);
    const float d = h2f(d16) * 0.25f;
    return _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(_mm512_slli_epi32(sc, 1), _mm512_set1_epi32(1))),
                         two(d * as0, d * as1));
}

static inline __m512 iq3s_p3_scale(const uint8_t* c, uint16_t d16, float as0, float as1) {
    const __m512i nsh = _mm512_setr_epi32(0, 0, 4, 4, 8, 8, 12, 12, 16, 16, 20, 20, 24, 24, 28, 28);
    const __m512i nib = _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32((int)ld32(c + 104)), nsh), _mm512_set1_epi32(15));
    const float d = h2f(d16);
    return _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(_mm512_slli_epi32(nib, 1), _mm512_set1_epi32(1))),
                         two(d * as0, d * as1));
}
}  // namespace
}  // namespace gl_skx

constexpr int GG_PERM_MAXK = 8192;
static inline int gg_planes_on() {
    static const int on = getenv("DSV4_GG_GATHER") ? 0 : 1;
    return on;
}
static inline int gg_plane_kind(int mf, int K) {
    if (!gg_planes_on() || K > GG_PERM_MAXK) return 0;
    if (mf == XF_IQ2XXS) return (K / 256) % 2 == 0 ? 2 : 0;
    if (mf == XF_IQ3XXS || mf == XF_IQ3S) return 3;
    return 0;
}
static inline void gg_perm_act(int kind, const int8_t* a, int K, int8_t* ap) {
    (void)kind;
    memcpy(ap, a, (size_t)K);
}

template <int MF, bool NAT = false>
static inline float gg_row_dot(const uint8_t* c, const uint16_t* ds, int nb, const int8_t* a, const float* ascl) {
    __m512 acc = _mm512_setzero_ps();
    constexpr int CB = MF == XF_IQ2XXS ? 64 : MF == XF_IQ3XXS ? 96 : MF == XF_IQ2S ? 80 : 108;
    constexpr int CS = NAT ? CB + 2 : CB, DS = NAT ? CS / 2 : 1;
    const __m512i idx4 = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    for (int b = 0; b < nb; b++, c += CS, a += 256) {
        const float d = gl_skx::h2f(ds[b * DS]);
        const float da0 = d * ascl[2 * b], da1 = d * ascl[2 * b + 1];
        __m512i g[4];
        uint64_t sm[4];
        gl_skx::blk_decode512<MF>(c, g, sm);
        if constexpr (MF == XF_IQ2XXS) {
            uint32_t aux[8];
            for (int k = 0; k < 8; k++) aux[k] = gl_skx::ld32(c + 8 * k + 4);
            for (int m = 0; m < 4; m++) {
                const __m512i dt = gl_skx::dot4_512(g[m], _mm512_loadu_si512(a + 64 * m), sm[m]);
                const float da = m < 2 ? da0 : da1;
                const float f0 = (float)(2 * (int)(aux[2 * m] >> 28) + 1) * 0.125f * da;
                const float f1 = (float)(2 * (int)(aux[2 * m + 1] >> 28) + 1) * 0.125f * da;
                acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dt), gl_skx::two(f0, f1), acc);
            }
        } else if constexpr (MF == XF_IQ3XXS) {
            uint32_t w[8];
            memcpy(w, c + 64, 32);
            for (int m = 0; m < 4; m++) {
                const __m512i dt = gl_skx::dot4_512(g[m], _mm512_loadu_si512(a + 64 * m), sm[m]);
                const float da = (m < 2 ? da0 : da1) * 0.25f;
                acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dt),
                                      gl_skx::two((float)(2 * (int)(w[2 * m] >> 28) + 1) * da,
                                                  (float)(2 * (int)(w[2 * m + 1] >> 28) + 1) * da), acc);
            }
        } else if constexpr (MF == XF_IQ2S) {
            const uint8_t* sc = c + 72;
            for (int m = 0; m < 4; m++) {
                const __m512i dt = gl_skx::dot4_512(g[m], _mm512_loadu_si512(a + 64 * m), sm[m]);
                const float da = (m < 2 ? da0 : da1) * 0.125f;
                const uint8_t s0 = sc[2 * m], s1 = sc[2 * m + 1];
                const __m512 fv = _mm512_permutexvar_ps(
                    idx4, _mm512_broadcast_f32x4(_mm_setr_ps(
                              (float)(2 * (s0 & 15) + 1) * da, (float)(2 * (s0 >> 4) + 1) * da,
                              (float)(2 * (s1 & 15) + 1) * da, (float)(2 * (s1 >> 4) + 1) * da)));
                acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dt), fv, acc);
            }
        } else {   // XF_IQ3S
            const uint8_t* sc = c + 104;
            for (int m = 0; m < 4; m++) {
                const __m512i dt = gl_skx::dot4_512(g[m], _mm512_loadu_si512(a + 64 * m), sm[m]);
                const float da = m < 2 ? da0 : da1;
                acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dt),
                                      gl_skx::two((float)(1 + 2 * (sc[m] & 15)) * da, (float)(1 + 2 * (sc[m] >> 4)) * da), acc);
            }
        }
    }
    return _mm512_reduce_add_ps(acc);
}

template <int MF, bool NAT = false>
static inline void gg_row4_dot(const uint8_t* const c[4], const uint16_t* const ds[4], int nb, const int8_t* a,
                               const float* ascl, float out[4], const uint8_t* const pf[4] = nullptr) {
    __m512 acc[4];
    for (int i = 0; i < 4; i++) acc[i] = _mm512_setzero_ps();
    constexpr int CB = MF == XF_IQ2XXS ? 64 : MF == XF_IQ3XXS ? 96 : MF == XF_IQ2S ? 80 : 108;
    constexpr int CS = NAT ? CB + 2 : CB, DS = NAT ? CS / 2 : 1;
    const __m512i idx4 = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    for (int b = 0; b < nb; b++, a += 256) {
        if (pf) {
            for (int i = 0; i < 4; i++)
                if (pf[i]) {
                    _mm_prefetch((const char*)(pf[i] + b * CS), _MM_HINT_T0);
                    if (CS > 64) _mm_prefetch((const char*)(pf[i] + b * CS + 64), _MM_HINT_T0);
                }
        }
        const __m512i av[4] = {
            _mm512_loadu_si512(a + 0), _mm512_loadu_si512(a + 64),
            _mm512_loadu_si512(a + 128), _mm512_loadu_si512(a + 192)};
        const float as0 = ascl[2 * b], as1 = ascl[2 * b + 1];
        for (int i = 0; i < 4; i++) {
            const uint8_t* ci = c[i] + (size_t)b * CS;
            const float d = gl_skx::h2f(ds[i][b * DS]);
            const float da0 = d * as0, da1 = d * as1;
            __m512i g[4];
            uint64_t sm[4];
            gl_skx::blk_decode512<MF>(ci, g, sm);
            if constexpr (MF == XF_IQ2XXS) {
                uint32_t aux[8];
                for (int k = 0; k < 8; k++) aux[k] = gl_skx::ld32(ci + 8 * k + 4);
                for (int m = 0; m < 4; m++) {
                    const __m512i dt = gl_skx::dot4_512(g[m], av[m], sm[m]);
                    const float da = m < 2 ? da0 : da1;
                    const float f0 = (float)(2 * (int)(aux[2 * m] >> 28) + 1) * 0.125f * da;
                    const float f1 = (float)(2 * (int)(aux[2 * m + 1] >> 28) + 1) * 0.125f * da;
                    acc[i] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dt), gl_skx::two(f0, f1), acc[i]);
                }
            } else if constexpr (MF == XF_IQ3XXS) {
                uint32_t w[8];
                memcpy(w, ci + 64, 32);
                for (int m = 0; m < 4; m++) {
                    const __m512i dt = gl_skx::dot4_512(g[m], av[m], sm[m]);
                    const float da = (m < 2 ? da0 : da1) * 0.25f;
                    acc[i] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dt),
                                             gl_skx::two((float)(2 * (int)(w[2 * m] >> 28) + 1) * da,
                                                         (float)(2 * (int)(w[2 * m + 1] >> 28) + 1) * da), acc[i]);
                }
            } else if constexpr (MF == XF_IQ2S) {
                const uint8_t* sc = ci + 72;
                for (int m = 0; m < 4; m++) {
                    const __m512i dt = gl_skx::dot4_512(g[m], av[m], sm[m]);
                    const float da = (m < 2 ? da0 : da1) * 0.125f;
                    const uint8_t s0 = sc[2 * m], s1 = sc[2 * m + 1];
                    const __m512 fv = _mm512_permutexvar_ps(
                        idx4, _mm512_broadcast_f32x4(_mm_setr_ps(
                                  (float)(2 * (s0 & 15) + 1) * da, (float)(2 * (s0 >> 4) + 1) * da,
                                  (float)(2 * (s1 & 15) + 1) * da, (float)(2 * (s1 >> 4) + 1) * da)));
                    acc[i] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dt), fv, acc[i]);
                }
            } else {
                const uint8_t* sc = ci + 104;
                for (int m = 0; m < 4; m++) {
                    const __m512i dt = gl_skx::dot4_512(g[m], av[m], sm[m]);
                    const float da = m < 2 ? da0 : da1;
                    acc[i] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dt),
                                             gl_skx::two((float)(1 + 2 * (sc[m] & 15)) * da, (float)(1 + 2 * (sc[m] >> 4)) * da), acc[i]);
                }
            }
        }
    }
    for (int i = 0; i < 4; i++) out[i] = _mm512_reduce_add_ps(acc[i]);
}

template <bool NAT = false>
static inline float gg_row_dot_p2(const uint8_t* c, const uint16_t* ds, int nb, const int8_t* ap, const float* ascl,
                                   const uint8_t* pf = nullptr) {
    constexpr int CS = NAT ? 66 : 64, DS = NAT ? 33 : 1;
    __m512 acc = _mm512_setzero_ps();
    for (int p = 0; p < nb / 2; p++, c += 2 * CS, ap += 512) {
        if (pf) {
            _mm_prefetch((const char*)(pf + 2 * CS * p), _MM_HINT_T0);
            _mm_prefetch((const char*)(pf + 2 * CS * p + 64), _MM_HINT_T0);
            if (NAT) _mm_prefetch((const char*)(pf + 2 * CS * p + 128), _MM_HINT_T0);
        }
        __m512i g[4], dv0[4], dv1[4], av[4];
        uint64_t sm[4];
        gl_skx::blk_decode512<XF_IQ2XXS>(c, g, sm);
        for (int m = 0; m < 4; m++) av[m] = _mm512_loadu_si512(ap + 64 * m);
        gl_skx::blk_dots_vec(g, sm, av, dv0);
        gl_skx::blk_decode512<XF_IQ2XXS>(c + CS, g, sm);
        for (int m = 0; m < 4; m++) av[m] = _mm512_loadu_si512(ap + 256 + 64 * m);
        gl_skx::blk_dots_vec(g, sm, av, dv1);
        const __m512i dot = gl_skx::hsum_p2(dv0, dv1);
        const __m512 f = gl_skx::iq2xxs_p2_scale(c, c + CS, ds, p, DS, ascl);
        acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot), f, acc);
    }
    return _mm512_reduce_add_ps(acc);
}

template <bool NAT = false>
static inline void gg_row4_dot_p2(const uint8_t* const c[4], const uint16_t* const ds[4], int nb, const int8_t* ap,
                                  const float* ascl, float out[4], const uint8_t* const pf[4] = nullptr) {
    constexpr int CS = NAT ? 66 : 64, DS = NAT ? 33 : 1;
    __m512 acc[4];
    for (int i = 0; i < 4; i++) acc[i] = _mm512_setzero_ps();
    for (int p = 0; p < nb / 2; p++, ap += 512) {
        if (pf) {
            for (int i = 0; i < 4; i++)
                if (pf[i]) {
                    _mm_prefetch((const char*)(pf[i] + 2 * CS * p), _MM_HINT_T0);
                    _mm_prefetch((const char*)(pf[i] + 2 * CS * p + 64), _MM_HINT_T0);
                    if (NAT) _mm_prefetch((const char*)(pf[i] + 2 * CS * p + 128), _MM_HINT_T0);
                }
        }
        __m512i av0[4], av1[4];
        for (int m = 0; m < 4; m++) {
            av0[m] = _mm512_loadu_si512(ap + 64 * m);
            av1[m] = _mm512_loadu_si512(ap + 256 + 64 * m);
        }
        for (int i = 0; i < 4; i++) {
            const uint8_t* ci = c[i] + (size_t)2 * CS * p;
            __m512i g[4], dv0[4], dv1[4];
            uint64_t sm[4];
            gl_skx::blk_decode512<XF_IQ2XXS>(ci, g, sm);
            gl_skx::blk_dots_vec(g, sm, av0, dv0);
            gl_skx::blk_decode512<XF_IQ2XXS>(ci + CS, g, sm);
            gl_skx::blk_dots_vec(g, sm, av1, dv1);
            const __m512i dot = gl_skx::hsum_p2(dv0, dv1);
            const __m512 f = gl_skx::iq2xxs_p2_scale(ci, ci + CS, ds[i], p, DS, ascl);
            acc[i] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot), f, acc[i]);
        }
    }
    for (int i = 0; i < 4; i++) out[i] = _mm512_reduce_add_ps(acc[i]);
}

template <bool NAT = false>
static inline float gg_row_dot_p3(const uint8_t* c, const uint16_t* ds, int nb, const int8_t* ap, const float* ascl,
                                   const uint8_t* pf = nullptr) {
    constexpr int CS = NAT ? 98 : 96, DS = NAT ? 49 : 1;
    __m512 acc = _mm512_setzero_ps();
    for (int b = 0; b < nb; b++, c += CS, ap += 256) {
        if (pf) {
            _mm_prefetch((const char*)(pf + CS * b), _MM_HINT_T0);
            _mm_prefetch((const char*)(pf + CS * b + 64), _MM_HINT_T0);
        }
        __m512i g[4], dv[4], av[4];
        uint64_t sm[4];
        gl_skx::blk_decode512<XF_IQ3XXS>(c, g, sm);
        for (int m = 0; m < 4; m++) av[m] = _mm512_loadu_si512(ap + 64 * m);
        gl_skx::blk_dots_vec(g, sm, av, dv);
        const __m512i dot = gl_skx::hsum_p3(dv);
        const __m512 f = gl_skx::iq3xxs_p3_scale(c, ds[b * DS], ascl[2 * b], ascl[2 * b + 1]);
        acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot), f, acc);
    }
    return _mm512_reduce_add_ps(acc);
}

template <bool NAT = false>
static inline void gg_row4_dot_p3(const uint8_t* const c[4], const uint16_t* const ds[4], int nb, const int8_t* ap,
                                  const float* ascl, float out[4], const uint8_t* const pf[4] = nullptr) {
    constexpr int CS = NAT ? 98 : 96, DS = NAT ? 49 : 1;
    __m512 acc[4];
    for (int i = 0; i < 4; i++) acc[i] = _mm512_setzero_ps();
    for (int b = 0; b < nb; b++, ap += 256) {
        if (pf) {
            for (int i = 0; i < 4; i++)
                if (pf[i]) {
                    _mm_prefetch((const char*)(pf[i] + CS * b), _MM_HINT_T0);
                    _mm_prefetch((const char*)(pf[i] + CS * b + 64), _MM_HINT_T0);
                }
        }
        const __m512i av[4] = {
            _mm512_loadu_si512(ap + 0), _mm512_loadu_si512(ap + 64),
            _mm512_loadu_si512(ap + 128), _mm512_loadu_si512(ap + 192)};
        const float as0 = ascl[2 * b], as1 = ascl[2 * b + 1];
        for (int i = 0; i < 4; i++) {
            const uint8_t* ci = c[i] + (size_t)b * CS;
            __m512i g[4], dv[4];
            uint64_t sm[4];
            gl_skx::blk_decode512<XF_IQ3XXS>(ci, g, sm);
            gl_skx::blk_dots_vec(g, sm, av, dv);
            const __m512i dot = gl_skx::hsum_p3(dv);
            const __m512 f = gl_skx::iq3xxs_p3_scale(ci, ds[i][b * DS], as0, as1);
            acc[i] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot), f, acc[i]);
        }
    }
    for (int i = 0; i < 4; i++) out[i] = _mm512_reduce_add_ps(acc[i]);
}

template <bool NAT = false>
static inline float gg_row_dot_p3s(const uint8_t* c, const uint16_t* ds, int nb, const int8_t* ap, const float* ascl,
                                    const uint8_t* pf = nullptr) {
    constexpr int CS = NAT ? 110 : 108, DS = NAT ? 55 : 1;
    __m512 acc = _mm512_setzero_ps();
    for (int b = 0; b < nb; b++, c += CS, ap += 256) {
        if (pf) {
            _mm_prefetch((const char*)(pf + CS * b), _MM_HINT_T0);
            _mm_prefetch((const char*)(pf + CS * b + 64), _MM_HINT_T0);
        }
        __m512i g[4], dv[4], av[4];
        uint64_t sm[4];
        gl_skx::blk_decode512<XF_IQ3S>(c, g, sm);
        for (int m = 0; m < 4; m++) av[m] = _mm512_loadu_si512(ap + 64 * m);
        gl_skx::blk_dots_vec(g, sm, av, dv);
        const __m512i dot = gl_skx::hsum_p3(dv);
        const __m512 f = gl_skx::iq3s_p3_scale(c, ds[b * DS], ascl[2 * b], ascl[2 * b + 1]);
        acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot), f, acc);
    }
    return _mm512_reduce_add_ps(acc);
}

template <bool NAT = false>
static inline void gg_row4_dot_p3s(const uint8_t* const c[4], const uint16_t* const ds[4], int nb, const int8_t* ap,
                                   const float* ascl, float out[4], const uint8_t* const pf[4] = nullptr) {
    constexpr int CS = NAT ? 110 : 108, DS = NAT ? 55 : 1;
    __m512 acc[4];
    for (int i = 0; i < 4; i++) acc[i] = _mm512_setzero_ps();
    for (int b = 0; b < nb; b++, ap += 256) {
        if (pf) {
            for (int i = 0; i < 4; i++)
                if (pf[i]) {
                    _mm_prefetch((const char*)(pf[i] + CS * b), _MM_HINT_T0);
                    _mm_prefetch((const char*)(pf[i] + CS * b + 64), _MM_HINT_T0);
                }
        }
        const __m512i av[4] = {
            _mm512_loadu_si512(ap + 0), _mm512_loadu_si512(ap + 64),
            _mm512_loadu_si512(ap + 128), _mm512_loadu_si512(ap + 192)};
        const float as0 = ascl[2 * b], as1 = ascl[2 * b + 1];
        for (int i = 0; i < 4; i++) {
            const uint8_t* ci = c[i] + (size_t)b * CS;
            __m512i g[4], dv[4];
            uint64_t sm[4];
            gl_skx::blk_decode512<XF_IQ3S>(ci, g, sm);
            gl_skx::blk_dots_vec(g, sm, av, dv);
            const __m512i dot = gl_skx::hsum_p3(dv);
            const __m512 f = gl_skx::iq3s_p3_scale(ci, ds[i][b * DS], as0, as1);
            acc[i] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot), f, acc[i]);
        }
    }
    for (int i = 0; i < 4; i++) out[i] = _mm512_reduce_add_ps(acc[i]);
}

template <int NR, bool NAT = false>
static inline void gg_rows_dot_p2(const uint8_t* c, const uint16_t* ds, int nb, const int8_t* const* ap,
                                  const float* const* ascl, float* out) {
    constexpr int CS = NAT ? 66 : 64, DS = NAT ? 33 : 1;
    __m512 acc[NR];
    for (int i = 0; i < NR; i++) acc[i] = _mm512_setzero_ps();
    const __m512i idx4 = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    for (int p = 0; p < nb / 2; p++, c += 2 * CS) {
        __m512i g0[4], g1[4];
        uint64_t sm0[4], sm1[4];
        gl_skx::blk_decode512<XF_IQ2XXS>(c, g0, sm0);
        gl_skx::blk_decode512<XF_IQ2XXS>(c + CS, g1, sm1);
        const __m256i aux0 = _mm256_setr_epi32((int)gl_skx::ld32(c + 4), (int)gl_skx::ld32(c + 12), (int)gl_skx::ld32(c + 20), (int)gl_skx::ld32(c + 28),
                                               (int)gl_skx::ld32(c + 36), (int)gl_skx::ld32(c + 44), (int)gl_skx::ld32(c + 52), (int)gl_skx::ld32(c + 60));
        const __m256i aux1 = _mm256_setr_epi32((int)gl_skx::ld32(c + CS + 4), (int)gl_skx::ld32(c + CS + 12), (int)gl_skx::ld32(c + CS + 20), (int)gl_skx::ld32(c + CS + 28),
                                               (int)gl_skx::ld32(c + CS + 36), (int)gl_skx::ld32(c + CS + 44), (int)gl_skx::ld32(c + CS + 52), (int)gl_skx::ld32(c + CS + 60));
        const __m512i aux = _mm512_inserti64x4(_mm512_castsi256_si512(aux0), aux1, 1);
        const __m512 sc = _mm512_cvtepi32_ps(_mm512_add_epi32(_mm512_slli_epi32(_mm512_srli_epi32(aux, 28), 1), _mm512_set1_epi32(1)));
        const float d0 = gl_skx::h2f(ds[2 * p * DS]) * 0.125f, d1 = gl_skx::h2f(ds[(2 * p + 1) * DS]) * 0.125f;
#pragma GCC unroll 6
        for (int i = 0; i < NR; i++) {
            const float* as = ascl[i];
            const float f0 = d0 * as[4 * p], f1 = d0 * as[4 * p + 1], f2 = d1 * as[4 * p + 2], f3 = d1 * as[4 * p + 3];
            const __m512 fv = _mm512_permutexvar_ps(idx4, _mm512_broadcast_f32x4(_mm_setr_ps(f0, f1, f2, f3)));
            const __m512 f = _mm512_mul_ps(sc, fv);
            const int8_t* a = ap[i] + 512 * p;
            __m512i dv0[4], dv1[4];
            for (int m = 0; m < 4; m++) dv0[m] = gl_skx::dot4_512(g0[m], _mm512_loadu_si512(a + 64 * m), sm0[m]);
            for (int m = 0; m < 4; m++) dv1[m] = gl_skx::dot4_512(g1[m], _mm512_loadu_si512(a + 256 + 64 * m), sm1[m]);
            const __m512i dot = gl_skx::hsum_p2(dv0, dv1);
            acc[i] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot), f, acc[i]);
        }
    }
    for (int i = 0; i < NR; i++) out[i] = _mm512_reduce_add_ps(acc[i]);
}

template <int NR, bool NAT = false>
static inline void gg_rows_dot_p3(const uint8_t* c, const uint16_t* ds, int nb, const int8_t* const* ap,
                                  const float* const* ascl, float* out) {
    constexpr int CS = NAT ? 98 : 96, DS = NAT ? 49 : 1;
    __m512 acc[NR];
    for (int i = 0; i < NR; i++) acc[i] = _mm512_setzero_ps();
    const __m512i dsel = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    for (int b = 0; b < nb; b++, c += CS) {
        __m512i g[4];
        uint64_t sm[4];
        gl_skx::blk_decode512<XF_IQ3XXS>(c, g, sm);
        const __m512i sw = _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(c + 64)));
        const __m512i sc = _mm512_srli_epi32(_mm512_permutexvar_epi32(dsel, sw), 28);
        const __m512 scf = _mm512_cvtepi32_ps(_mm512_add_epi32(_mm512_slli_epi32(sc, 1), _mm512_set1_epi32(1)));
        const float d = gl_skx::h2f(ds[b * DS]) * 0.25f;
#pragma GCC unroll 6
        for (int i = 0; i < NR; i++) {
            const float da0 = d * ascl[i][2 * b], da1 = d * ascl[i][2 * b + 1];
            const __m512 f = _mm512_mul_ps(scf, gl_skx::two(da0, da1));
            const int8_t* a = ap[i] + 256 * b;
            __m512i dv[4];
            for (int m = 0; m < 4; m++) dv[m] = gl_skx::dot4_512(g[m], _mm512_loadu_si512(a + 64 * m), sm[m]);
            const __m512i dot = gl_skx::hsum_p3(dv);
            acc[i] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot), f, acc[i]);
        }
    }
    for (int i = 0; i < NR; i++) out[i] = _mm512_reduce_add_ps(acc[i]);
}

// AVX2 path for IQ1_S / IQ2_XS / Q2_K (no VBMI or GFNI required; internal linkage).
namespace gl_x {
namespace {
static inline float h2f(uint16_t h) { return _cvtsh_ss(h); }

// _mm512_reduce_add_ps of the 16 lanes (lo = lanes 0-7, hi = lanes 8-15), same order
static inline float reduce16(__m256 lo, __m256 hi) {
    const __m256 t3 = _mm256_add_ps(hi, lo);
    const __m128 t6 = _mm_add_ps(_mm256_extractf128_ps(t3, 1), _mm256_castps256_ps128(t3));
    const __m128 t8 = _mm_add_ps(t6, _mm_shuffle_ps(t6, t6, _MM_SHUFFLE(1, 0, 3, 2)));
    return _mm_cvtss_f32(t8) + _mm_cvtss_f32(_mm_shuffle_ps(t8, t8, _MM_SHUFFLE(1, 1, 1, 1)));
}
// u8 x s8, 4 products per int32 lane (vpdpbusd's grouping without the accumulator)
static inline __m256i dot4(__m256i g, __m256i a) { return _mm256_madd_epi16(_mm256_maddubs_epi16(g, a), _mm256_set1_epi16(1)); }
// 32 sign bits (bit i = weight i) -> 0xFF bytes
static inline __m256i smask32(uint32_t s) {
    const __m256i v = _mm256_shuffle_epi8(_mm256_set1_epi32((int)s),
                                          _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                                                           2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3));
    const __m256i bit = _mm256_set1_epi64x((long long)0x8040201008040201ull);
    return _mm256_cmpeq_epi8(_mm256_and_si256(v, bit), bit);
}
// lanes with a sign bit negated, saturating (as _mm512_mask_subs_epi8: a -128 stays in range, review L10)
// (a ^ m) -s m: m = 0 -> a; m = -1 -> saturating -a (-128 -> 127); every byte of m must be 0x00 or 0xFF.
static inline __m256i sneg(__m256i a, __m256i m) { return _mm256_subs_epi8(_mm256_xor_si256(a, m), m); }
// gg_ksign(i) (7 sign bits + parity) expanded to 8 bytes of 0x00 / 0xFF.
namespace {
struct KsMask {
    uint64_t v[128];
};
static constexpr KsMask ksmask_make() {
    KsMask t{};
    for (int i = 0; i < 128; i++) {
        int pc = 0;
        for (int b = 0; b < 7; b++) pc += i >> b & 1;
        const unsigned s = (unsigned)i | (unsigned)(pc & 1) << 7;   // gg_ksign
        uint64_t x = 0;
        for (int b = 0; b < 8; b++)
            if (s >> b & 1) x |= 0xFFull << (8 * b);
        t.v[i] = x;
    }
    return t;
}
alignas(64) static constexpr KsMask g_ksmask = ksmask_make();
}  // namespace
static inline __m256i kmask4(uint32_t aux) {   // the masks of gg_ksign (format_gguf_iq.h) of the 7-bit fields at bits 0 / 7 / 14 / 21
    return _mm256_setr_epi64x((long long)g_ksmask.v[aux & 127], (long long)g_ksmask.v[(aux >> 7) & 127],
                              (long long)g_ksmask.v[(aux >> 14) & 127], (long long)g_ksmask.v[(aux >> 21) & 127]);
}
// per lane: the sum of the 8 dwords of v[j] -> lane j (8 vectors -> 8 lanes)
static inline __m256i hsum8x8(const __m256i* v) {
    const __m256i a = _mm256_hadd_epi32(_mm256_hadd_epi32(v[0], v[1]), _mm256_hadd_epi32(v[2], v[3]));   // [v0 v1 v2 v3 | v0 v1 v2 v3] halves
    const __m256i b = _mm256_hadd_epi32(_mm256_hadd_epi32(v[4], v[5]), _mm256_hadd_epi32(v[6], v[7]));
    return _mm256_add_epi32(_mm256_permute2x128_si256(a, b, 0x20), _mm256_permute2x128_si256(a, b, 0x31));
}
// per lane: lane k = the sum of dwords 4k .. 4k + 3 of v[0..3] (32 dwords -> 8 lanes)
static inline __m256i hsum4x4(const __m256i* v) {
    const __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(v[0], v[1]), _mm256_hadd_epi32(v[2], v[3]));   // L0 L2 L4 L6 | L1 L3 L5 L7
    return _mm256_permutevar8x32_epi32(h, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
}
// per group of 16: lo = groups 0-7 from dv[0..3] (32 weights each), hi = 8-15 from dv[4..7]
static inline void grp16(const __m256i* dv, __m256i& lo, __m256i& hi) {
    lo = hsum4x4(dv);
    hi = hsum4x4(dv + 4);
}
static inline uint16_t ld16(const uint8_t* p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}
}  // namespace
}  // namespace gl_x
namespace {
static inline void gg_act_sums16_skx(const int8_t* a, int K, int32_t* S) {
    const __m256i one = _mm256_set1_epi8(1);
    for (int b = 0; b < K / 256; b++) {
        __m256i dv[8], lo, hi;
        for (int c = 0; c < 8; c++) dv[c] = gl_x::dot4(one, _mm256_loadu_si256((const __m256i*)(a + 256 * b + 32 * c)));
        gl_x::grp16(dv, lo, hi);
        _mm256_storeu_si256((__m256i*)(S + 16 * b), lo);
        _mm256_storeu_si256((__m256i*)(S + 16 * b + 8), hi);
    }
}
static inline __m256i iq1s_tv(__m256i G, __m256i Sv, __m256i q) {
    const __m256i sg = _mm256_srai_epi32(_mm256_slli_epi32(q, 16), 31);
    return _mm256_add_epi32(_mm256_slli_epi32(_mm256_sub_epi32(G, Sv), 3), _mm256_sub_epi32(_mm256_xor_si256(Sv, sg), sg));
}
static inline __m256 iq1s_fv(__m256i q, float da) {
    const __m256i sc = _mm256_add_epi32(_mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(q, 12), _mm256_set1_epi32(7)), 1), _mm256_set1_epi32(1));
    return _mm256_mul_ps(_mm256_cvtepi32_ps(sc), _mm256_set1_ps(da));
}
static inline __m256 iq2xs_fv(const uint8_t* sc, int k0, float da) {
    const __m256i nb8 = _mm256_setr_epi32(sc[k0 / 2] & 15, sc[k0 / 2] >> 4, sc[k0 / 2 + 1] & 15, sc[k0 / 2 + 1] >> 4,
                                          sc[k0 / 2 + 2] & 15, sc[k0 / 2 + 2] >> 4, sc[k0 / 2 + 3] & 15, sc[k0 / 2 + 3] >> 4);
    return _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_slli_epi32(nb8, 1), _mm256_set1_epi32(1))), _mm256_set1_ps(da));
}
template <int MF, int CS, int DS>
static inline float gg_row_dot_x(const uint8_t* c, const uint16_t* ds, int nb, const int8_t* a, const float* ascl,
                                 const int32_t* S) {
    __m256 lo = _mm256_setzero_ps(), hi = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++, c += CS, a += 256, S += 16) {
        const float d = gl_x::h2f(ds[b * DS]);
        const float da0 = d * ascl[2 * b], da1 = d * ascl[2 * b + 1];
        __m256i dv[8], Tl, Th;
        if constexpr (MF == XF_IQ1S) {
            uint16_t qh[8];
            memcpy(qh, c + 32, 16);
            for (int k = 0; k < 8; k++) {
                const uint8_t* q = c + 4 * k;
                const uint32_t h = qh[k];
                const __m256i g = _mm256_setr_epi64x((long long)gg_iq1s_u1.v[q[0] | ((h & 7) << 8)], (long long)gg_iq1s_u1.v[q[1] | (((h >> 3) & 7) << 8)],
                                                     (long long)gg_iq1s_u1.v[q[2] | (((h >> 6) & 7) << 8)], (long long)gg_iq1s_u1.v[q[3] | (((h >> 9) & 7) << 8)]);
                dv[k] = gl_x::dot4(g, _mm256_loadu_si256((const __m256i*)(a + 32 * k)));
            }
            __m256i Gl, Gh;
            gl_x::grp16(dv, Gl, Gh);
            const __m256i ql = _mm256_setr_epi32(qh[0], qh[0], qh[1], qh[1], qh[2], qh[2], qh[3], qh[3]);
            const __m256i qhh = _mm256_setr_epi32(qh[4], qh[4], qh[5], qh[5], qh[6], qh[6], qh[7], qh[7]);
            const __m256i Sl = _mm256_loadu_si256((const __m256i*)S), Sh = _mm256_loadu_si256((const __m256i*)(S + 8));
            Tl = iq1s_tv(Gl, Sl, ql);
            Th = iq1s_tv(Gh, Sh, qhh);
            lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(Tl), iq1s_fv(ql, da0 * 0.125f), lo);
            hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(Th), iq1s_fv(qhh, da1 * 0.125f), hi);
        } else if constexpr (MF == XF_IQ2XS) {
            for (int k = 0; k < 8; k++) {
                uint16_t q[4];
                memcpy(q, c + 8 * k, 8);
                const __m256i g = _mm256_setr_epi64x((long long)gg_iq2xs_grid[q[0] & 511], (long long)gg_iq2xs_grid[q[1] & 511],
                                                     (long long)gg_iq2xs_grid[q[2] & 511], (long long)gg_iq2xs_grid[q[3] & 511]);
                const __m256i m = _mm256_setr_epi64x((long long)gl_x::g_ksmask.v[q[0] >> 9], (long long)gl_x::g_ksmask.v[q[1] >> 9],
                                                     (long long)gl_x::g_ksmask.v[q[2] >> 9], (long long)gl_x::g_ksmask.v[q[3] >> 9]);
                dv[k] = gl_x::dot4(g, gl_x::sneg(_mm256_loadu_si256((const __m256i*)(a + 32 * k)), m));
            }
            gl_x::grp16(dv, Tl, Th);
            const uint8_t* sc = c + 64;
            lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(Tl), iq2xs_fv(sc, 0, da0 * 0.125f), lo);
            hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(Th), iq2xs_fv(sc, 8, da1 * 0.125f), hi);
        } else {   // XF_Q2K
            const float dm = gl_x::h2f(ds[b * DS + 1]);
            const __m256i m3 = _mm256_set1_epi8(3);
            for (int k = 0; k < 8; k++) {   // weights 32 k .. + 31 = (qs[32 (k / 4) + i] >> 2 (k % 4)) & 3
                const __m256i v = _mm256_and_si256(_mm256_srli_epi16(_mm256_loadu_si256((const __m256i*)(c + 16 + 32 * (k / 4))), 2 * (k % 4)), m3);
                dv[k] = gl_x::dot4(v, _mm256_loadu_si256((const __m256i*)(a + 32 * k)));
            }
            gl_x::grp16(dv, Tl, Th);
            const __m256i sl = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)c)), sh = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(c + 8)));
            const __m256i m15 = _mm256_set1_epi32(15);
            const __m256 Fl = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(sl, m15)), _mm256_set1_ps(da0));
            const __m256 Fh = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(sh, m15)), _mm256_set1_ps(da1));
            const __m256 Ml = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(sl, 4)), _mm256_set1_ps(dm * ascl[2 * b]));
            const __m256 Mh = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(sh, 4)), _mm256_set1_ps(dm * ascl[2 * b + 1]));
            lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(Tl), Fl, lo);
            hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(Th), Fh, hi);
            lo = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i*)S)), Ml, lo);
            hi = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i*)(S + 8))), Mh, hi);
        }
    }
    return gl_x::reduce16(lo, hi);
}
static inline bool gg_is_x(int mf) { return mf == XF_IQ1S || mf == XF_IQ2XS || mf == XF_Q2K; }
// Plane kind is 0 for IQ1_S / IQ2_XS / Q2_K, so a is always non-null; apg matches the AVX-512 signature.
static inline void k_ggv_x(int mf, bool nat, const uint8_t* q, const uint16_t* s, int K, int r0, int r1, const int8_t* a,
                           const float* ascl, float* y, const int8_t* apg = nullptr) {
    (void)apg;
    const int nb = K / 256;
    alignas(64) int32_t S[GG_PERM_MAXK / 16];
    if (K > GG_PERM_MAXK || K % 256 || !a) abort();
    if (mf != XF_IQ2XS) gg_act_sums16_skx(a, K, S);
#define GGX_ROWS(MF_, CB_, SB_)                                                                                         \
    for (int r = r0; r < r1; r++) {                                                                                     \
        if (nat) {                                                                                                      \
            const uint8_t* row = q + (size_t)r * nb * (CB_ + SB_);                                                     \
            const int so = MF_ == XF_Q2K ? CB_ : 0, co = MF_ == XF_Q2K ? 0 : SB_;                                      \
            y[r] = gg_row_dot_x<MF_, CB_ + SB_, (CB_ + SB_) / 2>(row + co, (const uint16_t*)(row + so), nb, a, ascl, S); \
        } else                                                                                                          \
            y[r] = gg_row_dot_x<MF_, CB_, SB_ / 2>(q + (size_t)r * nb * CB_, s + (size_t)r * nb * (SB_ / 2), nb, a, ascl, S); \
    }
    if (mf == XF_IQ1S) { GGX_ROWS(XF_IQ1S, 48, 2) }
    else if (mf == XF_IQ2XS) { GGX_ROWS(XF_IQ2XS, 72, 2) }
    else { GGX_ROWS(XF_Q2K, 80, 4) }
#undef GGX_ROWS
}
}  // namespace

static inline int gg_pfd() {
    static const int v = getenv("DSV4_GGPFD") ? atoi(getenv("DSV4_GGPFD")) : 2;
    return v;
}
static inline bool gg_row4_on() {
    static const bool on = !(getenv("DSV4_NO_ROW4") && atoi(getenv("DSV4_NO_ROW4")) != 0);
    return on;
}

static inline void k_ggv_any(int mf, const uint8_t* q, const uint16_t* s, int K, int r0, int r1, const int8_t* a,
                             const float* ascl, float* y, const int8_t* ap = nullptr) {
    if (gg_is_x(mf)) return k_ggv_x(mf, false, q, s, K, r0, r1, a, ascl, y, ap);
    const int nb = K / 256, cb = gg_cbytes(mf);
    const int kind = gg_plane_kind(mf, K);
    const int pfd = gg_pfd();
    const bool r4 = gg_row4_on();
    if (kind) {
        if (!ap) ap = a;
        int r = r0;
        if (r4) {
            for (; r + 4 <= r1; r += 4) {
                const uint8_t* cp[4] = {
                    q + (size_t)r * nb * cb, q + (size_t)(r + 1) * nb * cb,
                    q + (size_t)(r + 2) * nb * cb, q + (size_t)(r + 3) * nb * cb};
                const uint16_t* dp[4] = {
                    s + (size_t)r * nb, s + (size_t)(r + 1) * nb,
                    s + (size_t)(r + 2) * nb, s + (size_t)(r + 3) * nb};
                const uint8_t* pf[4] = {
                    pfd && r + pfd < r1 ? cp[0] + (size_t)pfd * nb * cb : nullptr,
                    pfd && r + 1 + pfd < r1 ? cp[1] + (size_t)pfd * nb * cb : nullptr,
                    pfd && r + 2 + pfd < r1 ? cp[2] + (size_t)pfd * nb * cb : nullptr,
                    pfd && r + 3 + pfd < r1 ? cp[3] + (size_t)pfd * nb * cb : nullptr};
                if (pfd && r + pfd < r1) _mm_prefetch((const char*)(dp[0] + (size_t)pfd * nb), _MM_HINT_T0);
                float out[4];
                if (mf == XF_IQ2XXS) gg_row4_dot_p2(cp, dp, nb, ap, ascl, out, pfd ? pf : nullptr);
                else if (mf == XF_IQ3XXS) gg_row4_dot_p3(cp, dp, nb, ap, ascl, out, pfd ? pf : nullptr);
                else gg_row4_dot_p3s(cp, dp, nb, ap, ascl, out, pfd ? pf : nullptr);
                for (int i = 0; i < 4; i++) y[r + i] = out[i];
            }
        }
        for (; r < r1; r++) {
            const uint8_t* c = q + (size_t)r * nb * cb;
            const uint16_t* d = s + (size_t)r * nb;
            const uint8_t* pf = pfd && r + pfd < r1 ? c + (size_t)pfd * nb * cb : nullptr;
            if (pf) _mm_prefetch((const char*)(d + (size_t)pfd * nb), _MM_HINT_T0);
            y[r] = mf == XF_IQ2XXS ? gg_row_dot_p2(c, d, nb, ap, ascl, pf)
                 : mf == XF_IQ3XXS ? gg_row_dot_p3(c, d, nb, ap, ascl, pf)
                                   : gg_row_dot_p3s(c, d, nb, ap, ascl, pf);
        }
        return;
    }
    int r = r0;
    if (r4) {
        for (; r + 4 <= r1; r += 4) {
            const uint8_t* cp[4] = {
                q + (size_t)r * nb * cb, q + (size_t)(r + 1) * nb * cb,
                q + (size_t)(r + 2) * nb * cb, q + (size_t)(r + 3) * nb * cb};
            const uint16_t* dp[4] = {
                s + (size_t)r * nb, s + (size_t)(r + 1) * nb,
                s + (size_t)(r + 2) * nb, s + (size_t)(r + 3) * nb};
            const uint8_t* pf[4] = {
                pfd && r + pfd < r1 ? cp[0] + (size_t)pfd * nb * cb : nullptr,
                pfd && r + 1 + pfd < r1 ? cp[1] + (size_t)pfd * nb * cb : nullptr,
                pfd && r + 2 + pfd < r1 ? cp[2] + (size_t)pfd * nb * cb : nullptr,
                pfd && r + 3 + pfd < r1 ? cp[3] + (size_t)pfd * nb * cb : nullptr};
            if (pfd && r + pfd < r1) _mm_prefetch((const char*)(dp[0] + (size_t)pfd * nb), _MM_HINT_T0);
            float out[4];
            switch (mf) {
                case XF_IQ2XXS: gg_row4_dot<XF_IQ2XXS>(cp, dp, nb, a, ascl, out, pfd ? pf : nullptr); break;
                case XF_IQ3XXS: gg_row4_dot<XF_IQ3XXS>(cp, dp, nb, a, ascl, out, pfd ? pf : nullptr); break;
                case XF_IQ2S: gg_row4_dot<XF_IQ2S>(cp, dp, nb, a, ascl, out, pfd ? pf : nullptr); break;
                default: gg_row4_dot<XF_IQ3S>(cp, dp, nb, a, ascl, out, pfd ? pf : nullptr); break;
            }
            for (int i = 0; i < 4; i++) y[r + i] = out[i];
        }
    }
    for (; r < r1; r++) {
        const uint8_t* c = q + (size_t)r * nb * cb;
        const uint16_t* d = s + (size_t)r * nb;
        switch (mf) {
            case XF_IQ2XXS: y[r] = gg_row_dot<XF_IQ2XXS>(c, d, nb, a, ascl); break;
            case XF_IQ3XXS: y[r] = gg_row_dot<XF_IQ3XXS>(c, d, nb, a, ascl); break;
            case XF_IQ2S: y[r] = gg_row_dot<XF_IQ2S>(c, d, nb, a, ascl); break;
            default: y[r] = gg_row_dot<XF_IQ3S>(c, d, nb, a, ascl); break;
        }
    }
}

static inline bool k_ggv_rows(int mf, bool nat, const uint8_t* q, const uint16_t* s, int K, int r0, int r1, int n,
                              const int8_t* const* ap, const float* const* ascl, float* const* y) {
    const int kind = gg_plane_kind(mf, K);
    if (n < 2 || n > 6 || !((mf == XF_IQ2XXS && kind == 2) || (mf == XF_IQ3XXS && kind == 3))) return false;
    for (int i = 0; i < n; i++)
        if (!ap[i]) return false;
    const int nb = K / 256, cb = gg_cbytes(mf);
    float o[6];
    for (int r = r0; r < r1; r++) {
        const uint8_t* c;
        const uint16_t* d;
        if (nat) {
            const uint8_t* row = q + (size_t)r * nb * (cb + gg_sbytes(mf));
            d = (const uint16_t*)row;
            c = row + 2;
        } else {
            c = q + (size_t)r * nb * cb;
            d = s + (size_t)r * nb;
        }
#define LMR_CASE(NN)                                                                                                      \
    case NN:                                                                                                              \
        if (mf == XF_IQ2XXS) nat ? gg_rows_dot_p2<NN, true>(c, d, nb, ap, ascl, o) : gg_rows_dot_p2<NN>(c, d, nb, ap, ascl, o); \
        else nat ? gg_rows_dot_p3<NN, true>(c, d, nb, ap, ascl, o) : gg_rows_dot_p3<NN>(c, d, nb, ap, ascl, o);           \
        break;
        switch (n) { LMR_CASE(2) LMR_CASE(3) LMR_CASE(4) LMR_CASE(5) LMR_CASE(6) }
#undef LMR_CASE
        for (int i = 0; i < n; i++) y[i][r] = o[i];
    }
    return true;
}

static inline void k_ggv_nat(int mf, const uint8_t* raw, int K, int r0, int r1, const int8_t* a, const float* ascl,
                             float* y, const int8_t* ap = nullptr) {
    if (gg_is_x(mf)) return k_ggv_x(mf, true, raw, nullptr, K, r0, r1, a, ascl, y, ap);
    const int nb = K / 256, bb = gg_cbytes(mf) + gg_sbytes(mf);
    const int kind = gg_plane_kind(mf, K);
    const int pfd = gg_pfd();
    const bool r4 = gg_row4_on();
    if (kind) {
        if (!ap) ap = a;
        int r = r0;
        if (r4) {
            for (; r + 4 <= r1; r += 4) {
                const uint8_t* row[4] = {
                    raw + (size_t)r * nb * bb, raw + (size_t)(r + 1) * nb * bb,
                    raw + (size_t)(r + 2) * nb * bb, raw + (size_t)(r + 3) * nb * bb};
                const uint8_t* cp[4] = {row[0] + 2, row[1] + 2, row[2] + 2, row[3] + 2};
                const uint16_t* dp[4] = {(const uint16_t*)row[0], (const uint16_t*)row[1], (const uint16_t*)row[2], (const uint16_t*)row[3]};
                const uint8_t* pf[4] = {
                    pfd && r + pfd < r1 ? cp[0] + (size_t)pfd * nb * bb : nullptr,
                    pfd && r + 1 + pfd < r1 ? cp[1] + (size_t)pfd * nb * bb : nullptr,
                    pfd && r + 2 + pfd < r1 ? cp[2] + (size_t)pfd * nb * bb : nullptr,
                    pfd && r + 3 + pfd < r1 ? cp[3] + (size_t)pfd * nb * bb : nullptr};
                float out[4];
                if (mf == XF_IQ2XXS) gg_row4_dot_p2<true>(cp, dp, nb, ap, ascl, out, pfd ? pf : nullptr);
                else if (mf == XF_IQ3XXS) gg_row4_dot_p3<true>(cp, dp, nb, ap, ascl, out, pfd ? pf : nullptr);
                else gg_row4_dot_p3s<true>(cp, dp, nb, ap, ascl, out, pfd ? pf : nullptr);
                for (int i = 0; i < 4; i++) y[r + i] = out[i];
            }
        }
        for (; r < r1; r++) {
            const uint8_t* row = raw + (size_t)r * nb * bb;
            const uint16_t* d = (const uint16_t*)row;
            const uint8_t* pf = pfd && r + pfd < r1 ? row + 2 + (size_t)pfd * nb * bb : nullptr;
            y[r] = mf == XF_IQ2XXS ? gg_row_dot_p2<true>(row + 2, d, nb, ap, ascl, pf)
                 : mf == XF_IQ3XXS ? gg_row_dot_p3<true>(row + 2, d, nb, ap, ascl, pf)
                                   : gg_row_dot_p3s<true>(row + 2, d, nb, ap, ascl, pf);
        }
        return;
    }
    int r = r0;
    if (r4) {
        for (; r + 4 <= r1; r += 4) {
            const uint8_t* row[4] = {
                raw + (size_t)r * nb * bb, raw + (size_t)(r + 1) * nb * bb,
                raw + (size_t)(r + 2) * nb * bb, raw + (size_t)(r + 3) * nb * bb};
            const uint8_t* cp[4] = {row[0] + 2, row[1] + 2, row[2] + 2, row[3] + 2};
            const uint16_t* dp[4] = {(const uint16_t*)row[0], (const uint16_t*)row[1], (const uint16_t*)row[2], (const uint16_t*)row[3]};
            const uint8_t* pf[4] = {
                pfd && r + pfd < r1 ? cp[0] + (size_t)pfd * nb * bb : nullptr,
                pfd && r + 1 + pfd < r1 ? cp[1] + (size_t)pfd * nb * bb : nullptr,
                pfd && r + 2 + pfd < r1 ? cp[2] + (size_t)pfd * nb * bb : nullptr,
                pfd && r + 3 + pfd < r1 ? cp[3] + (size_t)pfd * nb * bb : nullptr};
            float out[4];
            switch (mf) {
                case XF_IQ2XXS: gg_row4_dot<XF_IQ2XXS, true>(cp, dp, nb, a, ascl, out, pfd ? pf : nullptr); break;
                case XF_IQ3XXS: gg_row4_dot<XF_IQ3XXS, true>(cp, dp, nb, a, ascl, out, pfd ? pf : nullptr); break;
                case XF_IQ2S: gg_row4_dot<XF_IQ2S, true>(cp, dp, nb, a, ascl, out, pfd ? pf : nullptr); break;
                default: gg_row4_dot<XF_IQ3S, true>(cp, dp, nb, a, ascl, out, pfd ? pf : nullptr); break;
            }
            for (int i = 0; i < 4; i++) y[r + i] = out[i];
        }
    }
    for (; r < r1; r++) {
        const uint8_t* row = raw + (size_t)r * nb * bb;
        const uint16_t* d = (const uint16_t*)row;
        switch (mf) {
            case XF_IQ2XXS: y[r] = gg_row_dot<XF_IQ2XXS, true>(row + 2, d, nb, a, ascl); break;
            case XF_IQ3XXS: y[r] = gg_row_dot<XF_IQ3XXS, true>(row + 2, d, nb, a, ascl); break;
            case XF_IQ2S: y[r] = gg_row_dot<XF_IQ2S, true>(row + 2, d, nb, a, ascl); break;
            default: y[r] = gg_row_dot<XF_IQ3S, true>(row + 2, d, nb, a, ascl); break;
        }
    }
}

}  // namespace dsv4
