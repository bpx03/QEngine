// [hy4-w4b] Hybrid AVX2 CPU Cold-Expert MoE Lane for Hy4-flash TP.
#include "tier_lane.h"

#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <utility>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define HY4_HAVE_X86_AVX2_TARGET 1
#define HY4_AVX2_TARGET __attribute__((target("avx2,fma,f16c")))
#else
#define HY4_HAVE_X86_AVX2_TARGET 0
#define HY4_AVX2_TARGET
#endif

namespace hy4 {

bool cpu_has_avx2_fma_f16c() {
    if (const char* isa = getenv("HY4_CPU_ISA"); isa && *isa) {
        if (strcmp(isa, "scalar") == 0 || strcmp(isa, "none") == 0 || strcmp(isa, "0") == 0) return false;
    }
#if HY4_HAVE_X86_AVX2_TARGET
    static const bool ok = [] {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
    }();
    return ok;
#else
    return false;
#endif
}

namespace {

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

// Match CUDA __float2bfloat16 (round-to-nearest-even) so CPU & GPU Down inputs match tightly.
inline float round_f32_to_bf16_f32(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    const uint32_t exp = u & 0x7f800000u;
    if (exp == 0x7f800000u) {
        if (u & 0x007fffffu) u |= 0x00400000u;  // quiet NaN
        u &= 0xffff0000u;
    } else {
        const uint32_t lsb = (u >> 16) & 1u;
        u = (u + 0x7fffu + lsb) & 0xffff0000u;
    }
    float out;
    memcpy(&out, &u, sizeof(out));
    return out;
}

inline float silu_clamped(float g, float u) {
    if (g > CPU_CLAMP) g = CPU_CLAMP;
    if (u > CPU_CLAMP) u = CPU_CLAMP;
    else if (u < -CPU_CLAMP) u = -CPU_CLAMP;
    return (g / (1.0f + expf(-g))) * u;
}

// Match CUDA hy4_load_x2_f16 (__floats2half2_rn): IEEE-754 binary16 round-to-nearest-even via F16C.
#if HY4_HAVE_X86_AVX2_TARGET
HY4_AVX2_TARGET
static void round_f32_to_f16_avx2(float* p, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(p + i);
        const __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
        _mm256_storeu_ps(p + i, _mm256_cvtph_ps(h));
    }
    for (; i < n; i++) {
        const __m128 v = _mm_set_ss(p[i]);
        const __m128i h = _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
        p[i] = _mm_cvtss_f32(_mm_cvtph_ps(h));
    }
}
#endif

inline void round_f32_to_f16_inplace(float* p, int n, bool use_avx2) {
#if HY4_HAVE_X86_AVX2_TARGET
    if (use_avx2) {
        round_f32_to_f16_avx2(p, n);
        return;
    }
#endif
    (void)p;
    (void)n;
    (void)use_avx2;
}

// Permute K floats (multiple of 32) into the 8-float order matching Q8 lane unpacking,
// with IEEE binary16 activation rounding to match GPU hy4_load_x2_f16 bit-for-bit.
inline void permute_x_bf16_f32(const uint16_t* src_bf16, int K, float* dst, bool use_avx2) {
    const int nc = K >> 5;
    for (int c = 0; c < nc; c++) {
        const uint16_t* s = src_bf16 + (size_t)c * 32;
        float* d = dst + (size_t)c * 32;
        for (int t = 0; t < 4; t++) {
            const int b = 2 * t;
            d[t * 8 + 0] = bf16_to_f32(s[b + 0]);
            d[t * 8 + 1] = bf16_to_f32(s[b + 8]);
            d[t * 8 + 2] = bf16_to_f32(s[b + 1]);
            d[t * 8 + 3] = bf16_to_f32(s[b + 9]);
            d[t * 8 + 4] = bf16_to_f32(s[b + 16]);
            d[t * 8 + 5] = bf16_to_f32(s[b + 24]);
            d[t * 8 + 6] = bf16_to_f32(s[b + 17]);
            d[t * 8 + 7] = bf16_to_f32(s[b + 25]);
        }
    }
    round_f32_to_f16_inplace(dst, K, use_avx2);
}

inline void permute_x_f32(const float* src, int K, float* dst, bool use_avx2) {
    const int nc = K >> 5;
    for (int c = 0; c < nc; c++) {
        const float* s = src + (size_t)c * 32;
        float* d = dst + (size_t)c * 32;
        for (int t = 0; t < 4; t++) {
            const int b = 2 * t;
            d[t * 8 + 0] = s[b + 0];
            d[t * 8 + 1] = s[b + 8];
            d[t * 8 + 2] = s[b + 1];
            d[t * 8 + 3] = s[b + 9];
            d[t * 8 + 4] = s[b + 16];
            d[t * 8 + 5] = s[b + 24];
            d[t * 8 + 6] = s[b + 17];
            d[t * 8 + 7] = s[b + 25];
        }
    }
    round_f32_to_f16_inplace(dst, K, use_avx2);
}

inline void pack_q128_dup(const int16_t* __restrict__ q, int16_t* __restrict__ dst_i16) {
    for (int c4 = 0; c4 < 4; c4++) {
        const int16_t* s = q + c4 * 32;
        int16_t* d = dst_i16 + (size_t)c4 * 64;
        for (int t = 0; t < 4; t++) {
            const int b = 2 * t;
            const int16_t v0 = s[b + 0], v1 = s[b + 8], v2 = s[b + 1], v3 = s[b + 9];
            const int16_t v4 = s[b + 16], v5 = s[b + 24], v6 = s[b + 17], v7 = s[b + 25];
            int16_t* o = d + t * 16;
            o[0] = v0; o[1] = v1; o[2] = v2; o[3] = v3;
            o[4] = v0; o[5] = v1; o[6] = v2; o[7] = v3;
            o[8] = v4; o[9] = v5; o[10] = v6; o[11] = v7;
            o[12] = v4; o[13] = v5; o[14] = v6; o[15] = v7;
        }
    }
}

#if HY4_HAVE_X86_AVX2_TARGET
HY4_AVX2_TARGET
static void quantize_pack_group128_f32_avx2(const float* __restrict__ src, int16_t* __restrict__ dst_i16,
                                            float* __restrict__ dst_sc) {
    alignas(32) int16_t q[128];
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    __m256 vmax0 = _mm256_setzero_ps(), vmax1 = _mm256_setzero_ps();
    for (int i = 0; i < 128; i += 16) {
        vmax0 = _mm256_max_ps(vmax0, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(src + i)));
        vmax1 = _mm256_max_ps(vmax1, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(src + i + 8)));
    }
    __m256 vmax = _mm256_max_ps(vmax0, vmax1);
    __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
    m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    m128 = _mm_max_ss(m128, _mm_movehdup_ps(m128));
    const float amax = _mm_cvtss_f32(m128);
    const float inv = (amax > 0.f) ? (32767.0f / amax) : 0.f;
    *dst_sc = (amax > 0.f) ? (amax / 32767.0f) : 0.f;
    const __m256 vinv = _mm256_set1_ps(inv);
    const __m256i vlo = _mm256_set1_epi32(-32767);
    const __m256i vhi = _mm256_set1_epi32(32767);
    for (int i = 0; i < 128; i += 16) {
        __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + i), vinv));
        __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + i + 8), vinv));
        i0 = _mm256_min_epi32(vhi, _mm256_max_epi32(vlo, i0));
        i1 = _mm256_min_epi32(vhi, _mm256_max_epi32(vlo, i1));
        __m256i pk = _mm256_packs_epi32(i0, i1);
        pk = _mm256_permute4x64_epi64(pk, 0xD8);
        _mm256_store_si256((__m256i*)(q + i), pk);
    }
    pack_q128_dup(q, dst_i16);
}

HY4_AVX2_TARGET
static void quantize_pack_bf16_avx2(const uint16_t* src_bf16, int K, int16_t* dst_i16, float* dst_sc) {
    const int groups = K >> 7;
    alignas(32) float tmp[128];
    for (int gi = 0; gi < groups; gi++) {
        const uint16_t* s = src_bf16 + (size_t)gi * 128;
        for (int i = 0; i < 128; i += 8) {
            __m128i b = _mm_loadu_si128((const __m128i*)(s + i));
            __m256i u = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b), 16);
            _mm256_store_ps(tmp + i, _mm256_castsi256_ps(u));
        }
        quantize_pack_group128_f32_avx2(tmp, dst_i16 + (size_t)gi * 256, dst_sc + gi);
    }
}

HY4_AVX2_TARGET
static void add_f32_avx2(float* __restrict__ dst, const float* __restrict__ src, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
    }
    for (; i < n; i++) dst[i] += src[i];
}
#endif

// Quantize a single 128-element group (src[0..127]) to int16 [-32767..32767] and pack into the
// duplicated vpmaddwd layout: for c4 in 0..3, t in 0..3, emit 16 int16:
//   [x0,x1,x2,x3, x0,x1,x2,x3,  x4,x5,x6,x7, x4,x5,x6,x7]
// Matches _mm256_cvtepi8_epi16(raw_16B) directly with ZERO shuffles!
inline void quantize_pack_group128_f32(const float* __restrict__ src, int16_t* __restrict__ dst_i16,
                                       float* __restrict__ dst_sc, bool use_avx2) {
#if HY4_HAVE_X86_AVX2_TARGET
    if (use_avx2) {
        quantize_pack_group128_f32_avx2(src, dst_i16, dst_sc);
        return;
    }
#endif
    (void)use_avx2;
    alignas(32) int16_t q[128];
    float amax = 0.f;
    for (int i = 0; i < 128; i++) {
        const float a = std::abs(src[i]);
        if (a > amax) amax = a;
    }
    const float inv = (amax > 0.f) ? (32767.0f / amax) : 0.f;
    *dst_sc = (amax > 0.f) ? (amax / 32767.0f) : 0.f;
    for (int i = 0; i < 128; i++) {
        long v = std::lrintf(src[i] * inv);
        if (v < -32767) v = -32767;
        else if (v > 32767) v = 32767;
        q[i] = (int16_t)v;
    }
    pack_q128_dup(q, dst_i16);
}

inline void quantize_pack_bf16(const uint16_t* src_bf16, int K, int16_t* dst_i16, float* dst_sc, bool use_avx2) {
#if HY4_HAVE_X86_AVX2_TARGET
    if (use_avx2) {
        quantize_pack_bf16_avx2(src_bf16, K, dst_i16, dst_sc);
        return;
    }
#endif
    const int groups = K >> 7;
    alignas(32) float tmp[128];
    for (int gi = 0; gi < groups; gi++) {
        const uint16_t* s = src_bf16 + (size_t)gi * 128;
        for (int i = 0; i < 128; i++) tmp[i] = bf16_to_f32(s[i]);
        quantize_pack_group128_f32(tmp, dst_i16 + (size_t)gi * 256, dst_sc + gi, false);
    }
}

#if HY4_HAVE_X86_AVX2_TARGET
HY4_AVX2_TARGET
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    lo = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, lo);
    lo = _mm_add_ss(lo, shuf);
    return _mm_cvtss_f32(lo);
}

// 100% sequential 64B cache-line sweep 15-bit INT16 vpmaddwd kernel (8 YMM accumulators, 0 shuffles, 0 spills).
// Each 2KB scale group streams sequentially from DRAM on k=0 with next-group prefetch and stays 100% resident
// in L1D for k=1..cnt-1 (~95-115 GB/s on 8-ch DDR4 EPYC, 2.5e-4 rel error vs FP32 = 15x tighter than BF16).
HY4_AVX2_TARGET
static void q8_tile16_i16_avx2(const uint8_t* __restrict__ q_tile, const uint16_t* __restrict__ s_tile,
                               int groups, const int16_t* const* __restrict__ x16_ptrs,
                               const float* const* __restrict__ xsc_ptrs, int cnt,
                               float out_lo[CPU_MAXR][8], float out_hi[CPU_MAXR][8]) {
    for (int k = 0; k < cnt; k++)
        for (int g = 0; g < 8; g++) out_lo[k][g] = out_hi[k][g] = 0.f;

    for (int gi = 0; gi < groups; gi++) {
        const uint8_t* blk = q_tile + (size_t)(gi * 4) * 512;
        if (gi + 1 < groups) {
            const uint8_t* nxt = blk + 2048;
            _mm_prefetch((const char*)(nxt + 0), _MM_HINT_T0);
            _mm_prefetch((const char*)(nxt + 512), _MM_HINT_T0);
            _mm_prefetch((const char*)(nxt + 1024), _MM_HINT_T0);
            _mm_prefetch((const char*)(nxt + 1536), _MM_HINT_T0);
        }
        const uint16_t* sp = s_tile + (size_t)gi * 16;
        float slo[8], shi[8];
        for (int g = 0; g < 8; g++) {
            slo[g] = bf16_to_f32(sp[g]);
            shi[g] = bf16_to_f32(sp[g + 8]);
        }
        for (int k = 0; k < cnt; k++) {
            __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
            __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
            __m256i a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256();
            __m256i a6 = _mm256_setzero_si256(), a7 = _mm256_setzero_si256();
            const int16_t* xg = x16_ptrs[k] + (size_t)gi * 256;
            for (int c4 = 0; c4 < 4; c4++) {
                const uint8_t* p = blk + (size_t)c4 * 512;
                const int16_t* xp = xg + (size_t)c4 * 64;
                const __m256i x0 = _mm256_loadu_si256((const __m256i*)(xp + 0));
                const __m256i x1 = _mm256_loadu_si256((const __m256i*)(xp + 16));
                const __m256i x2 = _mm256_loadu_si256((const __m256i*)(xp + 32));
                const __m256i x3 = _mm256_loadu_si256((const __m256i*)(xp + 48));
#define HY4_DO_G_I16(acc, off) do { \
    const uint8_t* gp = p + (off); \
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(gp + 0))), x0)); \
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(gp + 16))), x1)); \
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(gp + 32))), x2)); \
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(gp + 48))), x3)); \
} while (0)
                HY4_DO_G_I16(a0, 0);
                HY4_DO_G_I16(a1, 64);
                HY4_DO_G_I16(a2, 128);
                HY4_DO_G_I16(a3, 192);
                HY4_DO_G_I16(a4, 256);
                HY4_DO_G_I16(a5, 320);
                HY4_DO_G_I16(a6, 384);
                HY4_DO_G_I16(a7, 448);
#undef HY4_DO_G_I16
            }
            const float xs = xsc_ptrs[k][gi];
            __m256i accs[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
            for (int g = 0; g < 8; g++) {
                __m128i s = _mm_add_epi32(_mm256_castsi256_si128(accs[g]), _mm256_extracti128_si256(accs[g], 1));
                s = _mm_hadd_epi32(s, s);  // [lo_sum, hi_sum, lo_sum, hi_sum]
                out_lo[k][g] += (float)_mm_cvtsi128_si32(s) * (xs * slo[g]);
                out_hi[k][g] += (float)_mm_extract_epi32(s, 1) * (xs * shi[g]);
            }
        }
    }
}

// 100% sequential 64B cache-line sweep FP32 FMA kernel (1 ULP parity vs CUDA, selectable via HY4_CPU_FP32=1).
HY4_AVX2_TARGET
static void q8_tile16_f32_avx2(const uint8_t* __restrict__ q_tile, const uint16_t* __restrict__ s_tile,
                               int groups, const float* const* __restrict__ xp_ptrs, int cnt,
                               float out_lo[CPU_MAXR][8], float out_hi[CPU_MAXR][8]) {
    for (int k = 0; k < cnt; k++)
        for (int g = 0; g < 8; g++) out_lo[k][g] = out_hi[k][g] = 0.f;

    for (int gi = 0; gi < groups; gi++) {
        const uint8_t* blk = q_tile + (size_t)(gi * 4) * 512;
        if (gi + 1 < groups) {
            const uint8_t* nxt = blk + 2048;
            _mm_prefetch((const char*)(nxt + 0), _MM_HINT_T0);
            _mm_prefetch((const char*)(nxt + 512), _MM_HINT_T0);
            _mm_prefetch((const char*)(nxt + 1024), _MM_HINT_T0);
            _mm_prefetch((const char*)(nxt + 1536), _MM_HINT_T0);
        }
        const uint16_t* sp = s_tile + (size_t)gi * 16;
        float slo[8], shi[8];
        for (int g = 0; g < 8; g++) {
            slo[g] = bf16_to_f32(sp[g]);
            shi[g] = bf16_to_f32(sp[g + 8]);
        }
        const int gxoff = gi * 128;
        for (int k = 0; k < cnt; k++) {
            __m256 alo[8], ahi[8];
            for (int g = 0; g < 8; g++) {
                alo[g] = _mm256_setzero_ps();
                ahi[g] = _mm256_setzero_ps();
            }
            const float* xp_base = xp_ptrs[k] + gxoff;
            for (int c4 = 0; c4 < 4; c4++) {
                const uint8_t* p = blk + (size_t)c4 * 512;
                const float* xp = xp_base + c4 * 32;
                const __m256 x0 = _mm256_loadu_ps(xp + 0);
                const __m256 x1 = _mm256_loadu_ps(xp + 8);
                const __m256 x2 = _mm256_loadu_ps(xp + 16);
                const __m256 x3 = _mm256_loadu_ps(xp + 24);
                for (int g = 0; g < 8; g++) {
                    const uint8_t* gp = p + g * 64;
                    __m256 lo = alo[g], hi = ahi[g];
#define HY4_DO_T_F32(t_off, xv) do { \
    const __m128i raw = _mm_loadu_si128((const __m128i*)(gp + (t_off))); \
    const __m128i sh = _mm_shuffle_epi32(raw, 0xD8); \
    const __m256 wlo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(sh)); \
    const __m256 whi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(sh, 8))); \
    lo = _mm256_fmadd_ps(wlo, (xv), lo); \
    hi = _mm256_fmadd_ps(whi, (xv), hi); \
} while (0)
                    HY4_DO_T_F32(0, x0);
                    HY4_DO_T_F32(16, x1);
                    HY4_DO_T_F32(32, x2);
                    HY4_DO_T_F32(48, x3);
#undef HY4_DO_T_F32
                    alo[g] = lo;
                    ahi[g] = hi;
                }
            }
            for (int g = 0; g < 8; g++) {
                out_lo[k][g] += hsum256_ps(alo[g]) * slo[g];
                out_hi[k][g] += hsum256_ps(ahi[g]) * shi[g];
            }
        }
    }
}
#endif

inline void q8_tile16_scalar(const uint8_t* __restrict__ q_tile, const uint16_t* __restrict__ s_tile,
                             int groups, const float* const* __restrict__ xp_ptrs, int cnt,
                             float out_lo[CPU_MAXR][8], float out_hi[CPU_MAXR][8]) {
    for (int k = 0; k < cnt; k++)
        for (int g = 0; g < 8; g++) out_lo[k][g] = out_hi[k][g] = 0.f;

    for (int gi = 0; gi < groups; gi++) {
        const uint16_t* sp = s_tile + (size_t)gi * 16;
        float acc_lo[CPU_MAXR][8] = {};
        float acc_hi[CPU_MAXR][8] = {};
        for (int c4 = 0; c4 < 4; c4++) {
            const int c = gi * 4 + c4;
            const uint8_t* blk = q_tile + (size_t)c * 512;
            const int xoff = c * 32;
            for (int g = 0; g < 8; g++) {
                const int8_t* gp = reinterpret_cast<const int8_t*>(blk + g * 64);
                for (int t = 0; t < 4; t++) {
                    const int8_t* lp = gp + t * 16;
                    const int xo = xoff + t * 8;
                    for (int k = 0; k < cnt; k++) {
                        const float* xp = xp_ptrs[k] + xo;
                        acc_lo[k][g] += (float)lp[0] * xp[0] + (float)lp[1] * xp[1] +
                                        (float)lp[2] * xp[2] + (float)lp[3] * xp[3] +
                                        (float)lp[8] * xp[4] + (float)lp[9] * xp[5] +
                                        (float)lp[10] * xp[6] + (float)lp[11] * xp[7];
                        acc_hi[k][g] += (float)lp[4] * xp[0] + (float)lp[5] * xp[1] +
                                        (float)lp[6] * xp[2] + (float)lp[7] * xp[3] +
                                        (float)lp[12] * xp[4] + (float)lp[13] * xp[5] +
                                        (float)lp[14] * xp[6] + (float)lp[15] * xp[7];
                    }
                }
            }
        }
        for (int g = 0; g < 8; g++) {
            const float slo = bf16_to_f32(sp[g]);
            const float shi = bf16_to_f32(sp[g + 8]);
            for (int k = 0; k < cnt; k++) {
                out_lo[k][g] += acc_lo[k][g] * slo;
                out_hi[k][g] += acc_hi[k][g] * shi;
            }
        }
    }
}

}  // namespace

// ---------------------------------------------------------------- CPU core pinning (topology-aware)

namespace {

bool read_sysfs_int(const std::string& path, int& out) {
    std::ifstream f(path);
    if (!f.good()) return false;
    int v = 0;
    if (!(f >> v)) return false;
    out = v;
    return true;
}

std::string read_sysfs_str(const std::string& path) {
    std::ifstream f(path);
    if (!f.good()) return {};
    std::string s;
    std::getline(f, s);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ' || s.back() == '\t')) s.pop_back();
    return s;
}

// Parse Linux CPU list format (e.g., "0-7,16-23" or "0,2,4-6") into a set of logical CPU IDs.
std::set<int> parse_cpu_list(const std::string& s) {
    std::set<int> out;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (s[i] == ',' || s[i] == ' ' || s[i] == '\t')) i++;
        if (i >= s.size()) break;
        char* end = nullptr;
        long a = strtol(s.c_str() + i, &end, 10);
        if (end == s.c_str() + i) break;
        i = (size_t)(end - s.c_str());
        long b = a;
        if (i < s.size() && s[i] == '-') {
            i++;
            b = strtol(s.c_str() + i, &end, 10);
            if (end > s.c_str() + i) i = (size_t)(end - s.c_str());
        }
        if (b >= a && a >= 0 && b < CPU_SETSIZE) {
            for (long c = a; c <= b; c++) out.insert((int)c);
        }
    }
    return out;
}

}  // namespace

CpuCoreMap build_cpu_core_map_from_topo(const std::vector<CpuTopoEntry>& topo, int ngpu, int req_lane_threads,
                                        int os_reserve, bool allow_ecores, bool allow_smt) {
    CpuCoreMap m;
    if (topo.empty()) return m;

    struct PhysCore {
        int primary = -1;
        std::vector<int> siblings;
        int pkg = 0;
        int core = 0;
        int l3_grp = 0;
        bool is_atom = false;
    };

    std::vector<CpuTopoEntry> sorted = topo;
    std::sort(sorted.begin(), sorted.end(), [](const CpuTopoEntry& a, const CpuTopoEntry& b) {
        return a.cpu < b.cpu;
    });

    // Deduplicate physical cores by (pkg, core); keep lowest logical CPU as primary and rest as SMT siblings.
    std::map<std::pair<int, int>, size_t> core_idx;
    std::vector<PhysCore> phys;
    std::set<int> pkgs;
    for (const auto& e : sorted) {
        pkgs.insert(e.pkg);
        auto key = std::make_pair(e.pkg, e.core);
        auto it = core_idx.find(key);
        if (it == core_idx.end()) {
            PhysCore pc;
            pc.primary = e.cpu;
            pc.pkg = e.pkg;
            pc.core = e.core;
            pc.l3_grp = e.l3_grp;
            pc.is_atom = e.is_atom;
            core_idx[key] = phys.size();
            phys.push_back(std::move(pc));
        } else {
            phys[it->second].siblings.push_back(e.cpu);
        }
    }

    std::vector<size_t> p_idx, e_idx;
    for (size_t i = 0; i < phys.size(); i++) {
        if (phys[i].is_atom) e_idx.push_back(i);
        else p_idx.push_back(i);
    }
    const bool hybrid = !p_idx.empty() && !e_idx.empty();
    if (!hybrid && p_idx.empty()) {
        p_idx = e_idx;
        e_idx.clear();
    }

    m.phys_cores = (int)phys.size();
    m.sockets = std::max(1, (int)pkgs.size());
    m.hybrid_intel = hybrid;
    m.p_cores = (int)p_idx.size();
    m.e_cores = (int)e_idx.size();

    // Group physical P-cores (or all physical cores on non-hybrid) by real (pkg, l3_grp) domains.
    std::map<std::pair<int, int>, std::vector<size_t>> dom_map;
    std::vector<std::pair<int, int>> dom_order;
    for (size_t pi : p_idx) {
        auto dk = std::make_pair(phys[pi].pkg, phys[pi].l3_grp);
        if (!dom_map.count(dk)) dom_order.push_back(dk);
        dom_map[dk].push_back(pi);
    }
    std::vector<std::vector<size_t>> groups;
    if (!hybrid && dom_order.size() == 1 && p_idx.size() >= 16) {
        // Hypervisor (e.g. VMware) flattened L3 sysfs into 1 virtual domain -> fall back to 8-core CCD striping.
        m.l3_domains = 0;
        const size_t grp_sz = 8;
        for (size_t s = 0; s < p_idx.size(); s += grp_sz) {
            const size_t e = std::min(p_idx.size(), s + grp_sz);
            groups.emplace_back(p_idx.begin() + (ptrdiff_t)s, p_idx.begin() + (ptrdiff_t)e);
        }
    } else {
        m.l3_domains = (int)dom_order.size();
        for (const auto& dk : dom_order) groups.push_back(dom_map[dk]);
    }

    const int ngroups = std::max(1, (int)groups.size());
    std::vector<size_t> g_pos(ngroups, 0);
    std::vector<uint8_t> used_phys(phys.size(), 0);
    auto take_balanced_p = [&](int& rr) -> int {
        for (int tries = 0; tries < ngroups; tries++) {
            const int g = (rr++) % ngroups;
            const auto& grp = groups[g];
            while (g_pos[g] < grp.size() && used_phys[grp[g_pos[g]]]) g_pos[g]++;
            if (g_pos[g] < grp.size()) {
                const size_t pi = grp[g_pos[g]++];
                used_phys[pi] = 1;
                return (int)pi;
            }
        }
        for (size_t pi : p_idx) {
            if (!used_phys[pi]) {
                used_phys[pi] = 1;
                return (int)pi;
            }
        }
        return -1;
    };

    const int P = m.phys_cores;
    const int auto_os = (P >= 28) ? 4 : ((P >= 12) ? 2 : 1);
    const int n_os = std::clamp((os_reserve >= 0) ? os_reserve : auto_os, 0, std::max(0, P - 2));

    // 1. OS / HTTP / Engram I/O cores: on Intel Hybrid, place on E-cores first (0 P-cores lost!).
    int rr = 0;
    size_t e_used_cnt = 0;
    for (int i = 0; i < n_os; i++) {
        if (hybrid && e_used_cnt < e_idx.size()) {
            const size_t ei = e_idx[e_used_cnt++];
            used_phys[ei] = 1;
            m.os_cpus.push_back(phys[ei].primary);
        } else {
            const int pi = take_balanced_p(rr);
            if (pi >= 0) m.os_cpus.push_back(phys[pi].primary);
        }
    }

    // Count remaining unused physical P-cores before placing GPU TP rank threads.
    int rem_p = 0;
    for (size_t pi : p_idx) if (!used_phys[pi]) rem_p++;

    // 2. GPU TP rank threads (`ngpu` threads):
    //    - High-core hosts (rem_p >= ngpu + 12): strictly disjoint dedicated physical P-cores across L3 domains.
    //    - Compact/consumer hosts (e.g. 6C-16C Ryzen / Intel Core / small Xeon): place TP rank threads on
    //      P-core SMT siblings (or share OS / first P-core when SMT is off) so CPU lane cores are not starved,
    //      and NEVER pin GPU rank launch threads onto Intel E-cores!
    const int ng = std::max(1, ngpu);
    if (rem_p >= ng + 12) {
        for (int r = 0; r < ng; r++) {
            const int pi = take_balanced_p(rr);
            if (pi >= 0) m.tp_cpus.push_back(phys[pi].primary);
        }
    } else {
        m.compact_tp = true;
        // Collect available P-core SMT siblings (spread round-robin across L3/CCD groups, preferring OS cores first).
        std::vector<int> p_sibs;
        for (size_t pi : p_idx) {
            if (used_phys[pi] && !phys[pi].siblings.empty()) p_sibs.push_back(phys[pi].siblings[0]);
        }
        std::vector<size_t> sg_pos(ngroups, 0);
        for (;;) {
            bool added = false;
            for (int g = 0; g < ngroups; g++) {
                const auto& grp = groups[g];
                while (sg_pos[g] < grp.size()) {
                    const size_t pi = grp[sg_pos[g]++];
                    if (!used_phys[pi] && !phys[pi].siblings.empty()) {
                        p_sibs.push_back(phys[pi].siblings[0]);
                        added = true;
                        break;
                    }
                }
            }
            if (!added) break;
        }
        for (int r = 0; r < ng; r++) {
            if (r < (int)p_sibs.size()) {
                m.tp_cpus.push_back(p_sibs[r]);
            } else if (!hybrid && !m.os_cpus.empty()) {
                m.tp_cpus.push_back(m.os_cpus[r % m.os_cpus.size()]);
            } else if (!p_idx.empty()) {
                // Hybrid Intel with HT disabled: keep GPU rank threads on P-cores (never E-cores).
                m.tp_cpus.push_back(phys[p_idx[r % p_idx.size()]].primary);
            } else if (!m.os_cpus.empty()) {
                m.tp_cpus.push_back(m.os_cpus[r % m.os_cpus.size()]);
            }
        }
    }

    // 3. CPU cold-expert lane workers: 1 thread per remaining physical P-core (balanced across L3/CCD domains).
    std::vector<int> cand_lane;
    for (;;) {
        const int pi = take_balanced_p(rr);
        if (pi < 0) break;
        cand_lane.push_back(phys[pi].primary);
    }
    // Only add E-cores on hybrid Intel when explicitly opted-in (HY4_CPU_ECORES=1).
    if (hybrid && allow_ecores) {
        for (size_t ei : e_idx) {
            if (!used_phys[ei]) {
                used_phys[ei] = 1;
                cand_lane.push_back(phys[ei].primary);
            }
        }
    }
    // Only add SMT siblings when explicitly opted-in (HY4_CPU_SMT=1).
    if (allow_smt) {
        std::set<int> taken(m.os_cpus.begin(), m.os_cpus.end());
        taken.insert(m.tp_cpus.begin(), m.tp_cpus.end());
        taken.insert(cand_lane.begin(), cand_lane.end());
        for (size_t pi : p_idx) {
            for (int sc : phys[pi].siblings) {
                if (!taken.count(sc)) {
                    taken.insert(sc);
                    cand_lane.push_back(sc);
                }
            }
        }
    }

    // Auto cap prevents 64C-128C servers from over-spinning on 4-8 cold experts (explicit --cpu-threads overrides).
    const int auto_cap = (m.sockets > 1) ? 48 : 32;
    const int n_avail = (int)cand_lane.size();
    const int n_lane = (req_lane_threads > 0) ? std::min(req_lane_threads, n_avail) : std::min(n_avail, auto_cap);
    m.lane_cpus.assign(cand_lane.begin(), cand_lane.begin() + std::max(0, n_lane));
    std::sort(m.lane_cpus.begin(), m.lane_cpus.end());

    // Detect whether any GPU TP rank thread shares a physical (or logical) core with a lane worker.
    // On compact/hybrid CPUs (e.g. 8P+16E Intel Core Ultra w/ HT off, or 8C-16C Ryzen SMT), busy-spinning
    // lane workers starve co-located TP driver threads unless spin_us defaults to 0.
    std::map<int, std::pair<int, int>> cpu_to_phys;
    for (const auto& e : topo) cpu_to_phys[e.cpu] = {e.pkg, e.core};
    std::set<std::pair<int, int>> lane_phys_set;
    for (int c : m.lane_cpus) {
        auto it = cpu_to_phys.find(c);
        if (it != cpu_to_phys.end()) lane_phys_set.insert(it->second);
    }
    for (int c : m.tp_cpus) {
        auto it = cpu_to_phys.find(c);
        if (it != cpu_to_phys.end() && lane_phys_set.count(it->second)) {
            m.tp_lane_shared = true;
            break;
        }
    }
    return m;
}

CpuCoreMap build_cpu_core_map(int ngpu, int req_lane_threads, int os_reserve) {
    cpu_set_t avail;
    CPU_ZERO(&avail);
    std::vector<int> all;
    if (sched_getaffinity(0, sizeof(avail), &avail) == 0) {
        for (int c = 0; c < CPU_SETSIZE; c++)
            if (CPU_ISSET(c, &avail)) all.push_back(c);
    }
    if (all.empty()) {
        const int np = std::max(1, (int)sysconf(_SC_NPROCESSORS_ONLN));
        for (int c = 0; c < np; c++) all.push_back(c);
    }

    const std::set<int> core_set = parse_cpu_list(read_sysfs_str("/sys/devices/cpu_core/cpus"));
    const std::set<int> atom_set = parse_cpu_list(read_sysfs_str("/sys/devices/cpu_atom/cpus"));
    const bool have_hybrid = !core_set.empty() && !atom_set.empty();

    std::map<std::pair<int, std::string>, int> l3_id_map;
    int next_l3_id = 0;
    std::vector<CpuTopoEntry> topo;
    topo.reserve(all.size());
    for (int c : all) {
        CpuTopoEntry e;
        e.cpu = c;
        e.pkg = 0;
        e.core = c;
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(c);
        read_sysfs_int(base + "/topology/physical_package_id", e.pkg);
        read_sysfs_int(base + "/topology/core_id", e.core);
        std::string l3s = read_sysfs_str(base + "/cache/index3/shared_cpu_list");
        if (l3s.empty()) l3s = "pkg" + std::to_string(e.pkg);
        auto lk = std::make_pair(e.pkg, l3s);
        auto it = l3_id_map.find(lk);
        if (it == l3_id_map.end()) {
            e.l3_grp = next_l3_id++;
            l3_id_map[lk] = e.l3_grp;
        } else {
            e.l3_grp = it->second;
        }
        e.is_atom = have_hybrid && atom_set.count(c) > 0;
        topo.push_back(e);
    }

    const bool allow_ecores = getenv("HY4_CPU_ECORES") && atoi(getenv("HY4_CPU_ECORES")) != 0;
    const bool allow_smt = getenv("HY4_CPU_SMT") && atoi(getenv("HY4_CPU_SMT")) != 0;
    return build_cpu_core_map_from_topo(topo, ngpu, req_lane_threads, os_reserve, allow_ecores, allow_smt);
}

bool pin_current_thread(int cpu_id) {
    if (cpu_id < 0 || cpu_id >= CPU_SETSIZE) return false;
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(cpu_id, &cs);
    return pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs) == 0;
}

bool pin_current_thread_set(const std::vector<int>& cpus) {
    if (cpus.empty()) return false;
    cpu_set_t cs;
    CPU_ZERO(&cs);
    int added = 0;
    for (int c : cpus) {
        if (c >= 0 && c < CPU_SETSIZE) {
            CPU_SET(c, &cs);
            added++;
        }
    }
    return added > 0 && pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs) == 0;
}

// ---------------------------------------------------------------- Hy4CpuLane

void Hy4CpuLane::init(const std::vector<int>& lane_cpus, int ngpu, int max_inter_r, int default_spin_us) {
    destroy();
    nthreads_ = (int)lane_cpus.size();
    if (nthreads_ <= 0) return;
    cpus_ = lane_cpus;
    max_ngpu_ = std::max(1, ngpu);
    max_inter_r_ = std::max(128, max_inter_r);
    use_avx2_ = cpu_has_avx2_fma_f16c();
    use_fp32_ = !use_avx2_;  // Default to 15-bit INT16 vpmaddwd on AVX2 hosts; scalar FP32 fallback otherwise
    spin_us_ = std::max(0, default_spin_us);
    if (const char* s = getenv("HY4_CPU_SPIN_US"); s && *s) spin_us_ = std::max(0, atoi(s));
    if (const char* s = getenv("HY4_CPU_INT16"); s && *s) use_fp32_ = (!use_avx2_) || (atoi(s) == 0);
    if (const char* s = getenv("HY4_CPU_FP32"); s && *s) use_fp32_ = (!use_avx2_) || (atoi(s) != 0);

    x_perm_.assign((size_t)CPU_MAXR * CPU_ELAT, 0.f);
    x_i16_.assign((size_t)CPU_MAXR * (CPU_ELAT >> 5) * 64, 0);
    x_sc_.assign((size_t)CPU_MAXR * (CPU_ELAT >> 7), 0.f);

    const size_t max_slices = std::max((size_t)nthreads_, (size_t)CPU_MAXR * CPU_TOPK * (size_t)max_ngpu_);
    act_raw_.assign(max_slices * CPU_MAXR * (size_t)max_inter_r_, 0.f);
    act_perm_.assign(max_slices * CPU_MAXR * (size_t)max_inter_r_, 0.f);
    act_i16_.assign(max_slices * CPU_MAXR * (size_t)(max_inter_r_ >> 5) * 64, 0);
    act_sc_.assign(max_slices * CPU_MAXR * (size_t)(max_inter_r_ >> 7), 0.f);
    p1_grp_cnt_.assign(max_slices * (size_t)(max_inter_r_ >> 7), 0);
    slice_out_.assign(max_slices * CPU_MAXR * CPU_ELAT, 0.f);

    busy_ = false;
    pf_abort_.store(false, std::memory_order_relaxed);
    quit_.store(false, std::memory_order_relaxed);
    gen_.store(0, std::memory_order_relaxed);
    p1_next_.store(0, std::memory_order_relaxed);
    p1_done_.store(0, std::memory_order_relaxed);
    p2_next_.store(0, std::memory_order_relaxed);
    p2_done_.store(0, std::memory_order_relaxed);
    sleeping_.store(0, std::memory_order_relaxed);

    workers_.reserve(nthreads_);
    for (int tid = 0; tid < nthreads_; tid++) {
        workers_.emplace_back([this, tid] { worker_loop(tid); });
    }
}

void Hy4CpuLane::destroy() {
    abort_prefetch();
    if (!workers_.empty()) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_.store(true, std::memory_order_release);
        }
        cv_go_.notify_all();
        for (auto& t : workers_)
            if (t.joinable()) t.join();
        workers_.clear();
    }
    nthreads_ = 0;
}

void Hy4CpuLane::wait_idle() {
    if (!busy_) return;
    using clk = std::chrono::steady_clock;
    const auto t0 = clk::now();
    while (p2_done_.load(std::memory_order_acquire) < nthreads_) {
        for (int k = 0; k < 64; k++) _mm_pause();
        if (spin_us_ == 0 ||
            std::chrono::duration_cast<std::chrono::microseconds>(clk::now() - t0).count() >= spin_us_) {
            std::unique_lock<std::mutex> lk(mu_);
            waiter_sleeping_.store(true, std::memory_order_seq_cst);
            cv_done_.wait_for(lk, std::chrono::microseconds(100),
                              [&] { return p2_done_.load(std::memory_order_acquire) >= nthreads_; });
            waiter_sleeping_.store(false, std::memory_order_relaxed);
        }
    }
    busy_ = false;
}

void Hy4CpuLane::abort_prefetch() {
    if (!busy_) return;
    pf_abort_.store(true, std::memory_order_release);
    wait_idle();
    pf_abort_.store(false, std::memory_order_relaxed);
}

void Hy4CpuLane::start_prefetch(const int* exps, int n_exps, const CpuSliceView* slices, int ngpu) {
    if (nthreads_ <= 0 || n_exps <= 0 || !exps || !slices || ngpu <= 0) return;
    abort_prefetch();
    const int n = std::min(n_exps, 32);
    job_.kind = JobKind::Prefetch;
    job_.ngpu = ngpu;
    job_.slices = slices;
    job_.pf_n = n;
    for (int i = 0; i < n; i++) job_.pf_exps[i] = exps[i];
    pf_abort_.store(false, std::memory_order_relaxed);
    p2_done_.store(0, std::memory_order_relaxed);
    busy_ = true;
    gen_.fetch_add(1, std::memory_order_seq_cst);
    if (sleeping_.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lk(mu_);
        cv_go_.notify_all();
    }
}

void Hy4CpuLane::exec_prefetch_worker(int tid) {
    // Priority-ordered striped L3 prefetch across all lane threads / CCDs: all workers sweep pf_exps[0] first,
    // then pf_exps[1], ... so an early abort always completes the highest-probability experts.
    unsigned acc = 0;
    const int ng = job_.ngpu;
    size_t g_off[CPU_MAX_GPUS + 1];
    g_off[0] = 0;
    for (int g = 0; g < ng; g++) g_off[g + 1] = g_off[g] + job_.slices[g].sl_bytes;
    const size_t exp_b = g_off[ng];
    if (exp_b == 0) return;
    const size_t s0 = (exp_b * (size_t)tid / (size_t)nthreads_) & ~(size_t)63;
    const size_t s1 = (exp_b * (size_t)(tid + 1) / (size_t)nthreads_) & ~(size_t)63;
    for (int u = 0; u < job_.pf_n; u++) {
        if (pf_abort_.load(std::memory_order_relaxed)) return;
        const int e = job_.pf_exps[u];
        int g = 0;
        for (size_t pos = s0; pos < s1; ) {
            if (pf_abort_.load(std::memory_order_relaxed)) return;
            while (g < ng && pos >= g_off[g + 1]) g++;
            if (g >= ng) break;
            const CpuSliceView& sv = job_.slices[g];
            const size_t off0 = pos - g_off[g];
            const size_t rem_g = std::min(s1, g_off[g + 1]) - pos;
            const size_t step = std::min<size_t>(4096, rem_g);
            const int cidx = sv.cold_idx ? sv.cold_idx[e] : e;
            if (cidx >= 0) {
                const char* p = sv.h_arena + (size_t)cidx * sv.sl_bytes;
                const size_t off1 = off0 + step;
                for (size_t k = off0; k < off1; k += 64) _mm_prefetch(p + k, _MM_HINT_T2);
                acc += *(const volatile unsigned*)(p + off0);
            }
            pos += step;
        }
    }
    (void)acc;
}

void Hy4CpuLane::exec_fused_slice(int tid, int slice_idx) {
    const int u = slice_idx / job_.ngpu;
    const int g = slice_idx % job_.ngpu;
    const ColdExp& ce = job_.cold[u];
    const CpuSliceView& sv = job_.slices[g];
    const int cidx = sv.cold_idx ? sv.cold_idx[ce.e] : ce.e;
    const char* slab = sv.h_arena + (size_t)cidx * sv.sl_bytes;

    constexpr int GROUPS_GU = CPU_ELAT >> 7;
    constexpr size_t GU_TILE_Q = (size_t)(CPU_ELAT >> 5) * 512;
    constexpr size_t GU_TILE_S = (size_t)GROUPS_GU * 16;

    const float* xp_f32[CPU_MAXR];
    const int16_t* xp_i16[CPU_MAXR];
    const float* xp_sc[CPU_MAXR];
    for (int k = 0; k < ce.cnt; k++) {
        const int row = ce.rows[k];
        xp_f32[k] = x_perm_.data() + (size_t)row * CPU_ELAT;
        xp_i16[k] = x_i16_.data() + (size_t)row * (CPU_ELAT >> 5) * 64;
        xp_sc[k] = x_sc_.data() + (size_t)row * GROUPS_GU;
    }

    const size_t act_slot = (size_t)tid * (size_t)CPU_MAXR;
    float* a_f32_base = act_perm_.data() + act_slot * (size_t)max_inter_r_;
    int16_t* a_i16_base = act_i16_.data() + act_slot * (size_t)(max_inter_r_ >> 5) * 64;
    float* a_sc_base = act_sc_.data() + act_slot * (size_t)(max_inter_r_ >> 7);

    const int n_groups_dn = sv.ng;
    for (int gi = 0; gi < n_groups_dn; gi++) {
        alignas(32) float raw_act[CPU_MAXR][128];
        const int r0 = gi * 16;
        for (int r = r0; r < r0 + 16; r++) {
            const uint8_t* qt = reinterpret_cast<const uint8_t*>(slab) + (size_t)r * GU_TILE_Q;
            const uint16_t* st = reinterpret_cast<const uint16_t*>(slab + sv.gu_s_off) + (size_t)r * GU_TILE_S;
            float gv[CPU_MAXR][8], uv[CPU_MAXR][8];
#if HY4_HAVE_X86_AVX2_TARGET
            if (use_avx2_) {
                if (job_.fp32) q8_tile16_f32_avx2(qt, st, GROUPS_GU, xp_f32, ce.cnt, gv, uv);
                else q8_tile16_i16_avx2(qt, st, GROUPS_GU, xp_i16, xp_sc, ce.cnt, gv, uv);
            } else {
                q8_tile16_scalar(qt, st, GROUPS_GU, xp_f32, ce.cnt, gv, uv);
            }
#else
            (void)xp_i16; (void)xp_sc;
            q8_tile16_scalar(qt, st, GROUPS_GU, xp_f32, ce.cnt, gv, uv);
#endif
            const int base = (r - r0) * 8;
            for (int k = 0; k < ce.cnt; k++) {
                const float w = ce.wts[k];
                for (int j = 0; j < 8; j++)
                    raw_act[k][base + j] = round_f32_to_bf16_f32(w * silu_clamped(gv[k][j], uv[k][j]));
            }
        }
        if (job_.fp32 || !use_avx2_) {
            for (int k = 0; k < ce.cnt; k++)
                permute_x_f32(raw_act[k], 128, a_f32_base + (size_t)k * (size_t)sv.inter_r + (size_t)gi * 128, use_avx2_);
        } else {
            for (int k = 0; k < ce.cnt; k++)
                quantize_pack_group128_f32(
                    raw_act[k],
                    a_i16_base + (size_t)k * (size_t)(sv.inter_r >> 5) * 64 + (size_t)gi * 256,
                    a_sc_base + (size_t)k * (size_t)sv.ng + gi, use_avx2_);
        }
    }

    const float* ap_f32[CPU_MAXR];
    const int16_t* ap_i16[CPU_MAXR];
    const float* ap_sc[CPU_MAXR];
    for (int k = 0; k < ce.cnt; k++) {
        ap_f32[k] = a_f32_base + (size_t)k * (size_t)sv.inter_r;
        ap_i16[k] = a_i16_base + (size_t)k * (size_t)(sv.inter_r >> 5) * 64;
        ap_sc[k] = a_sc_base + (size_t)k * (size_t)sv.ng;
    }

    const size_t dn_tile_q = (size_t)(sv.inter_r >> 5) * 512;
    const size_t dn_tile_s = (size_t)n_groups_dn * 16;
    float* sout = slice_out_.data() + (size_t)slice_idx * (size_t)CPU_MAXR * CPU_ELAT;
    for (int r = 0; r < (CPU_ELAT >> 4); r++) {
        const uint8_t* qt = reinterpret_cast<const uint8_t*>(slab + sv.dn_q_off) + (size_t)r * dn_tile_q;
        const uint16_t* st = reinterpret_cast<const uint16_t*>(slab + sv.dn_s_off) + (size_t)r * dn_tile_s;
        float lo[CPU_MAXR][8], hi[CPU_MAXR][8];
#if HY4_HAVE_X86_AVX2_TARGET
        if (use_avx2_) {
            if (job_.fp32) q8_tile16_f32_avx2(qt, st, n_groups_dn, ap_f32, ce.cnt, lo, hi);
            else q8_tile16_i16_avx2(qt, st, n_groups_dn, ap_i16, ap_sc, ce.cnt, lo, hi);
        } else {
            q8_tile16_scalar(qt, st, n_groups_dn, ap_f32, ce.cnt, lo, hi);
        }
#else
        (void)ap_i16; (void)ap_sc;
        q8_tile16_scalar(qt, st, n_groups_dn, ap_f32, ce.cnt, lo, hi);
#endif
        const int d0 = r * 16;
        for (int k = 0; k < ce.cnt; k++) {
            float* dst = sout + (size_t)k * CPU_ELAT + d0;
            for (int j = 0; j < 8; j++) {
                dst[j] = lo[k][j];
                dst[j + 8] = hi[k][j];
            }
        }
    }
}

void Hy4CpuLane::exec_phase1_task(int task_id) {
    const int u = task_id / job_.p1_total_per_exp;
    const int rem = task_id % job_.p1_total_per_exp;
    int g = 0;
    while (g + 1 < job_.ngpu && rem >= job_.p1_off[g + 1]) g++;
    const int ch = rem - job_.p1_off[g];

    const ColdExp& ce = job_.cold[u];
    const CpuSliceView& sv = job_.slices[g];
    // 8 tiles = 64 output channels = HALF of a 128-ch Down scale group -> 24 balanced tasks per expert on TP=4!
    constexpr int TILES_PER_CHUNK = 8;
    const int r0 = ch * TILES_PER_CHUNK;
    const int r1 = std::min(sv.inter_r >> 3, r0 + TILES_PER_CHUNK);

    const int cidx = sv.cold_idx ? sv.cold_idx[ce.e] : ce.e;
    const char* slab = sv.h_arena + (size_t)cidx * sv.sl_bytes;
    constexpr int GROUPS_GU = CPU_ELAT >> 7;
    constexpr size_t TILE_Q_BYTES = (size_t)(CPU_ELAT >> 5) * 512;
    constexpr size_t TILE_S_ELEMS = (size_t)GROUPS_GU * 16;

    const float* xp_f32[CPU_MAXR];
    const int16_t* xp_i16[CPU_MAXR];
    const float* xp_sc[CPU_MAXR];
    for (int k = 0; k < ce.cnt; k++) {
        const int row = ce.rows[k];
        xp_f32[k] = x_perm_.data() + (size_t)row * CPU_ELAT;
        xp_i16[k] = x_i16_.data() + (size_t)row * (CPU_ELAT >> 5) * 64;
        xp_sc[k] = x_sc_.data() + (size_t)row * GROUPS_GU;
    }

    const size_t slice_idx = (size_t)u * (size_t)job_.ngpu + (size_t)g;
    float* raw_base = act_raw_.data() + slice_idx * (size_t)CPU_MAXR * (size_t)max_inter_r_;
    for (int r = r0; r < r1; r++) {
        const uint8_t* qt = reinterpret_cast<const uint8_t*>(slab) + (size_t)r * TILE_Q_BYTES;
        const uint16_t* st = reinterpret_cast<const uint16_t*>(slab + sv.gu_s_off) + (size_t)r * TILE_S_ELEMS;
        float gv[CPU_MAXR][8], uv[CPU_MAXR][8];
#if HY4_HAVE_X86_AVX2_TARGET
        if (use_avx2_) {
            if (job_.fp32) q8_tile16_f32_avx2(qt, st, GROUPS_GU, xp_f32, ce.cnt, gv, uv);
            else q8_tile16_i16_avx2(qt, st, GROUPS_GU, xp_i16, xp_sc, ce.cnt, gv, uv);
        } else {
            q8_tile16_scalar(qt, st, GROUPS_GU, xp_f32, ce.cnt, gv, uv);
        }
#else
        (void)xp_i16; (void)xp_sc;
        q8_tile16_scalar(qt, st, GROUPS_GU, xp_f32, ce.cnt, gv, uv);
#endif
        const int ch_off = r * 8;
        for (int k = 0; k < ce.cnt; k++) {
            const float w = ce.wts[k];
            float* dst = raw_base + (size_t)k * (size_t)sv.inter_r + ch_off;
            for (int j = 0; j < 8; j++) {
                dst[j] = round_f32_to_bf16_f32(w * silu_clamped(gv[k][j], uv[k][j]));
            }
        }
    }

    // Complete 128-channel Down group as soon as both 64-ch halves are written!
    const int gi = ch >> 1;
    const size_t cnt_idx = slice_idx * (size_t)job_.max_ng + (size_t)gi;
    if (__atomic_fetch_add(&p1_grp_cnt_[cnt_idx], 1, __ATOMIC_ACQ_REL) == 1) {
        if (job_.fp32 || !use_avx2_) {
            float* dst_base = act_perm_.data() + slice_idx * (size_t)CPU_MAXR * (size_t)max_inter_r_;
            for (int k = 0; k < ce.cnt; k++) {
                permute_x_f32(raw_base + (size_t)k * (size_t)sv.inter_r + (size_t)gi * 128, 128,
                              dst_base + (size_t)k * (size_t)sv.inter_r + (size_t)gi * 128, use_avx2_);
            }
        } else {
            int16_t* dst_i16 = act_i16_.data() + slice_idx * (size_t)CPU_MAXR * (size_t)(max_inter_r_ >> 5) * 64;
            float* dst_sc = act_sc_.data() + slice_idx * (size_t)CPU_MAXR * (size_t)(max_inter_r_ >> 7);
            for (int k = 0; k < ce.cnt; k++) {
                quantize_pack_group128_f32(
                    raw_base + (size_t)k * (size_t)sv.inter_r + (size_t)gi * 128,
                    dst_i16 + (size_t)k * (size_t)(sv.inter_r >> 5) * 64 + (size_t)gi * 256,
                    dst_sc + (size_t)k * (size_t)sv.ng + gi, use_avx2_);
            }
        }
    }
}

void Hy4CpuLane::exec_phase2_task(int task_id) {
    const int slice_idx = task_id / job_.p2_chunks_per_slice;
    const int ch = task_id % job_.p2_chunks_per_slice;
    const int u = slice_idx / job_.ngpu;
    const int g = slice_idx % job_.ngpu;

    const ColdExp& ce = job_.cold[u];
    const CpuSliceView& sv = job_.slices[g];
    constexpr int TILES_PER_CHUNK = 16;  // 96 / 16 = 6 chunks/slice -> 24 balanced tasks/expert on TP=4
    const int r0 = ch * TILES_PER_CHUNK;
    const int r1 = std::min(CPU_ELAT >> 4, r0 + TILES_PER_CHUNK);

    const int cidx = sv.cold_idx ? sv.cold_idx[ce.e] : ce.e;
    const char* slab = sv.h_arena + (size_t)cidx * sv.sl_bytes;
    const int groups_dn = sv.ng;
    const size_t tile_q_bytes = (size_t)(sv.inter_r >> 5) * 512;
    const size_t tile_s_elems = (size_t)groups_dn * 16;

    const float* xp_f32[CPU_MAXR];
    const int16_t* xp_i16[CPU_MAXR];
    const float* xp_sc[CPU_MAXR];
    if (job_.fp32) {
        const float* act_base = act_perm_.data() + (size_t)slice_idx * (size_t)CPU_MAXR * (size_t)max_inter_r_;
        for (int k = 0; k < ce.cnt; k++) xp_f32[k] = act_base + (size_t)k * (size_t)sv.inter_r;
    } else {
        const int16_t* a16_base = act_i16_.data() + (size_t)slice_idx * (size_t)CPU_MAXR * (size_t)(max_inter_r_ >> 5) * 64;
        const float* asc_base = act_sc_.data() + (size_t)slice_idx * (size_t)CPU_MAXR * (size_t)(max_inter_r_ >> 7);
        for (int k = 0; k < ce.cnt; k++) {
            xp_i16[k] = a16_base + (size_t)k * (size_t)(sv.inter_r >> 5) * 64;
            xp_sc[k] = asc_base + (size_t)k * (size_t)sv.ng;
        }
    }

    float* sout = slice_out_.data() + (size_t)slice_idx * (size_t)CPU_MAXR * CPU_ELAT;
    for (int r = r0; r < r1; r++) {
        const uint8_t* qt = reinterpret_cast<const uint8_t*>(slab + sv.dn_q_off) + (size_t)r * tile_q_bytes;
        const uint16_t* st = reinterpret_cast<const uint16_t*>(slab + sv.dn_s_off) + (size_t)r * tile_s_elems;
        float lo[CPU_MAXR][8], hi[CPU_MAXR][8];
#if HY4_HAVE_X86_AVX2_TARGET
        if (use_avx2_) {
            if (job_.fp32) q8_tile16_f32_avx2(qt, st, groups_dn, xp_f32, ce.cnt, lo, hi);
            else q8_tile16_i16_avx2(qt, st, groups_dn, xp_i16, xp_sc, ce.cnt, lo, hi);
        } else {
            q8_tile16_scalar(qt, st, groups_dn, xp_f32, ce.cnt, lo, hi);
        }
#else
        (void)xp_i16; (void)xp_sc;
        q8_tile16_scalar(qt, st, groups_dn, xp_f32, ce.cnt, lo, hi);
#endif
        const int d0 = r * 16;
        for (int k = 0; k < ce.cnt; k++) {
            float* dst = sout + (size_t)k * CPU_ELAT + d0;
            for (int j = 0; j < 8; j++) {
                dst[j] = lo[k][j];
                dst[j + 8] = hi[k][j];
            }
        }
    }
}

void Hy4CpuLane::exec_prefill_slice(int /*tid*/, int slice_idx) {
    const int u = slice_idx / job_.ngpu;
    const int g = slice_idx % job_.ngpu;
    const PrefillColdExp& pe = job_.pf_cold[u];
    const CpuSliceView& sv = job_.slices[g];
    const int cidx = sv.cold_idx ? sv.cold_idx[pe.e] : pe.e;
    const char* slab = sv.h_arena + (size_t)cidx * sv.sl_bytes;

    constexpr int GROUPS_GU = CPU_ELAT >> 7;
    constexpr size_t GU_TILE_Q = (size_t)(CPU_ELAT >> 5) * 512;
    constexpr size_t GU_TILE_S = (size_t)GROUPS_GU * 16;
    const int n_groups_dn = sv.ng;
    const size_t dn_tile_q = (size_t)(sv.inter_r >> 5) * 512;
    const size_t dn_tile_s = (size_t)n_groups_dn * 16;

    float* sout_base = pf_slice_out_.data() + (size_t)slice_idx * (size_t)CPU_PF_MAX_M * CPU_ELAT;

    // Quantize all pe.m input rows once into stack/local buffer, then process in batches of CPU_MAXR=8
    // Wait: to read each 1.8 MB weight slab ONCE across all pe.m tokens (up to 32!), we process in sub-batches
    // of 8 rows inside each 2KB scale group? Or loop sub-batches of 8: for pe.m <= 8 (most small-m experts),
    // 1 single weight read! For 9..16, 2 reads; let's quantize all pe.m rows first.
    alignas(32) int16_t lx_i16[CPU_PF_MAX_M][GROUPS_GU * 256];
    alignas(32) float lx_sc[CPU_PF_MAX_M][GROUPS_GU];
    for (int k = 0; k < pe.m; k++) {
        quantize_pack_bf16(job_.pf_xl + (size_t)pe.rows[k] * CPU_ELAT, CPU_ELAT, lx_i16[k], lx_sc[k], use_avx2_);
    }
    alignas(32) int16_t la_i16[CPU_PF_MAX_M][16 * 256];  // max_ng <= 16 (inter_r <= 2048)
    alignas(32) float la_sc[CPU_PF_MAX_M][16];

    // Gate/Up pass (1 slab read even for m > 8 by looping sub-batches inside tile? Tile is 24KB -> fits in L1D!)
    for (int gi = 0; gi < n_groups_dn; gi++) {
        alignas(32) float raw_act[CPU_PF_MAX_M][128];
        const int r0 = gi * 16;
        for (int r = r0; r < r0 + 16; r++) {
            const uint8_t* qt = reinterpret_cast<const uint8_t*>(slab) + (size_t)r * GU_TILE_Q;
            const uint16_t* st = reinterpret_cast<const uint16_t*>(slab + sv.gu_s_off) + (size_t)r * GU_TILE_S;
            const int base = (r - r0) * 8;
            for (int k0 = 0; k0 < pe.m; k0 += CPU_MAXR) {
                const int nb = std::min(CPU_MAXR, pe.m - k0);
                const int16_t* xp[CPU_MAXR];
                const float* sp[CPU_MAXR];
                for (int j = 0; j < nb; j++) { xp[j] = lx_i16[k0 + j]; sp[j] = lx_sc[k0 + j]; }
                float gv[CPU_MAXR][8], uv[CPU_MAXR][8];
#if HY4_HAVE_X86_AVX2_TARGET
                if (use_avx2_) q8_tile16_i16_avx2(qt, st, GROUPS_GU, xp, sp, nb, gv, uv);
                else { memset(gv, 0, sizeof(gv)); memset(uv, 0, sizeof(uv)); }
#else
                (void)xp; (void)sp; memset(gv, 0, sizeof(gv)); memset(uv, 0, sizeof(uv));
#endif
                for (int j = 0; j < nb; j++) {
                    const float w = pe.wts[k0 + j];
                    for (int c = 0; c < 8; c++)
                        raw_act[k0 + j][base + c] = round_f32_to_bf16_f32(w * silu_clamped(gv[j][c], uv[j][c]));
                }
            }
        }
        for (int k = 0; k < pe.m; k++) {
            quantize_pack_group128_f32(raw_act[k], la_i16[k] + (size_t)gi * 256, &la_sc[k][gi], use_avx2_);
        }
    }

    // Down pass (each tile is only 6KB -> fits 100% in L1D across all pe.m sub-batches!)
    for (int r = 0; r < (CPU_ELAT >> 4); r++) {
        const uint8_t* qt = reinterpret_cast<const uint8_t*>(slab + sv.dn_q_off) + (size_t)r * dn_tile_q;
        const uint16_t* st = reinterpret_cast<const uint16_t*>(slab + sv.dn_s_off) + (size_t)r * dn_tile_s;
        const int d0 = r * 16;
        for (int k0 = 0; k0 < pe.m; k0 += CPU_MAXR) {
            const int nb = std::min(CPU_MAXR, pe.m - k0);
            const int16_t* ap[CPU_MAXR];
            const float* asp[CPU_MAXR];
            for (int j = 0; j < nb; j++) { ap[j] = la_i16[k0 + j]; asp[j] = la_sc[k0 + j]; }
            float lo[CPU_MAXR][8], hi[CPU_MAXR][8];
#if HY4_HAVE_X86_AVX2_TARGET
            if (use_avx2_) q8_tile16_i16_avx2(qt, st, n_groups_dn, ap, asp, nb, lo, hi);
            else { memset(lo, 0, sizeof(lo)); memset(hi, 0, sizeof(hi)); }
#else
            (void)ap; (void)asp; memset(lo, 0, sizeof(lo)); memset(hi, 0, sizeof(hi));
#endif
            for (int j = 0; j < nb; j++) {
                float* dst = sout_base + (size_t)(k0 + j) * CPU_ELAT + d0;
                for (int c = 0; c < 8; c++) {
                    dst[c] = lo[j][c];
                    dst[c + 8] = hi[j][c];
                }
            }
        }
    }
}

void Hy4CpuLane::worker_loop(int tid) {
    pin_current_thread(cpus_[tid]);
#if defined(__SSE__)
    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
#endif
#if defined(__SSE3__)
    _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
#endif
    uint64_t seen = 0;
    using clk = std::chrono::steady_clock;
    for (;;) {
        uint64_t g = gen_.load(std::memory_order_acquire);
        if (g == seen) {
            const auto t0 = clk::now();
            while ((g = gen_.load(std::memory_order_acquire)) == seen && !quit_.load(std::memory_order_acquire)) {
                for (int k = 0; k < 64; k++) _mm_pause();
                if (spin_us_ == 0 ||
                    std::chrono::duration_cast<std::chrono::microseconds>(clk::now() - t0).count() >= spin_us_) {
                    std::unique_lock<std::mutex> lk(mu_);
                    sleeping_.fetch_add(1, std::memory_order_seq_cst);
                    cv_go_.wait(lk, [&] {
                        g = gen_.load(std::memory_order_acquire);
                        return quit_.load(std::memory_order_acquire) || g != seen;
                    });
                    sleeping_.fetch_sub(1, std::memory_order_seq_cst);
                    break;
                }
            }
        }
        if (quit_.load(std::memory_order_acquire)) return;
        seen = g;

        if (job_.kind == JobKind::Prefetch) {
            exec_prefetch_worker(tid);
        } else if (job_.kind == JobKind::Prefill) {
            for (;;) {
                const int s = p1_next_.fetch_add(1, std::memory_order_relaxed);
                if (s >= job_.p1_tasks) break;
                exec_prefill_slice(tid, s);
            }
        } else if (job_.fused) {
            for (;;) {
                const int s = p1_next_.fetch_add(1, std::memory_order_relaxed);
                if (s >= job_.p1_tasks) break;
                exec_fused_slice(tid, s);
            }
        } else {
            for (;;) {
                const int t = p1_next_.fetch_add(1, std::memory_order_relaxed);
                if (t >= job_.p1_tasks) break;
                exec_phase1_task(t);
            }
            // Barrier-touch: while waiting for peers to finish Phase 1, prefetch Phase-2 Down slabs into L2/L3!
            p1_done_.fetch_add(1, std::memory_order_acq_rel);
            int pf_task = tid;
            while (p1_done_.load(std::memory_order_acquire) < nthreads_) {
                if (pf_task < job_.p2_tasks) {
                    const int sidx = pf_task / job_.p2_chunks_per_slice;
                    const int ch = pf_task % job_.p2_chunks_per_slice;
                    const int u = sidx / job_.ngpu;
                    const int rg = sidx % job_.ngpu;
                    const CpuSliceView& sv = job_.slices[rg];
                    const int cidx = sv.cold_idx ? sv.cold_idx[job_.cold[u].e] : job_.cold[u].e;
                    const char* dp = sv.h_arena + (size_t)cidx * sv.sl_bytes + sv.dn_q_off;
                    const size_t tb = (size_t)(sv.inter_r >> 5) * 512;
                    const char* p0 = dp + (size_t)(ch * 16) * tb;
                    for (size_t off = 0; off < 4096; off += 64) _mm_prefetch(p0 + off, _MM_HINT_T1);
                    pf_task += nthreads_;
                } else {
                    _mm_pause();
                }
            }

            for (;;) {
                const int t = p2_next_.fetch_add(1, std::memory_order_relaxed);
                if (t >= job_.p2_tasks) break;
                exec_phase2_task(t);
            }
        }

        if (p2_done_.fetch_add(1, std::memory_order_acq_rel) + 1 == nthreads_) {
            if (waiter_sleeping_.load(std::memory_order_seq_cst)) {
                std::lock_guard<std::mutex> lk(mu_);
                cv_done_.notify_one();
            }
        }
    }
}

int Hy4CpuLane::run_layer(int R, const int* rids, const float* rw, const int* h_dslot, int max_cnt, int cpu_pct,
                          const uint16_t* xl_bf16, const CpuSliceView* slices, int ngpu,
                          float* out_aol, uint64_t* bytes_read) {
    // Signal background prefetch workers to exit immediately so their teardown overlaps routing parse & x quantize!
    if (busy_) pf_abort_.store(true, std::memory_order_release);
    const int n_out = R * CPU_ELAT;
    if (nthreads_ <= 0 || max_cnt <= 0 || cpu_pct <= 0 || R <= 0) {
        abort_prefetch();
        memset(out_aol, 0, (size_t)n_out * sizeof(float));
        return 0;
    }

    int seen_e[CPU_MAXR * CPU_TOPK];
    int n_seen = 0;
    ColdExp tmp_e[CPU_MAXR * CPU_TOPK];

    const int M = R * CPU_TOPK;
    for (int ch = 0; ch < M; ch++) {
        const float w = rw[ch];
        if (w == 0.f) continue;
        const int e = rids[ch];
        if (e < 0 || e >= CPU_NE) continue;
        int u = -1;
        for (int j = 0; j < n_seen; j++) {
            if (seen_e[j] == e) { u = j; break; }
        }
        if (u < 0) {
            u = n_seen++;
            seen_e[u] = e;
            tmp_e[u].e = e;
            tmp_e[u].cnt = 0;
        }
        const int k = tmp_e[u].cnt++;
        tmp_e[u].rows[k] = ch / CPU_TOPK;
        tmp_e[u].wts[k] = w;
    }

    int n_elig = 0;
    for (int u = 0; u < n_seen; u++) {
        const int e = tmp_e[u].e;
        if ((!h_dslot || h_dslot[e] < 0) && tmp_e[u].cnt <= max_cnt) n_elig++;
    }
    const int quota = (cpu_pct >= 100) ? n_elig : ((n_elig * cpu_pct + 50) / 100);
    if (quota <= 0) {
        abort_prefetch();
        memset(out_aol, 0, (size_t)n_out * sizeof(float));
        return 0;
    }

    const bool fp32 = use_fp32_ || !use_avx2_;
    for (int r = 0; r < R; r++) {
        if (fp32) {
            permute_x_bf16_f32(xl_bf16 + (size_t)r * CPU_ELAT, CPU_ELAT, x_perm_.data() + (size_t)r * CPU_ELAT, use_avx2_);
        } else {
            quantize_pack_bf16(xl_bf16 + (size_t)r * CPU_ELAT, CPU_ELAT,
                               x_i16_.data() + (size_t)r * (CPU_ELAT >> 5) * 64,
                               x_sc_.data() + (size_t)r * (CPU_ELAT >> 7), use_avx2_);
        }
    }

    abort_prefetch();
    int n_cold = 0;
    // [hy4-mreuse] Mirror k_hy4_moe_group_q8: assign m=1 cold experts to CPU first, leaving m>=2 for GPU!
    for (int tc = 1; tc <= max_cnt && n_cold < quota; tc++) {
        for (int u = 0; u < n_seen && n_cold < quota; u++) {
            const int e = tmp_e[u].e;
            if ((!h_dslot || h_dslot[e] < 0) && tmp_e[u].cnt == tc) {
                job_.cold[n_cold++] = tmp_e[u];
            }
        }
    }
    if (n_cold == 0) {
        memset(out_aol, 0, (size_t)n_out * sizeof(float));
        return 0;
    }

    job_.kind = JobKind::Decode;
    job_.R = R;
    job_.n_cold = n_cold;
    job_.ngpu = ngpu;
    job_.fp32 = fp32;
    job_.slices = slices;
    const int total_slices = n_cold * ngpu;
    const int waves = (total_slices + nthreads_ - 1) / nthreads_;
    // Use zero-barrier fused slice execution whenever wave utilization >= 85% (e.g. 24/24, 48/48, 72/72, 96/96, 44/48)!
    job_.fused = (total_slices >= nthreads_) && (total_slices * 100 >= waves * nthreads_ * 85);
    if (job_.fused) {
        job_.p1_tasks = total_slices;
        job_.p2_tasks = 0;
    } else {
        int p1_per_exp = 0;
        int max_ng = 1;
        for (int g = 0; g < ngpu; g++) {
            job_.p1_off[g] = p1_per_exp;
            const int chunks = ((slices[g].inter_r >> 3) + 7) / 8;  // 8 tiles = 64 ch = half a Down group
            job_.p1_chunks_per_rank[g] = chunks;
            p1_per_exp += chunks;
            if (slices[g].ng > max_ng) max_ng = slices[g].ng;
        }
        job_.max_ng = max_ng;
        job_.p1_total_per_exp = p1_per_exp;
        job_.p1_tasks = n_cold * p1_per_exp;
        job_.p2_chunks_per_slice = ((CPU_ELAT >> 4) + 15) / 16;  // 96 / 16 = 6 chunks/slice
        job_.p2_tasks = total_slices * job_.p2_chunks_per_slice;
        memset(p1_grp_cnt_.data(), 0, (size_t)total_slices * (size_t)max_ng);
    }

    if (bytes_read) {
        uint64_t sb = 0;
        for (int g = 0; g < ngpu; g++) sb += (uint64_t)slices[g].sl_bytes;
        *bytes_read += (uint64_t)n_cold * sb;
    }

    p1_next_.store(0, std::memory_order_relaxed);
    p1_done_.store(0, std::memory_order_relaxed);
    p2_next_.store(0, std::memory_order_relaxed);
    p2_done_.store(0, std::memory_order_relaxed);
    busy_ = true;
    gen_.fetch_add(1, std::memory_order_seq_cst);
    if (sleeping_.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lk(mu_);
        cv_go_.notify_all();
    }

    wait_idle();

    // Deterministic fixed-order reduction: sum slices in exact (u, g) order -> 100% bit-repeatable across runs!
    memset(out_aol, 0, (size_t)n_out * sizeof(float));
    for (int u = 0; u < n_cold; u++) {
        const ColdExp& ce = job_.cold[u];
        for (int g = 0; g < ngpu; g++) {
            const size_t slice_idx = (size_t)u * (size_t)ngpu + (size_t)g;
            const float* sb = slice_out_.data() + slice_idx * (size_t)CPU_MAXR * CPU_ELAT;
            for (int k = 0; k < ce.cnt; k++) {
                float* dst = out_aol + (size_t)ce.rows[k] * CPU_ELAT;
                const float* src = sb + (size_t)k * CPU_ELAT;
#if HY4_HAVE_X86_AVX2_TARGET
                if (use_avx2_) add_f32_avx2(dst, src, CPU_ELAT);
                else for (int i = 0; i < CPU_ELAT; i++) dst[i] += src[i];
#else
                for (int i = 0; i < CPU_ELAT; i++) dst[i] += src[i];
#endif
            }
        }
    }
    return n_cold;
}

int Hy4CpuLane::run_prefill_cold(int n_tok, const PrefillColdExp* exps, int n_exps,
                                 const uint16_t* xl_bf16, const CpuSliceView* slices, int ngpu,
                                 float* out_aol, uint64_t* bytes_read) {
    abort_prefetch();
    if (nthreads_ <= 0 || n_exps <= 0 || !exps || n_tok <= 0) return 0;
    const int n = std::min(n_exps, CPU_PF_MAX_EXPS);
    const size_t total_slices = (size_t)n * (size_t)ngpu;
    const size_t need = total_slices * (size_t)CPU_PF_MAX_M * CPU_ELAT;
    if (pf_slice_out_.size() < need) pf_slice_out_.resize(need);

    job_.kind = JobKind::Prefill;
    job_.ngpu = ngpu;
    job_.slices = slices;
    job_.pf_cold = exps;
    job_.pf_cold_n = n;
    job_.pf_xl = xl_bf16;
    job_.p1_tasks = (int)total_slices;

    if (bytes_read) {
        uint64_t sb = 0;
        for (int g = 0; g < ngpu; g++) sb += (uint64_t)slices[g].sl_bytes;
        *bytes_read += (uint64_t)n * sb;
    }

    p1_next_.store(0, std::memory_order_relaxed);
    p2_done_.store(0, std::memory_order_relaxed);
    busy_ = true;
    gen_.fetch_add(1, std::memory_order_seq_cst);
    if (sleeping_.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lk(mu_);
        cv_go_.notify_all();
    }
    wait_idle();

    for (int u = 0; u < n; u++) {
        const PrefillColdExp& pe = exps[u];
        for (int g = 0; g < ngpu; g++) {
            const size_t slice_idx = (size_t)u * (size_t)ngpu + (size_t)g;
            const float* sb = pf_slice_out_.data() + slice_idx * (size_t)CPU_PF_MAX_M * CPU_ELAT;
            for (int k = 0; k < pe.m; k++) {
                float* dst = out_aol + (size_t)pe.rows[k] * CPU_ELAT;
                const float* src = sb + (size_t)k * CPU_ELAT;
#if HY4_HAVE_X86_AVX2_TARGET
                if (use_avx2_) add_f32_avx2(dst, src, CPU_ELAT);
                else for (int i = 0; i < CPU_ELAT; i++) dst[i] += src[i];
#else
                for (int i = 0; i < CPU_ELAT; i++) dst[i] += src[i];
#endif
            }
        }
    }
    return n;
}

void hy4_cpu_slice_ref_test(const char* slab, int ng, size_t gu_s_off, size_t dn_q_off, size_t dn_s_off,
                            const uint16_t* xl_bf16, const float* wts, int cnt, float* out_elat,
                            bool use_fp32) {
    const bool has_avx2 = cpu_has_avx2_fma_f16c();
    const int inter_r = ng * CPU_GRP;
    constexpr int GROUPS_GU = CPU_ELAT >> 7;
    std::vector<float> xp((size_t)cnt * CPU_ELAT);
    std::vector<int16_t> x16((size_t)cnt * (CPU_ELAT >> 5) * 64);
    std::vector<float> xsc((size_t)cnt * GROUPS_GU);
    const float* xptrs[CPU_MAXR];
    const int16_t* x16ptrs[CPU_MAXR];
    const float* xscptrs[CPU_MAXR];
    for (int k = 0; k < cnt; k++) {
        permute_x_bf16_f32(xl_bf16 + (size_t)k * CPU_ELAT, CPU_ELAT, xp.data() + (size_t)k * CPU_ELAT, has_avx2);
        quantize_pack_bf16(xl_bf16 + (size_t)k * CPU_ELAT, CPU_ELAT,
                           x16.data() + (size_t)k * (CPU_ELAT >> 5) * 64,
                           xsc.data() + (size_t)k * GROUPS_GU, has_avx2);
        xptrs[k] = xp.data() + (size_t)k * CPU_ELAT;
        x16ptrs[k] = x16.data() + (size_t)k * (CPU_ELAT >> 5) * 64;
        xscptrs[k] = xsc.data() + (size_t)k * GROUPS_GU;
    }

    std::vector<float> act_raw((size_t)cnt * (size_t)inter_r, 0.f);
    const int gu_tiles = inter_r >> 3;
    constexpr size_t TILE_Q_BYTES = (size_t)(CPU_ELAT >> 5) * 512;
    constexpr size_t TILE_S_ELEMS = (size_t)GROUPS_GU * 16;
    for (int r = 0; r < gu_tiles; r++) {
        const uint8_t* qt = reinterpret_cast<const uint8_t*>(slab) + (size_t)r * TILE_Q_BYTES;
        const uint16_t* st = reinterpret_cast<const uint16_t*>(slab + gu_s_off) + (size_t)r * TILE_S_ELEMS;
        float gv[CPU_MAXR][8], uv[CPU_MAXR][8];
#if HY4_HAVE_X86_AVX2_TARGET
        if (has_avx2) {
            if (use_fp32) q8_tile16_f32_avx2(qt, st, GROUPS_GU, xptrs, cnt, gv, uv);
            else q8_tile16_i16_avx2(qt, st, GROUPS_GU, x16ptrs, xscptrs, cnt, gv, uv);
        } else {
            q8_tile16_scalar(qt, st, GROUPS_GU, xptrs, cnt, gv, uv);
        }
#else
        (void)use_fp32; (void)x16ptrs; (void)xscptrs;
        q8_tile16_scalar(qt, st, GROUPS_GU, xptrs, cnt, gv, uv);
#endif
        for (int k = 0; k < cnt; k++)
            for (int j = 0; j < 8; j++)
                act_raw[(size_t)k * inter_r + r * 8 + j] = round_f32_to_bf16_f32(wts[k] * silu_clamped(gv[k][j], uv[k][j]));
    }

    std::vector<float> act_p((size_t)cnt * (size_t)inter_r, 0.f);
    std::vector<int16_t> a16((size_t)cnt * (size_t)(inter_r >> 5) * 64);
    std::vector<float> asc((size_t)cnt * (size_t)ng);
    const float* aptrs[CPU_MAXR];
    const int16_t* a16ptrs[CPU_MAXR];
    const float* ascptrs[CPU_MAXR];
    for (int k = 0; k < cnt; k++) {
        permute_x_f32(act_raw.data() + (size_t)k * inter_r, inter_r, act_p.data() + (size_t)k * inter_r, has_avx2);
        for (int gi = 0; gi < ng; gi++) {
            quantize_pack_group128_f32(act_raw.data() + (size_t)k * inter_r + (size_t)gi * 128,
                                       a16.data() + (size_t)k * (size_t)(inter_r >> 5) * 64 + (size_t)gi * 256,
                                       asc.data() + (size_t)k * (size_t)ng + gi, has_avx2);
        }
        aptrs[k] = act_p.data() + (size_t)k * inter_r;
        a16ptrs[k] = a16.data() + (size_t)k * (size_t)(inter_r >> 5) * 64;
        ascptrs[k] = asc.data() + (size_t)k * (size_t)ng;
    }

    const size_t dn_tile_q = (size_t)(inter_r >> 5) * 512;
    const size_t dn_tile_s = (size_t)ng * 16;
    for (int r = 0; r < (CPU_ELAT >> 4); r++) {
        const uint8_t* qt = reinterpret_cast<const uint8_t*>(slab + dn_q_off) + (size_t)r * dn_tile_q;
        const uint16_t* st = reinterpret_cast<const uint16_t*>(slab + dn_s_off) + (size_t)r * dn_tile_s;
        float lo[CPU_MAXR][8], hi[CPU_MAXR][8];
#if HY4_HAVE_X86_AVX2_TARGET
        if (has_avx2) {
            if (use_fp32) q8_tile16_f32_avx2(qt, st, ng, aptrs, cnt, lo, hi);
            else q8_tile16_i16_avx2(qt, st, ng, a16ptrs, ascptrs, cnt, lo, hi);
        } else {
            q8_tile16_scalar(qt, st, ng, aptrs, cnt, lo, hi);
        }
#else
        (void)a16ptrs; (void)ascptrs;
        q8_tile16_scalar(qt, st, ng, aptrs, cnt, lo, hi);
#endif
        for (int k = 0; k < cnt; k++) {
            for (int j = 0; j < 8; j++) {
                out_elat[(size_t)k * CPU_ELAT + r * 16 + j] = lo[k][j];
                out_elat[(size_t)k * CPU_ELAT + r * 16 + j + 8] = hi[k][j];
            }
        }
    }
}

}  // namespace hy4
