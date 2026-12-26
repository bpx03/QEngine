// Portable hybrid AVX2 CPU cold-expert decode lane for Qwen3.8-Flash-Next W8A16.
// Compiled as plain portable x86-64 (no -march=native); AVX2/FMA/F16C kernels use function-level
// target attributes with runtime CPUID dispatch and a portable scalar fallback.

#include "tier_lane.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace flash {
namespace {

static constexpr size_t kGG_Q8 = (size_t)2 * kCpuLaneGrp * kCpuLaneH;        // 655,360 B
static constexpr size_t kGG_S8 = (size_t)2 * kCpuLaneGrp * (kCpuLaneH / 128) * 2;  // 10,240 B
static constexpr size_t kGD_Q8 = (size_t)kCpuLaneH * kCpuLaneGrp;            // 327,680 B
static constexpr size_t kOffGS = kGG_Q8;
static constexpr size_t kOffDQ = kGG_Q8 + kGG_S8;
static constexpr size_t kOffDS = kGG_Q8 + kGG_S8 + kGD_Q8;

static constexpr int kGuTiles = (2 * kCpuLaneGrp) / 16;  // 16
static constexpr int kGuGroups = kCpuLaneH / 128;        // 20
static constexpr int kGuChunks = kCpuLaneH / 32;         // 80
static constexpr int kDnTiles = kCpuLaneH / 16;          // 160
static constexpr int kDnChunks = kCpuLaneGrp / 32;       // 4
static constexpr float kActClamp = 2047.0f;              // matches GPU kXhClamp

static inline float bf16_to_f32(uint16_t u) {
    uint32_t bits = (uint32_t)u << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static inline float silu_f32(float x) {
    return x / (1.0f + std::exp(-x));
}

static inline void cpu_pause() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

// ------------------------------------------------------------------ Portable CPU Topology (CpuCoreMap)

static std::string read_sysfs_str(const std::string& path) {
    std::ifstream f(path);
    std::string s;
    if (f && std::getline(f, s)) {
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
        return s;
    }
    return {};
}

static bool read_sysfs_int(const std::string& path, int& out) {
    const std::string s = read_sysfs_str(path);
    if (s.empty()) return false;
    out = std::atoi(s.c_str());
    return true;
}

static std::set<int> parse_cpu_list(const std::string& s) {
    std::set<int> out;
    if (s.empty()) return out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) continue;
        const size_t dash = tok.find('-');
        if (dash == std::string::npos) {
            const int c = std::atoi(tok.c_str());
            if (c >= 0) out.insert(c);
        } else {
            const int a = std::atoi(tok.substr(0, dash).c_str());
            const int b = std::atoi(tok.substr(dash + 1).c_str());
            if (a >= 0 && b >= a) {
                for (int c = a; c <= b; c++) out.insert(c);
            }
        }
    }
    return out;
}

static void pin_current_thread(int cpu_id) {
#if defined(__linux__)
    if (cpu_id < 0 || cpu_id >= CPU_SETSIZE) return;
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(cpu_id, &cs);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
#else
    (void)cpu_id;
#endif
}

static void pin_tid_mask(int tid, const std::vector<int>& cpus) {
#if defined(__linux__)
    if (cpus.empty()) return;
    cpu_set_t cs;
    CPU_ZERO(&cs);
    for (int c : cpus) {
        if (c >= 0 && c < CPU_SETSIZE) CPU_SET(c, &cs);
    }
    if (CPU_COUNT(&cs) > 0) (void)sched_setaffinity((pid_t)tid, sizeof(cs), &cs);
#else
    (void)tid;
    (void)cpus;
#endif
}

static std::string fmt_core_list(const std::vector<int>& cores) {
    if (cores.empty()) return "none";
    std::string s;
    for (size_t i = 0; i < cores.size();) {
        size_t j = i;
        while (j + 1 < cores.size() && cores[j + 1] == cores[j] + 1) j++;
        if (!s.empty()) s += ',';
        if (j >= i + 2) s += std::to_string(cores[i]) + "-" + std::to_string(cores[j]);
        else {
            for (size_t k = i; k <= j; k++) {
                if (k > i) s += ',';
                s += std::to_string(cores[k]);
            }
        }
        i = j + 1;
    }
    return s;
}

// ------------------------------------------------------------------ Input Quantization (15-bit signed int16 per g128)
// Packs each 32-element chunk into 64 int16_t (4 x 16 = 4 YMM vectors) matching the exact byte order of
// tile_w8_ob_kernel's 16-byte lanes [lo_01, hi_01, lo_89, hi_89, lo_1617, hi_1617, lo_2425, hi_2425]:
// duplicating each pair once eliminates ALL vpshufb/unpack instructions in the inner loop!
static void quantize_f32_g128_dup(const float* src, int K, int16_t* dst_q, float* dst_sc) {
    const int ng = K >> 7;
    for (int gi = 0; gi < ng; gi++) {
        const float* gsrc = src + gi * 128;
        float mx = 0.0f;
        for (int i = 0; i < 128; i++) {
            const float a = std::fabs(gsrc[i]);
            if (a > mx) mx = a;
        }
        const float sc = mx > 0.0f ? (mx / 16383.0f) : 0.0f;
        const float inv = mx > 0.0f ? (16383.0f / mx) : 0.0f;
        dst_sc[gi] = sc;
        for (int c = 0; c < 4; c++) {
            const float* cs = gsrc + c * 32;
            int16_t* cd = dst_q + (gi * 4 + c) * 64;
            for (int tq = 0; tq < 4; tq++) {
                const int b = tq * 2;
                int16_t* o = cd + tq * 16;
                const int16_t v0  = (int16_t)std::lrintf(cs[b + 0] * inv);
                const int16_t v1  = (int16_t)std::lrintf(cs[b + 1] * inv);
                const int16_t v8  = (int16_t)std::lrintf(cs[b + 8] * inv);
                const int16_t v9  = (int16_t)std::lrintf(cs[b + 9] * inv);
                const int16_t v16 = (int16_t)std::lrintf(cs[b + 16] * inv);
                const int16_t v17 = (int16_t)std::lrintf(cs[b + 17] * inv);
                const int16_t v24 = (int16_t)std::lrintf(cs[b + 24] * inv);
                const int16_t v25 = (int16_t)std::lrintf(cs[b + 25] * inv);
                o[0]  = v0;  o[1]  = v1;  o[2]  = v0;  o[3]  = v1;
                o[4]  = v8;  o[5]  = v9;  o[6]  = v8;  o[7]  = v9;
                o[8]  = v16; o[9]  = v17; o[10] = v16; o[11] = v17;
                o[12] = v24; o[13] = v25; o[14] = v24; o[15] = v25;
            }
        }
    }
}

static void bf16_row_to_f32(const uint16_t* src, float* dst, int K) {
    for (int i = 0; i < K; i++) dst[i] = bf16_to_f32(src[i]);
}

// ------------------------------------------------------------------ Portable Scalar Reference Kernel
// Reads QEngine's tile_w8_ob_kernel layout directly (signed int8_t bytes, BF16 g128 scales).
static void tile16_scalar_row(const uint8_t* q_tile, const uint16_t* s_tile, int K,
                              const float* x, float out_lo[8], float out_hi[8]) {
    const int ng = K >> 7;
    for (int g = 0; g < 8; g++) {
        out_lo[g] = 0.0f;
        out_hi[g] = 0.0f;
    }
    for (int gi = 0; gi < ng; gi++) {
        const uint16_t* sp = s_tile + gi * 16;
        for (int g = 0; g < 8; g++) {
            float alo = 0.0f, ahi = 0.0f;
            for (int c = 0; c < 4; c++) {
                const int ch = gi * 4 + c;
                const int8_t* p = reinterpret_cast<const int8_t*>(q_tile + (size_t)ch * 512 + g * 64);
                const float* xc = x + ch * 32;
                for (int tq = 0; tq < 4; tq++) {
                    const int8_t* l = p + tq * 16;
                    const int b = tq * 2;
                    alo += (float)l[0] * xc[b + 0] + (float)l[1] * xc[b + 1] +
                           (float)l[4] * xc[b + 8] + (float)l[5] * xc[b + 9] +
                           (float)l[8] * xc[b + 16] + (float)l[9] * xc[b + 17] +
                           (float)l[12] * xc[b + 24] + (float)l[13] * xc[b + 25];
                    ahi += (float)l[2] * xc[b + 0] + (float)l[3] * xc[b + 1] +
                           (float)l[6] * xc[b + 8] + (float)l[7] * xc[b + 9] +
                           (float)l[10] * xc[b + 16] + (float)l[11] * xc[b + 17] +
                           (float)l[14] * xc[b + 24] + (float)l[15] * xc[b + 25];
                }
            }
            out_lo[g] += alo * bf16_to_f32(sp[g]);
            out_hi[g] += ahi * bf16_to_f32(sp[g + 8]);
        }
    }
}

static void eval_gu_tile_scalar(const uint8_t* base, int rt, const float x_f32[][kCpuLaneH],
                                const CpuGroupJob& job, float* act_out) {
    const uint8_t* q_tile = base + (size_t)rt * kGuChunks * 512;
    const uint16_t* s_tile = reinterpret_cast<const uint16_t*>(base + kOffGS) + (size_t)rt * kGuGroups * 16;
    for (int u = 0; u < job.nr; u++) {
        float glo[8], uhi[8];
        tile16_scalar_row(q_tile, s_tile, kCpuLaneH, x_f32[job.rows[u]], glo, uhi);
        const float w = job.w[u];
        float* dst = act_out + (size_t)u * kCpuLaneGrp + rt * 8;
        for (int g = 0; g < 8; g++) {
            float v = silu_f32(glo[g]) * uhi[g] * w;
            if (v > kActClamp) v = kActClamp;
            else if (v < -kActClamp) v = -kActClamp;
            dst[g] = v;
        }
    }
}

static void eval_dn_tiles_scalar(const uint8_t* base, int rt0, int rt1, const float* act_f32,
                                 const CpuGroupJob& job, float* y_slot) {
    const uint8_t* dq = base + kOffDQ;
    const uint16_t* ds = reinterpret_cast<const uint16_t*>(base + kOffDS);
    for (int rt = rt0; rt < rt1; rt++) {
        const uint8_t* q_tile = dq + (size_t)rt * kDnChunks * 512;
        const uint16_t* s_tile = ds + (size_t)rt * 16;
        for (int u = 0; u < job.nr; u++) {
            float olo[8], ohi[8];
            tile16_scalar_row(q_tile, s_tile, kCpuLaneGrp, act_f32 + (size_t)u * kCpuLaneGrp, olo, ohi);
            float* yr = y_slot + (size_t)job.rows[u] * kCpuLaneH + rt * 16;
            for (int g = 0; g < 8; g++) {
                yr[g] += olo[g];
                yr[g + 8] += ohi[g];
            }
        }
    }
}

// ------------------------------------------------------------------ AVX2 + FMA + F16C Kernels
#if defined(__x86_64__) || defined(_M_X64)

__attribute__((target("avx2,fma,f16c")))
static inline float hmax_ps_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ps(m, _mm_shuffle_ps(m, m, 0x55));
    return _mm_cvtss_f32(m);
}

__attribute__((target("avx2,fma,f16c")))
static void bf16_row_to_f32_avx2(const uint16_t* __restrict__ src, float* __restrict__ dst, int K) {
    for (int i = 0; i < K; i += 8) {
        const __m128i b16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const __m256i u32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b16), 16);
        _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(u32));
    }
}

__attribute__((target("avx2,fma,f16c")))
static inline void pack_chunk32_q16_dup_avx2(__m256 a0, __m256 a1, __m256 a2, __m256 a3,
                                             __m256 vinv, int16_t* __restrict__ cd) {
    const __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(a0, vinv));
    const __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(a1, vinv));
    const __m256i q2 = _mm256_cvtps_epi32(_mm256_mul_ps(a2, vinv));
    const __m256i q3 = _mm256_cvtps_epi32(_mm256_mul_ps(a3, vinv));
    const __m256i p01 = _mm256_packs_epi32(q0, q1);
    const __m256i p23 = _mm256_packs_epi32(q2, q3);
    const __m256i lo_blk = _mm256_permute2x128_si256(p01, p23, 0x20);
    const __m256i hi_blk = _mm256_permute2x128_si256(p01, p23, 0x31);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(cd + 0),  _mm256_shuffle_epi32(lo_blk, _MM_SHUFFLE(2, 2, 0, 0)));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(cd + 16), _mm256_shuffle_epi32(lo_blk, _MM_SHUFFLE(3, 3, 1, 1)));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(cd + 32), _mm256_shuffle_epi32(hi_blk, _MM_SHUFFLE(2, 2, 0, 0)));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(cd + 48), _mm256_shuffle_epi32(hi_blk, _MM_SHUFFLE(3, 3, 1, 1)));
}

__attribute__((target("avx2,fma,f16c")))
static void quantize_f32_g128_dup_avx2(const float* __restrict__ src, int K,
                                       int16_t* __restrict__ dst_q, float* __restrict__ dst_sc) {
    const int ng = K >> 7;
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    for (int gi = 0; gi < ng; gi++) {
        const float* gsrc = src + gi * 128;
        __m256 vm0 = _mm256_setzero_ps(), vm1 = _mm256_setzero_ps();
        for (int i = 0; i < 128; i += 16) {
            vm0 = _mm256_max_ps(vm0, _mm256_and_ps(_mm256_loadu_ps(gsrc + i), absmask));
            vm1 = _mm256_max_ps(vm1, _mm256_and_ps(_mm256_loadu_ps(gsrc + i + 8), absmask));
        }
        const float mx = hmax_ps_avx2(_mm256_max_ps(vm0, vm1));
        const float sc = mx > 0.0f ? (mx / 16383.0f) : 0.0f;
        const float inv = mx > 0.0f ? (16383.0f / mx) : 0.0f;
        dst_sc[gi] = sc;
        const __m256 vinv = _mm256_set1_ps(inv);
        for (int c = 0; c < 4; c++) {
            const float* cs = gsrc + c * 32;
            pack_chunk32_q16_dup_avx2(_mm256_loadu_ps(cs + 0), _mm256_loadu_ps(cs + 8),
                                      _mm256_loadu_ps(cs + 16), _mm256_loadu_ps(cs + 24),
                                      vinv, dst_q + (gi * 4 + c) * 64);
        }
    }
}

__attribute__((target("avx2,fma,f16c")))
static void quantize_bf16_g128_dup_avx2(const uint16_t* __restrict__ src, int K,
                                        int16_t* __restrict__ dst_q, float* __restrict__ dst_sc) {
    const int ng = K >> 7;
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    alignas(32) float tmp[128];
    for (int gi = 0; gi < ng; gi++) {
        const uint16_t* gsrc = src + gi * 128;
        __m256 vm0 = _mm256_setzero_ps(), vm1 = _mm256_setzero_ps();
        for (int i = 0; i < 128; i += 16) {
            const __m256 f0 = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(gsrc + i))), 16));
            const __m256 f1 = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(gsrc + i + 8))), 16));
            _mm256_store_ps(tmp + i, f0);
            _mm256_store_ps(tmp + i + 8, f1);
            vm0 = _mm256_max_ps(vm0, _mm256_and_ps(f0, absmask));
            vm1 = _mm256_max_ps(vm1, _mm256_and_ps(f1, absmask));
        }
        const float mx = hmax_ps_avx2(_mm256_max_ps(vm0, vm1));
        const float sc = mx > 0.0f ? (mx / 16383.0f) : 0.0f;
        const float inv = mx > 0.0f ? (16383.0f / mx) : 0.0f;
        dst_sc[gi] = sc;
        const __m256 vinv = _mm256_set1_ps(inv);
        for (int c = 0; c < 4; c++) {
            const float* cs = tmp + c * 32;
            pack_chunk32_q16_dup_avx2(_mm256_load_ps(cs + 0), _mm256_load_ps(cs + 8),
                                      _mm256_load_ps(cs + 16), _mm256_load_ps(cs + 24),
                                      vinv, dst_q + (gi * 4 + c) * 64);
        }
    }
}

__attribute__((target("avx2,fma,f16c")))
static inline __m128i hsum4_epi32_avx2(__m256i a0, __m256i a1, __m256i a2, __m256i a3) {
    __m256i s01 = _mm256_hadd_epi32(a0, a1);
    __m256i s23 = _mm256_hadd_epi32(a2, a3);
    __m256i s = _mm256_hadd_epi32(s01, s23);
    return _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
}

__attribute__((target("avx2,fma,f16c")))
static inline float hsum_ps_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// Zero-shuffle 100% sequential 64B cache-line sweep AVX2 INT8 x INT16 vpmaddwd kernel (Hy4-Flash layout trick):
// 12 YMM registers live (a0..a7 + x0..x3) -> zero register spills, 100% sequential 512B chunk reads!
__attribute__((target("avx2,fma,f16c")))
static void tile16_i16_avx2_rows(const uint8_t* __restrict__ q_tile, const uint16_t* __restrict__ s_tile, int K,
                                 const int16_t* const* __restrict__ xq, const float* const* __restrict__ xsc, int nr,
                                 float out_lo[][8], float out_hi[][8]) {
    const int ng = K >> 7;
    for (int u = 0; u < nr; u++) {
        for (int g = 0; g < 8; g++) {
            out_lo[u][g] = 0.0f;
            out_hi[u][g] = 0.0f;
        }
    }
    for (int gi = 0; gi < ng; gi++) {
        const uint8_t* blk = q_tile + (size_t)gi * 2048;
        if (gi + 1 < ng) {
            const char* nxt = reinterpret_cast<const char*>(blk + 2048);
            _mm_prefetch(nxt + 0, _MM_HINT_T0);
            _mm_prefetch(nxt + 512, _MM_HINT_T0);
            _mm_prefetch(nxt + 1024, _MM_HINT_T0);
            _mm_prefetch(nxt + 1536, _MM_HINT_T0);
        }
        const uint16_t* sp = s_tile + gi * 16;
        float slo[8], shi[8];
        for (int g = 0; g < 8; g++) {
            slo[g] = bf16_to_f32(sp[g]);
            shi[g] = bf16_to_f32(sp[g + 8]);
        }
        for (int u = 0; u < nr; u++) {
            __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
            __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
            __m256i a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256();
            __m256i a6 = _mm256_setzero_si256(), a7 = _mm256_setzero_si256();
            const int16_t* xg = xq[u] + (size_t)gi * 256;
            for (int c = 0; c < 4; c++) {
                const uint8_t* p = blk + (size_t)c * 512;
                const int16_t* xp = xg + (size_t)c * 64;
                const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 0));
                const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 16));
                const __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 32));
                const __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 48));
#define QFN_DO_G_I16(acc, off) do { \
    const uint8_t* gp = p + (off); \
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(gp + 0))), x0)); \
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(gp + 16))), x1)); \
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(gp + 32))), x2)); \
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(gp + 48))), x3)); \
} while (0)
                QFN_DO_G_I16(a0, 0);
                QFN_DO_G_I16(a1, 64);
                QFN_DO_G_I16(a2, 128);
                QFN_DO_G_I16(a3, 192);
                QFN_DO_G_I16(a4, 256);
                QFN_DO_G_I16(a5, 320);
                QFN_DO_G_I16(a6, 384);
                QFN_DO_G_I16(a7, 448);
#undef QFN_DO_G_I16
            }
            const float xs = xsc[u][gi];
            const __m256i accs[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
            for (int g = 0; g < 8; g++) {
                // Lanes: [lo0, hi0, lo1, hi1 | lo2, hi2, lo3, hi3] -> sum hi+lo halves, then add upper 64b -> [lo_tot, hi_tot]
                __m128i s = _mm_add_epi32(_mm256_castsi256_si128(accs[g]), _mm256_extracti128_si256(accs[g], 1));
                s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
                out_lo[u][g] += (float)_mm_cvtsi128_si32(s) * (xs * slo[g]);
                out_hi[u][g] += (float)_mm_extract_epi32(s, 1) * (xs * shi[g]);
            }
        }
    }
}

// Exact FP32 FMA AVX2 path (FLASH_CPU_FP32=1)
__attribute__((target("avx2,fma,f16c")))
static void tile16_f32_avx2_row(const uint8_t* __restrict__ q_tile, const uint16_t* __restrict__ s_tile, int K,
                                const float* __restrict__ x, float out_lo[8], float out_hi[8]) {
    const int ng = K >> 7;
    const __m256i shuf = _mm256_setr_epi8(
        0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15,
        0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15);
    for (int g = 0; g < 8; g++) {
        out_lo[g] = 0.0f;
        out_hi[g] = 0.0f;
    }
    for (int gi = 0; gi < ng; gi++) {
        const uint16_t* sp = s_tile + gi * 16;
        // Pack 4 chunks of FP32 x into permuted order (4 vectors of 8 floats per chunk)
        __m256 xf[4][4];
        for (int c = 0; c < 4; c++) {
            const float* xc = x + (gi * 4 + c) * 32;
            for (int tq = 0; tq < 4; tq++) {
                const int b = tq * 2;
                xf[c][tq] = _mm256_setr_ps(xc[b + 0], xc[b + 1], xc[b + 8], xc[b + 9],
                                           xc[b + 16], xc[b + 17], xc[b + 24], xc[b + 25]);
            }
        }
        const uint8_t* qg = q_tile + (size_t)gi * 4 * 512;
        for (int g = 0; g < 8; g++) {
            __m256 alo = _mm256_setzero_ps();
            __m256 ahi = _mm256_setzero_ps();
            for (int c = 0; c < 4; c++) {
                const uint8_t* p = qg + c * 512 + g * 64;
                for (int h = 0; h < 2; h++) {
                    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + h * 32));
                    const __m256i sh = _mm256_shuffle_epi8(raw, shuf);
                    const __m128i l0 = _mm256_castsi256_si128(sh);
                    const __m128i h0 = _mm256_extracti128_si256(sh, 1);
                    const __m128i lo_b = _mm_unpacklo_epi64(l0, h0);
                    const __m128i hi_b = _mm_unpackhi_epi64(l0, h0);
                    const __m256 wlo0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_b));
                    const __m256 wlo1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_b, 8)));
                    const __m256 whi0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_b));
                    const __m256 whi1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_b, 8)));
                    alo = _mm256_fmadd_ps(wlo0, xf[c][h * 2 + 0], alo);
                    alo = _mm256_fmadd_ps(wlo1, xf[c][h * 2 + 1], alo);
                    ahi = _mm256_fmadd_ps(whi0, xf[c][h * 2 + 0], ahi);
                    ahi = _mm256_fmadd_ps(whi1, xf[c][h * 2 + 1], ahi);
                }
            }
            out_lo[g] += hsum_ps_avx2(alo) * bf16_to_f32(sp[g]);
            out_hi[g] += hsum_ps_avx2(ahi) * bf16_to_f32(sp[g + 8]);
        }
    }
}

__attribute__((target("avx2,fma,f16c")))
static void eval_gu_tile_i16_avx2(const uint8_t* base, int rt,
                                  const int16_t x_q16[][kCpuLaneH * 2], const float x_sc[][kCpuLaneH / 128],
                                  const CpuGroupJob& job, float* act_out) {
    const uint8_t* q_tile = base + (size_t)rt * kGuChunks * 512;
    const uint16_t* s_tile = reinterpret_cast<const uint16_t*>(base + kOffGS) + (size_t)rt * kGuGroups * 16;
    const int16_t* xqp[kCpuLaneMaxRows];
    const float* xsp[kCpuLaneMaxRows];
    for (int u = 0; u < job.nr; u++) {
        const int row = job.rows[u];
        xqp[u] = x_q16[row];
        xsp[u] = x_sc[row];
    }
    float glo[kCpuLaneMaxRows][8], uhi[kCpuLaneMaxRows][8];
    tile16_i16_avx2_rows(q_tile, s_tile, kCpuLaneH, xqp, xsp, job.nr, glo, uhi);
    for (int u = 0; u < job.nr; u++) {
        const float w = job.w[u];
        float* dst = act_out + (size_t)u * kCpuLaneGrp + rt * 8;
        for (int g = 0; g < 8; g++) {
            float v = silu_f32(glo[u][g]) * uhi[u][g] * w;
            if (v > kActClamp) v = kActClamp;
            else if (v < -kActClamp) v = -kActClamp;
            dst[g] = v;
        }
    }
}

__attribute__((target("avx2,fma,f16c")))
static void eval_gu_tile_f32_avx2(const uint8_t* base, int rt, const float x_f32[][kCpuLaneH],
                                  const CpuGroupJob& job, float* act_out) {
    const uint8_t* q_tile = base + (size_t)rt * kGuChunks * 512;
    const uint16_t* s_tile = reinterpret_cast<const uint16_t*>(base + kOffGS) + (size_t)rt * kGuGroups * 16;
    for (int u = 0; u < job.nr; u++) {
        float glo[8], uhi[8];
        tile16_f32_avx2_row(q_tile, s_tile, kCpuLaneH, x_f32[job.rows[u]], glo, uhi);
        const float w = job.w[u];
        float* dst = act_out + (size_t)u * kCpuLaneGrp + rt * 8;
        for (int g = 0; g < 8; g++) {
            float v = silu_f32(glo[g]) * uhi[g] * w;
            if (v > kActClamp) v = kActClamp;
            else if (v < -kActClamp) v = -kActClamp;
            dst[g] = v;
        }
    }
}

__attribute__((target("avx2,fma,f16c")))
static void eval_dn_tiles_i16_avx2(const uint8_t* base, int rt0, int rt1,
                                   const int16_t* act_q16, const float* act_sc,
                                   const CpuGroupJob& job, float* y_slot) {
    const uint8_t* dq = base + kOffDQ;
    const uint16_t* ds = reinterpret_cast<const uint16_t*>(base + kOffDS);
    const int16_t* aqp[kCpuLaneMaxRows];
    const float* asp[kCpuLaneMaxRows];
    float* yp[kCpuLaneMaxRows];
    for (int u = 0; u < job.nr; u++) {
        aqp[u] = act_q16 + (size_t)u * (kCpuLaneGrp * 2);
        asp[u] = act_sc + (size_t)u;
        yp[u] = y_slot + (size_t)job.rows[u] * kCpuLaneH;
    }
    for (int rt = rt0; rt < rt1; rt++) {
        const uint8_t* q_tile = dq + (size_t)rt * kDnChunks * 512;
        const uint16_t* s_tile = ds + (size_t)rt * 16;
        if (rt + 1 < rt1) {
            const char* nxt = reinterpret_cast<const char*>(dq + (size_t)(rt + 1) * kDnChunks * 512);
            _mm_prefetch(nxt + 0, _MM_HINT_T0);
            _mm_prefetch(nxt + 512, _MM_HINT_T0);
            _mm_prefetch(nxt + 1024, _MM_HINT_T0);
            _mm_prefetch(nxt + 1536, _MM_HINT_T0);
        }
        float olo[kCpuLaneMaxRows][8], ohi[kCpuLaneMaxRows][8];
        tile16_i16_avx2_rows(q_tile, s_tile, kCpuLaneGrp, aqp, asp, job.nr, olo, ohi);
        const int col0 = rt * 16;
        for (int u = 0; u < job.nr; u++) {
            float* yr = yp[u] + col0;
            _mm256_storeu_ps(yr, _mm256_add_ps(_mm256_loadu_ps(yr), _mm256_loadu_ps(olo[u])));
            _mm256_storeu_ps(yr + 8, _mm256_add_ps(_mm256_loadu_ps(yr + 8), _mm256_loadu_ps(ohi[u])));
        }
    }
}

__attribute__((target("avx2,fma,f16c")))
static void eval_dn_tiles_f32_avx2(const uint8_t* base, int rt0, int rt1, const float* act_f32,
                                   const CpuGroupJob& job, float* y_slot) {
    const uint8_t* dq = base + kOffDQ;
    const uint16_t* ds = reinterpret_cast<const uint16_t*>(base + kOffDS);
    for (int rt = rt0; rt < rt1; rt++) {
        const uint8_t* q_tile = dq + (size_t)rt * kDnChunks * 512;
        const uint16_t* s_tile = ds + (size_t)rt * 16;
        for (int u = 0; u < job.nr; u++) {
            float olo[8], ohi[8];
            tile16_f32_avx2_row(q_tile, s_tile, kCpuLaneGrp, act_f32 + (size_t)u * kCpuLaneGrp, olo, ohi);
            float* yr = y_slot + (size_t)job.rows[u] * kCpuLaneH + rt * 16;
            _mm256_storeu_ps(yr, _mm256_add_ps(_mm256_loadu_ps(yr), _mm256_loadu_ps(olo)));
            _mm256_storeu_ps(yr + 8, _mm256_add_ps(_mm256_loadu_ps(yr + 8), _mm256_loadu_ps(ohi)));
        }
    }
}

#endif  // __x86_64__

}  // namespace

// ------------------------------------------------------------------ Public API

bool qfn_cpu_has_avx2() {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
#else
    return false;
#endif
}

QfnCpuTopology qfn_cpu_build_core_map_from_topo(const std::vector<CpuTopoEntry>& topo, int ngpu, int req_lane_threads,
                                                int os_reserve, bool allow_ecores, bool allow_smt) {
    QfnCpuTopology m;
    if (topo.empty()) return m;
    m.logical_cpus = (int)topo.size();

    struct PhysCore {
        int primary = -1;
        std::vector<int> siblings;
        int pkg = 0;
        int core = 0;
        int l3_grp = 0;
        bool is_atom = false;
    };

    std::vector<CpuTopoEntry> sorted = topo;
    std::sort(sorted.begin(), sorted.end(), [](const CpuTopoEntry& a, const CpuTopoEntry& b) { return a.cpu < b.cpu; });

    std::map<std::pair<int, int>, size_t> core_idx;
    std::map<int, std::pair<int, int>> cpu_to_phys;
    std::vector<PhysCore> phys;
    std::set<int> pkgs;
    for (const auto& e : sorted) {
        pkgs.insert(e.pkg);
        auto key = std::make_pair(e.pkg, e.core);
        cpu_to_phys[e.cpu] = key;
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

    m.physical_cores = (int)phys.size();
    m.sockets = std::max(1, (int)pkgs.size());
    m.hybrid_intel = hybrid;
    m.p_cores = (int)p_idx.size();
    m.e_cores = (int)e_idx.size();

    std::map<std::pair<int, int>, std::vector<size_t>> dom_map;
    std::vector<std::pair<int, int>> dom_order;
    for (size_t pi : p_idx) {
        auto dk = std::make_pair(phys[pi].pkg, phys[pi].l3_grp);
        if (!dom_map.count(dk)) dom_order.push_back(dk);
        dom_map[dk].push_back(pi);
    }
    std::vector<std::vector<size_t>> groups;
    if (!hybrid && dom_order.size() == 1 && p_idx.size() >= 16) {
        // Flattened virtual L3 topology (ESXi / KVM): stride-8 synthetic CCD striping across memory channels.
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

    const int P = m.physical_cores;
    const int auto_os = (P >= 28) ? 4 : ((P >= 12) ? 2 : 1);
    const int n_os = std::clamp((os_reserve >= 0) ? os_reserve : auto_os, 0, std::max(0, P - 2));

    // 1. OS / HTTP / CUDA driver / background cores (left unpinned; on Intel Hybrid, place on E-cores first -> 0 P-cores lost!)
    int rr = 0;
    size_t e_used_cnt = 0;
    for (int i = 0; i < n_os; i++) {
        if (hybrid && e_used_cnt < e_idx.size()) {
            const size_t ei = e_idx[e_used_cnt++];
            used_phys[ei] = 1;
            m.os_cores.push_back(phys[ei].primary);
        } else {
            const int pi = take_balanced_p(rr);
            if (pi >= 0) m.os_cores.push_back(phys[pi].primary);
        }
    }

    int rem_p = 0;
    for (size_t pi : p_idx) if (!used_phys[pi]) rem_p++;

    // 2. GPU TP rank threads (ngpu threads): strictly on physical P-cores (never E-cores); compact_tp on 6-16C consumer CPUs
    const int ng = std::max(1, ngpu);
    if (rem_p >= ng + 12) {
        for (int r = 0; r < ng; r++) {
            const int pi = take_balanced_p(rr);
            if (pi >= 0) m.gpu_cores.push_back(phys[pi].primary);
        }
    } else {
        m.compact_tp = true;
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
            if (r < (int)p_sibs.size()) m.gpu_cores.push_back(p_sibs[r]);
            else if (!hybrid && !m.os_cores.empty()) m.gpu_cores.push_back(m.os_cores[r % m.os_cores.size()]);
            else if (!p_idx.empty()) m.gpu_cores.push_back(phys[p_idx[r % p_idx.size()]].primary);
            else if (!m.os_cores.empty()) m.gpu_cores.push_back(m.os_cores[r % m.os_cores.size()]);
        }
    }

    // 3. CPU cold-expert lane workers: 1 thread per remaining physical P-core (balanced round-robin across L3/CCD domains)
    std::vector<int> cand_lane;
    for (;;) {
        const int pi = take_balanced_p(rr);
        if (pi < 0) break;
        cand_lane.push_back(phys[pi].primary);
    }
    if (hybrid && allow_ecores) {
        for (size_t ei : e_idx) {
            if (!used_phys[ei]) {
                used_phys[ei] = 1;
                cand_lane.push_back(phys[ei].primary);
            }
        }
    }
    if (allow_smt) {
        std::set<int> taken(m.os_cores.begin(), m.os_cores.end());
        taken.insert(m.gpu_cores.begin(), m.gpu_cores.end());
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

    const int auto_cap = (m.sockets > 1) ? 48 : 32;
    const int n_avail = (int)cand_lane.size();
    const int n_lane = (req_lane_threads > 0) ? std::min(req_lane_threads, n_avail) : std::min(n_avail, auto_cap);
    m.lane_cores.assign(cand_lane.begin(), cand_lane.begin() + std::max(0, n_lane));
    std::sort(m.lane_cores.begin(), m.lane_cores.end());

    // 4. Shared-core spin auto-disable detection (tp_lane_shared -> default_spin_us = 0):
    // True whenever any TP rank thread shares a logical CPU or physical (pkg, core) with any lane worker.
    std::set<int> lane_logical(m.lane_cores.begin(), m.lane_cores.end());
    std::set<std::pair<int, int>> lane_phys_set;
    for (int c : m.lane_cores) {
        auto it = cpu_to_phys.find(c);
        if (it != cpu_to_phys.end()) lane_phys_set.insert(it->second);
    }
    m.tp_lane_shared = false;
    for (int c : m.gpu_cores) {
        if (lane_logical.count(c)) { m.tp_lane_shared = true; break; }
        auto it = cpu_to_phys.find(c);
        if (it != cpu_to_phys.end() && lane_phys_set.count(it->second)) { m.tp_lane_shared = true; break; }
    }
    m.default_spin_us = m.tp_lane_shared ? 0 : 3000;
    return m;
}

QfnCpuTopology qfn_cpu_discover_topology(int ngpu, int requested_threads, int os_reserve) {
    std::vector<int> all;
#if defined(__linux__)
    cpu_set_t avail;
    CPU_ZERO(&avail);
    if (sched_getaffinity(0, sizeof(avail), &avail) == 0) {
        for (int c = 0; c < CPU_SETSIZE; c++) {
            if (CPU_ISSET(c, &avail)) all.push_back(c);
        }
    }
#endif
    if (all.empty()) {
        int np = (int)std::thread::hardware_concurrency();
        if (np <= 0) np = 1;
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

    const bool allow_ecores = std::getenv("FLASH_CPU_ECORES") && std::atoi(std::getenv("FLASH_CPU_ECORES")) != 0;
    const bool allow_smt = std::getenv("FLASH_CPU_SMT") && std::atoi(std::getenv("FLASH_CPU_SMT")) != 0;
    if (os_reserve < 0) {
        if (const char* v = std::getenv("FLASH_OS_CPUS"); v && *v) os_reserve = std::atoi(v);
        else if (const char* v2 = std::getenv("FLASH_OS_CORES"); v2 && *v2) os_reserve = std::atoi(v2);
    }
    return qfn_cpu_build_core_map_from_topo(topo, ngpu, requested_threads, os_reserve, allow_ecores, allow_smt);
}

void qfn_cpu_pin_current_to(int cpu_id) {
    pin_current_thread(cpu_id);
}

void qfn_cpu_pin_current_mask(const std::vector<int>& cpus) {
    pin_tid_mask(0, cpus);
}

void qfn_cpu_eval_group_test(const uint8_t* group_base, const uint16_t* x_bf16, int m,
                             const uint8_t* rows, const float* weights, int nr,
                             float* y_out, int mode) {
    if (nr <= 0 || m <= 0 || m > kCpuLaneMaxRows || nr > kCpuLaneMaxRows) return;
    CpuGroupJob job{};
    job.base = group_base;
    job.nr = nr;
    for (int u = 0; u < nr; u++) {
        job.rows[u] = rows[u];
        job.w[u] = weights[u];
    }
    alignas(64) float x_f32[kCpuLaneMaxRows][kCpuLaneH];
    alignas(64) int16_t x_q16[kCpuLaneMaxRows][kCpuLaneH * 2];
    alignas(64) float x_sc[kCpuLaneMaxRows][kCpuLaneH / 128];
    std::vector<float> act_f32((size_t)nr * kCpuLaneGrp, 0.0f);
    std::vector<int16_t> act_q16((size_t)nr * (kCpuLaneGrp * 2), 0);
    std::vector<float> act_sc((size_t)nr, 0.0f);
    std::memset(y_out, 0, (size_t)m * kCpuLaneH * sizeof(float));

    const bool avx2 = qfn_cpu_has_avx2();
#if defined(__x86_64__) || defined(_M_X64)
    if (mode == 0 && avx2) {
        for (int r = 0; r < m; r++) {
            quantize_bf16_g128_dup_avx2(x_bf16 + (size_t)r * kCpuLaneH, kCpuLaneH, x_q16[r], x_sc[r]);
        }
        for (int rt = 0; rt < kGuTiles; rt++)
            eval_gu_tile_i16_avx2(group_base, rt, x_q16, x_sc, job, act_f32.data());
        for (int u = 0; u < nr; u++)
            quantize_f32_g128_dup_avx2(act_f32.data() + (size_t)u * kCpuLaneGrp, kCpuLaneGrp,
                                       act_q16.data() + (size_t)u * (kCpuLaneGrp * 2), &act_sc[u]);
        eval_dn_tiles_i16_avx2(group_base, 0, kDnTiles, act_q16.data(), act_sc.data(), job, y_out);
        return;
    }
    if (mode == 1 && avx2) {
        for (int r = 0; r < m; r++) {
            bf16_row_to_f32_avx2(x_bf16 + (size_t)r * kCpuLaneH, x_f32[r], kCpuLaneH);
        }
        for (int rt = 0; rt < kGuTiles; rt++)
            eval_gu_tile_f32_avx2(group_base, rt, x_f32, job, act_f32.data());
        eval_dn_tiles_f32_avx2(group_base, 0, kDnTiles, act_f32.data(), job, y_out);
        return;
    }
#else
    (void)avx2;
#endif
    for (int r = 0; r < m; r++) {
        bf16_row_to_f32(x_bf16 + (size_t)r * kCpuLaneH, x_f32[r], kCpuLaneH);
    }
    for (int rt = 0; rt < kGuTiles; rt++)
        eval_gu_tile_scalar(group_base, rt, x_f32, job, act_f32.data());
    eval_dn_tiles_scalar(group_base, 0, kDnTiles, act_f32.data(), job, y_out);
}

// ------------------------------------------------------------------ QfnCpuLane Implementation

QfnCpuLane::QfnCpuLane(QfnCpuMailbox* mb_host, QfnCpuMailbox* mb_dev, FreeFn free_fn, const QfnCpuConfig& cfg)
    : mb_host_(mb_host), mb_dev_(mb_dev), free_fn_(free_fn), cfg_(cfg) {
    std::memset(mb_host_, 0, sizeof(QfnCpuMailbox));
    const bool hw_avx2 = qfn_cpu_has_avx2();
    use_avx2_ = (cfg_.isa_mode == 2) ? false : hw_avx2;
    topo_ = qfn_cpu_discover_topology(cfg_.ngpu, cfg_.threads, cfg_.os_cpus);
    nthreads_ = std::max(1, (int)topo_.lane_cores.size());
    eff_spin_us_ = (cfg_.spin_us >= 0) ? cfg_.spin_us : topo_.default_spin_us;
    yield_mode_ = topo_.tp_lane_shared || (eff_spin_us_ <= 0);

    act_f32_.resize((size_t)kCpuLaneMaxJobsTot * kCpuLaneMaxRows * kCpuLaneGrp);
    act_q16_.resize((size_t)kCpuLaneMaxJobsTot * kCpuLaneMaxRows * (kCpuLaneGrp * 2));
    act_sc_.resize((size_t)kCpuLaneMaxJobsTot * kCpuLaneMaxRows);
    worker_done_ = std::make_unique<WorkerDone[]>((size_t)nthreads_);

    // Note: OS / CUDA driver / Python / HTTP / watchdog / background threads stay unpinned (never forced via
    // /proc/self/task/) so Linux naturally schedules them on the free reserved os_cores, matching Hy4 & Mistral5.
    fprintf(stderr,
            "[flash] CPU cold-expert lane: ON (%d %s workers on %d phys (%d P, %d E%s), %d L3 domain%s, %d socket%s; "
            "pct=%d%% single / %d%% batch, min_cold=%d, max_single=%d, btouch=%d, math=%s, spin=%d us%s, 0 GB extra RAM)\n",
            nthreads_, use_avx2_ ? "AVX2" : "scalar", topo_.physical_cores, topo_.p_cores, topo_.e_cores,
            topo_.hybrid_intel ? " hybrid" : "", topo_.l3_domains, topo_.l3_domains == 1 ? "" : "s",
            topo_.sockets, topo_.sockets == 1 ? "" : "s",
            cfg_.pct_single, cfg_.pct_batch, cfg_.min_cold, cfg_.max_single, cfg_.bar_touch ? 1 : 0,
            cfg_.fp32_math ? "FP32" : (use_avx2_ ? "INT16-vpmaddwd" : "FP32-scalar"),
            eff_spin_us_, topo_.tp_lane_shared ? " (tp_lane_shared)" : "");
    fprintf(stderr,
            "[flash] CPU topology: os=[%s] (unpinned) | tp=[%s]%s | lane=[%s] (%s; FLASH_CPU_PIN=0: unpinned)\n",
            fmt_core_list(topo_.os_cores).c_str(),
            fmt_core_list(topo_.gpu_cores).c_str(), topo_.compact_tp ? " (compact)" : "",
            fmt_core_list(topo_.lane_cores).c_str(),
            cfg_.pin_threads ? "1:1 pinned" : "unpinned");

    // Spawn worker threads: tid 0 is the doorbell leader, tids 1..nthreads_-1 are phase helpers
    workers_.reserve((size_t)nthreads_);
    workers_.emplace_back(&QfnCpuLane::leader_loop, this);
    for (int t = 1; t < nthreads_; t++) {
        workers_.emplace_back(&QfnCpuLane::worker_loop, this, t);
    }
}

QfnCpuLane::~QfnCpuLane() {
    stop_.store(true, std::memory_order_seq_cst);
    phase_gen_.fetch_add(1, std::memory_order_seq_cst);
    phase_gen_.notify_all();
    for (auto& th : workers_) {
        if (th.joinable()) th.join();
    }
    if (cfg_.log_stats) print_stats();
    if (free_fn_ && mb_host_) {
        free_fn_(mb_host_);
        mb_host_ = nullptr;
        mb_dev_ = nullptr;
    }
}

void QfnCpuLane::print_stats() const {
    const uint64_t seen = stats_.layers_seen.load(std::memory_order_relaxed);
    const uint64_t off = stats_.layers_offloaded.load(std::memory_order_relaxed);
    const uint64_t jobs = stats_.jobs_offloaded.load(std::memory_order_relaxed);
    const uint64_t ns = stats_.compute_ns.load(std::memory_order_relaxed);
    fprintf(stderr,
            "[flash] CPU lane stats: %llu layers seen, %llu offloaded (%.1f%%), %llu cold groups (%.1f/offloaded layer), "
            "avg %.1f us/offloaded layer (%.1f us/group, ~%.1f GB/s)\n",
            (unsigned long long)seen, (unsigned long long)off,
            seen ? 100.0 * (double)off / (double)seen : 0.0,
            (unsigned long long)jobs, off ? (double)jobs / (double)off : 0.0,
            off ? (double)ns / 1e3 / (double)off : 0.0,
            jobs ? (double)ns / 1e3 / (double)jobs : 0.0,
            ns ? (double)jobs * 998400.0 / (double)ns : 0.0);
}

void QfnCpuLane::run_phase1(int tid) {
    const int tot = cur_njobs_;
    const int ntiles = tot * kGuTiles;
    // Contiguous range of (job, tile) per thread: sequential 655 KB weight streams for full hardware prefetcher + TLB locality
    const int idx0 = (tid * ntiles) / nthreads_;
    const int idx1 = ((tid + 1) * ntiles) / nthreads_;
    for (int idx = idx0; idx < idx1; idx++) {
        const int j = idx / kGuTiles;
        const int rt = idx % kGuTiles;
        const CpuGroupJob& job = *flat_jobs_[j];
        float* act_dst = act_f32_.data() + (size_t)j * kCpuLaneMaxRows * kCpuLaneGrp;
#if defined(__x86_64__) || defined(_M_X64)
        if (use_avx2_) {
            if (cfg_.fp32_math) eval_gu_tile_f32_avx2(job.base, rt, x_f32_, job, act_dst);
            else eval_gu_tile_i16_avx2(job.base, rt, x_q16_, x_sc_, job, act_dst);
            continue;
        }
#endif
        eval_gu_tile_scalar(job.base, rt, x_f32_, job, act_dst);
    }
}

void QfnCpuLane::run_phase2(int tid) {
    const int tot = cur_njobs_;
    const int m = cur_m_;
    const int rt0 = (tid * kDnTiles) / nthreads_;
    const int rt1 = ((tid + 1) * kDnTiles) / nthreads_;
    if (rt0 >= rt1) return;

    float* y_slot = cur_slot_->y;
    // Zero only this thread's disjoint 64B-aligned output columns [rt0*16 .. rt1*16)
    const size_t nfloats = (size_t)(rt1 - rt0) * 16;
    for (int r = 0; r < m; r++) {
        std::memset(y_slot + (size_t)r * kCpuLaneH + rt0 * 16, 0, nfloats * sizeof(float));
    }
    // Loop over jobs in fixed deterministic order 0..tot-1: sequential weight reads + L1-hot output slice
    for (int j = 0; j < tot; j++) {
        const CpuGroupJob& job = *flat_jobs_[j];
#if defined(__x86_64__) || defined(_M_X64)
        if (use_avx2_) {
            if (cfg_.fp32_math) {
                const float* act_src = act_f32_.data() + (size_t)j * kCpuLaneMaxRows * kCpuLaneGrp;
                eval_dn_tiles_f32_avx2(job.base, rt0, rt1, act_src, job, y_slot);
            } else {
                const int16_t* aq = act_q16_.data() + (size_t)j * kCpuLaneMaxRows * (kCpuLaneGrp * 2);
                const float* as = act_sc_.data() + (size_t)j * kCpuLaneMaxRows;
                eval_dn_tiles_i16_avx2(job.base, rt0, rt1, aq, as, job, y_slot);
            }
            continue;
        }
#endif
        const float* act_src = act_f32_.data() + (size_t)j * kCpuLaneMaxRows * kCpuLaneGrp;
        eval_dn_tiles_scalar(job.base, rt0, rt1, act_src, job, y_slot);
    }
}

void QfnCpuLane::bar_touch_phase2(int tid, uint64_t seen) {
    const int tot = cur_njobs_;
    const int rt0 = (tid * kDnTiles) / nthreads_;
    const int rt1 = ((tid + 1) * kDnTiles) / nthreads_;
    if (rt0 >= rt1 || tot <= 0) return;
    // Warm this worker's own disjoint Phase-2 down_proj tiles into private L2 while waiting for Phase 2 dispatch.
    // Zero extra DRAM bytes (exact tiles consumed moments later) and aborts immediately when phase_gen_ advances.
    for (int j = 0; j < tot; j++) {
        const uint8_t* base = flat_jobs_[j]->base;
        const char* dq = reinterpret_cast<const char*>(base + kOffDQ);
        const char* ds = reinterpret_cast<const char*>(base + kOffDS);
        for (int rt = rt0; rt < rt1; rt++) {
            if (phase_gen_.load(std::memory_order_acquire) != seen || stop_.load(std::memory_order_acquire)) return;
            const char* qt = dq + (size_t)rt * kDnChunks * 512;
            __builtin_prefetch(ds + (size_t)rt * 32, 0, 3);
            for (size_t off = 0; off < (size_t)kDnChunks * 512; off += 128) {
                __builtin_prefetch(qt + off, 0, 3);
            }
        }
    }
}

void QfnCpuLane::pin_gpu_rank(int rank) const {
    if (!cfg_.pin_threads) return;
    if (rank >= 0 && rank < (int)topo_.gpu_cores.size()) {
        pin_current_thread(topo_.gpu_cores[rank]);
    } else if (!topo_.os_cores.empty()) {
        pin_tid_mask(0, topo_.os_cores);
    }
}

void QfnCpuLane::worker_loop(int tid) {
    if (cfg_.pin_threads && tid < (int)topo_.lane_cores.size()) pin_current_thread(topo_.lane_cores[tid]);
    const int spin_us = eff_spin_us_;
    uint64_t seen = 0;

    while (!stop_.load(std::memory_order_acquire)) {
        uint64_t g = phase_gen_.load(std::memory_order_acquire);
        if (g == seen) {
            if (spin_us > 0) {
                const auto t0 = std::chrono::steady_clock::now();
                for (uint32_t spins = 1; (g = phase_gen_.load(std::memory_order_acquire)) == seen; spins++) {
                    cpu_pause();
                    if ((spins & 255u) == 0 &&
                        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count() >= spin_us)
                        break;
                }
            }
            while ((g = phase_gen_.load(std::memory_order_acquire)) == seen && !stop_.load(std::memory_order_acquire)) {
                phase_sleepers_.fetch_add(1, std::memory_order_seq_cst);
                phase_gen_.wait(seen, std::memory_order_seq_cst);
                phase_sleepers_.fetch_sub(1, std::memory_order_seq_cst);
            }
        }
        seen = g;
        if (stop_.load(std::memory_order_acquire)) break;

        const int kind = phase_kind_.load(std::memory_order_relaxed);
        if (kind == 1) {
            run_phase1(tid);
        } else if (kind == 2) {
            run_phase2(tid);
        }
        worker_done_[tid].gen.store(g, std::memory_order_release);
        if (cfg_.bar_touch && kind == 1) {
            bar_touch_phase2(tid, seen);
        }
    }
}

void QfnCpuLane::leader_loop() {
    if (cfg_.pin_threads && !topo_.lane_cores.empty()) pin_current_thread(topo_.lane_cores[0]);
    const int ng = cfg_.ngpu;
    const int spin_us = eff_spin_us_;
    const bool ymode = yield_mode_;
    uint64_t last_done[kCpuLaneSlots] = {};
    auto last_work = std::chrono::steady_clock::now();
    uint32_t spins = 0;

    auto dispatch_phase = [&](int kind) {
        if (nthreads_ == 1) {
            if (kind == 1) run_phase1(0);
            else run_phase2(0);
            return;
        }
        const uint64_t next_gen = phase_gen_.load(std::memory_order_relaxed) + 1;
        phase_kind_.store(kind, std::memory_order_relaxed);
        phase_gen_.store(next_gen, std::memory_order_seq_cst);
        if (phase_sleepers_.load(std::memory_order_seq_cst) > 0) phase_gen_.notify_all();
        if (kind == 1) run_phase1(0);
        else run_phase2(0);
        for (int t = 1; t < nthreads_; t++) {
            uint32_t bsp = 0;
            while (worker_done_[t].gen.load(std::memory_order_acquire) < next_gen) {
                if (stop_.load(std::memory_order_acquire)) return;
                if (ymode && (++bsp & 63u) == 0) {
#if defined(__linux__)
                    sched_yield();
#else
                    std::this_thread::yield();
#endif
                } else {
                    cpu_pause();
                }
            }
        }
    };

    while (!stop_.load(std::memory_order_acquire)) {
        bool did_any = false;
        for (int p = 0; p < kCpuLaneSlots; p++) {
            QfnCpuSlot& sl = mb_host_->slots[p];
            // Atomic acquire read of rank 0's combined (seq << 16) | n_cpu word
            const uint64_t w0 = __atomic_load_n(&sl.rank_word[0], __ATOMIC_ACQUIRE);
            const uint64_t s = w0 >> 16;
            if (s <= last_done[p]) continue;

            // Check that all ng ranks have published the exact same seq s
            bool ready = true;
            int rank_n[kCpuLaneMaxRanks];
            rank_n[0] = (int)(w0 & 0xFFFFu);
            int tot = rank_n[0];
            for (int r = 1; r < ng; r++) {
                const uint64_t wr = __atomic_load_n(&sl.rank_word[r], __ATOMIC_ACQUIRE);
                if ((wr >> 16) != s) {
                    ready = false;
                    break;
                }
                rank_n[r] = (int)(wr & 0xFFFFu);
                tot += rank_n[r];
            }
            if (!ready) continue;

            did_any = true;
            stats_.layers_seen.fetch_add(1, std::memory_order_relaxed);

            if (tot == 0) {
                // Warm layer: zero cold groups offloaded; GPUs do not wait on done_seq, do not touch payload
                last_done[p] = s;
                last_work = std::chrono::steady_clock::now();
                continue;
            }

            // Active cold offload: all ng GPUs are guaranteed waiting on done_seq >= s, so slot payload is immutable
            const auto t0 = std::chrono::steady_clock::now();
            const int m = std::max(1, std::min(kCpuLaneMaxRows, (int)sl.m));
            int nj = 0;
            for (int r = 0; r < ng; r++) {
                const int nrk = std::min(rank_n[r], kCpuLaneMaxJobsRank);
                for (int j = 0; j < nrk && nj < kCpuLaneMaxJobsTot; j++) {
                    flat_jobs_[nj++] = &sl.rank[r].jobs[j];
                }
            }

            // Prepare input rows (direct AVX2 BF16 -> INT16-dup when using vpmaddwd; skip x_f32_ unless FP32/verify)
            const bool need_q16 = use_avx2_ && !cfg_.fp32_math;
#if defined(__x86_64__) || defined(_M_X64)
            if (need_q16) {
                for (int r = 0; r < m; r++) {
                    if (__builtin_expect(cfg_.cpu_verify, 0)) {
                        bf16_row_to_f32_avx2(sl.x + (size_t)r * kCpuLaneH, x_f32_[r], kCpuLaneH);
                        quantize_f32_g128_dup_avx2(x_f32_[r], kCpuLaneH, x_q16_[r], x_sc_[r]);
                    } else {
                        quantize_bf16_g128_dup_avx2(sl.x + (size_t)r * kCpuLaneH, kCpuLaneH, x_q16_[r], x_sc_[r]);
                    }
                }
            } else if (use_avx2_) {
                for (int r = 0; r < m; r++) bf16_row_to_f32_avx2(sl.x + (size_t)r * kCpuLaneH, x_f32_[r], kCpuLaneH);
            } else
#endif
            {
                for (int r = 0; r < m; r++) {
                    bf16_row_to_f32(sl.x + (size_t)r * kCpuLaneH, x_f32_[r], kCpuLaneH);
                    if (need_q16) quantize_f32_g128_dup(x_f32_[r], kCpuLaneH, x_q16_[r], x_sc_[r]);
                }
            }

            cur_slot_ = &sl;
            cur_m_ = m;
            cur_njobs_ = nj;

            // Phase 1: gate_up + SiLU*up*weight -> act_f32_
            dispatch_phase(1);

            // Quantize intermediate 128-wide activations for Phase 2 INT16 down projection
            if (need_q16) {
                for (int j = 0; j < nj; j++) {
                    const int nr = flat_jobs_[j]->nr;
                    const float* af = act_f32_.data() + (size_t)j * kCpuLaneMaxRows * kCpuLaneGrp;
                    int16_t* aq = act_q16_.data() + (size_t)j * kCpuLaneMaxRows * (kCpuLaneGrp * 2);
                    float* as = act_sc_.data() + (size_t)j * kCpuLaneMaxRows;
                    for (int u = 0; u < nr; u++) {
#if defined(__x86_64__) || defined(_M_X64)
                        quantize_f32_g128_dup_avx2(af + (size_t)u * kCpuLaneGrp, kCpuLaneGrp,
                                                   aq + (size_t)u * (kCpuLaneGrp * 2), &as[u]);
#else
                        quantize_f32_g128_dup(af + (size_t)u * kCpuLaneGrp, kCpuLaneGrp,
                                              aq + (size_t)u * (kCpuLaneGrp * 2), &as[u]);
#endif
                    }
                }
            }

            // Phase 2: down projection directly into sl.y[0..m*H-1]
            dispatch_phase(2);

            // Opt-in runtime parity check (FLASH_CPU_VERIFY=1; 0 cost in production)
            if (__builtin_expect(cfg_.cpu_verify, 0)) {
                std::vector<float> yref((size_t)m * kCpuLaneH, 0.0f);
                std::vector<float> af((size_t)kCpuLaneMaxRows * kCpuLaneGrp, 0.0f);
                for (int j = 0; j < nj; j++) {
                    const CpuGroupJob& jb = *flat_jobs_[j];
                    for (int rt = 0; rt < kGuTiles; rt++) eval_gu_tile_scalar(jb.base, rt, x_f32_, jb, af.data());
                    eval_dn_tiles_scalar(jb.base, 0, kDnTiles, af.data(), jb, yref.data());
                }
                double d2 = 0.0, r2 = 0.0;
                for (size_t i = 0; i < (size_t)m * kCpuLaneH; i++) {
                    const double d = (double)sl.y[i] - (double)yref[i];
                    d2 += d * d;
                    r2 += (double)yref[i] * (double)yref[i];
                }
                const double rel = r2 > 1e-12 ? std::sqrt(d2 / r2) : std::sqrt(d2);
                if (rel > 1e-2) {
                    fprintf(stderr, "[flash] CPU_VERIFY ALERT seq=%llu m=%d nj=%d rel_l2=%.6f\n",
                            (unsigned long long)s, m, nj, rel);
                }
            }

            // Release store of done_seq so GPU k_cpu_lane_add sees all writes to sl.y
            __atomic_store_n(&sl.done_seq, s, __ATOMIC_RELEASE);
            last_done[p] = s;

            const auto t1 = std::chrono::steady_clock::now();
            const uint64_t dt_ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
            stats_.layers_offloaded.fetch_add(1, std::memory_order_relaxed);
            stats_.jobs_offloaded.fetch_add((uint64_t)nj, std::memory_order_relaxed);
            stats_.compute_ns.fetch_add(dt_ns, std::memory_order_relaxed);
            last_work = t1;
        }

        if (!did_any) {
            if (spin_us > 0) {
                if ((++spins & 255u) != 0) {
                    cpu_pause();
                    continue;
                }
                const auto now = std::chrono::steady_clock::now();
                if (std::chrono::duration_cast<std::chrono::microseconds>(now - last_work).count() < spin_us) {
                    cpu_pause();
                    continue;
                }
            } else if (++spins <= 32u) {
#if defined(__linux__)
                sched_yield();
#else
                std::this_thread::yield();
#endif
                continue;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        } else {
            spins = 0;
        }
    }
}

}  // namespace flash
