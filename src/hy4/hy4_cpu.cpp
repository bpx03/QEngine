// [hy4-w4b] Hybrid AVX2 CPU Cold-Expert MoE Lane for Hy4-flash TP.
#include "hy4_cpu.h"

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

namespace hy4 {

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
// Eliminates the ~3e-5 subnormal/rounding delta between GPU FP16 MMA and CPU FP32!
inline void round_f32_to_f16_inplace(float* p, int n) {
#if defined(__F16C__) && defined(__AVX2__)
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
#else
    (void)p;
    (void)n;
#endif
}

// Permute K floats (multiple of 32) into the 8-float order matching Q8 lane unpacking,
// with IEEE binary16 activation rounding to match GPU hy4_load_x2_f16 bit-for-bit.
inline void permute_x_bf16_f32(const uint16_t* src_bf16, int K, float* dst) {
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
    round_f32_to_f16_inplace(dst, K);
}

inline void permute_x_f32(const float* src, int K, float* dst) {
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
    round_f32_to_f16_inplace(dst, K);
}

// Quantize a single 128-element group (src[0..127]) to int16 [-32767..32767] and pack into the
// duplicated vpmaddwd layout: for c4 in 0..3, t in 0..3, emit 16 int16:
//   [x0,x1,x2,x3, x0,x1,x2,x3,  x4,x5,x6,x7, x4,x5,x6,x7]
// Matches _mm256_cvtepi8_epi16(raw_16B) directly with ZERO shuffles!
inline void quantize_pack_group128_f32(const float* src, int16_t* dst_i16, float* dst_sc) {
    float amax = 0.f;
    for (int i = 0; i < 128; i++) {
        const float a = std::abs(src[i]);
        if (a > amax) amax = a;
    }
    const float inv = (amax > 0.f) ? (32767.0f / amax) : 0.f;
    *dst_sc = (amax > 0.f) ? (amax / 32767.0f) : 0.f;
    int16_t q[128];
    for (int i = 0; i < 128; i++) q[i] = (int16_t)std::lrintf(src[i] * inv);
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

inline void quantize_pack_bf16(const uint16_t* src_bf16, int K, int16_t* dst_i16, float* dst_sc) {
    const int groups = K >> 7;
    float tmp[128];
    for (int gi = 0; gi < groups; gi++) {
        const uint16_t* s = src_bf16 + (size_t)gi * 128;
        for (int i = 0; i < 128; i++) tmp[i] = bf16_to_f32(s[i]);
        quantize_pack_group128_f32(tmp, dst_i16 + (size_t)gi * 256, dst_sc + gi);
    }
}

#if defined(__AVX2__) && defined(__FMA__)
inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    lo = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, lo);
    lo = _mm_add_ss(lo, shuf);
    return _mm_cvtss_f32(lo);
}

// 100% sequential 64B cache-line sweep INT16 vpmaddwd kernel (8 YMM accumulators, 0 shuffles, 0 spills).
// Each 2KB scale group streams sequentially from DRAM on k=0 and stays 100% resident in L1D for k=1..cnt-1.
inline void q8_tile16_i16_avx2(const uint8_t* __restrict__ q_tile, const uint16_t* __restrict__ s_tile,
                               int groups, const int16_t* const* __restrict__ x16_ptrs,
                               const float* const* __restrict__ xsc_ptrs, int cnt,
                               float out_lo[CPU_MAXR][8], float out_hi[CPU_MAXR][8]) {
    for (int k = 0; k < cnt; k++)
        for (int g = 0; g < 8; g++) out_lo[k][g] = out_hi[k][g] = 0.f;

    for (int gi = 0; gi < groups; gi++) {
        const uint8_t* blk = q_tile + (size_t)(gi * 4) * 512;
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
inline void q8_tile16_f32_avx2(const uint8_t* __restrict__ q_tile, const uint16_t* __restrict__ s_tile,
                               int groups, const float* const* __restrict__ xp_ptrs, int cnt,
                               float out_lo[CPU_MAXR][8], float out_hi[CPU_MAXR][8]) {
    for (int k = 0; k < cnt; k++)
        for (int g = 0; g < 8; g++) out_lo[k][g] = out_hi[k][g] = 0.f;

    for (int gi = 0; gi < groups; gi++) {
        const uint8_t* blk = q_tile + (size_t)(gi * 4) * 512;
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

// ---------------------------------------------------------------- CPU core pinning

CpuCoreMap build_cpu_core_map(int ngpu, int req_lane_threads, int os_reserve) {
    CpuCoreMap m;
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

    // Spread OS & TP cores evenly across 8-core CCD groups so the CPU lane gets balanced
    // cores on EVERY CCD (avoids saturating one EPYC CCD link while another is under-subscribed).
    const int ntot = (int)all.size();
    const int n_os = std::clamp(os_reserve, 0, std::max(0, ntot - ngpu - 1));
    const int grp_sz = (ntot >= 16) ? 8 : (ntot >= 8 ? ntot / 2 : ntot);
    const int ngroups = std::max(1, (ntot + grp_sz - 1) / grp_sz);

    std::vector<int> g_pos(ngroups, 0);
    std::vector<uint8_t> used(ntot, 0);
    auto take_balanced = [&](int& rr) -> int {
        for (int tries = 0; tries < ngroups; tries++) {
            const int g = (rr++) % ngroups;
            const int start = g * grp_sz;
            const int end = std::min(ntot, start + grp_sz);
            while (start + g_pos[g] < end && used[start + g_pos[g]]) g_pos[g]++;
            if (start + g_pos[g] < end) {
                const int idx = start + g_pos[g]++;
                used[idx] = 1;
                return all[idx];
            }
        }
        for (int i = 0; i < ntot; i++) {
            if (!used[i]) { used[i] = 1; return all[i]; }
        }
        return -1;
    };

    int rr = 0;
    for (int i = 0; i < n_os; i++) {
        const int c = take_balanced(rr);
        if (c >= 0) m.os_cpus.push_back(c);
    }
    for (int r = 0; r < ngpu; r++) {
        const int c = take_balanced(rr);
        if (c >= 0) m.tp_cpus.push_back(c);
    }
    // Remaining CPUs go to the CPU lane (also taken balanced across CCDs if req_lane_threads < rem)
    int rem = 0;
    for (int i = 0; i < ntot; i++) if (!used[i]) rem++;
    const int n_lane = (req_lane_threads > 0) ? std::min(req_lane_threads, rem) : rem;
    for (int w = 0; w < n_lane; w++) {
        const int c = take_balanced(rr);
        if (c >= 0) m.lane_cpus.push_back(c);
    }
    std::sort(m.lane_cpus.begin(), m.lane_cpus.end());
    return m;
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

void Hy4CpuLane::init(const std::vector<int>& lane_cpus, int ngpu, int max_inter_r) {
    destroy();
    nthreads_ = (int)lane_cpus.size();
    if (nthreads_ <= 0) return;
    cpus_ = lane_cpus;
    max_ngpu_ = std::max(1, ngpu);
    max_inter_r_ = std::max(128, max_inter_r);
    if (const char* s = getenv("HY4_CPU_SPIN_US"); s && *s) spin_us_ = std::max(0, atoi(s));
    if (const char* s = getenv("HY4_CPU_INT16"); s && *s) use_fp32_ = (atoi(s) == 0);
    if (const char* s = getenv("HY4_CPU_FP32"); s && *s) use_fp32_ = (atoi(s) != 0);

    x_perm_.assign((size_t)CPU_MAXR * CPU_ELAT, 0.f);
    x_i16_.assign((size_t)CPU_MAXR * (CPU_ELAT >> 5) * 64, 0);
    x_sc_.assign((size_t)CPU_MAXR * (CPU_ELAT >> 7), 0.f);

    const size_t max_slices = std::max((size_t)nthreads_, (size_t)CPU_MAXR * CPU_TOPK * (size_t)max_ngpu_);
    act_perm_.assign(max_slices * CPU_MAXR * (size_t)max_inter_r_, 0.f);
    act_i16_.assign(max_slices * CPU_MAXR * (size_t)(max_inter_r_ >> 5) * 64, 0);
    act_sc_.assign(max_slices * CPU_MAXR * (size_t)(max_inter_r_ >> 7), 0.f);
    slice_out_.assign(max_slices * CPU_MAXR * CPU_ELAT, 0.f);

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

    // Keep activations in thread-private stack/L1 buffer (max inter_r <= 2048 -> tiny!)
    const size_t act_slot = (size_t)tid * (size_t)CPU_MAXR;
    float* a_f32_base = act_perm_.data() + act_slot * (size_t)max_inter_r_;
    int16_t* a_i16_base = act_i16_.data() + act_slot * (size_t)(max_inter_r_ >> 5) * 64;
    float* a_sc_base = act_sc_.data() + act_slot * (size_t)(max_inter_r_ >> 7);

    const int n_groups_dn = sv.ng;
    for (int gi = 0; gi < n_groups_dn; gi++) {
        float raw_act[CPU_MAXR][128];
        const int r0 = gi * 16;
        for (int r = r0; r < r0 + 16; r++) {
            const uint8_t* qt = reinterpret_cast<const uint8_t*>(slab) + (size_t)r * GU_TILE_Q;
            const uint16_t* st = reinterpret_cast<const uint16_t*>(slab + sv.gu_s_off) + (size_t)r * GU_TILE_S;
            float gv[CPU_MAXR][8], uv[CPU_MAXR][8];
#if defined(__AVX2__) && defined(__FMA__)
            if (job_.fp32) q8_tile16_f32_avx2(qt, st, GROUPS_GU, xp_f32, ce.cnt, gv, uv);
            else q8_tile16_i16_avx2(qt, st, GROUPS_GU, xp_i16, xp_sc, ce.cnt, gv, uv);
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
        if (job_.fp32) {
            for (int k = 0; k < ce.cnt; k++)
                permute_x_f32(raw_act[k], 128, a_f32_base + (size_t)k * (size_t)sv.inter_r + (size_t)gi * 128);
        } else {
            for (int k = 0; k < ce.cnt; k++)
                quantize_pack_group128_f32(
                    raw_act[k],
                    a_i16_base + (size_t)k * (size_t)(sv.inter_r >> 5) * 64 + (size_t)gi * 256,
                    a_sc_base + (size_t)k * (size_t)sv.ng + gi);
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
#if defined(__AVX2__) && defined(__FMA__)
        if (job_.fp32) q8_tile16_f32_avx2(qt, st, n_groups_dn, ap_f32, ce.cnt, lo, hi);
        else q8_tile16_i16_avx2(qt, st, n_groups_dn, ap_i16, ap_sc, ce.cnt, lo, hi);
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
    // 16 tiles = 128 output channels = 1 exact Down scale group!
    constexpr int TILES_PER_CHUNK = 16;
    const int r0 = ch * TILES_PER_CHUNK;
    const int r1 = std::min(sv.inter_r >> 3, r0 + TILES_PER_CHUNK);

    const int cidx = sv.cold_idx ? sv.cold_idx[ce.e] : ce.e;
    const char* slab = sv.h_arena + (size_t)cidx * sv.sl_bytes;
    constexpr int GROUPS_GU = CPU_ELAT >> 7;        // 12
    constexpr size_t TILE_Q_BYTES = (size_t)(CPU_ELAT >> 5) * 512;  // 24576 B
    constexpr size_t TILE_S_ELEMS = (size_t)GROUPS_GU * 16;     // 192 bf16

    const float* xp_f32[CPU_MAXR];
    const int16_t* xp_i16[CPU_MAXR];
    const float* xp_sc[CPU_MAXR];
    for (int k = 0; k < ce.cnt; k++) {
        const int row = ce.rows[k];
        xp_f32[k] = x_perm_.data() + (size_t)row * CPU_ELAT;
        xp_i16[k] = x_i16_.data() + (size_t)row * (CPU_ELAT >> 5) * 64;
        xp_sc[k] = x_sc_.data() + (size_t)row * GROUPS_GU;
    }

    float raw_act[CPU_MAXR][128];
    for (int r = r0; r < r1; r++) {
        const uint8_t* qt = reinterpret_cast<const uint8_t*>(slab) + (size_t)r * TILE_Q_BYTES;
        const uint16_t* st = reinterpret_cast<const uint16_t*>(slab + sv.gu_s_off) + (size_t)r * TILE_S_ELEMS;
        float gv[CPU_MAXR][8], uv[CPU_MAXR][8];
#if defined(__AVX2__) && defined(__FMA__)
        if (job_.fp32) q8_tile16_f32_avx2(qt, st, GROUPS_GU, xp_f32, ce.cnt, gv, uv);
        else q8_tile16_i16_avx2(qt, st, GROUPS_GU, xp_i16, xp_sc, ce.cnt, gv, uv);
#else
        (void)xp_i16; (void)xp_sc;
        q8_tile16_scalar(qt, st, GROUPS_GU, xp_f32, ce.cnt, gv, uv);
#endif
        const int base = (r - r0) * 8;
        for (int k = 0; k < ce.cnt; k++) {
            const float w = ce.wts[k];
            for (int j = 0; j < 8; j++) {
                raw_act[k][base + j] = round_f32_to_bf16_f32(w * silu_clamped(gv[k][j], uv[k][j]));
            }
        }
    }

    const size_t slice_idx = (size_t)u * (size_t)job_.ngpu + (size_t)g;
    if (job_.fp32) {
        float* dst_base = act_perm_.data() + slice_idx * (size_t)CPU_MAXR * (size_t)max_inter_r_;
        const int n_ch = (r1 - r0) * 8;
        for (int k = 0; k < ce.cnt; k++) {
            permute_x_f32(raw_act[k], n_ch, dst_base + (size_t)k * (size_t)sv.inter_r + (size_t)r0 * 8);
        }
    } else {
        int16_t* dst_i16 = act_i16_.data() + slice_idx * (size_t)CPU_MAXR * (size_t)(max_inter_r_ >> 5) * 64;
        float* dst_sc = act_sc_.data() + slice_idx * (size_t)CPU_MAXR * (size_t)(max_inter_r_ >> 7);
        const int gi = ch;  // r0*8 == ch * 128 == 1 exact 128-col group
        for (int k = 0; k < ce.cnt; k++) {
            quantize_pack_group128_f32(
                raw_act[k],
                dst_i16 + (size_t)k * (size_t)(sv.inter_r >> 5) * 64 + (size_t)gi * 256,
                dst_sc + (size_t)k * (size_t)sv.ng + gi);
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
    constexpr int TILES_PER_CHUNK = 16;  // 96 / 16 = 6 chunks/slice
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
#if defined(__AVX2__) && defined(__FMA__)
        if (job_.fp32) q8_tile16_f32_avx2(qt, st, groups_dn, xp_f32, ce.cnt, lo, hi);
        else q8_tile16_i16_avx2(qt, st, groups_dn, xp_i16, xp_sc, ce.cnt, lo, hi);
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

void Hy4CpuLane::worker_loop(int tid) {
    pin_current_thread(cpus_[tid]);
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

        if (job_.fused) {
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
            p1_done_.fetch_add(1, std::memory_order_acq_rel);
            while (p1_done_.load(std::memory_order_acquire) < nthreads_) _mm_pause();

            for (;;) {
                const int t = p2_next_.fetch_add(1, std::memory_order_relaxed);
                if (t >= job_.p2_tasks) break;
                exec_phase2_task(t);
            }
        }

        if (p2_done_.fetch_add(1, std::memory_order_acq_rel) + 1 == nthreads_) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_done_.notify_one();
        }
    }
}

int Hy4CpuLane::run_layer(int R, const int* rids, const float* rw, const int* h_dslot, int max_cnt, int cpu_pct,
                          const uint16_t* xl_bf16, const CpuSliceView* slices, int ngpu,
                          float* out_aol, uint64_t* bytes_read) {
    const int n_out = R * CPU_ELAT;
    if (nthreads_ <= 0 || max_cnt <= 0 || cpu_pct <= 0 || R <= 0) {
        memset(out_aol, 0, (size_t)n_out * sizeof(float));
        return 0;
    }

    // Group active choices in EXACT first-seen order (must match k_hy4_moe_group_q8 / R=1 kernel!).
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

    // Count eligible cold experts (h_dslot[e] < 0 and cnt <= max_cnt)
    int n_elig = 0;
    for (int u = 0; u < n_seen; u++) {
        const int e = tmp_e[u].e;
        if ((!h_dslot || h_dslot[e] < 0) && tmp_e[u].cnt <= max_cnt) n_elig++;
    }
    const int quota = (cpu_pct >= 100) ? n_elig : ((n_elig * cpu_pct + 50) / 100);
    int n_cold = 0;
    for (int u = 0; u < n_seen && n_cold < quota; u++) {
        const int e = tmp_e[u].e;
        if ((!h_dslot || h_dslot[e] < 0) && tmp_e[u].cnt <= max_cnt) {
            job_.cold[n_cold++] = tmp_e[u];
        }
    }
    if (n_cold == 0) {
        memset(out_aol, 0, (size_t)n_out * sizeof(float));
        return 0;
    }

    const bool fp32 = use_fp32_;
    for (int r = 0; r < R; r++) {
        if (fp32) {
            permute_x_bf16_f32(xl_bf16 + (size_t)r * CPU_ELAT, CPU_ELAT, x_perm_.data() + (size_t)r * CPU_ELAT);
        } else {
            quantize_pack_bf16(xl_bf16 + (size_t)r * CPU_ELAT, CPU_ELAT,
                               x_i16_.data() + (size_t)r * (CPU_ELAT >> 5) * 64,
                               x_sc_.data() + (size_t)r * (CPU_ELAT >> 7));
        }
    }

    job_.R = R;
    job_.n_cold = n_cold;
    job_.ngpu = ngpu;
    job_.fp32 = fp32;
    job_.slices = slices;
    const int total_slices = n_cold * ngpu;
    // Fuse gate_up + down per slice (zero inter-phase barrier, L1-hot activations!) only when
    // slice-level work balances evenly across threads (avoids modulo-N tail stalls like 45 % 11 = 1).
    job_.fused = (total_slices >= nthreads_ * 6) || (total_slices >= nthreads_ * 2 && (total_slices % nthreads_) == 0);
    if (job_.fused) {
        job_.p1_tasks = total_slices;
        job_.p2_tasks = 0;
    } else {
        int p1_per_exp = 0;
        for (int g = 0; g < ngpu; g++) {
            job_.p1_off[g] = p1_per_exp;
            const int chunks = ((slices[g].inter_r >> 3) + 15) / 16;  // 16 tiles = 128 ch = 1 Down group
            job_.p1_chunks_per_rank[g] = chunks;
            p1_per_exp += chunks;
        }
        job_.p1_total_per_exp = p1_per_exp;
        job_.p1_tasks = n_cold * p1_per_exp;
        job_.p2_chunks_per_slice = ((CPU_ELAT >> 4) + 15) / 16;  // 96 / 16 = 6 chunks/slice
        job_.p2_tasks = n_cold * ngpu * job_.p2_chunks_per_slice;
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
    gen_.fetch_add(1, std::memory_order_seq_cst);
    if (sleeping_.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lk(mu_);
        cv_go_.notify_all();
    }

    int sp = 0;
    while (p2_done_.load(std::memory_order_acquire) < nthreads_) {
        if (sp < 4096) {
            _mm_pause();
            sp++;
        } else {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait_for(lk, std::chrono::microseconds(100),
                              [&] { return p2_done_.load(std::memory_order_acquire) >= nthreads_; });
        }
    }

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
#if defined(__AVX2__)
                for (int i = 0; i < CPU_ELAT; i += 8) {
                    _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
                }
#else
                for (int i = 0; i < CPU_ELAT; i++) dst[i] += src[i];
#endif
            }
        }
    }
    return n_cold;
}

void hy4_cpu_slice_ref_test(const char* slab, int ng, size_t gu_s_off, size_t dn_q_off, size_t dn_s_off,
                            const uint16_t* xl_bf16, const float* wts, int cnt, float* out_elat,
                            bool use_fp32) {
    const int inter_r = ng * CPU_GRP;
    constexpr int GROUPS_GU = CPU_ELAT >> 7;
    std::vector<float> xp((size_t)cnt * CPU_ELAT);
    std::vector<int16_t> x16((size_t)cnt * (CPU_ELAT >> 5) * 64);
    std::vector<float> xsc((size_t)cnt * GROUPS_GU);
    const float* xptrs[CPU_MAXR];
    const int16_t* x16ptrs[CPU_MAXR];
    const float* xscptrs[CPU_MAXR];
    for (int k = 0; k < cnt; k++) {
        permute_x_bf16_f32(xl_bf16 + (size_t)k * CPU_ELAT, CPU_ELAT, xp.data() + (size_t)k * CPU_ELAT);
        quantize_pack_bf16(xl_bf16 + (size_t)k * CPU_ELAT, CPU_ELAT,
                           x16.data() + (size_t)k * (CPU_ELAT >> 5) * 64,
                           xsc.data() + (size_t)k * GROUPS_GU);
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
#if defined(__AVX2__) && defined(__FMA__)
        if (use_fp32) q8_tile16_f32_avx2(qt, st, GROUPS_GU, xptrs, cnt, gv, uv);
        else q8_tile16_i16_avx2(qt, st, GROUPS_GU, x16ptrs, xscptrs, cnt, gv, uv);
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
        permute_x_f32(act_raw.data() + (size_t)k * inter_r, inter_r, act_p.data() + (size_t)k * inter_r);
        for (int gi = 0; gi < ng; gi++) {
            quantize_pack_group128_f32(act_raw.data() + (size_t)k * inter_r + (size_t)gi * 128,
                                       a16.data() + (size_t)k * (size_t)(inter_r >> 5) * 64 + (size_t)gi * 256,
                                       asc.data() + (size_t)k * (size_t)ng + gi);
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
#if defined(__AVX2__) && defined(__FMA__)
        if (use_fp32) q8_tile16_f32_avx2(qt, st, ng, aptrs, cnt, lo, hi);
        else q8_tile16_i16_avx2(qt, st, ng, a16ptrs, ascptrs, cnt, lo, hi);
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
