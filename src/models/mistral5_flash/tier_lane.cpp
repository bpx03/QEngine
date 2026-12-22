// Portable baseline x86-64 CPU lane for Mistral 5 MXFP4 routed experts.
// Zero global -march=native or -march=x86-64-v3: all AVX2/FMA/F16C kernels use function-level
// __attribute__((target("avx2,fma,f16c"))) with runtime CPUID dispatch and exact scalar fallback.
#include "tier_lane.h"
#include "engine.h"
#include "moe.h"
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
#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
#endif

namespace m5 {
namespace {
struct SpinBarrier {
    std::atomic<int> cnt{0};
    std::atomic<unsigned> gen{0};
    int n = 1;
    bool yield_mode = false;
    void wait() {
        const unsigned g = gen.load(std::memory_order_acquire);
        if (cnt.fetch_add(1, std::memory_order_acq_rel) == n - 1) {
            cnt.store(0, std::memory_order_relaxed);
            gen.store(g + 1, std::memory_order_release);
        } else {
            unsigned sp = 0;
            while (gen.load(std::memory_order_acquire) == g) {
                if (yield_mode && (++sp & 63u) == 0) sched_yield();
                else _mm_pause();
            }
        }
    }
    // Wait while streaming prefetch touches into upcoming Phase-2 W2 rows (bar_touch pattern from GLM TP4)
    template <class TouchFn>
    void wait_touch(TouchFn&& touch) {
        const unsigned g = gen.load(std::memory_order_acquire);
        if (cnt.fetch_add(1, std::memory_order_acq_rel) == n - 1) {
            cnt.store(0, std::memory_order_relaxed);
            gen.store(g + 1, std::memory_order_release);
        } else {
            unsigned sp = 0;
            while (gen.load(std::memory_order_acquire) == g) {
                if (!touch()) {
                    if (yield_mode && (++sp & 63u) == 0) sched_yield();
                    else _mm_pause();
                }
            }
        }
    }
};

struct Shared {  // per-job scratch shared by the lane threads
    std::vector<int> uexp;               // unique experts to compute
    std::vector<std::vector<int>> rows;  // per unique expert: token rows
    std::vector<std::vector<float>> rw;  // per unique expert: routing weights
    // FP32 / scalar path activations
    std::vector<float> xe, xo;           // [T][LAT/2] deinterleaved BF16-rounded latent inputs
    std::vector<float> ae, ao;           // [sum rows][EH/2] deinterleaved BF16-rounded activations
    // Exact 15-bit INT16 path activations (100x tighter than GPU BF16, zero overflow in vpmaddwd)
    std::vector<int16_t> xe16, xo16;     // [T][LAT/2] (16 int16 per 32-group, 32-byte aligned per group)
    std::vector<float> xsc;              // [T][LAT/32] = 0.5f * (amax / 32767.f)
    std::vector<int16_t> ae16, ao16;     // [sum rows][EH/2]
    std::vector<float> asc;              // [sum rows][EH/32] = 0.5f * (amax / 32767.f)
    // Column-major W2_COL zero-skipping linear activations & 32-bit non-zero bitmasks
    std::vector<int16_t> a16_lin;        // [sum rows][EH] linear 15-bit int16 activations (non-negative CReLU^2)
    std::vector<uint32_t> amask;         // [sum rows][EH/32] bit c set iff activation[eg*32 + c] != 0
    std::vector<float> af_lin;           // [sum rows][EH] linear BF16-rounded FP32 activations (M5_CPU_FP32 / scalar)
    std::vector<float> col_part;         // [nth][T * W2C_R] per-thread team-split partials for N > W2C_NT
    std::vector<int> abase;              // per unique expert: first row in ae/ao
    std::vector<float> ref_out;          // scratch for M5_CPU_VERIFY=1 FP32 parity check
    int T = 0, layer = 0, nact = 1;
    bool fp32_mode = false, avx2_mode = true, do_verify = false, w2_col = false;
    unsigned seq = 0;
};
Shared g_sh;
SpinBarrier g_bar;
std::atomic<unsigned> g_ready{0};  // job whose setup (g_sh) is complete; with g_nexp == 0 it is already published
std::atomic<int> g_nexp{0};

// Exact OCP UE8M0 -> FP32 table: 2^(e - 127) for e=1..254, subnormal 2^-127 for e=0, NaN for e=255 (1 KB, L1-resident)
alignas(64) static float k_e8f[256];
static const bool k_e8f_init = [] {
    for (int e = 0; e < 256; e++) {
        uint32_t bits = (e == 0) ? 0x00400000u : (e == 255 ? 0x7fc00000u : ((uint32_t)e << 23));
        memcpy(&k_e8f[e], &bits, 4);
    }
    return true;
}();

// Exact OCP E2M1 table for scalar path
alignas(64) static const float k_e2m1_f32[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

// Doubled OCP E2M1 lookup table for 1-cycle vpshufb decode -> signed int8 in [-12, +12]
alignas(16) static const int8_t k_e2m1_i8[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

// XOR-LUT for exact FP32 AVX2 fallback
alignas(32) static const int32_t k_lutx[8] = {
    0x00000000, 0x3f000000 ^ (1 << 28), 0x3f800000 ^ (2 << 28), 0x3fc00000 ^ (3 << 28),
    0x40000000 ^ (4 << 28), 0x40400000 ^ (5 << 28), 0x40800000 ^ (6 << 28), 0x40c00000 ^ (7 << 28)
};

#define M5_DEC16(qp, L, e0, e1, o0, o1)                                                                                     \
    const __m256i b0_ = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(qp)));                                         \
    const __m256i b1_ = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)((qp) + 8)));                                   \
    const __m256i h0_ = _mm256_srli_epi32(b0_, 4), h1_ = _mm256_srli_epi32(b1_, 4);                                           \
    const __m256 e0 = _mm256_xor_ps(_mm256_permutevar8x32_ps(L, b0_), _mm256_castsi256_ps(_mm256_slli_epi32(b0_, 28)));     \
    const __m256 e1 = _mm256_xor_ps(_mm256_permutevar8x32_ps(L, b1_), _mm256_castsi256_ps(_mm256_slli_epi32(b1_, 28)));     \
    const __m256 o0 = _mm256_xor_ps(_mm256_permutevar8x32_ps(L, h0_), _mm256_castsi256_ps(_mm256_slli_epi32(h0_, 28)));     \
    const __m256 o1 = _mm256_xor_ps(_mm256_permutevar8x32_ps(L, h1_), _mm256_castsi256_ps(_mm256_slli_epi32(h1_, 28)));

inline float bfr(float x) {  // round-to-nearest-even BF16 (matches GPU BF16 inputs identically)
    uint32_t u;
    memcpy(&u, &x, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    u &= 0xffff0000u;
    memcpy(&x, &u, 4);
    return x;
}

inline float crelu2(float x) {
    if (x <= 0.f) return 0.f;  // 100% bit-identical fast path (skips ~65% of tanhf calls!)
    const float c = CLAMP * std::tanh(x * (1.f / CLAMP));
    return c * c;
}

inline void deint_f32(const float* x, int K, float* e, float* o) {
    for (int g = 0; g < K / 32; g++)
        for (int i = 0; i < 16; i++) {
            e[g * 16 + i] = bfr(x[g * 32 + 2 * i]);
            o[g * 16 + i] = bfr(x[g * 32 + 2 * i + 1]);
        }
}

// Per-slice uneven-capable / heterogeneous expert layout geometry (supports TP=1..MAXG and M5_TP_GROUPS)
struct SliceGeom {
    int R = 1;
    int eh0[MAXG] = {}, ehr[MAXG] = {};
    size_t exp_off[MAXG] = {}, w1qr[MAXG] = {}, w1sr[MAXG] = {}, w2qr[MAXG] = {};
    void init(const CpuLane* L) {
        R = L->R;
        const bool custom = ((int)L->eh0.size() == R && (int)L->ehr.size() == R);
        for (int s = 0; s < R; s++) {
            if (custom) {
                eh0[s] = L->eh0[s];
                ehr[s] = L->ehr[s];
            } else {
                tp_eh(R, s, eh0[s], ehr[s]);
            }
            exp_off[s] = (size_t)eh0[s] * EXPB_PER_EH;
            w1qr[s] = w1qr_of(ehr[s]);
            w1sr[s] = w1sr_of(ehr[s]);
            w2qr[s] = w2qr_of(ehr[s]);
        }
    }
    int slice_of_row(int r) const {
        int s = 0;
        while (s + 1 < R && r >= eh0[s + 1]) s++;
        return s;
    }
};

// ---------------- Scalar baseline fallbacks (0 AVX/VEX/EVEX instructions) ----------------

inline void row_dot_scalar(const uint8_t* __restrict__ q, const uint8_t* __restrict__ s, int ng,
                           const float* const* __restrict__ xe, const float* const* __restrict__ xo,
                           int M, float* __restrict__ out) {
    for (int m = 0; m < M; m++) out[m] = 0.f;
    for (int g = 0; g < ng; g++) {
        const uint8_t* qp = q + (size_t)g * 16;
        const float sc = k_e8f[s[g]];
        float we[16], wo[16];
        for (int i = 0; i < 16; i++) {
            const uint8_t b = qp[i];
            we[i] = k_e2m1_f32[b & 0x0fu];
            wo[i] = k_e2m1_f32[b >> 4];
        }
        const size_t xoff = (size_t)g * 16;
        for (int m = 0; m < M; m++) {
            const float* pe = xe[m] + xoff;
            const float* po = xo[m] + xoff;
            float sum = 0.f;
            for (int i = 0; i < 16; i++) sum += we[i] * pe[i] + wo[i] * po[i];
            out[m] += sum * sc;
        }
    }
}

void run_pf_reduce_scalar(const CpuLane::PfRedJob& J, int tid, int NT) {
    const size_t n = J.n;
    const size_t i0 = (n * tid / NT) & ~15ULL;
    const size_t i1 = (tid == NT - 1) ? n : ((n * (tid + 1) / NT) & ~15ULL);
    if (i0 >= i1) return;
    if (J.bf16) {
        const uint16_t* in[MAXG];
        for (int g = 0; g < J.R; g++) in[g] = (const uint16_t*)J.in[g];
        uint16_t* out = (uint16_t*)J.out;
        for (size_t i = i0; i < i1; i++) {
            float s = 0.f;
            for (int g = 0; g < J.R; g++) {
                uint32_t u = (uint32_t)in[g][i] << 16;
                float f;
                memcpy(&f, &u, 4);
                s += f;
            }
            uint32_t u;
            memcpy(&u, &s, 4);
            u += 0x7fffu + ((u >> 16) & 1u);
            out[i] = (uint16_t)(u >> 16);
        }
    } else {
        const float* in[MAXG];
        for (int g = 0; g < J.R; g++) in[g] = (const float*)J.in[g];
        const float* add = J.add_f32;
        float* out = (float*)J.out;
        if (add) {
            for (size_t i = i0; i < i1; i++) {
                float s = in[0][i];
                for (int g = 1; g < J.R; g++) s += in[g][i];
                out[i] = s + add[i];
            }
        } else {
            for (size_t i = i0; i < i1; i++) {
                float s = in[0][i];
                for (int g = 1; g < J.R; g++) s += in[g][i];
                out[i] = s;
            }
        }
    }
}

void decode_phase1_scalar(const uint8_t* base, const SliceGeom& G, Shared& S, long g0, long g1) {
    constexpr int NG_EH = EH / 32;
    const float *xe[8], *xo[8];
    float outm[8];
    for (long gg = g0; gg < g1; gg++) {
        const int u = (int)(gg / NG_EH), eg = (int)(gg - (long)u * NG_EH);
        const int r_base = eg * 32;
        const int sl = G.slice_of_row(r_base), rl0 = r_base - G.eh0[sl];
        const uint8_t* E = base + (size_t)S.uexp[u] * EXPB + G.exp_off[sl];
        const size_t w1qr = G.w1qr[sl];
        const auto& rows = S.rows[u];
        for (size_t m0 = 0; m0 < rows.size(); m0 += 8) {
            const int M = (int)std::min<size_t>(8, rows.size() - m0);
            for (int m = 0; m < M; m++) {
                xe[m] = &S.xe[(size_t)rows[m0 + m] * LAT / 2];
                xo[m] = &S.xo[(size_t)rows[m0 + m] * LAT / 2];
            }
            for (int p = 0; p < 32; p++) {
                const int rl = rl0 + p;
                row_dot_scalar(E + (size_t)rl * (LAT / 2), E + w1qr + (size_t)rl * (LAT / 32), LAT / 32, xe, xo, M, outm);
                for (int m = 0; m < M; m++) {
                    const size_t ar = (size_t)(S.abase[u] + m0 + m) * (EH / 2);
                    const float a = bfr(crelu2(outm[m]));
                    if (p & 1) S.ao[ar + eg * 16 + p / 2] = a; else S.ae[ar + eg * 16 + p / 2] = a;
                }
            }
        }
    }
}

void decode_phase2_scalar(const uint8_t* base, const SliceGeom& G, Shared& S, int o0, int no,
                          std::vector<float>& tmp_o, float* out) {
    const int U = (int)S.uexp.size();
    float outm[8];
    const float *xe[8], *xo[8];
    for (int u = 0; u < U; u++) {
        const uint8_t* exp_base = base + (size_t)S.uexp[u] * EXPB;
        const auto& rows = S.rows[u];
        for (size_t m0 = 0; m0 < rows.size(); m0 += 8) {
            const int M = (int)std::min<size_t>(8, rows.size() - m0);
            memset(tmp_o.data(), 0, sizeof(float) * (size_t)no * M);
            for (int sl = 0; sl < G.R; sl++) {
                const int ehr = G.ehr[sl];
                const uint8_t* sq = exp_base + G.exp_off[sl] + G.w1qr[sl] + G.w1sr[sl];
                const uint8_t* ss = sq + G.w2qr[sl];
                const size_t xoff = (size_t)G.eh0[sl] / 2;
                for (int m = 0; m < M; m++) {
                    const size_t ar = (size_t)(S.abase[u] + m0 + m) * (EH / 2) + xoff;
                    xe[m] = &S.ae[ar];
                    xo[m] = &S.ao[ar];
                }
                for (int oi = 0; oi < no; oi++) {
                    const int o = o0 + oi;
                    row_dot_scalar(sq + (size_t)o * (ehr / 2), ss + (size_t)o * (ehr / 32), ehr / 32, xe, xo, M, outm);
                    float* dst = tmp_o.data() + (size_t)oi * M;
                    for (int m = 0; m < M; m++) dst[m] += outm[m];
                }
            }
            for (int oi = 0; oi < no; oi++) {
                const int o = o0 + oi;
                const float* src = tmp_o.data() + (size_t)oi * M;
                for (int m = 0; m < M; m++) out[(size_t)rows[m0 + m] * LAT + o] += S.rw[u][m0 + m] * src[m];
            }
        }
    }
}

void decode_phase1_w2col_scalar(const uint8_t* base, const SliceGeom& G, Shared& S, long g0, long g1) {
    constexpr int NG_EH = EH / 32;
    const float *xe[8], *xo[8];
    float outm[8];
    for (long gg = g0; gg < g1; gg++) {
        const int u = (int)(gg / NG_EH), eg = (int)(gg - (long)u * NG_EH);
        const int r_base = eg * 32;
        const int sl = G.slice_of_row(r_base), rl0 = r_base - G.eh0[sl];
        const uint8_t* E = base + (size_t)S.uexp[u] * EXPB + G.exp_off[sl];
        const size_t w1qr = G.w1qr[sl];
        const auto& rows = S.rows[u];
        for (size_t m0 = 0; m0 < rows.size(); m0 += 8) {
            const int M = (int)std::min<size_t>(8, rows.size() - m0);
            for (int m = 0; m < M; m++) {
                xe[m] = &S.xe[(size_t)rows[m0 + m] * LAT / 2];
                xo[m] = &S.xo[(size_t)rows[m0 + m] * LAT / 2];
            }
            uint32_t masks[8] = {};
            for (int p = 0; p < 32; p++) {
                const int rl = rl0 + p;
                row_dot_scalar(E + (size_t)rl * (LAT / 2), E + w1qr + (size_t)rl * (LAT / 32), LAT / 32, xe, xo, M, outm);
                for (int m = 0; m < M; m++) {
                    const size_t ar = (size_t)(S.abase[u] + m0 + m) * EH;
                    const float a = bfr(crelu2(outm[m]));
                    S.af_lin[ar + eg * 32 + p] = a;
                    if (a != 0.f) masks[m] |= (1u << p);
                }
            }
            for (int m = 0; m < M; m++) S.amask[(size_t)(S.abase[u] + m0 + m) * NG_EH + eg] = masks[m];
        }
    }
}

void w2col_group_f32_scalar(const uint8_t* __restrict__ tile, const float* __restrict__ af_base,
                            const uint32_t* __restrict__ masks, int M, const float* __restrict__ rw,
                            float* __restrict__ out_rows, const int* __restrict__ dst_rows, int dst_stride) {
    uint32_t any_nz = 0u;
    for (int m = 0; m < M; m++) any_nz |= masks[m];
    if (!any_nz) return;
    float gsum[8][W2C_R];
    for (int m = 0; m < M; m++) memset(gsum[m], 0, sizeof(float) * W2C_R);
    uint32_t mk = any_nz;
    while (mk) {
        const int c = __builtin_ctz(mk);
        mk &= mk - 1u;
        const uint8_t* cp = tile + 128 + ((size_t)c << 6);
        for (int half = 0; half < 2; half++) {
            const uint8_t* hp = cp + (half << 5);
            const int rbase = half * 64;
            for (int m = 0; m < M; m++) {
                const float a = af_base[(size_t)m * EH + c];
                if (a == 0.f) continue;
                float* gm = gsum[m] + rbase;
                for (int j = 0; j < 32; j++) {
                    const uint8_t by = hp[j];
                    gm[j]      += k_e2m1_f32[by & 0x0fu] * a;
                    gm[32 + j] += k_e2m1_f32[by >> 4]    * a;
                }
            }
        }
    }
    for (int m = 0; m < M; m++) {
        if (!masks[m]) continue;
        const float w = rw[m];
        float* dst = out_rows + (size_t)dst_rows[m] * dst_stride;
        for (int ri = 0; ri < W2C_R; ri++) dst[ri] += (w * k_e8f[tile[ri]]) * gsum[m][ri];
    }
}

void decode_phase2_w2col_scalar(const uint8_t* base, const SliceGeom& G, Shared& S, int ot, long ug0, long ug1,
                                float* out_tile, int out_stride) {
    constexpr int NG_EH = EH / 32;
    uint32_t masks[8];
    float rw_loc[8];
    int dr_loc[8];
    for (long ug = ug0; ug < ug1; ug++) {
        const int u = (int)(ug / NG_EH), eg = (int)(ug - (long)u * NG_EH);
        const int r_base = eg * 32;
        const int sl = G.slice_of_row(r_base), g_loc = (r_base - G.eh0[sl]) >> 5;
        const int ng_sl = G.ehr[sl] >> 5;
        const uint8_t* w2 = base + (size_t)S.uexp[u] * EXPB + G.exp_off[sl] + G.w1qr[sl] + G.w1sr[sl];
        const uint8_t* tile = w2 + ((size_t)ot * ng_sl + g_loc) * W2C_TB;
        if (ug + 1 < ug1) {
            const int nu = (int)((ug + 1) / NG_EH), neg = (int)((ug + 1) - (long)nu * NG_EH);
            const int nrb = neg * 32;
            const int nsl = G.slice_of_row(nrb), ngl = (nrb - G.eh0[nsl]) >> 5;
            const uint8_t* nw2 = base + (size_t)S.uexp[nu] * EXPB + G.exp_off[nsl] + G.w1qr[nsl] + G.w1sr[nsl];
            const uint8_t* nt = nw2 + ((size_t)ot * (G.ehr[nsl] >> 5) + ngl) * W2C_TB;
            const uint32_t nmk = S.amask[(size_t)S.abase[nu] * NG_EH + neg];
            if (nmk) {
                _mm_prefetch((const char*)nt, _MM_HINT_T0);
                _mm_prefetch((const char*)(nt + 64), _MM_HINT_T0);
                uint32_t pm = nmk;
                for (int k = 0; k < 4 && pm; k++) {
                    const int pc = __builtin_ctz(pm); pm &= pm - 1u;
                    _mm_prefetch((const char*)(nt + 128 + ((size_t)pc << 6)), _MM_HINT_T0);
                }
            }
        }
        const auto& rows = S.rows[u];
        for (size_t m0 = 0; m0 < rows.size(); m0 += 8) {
            const int M = (int)std::min<size_t>(8, rows.size() - m0);
            const size_t ar0 = (size_t)(S.abase[u] + m0);
            for (int m = 0; m < M; m++) {
                masks[m] = S.amask[(ar0 + m) * NG_EH + eg];
                rw_loc[m] = S.rw[u][m0 + m];
                dr_loc[m] = rows[m0 + m];
            }
            w2col_group_f32_scalar(tile, &S.af_lin[ar0 * EH + r_base], masks, M, rw_loc, out_tile, dr_loc, out_stride);
        }
    }
}

// ---------------- AVX2+FMA+F16C target-attributed SIMD kernels ----------------

static inline __attribute__((always_inline, target("avx2,fma,f16c")))
float hsum8_avx2(__m256 a) {
    __m128 lo = _mm256_castps256_ps128(a), hi = _mm256_extractf128_ps(a, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(lo);
}

static inline __attribute__((always_inline, target("avx2,fma,f16c")))
__m256 bfr8_avx2(__m256 x) {
    const __m256i u = _mm256_castps_si256(x);
    const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1));
    const __m256i rb = _mm256_add_epi32(_mm256_set1_epi32(0x7fff), lsb);
    return _mm256_castsi256_ps(_mm256_and_si256(_mm256_add_epi32(u, rb), _mm256_set1_epi32((int)0xffff0000u)));
}

static inline __attribute__((always_inline, target("avx2,fma,f16c")))
void quant32_i16_avx2(const float* src32, int16_t* dst_e16, int16_t* dst_o16, float* dst_sc) {
    const __m256 smask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 v0 = bfr8_avx2(_mm256_loadu_ps(src32));
    const __m256 v1 = bfr8_avx2(_mm256_loadu_ps(src32 + 8));
    const __m256 v2 = bfr8_avx2(_mm256_loadu_ps(src32 + 16));
    const __m256 v3 = bfr8_avx2(_mm256_loadu_ps(src32 + 24));
    __m256 am = _mm256_max_ps(_mm256_max_ps(_mm256_and_ps(v0, smask), _mm256_and_ps(v1, smask)),
                              _mm256_max_ps(_mm256_and_ps(v2, smask), _mm256_and_ps(v3, smask)));
    __m128 a128 = _mm_max_ps(_mm256_castps256_ps128(am), _mm256_extractf128_ps(am, 1));
    a128 = _mm_max_ps(a128, _mm_movehl_ps(a128, a128));
    a128 = _mm_max_ss(a128, _mm_shuffle_ps(a128, a128, 1));
    const float amax = _mm_cvtss_f32(a128);
    if (amax <= 0.f) {
        *dst_sc = 0.f;
        _mm256_storeu_si256((__m256i*)dst_e16, _mm256_setzero_si256());
        _mm256_storeu_si256((__m256i*)dst_o16, _mm256_setzero_si256());
        return;
    }
    const __m256 inv = _mm256_set1_ps(32767.0f / amax);
    const __m256 lo_c = _mm256_set1_ps(-32767.0f), hi_c = _mm256_set1_ps(32767.0f);
    *dst_sc = 0.5f * (amax / 32767.0f);
    const __m256 e0 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(v0, v1, 0x88)), 0xD8));
    const __m256 o0 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(v0, v1, 0xDD)), 0xD8));
    const __m256 e1 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(v2, v3, 0x88)), 0xD8));
    const __m256 o1 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(v2, v3, 0xDD)), 0xD8));
    const __m256i ie0 = _mm256_cvtps_epi32(_mm256_min_ps(hi_c, _mm256_max_ps(lo_c, _mm256_mul_ps(e0, inv))));
    const __m256i ie1 = _mm256_cvtps_epi32(_mm256_min_ps(hi_c, _mm256_max_ps(lo_c, _mm256_mul_ps(e1, inv))));
    const __m256i io0 = _mm256_cvtps_epi32(_mm256_min_ps(hi_c, _mm256_max_ps(lo_c, _mm256_mul_ps(o0, inv))));
    const __m256i io1 = _mm256_cvtps_epi32(_mm256_min_ps(hi_c, _mm256_max_ps(lo_c, _mm256_mul_ps(o1, inv))));
    _mm256_storeu_si256((__m256i*)dst_e16, _mm256_permute4x64_epi64(_mm256_packs_epi32(ie0, ie1), 0xD8));
    _mm256_storeu_si256((__m256i*)dst_o16, _mm256_permute4x64_epi64(_mm256_packs_epi32(io0, io1), 0xD8));
}

// Linear 15-bit signed INT16 quantization + 32-bit non-zero bitmask for W2_COL zero-skipping
static inline __attribute__((always_inline, target("avx2,fma,f16c")))
void quant32_lin_i16_avx2(const float* src32, int16_t* dst32, float* dst_sc, uint32_t* dst_mask) {
    const __m256 smask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 v0 = bfr8_avx2(_mm256_loadu_ps(src32));
    const __m256 v1 = bfr8_avx2(_mm256_loadu_ps(src32 + 8));
    const __m256 v2 = bfr8_avx2(_mm256_loadu_ps(src32 + 16));
    const __m256 v3 = bfr8_avx2(_mm256_loadu_ps(src32 + 24));
    __m256 am = _mm256_max_ps(_mm256_max_ps(_mm256_and_ps(v0, smask), _mm256_and_ps(v1, smask)),
                              _mm256_max_ps(_mm256_and_ps(v2, smask), _mm256_and_ps(v3, smask)));
    __m128 a128 = _mm_max_ps(_mm256_castps256_ps128(am), _mm256_extractf128_ps(am, 1));
    a128 = _mm_max_ps(a128, _mm_movehl_ps(a128, a128));
    a128 = _mm_max_ss(a128, _mm_shuffle_ps(a128, a128, 1));
    const float amax = _mm_cvtss_f32(a128);
    if (amax <= 0.f) {
        *dst_sc = 0.f;
        *dst_mask = 0u;
        _mm256_storeu_si256((__m256i*)dst32, _mm256_setzero_si256());
        _mm256_storeu_si256((__m256i*)(dst32 + 16), _mm256_setzero_si256());
        return;
    }
    const __m256 inv = _mm256_set1_ps(32767.0f / amax);
    const __m256 lo_c = _mm256_set1_ps(-32767.0f), hi_c = _mm256_set1_ps(32767.0f);
    *dst_sc = 0.5f * (amax / 32767.0f);
    const __m256i i0 = _mm256_cvtps_epi32(_mm256_min_ps(hi_c, _mm256_max_ps(lo_c, _mm256_mul_ps(v0, inv))));
    const __m256i i1 = _mm256_cvtps_epi32(_mm256_min_ps(hi_c, _mm256_max_ps(lo_c, _mm256_mul_ps(v1, inv))));
    const __m256i i2 = _mm256_cvtps_epi32(_mm256_min_ps(hi_c, _mm256_max_ps(lo_c, _mm256_mul_ps(v2, inv))));
    const __m256i i3 = _mm256_cvtps_epi32(_mm256_min_ps(hi_c, _mm256_max_ps(lo_c, _mm256_mul_ps(v3, inv))));
    const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
    const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
    _mm256_storeu_si256((__m256i*)dst32, p01);
    _mm256_storeu_si256((__m256i*)(dst32 + 16), p23);
    const __m256i z = _mm256_setzero_si256();
    const uint32_t m0 = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(i0, z))) ^ 0xffu;
    const uint32_t m1 = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(i1, z))) ^ 0xffu;
    const uint32_t m2 = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(i2, z))) ^ 0xffu;
    const uint32_t m3 = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(i3, z))) ^ 0xffu;
    *dst_mask = m0 | (m1 << 8) | (m2 << 16) | (m3 << 24);
}

// Convert 8 UE8M0 bytes -> 8 exact IEEE FP32 scales (handles e=0 subnormal 2^-127 and e=255 NaN)
static inline __attribute__((always_inline, target("avx2,fma,f16c")))
__m256 ue8m0_8_avx2(const uint8_t* sc_ptr) {
    const __m256i e = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)sc_ptr));
    const __m256i is0 = _mm256_cmpeq_epi32(e, _mm256_setzero_si256());
    const __m256i is255 = _mm256_cmpeq_epi32(e, _mm256_set1_epi32(255));
    __m256i bits = _mm256_slli_epi32(e, 23);
    bits = _mm256_blendv_epi8(bits, _mm256_set1_epi32(0x00400000), is0);
    bits = _mm256_blendv_epi8(bits, _mm256_set1_epi32(0x7fc00000), is255);
    return _mm256_castsi256_ps(bits);
}

static inline __attribute__((always_inline, target("avx2,fma,f16c")))
void quant32_bf16_i16_avx2(const uint16_t* src32, int16_t* dst_e16, int16_t* dst_o16, float* dst_sc) {
    const __m256 smask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 v0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(src32))), 16));
    const __m256 v1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(src32 + 8))), 16));
    const __m256 v2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(src32 + 16))), 16));
    const __m256 v3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(src32 + 24))), 16));
    __m256 am = _mm256_max_ps(_mm256_max_ps(_mm256_and_ps(v0, smask), _mm256_and_ps(v1, smask)),
                              _mm256_max_ps(_mm256_and_ps(v2, smask), _mm256_and_ps(v3, smask)));
    __m128 a128 = _mm_max_ps(_mm256_castps256_ps128(am), _mm256_extractf128_ps(am, 1));
    a128 = _mm_max_ps(a128, _mm_movehl_ps(a128, a128));
    a128 = _mm_max_ss(a128, _mm_shuffle_ps(a128, a128, 1));
    const float amax = _mm_cvtss_f32(a128);
    if (amax <= 0.f) {
        *dst_sc = 0.f;
        _mm256_storeu_si256((__m256i*)dst_e16, _mm256_setzero_si256());
        _mm256_storeu_si256((__m256i*)dst_o16, _mm256_setzero_si256());
        return;
    }
    const __m256 inv = _mm256_set1_ps(32767.0f / amax);
    const __m256 lo_c = _mm256_set1_ps(-32767.0f), hi_c = _mm256_set1_ps(32767.0f);
    *dst_sc = 0.5f * (amax / 32767.0f);
    const __m256 e0 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(v0, v1, 0x88)), 0xD8));
    const __m256 o0 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(v0, v1, 0xDD)), 0xD8));
    const __m256 e1 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(v2, v3, 0x88)), 0xD8));
    const __m256 o1 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(v2, v3, 0xDD)), 0xD8));
    const __m256i ie0 = _mm256_cvtps_epi32(_mm256_min_ps(hi_c, _mm256_max_ps(lo_c, _mm256_mul_ps(e0, inv))));
    const __m256i ie1 = _mm256_cvtps_epi32(_mm256_min_ps(hi_c, _mm256_max_ps(lo_c, _mm256_mul_ps(e1, inv))));
    const __m256i io0 = _mm256_cvtps_epi32(_mm256_min_ps(hi_c, _mm256_max_ps(lo_c, _mm256_mul_ps(o0, inv))));
    const __m256i io1 = _mm256_cvtps_epi32(_mm256_min_ps(hi_c, _mm256_max_ps(lo_c, _mm256_mul_ps(o1, inv))));
    _mm256_storeu_si256((__m256i*)dst_e16, _mm256_permute4x64_epi64(_mm256_packs_epi32(ie0, ie1), 0xD8));
    _mm256_storeu_si256((__m256i*)dst_o16, _mm256_permute4x64_epi64(_mm256_packs_epi32(io0, io1), 0xD8));
}

template <int M>
static inline __attribute__((always_inline, target("avx2,fma,f16c")))
void row_dot_i16_t_avx2(const uint8_t* __restrict__ q, const uint8_t* __restrict__ s, int ng,
                        const int16_t* const* __restrict__ xe, const int16_t* const* __restrict__ xo,
                        const float* const* __restrict__ xsc, float* __restrict__ out) {
    const __m128i lut = _mm_load_si128((const __m128i*)k_e2m1_i8);
    const __m128i m0f = _mm_set1_epi8(0x0f);
    const char* nq = (const char*)(q + (size_t)ng * 16);
    _mm_prefetch(nq, _MM_HINT_T0);
    _mm_prefetch(nq + 64, _MM_HINT_T0);
    _mm_prefetch(nq + 128, _MM_HINT_T0);
    __m256 acc[M];
#pragma GCC unroll 8
    for (int m = 0; m < M; m++) acc[m] = _mm256_setzero_ps();
    for (int g = 0; g < ng; g++) {
        const __m128i raw = _mm_loadu_si128((const __m128i*)(q + (size_t)g * 16));
        const __m128i lo = _mm_and_si128(raw, m0f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m0f);
        const __m256i we16 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, lo));
        const __m256i wo16 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, hi));
        const float ws = k_e8f[s[g]];
        const size_t xoff = (size_t)g * 16;
#pragma GCC unroll 8
        for (int m = 0; m < M; m++) {
            const __m256i vx_e = _mm256_loadu_si256((const __m256i*)(xe[m] + xoff));
            const __m256i vx_o = _mm256_loadu_si256((const __m256i*)(xo[m] + xoff));
            const __m256i prod = _mm256_add_epi32(_mm256_madd_epi16(we16, vx_e), _mm256_madd_epi16(wo16, vx_o));
            const __m256 sc = _mm256_set1_ps(ws * xsc[m][g]);
            acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(prod), sc, acc[m]);
        }
    }
#pragma GCC unroll 8
    for (int m = 0; m < M; m++) out[m] = hsum8_avx2(acc[m]);
}

static inline __attribute__((always_inline, target("avx2,fma,f16c")))
void row_dot_i16_avx2(const uint8_t* q, const uint8_t* s, int ng, const int16_t* const* xe, const int16_t* const* xo,
                      const float* const* xsc, int M, float* out) {
    switch (M) {
        case 1: row_dot_i16_t_avx2<1>(q, s, ng, xe, xo, xsc, out); break;
        case 2: row_dot_i16_t_avx2<2>(q, s, ng, xe, xo, xsc, out); break;
        case 3: row_dot_i16_t_avx2<3>(q, s, ng, xe, xo, xsc, out); break;
        case 4: row_dot_i16_t_avx2<4>(q, s, ng, xe, xo, xsc, out); break;
        case 5: row_dot_i16_t_avx2<5>(q, s, ng, xe, xo, xsc, out); break;
        case 6: row_dot_i16_t_avx2<6>(q, s, ng, xe, xo, xsc, out); break;
        case 7: row_dot_i16_t_avx2<7>(q, s, ng, xe, xo, xsc, out); break;
        default: row_dot_i16_t_avx2<8>(q, s, ng, xe, xo, xsc, out); break;
    }
}

template <int M, int XST, int SST>
static inline __attribute__((always_inline, target("avx2,fma,f16c")))
void row_dot_i16_s_t_avx2(const uint8_t* __restrict__ q, const uint8_t* __restrict__ s, int ng,
                          const int16_t* __restrict__ xe, const int16_t* __restrict__ xo,
                          const float* __restrict__ xsc, float* __restrict__ out) {
    const __m128i lut = _mm_load_si128((const __m128i*)k_e2m1_i8);
    const __m128i m0f = _mm_set1_epi8(0x0f);
    const char* nq = (const char*)(q + (size_t)ng * 16);
    _mm_prefetch(nq, _MM_HINT_T0);
    _mm_prefetch(nq + 64, _MM_HINT_T0);
    _mm_prefetch(nq + 128, _MM_HINT_T0);
    __m256 acc[M];
#pragma GCC unroll 8
    for (int m = 0; m < M; m++) acc[m] = _mm256_setzero_ps();
    for (int g = 0; g < ng; g++) {
        const __m128i raw = _mm_loadu_si128((const __m128i*)(q + (size_t)g * 16));
        const __m128i lo = _mm_and_si128(raw, m0f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m0f);
        const __m256i we16 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, lo));
        const __m256i wo16 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, hi));
        const float ws = k_e8f[s[g]];
        const int16_t* pe = xe + (size_t)g * 16;
        const int16_t* po = xo + (size_t)g * 16;
        const float* ps = xsc + g;
#pragma GCC unroll 8
        for (int m = 0; m < M; m++) {
            const __m256i vx_e = _mm256_loadu_si256((const __m256i*)pe);
            const __m256i vx_o = _mm256_loadu_si256((const __m256i*)po);
            const __m256i prod = _mm256_add_epi32(_mm256_madd_epi16(we16, vx_e), _mm256_madd_epi16(wo16, vx_o));
            const __m256 sc = _mm256_set1_ps(ws * (*ps));
            acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(prod), sc, acc[m]);
            pe += XST;
            po += XST;
            ps += SST;
        }
    }
#pragma GCC unroll 8
    for (int m = 0; m < M; m++) out[m] = hsum8_avx2(acc[m]);
}

template <int XST, int SST>
static inline __attribute__((always_inline, target("avx2,fma,f16c")))
void row_dot_i16_s_avx2(const uint8_t* q, const uint8_t* s, int ng, const int16_t* xe, const int16_t* xo,
                        const float* xsc, int M, float* out) {
    switch (M) {
        case 1: row_dot_i16_s_t_avx2<1, XST, SST>(q, s, ng, xe, xo, xsc, out); break;
        case 2: row_dot_i16_s_t_avx2<2, XST, SST>(q, s, ng, xe, xo, xsc, out); break;
        case 3: row_dot_i16_s_t_avx2<3, XST, SST>(q, s, ng, xe, xo, xsc, out); break;
        case 4: row_dot_i16_s_t_avx2<4, XST, SST>(q, s, ng, xe, xo, xsc, out); break;
        case 5: row_dot_i16_s_t_avx2<5, XST, SST>(q, s, ng, xe, xo, xsc, out); break;
        case 6: row_dot_i16_s_t_avx2<6, XST, SST>(q, s, ng, xe, xo, xsc, out); break;
        case 7: row_dot_i16_s_t_avx2<7, XST, SST>(q, s, ng, xe, xo, xsc, out); break;
        default: row_dot_i16_s_t_avx2<8, XST, SST>(q, s, ng, xe, xo, xsc, out); break;
    }
}

template <int M>
static inline __attribute__((always_inline, target("avx2,fma,f16c")))
void row_dot_f32_t_avx2(const uint8_t* __restrict__ q, const uint8_t* __restrict__ s, int ng,
                        const float* const* __restrict__ xe, const float* const* __restrict__ xo, float* __restrict__ out) {
    const __m256 L = _mm256_load_ps((const float*)k_lutx);
    _mm_prefetch((const char*)(q + (size_t)ng * 16), _MM_HINT_T0);
    _mm_prefetch((const char*)(q + (size_t)ng * 16 + 64), _MM_HINT_T0);
    __m256 acc[M];
#pragma GCC unroll 8
    for (int m = 0; m < M; m++) acc[m] = _mm256_setzero_ps();
    for (int g = 0; g < ng; g++) {
        M5_DEC16(q + (size_t)g * 16, L, e0, e1, o0, o1)
        const __m256 sc = _mm256_set1_ps(k_e8f[s[g]]);
#pragma GCC unroll 8
        for (int m = 0; m < M; m++) {
            const float* pe = xe[m] + (size_t)g * 16;
            const float* po = xo[m] + (size_t)g * 16;
            __m256 t = _mm256_mul_ps(e0, _mm256_loadu_ps(pe));
            t = _mm256_fmadd_ps(e1, _mm256_loadu_ps(pe + 8), t);
            t = _mm256_fmadd_ps(o0, _mm256_loadu_ps(po), t);
            t = _mm256_fmadd_ps(o1, _mm256_loadu_ps(po + 8), t);
            acc[m] = _mm256_fmadd_ps(t, sc, acc[m]);
        }
    }
#pragma GCC unroll 8
    for (int m = 0; m < M; m++) out[m] = hsum8_avx2(acc[m]);
}

static inline __attribute__((always_inline, target("avx2,fma,f16c")))
void row_dot_f32_avx2(const uint8_t* q, const uint8_t* s, int ng, const float* const* xe, const float* const* xo, int M, float* out) {
    switch (M) {
        case 1: row_dot_f32_t_avx2<1>(q, s, ng, xe, xo, out); break;
        case 2: row_dot_f32_t_avx2<2>(q, s, ng, xe, xo, out); break;
        case 3: row_dot_f32_t_avx2<3>(q, s, ng, xe, xo, out); break;
        case 4: row_dot_f32_t_avx2<4>(q, s, ng, xe, xo, out); break;
        case 5: row_dot_f32_t_avx2<5>(q, s, ng, xe, xo, out); break;
        case 6: row_dot_f32_t_avx2<6>(q, s, ng, xe, xo, out); break;
        case 7: row_dot_f32_t_avx2<7>(q, s, ng, xe, xo, out); break;
        default: row_dot_f32_t_avx2<8>(q, s, ng, xe, xo, out); break;
    }
}

__attribute__((noinline, target("avx2,fma,f16c")))
void decode_prep_i16_avx2(const float* xlat, int T, int16_t* xe16, int16_t* xo16, float* xsc) {
    constexpr int NG = LAT / 32;
    for (int t = 0; t < T; t++) {
        const float* x = xlat + (size_t)t * LAT;
        int16_t* de = xe16 + (size_t)t * (LAT / 2);
        int16_t* do_ = xo16 + (size_t)t * (LAT / 2);
        float* ds = xsc + (size_t)t * NG;
        for (int g = 0; g < NG; g++) quant32_i16_avx2(x + (size_t)g * 32, de + (size_t)g * 16, do_ + (size_t)g * 16, ds + g);
    }
}

__attribute__((noinline, target("avx2,fma,f16c")))
void decode_phase1_i16_avx2(const uint8_t* base, const SliceGeom& G, Shared& S, long g0, long g1) {
    constexpr int NG_EH = EH / 32;
    const int16_t *xe[8], *xo[8];
    const float* xsc[8];
    float outm[8];
    float act32[8][32];
    for (long gg = g0; gg < g1; gg++) {
        const int u = (int)(gg / NG_EH), eg = (int)(gg - (long)u * NG_EH);
        const int r_base = eg * 32;
        const int sl = G.slice_of_row(r_base), rl0 = r_base - G.eh0[sl];
        const uint8_t* E = base + (size_t)S.uexp[u] * EXPB + G.exp_off[sl];
        const size_t w1qr = G.w1qr[sl];
        const auto& rows = S.rows[u];
        for (size_t m0 = 0; m0 < rows.size(); m0 += 8) {
            const int M = (int)std::min<size_t>(8, rows.size() - m0);
            for (int m = 0; m < M; m++) {
                const int tr = rows[m0 + m];
                xe[m] = &S.xe16[(size_t)tr * LAT / 2];
                xo[m] = &S.xo16[(size_t)tr * LAT / 2];
                xsc[m] = &S.xsc[(size_t)tr * (LAT / 32)];
            }
            for (int p = 0; p < 32; p++) {
                const int rl = rl0 + p;
                row_dot_i16_avx2(E + (size_t)rl * (LAT / 2), E + w1qr + (size_t)rl * (LAT / 32), LAT / 32, xe, xo, xsc, M, outm);
                for (int m = 0; m < M; m++) act32[m][p] = crelu2(outm[m]);
            }
            for (int m = 0; m < M; m++) {
                const size_t ar_idx = (size_t)(S.abase[u] + m0 + m);
                if (S.w2_col) {
                    quant32_lin_i16_avx2(act32[m], &S.a16_lin[ar_idx * EH + (size_t)eg * 32],
                                         &S.asc[ar_idx * NG_EH + eg], &S.amask[ar_idx * NG_EH + eg]);
                } else {
                    quant32_i16_avx2(act32[m], &S.ae16[ar_idx * (EH / 2) + (size_t)eg * 16],
                                     &S.ao16[ar_idx * (EH / 2) + (size_t)eg * 16],
                                     &S.asc[ar_idx * NG_EH + eg]);
                }
            }
        }
    }
}

__attribute__((noinline, target("avx2,fma,f16c")))
void decode_phase1_f32_avx2(const uint8_t* base, const SliceGeom& G, Shared& S, long g0, long g1) {
    constexpr int NG_EH = EH / 32;
    const float *xe[8], *xo[8];
    float outm[8];
    for (long gg = g0; gg < g1; gg++) {
        const int u = (int)(gg / NG_EH), eg = (int)(gg - (long)u * NG_EH);
        const int r_base = eg * 32;
        const int sl = G.slice_of_row(r_base), rl0 = r_base - G.eh0[sl];
        const uint8_t* E = base + (size_t)S.uexp[u] * EXPB + G.exp_off[sl];
        const size_t w1qr = G.w1qr[sl];
        const auto& rows = S.rows[u];
        for (size_t m0 = 0; m0 < rows.size(); m0 += 8) {
            const int M = (int)std::min<size_t>(8, rows.size() - m0);
            for (int m = 0; m < M; m++) {
                xe[m] = &S.xe[(size_t)rows[m0 + m] * LAT / 2];
                xo[m] = &S.xo[(size_t)rows[m0 + m] * LAT / 2];
            }
            uint32_t masks[8] = {};
            for (int p = 0; p < 32; p++) {
                const int rl = rl0 + p;
                row_dot_f32_avx2(E + (size_t)rl * (LAT / 2), E + w1qr + (size_t)rl * (LAT / 32), LAT / 32, xe, xo, M, outm);
                for (int m = 0; m < M; m++) {
                    const float a = bfr(crelu2(outm[m]));
                    if (S.w2_col) {
                        const size_t ar = (size_t)(S.abase[u] + m0 + m) * EH;
                        S.af_lin[ar + eg * 32 + p] = a;
                        if (a != 0.f) masks[m] |= (1u << p);
                    } else {
                        const size_t ar = (size_t)(S.abase[u] + m0 + m) * (EH / 2);
                        if (p & 1) S.ao[ar + eg * 16 + p / 2] = a; else S.ae[ar + eg * 16 + p / 2] = a;
                    }
                }
            }
            if (S.w2_col) {
                for (int m = 0; m < M; m++) S.amask[(size_t)(S.abase[u] + m0 + m) * NG_EH + eg] = masks[m];
            }
        }
    }
}

__attribute__((noinline, target("avx2,fma,f16c")))
void decode_phase2_i16_avx2(const uint8_t* base, const SliceGeom& G, Shared& S, int o0, int no,
                            std::vector<float>& tmp_o, float* out) {
    const int U = (int)S.uexp.size();
    float outm[8];
    for (int u = 0; u < U; u++) {
        const uint8_t* exp_base = base + (size_t)S.uexp[u] * EXPB;
        const auto& rows = S.rows[u];
        for (size_t m0 = 0; m0 < rows.size(); m0 += 8) {
            const int M = (int)std::min<size_t>(8, rows.size() - m0);
            memset(tmp_o.data(), 0, sizeof(float) * (size_t)no * M);
            for (int sl = 0; sl < G.R; sl++) {
                const int ehr = G.ehr[sl];
                const uint8_t* sq = exp_base + G.exp_off[sl] + G.w1qr[sl] + G.w1sr[sl];
                const uint8_t* ss = sq + G.w2qr[sl];
                const size_t xoff = (size_t)G.eh0[sl] / 2;
                const size_t soff = (size_t)G.eh0[sl] / 32;
                const size_t ar0 = (size_t)(S.abase[u] + m0);
                const int16_t* ae0 = &S.ae16[ar0 * (EH / 2) + xoff];
                const int16_t* ao0 = &S.ao16[ar0 * (EH / 2) + xoff];
                const float* asc0 = &S.asc[ar0 * (EH / 32) + soff];
                for (int oi = 0; oi < no; oi++) {
                    const int o = o0 + oi;
                    row_dot_i16_s_avx2<EH / 2, EH / 32>(sq + (size_t)o * (ehr / 2), ss + (size_t)o * (ehr / 32), ehr / 32, ae0, ao0, asc0, M, outm);
                    float* dst = tmp_o.data() + (size_t)oi * M;
                    for (int m = 0; m < M; m++) dst[m] += outm[m];
                }
            }
            for (int oi = 0; oi < no; oi++) {
                const int o = o0 + oi;
                const float* src = tmp_o.data() + (size_t)oi * M;
                for (int m = 0; m < M; m++) out[(size_t)rows[m0 + m] * LAT + o] += S.rw[u][m0 + m] * src[m];
            }
        }
    }
}

__attribute__((noinline, target("avx2,fma,f16c")))
void decode_phase2_f32_avx2(const uint8_t* base, const SliceGeom& G, Shared& S, int o0, int no,
                            std::vector<float>& tmp_o, float* out) {
    const int U = (int)S.uexp.size();
    float outm[8];
    const float *xe[8], *xo[8];
    for (int u = 0; u < U; u++) {
        const uint8_t* exp_base = base + (size_t)S.uexp[u] * EXPB;
        const auto& rows = S.rows[u];
        for (size_t m0 = 0; m0 < rows.size(); m0 += 8) {
            const int M = (int)std::min<size_t>(8, rows.size() - m0);
            memset(tmp_o.data(), 0, sizeof(float) * (size_t)no * M);
            for (int sl = 0; sl < G.R; sl++) {
                const int ehr = G.ehr[sl];
                const uint8_t* sq = exp_base + G.exp_off[sl] + G.w1qr[sl] + G.w1sr[sl];
                const uint8_t* ss = sq + G.w2qr[sl];
                const size_t xoff = (size_t)G.eh0[sl] / 2;
                for (int m = 0; m < M; m++) {
                    const size_t ar = (size_t)(S.abase[u] + m0 + m) * (EH / 2) + xoff;
                    xe[m] = &S.ae[ar];
                    xo[m] = &S.ao[ar];
                }
                for (int oi = 0; oi < no; oi++) {
                    const int o = o0 + oi;
                    row_dot_f32_avx2(sq + (size_t)o * (ehr / 2), ss + (size_t)o * (ehr / 32), ehr / 32, xe, xo, M, outm);
                    float* dst = tmp_o.data() + (size_t)oi * M;
                    for (int m = 0; m < M; m++) dst[m] += outm[m];
                }
            }
            for (int oi = 0; oi < no; oi++) {
                const int o = o0 + oi;
                const float* src = tmp_o.data() + (size_t)oi * M;
                for (int m = 0; m < M; m++) out[(size_t)rows[m0 + m] * LAT + o] += S.rw[u][m0 + m] * src[m];
            }
        }
    }
}

// Helper for w2col_group_i16_m1_avx2 (separate target-tagged function so GCC inlines cleanly under baseline x86-64)
static inline __attribute__((always_inline, target("avx2,fma,f16c")))
void w2col_apply_pair_avx2(__m256i alo, __m256i ahi, __m256 v_sc, const uint8_t* scp, float* dp) {
    const __m256 f0 = _mm256_cvtepi32_ps(_mm256_permute2x128_si256(alo, ahi, 0x20));
    const __m256 f1 = _mm256_cvtepi32_ps(_mm256_permute2x128_si256(alo, ahi, 0x31));
    const __m256 s0 = _mm256_mul_ps(ue8m0_8_avx2(scp), v_sc);
    const __m256 s1 = _mm256_mul_ps(ue8m0_8_avx2(scp + 8), v_sc);
    _mm256_storeu_ps(dp,     _mm256_fmadd_ps(f0, s0, _mm256_loadu_ps(dp)));
    _mm256_storeu_ps(dp + 8, _mm256_fmadd_ps(f1, s1, _mm256_loadu_ps(dp + 8)));
}

// Column-major W2 zero-skipping AVX2 INT16 (vpmaddwd) kernel for 1 tile (128 output rows x 32 input cols):
// skips every zero CReLU^2 column completely (0 DRAM cache lines touched!), pairs non-zero columns in vpmaddwd,
// and applies UE8M0 scales + routing weights ONCE per group!
static inline __attribute__((always_inline, target("avx2,fma,f16c")))
void w2col_group_i16_m1_avx2(const uint8_t* __restrict__ tile, const int16_t* __restrict__ a16,
                             uint32_t nz_mask, float scale_w, float* __restrict__ dst128) {
    if (!nz_mask) return;
    uint8_t cols[32];
    int nnz = 0;
    uint32_t mk = nz_mask;
    while (mk) { cols[nnz++] = (uint8_t)__builtin_ctz(mk); mk &= mk - 1u; }
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i*)k_e2m1_i8));
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const __m256 v_sc = _mm256_set1_ps(scale_w);
    for (int half = 0; half < 2; half++) {
        __m256i a0l = _mm256_setzero_si256(), a0h = _mm256_setzero_si256();
        __m256i a1l = _mm256_setzero_si256(), a1h = _mm256_setzero_si256();
        __m256i a2l = _mm256_setzero_si256(), a2h = _mm256_setzero_si256();
        __m256i a3l = _mm256_setzero_si256(), a3h = _mm256_setzero_si256();
        const int h_off = 128 + (half << 5);
        int idx = 0;
        for (; idx + 1 < nnz; idx += 2) {
            if (half == 0 && idx + 5 < nnz) {
                _mm_prefetch((const char*)(tile + ((size_t)cols[idx + 4] << 6) + 128), _MM_HINT_T0);
                _mm_prefetch((const char*)(tile + ((size_t)cols[idx + 5] << 6) + 128), _MM_HINT_T0);
            }
            const int c0 = cols[idx], c1 = cols[idx + 1];
            const __m256i va = _mm256_set1_epi32((int)((uint32_t)(uint16_t)a16[c0] | ((uint32_t)(uint16_t)a16[c1] << 16)));
            const __m256i r0 = _mm256_loadu_si256((const __m256i*)(tile + ((size_t)c0 << 6) + h_off));
            const __m256i r1 = _mm256_loadu_si256((const __m256i*)(tile + ((size_t)c1 << 6) + h_off));
            __m256i w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(r0, m0f));
            __m256i w1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(r1, m0f));
            __m256i x0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w0));
            __m256i x1 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w1));
            a0l = _mm256_add_epi32(a0l, _mm256_madd_epi16(_mm256_unpacklo_epi16(x0, x1), va));
            a0h = _mm256_add_epi32(a0h, _mm256_madd_epi16(_mm256_unpackhi_epi16(x0, x1), va));
            x0 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(w0, 1));
            x1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(w1, 1));
            a1l = _mm256_add_epi32(a1l, _mm256_madd_epi16(_mm256_unpacklo_epi16(x0, x1), va));
            a1h = _mm256_add_epi32(a1h, _mm256_madd_epi16(_mm256_unpackhi_epi16(x0, x1), va));
            w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(r0, 4), m0f));
            w1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(r1, 4), m0f));
            x0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w0));
            x1 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w1));
            a2l = _mm256_add_epi32(a2l, _mm256_madd_epi16(_mm256_unpacklo_epi16(x0, x1), va));
            a2h = _mm256_add_epi32(a2h, _mm256_madd_epi16(_mm256_unpackhi_epi16(x0, x1), va));
            x0 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(w0, 1));
            x1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(w1, 1));
            a3l = _mm256_add_epi32(a3l, _mm256_madd_epi16(_mm256_unpacklo_epi16(x0, x1), va));
            a3h = _mm256_add_epi32(a3h, _mm256_madd_epi16(_mm256_unpackhi_epi16(x0, x1), va));
        }
        if (idx < nnz) {
            const int c0 = cols[idx];
            const __m256i va = _mm256_set1_epi32((int)(uint32_t)(uint16_t)a16[c0]);
            const __m256i z = _mm256_setzero_si256();
            const __m256i r0 = _mm256_loadu_si256((const __m256i*)(tile + ((size_t)c0 << 6) + h_off));
            __m256i w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(r0, m0f));
            __m256i x0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w0));
            a0l = _mm256_add_epi32(a0l, _mm256_madd_epi16(_mm256_unpacklo_epi16(x0, z), va));
            a0h = _mm256_add_epi32(a0h, _mm256_madd_epi16(_mm256_unpackhi_epi16(x0, z), va));
            x0 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(w0, 1));
            a1l = _mm256_add_epi32(a1l, _mm256_madd_epi16(_mm256_unpacklo_epi16(x0, z), va));
            a1h = _mm256_add_epi32(a1h, _mm256_madd_epi16(_mm256_unpackhi_epi16(x0, z), va));
            w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(r0, 4), m0f));
            x0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w0));
            a2l = _mm256_add_epi32(a2l, _mm256_madd_epi16(_mm256_unpacklo_epi16(x0, z), va));
            a2h = _mm256_add_epi32(a2h, _mm256_madd_epi16(_mm256_unpackhi_epi16(x0, z), va));
            x0 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(w0, 1));
            a3l = _mm256_add_epi32(a3l, _mm256_madd_epi16(_mm256_unpacklo_epi16(x0, z), va));
            a3h = _mm256_add_epi32(a3h, _mm256_madd_epi16(_mm256_unpackhi_epi16(x0, z), va));
        }
        const uint8_t* scp = tile + half * 64;
        float* dp = dst128 + half * 64;
        w2col_apply_pair_avx2(a0l, a0h, v_sc, scp,      dp);
        w2col_apply_pair_avx2(a1l, a1h, v_sc, scp + 16, dp + 16);
        w2col_apply_pair_avx2(a2l, a2h, v_sc, scp + 32, dp + 32);
        w2col_apply_pair_avx2(a3l, a3h, v_sc, scp + 48, dp + 48);
    }
}

// Multi-row (M = 2..8) column-major W2 AVX2 INT16 kernel: loads each active column ONCE across all M rows!
static inline __attribute__((always_inline, target("avx2,fma,f16c")))
void w2col_group_i16_mn_avx2(const uint8_t* __restrict__ tile, const int16_t* __restrict__ a16_base,
                             const uint32_t* __restrict__ masks, const float* __restrict__ asc_w,
                             int M, float* __restrict__ out_rows, const int* __restrict__ dst_rows, int dst_stride) {
    uint32_t any_nz = 0u;
    for (int m = 0; m < M; m++) any_nz |= masks[m];
    if (!any_nz) return;
    uint8_t cols[32];
    int nnz = 0;
    uint32_t mk = any_nz;
    while (mk) { cols[nnz++] = (uint8_t)__builtin_ctz(mk); mk &= mk - 1u; }
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i*)k_e2m1_i8));
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    alignas(32) int32_t acc[8][64];
    for (int half = 0; half < 2; half++) {
        for (int m = 0; m < M; m++) memset(acc[m], 0, sizeof(int32_t) * 64);
        const int h_off = 128 + (half << 5);
        int idx = 0;
        for (; idx + 1 < nnz; idx += 2) {
            if (half == 0 && idx + 5 < nnz) {
                _mm_prefetch((const char*)(tile + ((size_t)cols[idx + 4] << 6) + 128), _MM_HINT_T0);
                _mm_prefetch((const char*)(tile + ((size_t)cols[idx + 5] << 6) + 128), _MM_HINT_T0);
            }
            const int c0 = cols[idx], c1 = cols[idx + 1];
            const __m256i r0 = _mm256_loadu_si256((const __m256i*)(tile + ((size_t)c0 << 6) + h_off));
            const __m256i r1 = _mm256_loadu_si256((const __m256i*)(tile + ((size_t)c1 << 6) + h_off));
            __m256i w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(r0, m0f));
            __m256i w1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(r1, m0f));
            __m256i x0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w0));
            __m256i x1 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w1));
            const __m256i p0l = _mm256_unpacklo_epi16(x0, x1), p0h = _mm256_unpackhi_epi16(x0, x1);
            x0 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(w0, 1));
            x1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(w1, 1));
            const __m256i p1l = _mm256_unpacklo_epi16(x0, x1), p1h = _mm256_unpackhi_epi16(x0, x1);
            w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(r0, 4), m0f));
            w1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(r1, 4), m0f));
            x0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w0));
            x1 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w1));
            const __m256i p2l = _mm256_unpacklo_epi16(x0, x1), p2h = _mm256_unpackhi_epi16(x0, x1);
            x0 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(w0, 1));
            x1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(w1, 1));
            const __m256i p3l = _mm256_unpacklo_epi16(x0, x1), p3h = _mm256_unpackhi_epi16(x0, x1);
            const uint32_t pair_bit = (1u << c0) | (1u << c1);
            for (int m = 0; m < M; m++) {
                if (!(masks[m] & pair_bit)) continue;
                const int16_t* am = a16_base + (size_t)m * EH;
                const __m256i va = _mm256_set1_epi32((int)((uint32_t)(uint16_t)am[c0] | ((uint32_t)(uint16_t)am[c1] << 16)));
                int32_t* dm = acc[m];
                _mm256_store_si256((__m256i*)(dm +  0), _mm256_add_epi32(_mm256_load_si256((const __m256i*)(dm +  0)), _mm256_madd_epi16(p0l, va)));
                _mm256_store_si256((__m256i*)(dm +  8), _mm256_add_epi32(_mm256_load_si256((const __m256i*)(dm +  8)), _mm256_madd_epi16(p0h, va)));
                _mm256_store_si256((__m256i*)(dm + 16), _mm256_add_epi32(_mm256_load_si256((const __m256i*)(dm + 16)), _mm256_madd_epi16(p1l, va)));
                _mm256_store_si256((__m256i*)(dm + 24), _mm256_add_epi32(_mm256_load_si256((const __m256i*)(dm + 24)), _mm256_madd_epi16(p1h, va)));
                _mm256_store_si256((__m256i*)(dm + 32), _mm256_add_epi32(_mm256_load_si256((const __m256i*)(dm + 32)), _mm256_madd_epi16(p2l, va)));
                _mm256_store_si256((__m256i*)(dm + 40), _mm256_add_epi32(_mm256_load_si256((const __m256i*)(dm + 40)), _mm256_madd_epi16(p2h, va)));
                _mm256_store_si256((__m256i*)(dm + 48), _mm256_add_epi32(_mm256_load_si256((const __m256i*)(dm + 48)), _mm256_madd_epi16(p3l, va)));
                _mm256_store_si256((__m256i*)(dm + 56), _mm256_add_epi32(_mm256_load_si256((const __m256i*)(dm + 56)), _mm256_madd_epi16(p3h, va)));
            }
        }
        if (idx < nnz) {
            const int c0 = cols[idx];
            const __m256i z = _mm256_setzero_si256();
            const __m256i r0 = _mm256_loadu_si256((const __m256i*)(tile + ((size_t)c0 << 6) + h_off));
            __m256i w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(r0, m0f));
            __m256i x0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w0));
            const __m256i p0l = _mm256_unpacklo_epi16(x0, z), p0h = _mm256_unpackhi_epi16(x0, z);
            x0 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(w0, 1));
            const __m256i p1l = _mm256_unpacklo_epi16(x0, z), p1h = _mm256_unpackhi_epi16(x0, z);
            w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(r0, 4), m0f));
            x0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w0));
            const __m256i p2l = _mm256_unpacklo_epi16(x0, z), p2h = _mm256_unpackhi_epi16(x0, z);
            x0 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(w0, 1));
            const __m256i p3l = _mm256_unpacklo_epi16(x0, z), p3h = _mm256_unpackhi_epi16(x0, z);
            const uint32_t bit0 = 1u << c0;
            for (int m = 0; m < M; m++) {
                if (!(masks[m] & bit0)) continue;
                const __m256i va = _mm256_set1_epi32((int)(uint32_t)(uint16_t)a16_base[(size_t)m * EH + c0]);
                int32_t* dm = acc[m];
                _mm256_store_si256((__m256i*)(dm +  0), _mm256_add_epi32(_mm256_load_si256((const __m256i*)(dm +  0)), _mm256_madd_epi16(p0l, va)));
                _mm256_store_si256((__m256i*)(dm +  8), _mm256_add_epi32(_mm256_load_si256((const __m256i*)(dm +  8)), _mm256_madd_epi16(p0h, va)));
                _mm256_store_si256((__m256i*)(dm + 16), _mm256_add_epi32(_mm256_load_si256((const __m256i*)(dm + 16)), _mm256_madd_epi16(p1l, va)));
                _mm256_store_si256((__m256i*)(dm + 24), _mm256_add_epi32(_mm256_load_si256((const __m256i*)(dm + 24)), _mm256_madd_epi16(p1h, va)));
                _mm256_store_si256((__m256i*)(dm + 32), _mm256_add_epi32(_mm256_load_si256((const __m256i*)(dm + 32)), _mm256_madd_epi16(p2l, va)));
                _mm256_store_si256((__m256i*)(dm + 40), _mm256_add_epi32(_mm256_load_si256((const __m256i*)(dm + 40)), _mm256_madd_epi16(p2h, va)));
                _mm256_store_si256((__m256i*)(dm + 48), _mm256_add_epi32(_mm256_load_si256((const __m256i*)(dm + 48)), _mm256_madd_epi16(p3l, va)));
                _mm256_store_si256((__m256i*)(dm + 56), _mm256_add_epi32(_mm256_load_si256((const __m256i*)(dm + 56)), _mm256_madd_epi16(p3h, va)));
            }
        }
        const uint8_t* scp = tile + half * 64;
        const __m256 wsc[8] = {
            ue8m0_8_avx2(scp +  0), ue8m0_8_avx2(scp +  8), ue8m0_8_avx2(scp + 16), ue8m0_8_avx2(scp + 24),
            ue8m0_8_avx2(scp + 32), ue8m0_8_avx2(scp + 40), ue8m0_8_avx2(scp + 48), ue8m0_8_avx2(scp + 56),
        };
        for (int m = 0; m < M; m++) {
            if (!masks[m]) continue;
            const __m256 v_sc = _mm256_set1_ps(asc_w[m]);
            const int32_t* dm = acc[m];
            float* dp = out_rows + (size_t)dst_rows[m] * dst_stride + half * 64;
#pragma GCC unroll 4
            for (int q = 0; q < 4; q++) {
                const __m256i alo = _mm256_load_si256((const __m256i*)(dm + q * 16));
                const __m256i ahi = _mm256_load_si256((const __m256i*)(dm + q * 16 + 8));
                const __m256 f0 = _mm256_cvtepi32_ps(_mm256_permute2x128_si256(alo, ahi, 0x20));
                const __m256 f1 = _mm256_cvtepi32_ps(_mm256_permute2x128_si256(alo, ahi, 0x31));
                _mm256_storeu_ps(dp + q * 16,     _mm256_fmadd_ps(f0, _mm256_mul_ps(wsc[2 * q], v_sc),     _mm256_loadu_ps(dp + q * 16)));
                _mm256_storeu_ps(dp + q * 16 + 8, _mm256_fmadd_ps(f1, _mm256_mul_ps(wsc[2 * q + 1], v_sc), _mm256_loadu_ps(dp + q * 16 + 8)));
            }
        }
    }
}

// Column-major W2 exact FP32 AVX2 fallback (M5_CPU_FP32=1 with M5_W2_COL=1)
static inline __attribute__((always_inline, target("avx2,fma,f16c")))
void w2col_group_f32_avx2(const uint8_t* __restrict__ tile, const float* __restrict__ af_base,
                          const uint32_t* __restrict__ masks, int M, const float* __restrict__ rw,
                          float* __restrict__ out_rows, const int* __restrict__ dst_rows, int dst_stride) {
    uint32_t any_nz = 0u;
    for (int m = 0; m < M; m++) any_nz |= masks[m];
    if (!any_nz) return;
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i*)k_e2m1_i8));
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    alignas(32) float acc[8][64];
    for (int half = 0; half < 2; half++) {
        for (int m = 0; m < M; m++) memset(acc[m], 0, sizeof(float) * 64);
        const int h_off = 128 + (half << 5);
        uint32_t mk = any_nz;
        while (mk) {
            const int c = __builtin_ctz(mk);
            mk &= mk - 1u;
            const __m256i raw = _mm256_loadu_si256((const __m256i*)(tile + ((size_t)c << 6) + h_off));
            const __m256i wlo = _mm256_shuffle_epi8(lut, _mm256_and_si256(raw, m0f));
            const __m256i whi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f));
            const __m128i l0 = _mm256_castsi256_si128(wlo), l1 = _mm256_extracti128_si256(wlo, 1);
            const __m128i h0 = _mm256_castsi256_si128(whi), h1 = _mm256_extracti128_si256(whi, 1);
            const __m256 wf[8] = {
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(l0)),
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(l0, 8))),
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(l1)),
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(l1, 8))),
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(h0)),
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(h0, 8))),
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(h1)),
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(h1, 8))),
            };
            const uint32_t bit = 1u << c;
            for (int m = 0; m < M; m++) {
                if (!(masks[m] & bit)) continue;
                const __m256 va = _mm256_set1_ps(0.5f * af_base[(size_t)m * EH + c]);
                float* dm = acc[m];
#pragma GCC unroll 8
                for (int q = 0; q < 8; q++)
                    _mm256_store_ps(dm + q * 8, _mm256_fmadd_ps(wf[q], va, _mm256_load_ps(dm + q * 8)));
            }
        }
        const uint8_t* scp = tile + half * 64;
        const __m256 wsc[8] = {
            ue8m0_8_avx2(scp +  0), ue8m0_8_avx2(scp +  8), ue8m0_8_avx2(scp + 16), ue8m0_8_avx2(scp + 24),
            ue8m0_8_avx2(scp + 32), ue8m0_8_avx2(scp + 40), ue8m0_8_avx2(scp + 48), ue8m0_8_avx2(scp + 56),
        };
        for (int m = 0; m < M; m++) {
            if (!masks[m]) continue;
            const __m256 vw = _mm256_set1_ps(rw[m]);
            const float* dm = acc[m];
            float* dp = out_rows + (size_t)dst_rows[m] * dst_stride + half * 64;
#pragma GCC unroll 8
            for (int q = 0; q < 8; q++)
                _mm256_storeu_ps(dp + q * 8, _mm256_fmadd_ps(_mm256_load_ps(dm + q * 8), _mm256_mul_ps(wsc[q], vw), _mm256_loadu_ps(dp + q * 8)));
        }
    }
}

__attribute__((noinline, target("avx2,fma,f16c")))
void decode_phase2_w2col_i16_avx2(const uint8_t* base, const SliceGeom& G, Shared& S, int ot, long ug0, long ug1,
                                  float* out_tile, int out_stride) {
    constexpr int NG_EH = EH / 32;
    uint32_t masks[8];
    float asc_w[8];
    int dr_loc[8];
    for (long ug = ug0; ug < ug1; ug++) {
        const int u = (int)(ug / NG_EH), eg = (int)(ug - (long)u * NG_EH);
        const int r_base = eg * 32;
        const int sl = G.slice_of_row(r_base), g_loc = (r_base - G.eh0[sl]) >> 5;
        const int ng_sl = G.ehr[sl] >> 5;
        const uint8_t* w2 = base + (size_t)S.uexp[u] * EXPB + G.exp_off[sl] + G.w1qr[sl] + G.w1sr[sl];
        const uint8_t* tile = w2 + ((size_t)ot * ng_sl + g_loc) * W2C_TB;
        if (ug + 1 < ug1) {
            const int nu = (int)((ug + 1) / NG_EH), neg = (int)((ug + 1) - (long)nu * NG_EH);
            const int nrb = neg * 32;
            const int nsl = G.slice_of_row(nrb), ngl = (nrb - G.eh0[nsl]) >> 5;
            const uint8_t* nw2 = base + (size_t)S.uexp[nu] * EXPB + G.exp_off[nsl] + G.w1qr[nsl] + G.w1sr[nsl];
            const uint8_t* nt = nw2 + ((size_t)ot * (G.ehr[nsl] >> 5) + ngl) * W2C_TB;
            const uint32_t nmk = S.amask[(size_t)S.abase[nu] * NG_EH + neg];
            if (nmk) {
                _mm_prefetch((const char*)nt, _MM_HINT_T0);
                _mm_prefetch((const char*)(nt + 64), _MM_HINT_T0);
                uint32_t pm = nmk;
                for (int k = 0; k < 4 && pm; k++) {
                    const int pc = __builtin_ctz(pm); pm &= pm - 1u;
                    _mm_prefetch((const char*)(nt + 128 + ((size_t)pc << 6)), _MM_HINT_T0);
                }
            }
        }
        const auto& rows = S.rows[u];
        const size_t nr = rows.size();
        if (nr == 1) {
            const size_t ar0 = (size_t)S.abase[u];
            const uint32_t mk = S.amask[ar0 * NG_EH + eg];
            if (mk) {
                const float scw = S.rw[u][0] * S.asc[ar0 * NG_EH + eg];
                w2col_group_i16_m1_avx2(tile, &S.a16_lin[ar0 * EH + r_base], mk, scw, out_tile + (size_t)rows[0] * out_stride);
            }
            continue;
        }
        for (size_t m0 = 0; m0 < nr; m0 += 8) {
            const int M = (int)std::min<size_t>(8, nr - m0);
            const size_t ar0 = (size_t)(S.abase[u] + m0);
            for (int m = 0; m < M; m++) {
                masks[m] = S.amask[(ar0 + m) * NG_EH + eg];
                asc_w[m] = S.rw[u][m0 + m] * S.asc[(ar0 + m) * NG_EH + eg];
                dr_loc[m] = rows[m0 + m];
            }
            w2col_group_i16_mn_avx2(tile, &S.a16_lin[ar0 * EH + r_base], masks, asc_w, M, out_tile, dr_loc, out_stride);
        }
    }
}

__attribute__((noinline, target("avx2,fma,f16c")))
void decode_phase2_w2col_f32_avx2(const uint8_t* base, const SliceGeom& G, Shared& S, int ot, long ug0, long ug1,
                                  float* out_tile, int out_stride) {
    constexpr int NG_EH = EH / 32;
    uint32_t masks[8];
    float rw_loc[8];
    int dr_loc[8];
    for (long ug = ug0; ug < ug1; ug++) {
        const int u = (int)(ug / NG_EH), eg = (int)(ug - (long)u * NG_EH);
        const int r_base = eg * 32;
        const int sl = G.slice_of_row(r_base), g_loc = (r_base - G.eh0[sl]) >> 5;
        const int ng_sl = G.ehr[sl] >> 5;
        const uint8_t* w2 = base + (size_t)S.uexp[u] * EXPB + G.exp_off[sl] + G.w1qr[sl] + G.w1sr[sl];
        const uint8_t* tile = w2 + ((size_t)ot * ng_sl + g_loc) * W2C_TB;
        if (ug + 1 < ug1) {
            const int nu = (int)((ug + 1) / NG_EH), neg = (int)((ug + 1) - (long)nu * NG_EH);
            const int nrb = neg * 32;
            const int nsl = G.slice_of_row(nrb), ngl = (nrb - G.eh0[nsl]) >> 5;
            const uint8_t* nw2 = base + (size_t)S.uexp[nu] * EXPB + G.exp_off[nsl] + G.w1qr[nsl] + G.w1sr[nsl];
            const uint8_t* nt = nw2 + ((size_t)ot * (G.ehr[nsl] >> 5) + ngl) * W2C_TB;
            const uint32_t nmk = S.amask[(size_t)S.abase[nu] * NG_EH + neg];
            if (nmk) {
                _mm_prefetch((const char*)nt, _MM_HINT_T0);
                _mm_prefetch((const char*)(nt + 64), _MM_HINT_T0);
                uint32_t pm = nmk;
                for (int k = 0; k < 4 && pm; k++) {
                    const int pc = __builtin_ctz(pm); pm &= pm - 1u;
                    _mm_prefetch((const char*)(nt + 128 + ((size_t)pc << 6)), _MM_HINT_T0);
                }
            }
        }
        const auto& rows = S.rows[u];
        for (size_t m0 = 0; m0 < rows.size(); m0 += 8) {
            const int M = (int)std::min<size_t>(8, rows.size() - m0);
            const size_t ar0 = (size_t)(S.abase[u] + m0);
            for (int m = 0; m < M; m++) {
                masks[m] = S.amask[(ar0 + m) * NG_EH + eg];
                rw_loc[m] = S.rw[u][m0 + m];
                dr_loc[m] = rows[m0 + m];
            }
            w2col_group_f32_avx2(tile, &S.af_lin[ar0 * EH + r_base], masks, M, rw_loc, out_tile, dr_loc, out_stride);
        }
    }
}

__attribute__((noinline, target("avx2,fma,f16c")))
void run_fp32_verify_avx2(CpuLane* L, Shared& S, float* out_i16) {
    const int T = S.T, U = (int)S.uexp.size();
    SliceGeom G;
    G.init(L);
    const uint8_t* base = L->layers[S.layer];
    S.xe.resize((size_t)T * LAT / 2);
    S.xo.resize((size_t)T * LAT / 2);
    for (int t = 0; t < T; t++) deint_f32(L->xlat + (size_t)t * LAT, LAT, &S.xe[(size_t)t * LAT / 2], &S.xo[(size_t)t * LAT / 2]);
    size_t nr = 0;
    for (size_t u = 0; u < S.uexp.size(); u++) nr += S.rows[u].size();
    if (S.w2_col) {
        if (S.af_lin.size() < nr * EH) S.af_lin.resize(nr * EH);
        if (S.amask.size() < nr * (EH / 32)) S.amask.resize(nr * (EH / 32));
        std::fill(S.amask.begin(), S.amask.begin() + nr * (EH / 32), 0u);
    } else if (S.ae.size() < nr * EH / 2) {
        S.ae.resize(nr * EH / 2); S.ao.resize(nr * EH / 2);
    }
    S.ref_out.assign((size_t)T * LAT, 0.f);
    float outm[8];
    const float *xe[8], *xo[8];
    for (int u = 0; u < U; u++) {
        const auto& rows = S.rows[u];
        const uint8_t* exp_base = base + (size_t)S.uexp[u] * EXPB;
        for (int r = 0; r < EH; r++) {
            const int sl = G.slice_of_row(r), rl = r - G.eh0[sl];
            const uint8_t* E = exp_base + G.exp_off[sl];
            const uint8_t* q = E + (size_t)rl * (LAT / 2);
            const uint8_t* sc = E + G.w1qr[sl] + (size_t)rl * (LAT / 32);
            for (size_t m0 = 0; m0 < rows.size(); m0 += 8) {
                const int M = (int)std::min<size_t>(8, rows.size() - m0);
                for (int m = 0; m < M; m++) { xe[m] = &S.xe[(size_t)rows[m0 + m] * LAT / 2]; xo[m] = &S.xo[(size_t)rows[m0 + m] * LAT / 2]; }
                row_dot_f32_avx2(q, sc, LAT / 32, xe, xo, M, outm);
                const int g = r / 32, p = r % 32;
                for (int m = 0; m < M; m++) {
                    const float a = bfr(crelu2(outm[m]));
                    if (S.w2_col) {
                        const size_t ar_idx = (size_t)(S.abase[u] + m0 + m);
                        S.af_lin[ar_idx * EH + r] = a;
                        if (a != 0.f) S.amask[ar_idx * (EH / 32) + g] |= (1u << p);
                    } else {
                        const size_t ar = (size_t)(S.abase[u] + m0 + m) * (EH / 2);
                        if (p & 1) S.ao[ar + g * 16 + p / 2] = a; else S.ae[ar + g * 16 + p / 2] = a;
                    }
                }
            }
        }
        if (S.w2_col) {
            for (int ot = 0; ot < W2C_NT; ot++) {
                decode_phase2_w2col_f32_avx2(base, G, S, ot, (long)u * (EH / 32), (long)(u + 1) * (EH / 32),
                                             S.ref_out.data() + ot * W2C_R, LAT);
            }
            continue;
        }
        for (int sl = 0; sl < G.R; sl++) {
            const int ehr = G.ehr[sl];
            const uint8_t* sq = exp_base + G.exp_off[sl] + G.w1qr[sl] + G.w1sr[sl];
            const uint8_t* ss = sq + G.w2qr[sl];
            const size_t xoff = (size_t)G.eh0[sl] / 2;
            for (int o = 0; o < LAT; o++) {
                for (size_t m0 = 0; m0 < rows.size(); m0 += 8) {
                    const int M = (int)std::min<size_t>(8, rows.size() - m0);
                    for (int m = 0; m < M; m++) {
                        const size_t ar = (size_t)(S.abase[u] + m0 + m) * (EH / 2) + xoff;
                        xe[m] = &S.ae[ar]; xo[m] = &S.ao[ar];
                    }
                    row_dot_f32_avx2(sq + (size_t)o * (ehr / 2), ss + (size_t)o * (ehr / 32), ehr / 32, xe, xo, M, outm);
                    for (int m = 0; m < M; m++) S.ref_out[(size_t)rows[m0 + m] * LAT + o] += S.rw[u][m0 + m] * outm[m];
                }
            }
        }
    }
    double diff2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < (size_t)T * LAT; i++) {
        const double d = (double)out_i16[i] - (double)S.ref_out[i];
        diff2 += d * d;
        ref2 += (double)S.ref_out[i] * (double)S.ref_out[i];
    }
    const double rel = ref2 > 1e-12 ? std::sqrt(diff2 / ref2) : 0.0;
    if (rel > L->verify_worst_rel) L->verify_worst_rel = rel;
    if (rel > 1e-3) {
        L->verify_alerts++;
        fprintf(stderr, "[m5-verify] ALERT layer %d T=%d U=%d rel_l2=%.6e\n", S.layer, T, U, rel);
    }
}

// Exact rank-order AVX2 reduction of R host-pinned stripes into out (BF16 or FP32)
__attribute__((noinline, target("avx2,fma,f16c")))
void run_pf_reduce_avx2(const CpuLane::PfRedJob& J, int tid, int NT) {
    const size_t n = J.n;
    const size_t i0 = (n * tid / NT) & ~15ULL;
    const size_t i1 = (tid == NT - 1) ? n : ((n * (tid + 1) / NT) & ~15ULL);
    if (i0 >= i1) return;
    if (J.bf16) {
        const uint16_t* in[MAXG];
        for (int g = 0; g < J.R; g++) in[g] = (const uint16_t*)J.in[g];
        uint16_t* out = (uint16_t*)J.out;
        size_t i = i0;
        const __m256i one = _mm256_set1_epi32(1);
        const __m256i c7fff = _mm256_set1_epi32(0x7fff);
        for (; i + 16 <= i1; i += 16) {
            __m256 s0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(in[0] + i))), 16));
            __m256 s1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(in[0] + i + 8))), 16));
            for (int g = 1; g < J.R; g++) {
                s0 = _mm256_add_ps(s0, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(in[g] + i))), 16)));
                s1 = _mm256_add_ps(s1, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(in[g] + i + 8))), 16)));
            }
            const __m256i u0 = _mm256_castps_si256(s0), u1 = _mm256_castps_si256(s1);
            const __m256i r0 = _mm256_srli_epi32(_mm256_add_epi32(u0, _mm256_add_epi32(c7fff, _mm256_and_si256(_mm256_srli_epi32(u0, 16), one))), 16);
            const __m256i r1 = _mm256_srli_epi32(_mm256_add_epi32(u1, _mm256_add_epi32(c7fff, _mm256_and_si256(_mm256_srli_epi32(u1, 16), one))), 16);
            _mm256_storeu_si256((__m256i*)(out + i), _mm256_permute4x64_epi64(_mm256_packus_epi32(r0, r1), 0xD8));
        }
        for (; i < i1; i++) {
            float s = 0.f;
            for (int g = 0; g < J.R; g++) { uint32_t u = (uint32_t)in[g][i] << 16; float f; memcpy(&f, &u, 4); s += f; }
            uint32_t u; memcpy(&u, &s, 4);
            u += 0x7fffu + ((u >> 16) & 1u);
            out[i] = (uint16_t)(u >> 16);
        }
    } else {
        const float* in[MAXG];
        for (int g = 0; g < J.R; g++) in[g] = (const float*)J.in[g];
        const float* add = J.add_f32;
        float* out = (float*)J.out;
        size_t i = i0;
        if (add) {
            for (; i + 8 <= i1; i += 8) {
                __m256 s = _mm256_loadu_ps(in[0] + i);
                for (int g = 1; g < J.R; g++) s = _mm256_add_ps(s, _mm256_loadu_ps(in[g] + i));
                s = _mm256_add_ps(s, _mm256_loadu_ps(add + i));
                _mm256_storeu_ps(out + i, s);
            }
            for (; i < i1; i++) {
                float s = in[0][i];
                for (int g = 1; g < J.R; g++) s += in[g][i];
                out[i] = s + add[i];
            }
        } else {
            for (; i + 8 <= i1; i += 8) {
                __m256 s = _mm256_loadu_ps(in[0] + i);
                for (int g = 1; g < J.R; g++) s = _mm256_add_ps(s, _mm256_loadu_ps(in[g] + i));
                _mm256_storeu_ps(out + i, s);
            }
            for (; i < i1; i++) {
                float s = in[0][i];
                for (int g = 1; g < J.R; g++) s += in[g][i];
                out[i] = s;
            }
        }
    }
}

void run_pf_reduce(const CpuLane* L, const CpuLane::PfRedJob& J, int tid, int NT) {
    if (L->use_avx2.load(std::memory_order_relaxed)) run_pf_reduce_avx2(J, tid, NT);
    else run_pf_reduce_scalar(J, tid, NT);
}

// Exact host-side top-ITOPK merge across R ranks' candidate lists [R][tc][2 * ITOPK].
// Bit-identical winner set & tie-breaking to GPU topk_merge_all_k (lower rank c, then lower index ii).
void run_pf_merge(const CpuLane::PfMergeJob& J, int tid, int NT) {
    const int N = J.R * ITOPK;
    const int CW = 2 * ITOPK;
    thread_local std::vector<uint64_t> buf;
    if ((int)buf.size() < N) buf.resize(N);
    for (int t = tid; t < J.tc; t += NT) {
        const uint32_t* ks[MAXG];
        const int* ps[MAXG];
        int idx = 0;
        for (int c = 0; c < J.R; c++) {
            const float* row = reinterpret_cast<const float*>(J.in[c]) + (size_t)t * CW;
            ks[c] = reinterpret_cast<const uint32_t*>(row);
            ps[c] = reinterpret_cast<const int*>(row + ITOPK);
            const uint32_t rank_hi = (uint32_t)c << 16;
            for (int ii = 0; ii < ITOPK; ii++) {
                const uint32_t tie_inv = 0xffffffffu - (rank_hi | (uint32_t)ii);
                buf[idx++] = ((uint64_t)ks[c][ii] << 32) | (uint64_t)tie_inv;
            }
        }
        std::nth_element(buf.begin(), buf.begin() + ITOPK, buf.begin() + N, std::greater<uint64_t>());
        int* dst = J.sel_out + (size_t)t * ITOPK;
        int cnt = 0;
        for (int m = 0; m < ITOPK; m++) {
            const uint32_t tie = 0xffffffffu - (uint32_t)(buf[m] & 0xffffffffull);
            const int c = (int)(tie >> 16), ii = (int)(tie & 0xffffu);
            const int p = ps[c][ii];
            if (p >= 0) dst[cnt++] = p;
        }
        if (J.det) std::sort(dst, dst + cnt);
        J.nsel_out[t] = cnt;
    }
}

// Persistent scratch for L2/L3-blocked hybrid prefill MoE (1 expert at a time stays L2/L3-hot!)
struct PfMoeScratch {
    std::vector<int16_t> xe16, xo16;    // [T][LAT/2]
    std::vector<float> xsc;             // [T][LAT/32]
    std::vector<int16_t> pxe16, pxo16;  // [max_n][LAT/2] pre-gathered contiguous inputs for current expert (L1/L3-hot)
    std::vector<float> pxsc;            // [max_n][LAT/32]
    std::vector<int16_t> ae16, ao16;    // [max_n][EH/2] (single expert, fits inside L3!)
    std::vector<float> asc;             // [max_n][EH/32]
    // Column-major W2_COL prefill scratch
    std::vector<int16_t> a16_lin;       // [max_n][EH]
    std::vector<uint32_t> amask;        // [max_n][EH/32]
    std::vector<float> af_lin;          // [max_n][EH] (scalar fallback)
    std::vector<float> pf_part;         // [NT][max_n][W2C_R] team-split tile partials when NT > W2C_NT
    // Scalar fallback buffers (used only when M5_CPU_ISA=scalar or pre-AVX2)
    std::vector<float> xef, xof, aef, aof;
    int max_n = 0;
};
PfMoeScratch g_pm;

__attribute__((noinline, target("avx2,fma,f16c")))
void pf_quant_bf16_rows_avx2(const uint16_t* xlat_bf, int r0, int r1, int16_t* xe16, int16_t* xo16, float* xsc) {
    constexpr int NG_LAT = LAT / 32;
    for (int t = r0; t < r1; t++) {
        const uint16_t* xb = xlat_bf + (size_t)t * LAT;
        int16_t* de = xe16 + (size_t)t * (LAT / 2);
        int16_t* do_ = xo16 + (size_t)t * (LAT / 2);
        float* ds = xsc + (size_t)t * NG_LAT;
        for (int g = 0; g < NG_LAT; g++) quant32_bf16_i16_avx2(xb + (size_t)g * 32, de + (size_t)g * 16, do_ + (size_t)g * 16, ds + g);
    }
}

__attribute__((noinline, target("avx2,fma,f16c")))
void pf_moe_phase1_avx2(const uint8_t* exp_base, const SliceGeom& G, int n, int eg0, int eg1, bool w2_col) {
    constexpr int NG_EH = EH / 32;
    float outm[8], act32[8][32];
    for (int eg = eg0; eg < eg1; eg++) {
        const int r_base = eg * 32;
        const int sl = G.slice_of_row(r_base), rl0 = r_base - G.eh0[sl];
        const uint8_t* E1 = exp_base + G.exp_off[sl];
        const size_t w1qr = G.w1qr[sl];
        for (int m0 = 0; m0 < n; m0 += 8) {
            const int M = std::min(8, n - m0);
            const int16_t* xe0 = g_pm.pxe16.data() + (size_t)m0 * (LAT / 2);
            const int16_t* xo0 = g_pm.pxo16.data() + (size_t)m0 * (LAT / 2);
            const float* xsc0 = g_pm.pxsc.data() + (size_t)m0 * (LAT / 32);
            for (int p = 0; p < 32; p++) {
                const int rl = rl0 + p;
                row_dot_i16_s_avx2<LAT / 2, LAT / 32>(E1 + (size_t)rl * (LAT / 2), E1 + w1qr + (size_t)rl * (LAT / 32), LAT / 32, xe0, xo0, xsc0, M, outm);
                for (int m = 0; m < M; m++) act32[m][p] = crelu2(outm[m]);
            }
            for (int m = 0; m < M; m++) {
                const size_t ai = (size_t)(m0 + m);
                if (w2_col) {
                    quant32_lin_i16_avx2(act32[m], g_pm.a16_lin.data() + ai * EH + (size_t)eg * 32,
                                         g_pm.asc.data() + ai * NG_EH + eg, g_pm.amask.data() + ai * NG_EH + eg);
                } else {
                    quant32_i16_avx2(act32[m], g_pm.ae16.data() + ai * (EH / 2) + (size_t)eg * 16,
                                     g_pm.ao16.data() + ai * (EH / 2) + (size_t)eg * 16,
                                     g_pm.asc.data() + ai * NG_EH + eg);
                }
            }
        }
    }
}

__attribute__((noinline, target("avx2,fma,f16c")))
void pf_moe_phase2_w2col_avx2(const uint8_t* exp_base, const SliceGeom& G, int n, int ot, int eg0, int eg1,
                              const int* dst_rows, int dst_stride, const float* wptr, float* out_tile) {
    constexpr int NG_EH = EH / 32;
    uint32_t masks[8];
    float asc_w[8];
    int dr_loc[8];
    for (int eg = eg0; eg < eg1; eg++) {
        const int r_base = eg * 32;
        const int sl = G.slice_of_row(r_base), g_loc = (r_base - G.eh0[sl]) >> 5;
        const int ng_sl = G.ehr[sl] >> 5;
        const uint8_t* w2 = exp_base + G.exp_off[sl] + G.w1qr[sl] + G.w1sr[sl];
        const uint8_t* tile = w2 + ((size_t)ot * ng_sl + g_loc) * W2C_TB;
        if (eg + 1 < eg1) {
            const int nrb = (eg + 1) * 32;
            const int nsl = G.slice_of_row(nrb), ngl = (nrb - G.eh0[nsl]) >> 5;
            const uint8_t* nt = exp_base + G.exp_off[nsl] + G.w1qr[nsl] + G.w1sr[nsl] + ((size_t)ot * (G.ehr[nsl] >> 5) + ngl) * W2C_TB;
            _mm_prefetch((const char*)nt, _MM_HINT_T0);
            _mm_prefetch((const char*)(nt + 64), _MM_HINT_T0);
        }
        for (int m0 = 0; m0 < n; m0 += 8) {
            const int M = std::min(8, n - m0);
            if (M == 1) {
                const uint32_t mk = g_pm.amask[(size_t)m0 * NG_EH + eg];
                if (mk) {
                    const int dr = dst_rows ? dst_rows[m0] : m0;
                    const float scw = wptr[m0] * g_pm.asc[(size_t)m0 * NG_EH + eg];
                    w2col_group_i16_m1_avx2(tile, g_pm.a16_lin.data() + (size_t)m0 * EH + r_base, mk, scw,
                                            out_tile + (size_t)dr * dst_stride);
                }
                continue;
            }
            for (int m = 0; m < M; m++) {
                masks[m] = g_pm.amask[(size_t)(m0 + m) * NG_EH + eg];
                asc_w[m] = wptr[m0 + m] * g_pm.asc[(size_t)(m0 + m) * NG_EH + eg];
                dr_loc[m] = dst_rows ? dst_rows[m0 + m] : (m0 + m);
            }
            w2col_group_i16_mn_avx2(tile, g_pm.a16_lin.data() + (size_t)m0 * EH + r_base, masks, asc_w, M, out_tile, dr_loc, dst_stride);
        }
    }
}

void pf_moe_phase2_w2col_scalar(const uint8_t* exp_base, const SliceGeom& G, int n, int ot, int eg0, int eg1,
                                const int* dst_rows, int dst_stride, const float* wptr, float* out_tile) {
    constexpr int NG_EH = EH / 32;
    uint32_t masks[8];
    float rw_loc[8];
    int dr_loc[8];
    for (int eg = eg0; eg < eg1; eg++) {
        const int r_base = eg * 32;
        const int sl = G.slice_of_row(r_base), g_loc = (r_base - G.eh0[sl]) >> 5;
        const int ng_sl = G.ehr[sl] >> 5;
        const uint8_t* w2 = exp_base + G.exp_off[sl] + G.w1qr[sl] + G.w1sr[sl];
        const uint8_t* tile = w2 + ((size_t)ot * ng_sl + g_loc) * W2C_TB;
        if (eg + 1 < eg1) {
            const int nrb = (eg + 1) * 32;
            const int nsl = G.slice_of_row(nrb), ngl = (nrb - G.eh0[nsl]) >> 5;
            const uint8_t* nt = exp_base + G.exp_off[nsl] + G.w1qr[nsl] + G.w1sr[nsl] + ((size_t)ot * (G.ehr[nsl] >> 5) + ngl) * W2C_TB;
            _mm_prefetch((const char*)nt, _MM_HINT_T0);
            _mm_prefetch((const char*)(nt + 64), _MM_HINT_T0);
        }
        for (int m0 = 0; m0 < n; m0 += 8) {
            const int M = std::min(8, n - m0);
            for (int m = 0; m < M; m++) {
                masks[m] = g_pm.amask[(size_t)(m0 + m) * NG_EH + eg];
                rw_loc[m] = wptr[m0 + m];
                dr_loc[m] = dst_rows ? dst_rows[m0 + m] : (m0 + m);
            }
            w2col_group_f32_scalar(tile, g_pm.af_lin.data() + (size_t)m0 * EH + r_base, masks, M, rw_loc, out_tile, dr_loc, dst_stride);
        }
    }
}

__attribute__((noinline, target("avx2,fma,f16c")))
void pf_moe_phase2_avx2(const uint8_t* exp_base, const SliceGeom& G, int n, int o0, int o1,
                        const int* rptr, const float* wptr, float* lat_out) {
    constexpr int NG_EH = EH / 32;
    float outm[8];
    for (int sl = 0; sl < G.R; sl++) {
        const int ehr = G.ehr[sl];
        const uint8_t* sq = exp_base + G.exp_off[sl] + G.w1qr[sl] + G.w1sr[sl];
        const uint8_t* ss = sq + G.w2qr[sl];
        const size_t xoff = (size_t)G.eh0[sl] / 2;
        const size_t soff = (size_t)G.eh0[sl] / 32;
        for (int o = o0; o < o1; o++) {
            const uint8_t* qp = sq + (size_t)o * (ehr / 2);
            const uint8_t* sp = ss + (size_t)o * (ehr / 32);
            for (int m0 = 0; m0 < n; m0 += 8) {
                const int M = std::min(8, n - m0);
                const int16_t* ae0 = g_pm.ae16.data() + (size_t)m0 * (EH / 2) + xoff;
                const int16_t* ao0 = g_pm.ao16.data() + (size_t)m0 * (EH / 2) + xoff;
                const float* asc0 = g_pm.asc.data() + (size_t)m0 * NG_EH + soff;
                row_dot_i16_s_avx2<EH / 2, NG_EH>(qp, sp, ehr / 32, ae0, ao0, asc0, M, outm);
                for (int m = 0; m < M; m++) lat_out[(size_t)rptr[m0 + m] * LAT + o] += wptr[m0 + m] * outm[m];
            }
        }
    }
}

// L2/L3-blocked lossless 15-bit INT16 vpmaddwd prefill over tail cold experts (with scalar fallback)
void run_pf_moe(CpuLane* L, int tid, int NT) {
    const CpuLane::PfMoeJob& J = L->pm_job;
    const int T = J.T;
    const uint8_t* base = L->layers[J.layer];
    const bool use_avx2 = L->use_avx2.load(std::memory_order_relaxed) != 0;
    const bool w2_col = L->w2_col;
    std::chrono::steady_clock::time_point t0;
    if (tid == 0) {
        t0 = std::chrono::steady_clock::now();
        int mx = 0;
        for (int x : J.exps) mx = std::max(mx, J.off[x + 1] - J.off[x]);
        if (mx > g_pm.max_n) g_pm.max_n = mx;
        const int cap_n = std::max(1, g_pm.max_n);
        if (use_avx2) {
            if ((int)g_pm.xsc.size() < T * (LAT / 32)) {
                g_pm.xe16.resize((size_t)T * (LAT / 2));
                g_pm.xo16.resize((size_t)T * (LAT / 2));
                g_pm.xsc.resize((size_t)T * (LAT / 32));
            }
            if ((int)g_pm.pxsc.size() < cap_n * (LAT / 32)) {
                g_pm.pxe16.resize((size_t)cap_n * (LAT / 2));
                g_pm.pxo16.resize((size_t)cap_n * (LAT / 2));
                g_pm.pxsc.resize((size_t)cap_n * (LAT / 32));
            }
            if (w2_col) {
                if ((int)g_pm.a16_lin.size() < cap_n * EH) {
                    g_pm.a16_lin.resize((size_t)cap_n * EH);
                    g_pm.amask.resize((size_t)cap_n * (EH / 32));
                    g_pm.asc.resize((size_t)cap_n * (EH / 32));
                }
            } else if ((int)g_pm.ae16.size() < cap_n * (EH / 2)) {
                g_pm.ae16.resize((size_t)cap_n * (EH / 2));
                g_pm.ao16.resize((size_t)cap_n * (EH / 2));
                g_pm.asc.resize((size_t)cap_n * (EH / 32));
            }
        } else {
            if ((int)g_pm.xef.size() < T * (LAT / 2)) {
                g_pm.xef.resize((size_t)T * (LAT / 2));
                g_pm.xof.resize((size_t)T * (LAT / 2));
            }
            if (w2_col) {
                if ((int)g_pm.af_lin.size() < cap_n * EH) {
                    g_pm.af_lin.resize((size_t)cap_n * EH);
                    g_pm.amask.resize((size_t)cap_n * (EH / 32));
                }
            } else if ((int)g_pm.aef.size() < cap_n * (EH / 2)) {
                g_pm.aef.resize((size_t)cap_n * (EH / 2));
                g_pm.aof.resize((size_t)cap_n * (EH / 2));
            }
        }
        if (w2_col && NT > W2C_NT) {
            const size_t need = (size_t)NT * cap_n * W2C_R;
            if (g_pm.pf_part.size() < need) g_pm.pf_part.resize(need);
        }
    }
    g_bar.wait();

    // Parallel zero of lat_out + parallel input prep
    {
        const int r0 = T * tid / NT, r1 = T * (tid + 1) / NT;
        if (r1 > r0) {
            memset(J.lat_out + (size_t)r0 * LAT, 0, sizeof(float) * (size_t)(r1 - r0) * LAT);
            if (use_avx2) {
                pf_quant_bf16_rows_avx2(J.xlat_bf, r0, r1, g_pm.xe16.data(), g_pm.xo16.data(), g_pm.xsc.data());
            } else {
                for (int t = r0; t < r1; t++) {
                    const uint16_t* xb = J.xlat_bf + (size_t)t * LAT;
                    float* de = g_pm.xef.data() + (size_t)t * (LAT / 2);
                    float* do_ = g_pm.xof.data() + (size_t)t * (LAT / 2);
                    for (int g = 0; g < LAT / 32; g++) {
                        for (int i = 0; i < 16; i++) {
                            uint32_t ue = (uint32_t)xb[g * 32 + 2 * i] << 16;
                            uint32_t uo = (uint32_t)xb[g * 32 + 2 * i + 1] << 16;
                            memcpy(&de[g * 16 + i], &ue, 4);
                            memcpy(&do_[g * 16 + i], &uo, 4);
                        }
                    }
                }
            }
        }
    }
    g_bar.wait();

    constexpr int NG_EH = EH / 32;  // 224
    const int eg0 = NG_EH * tid / NT, eg1 = NG_EH * (tid + 1) / NT;
    const int o0 = LAT * tid / NT, o1 = LAT * (tid + 1) / NT;
    SliceGeom G;
    G.init(L);

    for (size_t ui = 0; ui < J.exps.size(); ui++) {
        const int x = J.exps[ui];
        const int b0 = J.off[x], n = J.off[x + 1] - b0;
        if (n <= 0) continue;
        const int* rptr = J.rows + b0;
        const float* wptr = J.rw + b0;
        const uint8_t* exp_base = base + (size_t)x * EXPB;

        if (use_avx2) {
            const int m_a = n * tid / NT, m_b = n * (tid + 1) / NT;
            for (int m = m_a; m < m_b; m++) {
                const int tr = rptr[m];
                memcpy(g_pm.pxe16.data() + (size_t)m * (LAT / 2), g_pm.xe16.data() + (size_t)tr * (LAT / 2), sizeof(int16_t) * (LAT / 2));
                memcpy(g_pm.pxo16.data() + (size_t)m * (LAT / 2), g_pm.xo16.data() + (size_t)tr * (LAT / 2), sizeof(int16_t) * (LAT / 2));
                memcpy(g_pm.pxsc.data() + (size_t)m * (LAT / 32), g_pm.xsc.data() + (size_t)tr * (LAT / 32), sizeof(float) * (LAT / 32));
            }
            g_bar.wait();
            pf_moe_phase1_avx2(exp_base, G, n, eg0, eg1, w2_col);
        } else {
            const float *xe[8], *xo[8];
            float outm[8];
            for (int eg = eg0; eg < eg1; eg++) {
                const int r_base = eg * 32;
                const int sl = G.slice_of_row(r_base), rl0 = r_base - G.eh0[sl];
                const uint8_t* E1 = exp_base + G.exp_off[sl];
                const size_t w1qr = G.w1qr[sl];
                for (int m0 = 0; m0 < n; m0 += 8) {
                    const int M = std::min(8, n - m0);
                    for (int m = 0; m < M; m++) {
                        xe[m] = g_pm.xef.data() + (size_t)rptr[m0 + m] * (LAT / 2);
                        xo[m] = g_pm.xof.data() + (size_t)rptr[m0 + m] * (LAT / 2);
                    }
                    uint32_t masks[8] = {};
                    for (int p = 0; p < 32; p++) {
                        const int rl = rl0 + p;
                        row_dot_scalar(E1 + (size_t)rl * (LAT / 2), E1 + w1qr + (size_t)rl * (LAT / 32), LAT / 32, xe, xo, M, outm);
                        for (int m = 0; m < M; m++) {
                            const float a = bfr(crelu2(outm[m]));
                            if (w2_col) {
                                g_pm.af_lin[(size_t)(m0 + m) * EH + r_base + p] = a;
                                if (a != 0.f) masks[m] |= (1u << p);
                            } else {
                                const size_t ar = (size_t)(m0 + m) * (EH / 2);
                                if (p & 1) g_pm.aof[ar + eg * 16 + p / 2] = a; else g_pm.aef[ar + eg * 16 + p / 2] = a;
                            }
                        }
                    }
                    if (w2_col) {
                        for (int m = 0; m < M; m++) g_pm.amask[(size_t)(m0 + m) * NG_EH + eg] = masks[m];
                    }
                }
            }
        }

        // Wait for Phase 1; in row-major mode prefetch Phase 2 W2 rows (in W2_COL skip prefetching zero columns!)
        if (w2_col) {
            g_bar.wait();
        } else {
            int pt_sl = 0, pt_o = o0;
            g_bar.wait_touch([&]() -> bool {
                if (pt_sl >= G.R || pt_o >= o1) return false;
                const int ehr = G.ehr[pt_sl];
                const uint8_t* E2 = exp_base + G.exp_off[pt_sl] + G.w1qr[pt_sl] + G.w1sr[pt_sl];
                const char* p = (const char*)(E2 + (size_t)pt_o * (ehr / 2));
                for (int off = 0; off < ehr / 2; off += 64) _mm_prefetch(p + off, _MM_HINT_T0);
                if (++pt_o >= o1) { pt_o = o0; pt_sl++; }
                return true;
            });
        }

        if (w2_col) {
            if (NT <= W2C_NT) {
                for (int ot = tid; ot < W2C_NT; ot += NT) {
                    if (use_avx2) pf_moe_phase2_w2col_avx2(exp_base, G, n, ot, 0, NG_EH, rptr, LAT, wptr, J.lat_out + ot * W2C_R);
                    else pf_moe_phase2_w2col_scalar(exp_base, G, n, ot, 0, NG_EH, rptr, LAT, wptr, J.lat_out + ot * W2C_R);
                }
            } else {
                const int ot = tid % W2C_NT, tr = tid / W2C_NT;
                const int ts = (NT - 1 - ot) / W2C_NT + 1;
                const int te0 = NG_EH * tr / ts, te1 = NG_EH * (tr + 1) / ts;
                const int cap_n = std::max(1, g_pm.max_n);
                float* myp = g_pm.pf_part.data() + (size_t)tid * cap_n * W2C_R;
                memset(myp, 0, sizeof(float) * (size_t)n * W2C_R);
                if (use_avx2) pf_moe_phase2_w2col_avx2(exp_base, G, n, ot, te0, te1, nullptr, W2C_R, wptr, myp);
                else pf_moe_phase2_w2col_scalar(exp_base, G, n, ot, te0, te1, nullptr, W2C_R, wptr, myp);
                g_bar.wait();
                const int mr0 = n * tr / ts, mr1 = n * (tr + 1) / ts;
                for (int m = mr0; m < mr1; m++) {
                    float* dst = J.lat_out + (size_t)rptr[m] * LAT + ot * W2C_R;
                    for (int k = 0; k < ts; k++) {
                        const float* src = g_pm.pf_part.data() + ((size_t)(ot + k * W2C_NT) * cap_n + m) * W2C_R;
                        for (int ri = 0; ri < W2C_R; ri++) dst[ri] += src[ri];
                    }
                }
            }
        } else if (use_avx2) {
            pf_moe_phase2_avx2(exp_base, G, n, o0, o1, rptr, wptr, J.lat_out);
        } else {
            const float *ae[8], *ao[8];
            float outm[8];
            for (int sl = 0; sl < G.R; sl++) {
                const int ehr = G.ehr[sl];
                const uint8_t* sq = exp_base + G.exp_off[sl] + G.w1qr[sl] + G.w1sr[sl];
                const uint8_t* ss = sq + G.w2qr[sl];
                const size_t xoff = (size_t)G.eh0[sl] / 2;
                for (int o = o0; o < o1; o++) {
                    const uint8_t* qp = sq + (size_t)o * (ehr / 2);
                    const uint8_t* sp = ss + (size_t)o * (ehr / 32);
                    for (int m0 = 0; m0 < n; m0 += 8) {
                        const int M = std::min(8, n - m0);
                        for (int m = 0; m < M; m++) {
                            const size_t ar = (size_t)(m0 + m) * (EH / 2) + xoff;
                            ae[m] = g_pm.aef.data() + ar;
                            ao[m] = g_pm.aof.data() + ar;
                        }
                        row_dot_scalar(qp, sp, ehr / 32, ae, ao, M, outm);
                        for (int m = 0; m < M; m++) J.lat_out[(size_t)rptr[m0 + m] * LAT + o] += wptr[m0 + m] * outm[m];
                    }
                }
            }
        }
        g_bar.wait();
    }
    if (tid == 0) {
        const unsigned long long dt_ns =
            (unsigned long long)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
        L->pf_cpu_experts += J.exps.size();
        L->pf_cpu_ns += dt_ns;
        L->last_pf_cpu_ns.store(dt_ns, std::memory_order_release);
    }
}

void lane_main(CpuLane* L, int tid) {
    if (tid < (int)L->cores.size() && L->cores[tid] >= 0) {
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(L->cores[tid], &cs);
        pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
    }
    const int NT = L->nth;
    const int spin_us = L->spin_us;
    const bool shared_cores = L->shared_cores;
    unsigned last = 0, last_pf = 0, last_pm = 0, last_pfm = 0;
    unsigned idle_spins = 0;
    bool idle_sleeping = false;
    auto idle_t0 = std::chrono::steady_clock::now();
    std::vector<float> tmp_o;
    while (!L->quit.load(std::memory_order_relaxed)) {
        const unsigned pms = L->pm_seq.load(std::memory_order_acquire);
        if (pms != last_pm) {
            last_pm = pms;
            idle_spins = 0;
            idle_sleeping = false;
            run_pf_moe(L, tid, NT);
            if (tid == 0) L->pm_done.store(pms, std::memory_order_release);
            continue;
        }
        const unsigned pfms = L->pfm_seq.load(std::memory_order_acquire);
        if (pfms != last_pfm) {
            last_pfm = pfms;
            idle_spins = 0;
            idle_sleeping = false;
            run_pf_merge(L->pfm_job, tid, NT);
            g_bar.wait();
            if (tid == 0) L->pfm_done.store(pfms, std::memory_order_release);
            continue;
        }
        const unsigned ps = L->pf_seq.load(std::memory_order_acquire);
        if (ps != last_pf) {
            last_pf = ps;
            idle_spins = 0;
            idle_sleeping = false;
            run_pf_reduce(L, L->pf_job, tid, NT);
            g_bar.wait();
            if (tid == 0) L->pf_done.store(ps, std::memory_order_release);
            continue;
        }
        unsigned s = L->job->seq;
        if (s == last) {
            if (spin_us <= 0) {
                // Shared-core mode (tp_lane_shared or M5_CPU_SPIN_US=0): never starve co-located GPU TP drivers!
                if (idle_spins < 4u) {
                    sched_yield();
                    idle_spins++;
                } else {
                    std::this_thread::sleep_for(std::chrono::microseconds(200));
                }
            } else if (idle_sleeping) {
                // Stay asleep once idle_t0 exceeded spin_us (avoid re-spinning 4096 pauses between sleeps -> ~0% idle CPU)
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            } else {
                if (idle_spins == 0) idle_t0 = std::chrono::steady_clock::now();
                idle_spins++;
                if ((idle_spins & 4095u) == 0) {
                    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - idle_t0).count();
                    if (us >= spin_us) {
                        idle_sleeping = true;
                        std::this_thread::sleep_for(std::chrono::microseconds(200));
                        continue;
                    }
                }
                _mm_pause();
            }
            continue;
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        last = s;
        idle_spins = 0;
        idle_sleeping = false;
        std::chrono::steady_clock::time_point t0;
        Shared& S = g_sh;
        if (tid == 0) {
            S.T = L->job->T;
            S.layer = L->job->layer;
            S.seq = s;
            const int T = S.T;
            const uint8_t* res = L->resident ? L->resident + (size_t)S.layer * NE : nullptr;
            const int a = L->active.load(std::memory_order_relaxed);
            S.nact = (a > 0 && a < NT) ? a : NT;
            S.avx2_mode = L->use_avx2.load(std::memory_order_relaxed) != 0;
            S.fp32_mode = !S.avx2_mode || (L->use_fp32.load(std::memory_order_relaxed) != 0);
            S.do_verify = S.avx2_mode && !S.fp32_mode && L->verify.load(std::memory_order_relaxed) != 0;
            S.w2_col = L->w2_col;
            const int mode = (L->cpu_skip.load(std::memory_order_relaxed) != 0) ? 1 : (int)L->job->mode;
            unsigned long long ncpu = 0;
            static std::vector<int> slot(NE, -1);
            S.uexp.clear();
            for (auto& v : S.rows) v.clear();
            for (auto& v : S.rw) v.clear();
            int nu = 0;
            const bool defer_ver = (mode == 0 && T > 1 && T <= VMAX && L->ver_ids && L->ver_T && L->deferred_ver.load(std::memory_order_relaxed) != 0);
            if (defer_ver) {
                memcpy(L->ver_ids + (size_t)S.layer * VMAX * TOPK, L->ids, sizeof(int) * (size_t)T * TOPK);
                L->ver_T[S.layer] = T;
            }
            for (int t = 0; t < T; t++)
                for (int k = 0; k < TOPK; k++) {
                    const int e = L->ids[t * TOPK + k];
                    if (!defer_ver && L->counts) {
                        const size_t gi = (size_t)S.layer * NE + e;
                        L->counts[gi] += 1.f;
                        if (L->counts_slow) L->counts_slow[gi] += 1.f;
                    }
                    if (mode == 1 || (L->pflags ? L->pflags[t * TOPK + k] != 0 : (res && res[e]))) continue;
                    ncpu++;
                    if (slot[e] < 0) {
                        slot[e] = nu++;
                        S.uexp.push_back(e);
                        if ((int)S.rows.size() < nu) { S.rows.emplace_back(); S.rw.emplace_back(); }
                    }
                    S.rows[slot[e]].push_back(t);
                    S.rw[slot[e]].push_back(L->wts[t * TOPK + k]);
                }
            L->pairs_cpu += ncpu;
            L->pairs_all += (unsigned long long)T * TOPK;
            if (S.layer == L->nmoe - 1) {
                L->drafter_misses += ncpu;
                L->drafter_total += (unsigned long long)T * TOPK;
            }
            {  // optional routing trace of decode jobs
                static FILE* tf = [] { const char* tp = getenv("M5_ROUTE_TRACE"); return tp ? fopen(tp, "ab") : (FILE*)nullptr; }();
                static unsigned long ntr = 0;
                if (tf && mode == 0 && T <= 8) {
                    int32_t hdr[2] = {S.layer, T};
                    int16_t i16[8 * TOPK];
                    int8_t f8[8 * TOPK];
                    for (int i = 0; i < T * TOPK; i++) {
                        i16[i] = (int16_t)L->ids[i];
                        f8[i] = L->pflags ? L->pflags[i] : (int8_t)(res && res[L->ids[i]] ? 1 : 0);
                    }
                    fwrite(hdr, 4, 2, tf);
                    fwrite(i16, 2, T * TOPK, tf);
                    fwrite(f8, 1, T * TOPK, tf);
                    if ((++ntr & 1023) == 0) fflush(tf);
                }
            }
            for (int e2 : S.uexp) slot[e2] = -1;
            // Zero output slot first, and exit immediately if U0 == 0 (BEFORE any deint/quantization!)
            float* out = L->hb + ((size_t)(s & 1) * (L->R + 1) + L->R) * L->maxn;
            memset(out, 0, sizeof(float) * (size_t)T * LAT);
            const int U0 = (int)S.uexp.size();
            if (U0 == 0) {
                std::atomic_thread_fence(std::memory_order_seq_cst);
                volatile unsigned* f = L->fl + ((size_t)(s & 1) * (L->R + 1) + L->R) * FL_STRIDE;
                *f = s;
                std::atomic_thread_fence(std::memory_order_seq_cst);
                L->jobs_done++;
                g_nexp.store(0, std::memory_order_relaxed);
                g_ready.store(s, std::memory_order_release);
                continue;
            }
            t0 = std::chrono::steady_clock::now();
            S.abase.resize(U0);
            size_t nr = 0;
            for (int u = 0; u < U0; u++) { S.abase[u] = (int)nr; nr += S.rows[u].size(); }
            if (S.fp32_mode) {
                S.xe.resize((size_t)T * LAT / 2);
                S.xo.resize((size_t)T * LAT / 2);
                for (int t = 0; t < T; t++) deint_f32(L->xlat + (size_t)t * LAT, LAT, &S.xe[(size_t)t * LAT / 2], &S.xo[(size_t)t * LAT / 2]);
                if (S.w2_col) {
                    if (S.af_lin.size() < nr * EH) {
                        S.af_lin.resize(nr * EH);
                        S.amask.resize(nr * (EH / 32));
                    }
                } else if (S.ae.size() < nr * EH / 2) { S.ae.resize(nr * EH / 2); S.ao.resize(nr * EH / 2); }
            } else {
                S.xe16.resize((size_t)T * LAT / 2);
                S.xo16.resize((size_t)T * LAT / 2);
                S.xsc.resize((size_t)T * (LAT / 32));
                decode_prep_i16_avx2(L->xlat, T, S.xe16.data(), S.xo16.data(), S.xsc.data());
                if (S.w2_col) {
                    if (S.a16_lin.size() < nr * EH) {
                        S.a16_lin.resize(nr * EH);
                        S.amask.resize(nr * (EH / 32));
                        S.asc.resize(nr * (EH / 32));
                    }
                } else if (S.ae16.size() < nr * EH / 2) {
                    S.ae16.resize(nr * EH / 2);
                    S.ao16.resize(nr * EH / 2);
                    S.asc.resize(nr * (EH / 32));
                }
            }
            if (S.w2_col && S.nact > W2C_NT) {
                const size_t need = (size_t)S.nact * T * W2C_R;
                if (S.col_part.size() < need) S.col_part.resize(need);
            }
            g_nexp.store(U0, std::memory_order_relaxed);
            g_ready.store(s, std::memory_order_release);
        } else {
            unsigned rdy;
            unsigned sp = 0;
            while ((int)((rdy = g_ready.load(std::memory_order_acquire)) - s) < 0) {
                if (shared_cores && (++sp & 63u) == 0) sched_yield();
                else _mm_pause();
            }
            if (rdy != s || g_nexp.load(std::memory_order_relaxed) == 0) continue;
        }

        const int N = S.nact;
        const int U = (int)S.uexp.size();
        const uint8_t* base = L->layers[S.layer];
        const int o0 = tid < N ? LAT * tid / N : 0;
        const int o1 = tid < N ? LAT * (tid + 1) / N : 0;

        // Phase 1: W1 -> crelu2 -> quantized 15-bit int16 (or FP32 / scalar) activations.
        SliceGeom G;
        G.init(L);
        if (tid < N) {
            constexpr int NG_EH = EH / 32;  // 224
            const long total_g = (long)U * NG_EH;
            const long g0 = total_g * tid / N, g1 = total_g * (tid + 1) / N;
            if (!S.avx2_mode) {
                if (S.w2_col) decode_phase1_w2col_scalar(base, G, S, g0, g1);
                else decode_phase1_scalar(base, G, S, g0, g1);
            } else if (!S.fp32_mode) decode_phase1_i16_avx2(base, G, S, g0, g1);
            else decode_phase1_f32_avx2(base, G, S, g0, g1);
        }

        // Phase 1 barrier: in row-major mode pre-touch W2 rows; in W2_COL avoid touching zero columns!
        if (S.w2_col) {
            g_bar.wait();
        } else {
            int pt_u = 0, pt_sl = 0, pt_o = o0;
            g_bar.wait_touch([&]() -> bool {
                if (tid >= N || pt_u >= U) return false;
                const int ehr = G.ehr[pt_sl];
                const uint8_t* E2 = base + (size_t)S.uexp[pt_u] * EXPB + G.exp_off[pt_sl] + G.w1qr[pt_sl] + G.w1sr[pt_sl];
                const char* p = (const char*)(E2 + (size_t)pt_o * (ehr / 2));
                for (int off = 0; off < ehr / 2; off += 64) _mm_prefetch(p + off, _MM_HINT_T0);
                if (++pt_o >= o1) {
                    pt_o = o0;
                    if (++pt_sl >= G.R) { pt_sl = 0; pt_u++; }
                }
                return true;
            });
        }

        // Phase 2: y = W2 a, weighted into the latent output.
        if (S.w2_col) {
            float* out = L->hb + ((size_t)(s & 1) * (L->R + 1) + L->R) * L->maxn;
            const long total_ug = (long)U * (EH / 32);
            if (N <= W2C_NT) {
                if (tid < N) {
                    for (int ot = tid; ot < W2C_NT; ot += N) {
                        if (!S.avx2_mode) decode_phase2_w2col_scalar(base, G, S, ot, 0, total_ug, out + ot * W2C_R, LAT);
                        else if (!S.fp32_mode) decode_phase2_w2col_i16_avx2(base, G, S, ot, 0, total_ug, out + ot * W2C_R, LAT);
                        else decode_phase2_w2col_f32_avx2(base, G, S, ot, 0, total_ug, out + ot * W2C_R, LAT);
                    }
                }
                g_bar.wait();
            } else {
                if (tid < N) {
                    const int ot = tid % W2C_NT, tr = tid / W2C_NT;
                    const int ts = (N - 1 - ot) / W2C_NT + 1;
                    const long ug0 = total_ug * tr / ts, ug1 = total_ug * (tr + 1) / ts;
                    float* dst = (tr == 0) ? (out + ot * W2C_R) : (S.col_part.data() + (size_t)tid * S.T * W2C_R);
                    const int dst_stride = (tr == 0) ? LAT : W2C_R;
                    if (tr > 0) memset(dst, 0, sizeof(float) * (size_t)S.T * W2C_R);
                    if (!S.avx2_mode) decode_phase2_w2col_scalar(base, G, S, ot, ug0, ug1, dst, dst_stride);
                    else if (!S.fp32_mode) decode_phase2_w2col_i16_avx2(base, G, S, ot, ug0, ug1, dst, dst_stride);
                    else decode_phase2_w2col_f32_avx2(base, G, S, ot, ug0, ug1, dst, dst_stride);
                }
                g_bar.wait();
                if (tid < W2C_NT) {
                    const int ot = tid;
                    const int ts = (N - 1 - ot) / W2C_NT + 1;
                    for (int k = 1; k < ts; k++) {
                        const float* src = S.col_part.data() + (size_t)(ot + k * W2C_NT) * S.T * W2C_R;
                        for (int t = 0; t < S.T; t++) {
                            float* dst = out + (size_t)t * LAT + ot * W2C_R;
                            const float* sp = src + (size_t)t * W2C_R;
                            for (int ri = 0; ri < W2C_R; ri++) dst[ri] += sp[ri];
                        }
                    }
                }
                g_bar.wait();
            }
        } else {
            if (tid < N) {
                float* out = L->hb + ((size_t)(s & 1) * (L->R + 1) + L->R) * L->maxn;
                const int no = o1 - o0;
                if ((int)tmp_o.size() < no * 8) tmp_o.resize((size_t)no * 8);
                if (!S.avx2_mode) decode_phase2_scalar(base, G, S, o0, no, tmp_o, out);
                else if (!S.fp32_mode) decode_phase2_i16_avx2(base, G, S, o0, no, tmp_o, out);
                else decode_phase2_f32_avx2(base, G, S, o0, no, tmp_o, out);
            }
            g_bar.wait();
        }
        if (tid == 0) {
            float* out = L->hb + ((size_t)(s & 1) * (L->R + 1) + L->R) * L->maxn;
            if (S.do_verify) run_fp32_verify_avx2(L, S, out);
            std::atomic_thread_fence(std::memory_order_seq_cst);
            volatile unsigned* f = L->fl + ((size_t)(s & 1) * (L->R + 1) + L->R) * FL_STRIDE;
            *f = s;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            L->jobs_done++;
            L->experts_done += U;
            L->ns_busy += (unsigned long long)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
        }
    }
}
}  // namespace

void CpuLane::reduce_pf(void* const* in, void* out, int R_, size_t n, bool bf16, const float* add_f32) {
    pf_job = {in, out, add_f32, R_, n, bf16};
    if (th.empty()) {
        run_pf_reduce(this, pf_job, 0, 1);
        return;
    }
    const unsigned next = pf_seq.load(std::memory_order_relaxed) + 1u;
    pf_seq.store(next, std::memory_order_release);
    while (pf_done.load(std::memory_order_acquire) != next) {
        if (shared_cores) sched_yield();
        else _mm_pause();
    }
}
void CpuLane::merge_pf(void* const* in, int* sel_out, int* nsel_out, int tc, int R_, int det) {
    pfm_job = {in, sel_out, nsel_out, tc, R_, det};
    if (th.empty()) {
        run_pf_merge(pfm_job, 0, 1);
        return;
    }
    const unsigned next = pfm_seq.load(std::memory_order_relaxed) + 1u;
    pfm_seq.store(next, std::memory_order_release);
    while (pfm_done.load(std::memory_order_acquire) != next) {
        if (shared_cores) sched_yield();
        else _mm_pause();
    }
}
void CpuLane::start_pf_moe(int layer, int T, const uint16_t* xlat_bf, float* lat_out,
                           std::vector<int>&& exps, const std::vector<int>& off, const int* rows, const float* rw) {
    pm_job.layer = layer;
    pm_job.T = T;
    pm_job.xlat_bf = xlat_bf;
    pm_job.lat_out = lat_out;
    pm_job.exps = std::move(exps);
    pm_job.off = off;
    pm_job.rows = rows;
    pm_job.rw = rw;
    if (th.empty()) {
        run_pf_moe(this, 0, 1);
        return;
    }
    const unsigned next = pm_seq.load(std::memory_order_relaxed) + 1u;
    pm_seq.store(next, std::memory_order_release);
}
void CpuLane::wait_pf_moe() {
    if (th.empty()) return;
    const unsigned target = pm_seq.load(std::memory_order_relaxed);
    while (pm_done.load(std::memory_order_acquire) != target) {
        if (shared_cores) sched_yield();
        else _mm_pause();
    }
}
void CpuLane::start() {
    use_avx2 = cpu_use_avx2() ? 1 : 0;
    use_fp32 = getenv("M5_CPU_FP32") && atoi(getenv("M5_CPU_FP32")) != 0 ? 1 : 0;
    verify = getenv("M5_CPU_VERIFY") && atoi(getenv("M5_CPU_VERIFY")) != 0 ? 1 : 0;
    cpu_skip = getenv("M5_CPU_SKIP") && atoi(getenv("M5_CPU_SKIP")) != 0 ? 1 : 0;
    if (nth <= 0) return;
    if (!use_avx2.load(std::memory_order_relaxed)) {
        fprintf(stderr, "[m5] CPU lane running in portable scalar fallback (%s)\n", cpu_isa_name());
    }
    g_bar.n = nth;
    g_bar.yield_mode = shared_cores || (spin_us <= 0);
    quit = false;
    for (int i = 0; i < nth; i++) th.emplace_back(lane_main, this, i);
}
void CpuLane::stop() {
    quit = true;
    for (auto& t : th) if (t.joinable()) t.join();
    th.clear();
}

// ---------------------------------------------------------------- Runtime CPUID & ISA Dispatch

bool cpu_has_avx2_fma_f16c() {
#if defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__) || defined(__clang__)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
#else
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return false;
    const bool has_fma = (ecx & (1u << 12)) != 0;
    const bool has_f16c = (ecx & (1u << 29)) != 0;
    const bool has_osxsave = (ecx & (1u << 27)) != 0;
    if (!has_fma || !has_f16c || !has_osxsave) return false;
    unsigned eax7 = 0, ebx7 = 0, ecx7 = 0, edx7 = 0;
    if (!__get_cpuid_count(7, 0, &eax7, &ebx7, &ecx7, &edx7)) return false;
    return (ebx7 & (1u << 5)) != 0;  // AVX2
#endif
#else
    return false;
#endif
}

bool cpu_use_avx2() {
    const char* isa = getenv("M5_CPU_ISA");
    if (isa && *isa) {
        if (strcmp(isa, "scalar") == 0) return false;
        if (strcmp(isa, "avx2") == 0) {
            if (!cpu_has_avx2_fma_f16c()) {
                fprintf(stderr, "[m5] WARNING: M5_CPU_ISA=avx2 requested but CPU lacks AVX2+FMA+F16C; falling back to scalar\n");
                return false;
            }
            return true;
        }
    }
    return cpu_has_avx2_fma_f16c();
}

const char* cpu_isa_name() {
    if (!cpu_use_avx2()) {
        const char* isa = getenv("M5_CPU_ISA");
        return (isa && strcmp(isa, "scalar") == 0) ? "scalar (M5_CPU_ISA=scalar)" : "scalar (no AVX2+FMA+F16C)";
    }
    return (getenv("M5_CPU_FP32") && atoi(getenv("M5_CPU_FP32")) != 0) ? "avx2-fp32" : "avx2-int16";
}

// Synthetic MXFP4 slice parity unit-test helper: tests INT16 vpmaddwd (AVX2) vs FP32 (AVX2) vs exact scalar
// across all 16 E2M1 codes and UE8M0 edge codes (including e=0 subnormal 2^-127 and e=254 max finite).
bool m5_cpu_slice_ref_test(double* out_i16_rel, double* out_f32_rel) {
    constexpr int K = LAT;
    constexpr int NG = K / 32;
    constexpr int M = 4;
    std::vector<uint8_t> q((size_t)NG * 16), sc(NG);
    uint32_t rng = 0x12345678u;
    auto nxt = [&]() -> uint32_t { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
    for (int g = 0; g < NG; g++) {
        for (int i = 0; i < 16; i++) q[g * 16 + i] = (uint8_t)nxt();
        // Include realistic exponents around 120..132 plus explicit edge code e=0 (subnormal 2^-127)
        sc[g] = (g == 0) ? 0u : (uint8_t)(120 + (nxt() % 13));
    }
    std::vector<float> x_raw((size_t)M * K);
    std::vector<float> xe((size_t)M * (K / 2)), xo((size_t)M * (K / 2));
    for (int m = 0; m < M; m++) {
        for (int k = 0; k < K; k++) {
            float v = ((int)(nxt() % 2001) - 1000) * 0.0035f;
            x_raw[(size_t)m * K + k] = v;
        }
        deint_f32(&x_raw[(size_t)m * K], K, &xe[(size_t)m * (K / 2)], &xo[(size_t)m * (K / 2)]);
    }
    const float *xep[M], *xop[M];
    for (int m = 0; m < M; m++) { xep[m] = &xe[(size_t)m * (K / 2)]; xop[m] = &xo[(size_t)m * (K / 2)]; }
    float y_scalar[M] = {};
    row_dot_scalar(q.data(), sc.data(), NG, xep, xop, M, y_scalar);

    // Also test e=254 max finite exponent with scaled-down inputs (verifies no overflow / NaN)
    {
        std::vector<uint8_t> qhi(16, 0x77u), schi(1, 254u);
        std::vector<float> xehi(16, 1e-38f), xohi(16, 1e-38f);
        const float *pe1[1] = {xehi.data()}, *po1[1] = {xohi.data()};
        float yhi = 0.f;
        row_dot_scalar(qhi.data(), schi.data(), 1, pe1, po1, 1, &yhi);
        if (!std::isfinite(yhi) || yhi <= 0.f) return false;
    }

    double i16_rel = 0.0, f32_rel = 0.0;
    if (cpu_has_avx2_fma_f16c()) {
        std::vector<int16_t> xe16((size_t)M * (K / 2)), xo16((size_t)M * (K / 2));
        std::vector<float> xsc((size_t)M * NG);
        decode_prep_i16_avx2(x_raw.data(), M, xe16.data(), xo16.data(), xsc.data());
        const int16_t *xe16p[M], *xo16p[M];
        const float* xscp[M];
        for (int m = 0; m < M; m++) {
            xe16p[m] = &xe16[(size_t)m * (K / 2)];
            xo16p[m] = &xo16[(size_t)m * (K / 2)];
            xscp[m] = &xsc[(size_t)m * NG];
        }
        float y_i16[M] = {}, y_f32[M] = {};
        // Call via dedicated noinline *_avx2 helper so baseline m5_cpu_slice_ref_test has 0 VEX/EVEX!
        struct Helper {
            static __attribute__((noinline, target("avx2,fma,f16c"))) void eval_avx2(
                const uint8_t* q_, const uint8_t* s_, int ng_,
                const int16_t* const* xe16_, const int16_t* const* xo16_, const float* const* xsc_,
                const float* const* xef_, const float* const* xof_, int M_, float* yi16, float* yf32) {
                row_dot_i16_avx2(q_, s_, ng_, xe16_, xo16_, xsc_, M_, yi16);
                row_dot_f32_avx2(q_, s_, ng_, xef_, xof_, M_, yf32);
            }
        };
        Helper::eval_avx2(q.data(), sc.data(), NG, xe16p, xo16p, xscp, xep, xop, M, y_i16, y_f32);
        double d16 = 0.0, d32 = 0.0, ref2 = 0.0;
        for (int m = 0; m < M; m++) {
            d16 += ((double)y_i16[m] - y_scalar[m]) * ((double)y_i16[m] - y_scalar[m]);
            d32 += ((double)y_f32[m] - y_scalar[m]) * ((double)y_f32[m] - y_scalar[m]);
            ref2 += (double)y_scalar[m] * y_scalar[m];
        }
        i16_rel = ref2 > 1e-12 ? std::sqrt(d16 / ref2) : 0.0;
        f32_rel = ref2 > 1e-12 ? std::sqrt(d32 / ref2) : 0.0;
        if (i16_rel > 2e-4 || f32_rel > 1e-5) return false;
    }
    if (out_i16_rel) *out_i16_rel = i16_rel;
    if (out_f32_rel) *out_f32_rel = f32_rel;
    return true;
}

// Baseline x86-64 (0 AVX2) repacker: converts one rank's W2 slice [LAT][eh0..eh0+ehr) from row-major MXFP4
// into column-major W2_COL tiles [W2C_NT=12][ehr/32][2176 B] (exact 0 extra bytes, 1 cache line per column).
void repack_w2_slice_to_col(const uint8_t* w2q_full, const uint8_t* w2s_full, int eh0, int ehr, uint8_t* dst) {
    const int ng_sl = ehr >> 5;
    const int g0 = eh0 >> 5;
    for (int ot = 0; ot < W2C_NT; ot++) {
        const int r0 = ot * W2C_R;
        for (int g = 0; g < ng_sl; g++) {
            uint8_t* tile = dst + ((size_t)ot * ng_sl + g) * W2C_TB;
            const int cg = g0 + g;
            const size_t byte_c0 = (size_t)(eh0 + (g << 5)) >> 1;
            for (int ri = 0; ri < W2C_R; ri++) tile[ri] = w2s_full[(size_t)(r0 + ri) * (EH / 32) + cg];
            for (int half = 0; half < 2; half++) {
                const int rb = r0 + (half << 6);
                const int h_off = 128 + (half << 5);
                for (int sub = 0; sub < 32; sub++) {
                    const uint8_t* p_lo = w2q_full + (size_t)(rb + sub) * (EH / 2) + byte_c0;
                    const uint8_t* p_hi = w2q_full + (size_t)(rb + 32 + sub) * (EH / 2) + byte_c0;
                    for (int p = 0; p < 16; p++) {
                        const uint8_t blo = p_lo[p], bhi = p_hi[p];
                        tile[h_off + ((2 * p) << 6) + sub]     = (uint8_t)((blo & 0x0fu) | ((bhi & 0x0fu) << 4));
                        tile[h_off + ((2 * p + 1) << 6) + sub] = (uint8_t)((blo >> 4)    | (bhi & 0xf0u));
                    }
                }
            }
        }
    }
}

// Synthetic W2_COL parity unit-test helper: tests repack_w2_slice_to_col + column-major zero-skipping
// (scalar, AVX2 FP32, AVX2 INT16 M=1 & M=4) against row-major exact scalar across heterogeneous TP slices,
// ~80% zero CReLU^2 sparsity, dense groups, and UE8M0 edge code e=0 (subnormal 2^-127).
bool m5_cpu_w2col_ref_test(double* out_i16_rel, double* out_f32_rel, double* out_sc_rel) {
    constexpr int M = 4;
    constexpr int NG = EH / 32;
    std::vector<uint8_t> w2q((size_t)LAT * (EH / 2)), w2s((size_t)LAT * NG);
    uint32_t rng = 0x51a7c0deu;
    auto nxt = [&]() -> uint32_t { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
    for (size_t i = 0; i < w2q.size(); i++) w2q[i] = (uint8_t)nxt();
    for (int r = 0; r < LAT; r++) {
        for (int g = 0; g < NG; g++) {
            w2s[(size_t)r * NG + g] = (g == 0 && (r & 7) == 0) ? 0u : (uint8_t)(121 + (nxt() % 11));
        }
    }
    // Heterogeneous TP=4 slices (2432, 2432, 1152, 1152 -> sum == 7168)
    const int ehr_sl[4] = {2432, 2432, 1152, 1152};
    int eh0_sl[4] = {};
    size_t sl_off[4] = {};
    std::vector<uint8_t> packed_col((size_t)LAT * (EH / 2) + (size_t)LAT * NG);
    {
        int o = 0;
        size_t bo = 0;
        for (int s = 0; s < 4; s++) {
            eh0_sl[s] = o;
            sl_off[s] = bo;
            repack_w2_slice_to_col(w2q.data(), w2s.data(), o, ehr_sl[s], packed_col.data() + bo);
            o += ehr_sl[s];
            bo += w2qr_of(ehr_sl[s]) + w2sr_of(ehr_sl[s]);
        }
        if (o != EH || bo != packed_col.size()) return false;
    }
    // Activations: realistic ~80% CReLU^2 zeros + 1 fully dense group (g=1) + 1 all-zero group (g=2) + edge group (g=0)
    std::vector<float> a_lin((size_t)M * EH, 0.f);
    std::vector<float> ae((size_t)M * (EH / 2)), ao((size_t)M * (EH / 2));
    std::vector<uint32_t> masks_all((size_t)M * NG, 0u);
    const float rw[M] = {0.75f, 1.15f, 0.42f, 0.91f};
    for (int m = 0; m < M; m++) {
        for (int g = 0; g < NG; g++) {
            if (g == 2) continue;  // all-zero group
            for (int c = 0; c < 32; c++) {
                const bool keep = (g == 0 || g == 1) ? true : ((nxt() % 5u) == 0u);
                if (!keep) continue;
                const float v = bfr((float)(1 + (nxt() % 400)) * 0.01f);
                a_lin[(size_t)m * EH + g * 32 + c] = v;
                if (v != 0.f) masks_all[(size_t)m * NG + g] |= (1u << c);
            }
        }
        deint_f32(a_lin.data() + (size_t)m * EH, EH, ae.data() + (size_t)m * (EH / 2), ao.data() + (size_t)m * (EH / 2));
    }
    // Reference: exact row-major scalar
    std::vector<float> y_ref((size_t)M * LAT, 0.f);
    const float *aep[M], *aop[M];
    for (int m = 0; m < M; m++) { aep[m] = ae.data() + (size_t)m * (EH / 2); aop[m] = ao.data() + (size_t)m * (EH / 2); }
    for (int r = 0; r < LAT; r++) {
        float outm[M];
        row_dot_scalar(w2q.data() + (size_t)r * (EH / 2), w2s.data() + (size_t)r * NG, NG, aep, aop, M, outm);
        for (int m = 0; m < M; m++) y_ref[(size_t)m * LAT + r] = rw[m] * outm[m];
    }
    // W2_COL scalar evaluation
    std::vector<float> y_sc((size_t)M * LAT, 0.f);
    const int dr_all[M] = {0, 1, 2, 3};
    for (int sl = 0; sl < 4; sl++) {
        const int ng_sl = ehr_sl[sl] >> 5;
        const uint8_t* w2 = packed_col.data() + sl_off[sl];
        for (int ot = 0; ot < W2C_NT; ot++) {
            for (int gl = 0; gl < ng_sl; gl++) {
                const int g = (eh0_sl[sl] >> 5) + gl;
                uint32_t mks[M];
                for (int m = 0; m < M; m++) mks[m] = masks_all[(size_t)m * NG + g];
                const uint8_t* tile = w2 + ((size_t)ot * ng_sl + gl) * W2C_TB;
                w2col_group_f32_scalar(tile, a_lin.data() + g * 32, mks, M, rw, y_sc.data() + ot * W2C_R, dr_all, LAT);
            }
        }
    }
    auto rel_err = [&](const std::vector<float>& y) {
        double d2 = 0.0, r2 = 0.0;
        for (size_t i = 0; i < y_ref.size(); i++) {
            const double d = (double)y[i] - (double)y_ref[i];
            d2 += d * d;
            r2 += (double)y_ref[i] * y_ref[i];
        }
        return r2 > 1e-12 ? std::sqrt(d2 / r2) : 0.0;
    };
    const double sc_rel = rel_err(y_sc);
    if (sc_rel > 1e-5) return false;

    double i16_rel = 0.0, f32_rel = 0.0;
    if (cpu_has_avx2_fma_f16c()) {
        struct Helper {
            static __attribute__((noinline, target("avx2,fma,f16c"))) void eval_avx2(
                const uint8_t* packed, const int* eh0s, const int* ehrs, const size_t* offs,
                const float* alin, const uint32_t* mks_all, const float* rw_,
                float* y_i16_m1, float* y_i16_mn, float* y_f32) {
                std::vector<int16_t> a16((size_t)M * EH);
                std::vector<float> asc((size_t)M * NG);
                std::vector<uint32_t> m16((size_t)M * NG);
                for (int m = 0; m < M; m++)
                    for (int g = 0; g < NG; g++)
                        quant32_lin_i16_avx2(alin + (size_t)m * EH + g * 32, a16.data() + (size_t)m * EH + g * 32,
                                             asc.data() + (size_t)m * NG + g, m16.data() + (size_t)m * NG + g);
                const int dr[M] = {0, 1, 2, 3};
                for (int sl = 0; sl < 4; sl++) {
                    const int ng_sl = ehrs[sl] >> 5;
                    const uint8_t* w2 = packed + offs[sl];
                    for (int ot = 0; ot < W2C_NT; ot++) {
                        for (int gl = 0; gl < ng_sl; gl++) {
                            const int g = (eh0s[sl] >> 5) + gl;
                            const uint8_t* tile = w2 + ((size_t)ot * ng_sl + gl) * W2C_TB;
                            uint32_t mk_f[M], mk_i[M];
                            float scw[M];
                            for (int m = 0; m < M; m++) {
                                mk_f[m] = mks_all[(size_t)m * NG + g];
                                mk_i[m] = m16[(size_t)m * NG + g];
                                scw[m] = rw_[m] * asc[(size_t)m * NG + g];
                                if (mk_i[m])
                                    w2col_group_i16_m1_avx2(tile, a16.data() + (size_t)m * EH + g * 32, mk_i[m], scw[m],
                                                            y_i16_m1 + (size_t)m * LAT + ot * W2C_R);
                            }
                            w2col_group_i16_mn_avx2(tile, a16.data() + g * 32, mk_i, scw, M, y_i16_mn + ot * W2C_R, dr, LAT);
                            w2col_group_f32_avx2(tile, alin + g * 32, mk_f, M, rw_, y_f32 + ot * W2C_R, dr, LAT);
                        }
                    }
                }
            }
        };
        std::vector<float> y_i16_m1((size_t)M * LAT, 0.f), y_i16_mn((size_t)M * LAT, 0.f), y_f32((size_t)M * LAT, 0.f);
        Helper::eval_avx2(packed_col.data(), eh0_sl, ehr_sl, sl_off, a_lin.data(), masks_all.data(), rw,
                          y_i16_m1.data(), y_i16_mn.data(), y_f32.data());
        i16_rel = std::max(rel_err(y_i16_m1), rel_err(y_i16_mn));
        f32_rel = rel_err(y_f32);
        if (i16_rel > 2e-4 || f32_rel > 1e-5) return false;
    }
    if (out_i16_rel) *out_i16_rel = i16_rel;
    if (out_f32_rel) *out_f32_rel = f32_rel;
    if (out_sc_rel) *out_sc_rel = sc_rel;
    return true;
}

// ---------------------------------------------------------------- Topology-aware CPU core pinning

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

    m.phys_cores = (int)phys.size();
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

    // 1. OS / HTTP / background planner cores: on Intel Hybrid, place on E-cores first (0 P-cores lost!).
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
    if (!m.os_cpus.empty()) m.admit_cpu = m.os_cpus.back();

    int rem_p = 0;
    for (size_t pi : p_idx) if (!used_phys[pi]) rem_p++;

    // 2. GPU TP rank threads (ngpu threads): strictly on P-cores (never E-cores).
    const int ng = std::max(1, ngpu);
    if (rem_p >= ng + 12) {
        for (int r = 0; r < ng; r++) {
            const int pi = take_balanced_p(rr);
            if (pi >= 0) m.tp_cpus.push_back(phys[pi].primary);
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
            if (r < (int)p_sibs.size()) m.tp_cpus.push_back(p_sibs[r]);
            else if (!hybrid && !m.os_cpus.empty()) m.tp_cpus.push_back(m.os_cpus[r % m.os_cpus.size()]);
            else if (!p_idx.empty()) m.tp_cpus.push_back(phys[p_idx[r % p_idx.size()]].primary);
            else if (!m.os_cpus.empty()) m.tp_cpus.push_back(m.os_cpus[r % m.os_cpus.size()]);
        }
    }

    // 3. CPU cold-expert lane workers: 1 thread per remaining physical P-core (balanced across L3/CCD domains).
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

    const int auto_cap = (m.sockets > 1) ? 48 : 32;
    const int n_avail = (int)cand_lane.size();
    const int n_lane = (req_lane_threads > 0) ? std::min(req_lane_threads, n_avail) : std::min(n_avail, auto_cap);
    m.lane_cpus.assign(cand_lane.begin(), cand_lane.begin() + std::max(0, n_lane));
    std::sort(m.lane_cpus.begin(), m.lane_cpus.end());
    if (m.admit_cpu < 0 && !cand_lane.empty()) m.admit_cpu = cand_lane.back();

    // 4. Shared-core spin auto-disable detection (tp_lane_shared -> default_spin_us = 0):
    // True whenever any TP rank thread shares a logical CPU or physical (pkg, core) with any lane worker.
    std::set<int> lane_logical(m.lane_cpus.begin(), m.lane_cpus.end());
    std::set<std::pair<int, int>> lane_phys_set;
    for (int c : m.lane_cpus) {
        auto it = cpu_to_phys.find(c);
        if (it != cpu_to_phys.end()) lane_phys_set.insert(it->second);
    }
    m.tp_lane_shared = false;
    for (int c : m.tp_cpus) {
        if (lane_logical.count(c)) { m.tp_lane_shared = true; break; }
        auto it = cpu_to_phys.find(c);
        if (it != cpu_to_phys.end() && lane_phys_set.count(it->second)) { m.tp_lane_shared = true; break; }
    }
    m.default_spin_us = m.tp_lane_shared ? 0 : 3000;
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

    const bool allow_ecores = getenv("M5_CPU_ECORES") && atoi(getenv("M5_CPU_ECORES")) != 0;
    const bool allow_smt = getenv("M5_CPU_SMT") && atoi(getenv("M5_CPU_SMT")) != 0;
    if (os_reserve < 0) {
        if (const char* v = getenv("M5_OS_CPUS"); v && *v) os_reserve = atoi(v);
        else if (const char* v2 = getenv("M5_OS_CORES"); v2 && *v2) os_reserve = atoi(v2);
    }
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
    for (int c : cpus) if (c >= 0 && c < CPU_SETSIZE) CPU_SET(c, &cs);
    return pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs) == 0;
}
}  // namespace m5
