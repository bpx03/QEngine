// CPU check of the Mistral 5 engine's column layouts of w2 and of its 4-bit head screen; compiles the engine's own device
// headers with the CUDA names below. Build: g++ -std=c++20 -O2 -w -I src tests/mistral5_layout_unit.cpp -o /tmp/m5l && /tmp/m5l (or ctest)
// 1. Both column forms and the 4-bit fragment tiles, packed by the loader's kernels, hold the codes and scales of the source rows; the prefill's selectors lie in the order of its activations.
// 2. The screen's bound is never below the exact logit, and screen, threshold and candidates give the argmax of the exact head,
//    with inputs aimed at the rounding error of a row, equal rows and rows that differ in one bit.
// 3. The prefill's small arithmetic (review 3): int16 partials with NaN, Inf, zeros and the largest values (M1); the change of unit of the INT8 sums
//    against exact arithmetic up to 2^28 (M2); a Config with gdp8 = false alone runs no lossy step (L1); the first gathered position (L2).
// 4. Steps with several rows (review 4): places of the rows (L4), the list of a commit (M3). Batches (review 5): sizes of steps and passes.
// 5. The noise of the sampler (M7a).
// 6. The split K/V cache: every position has one place on one card, places grow with the position, the cards fill evenly and card 1 never holds more than another.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>
using std::min; using std::max;
typedef unsigned long long u64; typedef unsigned short bf16;
#define DI inline
#define HD
#define __global__
#define __shared__ static
#define __constant__ static const
#define __grid_constant__
#define __launch_bounds__(...)
struct D3 { int x = 0, y = 0, z = 1; };
static D3 blockIdx, blockDim, threadIdx, gridDim;
struct uint2 { unsigned x, y; };
struct uint4 { unsigned x, y, z, w; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
struct __half { unsigned short v; };
static unsigned __float_as_uint(float f) { unsigned u; memcpy(&u, &f, 4); return u; }
static float __uint_as_float(unsigned u) { float f; memcpy(&f, &u, 4); return f; }
static float __int_as_float(int u) { float f; memcpy(&f, &u, 4); return f; }
static int __float2int_rn(float f) { return (int)lrintf(f); }
float rsqrtf(float f) { return 1.f / sqrtf(f); }
static uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) { return {x, y, z, w}; }
static float2 make_float2(float x, float y) { return {x, y}; }
static float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
template <class T> static T __ldcs(const T* p) { return *p; }
// never run here, only named by the kernels in the same headers
static void __syncthreads() {}
static void __syncwarp() {}
static void __threadfence() {}
static void __trap() {}
static float __shfl_xor_sync(unsigned, float v, int) { return v; }
static int __shfl_xor_sync(unsigned, int v, int) { return v; }
static unsigned __ballot_sync(unsigned, bool b) { return b; }
static int __popc(unsigned v) { return __builtin_popcount(v); }
static unsigned __byte_perm(unsigned a, unsigned b, unsigned s) { const u64 v = (u64)b << 32 | a; unsigned r = 0; for (int i = 0; i < 4; i++) r |= (unsigned)(v >> (8 * (s >> (4 * i) & 7)) & 255u) << (8 * i); return r; }
static __half __float2half_rn(float) { return {}; }
static unsigned atomicAdd(unsigned*, unsigned) { return 0; }
static unsigned atomicCAS(unsigned*, unsigned, unsigned) { return 0; }
#include "models/mistral5/engine.h"
#include "models/mistral5/step_plan.h"
#include "models/mistral5/sample_rule.h"
#include "models/mistral5/kv_split.h"
#include "models/mistral5/capi_archive.h"
using namespace m5;
enum { I8 = 0, F8 = 1, F4 = 2, BF = 3 };                 // as in kernels.cuh
enum { E_RAW = 0, E_CONV = 1, E_ACT = 2 };
enum { IN_RAW = 0, IN_RMS = 1, IN_LN = 2, IN_HEAD = 3 };
constexpr int RS = 3088, SSS = 128, ISS = 16;
#include "models/mistral5/kernels/format.cuh"
#include "models/mistral5/kernels/step_jobs.cuh"
#include "models/mistral5/kernels/step_gemv.cuh"
#include "models/mistral5/kernels/step_gemv_col.cuh"
#include "models/mistral5/kernels/load_pack.cuh"
// the prefill GEMMs: only their small helpers are run, the kernels are templates that stay uninstantiated
#undef __shared__
#define __shared__
#define __align__(x)
static unsigned __cvta_generic_to_shared(const void*) { return 0; }
static unsigned __shfl_xor_sync(unsigned, unsigned v, int) { return v; }
static unsigned __shfl_sync(unsigned, unsigned v, int) { return v; }
static int __syncthreads_or(int v) { return v; }
static int __any_sync(unsigned, bool b) { return b; }
static float __saturatef(float f) { return f; }
static uint2 make_uint2(unsigned x, unsigned y) { return {x, y}; }
constexpr int LATR_C = LAT / NG, GOR = GHC * GV;         // as in kernels.cuh
constexpr int DR = 512, DT8 = 8 * DR / 2 + 8 * DR / 32 * 2;   // as in drafter.cuh
constexpr bool XTAB = ng_pick(true, false, false, false);    // as in kernels/moe_tab.cuh: one card finds its experts through the table of places
#include "models/mistral5/kernels/prefill_gemm.cuh"
#include "models/mistral5/kernels/prefill_gemm8.cuh"
#include "models/mistral5/step_vram.cuh"
static long bad = 0, ok = 0;
static void chk(bool c, const char* w) { static std::map<std::string, int> seen; if (c) ok++; else if (bad++, seen[w]++ < 2) printf("MISMATCH %s\n", w); }
static void part(const char* name) { static long o = 0, b = 0; printf("%s: ok %ld bad %ld\n", name, ok - o, bad - b); o = ok, b = bad; }   // since the last call
static std::mt19937 rng(7);
template <class F> static void all(u64 n, int T, F f) { blockDim.x = T; for (u64 i = 0; i < (n + T - 1) / T; i++) for (int t = 0; t < T; t++) blockIdx.x = (int)i, threadIdx.x = t, f(); }
static float v8(unsigned c) { const int e = (c >> 3) & 15, m = c & 7; const float a = e ? ldexpf(1 + m / 8.f, e - 7) : ldexpf(m / 8.f, -6); return c & 128 ? -a : a; }
static float v4(unsigned c) { const int e = (c >> 1) & 3, m = c & 1; const float a = e ? ldexpf(1 + m / 2.f, e - 1) : ldexpf(m / 2.f, 0); return c & 8 ? -a : a; }
static float f16(unsigned h) { const int e = (h >> 10) & 31, m = h & 1023; const float a = e ? ldexpf(1 + m / 1024.f, e - 15) : ldexpf(m / 1024.f, -14); return h & 0x8000 ? -a : a; }

static void f8(int rows, int nb, int halves) {
    const int C = nb * 32;
    std::vector<bf16> src((size_t)rows * halves * C); std::vector<float> sc((size_t)rows * halves * nb);
    for (auto& s : sc) s = ldexpf(1, (int)(rng() % 20) - 12);
    std::vector<float> want(src.size());
    for (int r = 0; r < rows * halves; r++) for (int c = 0; c < C; c++) { unsigned q; do q = rng() & 255; while ((q & 127) == 127); const float w = v8(q); want[(size_t)r * C + c] = w; src[(size_t)r * C + c] = (bf16)(__float_as_uint(w * sc[(size_t)r * nb + c / 32]) >> 16); }
    std::vector<char> t((size_t)rows * halves / 16 * tc_tile(F8, nb)), d((size_t)rows / 128 * nb * halves * cpiece(F8));
    PackP p{}; p.src = (unsigned char*)src.data(), p.sc = (unsigned char*)sc.data(), p.dst = t.data(), p.fmt = F8, p.tc = 1, p.rows = rows * halves, p.nb = nb, p.rstr = C * 2, p.sstr = nb * 4;
    all(t.size() / 4, 256, [&] { k_pack(p, t.size() / 4, 1); });
    all(d.size() / 2, 256, [&] { k_colpack8(t.data(), rows, nb, halves, d.data()); });
    const int NB = nb * halves;
    for (int rg = 0; rg < rows / 128; rg++) for (int k = 0; k < NB; k++) {
        const char* b = d.data() + (u64)(rg * NB + k) * cpiece(F8);
        for (int g = 0; g < 8; g++) for (int h = 0; h < 8; h++) for (int hf = 0; hf < 2; hf++) {
            const int row = rg * 128 + crow(F8, g * 16 + 2 * h + hf), srow = row + k / nb * rows, kb = k % nb;
            chk(((unsigned char)b[g * 16 + 2 * h + hf]) == ((__float_as_uint(sc[(size_t)srow * nb + kb]) >> 23) & 255), "f8 scale");
            for (int c = 0; c < 32; c++) {
                unsigned short z; memcpy(&z, b + 128 + c * 128 + g * 16 + h * 2, 2);
                unsigned a0, a1; pair8(z, a0, a1);
                chk(f16((hf ? a1 : a0) & 0xffff) * 256 == want[(size_t)srow * C + kb * 32 + c], "f8 value");
            }
        }
    }
    printf("F8 %d x %d x %d: ok %ld bad %ld\n", rows, nb, halves, ok, bad);
}
static int xcol8(int p) { for (int c = 0; c < 32; c++) if (xp8(c) == p) return c; return -1; }   // column at place p of 32
// routed w1: the tiles of decode and prefill. Decode's fragments and the prefill's selectors hold the codes of the source, the latter in the order of xp8
static void f4_tiles(int rows) {
    constexpr int nb = LAT / 32, C = LAT;
    std::vector<unsigned char> src((size_t)rows * C / 2), sc((size_t)rows * nb);
    for (auto& x : src) x = rng(); for (auto& x : sc) x = 110 + rng() % 30;
    std::vector<char> d((size_t)rows / 16 * tc_tile(F4, nb));
    PackP p{}; p.src = src.data(), p.sc = sc.data(), p.dst = d.data(), p.fmt = F4, p.tc = 1, p.rows = rows, p.nb = nb, p.rstr = C / 2, p.sstr = nb;
    all(d.size() / 4, 256, [&] { k_pack(p, d.size() / 4, 1); });
    auto code = [&](int r, int c) { return (src[(size_t)r * C / 2 + c / 2] >> (4 * (c & 1))) & 15u; };
    for (int tl = 0; tl < rows / 16; tl++) for (int k = 0; k < nb; k++) for (int L = 0; L < 32; L++) {
        const int r = tl * 16 + (L >> 2), t = L & 3, c = k * 32;
        unsigned w[2]; memcpy(w, d.data() + (size_t)tl * tc_tile(F4, nb) + (k >> 3) * (8 * 256 + 128) + (k & 7) * 256 + L * 8, 8);
        for (int h = 0; h < 2; h++) for (int n = 0; n < 8; n++) for (int q = 0; q < 32; q++) if (xl8(q) == (n >> 2) * 16 + 4 * t + (n & 3)) chk((w[h] >> (4 * n) & 15u) == code(r + 8 * h, c + q), "w1 selector");
        unsigned f[2][4]; tile4(w[0], w[1], f[0], f[1]);
        for (int q = 0; q < 2; q++) for (int i = 0; i < 4; i++) for (int e = 0; e < 2; e++)
            chk(f16(f[q][i] >> (16 * e) & 0xffff) * 16384 == v4(code(r + 8 * (i & 1), c + 16 * q + 8 * (i >> 1) + 2 * t + e)), "w1 fragment");
    }
    // w2's magnitudes by the difference d of the scales, any byte: 2 |v| 2^(3 - d), rounded down
    for (unsigned v = 0; v < 8; v++) for (int d = 0; d < 256; d++) chk((int)(mag_tab.v[d][v >> 2] >> (8 * (v & 3)) & 255u) == (d < 31 ? (int)(fabsf(v4(v)) * 16) >> d : 0), "magnitude by scale difference");
    // a row of activations as the router's kernel writes it: 32 columns from the bf16 slots of a lane
    float x[32]; for (int c = 0; c < 32; c++) x[c] = (float)(c * 7 % 255 - 127);
    char y[32]; for (int t = 0; t < 4; t++) { unsigned z[4]; for (int h = 0; h < 4; h++) z[h] = (__float_as_uint(x[8 * h + 2 * t]) >> 16) | (__float_as_uint(x[8 * h + 2 * t + 1]) & 0xffff0000u); x8_put(y, t, x8_pack(make_uint4(z[0], z[1], z[2], z[3]), 1.f)); }
    for (int c = 0; c < 32; c++) chk(y[xl8(c)] == (char)lrintf(lo(__float_as_uint(x[c]) >> 16)), "place of an activation");
}
static void f4(int nb) {
    const int rows = 768, C = nb * 32;
    std::vector<unsigned char> src((size_t)rows * C / 2), sc((size_t)rows * nb);
    for (auto& x : src) x = rng(); for (auto& x : sc) x = 110 + rng() % 30;
    std::vector<char> d((size_t)rows / 128 * nb * cpiece(F4));
    PackP p{}; p.src = src.data(), p.sc = sc.data(), p.dst = d.data(), p.fmt = F4, p.tc = 2, p.rows = rows, p.nb = nb, p.rstr = C / 2, p.sstr = nb;
    all(d.size() / 4, 256, [&] { k_pack(p, d.size() / 4, 1); });
    auto code = [&](int r, int c) { return (src[(size_t)r * C / 2 + c / 2] >> (4 * (c & 1))) & 15u; };
    for (int rg = 0; rg < 6; rg++) for (int k = 0; k < nb; k++) {
        const char* b = d.data() + (u64)(rg * nb + k) * cpiece(F4);
        for (int q = 0; q < 128; q++) chk((unsigned char)b[q] == sc[(size_t)(rg * 128 + crow(F4, q)) * nb + k], "f4 scale");
        // the prefill's selectors (mxc_piece): the halves of a lane's column pairs 2t + 8k, bytes of its 16-row tile, two columns' nibbles side by side: eight codes of a row in the order of xp8
        for (int w = 0; w < 8; w++) for (int L = 0; L < 32; L++) {
            const int g = L >> 2, t = L & 3;
            unsigned x[4];
            for (int i = 0; i < 4; i++) { unsigned short z[2]; for (int h = 0; h < 2; h++) memcpy(&z[h], b + 128 + (2 * t + h + 8 * i) * 64 + (w >> 1) * 16 + g * 2, 2); x[i] = z[0] | (unsigned)z[1] << 16; }
            const unsigned sel = w & 1 ? 0x7531u : 0x6420u, u = __byte_perm(x[0], x[2], sel), v = __byte_perm(x[1], x[3], sel), r[2] = {(u & 0x0f0f0f0fu) | (v << 4 & 0xf0f0f0f0u), (u >> 4 & 0x0f0f0f0fu) | (v & 0xf0f0f0f0u)};
            for (int h = 0; h < 2; h++) for (int n = 0; n < 8; n++) chk((r[h] >> (4 * n) & 15u) == code(rg * 128 + w * 16 + g + 8 * h, k * 32 + xcol8((n >> 2) * 16 + 4 * t + (n & 3))), "w2 selector");
        }
        for (int c = 0; c < 32; c++) for (int h = 0; h < 32; h++) {          // half h: positions 4 h .. 4 h + 3 in the order pair4 gives
            unsigned short z; memcpy(&z, b + 128 + c * 64 + h * 2, 2);
            unsigned a[4]; pair4(z, a);
            for (int j = 0; j < 4; j++) chk(f16(a[j] & 0xffff) * 16384 == v4(code(rg * 128 + crow(F4, 4 * h + j), k * 32 + c)), "f4 value");
        }
    }
    printf("F4 nb %d: ok %ld bad %ld\n", nb, ok, bad);
}

// ---- the head, scalar emulation of Screen and dot_bf in their order of operations
static float tree(const float* v) { float a[32]; memcpy(a, v, 128); for (int o = 16; o; o >>= 1) { float b[32]; for (int i = 0; i < 32; i++) b[i] = a[i] + a[i ^ o]; memcpy(a, b, 128); } return a[0]; }
static float exact(const bf16* w, const bf16* x) {
    float l[32];
    for (int L = 0; L < 32; L++) {
        float s = 0;
        for (int k = 0; k < 12; k++) { const bf16 *a = w + L * 96 + k * 8, *b = x + L * 96 + k * 8; float q[8]; for (int i = 0; i < 8; i++) q[i] = lo(a[i]) * lo(b[i]); s += ((q[0] + q[1]) + (q[2] + q[3])) + ((q[4] + q[5]) + (q[6] + q[7])); }
        l[L] = s;
    }
    return tree(l);
}
static float bound(const char* tp, int u, const bf16* x) {
    float l[32], n[32];
    for (int L = 0; L < 32; L++) {
        float a = 0, xx = 0;
        for (int b = 0; b < 3; b++) {
            float d = 0, sx = 0;
            const bf16* X = x + (L * 3 + b) * 32;
            for (int i = 0; i < 16; i++) sx += lo(X[2 * i]) + lo(X[2 * i + 1]), xx += lo(X[2 * i]) * lo(X[2 * i]) + lo(X[2 * i + 1]) * lo(X[2 * i + 1]);
            for (int j = 0; j < 4; j++) {
                unsigned w; memcpy(&w, tp + u * (H / 2) + (L * 3 + b) * 16 + j * 4, 4);
                for (int i = 0; i < 8; i++) { const unsigned v = ((i < 5 ? w << (19 - 4 * i) : w >> (4 * i - 19)) & 0x00780000u) | 0x3f840000u; d = fmaf(__uint_as_float(v), lo(X[8 * j + i]), d); }
            }
            const float g = lo(((const bf16*)(tp + 2 * H))[((L * 3 + b) >> 2) * 4 + u]);
            a += fmaf(-1.5f, sx, d) * g;
        }
        l[L] = a, n[L] = xx;
    }
    return tree(l) + ((const float*)(tp + 2 * H + 192))[u] * sqrtf(tree(n));
}
static void head() {
    constexpr int R = 4096;
    std::normal_distribution<float> N;
    std::vector<bf16> w((size_t)R * H);
    for (int r = 0; r < R; r++) {
        const int kind = r % 8; const float s = 0.02f * expf(N(rng));
        for (int i = 0; i < H; i++) {
            float v = N(rng) * s;
            if (kind == 1 && rng() % 100 == 0) v *= 40; if (kind == 2) v = fabsf(v); if (kind == 3 && rng() % 4) v = 0; if (kind == 4) v = (i / 128) % 3 ? v * 1e-4f : v; if (kind == 5) v = s * ((int)(rng() % 16) - 7.5f);
            w[(size_t)r * H + i] = f2b(v);
        }
        if (kind >= 6) { memcpy(&w[(size_t)r * H], &w[(size_t)(r - 5) * H], H * 2); if (kind == 7) w[(size_t)r * H + rng() % H] ^= 1; }   // equal and almost equal rows
    }
    std::vector<char> d((size_t)R / 4 * HT4);
    blockDim.x = 96;
    for (int b = 0; b < R / 4; b++) for (int pass = 0; pass < 2; pass++) for (int t = 0; t < 96; t++) blockIdx.x = b, threadIdx.x = t, k_pack_head4(w.data(), d.data(), R);
    long low = 0, tests = 0, wrong = 0; double tight = 1e9; long cand = 0;
    std::vector<bf16> x(H); std::vector<float> ub(R), ex(R);
    for (int it = 0; it < 100; it++) {
        const int t = rng() % R, mode = it % 5;
        const char* tp = d.data() + (size_t)(t / 4) * HT4;
        float err[H];
        for (int i = 0; i < H; i++) { const unsigned q = ((unsigned char)tp[(t & 3) * (H / 2) + i / 2] >> (4 * (i & 1))) & 15; err[i] = lo(w[(size_t)t * H + i]) - ((int)q - 7.5f) / 16 * lo(((const bf16*)(tp + 2 * H))[i / 128 * 4 + (t & 3)]); }
        const float sc = expf(N(rng) * 3);
        for (int i = 0; i < H; i++) x[i] = f2b(sc * (mode == 0 ? N(rng) : mode == 1 ? err[i] * 1e3f : mode == 2 ? lo(w[(size_t)t * H + i]) * 30 + N(rng) * .1f : mode == 3 ? (err[i] > 0 ? 1.f : -1.f) : err[i] * 1e3f + lo(w[(size_t)t * H + i]) * 3));
        double nx = 0; for (bf16 z : x) nx += (double)lo(z) * lo(z); nx = sqrt(nx);
        for (int r = 0; r < R; r++) {
            ub[r] = bound(d.data() + (size_t)(r / 4) * HT4, r & 3, x.data()), ex[r] = exact(&w[(size_t)r * H], x.data());
            tests++, low += ub[r] < ex[r]; if (r == t) tight = std::min(tight, (ub[r] - ex[r]) / (((const float*)(tp + 2 * H + 192))[t & 3] * nx));
        }
        // three "cards", 32 rescored groups each, threshold over the cards, ties to the lowest id
        const int cut[4] = {0, 1364, 2728, R}; float top = -1e30f; std::vector<char> done(R);
        for (int c = 0; c < 3; c++) for (int g = 0; g < 32; g++) { float b = -1e30f; int bi = cut[c]; for (int r = cut[c]; r < cut[c + 1]; r++) if (((r - cut[c]) / 4) % 32 == g && ub[r] > b) b = ub[r], bi = r; done[bi] = 1, top = fmaxf(top, ex[bi]); }
        float b = -1e30f; int bi = 0, wi = 0;
        for (int r = 0; r < R; r++) { if (done[r] || !(ub[r] < top)) { cand += !done[r]; if (ex[r] > b) b = ex[r], bi = r; } if (ex[r] > ex[wi]) wi = r; }
        wrong += bi != wi;
    }
    bad += low + wrong;
    printf("head: %ld bounds, %ld below the exact logit; smallest slack on the aimed row %.3g of B|x|; %ld wrong tokens of 100; %.1f rows past the threshold per input\n", tests, low, tight, wrong, cand / 100.);
}
// ---- the prefill's small arithmetic
// a block of 32 partials as a sender packs it and the owner reads it; true: the owner's sum is finite
static bool link(const std::vector<float>& v, std::vector<float>& out) {
    unsigned m = 0;
    for (int i = 0; i < 32; i += 2) m = std::max(m, lk_mag(v[i], v[i + 1]));
    const bf16 sb = lk_step(m);
    const float f = 1.f / lo(sb);
    bool fin = true;
    out.resize(32);
    // the GPU's fma keeps no payload: a NaN is 0x7fffffff, its low half 0xffff
    for (int i = 0; i < 32; i++) { const float q = fmaf(v[i], f, 12582912.f); const short z = (short)(std::isnan(q) ? 0x7fffffffu : __float_as_uint(q)); out[i] = lk_val((unsigned short)z, lo(sb)), fin &= std::isfinite(out[i]); }
    return fin;
}
static void links() {
    std::vector<float> v(32), o;
    std::normal_distribution<float> nd;
    const float gnan = __uint_as_float(0x7fffffffu), inf = INFINITY;   // the GPU's NaN
    for (int i = 0; i < 32; i++) {
        for (float& x : v) x = nd(rng);
        std::vector<float> w = v; w[i] = gnan; chk(!link(w, o), "link: a block with a NaN comes out finite");
        for (float& x : w) x = 0; w[i] = gnan; chk(!link(w, o), "link: a NaN among zeros comes out finite");
        w = v; w[i] = -gnan; chk(!link(w, o), "link: a block with a negative NaN comes out finite");
        w = v; w[i] = i & 1 ? inf : -inf; chk(!link(w, o), "link: a block with an Inf comes out finite");
        w = v; w[i] = inf, w[31 - i] = gnan; chk(!link(w, o), "link: a block with NaN and Inf comes out finite");
    }
    std::fill(v.begin(), v.end(), 0.f); chk(link(v, o) && std::all_of(o.begin(), o.end(), [](float x) { return x == 0; }), "link: zeros");
    for (float big : {1e-20f, 1.f, 1.0039f, 255.5f, 1e30f, 3.3e38f}) {
        for (float& x : v) x = big * (((int)(rng() % 2001) - 1000) / 1000.f);
        v[5] = -big;
        const bool fin = link(v, o);
        bool near = fin;
        for (int i = 0; i < 32; i++) near &= std::fabs((double)o[i] - v[i]) <= big * 3.1e-5;
        chk(near, "link: finite values");
    }
    part("int16 partials");
}
static void units() {                                    // |c r| up to 2^28; the sum must be within half a unit of 64 plus the rounding of (float)c
    const double top = 268435456.;
    double worst = 0;
    int shown = 0;
    std::vector<double> want = {0, 1, -1};
    for (int e : {20, 25, 26, 27, 28}) for (double d : {-1000., -1., 0., 1., 1000.}) for (int sg : {1, -1}) want.push_back(sg * (std::ldexp(1., e) + d));
    for (int i = 0; i < 2000; i++) want.push_back(top * (2. * (rng() / 4294967296.) - 1));
    for (float r : {1.f, 256.f, 13.6f, 3481.6f, 0.5f, 1.0039f, 1 / 256.f, 1 / 13.6f}) for (double w : want) {
        if (std::fabs(w / r) > 2147483000. || std::fabs(w) > top) continue;
        const int c = (int)std::lrint(w / r);
        const double exact = (double)c * r, err = std::fabs(rescale(c, r) - exact);
        if (std::fabs(exact) > top) continue;
        worst = std::max(worst, err);
        if (err > 32 + std::fabs(exact) * 6e-8) { if (shown++ < 3) printf("  %d x %g = %.0f, rescale gives %d\n", c, r, exact, rescale(c, r)); chk(false, "rescale"); } else ok++;
    }
    printf("largest error of rescale: %.0f\n", worst);
    part("change of unit of the INT8 sums");
}
static void config() {
    Config c;
    c.gdp8 = false;
    Config r = c.resolved();
    chk(!r.exp8, "config: gdp8 = false leaves exp8 on"), chk(!r.link16, "config: gdp8 = false leaves link16 on"), chk(!r.gdpx8, "config: gdp8 = false leaves gdpx8 on");
    r = Config().resolved();
    chk(r.gdp8 && r.exp8 && r.link16 == ng_pick(false, true, true, true) && r.gdpx8, "config: the fast mode");
    c.exp8 = true, c.link16 = true, r = c.resolved();
    chk(r.exp8 && r.link16 == ng_pick(false, true, true, true) && !r.gdpx8, "config: single lossy steps of the original mode");
    c = Config(), c.exp8 = false, r = c.resolved();
    chk(!r.exp8 && r.link16 == ng_pick(false, true, true, true) && r.gdpx8, "config: a lossy step switched off");
    c = Config(), c.gdp8 = false, c.gdpx8 = true;
    bool threw = false;
    try { c.resolved(); } catch (const std::exception&) { threw = true; }
    chk(threw, "config: INT8 inputs with bf16 weights are not refused");
    part("config");
}
static void gather() {
    const int ctx = 16384, pg = 16;
    const struct { int g, want; } t[] = {{2147483647, ctx}, {0, 0}, {-1, 0}, {1, 16}, {16, 16}, {17, 32}, {ctx - 1, ctx}, {ctx, ctx}, {ctx + 1, ctx}};
    for (auto& x : t) {
        volatile int g = x.g;
        const int got = gather_start(g, ctx, pg);
        if (got != x.want) printf("  --pf-gather %d: first gathered position %d, expected %d\n", x.g, got, x.want);
        chk(got == x.want, "first gathered position");
    }
    part("gather");
}

// Tags of the all-reduces: whatever a receive slot of a row held before, its tag must differ from that of every word that is waited for. Exchanges of a step: 2 b after the mixer of block b, 2 b + 1
// after its FFN, slot idx % 4. The word before: the last exchange with that slot in the same step of the row, or in the step before by its own count (exchange_ar.cuh). All 256 counts, and with
// the engine's step as the count, as it was, the gaps that go wrong
static void tags() {
    std::vector<int> idx;
    const char* P = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
    for (int b = -1; *P; P++) if (*P == 'M' || *P == '*') idx.push_back(2 * ++b); else idx.push_back(2 * b + 1);
    chk(idx.size() == 72 && idx.back() == 79, "exchanges of a step");
    int old[4], now[4];
    for (int i : idx) old[i % 4] = i;                    // last use of a slot in a step
    for (unsigned c = 1; c <= 256; c++) {
        bool in[4] = {};
        for (int i : idx) { const int s = i % 4; chk(ar_tag(c, i) != ar_tag(in[s] ? c : c - 1, in[s] ? now[s] : old[s]), "a stale word of an all-reduce has the tag that is waited for"); now[s] = i, in[s] = true; }
        chk(ar_tag(c, 0) != ar_tag(c - 1, 0) && ar_tag(c, 1) != ar_tag(c - 1, 1) && ar_tag(c, 2) != ar_tag(c - 1, 2), "the same in the passes of the drafter");
    }
    int gaps = 0, which = 0;
    for (unsigned g = 1; g <= 256; g++) { bool in[4] = {}, hit = false; for (int i : idx) if (!in[i % 4]) in[i % 4] = true, hit |= ar_tag(1000 + g, i) == ar_tag(1000, old[i % 4]); if (hit) gaps++, which = g; }
    printf("  tags by the step of the engine would fail after %d of 256 gaps, last %d\n", gaps, which);
    part("tags");
}

// places of the rows of a step: every sequence inside one group of 8, none on another's places, and no order of the sequences needs fewer. `old`: the caller's order with gaps up to the next group
static int in_order(const std::vector<int>& s) { int t = 0; for (int m : s) { if (t % 8 + m > 8) t = (t + 7) / 8 * 8; t += m; } return t; }
static void places() {
    int refused = 0, sets = 0;
    for (int it = 0; it < 4000; it++) {
        std::vector<int> s(1 + rng() % 7);
        for (int& m : s) m = 1 + rng() % 8;
        const Places p = place_rows(s, 64);
        std::vector<int> used(64), o = s;
        bool fine = p.n > 0 && p.at.size() == s.size();
        for (size_t i = 0; i < s.size() && fine; i++) { fine &= p.at[i] / 8 == (p.at[i] + s[i] - 1) / 8 && p.at[i] + s[i] <= p.n; for (int k = 0; k < s[i] && fine; k++) fine &= !used[p.at[i] + k]++; }
        chk(fine, "places: a sequence over two groups, or two on one place");
        int best = 64;
        std::sort(o.begin(), o.end());
        do best = std::min(best, in_order(o)); while (std::next_permutation(o.begin(), o.end()));
        chk(p.n == best, "places: more than the best order needs");
        chk(!place_rows(s, best - 1).n && place_rows(s, best).n == best, "places: the limit");
        if (best <= 32) sets++, refused += in_order(s) > 32;
    }
    // more sequences, at most 25 rows on 32 places (review 4: up to 39 places in the caller's order). Some sets fit in no order, five times 5 rows for one
    int old = 0, now = 0;
    for (int it = 0; it < 4000; it++) {
        std::vector<int> s;
        for (int sum = 0; s.size() < 32;) { const int m = 1 + rng() % 6; if (sum + m > 25) break; s.push_back(m), sum += m; }
        const bool no = !place_rows(s, 32).n;
        old += in_order(s) > 32, now += no;
        if (no) chk(in_order(s) > 32, "places: refused, but it fits");
    }
    chk(place_rows(std::vector<int>(32, 1), 32).n == 32 && !place_rows(std::vector<int>(33, 1), 32).n, "places: single rows");
    chk(place_rows({5, 4, 4}, 13).at == std::vector<int>({8, 0, 4}) && !place_rows({5, 5, 5}, 16).n, "places: examples");
    printf("  the caller's order would refuse %d of %d sets that fit on 32 places\n", refused, sets);
    printf("  at most 25 rows on 32 places: refused %d of 4000 sets in the caller's order, %d now\n", old, now);
    part("places of the rows");
}
static void commits() {
    const std::vector<Row> r = {{3, 10, 1, true}, {3, 11, 1, false}, {0, 5, 1, false}, {0, 6, 1, false}, {0, 7, 1, false}};   // sequence 3: one certain row of 2; sequence 0: none of 3
    using A = std::vector<std::pair<int, int>>;
    for (const A& a : {A{{3, 1}, {0, 0}}, A{{0, 3}, {3, 2}}, A{{3, 2}, {0, 1}}}) chk(commit_error(r, a).empty(), "commit: a right list is refused");
    for (const A& a : {A{}, A{{3, 1}}, A{{0, 2}}, A{{3, 1}, {0, 1}, {3, 1}}, A{{3, 1}, {3, 1}}, A{{3, 0}, {0, 1}}, A{{3, 3}, {0, 1}}, A{{3, 1}, {0, -1}}, A{{3, 1}, {0, 4}}, A{{3, 1}, {0, 1}, {2, 1}}})
        chk(!commit_error(r, a).empty(), "commit: a list that is not complete, doubled or out of range is taken");
    part("list of a commit");
}

// The choice of drafts from measured times (review 5, M3 and L2), on a clock of its own: a round costs the table's time x `speed`, and the time of a fill pass, which nobody waits for, shows in the round
// after it. The chances of the drafts are the same in all runs. Tokens per ms of `rounds` rounds.
struct Clock {
    BatchCosts b;
    double now = 0., busy = 0.;                            // s; the card is busy with a fill pass until then
    std::mt19937 rnd{5};
    Clock(bool learns = true) : b(true, learns) {}
    double run(int c, float speed, int rounds) {
        double tok = 0, ms = 0;
        for (int i = 0; i < rounds; i++) {
            std::vector<float> P;
            for (int s = 0; s < c; s++) { float p = 1.f; for (int d = 0; d < 5; d++) p *= 0.6f + 0.4f * ((rnd() >> 8) & 1023) / 1023.f, P.push_back(p); }
            std::sort(P.begin(), P.end(), std::greater<float>());
            const int k = b.step_size(c, P, MAXR);
            double got = c;
            for (int j = 0; j < SIZES[k] - c && j < (int)P.size(); j++) got += P[j];
            const double t = BATCH_MS[0][k] * speed;
            const double t0 = now;
            now = std::max(now, busy) + t * 1e-3;
            b.stepped(k, t0, now);
            const double t1 = now;
            b.round(c, (int)std::lround(got), t0, now, (t1 - t0) * 1e3);
            tok += got, ms += t;
            if (i % 2) b.filled(size_for(c), now), busy = now + b.fill[size_for(c)] * 1e-3;   // every second round without drafts
            if (i % 3 == 0) now += 5e-5;                   // the caller takes its time
        }
        return tok / ms;
    }
};
// Whole rounds of c conversations as batch_step() makes them: a step, the passes, the host. Tokens are counted by the chances, so nothing is left to luck. learns = false: the planner of 2.6.2
struct Rounds {
    BatchCosts b;
    int c;
    float pace = 1.f, dear = 0.f, easy = 0.f, tail = 0.f, host = 0.1f, add = 0.f, share = 0.f;   // pace of the machine; dear: further rows cost that much more than the table says, for every doubling; easy: all drafts have this chance; tail: mean of an exponential delay of a step, ms; add, share: a delay of so many ms on that share of the steps
    std::vector<std::vector<float>> P;                     // per conversation the chances of its drafts
    std::vector<float> first;
    std::mt19937 rnd{7};
    double now = 1.; int idle = 0; long long n = 0, passes = 0, empty = 0; double tok = 0, ms = 0;
    Rounds(bool learns, int c_) : b(true, learns), c(c_), P(c_), first(c_, 0.8f) {}
    float draw() { const float x = ((rnd() >> 8) & 4095) / 4095.f; return easy > 0.f ? easy : x < 0.55f ? 0.97f : 0.1f + 1.3f * (x - 0.55f); }   // more than half of the drafts are nearly certain, as real ones
    float step_ms(int i) const { return BATCH_MS[0][i] * (1.f + dear * Times::at(i)) * pace; }
    int step(float late = 0.f) {                           // the size its step had
        std::vector<float> all;
        for (auto& p : P) all.insert(all.end(), p.begin(), p.end());
        std::sort(all.begin(), all.end(), std::greater<float>());
        const int i = b.step_size(c, all, MAXR);
        double got = c;
        for (int k = 0; k < SIZES[i] - c && k < (int)all.size(); k++) got += all[k];
        const double t0 = now;
        const float x = ((rnd() >> 8) & 65535) / 65536.f;
        now += (step_ms(i) - tail * std::log(1.f - x) + (((rnd() >> 8) & 1023) < share * 1024 ? add : 0.f) + late) * 1e-3;
        const double t1 = now;
        b.stepped(i, t0, t1);
        for (auto& p : P) p.clear();
        std::vector<int> live(c);
        std::iota(live.begin(), live.end(), 0);
        std::vector<float> have;
        float extra = 0.f;
        int in = (int)std::lround(got);
        for (int d = 0; d < 5; d++) {
            std::vector<float> up;
            for (int s : live) up.push_back(d ? P[s].back() : first[s]);
            const auto go = b.pass_for(d, c, have, up, in, extra, !d && ++idle >= 64, MAXR);
            if (go.empty()) { if (!d) { empty++, b.no_pass(); if (b.learns) for (float& f : first) f += b.BACK * (b.NEXT - f); } break; }
            idle = 0;
            std::vector<int> l2;
            for (int k : go) l2.push_back(live[k]);
            live = l2;
            if (d) in = (int)live.size();
            const int z = size_for(in);
            const double t = (0.15f + 0.022f * SIZES[z]) * pace;
            now += t * 1e-3, b.passed(z, t), extra += b.pass[z], passes++;
            for (int s : live) { const float p = draw(); if (!d) first[s] += 0.1f * (p - first[s]); P[s].push_back(d ? P[s].back() * p : p), have.push_back(P[s].back()); }
            std::sort(have.begin(), have.end(), std::greater<float>());
        }
        now += host * 1e-3;
        b.round(c, (int)std::lround(got), t0, now, (t1 - t0) * 1e3);
        n++, tok += got, ms += (now - t0) * 1e3;
        return SIZES[i];
    }
    double run(int rounds) { tok = ms = 0, n = passes = empty = 0; for (int k = 0; k < rounds; k++) step(); return tok / ms; }
};
static void costs() {
    double worst = 0, sum = 0;
    int slow = 0, n = 0;
    for (unsigned seed = 1; seed <= 60; seed++) for (int c : {1, 2, 4, 8, 16, 24}) {
        std::mt19937 h(seed);
        Clock used, fresh;
        for (int p = 0; p < 6; p++) { const int cc = 1 + h() % 24; used.run(cc, 1.f + (h() % 1001) / 1000.f, 300); }   // phases: long contexts, a busy card
        used.run(c, 1.f, 2000);                            // time to settle
        used.rnd.seed(9), fresh.rnd.seed(9);
        const double loss = 100 * (1 - used.run(c, 1.f, 2000) / fresh.run(c, 1.f, 2000));
        worst = std::max(worst, loss), sum += loss, slow += loss > 1, n++;
    }
    printf("  tokens per ms after a slow time: %.2f %% lost in the mean, %.1f %% at worst, more than 1 %% in %d of %d histories\n", sum / n, worst, slow, n);
    chk(!slow, "drafts: a slow time leaves a worse choice for good");
    Clock k;
    k.run(8, 1.f, 3000);
    double off = 0;
    for (int i = 0; i < NSIZES; i++) off = std::max(off, (double)std::fabs(k.b.ms[i] - BATCH_MS[0][i]));
    printf("  a step with the fill pass before it: learned times off by %.3f ms at most\n", off);
    chk(off < 0.02, "drafts: the time of a fill pass counts as time of a step");
    // ---- whole rounds [m5-plan-round], against the planner of 2.6.2
    auto speed = [](bool learns, int c, auto set) { Rounds x(learns, c); set(x); x.run(4000); const double v = x.run(12000); return std::pair<double, double>(v, (double)x.passes / x.n); };
    printf("  tokens per ms of whole rounds, 2.6.2 -> now (passes a round):");
    for (int k : {2, 3, 4, 6, 9}) {
        const auto o = speed(false, k, [](Rounds&) {}), w = speed(true, k, [](Rounds&) {});
        printf(" %d: %.3f -> %.3f (%.1f, %.1f)", k, o.first, w.first, o.second, w.second);
        chk(w.first > 0.985 * o.first, "planner: slower than that of 2.6.2");
    }
    // drafts that nearly all hold: a chain has to go on as long as they do (review: the filter of a pass and its worth used two chances, and every second pass was dropped)
    const auto eo = speed(false, 4, [](Rounds& x) { x.easy = 0.97f; }), ew = speed(true, 4, [](Rounds& x) { x.easy = 0.97f; });
    printf("\n  text whose drafts nearly all hold, 4 conversations: %.3f -> %.3f (%.1f, %.1f)\n", eo.first, ew.first, eo.second, ew.second);
    chk(ew.first > 1.1 * eo.first && ew.second > 1.5, "planner: easy text gets no second pass");
    // times with a skewed spread, for long: nothing runs away, and it stays ahead (review: level and shape drifted apart up to Inf)
    for (float tail : {0.5f, 1.f, 4.f}) {
        Rounds x(true, 4), o(false, 4);
        x.tail = o.tail = tail;
        x.run(300000), o.run(20000);
        const double v = x.run(20000), w = o.run(20000);
        printf("  a delay of %.1f ms in the mean on every step, after 300,000 rounds: level %.2f, tilt %+.3f; %.3f against %.3f of 2.6.2\n", tail, x.b.st.level, x.b.st.tilt, v, w);
        chk(x.b.st.level > 0.5f && x.b.st.level < 3.f && std::abs(x.b.st.tilt) <= 0.25f && x.b.pt.level > 0.3f && x.b.pt.level < 3.f, "planner: the learned times run away");
        chk(v > 0.99 * w, "planner: slower than that of 2.6.2 on a restless machine");
    }
    // delays that do not grow with the rows, on a part of the steps (a piece of somebody's prompt in front of them): they must not make further rows look dear (review: down to -42 %)
    double least = 1e9, mean = 0; int cases = 0;
    for (int k : {4, 8}) for (float s : {0.25f, 0.5f}) for (float a : {2.f, 5.f, 15.f, 30.f}) {
        auto set = [&](Rounds& x) { x.add = a, x.share = s; };
        const double d = 100 * (speed(true, k, set).first / speed(false, k, set).first - 1);
        least = std::min(least, d), mean += d, cases++;
    }
    printf("  delays of 2 to 30 ms on a quarter or half of the steps, against 2.6.2: %+.1f %% in the mean of %d cases, %+.1f %% at worst\n", mean / cases, cases, least);
    chk(mean > 0 && least > -3, "planner: delays make further rows look dear");
    // rows that cost more or less than the table says, and a machine twice as fast: against a planner that knows
    for (float dear : {-0.12f, 0.12f, 0.2f}) {
        const double v = speed(true, 6, [&](Rounds& x) { x.dear = dear; }).first, o = speed(false, 6, [&](Rounds& x) { x.dear = dear; }).first;
        static float exact[NSIZES];
        Rounds k(true, 6);
        k.dear = dear;
        for (int i = 0; i < NSIZES; i++) exact[i] = k.step_ms(i), k.b.ms[i] = exact[i];
        k.b.table = exact;
        k.run(4000);
        const double best = k.run(12000);
        printf("  rows %+.0f %% a doubling against the table: %.3f, %.3f if it is known, %.3f by 2.6.2\n", 100 * dear, v, best, o);
        chk(v > 0.985 * best, "planner: other prices of rows are not learned");
    }
    const auto n1 = speed(true, 4, [](Rounds&) {}), n2 = speed(true, 4, [](Rounds& x) { x.pace = 0.5f, x.host = 0.05f; });
    chk(std::abs(n1.second - n2.second) < 0.1 * n1.second, "planner: a faster machine gets other drafts");
    // a slow time of the passes, a single slow step, a graph captured in the first round
    int back[2] = {}; double moved = 0;
    for (int now : {0, 1}) {
        BatchCosts p(true, now);
        const int z = size_for(8); const float usual = 0.15f + 0.022f * 8;
        for (int i = 0; i < 300; i++) p.passed(z, usual);
        const float was = p.pass[z];
        for (int i = 0; i < 300; i++) p.passed(z, 4 * usual);
        while (p.pass[z] > 1.33f * was && back[now] < 100000) { if (++back[now] % 64 == 0) p.passed(z, usual); else p.no_pass(); }   // none pays: only every 64th round makes one
    }
    Rounds q(true, 6), u(true, 6);
    q.step(120.f), u.step();
    for (int part = 0; part < 6; part++) {                 // 40 rounds behind the captured graph, then behind a slow step each
        double more = 0;
        for (int i = 0; i < 40; i++) more += q.step(part && !i ? 60.f : 0.f) - u.step();
        moved = std::max(moved, std::abs(more) / 40);
    }
    printf("  rounds until passes have their usual price after 300 slow ones, if only the probes make one: %d by 2.6.2, %d now; a captured graph or a slow step changes the rows of the 40 steps behind it by %.1f in the mean at most\n", back[0], back[1], moved);
    chk(back[1] <= 64, "planner: slow passes end the drafts for long");
    chk(moved < 1, "planner: one slow step changes the choice");
    part("choice of the drafts");
}

// Batches (review 5): whatever a Config asks for, no step and no pass is larger than the buffers
static void sizes() {
    int worst = 0;
    for (int seqs = 2; seqs <= MAXR; seqs++) for (int rows = 1; rows <= MAXR; rows++) for (int mtp = 0; mtp <= 7; mtp++) {
        Config c;
        c.seqs = seqs, c.rows = rows, c.mtp = mtp;
        const int have = rows_alloc(c), step = std::min(SIZES[size_for(have)], have), pass = SIZES[size_for(step)];   // batch_step: a pass takes all rows of a step that count
        worst = std::max(worst, pass - have);
        chk(have >= std::max({seqs, rows, mtp + 1}) && have <= MAXR && pass <= have, "sizes: a pass with more rows than the buffers have");
    }
    printf("  largest pass over the buffers: %d rows\n", worst);
    part("sizes of steps and passes");
}

// The noise of the sampler (sample_rule.h): its logarithm, its distribution in the bulk and in the tail that decides, keys that do not repeat
static void sampler() {
    double worst = 0;
    for (float x = 1.2e-38f; x < 1e38f; x *= 1.0009765f) worst = std::max(worst, std::abs(ln_pos(x) - std::log((double)x)) / std::max(1., std::abs(std::log((double)x))));
    chk(worst < 2.5e-7, "sampler: ln_pos");
    const int N = 1 << 24;
    double m = 0, v = 0; int tail[4] = {}; float top = -100.f, low = 100.f;
    for (int i = 0; i < N; i++) {
        const float g = gumbel(noise_key(42, i >> 18), (unsigned)(i & 262143));
        m += g, v += (double)g * g, top = std::max(top, g), low = std::min(low, g);
        for (int k = 0; k < 4; k++) tail[k] += g > 3.f + 3.f * k;
    }
    m /= N, v = v / N - m * m;
    chk(std::abs(m - 0.5772157) < 0.0015 && std::abs(v - 1.6449341) < 0.004, "sampler: mean and variance of the noise");
    for (int k = 0; k < 4; k++) { const double p = 1 - std::exp(-std::exp(-(3. + 3 * k))), e = p * N; chk(std::abs(tail[k] - e) < 4.5 * std::sqrt(e) + 1, "sampler: tail of the noise"); }
    chk(top < 40.f && low > -4.f, "sampler: range of the noise");
    std::map<unsigned long long, int> seen;
    for (int s = 0; s < 64; s++) for (int p = 0; p < 4096; p++) seen[noise_key((unsigned long long)s, p)]++;
    chk(seen.size() == 64u * 4096, "sampler: equal keys");
    // the frequency of a token is its probability: 4 tokens, 400,000 positions
    const float z[4] = {0.f, -1.f, -2.5f, -5.f};
    int n[4] = {};
    for (int p = 0; p < 400000; p++) { int b = 0; float best = -1e9f; for (int i = 0; i < 4; i++) { const float q = fmaf(z[i], 1.f, gumbel(noise_key(9, p), 1000u * i + 7)); if (q > best) best = q, b = i; } n[b]++; }
    double Z = 0, chi = 0;
    for (float q : z) Z += std::exp(q);
    for (int i = 0; i < 4; i++) { const double e = std::exp(z[i]) / Z * 400000; chi += (n[i] - e) * (n[i] - e) / e; }
    chk(chi < 21, "sampler: frequencies");                 // 3 degrees of freedom, p = 1e-4
    // drafts chosen with the noise (draft_score): a drafter whose logits are 1 / 1.4 of the true ones plus an error names the drawn token more often than its most likely one does, and the
    // probability softmax(scores) promises no more than that, at any temperature
    std::mt19937 h(3);
    std::normal_distribution<float> nd;
    for (float T : {0.3f, 0.6f, 1.f, 1.5f}) {
        int plain = 0, noisy = 0; double prob = 0; const int M = 40000;
        for (int p = 0; p < M; p++) {
            const unsigned long long key = noise_key(77, p);
            float bt = -1e9f, bx = -1e9f, bs = -1e9f, sc[12]; int t = 0, x = 0, s = 0;
            for (int i = 0; i < 12; i++) {
                const float y = 2.5f * nd(h), d = (y + 1.2f * nd(h)) / 1.4f, g = gumbel(key, 900u * i), w = y / T + g;
                sc[i] = draft_score(d, T, key, 900u * i);
                if (w > bt) bt = w, t = i;
                if (d > bx) bx = d, x = i;
                if (sc[i] > bs) bs = sc[i], s = i;
            }
            double all = 0;
            for (float q : sc) all += std::exp((double)(q - bs));
            plain += x == t, noisy += s == t, prob += 1 / all;
        }
        printf("  temperature %.1f, drafts that are the drawn token: the drafter's best %.3f, with the noise %.3f, promised %.3f\n", T, (double)plain / M, (double)noisy / M, prob / M);
        chk(noisy > plain, "drafts with the noise: no more right than without");
        chk(prob < 1.05 * noisy, "drafts with the noise: probability too high");
    }
    // tight filters: the drawn token comes from the kept set. The rule noise_helps() takes the better of the two ways in the clear cases
    struct Filter { float T, top_p; int top_k; float min_p; bool helps; };
    for (const Filter& f : {Filter{1.f, 1.f, 0, .005f, true}, {1.f, .9f, 50, 0.f, true}, {1.f, .1f, 0, 0.f, false}, {2.f, .1f, 0, 0.f, false}, {1.f, 1.f, 1, 0.f, false}, {1.f, 1.f, 0, .5f, false}}) {
        int plain = 0, noisy = 0; const int M = 40000;
        for (int p = 0; p < M; p++) {
            const unsigned long long key = noise_key(78, p);
            std::vector<std::pair<float, int>> z(24);
            float bx = -1e9f, bs = -1e9f; int x = 0, s = 0;
            for (int i = 0; i < 24; i++) {
                const float y = 2.5f * nd(h), d = (y + 1.2f * nd(h)) / 1.4f, q = draft_score(d, f.T, key, 900u * i);
                z[i] = {y / f.T, i};
                if (d > bx) bx = d, x = i;
                if (q > bs) bs = q, s = i;
            }
            std::sort(z.rbegin(), z.rend());
            double all = 0, sum = 0;
            for (auto& q : z) all += std::exp((double)q.first);
            float bt = -1e9f; int t = 0;
            for (int i = 0; i < 24; i++) {
                if ((f.top_k > 0 && i >= f.top_k) || sum >= f.top_p * all || (f.min_p > 0.f && z[i].first < z[0].first + std::log(f.min_p))) break;
                sum += std::exp((double)z[i].first);
                const float w = z[i].first + gumbel(key, 900u * z[i].second);
                if (w > bt) bt = w, t = z[i].second;
            }
            plain += x == t, noisy += s == t;
        }
        printf("  temperature %.1f, top_p %.2f, top_k %d, min_p %.3f: right drafts %.3f, with the noise %.3f\n", f.T, f.top_p, f.top_k, f.min_p, (double)plain / M, (double)noisy / M);
        chk((noisy > plain) == f.helps, "drafts with the noise: another case than assumed");
        chk(noise_helps(f.T, f.top_p, f.top_k, f.min_p) == f.helps, "drafts with the noise: the rule takes the worse way");
    }
    chk(!noise_helps(0.f, 1.f, 0, 0.f), "drafts with the noise: greedy");
    printf("  noise: mean %.5f, variance %.5f, largest %.2f, ln error %.1e, chi-square of 4 tokens %.2f\n", m, v, top, worst, chi);
    part("sampler");
}

static void kvsplit() {
    int held[NG] = {};
    for (int c = 0; c < NG; c++) chk(kv_turn(kv_turn(c)) == c, "split cache: turns");
    for (int p = 0; p < 40000; p++) {
        const int t = kv_turn_of(p);
        for (int k = 0; k < NG; k++) chk(kv_held(k, p) == held[k], "split cache: rows held");
        chk(kv_place(p) == held[t]++ && kv_pos(t, kv_place(p)) == p, "split cache: place of a position");
        chk(held[kv_turn(1)] <= held[kv_turn(0)] && held[kv_turn(1)] <= held[kv_turn(NG - 1)] && held[0] - held[NG - 1] <= KVBL, "split cache: shares");   // card 1 (the desktop) never holds more
    }
    part("split cache");
}

// Slots and pages: 400 random starts, growths and ends of conversations. No page has two owners, pages that are being copied out are not dealt out, everything comes back; one
// conversation can have the whole pool; a start that does not fit takes nothing. Row numbers: every position of a sequence has its own row of K/V and of the index, inside its own pages
static void slots() {
    const int N = ng_pick(320, 102, 102, 102);   // (one card: a page has 1,024 positions and a state 16 pages: the same share of starts fits with three times the pages)
    // The spare sequence's state: every one of the SPG state pages a state has lies in the fixed page of its own, in VRAM (sr 1) and with K/V in host RAM (sr 5: state page q = pages q sr ..), never in
    // page 0, whose K/V rows any attention may read, nor in a page that the pool deals out. A list of four ones left 2 cards (SPG 7) with three zeros
    for (int sr : {1, 2, 5}) for (int q : spare_state()) for (int i = q * sr; i < (q + 1) * sr; i++) chk(i > 0 && !pool_page(i, 400, sr), "slots: the spare sequence's state outside its pages");
    KvPool p(N);
    std::vector<PageSet> run(32), copying;
    std::vector<int> rows(32);
    unsigned r = 1;
    auto rnd = [&](int n) { r = r * 1664525u + 1013904223u; return (int)((r >> 8) % n); };
    auto owned = [&] {
        std::set<int> s; size_t n = 0;
        for (auto* v : {&run, &copying}) for (auto& q : *v) if (q.on) { for (int x : q.kv) s.insert(x), n++; for (int x : q.st) s.insert(x), n++; }
        for (int x : s) chk(x >= POOL_FIXED && x < N, "slots: a page outside the pool");
        chk(s.size() == n && (int)n + p.left() == p.total(), "slots: pages of two owners, or lost");
    };
    int refused = 0, reused = 0;
    for (int i = 0; i < 400; i++) {
        const int k = rnd(32), before = p.left();
        if (!run[k].on) {
            const int n = 1 + rnd(40000);
            if (p.start(run[k], n)) rows[k] = n, chk((int)run[k].kv.size() == kv_pages(n), "slots: pages of a start"), reused++;
            else refused++, chk(p.left() == before && !run[k].on, "slots: a refused start took pages");
        } else if (rnd(2)) { const int n = rows[k] + rnd(5000); if (p.grow(run[k], n)) rows[k] = n; else chk(p.left() == before, "slots: a refused growth took pages"); chk((int)run[k].kv.size() >= kv_pages(rows[k]), "slots: pages of a growth"); }
        else copying.push_back(run[k]), run[k] = PageSet{};  // ends: the pages belong to the copy
        if (copying.size() > 2) p.give(copying.front()), copying.erase(copying.begin());
        owned();
    }
    printf("  %d starts, %d refused\n", reused, refused);
    chk(refused > 20 && reused > 20, "slots: the test has seen too little");
    for (auto* v : {&run, &copying}) for (auto& q : *v) p.give(q);
    chk(p.left() == p.total() && p.total() == N - POOL_FIXED, "slots: not all pages are back");
    PageSet all;
    chk(p.admits((int)p.tokens() - START_ROWS, 1 << 20, true) && !p.admits((int)p.tokens() - START_ROWS + 1, 1 << 20, true) && p.start(all, (int)p.tokens()) && !p.left(), "slots: one conversation with the whole pool (its start takes START_ROWS more)");
    chk(!p.admits(1, 1 << 20, false), "slots: a start in a full pool");
    for (bool sp : {false, true}) {
        const int nl = 9, pr = kv_pr(sp), T[2 * 5] = {7, 3, 9, 2, 5, 1, 4, 6, 8, 10};
        const Pages g{T, 5, pr * nl * 5 / 4, pr * nl * 5};   // a K/V row has 4 times the bytes of an index row
        std::set<int> kv, ix;
        for (int s = 0; s < 2; s++) for (int x = 0; x < 5 * pr; x++) {
            const int a = sp ? g.at<true>(s, x, g.kv) : g.at<false>(s, x, g.kv), b = sp ? g.at<true>(s, x, g.ix) : g.at<false>(s, x, g.ix);
            chk(kv.insert(a).second && ix.insert(b).second && a / g.kv == T[s * 5 + x / pr] && a % g.kv < pr && b % g.ix < pr, "slots: row numbers");
        }
    }
    part("slots and pages");
}
// The archive's index: the longest start with a state, what replaces what, least recently used out first, nothing dropped for what cannot fit
static void archive() {
    auto blob = [](size_t n) { auto b = std::make_shared<HostBlob>(n, n); b->written(); return b; };
    auto conv = [&](std::vector<int> t, int prompt, std::vector<int> at, size_t n) { auto c = std::make_shared<Conv>(); c->toks = t, c->prompt = prompt, c->kv = {blob(n)}; for (int x : at) c->st.push_back({x, Saved::part, blob(4096)}); return c; };
    auto seq = [](int n, int from, int other) { std::vector<int> v(n); for (int i = 0; i < n; i++) v[i] = i < from ? i : i + other; return v; };
    const size_t M = 1 << 20;
    Archive a(8. / 1024);                                    // 8 MiB
    auto q = seq(1000, 1000, 0);
    a.put(conv(seq(600, 600, 0), 400, {256, 399, 600}, M));
    Hit h = a.find(q.data(), 1000, true, {});
    chk(h.c && h.st.pos == 600 && h.common == 600, "archive: goes on at the end");
    h = a.find(q.data(), 600, true, {}); chk(h.st.pos == 399, "archive: the last token always runs");
    q = seq(1000, 450, 7); h = a.find(q.data(), 1000, true, {});
    chk(h.st.pos == 399 && h.common == 450, "archive: another reply, from the end of the prompt");
    q = seq(1000, 100, 7); h = a.find(q.data(), 1000, true, {}); chk(!h.c && h.common == 100, "archive: no state early enough");
    a.put(conv(seq(900, 900, 0), 700, {600, 900}, M)); chk(a.size() == 1, "archive: a longer conversation replaces the one it continues");
    a.put(conv(seq(950, 750, 5), 800, {699, 950}, M)); chk(a.size() == 2, "archive: one that leaves it inside its reply does not");
    a.put(conv(seq(950, 300, 9), 800, {256, 950}, M)); chk(a.size() == 3, "archive: a branch before that stays beside it");
    q = seq(1000, 750, 5); h = a.find(q.data(), 1000, true, {}); chk(h.st.pos == 950, "archive: the older one is found"), h = Hit{};
    const long long d = a.dropped;
    chk(!a.fits(9 * M) && a.size() == 3 && a.dropped == d, "archive: nothing goes for what can never fit");
    chk(a.fits(6 * M - 64 * 1024) && a.size() == 2 && a.dropped == d + 1, "archive: one goes");
    chk(a.fits(7 * M - 64 * 1024) && a.size() == 1 && a.dropped == d + 2, "archive: and the next one");
    h = a.find(q.data(), 1000, false, {}); chk(h.st.pos == 950, "archive: the least recently used one went"), h = Hit{};
    {   // [m5-steer] the same tokens with another steering are another conversation, both ways
        qsteer::SteerSel on; on.vec = 0, on.mode = 1, on.hi = 39;
        qsteer::SteerSel half = on; half.scale = .5f;
        a.clear();
        q = seq(1000, 1000, 0);
        a.put(conv(seq(600, 600, 0), 400, {600}, M));
        h = a.find(q.data(), 1000, true, on); chk(!h.c && h.common == 0, "archive: rows without a vector are not for a request with one");
        auto c = conv(seq(600, 600, 0), 400, {500, 600}, M); c->sel = on, a.put(c); chk(a.size() == 2, "archive: both stay");
        auto d2 = conv(seq(900, 900, 0), 700, {600, 900}, M); d2->sel = on, a.put(d2); chk(a.size() == 2, "archive: a longer one replaces only the one with its own steering");
        h = a.find(q.data(), 1000, true, on); chk(h.st.pos == 900, "archive: steered from steered");
        h = a.find(q.data(), 1000, true, {}); chk(h.st.pos == 600, "archive: unsteered from unsteered");
        h = a.find(q.data(), 1000, true, half); chk(!h.c, "archive: another scale is another steering"), h = Hit{};
        qsteer::SteerSel add = on, band = on, other = on; add.mode = 0, band.lo = 10, other.vec = 1;
        for (const auto& s : {add, band, other}) { h = a.find(q.data(), 1000, true, s); chk(!h.c, "archive: another mode, band or vector is another steering"); }
        h = Hit{}, c.reset(), d2.reset();
    }
    a.clear(); chk(HostBlob::held() == 0 && HostBlob::due() == 0, "archive: memory is counted back");
    chk((prompt_stops(30000, 0, 700, 0) == std::vector<int>{672}), "archive: stops of a new prompt");
    chk(prompt_stops(30000, 24000, 700, 24000).empty() && prompt_stops(30000, 24570, 700, 24570).empty() && prompt_stops(40, 0, 20, 0).empty(), "archive: no stops after known tokens");
    chk(part_here(24576, 30000, 16384) && !part_here(24576, 30000, 24000) && !part_here(4096, 30000, 0) && !part_here(24570, 30000, 0), "archive: states where a chunk ends anyway");
    chk((prompt_stops(90000, 0, 0, 5000) == std::vector<int>{4992}), "archive: stop where a known conversation is left");
    std::vector<Saved> st; for (int i = 1; i <= 20; i++) st.push_back({i, (Saved::Kind)(i == 1 ? 0 : 1 + i % 3), nullptr});
    thin_states(st); chk(st.size() == 1 + CK_PARTS + CK_PROMPTS + CK_REPLY && st[0].pos == 1 && st.back().pos == 20, "archive: states that stay");
    chk(!skip_archive(0, 100, 0) && skip_archive(4096, 1500, 0) && !skip_archive(4096, 4096, 0), "archive: least tokens, no system prompt");
    chk(skip_archive(4096, 4695, 600) && !skip_archive(4096, 4696, 600) && skip_archive(4096, 500, 600), "archive: least tokens count behind the system prompt");
    part("archive");
}

// [m5-archive-side] requests that branch off a conversation, with pages shared as the server does it (Handle::start, save_rows): full pages up to where it started are its parent's. Blobs count the bytes
// that they have on 3 cards (18.2 MB a page, 31.7 MB a state) and map 4 KB
static void archive_side() {
    constexpr size_t ROW = 5940, STATE = 31653888;
    auto blob = [](size_t n) { auto b = std::make_shared<HostBlob>(4096, n); b->written(); return b; };
    auto look = [](Archive& a, const std::vector<int>& t) { return a.find(t.data(), (int)t.size(), true, {}); };
    auto more = [](std::vector<int> t, int n, int salt) { for (int i = 0; i < n; i++) t.push_back((int)(((unsigned)t.size() * 7919u + salt * 104729u) % 50000)); return t; };
    // a request as the server ends it: starts at the longest known state, keeps that state, its prompt's and its reply's
    auto run = [&](Archive& a, const std::vector<int>& p, int reply, int salt) {
        const Hit h = look(a, p);
        auto c = std::make_shared<Conv>();
        c->toks = more(p, reply, salt), c->prompt = (int)p.size();
        const int from = h.st.pos, n = (int)c->toks.size();
        if (h.c) { c->kv.assign(h.c->kv.begin(), h.c->kv.begin() + from / KVPG), c->st.push_back(h.st); }
        a.fits(ROW * (n - from / KVPG * KVPG) + 2 * STATE);
        for (int i = (int)c->kv.size(); i < kv_pages(n); i++) c->kv.push_back(blob(ROW * std::min(KVPG, n - i * KVPG)));
        if ((int)p.size() - 1 > from) c->st.push_back({(int)p.size() - 1, Saved::prompt, blob(STATE)});
        c->st.push_back({n, Saved::reply, blob(STATE)});
        a.put(c);
        return c->toks;
    };
    {   // the parent, label requests in place of its reply, a branch behind it
        Archive a(64);
        const auto p = more({}, 20000, 1), m = run(a, p, 600, 2);
        run(a, more(p, 142, 3), 341, 4), run(a, more(p, 144, 5), 200, 6);
        chk(a.size() == 3 && look(a, more(m, 900, 7)).st.pos == 20600, "archive: after two label requests the parent goes on behind its reply");
        run(a, more(m, 500, 8), 700, 9);
        chk(a.size() == 3 && look(a, more(m, 900, 7)).st.pos == 20600, "archive: a branch behind the reply takes the parent's place and has its last state");
        auto c = std::make_shared<Conv>();                 // holds every token, but no state there: the older one is still of use
        c->toks = more(more(m, 900, 7), 300, 10), c->prompt = 21500, c->kv = {blob(ROW)}, c->st = {{21499, Saved::prompt, blob(STATE)}}, a.put(c);
        chk(look(a, more(m, 800, 11)).st.pos == 20600, "archive: a longer entry without the state at its end leaves it there");
    }
    {   // what find() says is what a plain comparison with every entry says, whichever pages are shared
        std::mt19937 r(3);
        Archive a(64);
        std::vector<std::vector<int>> all = {run(a, more({}, 9000, 1), 300, 2)};
        for (int i = 0; i < 300; i++) {
            const auto& o = all[r() % all.size()];
            std::vector<int> p(o.begin(), o.begin() + 1 + r() % o.size());
            p = more(p, 1 + r() % 4000, 10 + i);
            int best = 0;
            for (auto& q : all) best = std::max(best, (int)(std::mismatch(q.begin(), q.begin() + std::min(q.size(), p.size()), p.begin()).first - q.begin()));
            chk(a.find(p.data(), (int)p.size(), false, {}).common == best, "archive: tokens in common with any entry");
            all.push_back(run(a, p, 1 + r() % 600, 1000 + i));
        }
    }
    {   // ten agents of 300,000 tokens, eleven label requests each: what a lookup costs, and an archive that is too small for them
        for (double gb : {128., 10.}) {
            Archive a(gb);
            const auto shared = more({}, 25000, 1);
            std::vector<std::vector<int>> m;
            for (int i = 0; i < 10; i++) m.push_back(run(a, more(shared, 270000, 10 + i), 600, 2));
            bool below = true;
            for (int t = 0; t < 11; t++) for (int i = 0; i < 10; i++) {
                const auto p = more(m[i], 400, 100 + t);
                m[i] = run(a, p, 300, 3), run(a, more(p, 142, 200 + t), 341, 4);
                below &= HostBlob::held() <= (long long)(gb * 1073741824.);
            }
            const auto p = more(m[9], 400, 999);
            const auto t0 = std::chrono::steady_clock::now();
            const Hit h = look(a, p);
            const auto t1 = std::chrono::steady_clock::now();
            int plain = 0;
            for (int i = 0; i < a.size(); i++) plain += (int)(std::mismatch(m[9].begin(), m[9].end(), p.begin()).first - m[9].begin()) > 0;
            const auto t2 = std::chrono::steady_clock::now();
            auto ms = [](auto x, auto y) { return std::chrono::duration<double, std::milli>(y - x).count(); };
            printf("  ten agents, archive of %.0f GiB: %d entries, %.1f GB; a lookup %.2f ms, with every token of every entry %.2f ms\n", gb, a.size(), HostBlob::held() / 1e9, ms(t0, t1), ms(t1, t2));
            chk(below, "archive: ten agents: never above its size"), chk(h.st.pos == (int)m[9].size() && plain == a.size(), "archive: ten agents: the last one has all of its rows");
            chk((look(a, more(m[0], 400, 998)).st.pos == (int)m[0].size()) == (gb > 100), "archive: ten agents: the least recently used one goes, and only when there is no room");
        }
    }
    chk(HostBlob::held() == 0, "archive: memory is counted back");
    part("archive, branches");
}

// [m5-vision] pages lent to the vision encoder: whole 2 MB chunks inside runs of free pages, all or nothing, `keep` pages stay free, back with unlend
static void lend() {
    const long long pb = 6377472, C = 2 << 20;                 // a page of the VRAM mode is no multiple of a chunk
    KvPool p(40);
    const int left = p.left();
    chk(KvPool::covered({5}, pb, C) == 2 * C && KvPool::covered({5, 6}, pb, C) == 5 * C && KvPool::covered({5, 7}, pb, C) == 4 * C, "lend: chunks inside runs");
    chk(p.lend(20 * C, pb, C, false, 2) && !p.lent().empty() && p.left() == left - (int)p.lent().size(), "lend: from the top");
    chk(KvPool::covered(p.lent(), pb, C) >= 20 * C && *std::min_element(p.lent().begin(), p.lent().end()) > 30, "lend: covers, highest pages");
    chk(!p.lend(C, pb, C, false, 0), "lend: once until it is back");
    PageSet s;
    chk(p.start(s, 3 * KVPG) && *std::max_element(s.kv.begin(), s.kv.end()) < *std::min_element(p.lent().begin(), p.lent().end()), "lend: lent pages are not handed out");
    p.give(s), p.unlend();
    chk(p.left() == left && p.lent().empty(), "lend: all back");
    chk(!p.lend(1000 * C, pb, C, false, 0) && p.left() == left, "lend: all or nothing");
    chk(!p.lend(C, pb, C, false, left), "lend: keep");
    KvPool r(400, 5);                                          // K/V in host RAM: index pages of 1.22 MB, from the bottom
    const int rl = r.left();
    chk(r.lend(300LL << 20, 1277952, C, true, 0) && *std::max_element(r.lent().begin(), r.lent().end()) < 2 * rl / 3, "lend: ram mode from the bottom");
    bool all = true;                                           // what the engine checks before it unmaps them (step_pool.cuh): the ram mode lends pages 1 .. 4 first
    for (int x : r.lent()) all &= pool_page(x, 400, 5);
    chk(all && *std::min_element(r.lent().begin(), r.lent().end()) == 1, "lend: ram mode lends pages the engine accepts, from page 1");
    chk(!pool_page(0, 400, 5) && !pool_page(5, 400, 5) && !pool_page(9, 400, 5) && pool_page(4, 400, 5) && pool_page(10, 400, 5) && !pool_page(1, 400, 1) && pool_page(2, 400, 1), "pool_page");
    r.unlend();
    chk(r.left() == rl, "lend: ram mode back");
    part("lend");
}

// Pieces of a prompt from any position: they end at multiples of 32 of the conversation or at the prompt's end and hold no more rows than the budget
static void pieces() {
    for (int at : {0, 5, 992, 1003, 1023}) for (int n : {1, 20, 33, 600, 4096, 8181, 8192, 8200, 12000, 300000}) for (int b : {32, 480, 4096, 8192})
        for (int a = at, to; a < at + n; a = to) {
            to = piece_end(a, at + n, b);
            chk(to > a && to - a <= b && (to == at + n || (to < at + n && to % 32 == 0)), "piece_end");
            if (to <= a) break;
        }
    part("pieces of a prompt");
}
// the tokens that a card selects for in a lane of many conversations, against the buffer of its selections (review of four cards: own + 32 was too small)
static void selections() {
    bool over = false;                                       // a lane beyond the old buffer exists
    for (int ng = 2; ng <= 4; ng++) for (int pg : {1, 2}) for (int g = 0; g < ng; g++) {
        const int cap = 4224, own = cap / ng + 1;
        auto share = [&](int n) {                            // the most of n tokens that card g can get
            int m = 0;
            for (int p : {0, 1}) m = std::max(m, sel_part(n, p, g + 1, pg, ng) - sel_part(n, p, g, pg, ng));
            return m;
        };
        for (int ns = 1; ns <= MAXR; ns++) for (int n = 1; n * ns <= cap; n++) {   // ns - 1 equal pieces and one with the rest of the lane
            const int sum = (ns - 1) * share(n) + share(cap - (ns - 1) * n);
            chk(sum <= own + SEL_SPARE, "selections of a card in one lane"), over |= sum > own + MAXR;
        }
        for (int n : {1, 2, 3, 5, 136, 4096}) for (int p : {0, 1}) {   // the shares follow each other and cover all tokens
            chk(sel_part(n, p, 0, pg, ng) == 0 && sel_part(n, p, ng, pg, ng) == n, "first and last share");
            chk(sel_part(n, p, g + 1, pg, ng) >= sel_part(n, p, g, pg, ng), "shares in order");
            const int t = sel_part(n, p, g, pg, ng);
            chk(!g || t == n || (p + t) % pg == 0, "a group stays whole");
        }
    }
    chk(over, "the case that the old buffer did not hold");
    part("selections of a lane");
}

// 7. Blocks of a selection wait for each other: how many an SM holds, from the registers of each launch that has one (cuobjdump -res-usage of the
// 2.6.0 build, the larger of the two K/V formats), against the 256 blocks of a 1M context
static void smblocks() {
    chk(sm_blocks(128, 3328, 128) == 4 && sm_blocks(129, 3328, 128) == 3 && sm_blocks(168, 3328, 128) == 3 && sm_blocks(169, 3328, 128) == 2, "blocks per SM at the register steps");
    chk(sm_blocks(16, 0, 384) == 4 && sm_blocks(16, 51200, 128) == 2, "blocks per SM: threads and shared memory");
    struct { const char* what; int r86, r89, r120; } K[] = {{"one row", 128, 128, 96}, {"MTP pass", 128, 128, 95}};
    for (auto& k : K) for (int regs : {k.r86, k.r89, k.r120}) chk(64 * sm_blocks(regs, 3328, 128) >= 256, "64 SMs hold the selection of one row at 1M");
    // several rows (168) and more than 5 or 8 (172): a 3090 with 82 SMs needs the launch of its own there; 4090 (128) and 5090 (170, sm_120: 130, 138) hold all of them
    chk(82 * sm_blocks(168, 3328, 128) == 246 && 82 * sm_blocks(172, 3328, 128) == 164, "3090: joint launches up to 1,007,616 and 671,744 positions");
    chk(128 * sm_blocks(168, 3328, 128) >= 256 && 128 * sm_blocks(172, 3328, 128) >= 256 && 170 * sm_blocks(138, 3328, 128) >= 256, "4090 and 5090: joint launches at 1M");
    part("blocks per SM");
}

// a token's row of router values as k_pf_gemm<.., P_MAP> writes and k_pf_route reads it: every place once, the latents of a card as its own old rows had them
static void routes() {
    std::vector<int> n(RTB / 2);
    for (int e = 0; e < NEXP; e++) { const unsigned m = rt_expert(e); chk(m == (unsigned)e * 4, "place of an expert's value"), n[m / 2]++, n[m / 2 + 1]++; }
    for (int c = 0; c < LAT; c++) {
        const unsigned m = rt_latent(c), at = m & 0x7fffffffu;
        chk(m >> 31 && at == (unsigned)(NEXP * 4 + (c / LATR_C * LATR_C + xperm(c % LATR_C)) * 2), "place of a latent"), n[at / 2]++;
    }
    for (int v : n) chk(v == 1, "a place of the router row is written once");
    chk(RTB % 16 == 0 && NEXP * 4 % 16 == 0, "16-byte loads of router rows");
}
// A matrix whose rows end inside a chunk of 8 blocks (4 cards: the GDP's wo, 12 blocks): packed with 12 blocks and, with more columns behind them, with 16. What the kernels read of the 12 (Tc, TcR:
// `left`; scales at min(left, 8) blocks) has to be the same bytes, and the group of 128 columns that is not there has the scale 0
static void ragged() {
    const int R = 64, A = 12, B = 16;
    std::vector<bf16> src((size_t)R * B * 32);
    for (auto& v : src) v = (bf16)(__float_as_uint(((int)(rng() % 2001) - 1000) * 1e-3f) >> 16);
    std::vector<float> sc((size_t)R * B);
    for (auto& s : sc) s = ldexpf(1, (int)(rng() % 8) - 6);
    for (int f : {I8, BF, F8}) {
        std::vector<char> d[2];
        for (int i = 0; i < 2; i++) {
            const int nb = i ? B : A;
            std::vector<bf16> gs((size_t)R * nb);
            d[i].assign((size_t)R / 16 * tc_tile(f, nb), (char)0x5a);
            PackP p{}; p.src = (unsigned char*)src.data(), p.sc = (unsigned char*)sc.data(), p.dst = d[i].data(), p.gs = gs.data(), p.fmt = f, p.tc = 1, p.rows = R, p.nb = nb, p.rstr = B * 64, p.sstr = B * 4;
            if (f == I8) all(R * (nb / 4), 256, [&] { k_pack_steps(p); });
            all(d[i].size() / 4, 256, [&] { k_pack(p, d[i].size() / 4, 1); });
        }
        const int ck = 8 * tc_blk(f) + tc_sc(f);
        for (int t = 0; t < R / 16; t++) {
            const char *a = d[0].data() + (size_t)t * tc_tile(f, A), *b = d[1].data() + (size_t)t * tc_tile(f, B);
            chk(!memcmp(a, b, ck), "ragged row: the whole chunk"), chk(!memcmp(a + ck, b + ck, (A - 8) * tc_blk(f)), "ragged row: codes of the partial chunk");
            const char *sa = a + ck + min(A - 8, 8) * tc_blk(f), *sb = b + ck + 8 * tc_blk(f);
            chk(sa + tc_sc(f) == a + tc_tile(f, A), "ragged row: the scales end the tile");
            if (f == I8) for (int g = 0; g < 8; g++) { const unsigned *x = (const unsigned*)sa + 2 * g, *y = (const unsigned*)sb + 2 * g; chk(x[0] == y[0] && x[0], "ragged row: steps of its last group"), chk(x[1] == 0, "ragged row: no step for the group behind the end"); }
            if (f == F8) for (int g = 0; g < 8; g++) { const unsigned *x = (const unsigned*)sa + 4 * g, *y = (const unsigned*)sb + 4 * g; chk(x[0] == y[0] && x[1] == y[1], "ragged row: scales of its last blocks"), chk(x[2] == 0 && x[3] == 0, "ragged row: scales behind the end"); }
        }
    }
    part("rows that end inside a chunk");
}
// bf16 rows put together from two pieces, as the loader does it for the decay (a row a head) and the betas (three) of a GDP layer: every row where BfRow reads it. Counted in tiles of 4 rows, 6 heads
// (4 cards) lost two decays and moved the betas; 8 and 12 heads (3 and 2 cards) are whole tiles and lie as before
static void pieces_of_rows() {
    for (int gh : {6, 8, 12}) for (int old = 0; old < 2; old++) {
        const int nb = 4, C = nb * 32, R = 4 * gh;
        std::vector<bf16> src((size_t)R * C);
        for (auto& v : src) v = (bf16)(1 + rng() % 60000);
        std::vector<char> d((size_t)R * nb * 64, 0);
        for (int k = 0; k < 2; k++) {
            const int at = k ? gh : 0, rows = k ? 3 * gh : gh;
            PackP p{}; p.src = (unsigned char*)(src.data() + (size_t)at * C), p.dst = d.data() + (old ? (u64)(at / 4) * row_tile(BF, nb) : row_at(BF, 0, nb, at)), p.fmt = BF, p.tc = 0, p.rows = rows, p.nb = nb, p.rstr = C * 2;
            const u64 words = (old ? (u64)(rows / 4) * row_tile(BF, nb) : row_at(BF, 0, nb, rows)) / 4;
            all(words, 256, [&] { k_pack(p, words, 1); });
            chk(row_whole(BF, 0, at) && row_whole(BF, 0, rows), "bf16 rows may begin anywhere");
        }
        const bool same = !memcmp(d.data(), src.data(), d.size());
        chk(old && gh == 6 ? !same : same, old ? "the count in tiles: wrong for 6 heads, right for 8 and 12" : "decay and betas in two pieces");
    }
    for (int f : {I8, F8, F4, BF}) for (int tc : {0, 1}) for (int r : {0, 16, 128}) chk(row_at(f, tc, 96, r) == (u64)r / (tc ? 16 : 4) * (tc ? tc_tile(f, 96) : row_tile(f, 96)) && row_whole(f, tc, r), "whole tiles lie where they lay");
    chk(!row_whole(F8, 1, 8) && !row_whole(I8, 0, 6) && !row_whole(BF, 1, 6), "tiles are not cut");
    part("rows in pieces");
}
// step_vram.cuh against what was measured on 3 cards and on 2 (mistral5.md): experts 14.87 and 22.31 GiB a card, the original mode 0.47 GiB more than the fast one; 197 B a token of the context, 32 less with 8 rows (computed)
static void vram() {
    const Share two = SHARE2;
    const double e3 = 28. * NEXP * expert_bytes(1365) / GIB, e2 = 28. * NEXP * expert_bytes(2048) / GIB;
    chk(fabs(e2 - 22.31) < 0.01 && fabs(e3 - 14.87) < 0.02, "experts of a card");
    const double t3 = tensor_bytes(SHARE3, true, true) / GIB, d = tensor_bytes(SHARE3, false, true) / GIB - t3;
    chk(fabs(d - 0.47) < 0.1, "original mode less fast mode, 3 cards");
    chk(beside_gib(true) > 0.8 && beside_gib(true) < 2.5 && fabs(beside_gib(true) - beside_gib(false)) < 0.1, "what a card holds besides the tensors");
    chk(fabs(grows_bytes(3, 32) - 196.7) < 0.1 && fabs(grows_bytes(3, 32) - grows_bytes(3, 8) - 32) < 0.1, "bytes a token of the context");
    chk(fabs(pool_bytes(3, false) - 1980) < 1 && fabs(pool_bytes(3, true) - 408) < 1, "bytes a position of the pool");
    // [m5-cold-context] issue #222: 2 cards of 16 and 12 GB with all experts in host RAM have the context that was asked for, not 4,096. Free before the load, less the reserve, 8 rows, K/V in VRAM
    // or index rows and a row cache of 8,192. context2 is what the engine calls (context_that_fits, step.cuh)
    auto ctx2 = [](double room, int cold, bool ram) { return context2(room, true, 8, cold, cold < 32 ? 0 : 80, ram, 8192); };
    chk(fabs(token2_kib(32, false) * 1024 - grows_bytes(2, 32) - pool_bytes(2, false)) < 1 && fabs(token2_kib(32, true) * 1024 - grows_bytes(2, 32) - pool_bytes(2, true)) < 7 && fabs((token2_kib(32, false) - token2_kib(8, false)) * 1024 - 48) < 1, "bytes a token of the context, 2 cards");
    chk(ctx2(10.5 - 0.47, 512, false) >= 262144 && ctx2(10.5 - 0.47, 512, true) >= 262144, "context of a 12 GB card, all experts in host RAM");
    chk(ctx2(10.5 - 0.47, 480, false) >= 262144 && ctx2(14.4 - 0.93, 373, false) >= 262144, "context of 12 and 16 GB cards, some experts in VRAM");
    chk(ctx2(10.5 - 0.47, 300, false) < 4096, "a card that is too small for the experts it is to hold");
    chk(fabs(fixed2_gib(true, 512, 80) - 0.35 - 5.0) < 0.15, "fixed bytes of a card of two, all experts in host RAM: measured 5.0 GiB with 8 rows");
    // [m5-2c-kvram] two cards, K/V rows in host RAM by default: what the experts leave free serves the context that is asked for by the reckoning of the start (context_that_fits), a pool with more room for 8
    // conversations than the one on the cards had, and for 32 short ones (1,202,176 positions, a state 14,336), the largest image beside a whole conversation, and what M5_KV_RAM_TOKENS asks for, up to the 4 GiB of before. Measured on
    // two 3090 with 2.07 GiB: 2,281,472 positions, 8.6 % more than reckoned (qengine Q50)
    chk(fabs(pool2_ram(2.0705, 262144, 32, 32768) / 2281472 - 0.92) < 0.01, "two cards: the pool against the measured one");
    if (NG == 2)                                           // (KVPG is that of the build)
    for (int rows : {8, 32}) for (int cache : {8192, 32768}) for (int ctx = 8192; ctx <= 1 << 20; ctx += 8192) {
        const double k = keep2_ram(ctx, rows, cache, 0, 0), i = keep2_ram(ctx, rows, cache, 0, 750e6), big = keep2_ram(ctx, rows, cache, 2e6, 0), huge = keep2_ram(ctx, rows, cache, 1e9, 0);
        chk((k - 0.68 + rows2_gib(rows) - cache2_gib(true, cache)) * 1048576. / token2_kib(rows, true) - SPG * KVPG >= ctx * 0.998, "two cards: the context that is asked for");
        chk(pool2_ram(k, ctx, rows, cache) - 8 * ST2 >= 1202176 - 8 * 14336, "two cards: 8 conversations have more room than with the rows on the cards");
        chk(pool2_ram(k, ctx, rows, cache) >= 32 * (ST2 + 2 * KVPG) * (ctx <= 1 << 18), "two cards: 32 short conversations at once");
        chk(pool2_ram(big, ctx, rows, cache) >= 2e6 - 1 && huge <= std::max(4., k), "two cards: the pool that is asked for, within 4 GiB");
        chk(pool2_ram(i, ctx, rows, cache) * pool_bytes(2, true) - 750e6 >= ctx * pool_bytes(2, true) - 1, "two cards: an image beside a whole conversation");
        chk(k < 2.2, "two cards: nearly half of the 4 GiB holds experts");
    }
    chk(all2_gib(true) > 30 && all2_gib(true) < 33 && all2_gib(false) < 34, "cards of 48 GB hold all experts: their rows stay there");
    for (int cold = 0; cold <= 512; cold++) for (bool g : {true, false}) chk(fixed2_gib(g, cold, cold < 32 ? 0 : 80) <= 21.0 && fixed2_gib(g, cold + 1, 80) <= fixed2_gib(g, cold, 80), "never less context than before, never less for more experts in host RAM");
    printf("  tensors of a card, GiB, fast / original: 2 cards %.2f / %.2f, 3 cards %.2f / %.2f, 4 cards %.2f / %.2f; besides them %.2f / %.2f (32 rows)\n", tensor_bytes(two, true, true) / GIB, tensor_bytes(two, false, true) / GIB, t3, t3 + d,
           tensor_bytes(SHARE4, true, true) / GIB, tensor_bytes(SHARE4, false, true) / GIB, beside_gib(true), beside_gib(false));
    printf("  4 cards before the pool: 32 rows %.2f, 16 rows %.2f, 8 rows %.2f GiB; a position of the pool %.0f B, %.0f with K/V in host RAM; a token of the context %.0f B, %.0f with 8 rows; one cold expert a layer %.1f MB\n", beside_gib(true) + tensor_bytes(SHARE4, true, true) / GIB,
           beside_gib(true) + tensor_bytes(SHARE4, true, true) / GIB - 16 * ROWS_GIB, beside_gib(true) + tensor_bytes(SHARE4, true, true) / GIB - 24 * ROWS_GIB, pool_bytes(4, false), pool_bytes(4, true), grows_bytes(4, 32), grows_bytes(4, 8), 28 * expert_bytes(1024) / 1e6);
    part("VRAM before the load");
}
// The GDP's wo whole on every card (load_own.cuh): the cards' pieces one behind the other, as the loader packs them, read by PfW<I8S> as one matrix: codes and steps of every column of the source. A piece
// of 4 cards ends in the middle of a chunk of 256 columns
static void owners() {
    using W = PfW<I8S>;
    constexpr int C = 1536, piece = GOR;
    std::vector<bf16> src((size_t)H * C);
    for (auto& v : src) v = (bf16)(__float_as_uint(((int)(rng() % 2001) - 1000) * ldexpf(1e-3f, -(int)(rng() % 3))) >> 16);
    std::vector<char> d(NG * W::PB);
    std::vector<bf16> gs((size_t)H * (piece / 128));
    chk(W::NB * 32 == piece && NG * piece == C, "columns of the pieces");
    for (int g = 0; g < NG; g++) {
        PackP p{}; p.src = (unsigned char*)(src.data() + g * piece), p.dst = d.data() + g * W::PB, p.gs = gs.data(), p.fmt = I8, p.tc = 1, p.rows = H, p.nb = piece / 32, p.rstr = C * 2;
        all(H * (piece / 128), 256, [&] { k_pack_steps(p); });
        all(W::PB / 4, 256, [&] { k_pack(p, W::PB / 4, 1); });
    }
    auto val = [&](int r, int c) { return lo(src[(size_t)r * C + c]); };
    auto stp = [&](int r, int u) { float m = 0; for (int i = 0; i < 128; i++) m = std::max(m, fabsf(val(r, u * 128 + i))); return lo((bf16)((__float_as_uint(std::max(m, 1e-30f) / 127.f) + 0xffffu) >> 16)); };
    for (int n = 0; n < 200; n++) {
        const int row0 = (int)(rng() % (H / 64)) * 64, warp = rng() % 4, lane = rng() % 32, r = row0 + warp * 16 + (lane >> 2), t = lane & 3;
        for (int u = 0; u < C / 128; u++) {
            const uint4 z = W::scales(d.data(), C / 32, row0, u, warp, lane);
            float a, b;
            W::step(z, 0, a, b);
            chk(a == stp(r, u) && b == stp(r + 8, u), "step of a group of 128 columns");
        }
        chk(W::scales(d.data(), C / 32, row0, C / 128, warp, lane).x == 0, "behind the last group");
        for (int ks = 0; ks < C / 64; ks++) {
            std::vector<char> st((size_t)(warp + 1) * 2 * W::TB);   // the tile as PfW<I8>::issue copies it
            const int k = ks % W::HP;
            memcpy(st.data() + warp * 2 * W::TB, d.data() + ks / W::HP * W::PB + (size_t)(row0 / 16 + warp) * tc_tile(I8, W::NB) + PfW<I8>::chunk(W::NB, k >> 2) + (k & 3) * 2 * W::TB, 2 * W::TB);
            for (int h = 0; h < 2; h++) {
                unsigned a[8];
                W::frag(a, st.data(), h, 2 * ks + h, {}, warp, lane);
                for (int i = 0; i < 8; i++) for (int e = 0; e < 2; e++) {
                    const int row = r + 8 * (i & 1), c = ks * 64 + h * 32 + 16 * (i >> 2) + 8 * (i >> 1 & 1) + 2 * t + e;
                    const float f = lo(e ? a[i] >> 16 : a[i]) * W::fin, q = val(row, c) / stp(row, c / 128);
                    chk(f == rintf(q), "code of a column");
                }
            }
        }
    }
    chk(LT16 == LAT * 2 + LAT / 32 * 2 && LT16 % 16 == 0 && LK16 % 16 == 0, "rows of int16 sums");
    part("whole wo for the owner of a token");
}
int main() {
    ragged(), pieces_of_rows(), owners(), vram();
    smblocks(), costs(), kvsplit(), slots(), archive(), archive_side(), lend(), pieces(), selections();
    for (int f : {F8, F4}) { std::vector<int> s(128); for (int q = 0; q < 128; q++) { chk(cpos(f, crow(f, q)) == q, "crow/cpos"); s[crow(f, q)]++; } for (int v : s) chk(v == 1, "crow not a permutation"); }
    f8(3072 / 12, 43, 1), f8(256, 42, 1), f8(256, 64, 2), f4(43), f4(42), f4_tiles(1376);
    head();
    part("layouts and head");
    links(), routes(), units(), config(), gather(), tags(), places(), commits(), sizes(), sampler();
    printf("%s: %ld values ok, %ld failures\n", bad ? "FAILED" : "ok", ok, bad);
    return bad ? 1 : 0;
}
