// CPU check of the Mistral 5 engine's column layouts of w2 and of its 4-bit head screen; compiles the engine's own device
// headers with the CUDA names below. Build: g++ -std=c++20 -O2 -w -I src tests/mistral5_layout_unit.cpp -o /tmp/m5l && /tmp/m5l (or ctest)
// 1. Both column forms, packed by the loader's kernels, hold the codes and scales of the source rows.
// 2. The screen's bound is never below the exact logit, and screen, threshold and candidates give the argmax of the exact head,
//    with inputs aimed at the rounding error of a row, equal rows and rows that differ in one bit.
// 3. The prefill's small arithmetic (review 3): int16 partials with NaN, Inf, zeros and the largest values (M1); the change of unit of the INT8 sums
//    against exact arithmetic up to 2^28 (M2); a Config with gdp8 = false alone runs no lossy step (L1); the first gathered position (L2).
// 4. Steps with several rows (review 4): places of the rows (L4), the list of a commit (M3). Batches (review 5): sizes of steps and passes.
// 5. The noise of the sampler (M7a).
// 6. The split K/V cache: every position has one place on one card, places grow with the position, the cards fill evenly and card 1 never holds more than another.
#include <algorithm>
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
#define __grid_constant__
#define __launch_bounds__(...)
struct D3 { int x = 0, y = 0; };
static D3 blockIdx, blockDim, threadIdx;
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
static unsigned __byte_perm(unsigned a, unsigned, unsigned) { return a; }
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
static uint2 make_uint2(unsigned x, unsigned y) { return {x, y}; }
constexpr int LATR_C = LAT / 3;                          // as in moe.cuh
#include "models/mistral5/kernels/prefill_gemm.cuh"
#include "models/mistral5/kernels/prefill_gemm8.cuh"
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
    chk(r.gdp8 && r.exp8 && r.link16 && r.gdpx8, "config: the fast mode");
    c.exp8 = true, c.link16 = true, r = c.resolved();
    chk(r.exp8 && r.link16 && !r.gdpx8, "config: single lossy steps of the original mode");
    c = Config(), c.exp8 = false, r = c.resolved();
    chk(!r.exp8 && r.link16 && r.gdpx8, "config: a lossy step switched off");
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
// after it. The chances of the drafts are the same in all runs. Tokens per ms of `rounds` rounds
struct Clock {
    BatchCosts b;
    double now = 0., busy = 0.;                            // s; the card is busy with a fill pass until then
    std::mt19937 rnd{5};
    Clock() : b(true) {}
    double run(int c, float speed, int rounds) {
        double tok = 0, ms = 0;
        for (int i = 0; i < rounds; i++) {
            std::vector<float> P;
            for (int s = 0; s < c; s++) { float p = 1.f; for (int d = 0; d < 5; d++) p *= 0.6f + 0.4f * ((rnd() >> 8) & 1023) / 1023.f, P.push_back(p); }
            std::sort(P.begin(), P.end(), std::greater<float>());
            const int k = b.plan(c, P, 0.f, MAXR).first;
            double got = c;
            for (int j = 0; j < SIZES[k] - c && j < (int)P.size(); j++) got += P[j];
            const double t = BATCH_MS[0][k] * speed;
            const double t0 = now;
            now = std::max(now, busy) + t * 1e-3;
            b.stepped(k, t0, now);
            tok += got, ms += t;
            if (i % 2) b.filled(size_for(c), now), busy = now + b.fill[size_for(c)] * 1e-3;   // every second round without drafts
            if (i % 3 == 0) now += 5e-5;                   // the caller takes its time
        }
        return tok / ms;
    }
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
    const int N = 102;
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
    Hit h = a.find(q.data(), 1000, true);
    chk(h.c && h.st.pos == 600 && h.common == 600, "archive: goes on at the end");
    h = a.find(q.data(), 600, true); chk(h.st.pos == 399, "archive: the last token always runs");
    q = seq(1000, 450, 7); h = a.find(q.data(), 1000, true);
    chk(h.st.pos == 399 && h.common == 450, "archive: another reply, from the end of the prompt");
    q = seq(1000, 100, 7); h = a.find(q.data(), 1000, true); chk(!h.c && h.common == 100, "archive: no state early enough");
    a.put(conv(seq(900, 900, 0), 700, {600, 900}, M)); chk(a.size() == 1, "archive: a longer conversation replaces the one it continues");
    a.put(conv(seq(950, 750, 5), 800, {699, 950}, M)); chk(a.size() == 1, "archive: so does one that continues from the end of the prompt");
    a.put(conv(seq(950, 300, 9), 800, {256, 950}, M)); chk(a.size() == 2, "archive: a branch before that stays beside it");
    q = seq(1000, 750, 5); h = a.find(q.data(), 1000, true); chk(h.st.pos == 950, "archive: the older one is found"), h = Hit{};
    const long long d = a.dropped;
    chk(!a.fits(9 * M) && a.size() == 2 && a.dropped == d, "archive: nothing goes for what can never fit");
    chk(a.fits(7 * M - 64 * 1024) && a.size() == 1 && a.dropped == d + 1, "archive: one goes");
    h = a.find(q.data(), 1000, false); chk(h.st.pos == 950, "archive: the least recently used one went"), h = Hit{};
    a.clear(); chk(HostBlob::held() == 0 && HostBlob::due() == 0, "archive: memory is counted back");
    chk((prompt_stops(30000, 0, 700, 0) == std::vector<int>{672, 8192, 16384, 24576}), "archive: stops of a new prompt");
    chk((prompt_stops(30000, 24000, 700, 24000) == std::vector<int>{24576}) && prompt_stops(30000, 24570, 700, 24570).empty() && prompt_stops(40, 0, 20, 0).empty(), "archive: stops after known tokens");
    chk((prompt_stops(90000, 0, 0, 5000) == std::vector<int>{4992, 65536, 73728, 81920}), "archive: stop where a known conversation is left");
    std::vector<Saved> st; for (int i = 1; i <= 20; i++) st.push_back({i, (Saved::Kind)(i == 1 ? 0 : 1 + i % 3), nullptr});
    thin_states(st); chk(st.size() == 1 + CK_PARTS + CK_PROMPTS + CK_REPLY && st[0].pos == 1 && st.back().pos == 20, "archive: states that stay");
    chk(!skip_archive(0, 100, 0) && skip_archive(4096, 1500, 0) && !skip_archive(4096, 4096, 0), "archive: min tokens without system prefix");
    chk(skip_archive(4096, 4500, 600) && !skip_archive(4096, 4696, 600) && skip_archive(4096, 500, 600), "archive: min tokens counts tail past system prefix");
    part("archive");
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

int main() {
    smblocks(), costs(), kvsplit(), slots(), archive(), lend();
    for (int f : {F8, F4}) { std::vector<int> s(128); for (int q = 0; q < 128; q++) { chk(cpos(f, crow(f, q)) == q, "crow/cpos"); s[crow(f, q)]++; } for (int v : s) chk(v == 1, "crow not a permutation"); }
    f8(3072 / 12, 43, 1), f8(256, 42, 1), f8(256, 64, 2), f4(43), f4(42);
    head();
    part("layouts and head");
    links(), units(), config(), gather(), tags(), places(), commits(), sizes(), sampler();
    printf("%s: %ld values ok, %ld failures\n", bad ? "FAILED" : "ok", ok, bad);
    return bad ? 1 : 0;
}
