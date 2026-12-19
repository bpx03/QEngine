// [d8-tests] regression tests of the q27-rows review fixes and the gemm_d8 basics.
// Needs a CUDA card (sm_80+); without one it exits 77 (ctest: skipped). Random weights at minimal shapes, card 0.
//  - h1:     the 27B multi-row MLP (Worker::mm4): gate_up on d8 at 17..32 rows, then down (K <= 6144: the 3-card /
//            uneven-split shard) on the H16 GEMV must read the d8 GLU's bf16 act, not the caller's stale XH copy
//            (review H1). Exact: down = gemv_w4h over xh_pack(act) bit for bit.
//  - m1:     the d8 launch grid never exceeds the work units (review M1), every block gets a non-empty unit range,
//            and gemm_d8_ok refuses shapes with fewer than 256 units; the minimal accepted shape runs and is right.
//  - l3:     gemm_d8_ok refuses a GLU matrix whose output width n / 2 exceeds kD8MaxK (review L3).
//  - basics: d8 at 17, 24, 32, 41, 48, 56, 57, 64 rows (tails not a multiple of 8): its int8 codes + scales = the old W4A8
//            path's (x_to_i8<64>) bit for bit (the W4A8 GEMM on its own pre-pass vs on d8's int8: equal outputs); d8's
//            output = an exact fp64 sum over those int8 products up to fp32 rounding (1e-6 of sum |terms|), = the W4A8
//            output up to the fp32 sum order; run-to-run bit-identical; the GLU int8 hand-off into down = down's own
//            pre-pass, bit for bit.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <compare>
#include <concepts>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numbers>
#include <random>
#include <semaphore>
#include <set>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>
// Worker::mm4 and its state are private: the test drives the real inline code (every system header is included above,
// so the redefinition reaches only the engine's own headers)
#define private public
#include "models/q27/engine_worker.h"
#undef private

#define EXPECT(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
static int fails = 0;

namespace {

std::mt19937 rng(12345);

template <class T>
T* dev_alloc(size_t n) {
    T* p = nullptr;
    CUDA_CHECK(cudaMalloc((void**)&p, n * sizeof(T)));
    CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}
template <class T>
std::vector<T> to_host(const T* d, size_t n) {
    std::vector<T> h(n);
    CUDA_CHECK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

// a random INT4 matrix: compressed-tensors codes (u = w + 8, kept on the host for the reference) repacked into W4
struct Mat {
    W4 w;
    int n = 0, k = 0;
    std::vector<uint8_t> u;  // [n][k]
    std::vector<float> s;    // [n][k / 128] (bf16 values)
};
Mat make_mat(int n, int k, bool glu) {
    Mat m;
    m.n = n;
    m.k = k;
    m.u.resize((size_t)n * k);
    m.s.resize((size_t)n * (k / 128));
    std::vector<int32_t> q((size_t)n * k / 8);
    std::vector<bf16> sb(m.s.size());
    for (auto& v : m.u) v = rng() & 15;
    for (size_t i = 0; i < q.size(); i++) {
        uint32_t wd = 0;
        for (int e = 0; e < 8; e++) wd |= (uint32_t)m.u[i * 8 + e] << (4 * e);
        q[i] = (int32_t)wd;
    }
    std::uniform_real_distribution<float> ds(0.001f, 0.011f);
    for (size_t i = 0; i < sb.size(); i++) {
        sb[i] = __float2bfloat16(ds(rng));
        m.s[i] = __bfloat162float(sb[i]);
    }
    int32_t* dq = dev_alloc<int32_t>(q.size());
    bf16* dsc = dev_alloc<bf16>(sb.size());
    CUDA_CHECK(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dsc, sb.data(), sb.size() * 2, cudaMemcpyHostToDevice));
    uint4* wq = dev_alloc<uint4>((size_t)n * k / 32);
    bf16* ws = dev_alloc<bf16>(sb.size());
    repack_w4(dq, dsc, n, k, wq, ws, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(dq);
    cudaFree(dsc);
    m.w = W4{wq, ws, n, k, glu};
    return m;
}
bf16* rand_x(int t, int k, std::vector<bf16>* host = nullptr) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(1.f, 4.f);
    std::vector<bf16> h((size_t)t * k);
    for (int r = 0; r < t; r++) {
        const float a = ud(rng);
        for (int i = 0; i < k; i++) h[(size_t)r * k + i] = __float2bfloat16(nd(rng) * a);
    }
    bf16* d = dev_alloc<bf16>(h.size());
    CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
    if (host) *host = h;
    return d;
}
bool same_bits(const void* a, const void* b, size_t bytes) {
    std::vector<uint8_t> ha(bytes), hb(bytes);
    CUDA_CHECK(cudaMemcpy(ha.data(), a, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hb.data(), b, bytes, cudaMemcpyDeviceToHost));
    return std::memcmp(ha.data(), hb.data(), bytes) == 0;
}

// ---------------------------------------------------------------- l3 / m1 (host rules)
void test_l3() {
    // n / 2 = 34944 > kD8MaxK = 34816; k 128: 273 units (>= 256), every other condition holds
    W4 glu{nullptr, nullptr, 69888, 128, true};
    W4 plain = glu;
    plain.glu = false;
    EXPECT(!gemm_d8_ok(glu, 24));
    EXPECT(gemm_d8_ok(plain, 24));  // control: only the GLU width bound refuses it
    W4 glu_ok{nullptr, nullptr, 69632, 128, true};  // n / 2 = 34816: at the bound
    EXPECT(gemm_d8_ok(glu_ok, 24));
    printf("l3: GLU n %d (n/2 %d) ok=%d (want 0), plain ok=%d (want 1), n/2 34816 ok=%d (want 1)\n", glu.n, glu.n / 2,
           (int)gemm_d8_ok(glu, 24), (int)gemm_d8_ok(plain, 24), (int)gemm_d8_ok(glu_ok, 24));
}

// [q27-r64 review L1 / L3] 57..64 rows: 16-B aligned scales required only there; the shapes measured faster on gemm_w4
// stay off d8 there (and keep d8 up to 56 rows)
// [q27-tp3s] up to 32 rows the H16 GEMV keeps: N <= hidden with K <= 6144, and matrices below 1200 d8 units
void test_tp3s_rules() {
    const int H = 5120;
    struct C { int n, k; bool small; const char* what; } cs[] = {
        {5632, 5120, true, "TP3 DeltaNet in"}, {7168, 5120, true, "qkv TP2 / TP3"}, {5120, 2048, true, "TP3 DeltaNet out"},
        {5120, 5888, true, "TP3 down"}, {8192, 5120, false, "TP2 DeltaNet in"}, {11776, 5120, false, "TP3 gate_up"},
        {11520, 5120, false, "TP3 gate_up"}, {17408, 5120, false, "TP2 gate_up"}, {14336, 5120, false, "1 card qkv"},
        {16384, 5120, false, "1 card DeltaNet in"}, {34816, 5120, false, "1 card gate_up"}, {5120, 17408, false, "1 card down"}};
    int bad = 0;
    for (const C& c : cs) {
        const bool got = Worker::d8_h16_small(c.n, c.k, H);
        if (got != c.small) { bad++; printf("tp3s: %s %d x %d h16_small %d (want %d)\n", c.what, c.n, c.k, (int)got, (int)c.small); }
        EXPECT(got == c.small);
    }
    printf("tp3s rules: %d of %zu shapes as wanted\n", (int)(sizeof(cs) / sizeof(cs[0])) - bad, sizeof(cs) / sizeof(cs[0]));
}

void test_r64_rules() {
    W4 a{nullptr, reinterpret_cast<const bf16*>(uintptr_t(8)), 34816, 5120, true};  // scales 8-B aligned only
    EXPECT(gemm_d8_ok(a, 56));
    EXPECT(!gemm_d8_ok(a, 57));
    W4 gu1{nullptr, nullptr, 34816, 5120, true}, gu2{nullptr, nullptr, 17408, 5120, true};
    W4 dn2{nullptr, nullptr, 8192, 5120, false}, o3{nullptr, nullptr, 5120, 2048, false}, o1{nullptr, nullptr, 5120, 6144, false};
    EXPECT(gemm_d8_ok(gu1, 64) && gemm_d8_ok(o1, 64));
    EXPECT(!gemm_d8_ok(gu2, 64) && !gemm_d8_ok(dn2, 57) && !gemm_d8_ok(o3, 64));
    EXPECT(gemm_d8_ok(gu2, 56) && gemm_d8_ok(dn2, 56) && gemm_d8_ok(o3, 56));
    printf("r64 rules: misaligned scales ok at 56 / 57 = %d / %d (want 1 / 0); 64 rows gate_up 34816 %d, o 5120x6144 %d "
           "(want 1), TP2 gate_up 17408 %d, DN in 8192 %d, o 5120x2048 %d (want 0)\n", (int)gemm_d8_ok(a, 56),
           (int)gemm_d8_ok(a, 57), (int)gemm_d8_ok(gu1, 64), (int)gemm_d8_ok(o1, 64), (int)gemm_d8_ok(gu2, 64),
           (int)gemm_d8_ok(dn2, 57), (int)gemm_d8_ok(o3, 64));
}

void test_m1_rules() {
    // fewer than 256 units: refused (the owners would wait for blocks with no work)
    W4 small{nullptr, nullptr, 2048, 3968, false};  // 8 x 31 = 248 units
    EXPECT(!gemm_d8_ok(small, 24));
    W4 minw{nullptr, nullptr, 2048, 4096, false};  // 8 x 32 = 256 units
    EXPECT(gemm_d8_ok(minw, 24));
    // device grids of today's cards (1 block / SM: 82 .. 188) and larger ones (2 blocks / SM on a 228 KB part: 376;
    // a future change: 512): the launch never has more blocks than units, and every block gets >= 1 unit
    int bad = 0;
    for (int dg : {28, 82, 128, 170, 188, 255, 256, 257, 376, 512, 1024}) {
        for (const W4& w : {minw, W4{nullptr, nullptr, 2304, 3712, false}, W4{nullptr, nullptr, 8192, 2048, true}}) {
            if (!gemm_d8_ok(w, 24)) continue;
            const int total = w.n / 256 * (w.k / 128);
            const int G = gemm_d8_launch_grid(dg, w);
            if (G < 1 || G > total || G > dg) bad++;
            for (int b = 0; b < G; b++)  // the kernel's bstart split
                if ((long long)total * (b + 1) / G == (long long)total * b / G) { bad++; break; }
        }
    }
    EXPECT(bad == 0);
    printf("m1: 248 units ok=%d (want 0), 256 units ok=%d (want 1); grid > units or empty block: %d cases (want 0); "
           "grid(512, 256 units) = %d (want 256)\n",
           (int)gemm_d8_ok(small, 24), (int)gemm_d8_ok(minw, 24), bad, gemm_d8_launch_grid(512, minw));
}

// ---------------------------------------------------------------- basics: d8 vs exact int8 sum and vs W4A8
// d8's pre-pass output: packed int8 [t][k] (byte t*16 + j*4 + e of a 64-k chunk <- k 16 j + 2 t + {0, 8, 1, 9}[e]),
// records [k / 64][64][2] = (sx, -M sx)
void unpack_xq(const std::vector<int8_t>& xq, const std::vector<float>& xs, int t, int k, std::vector<int>& q,
               std::vector<double>& sx) {
    static const int off[4] = {0, 8, 1, 9};
    q.assign((size_t)t * k, 0);
    sx.assign((size_t)t * (k / 64), 0);
    for (int r = 0; r < t; r++)
        for (int c = 0; c < k / 64; c++) {
            for (int ln = 0; ln < 4; ln++)
                for (int j = 0; j < 4; j++)
                    for (int e = 0; e < 4; e++)
                        q[(size_t)r * k + c * 64 + 16 * j + 2 * ln + off[e]] = xq[(size_t)r * k + c * 64 + ln * 16 + j * 4 + e];
            sx[(size_t)r * (k / 64) + c] = xs[((size_t)c * 64 + r) * 2];
        }
}

void test_basics(int N, int K) {
    Mat A = make_mat(N, K, false);
    bf16* x = rand_x(64, K);
    float* y = dev_alloc<float>((size_t)64 * N);
    float* y2 = dev_alloc<float>((size_t)64 * N);
    float* yo = dev_alloc<float>((size_t)64 * N);
    float* y64 = dev_alloc<float>((size_t)64 * N);
    int8_t* xq = dev_alloc<int8_t>((size_t)64 * K);
    float* xs = dev_alloc<float>((size_t)(K / 64) * 64 * 2);
    // [q27-r64] the 64-row call (NT 8 instance): every row count's output must equal its rows of this one bit for bit
    gemm_d8_drop();
    gemm_d8(A.w, x, K, y64, N, 64, 0);
    {   // [q27-r64 review N4] head4's split (QE_D8_MAX < m): the second half runs on x + mh rows; its output must equal
        // rows mh .. 63 of the 64-row call (offset invariance; the prefix check below covers the first half)
        for (int mh : {28, 32}) {
            gemm_d8_drop();
            gemm_d8(A.w, x + (size_t)mh * K, K, y, N, 64 - mh, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            const bool hv = same_bits(y, y64 + (size_t)mh * N, (size_t)(64 - mh) * N * 4);
            printf("basics n %d k %d: rows %d..63 from a %d-row call on x + %d rows = the 64-row call's rows: %d\n", N, K,
                   mh, 64 - mh, mh, (int)hv);
            EXPECT(hv);
        }
    }
    for (int t : {17, 24, 32, 41, 48, 56, 57, 64}) {
        EXPECT(gemm_d8_ok(A.w, t));
        gemm_d8_drop();
        gemm_d8(A.w, x, K, y, N, t, 0);
        gemm_d8(A.w, x, K, y2, N, t, 0);
        gemm_d8_quant(x, K, K, t, xq, xs, 0);
        gemm_w4_i8(A.w, x, K, yo, N, t, 0, 64, 0, 2);
        CUDA_CHECK(cudaDeviceSynchronize());
        const bool rerun = same_bits(y, y2, (size_t)t * N * 4);
        // exact fp64 reference over the pre-pass's int8 values: sum_c sx[c] * sum_k q (u - 8) s[n][k / 128]
        std::vector<int> q;
        std::vector<double> sx;
        unpack_xq(to_host(xq, (size_t)t * K), to_host(xs, (size_t)(K / 64) * 64 * 2), t, K, q, sx);
        // the int8 result = the old W4A8 path's, bit for bit: the W4A8 GEMM of master (gemm_i8_kernel, group 64) once
        // on its own pre-pass (x_to_i8_old_kernel<64>) and once on d8's int8 codes / records handed in through the
        // producer hook (gemm_i8_prequant_ext, its layout: xq [t][k] byte 16 j + 4 u + e <- k 16 j + 2 u + {0, 8, 1, 9}[e],
        // records [t][k / 128][2 groups][2] = (sx, -M sx)): same kernel, same sum order, so the outputs are equal
        // bit for bit exactly when the codes and scales are
        const bool i8_eq = [&] {
            static const int off[4] = {0, 8, 1, 9};
            const std::vector<float> hxs = to_host(xs, (size_t)(K / 64) * 64 * 2);
            std::vector<int8_t> oq((size_t)t * K);
            std::vector<float> os((size_t)t * (K / 64) * 2);
            for (int r = 0; r < t; r++) {
                for (int j = 0; j < K / 16; j++)
                    for (int u = 0; u < 4; u++)
                        for (int e = 0; e < 4; e++)
                            oq[(size_t)r * K + 16 * j + 4 * u + e] = (int8_t)q[(size_t)r * K + 16 * j + 2 * u + off[e]];
                for (int c = 0; c < K / 64; c++) {
                    os[((size_t)r * (K / 64) + c) * 2] = hxs[((size_t)c * 64 + r) * 2];
                    os[((size_t)r * (K / 64) + c) * 2 + 1] = hxs[((size_t)c * 64 + r) * 2 + 1];
                }
            }
            int8_t* dq = dev_alloc<int8_t>(oq.size());
            float* dsr = dev_alloc<float>(os.size());
            float* ya = dev_alloc<float>((size_t)t * N);
            float* yb = dev_alloc<float>((size_t)t * N);
            gemm_w4_i8(A.w, x, K, ya, N, t, 0, 64, 0, 0);
            auto run_pre = [&] {
                CUDA_CHECK(cudaMemcpy(dq, oq.data(), oq.size(), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(dsr, os.data(), os.size() * 4, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemset(gemm_i8_sk_ctr(), 0, sizeof(int)));  // (the producer zeroes the stream-K counter)
                gemm_i8_prequant_ext(x, t, K, 64, dq, dsr);
                gemm_w4_i8(A.w, x, K, yb, N, t, 0, 64, 0, 0);
                CUDA_CHECK(cudaDeviceSynchronize());
                return same_bits(ya, yb, (size_t)t * N * 4);
            };
            const bool eq = run_pre();
            // control (first row count): one code moved by 1 must break the equality (the check sees int8 changes)
            if (t == 17) {
                oq[5] = oq[5] == 127 ? 126 : oq[5] + 1;
                const bool ctl = run_pre();
                EXPECT(!ctl);
                printf("basics n %d k %d: control, one int8 code + 1 -> W4A8 outputs bit-equal %d (want 0)\n", N, K, (int)ctl);
            }
            cudaFree(dq); cudaFree(dsr); cudaFree(ya); cudaFree(yb);
            return eq;
        }();
        const std::vector<float> hy = to_host(y, (size_t)t * N), ho = to_host(yo, (size_t)t * N);
        double worst = 0, worst_o = 0;
        size_t diff_bits = 0;
        for (int r = 0; r < t; r++)
            for (int n = 0; n < N; n++) {
                double ref = 0, mag = 0;
                for (int c = 0; c < K / 64; c++) {
                    long long acc = 0;
                    for (int i = c * 64; i < c * 64 + 64; i++)
                        acc += (long long)q[(size_t)r * K + i] * ((int)A.u[(size_t)n * K + i] - 8);
                    const double term = sx[(size_t)r * (K / 64) + c] * A.s[(size_t)n * (K / 128) + c / 2] * (double)acc;
                    ref += term;
                    mag += std::fabs(term);
                }
                const double tol = 1e-6 * mag + 1e-30;  // fp32 sums of K / 64 chunk terms (one int8 step is ~1e-5)
                worst = std::max(worst, std::fabs(hy[(size_t)r * N + n] - ref) / tol);
                worst_o = std::max(worst_o, std::fabs(hy[(size_t)r * N + n] - ho[(size_t)r * N + n]) / tol);
                diff_bits += hy[(size_t)r * N + n] != ho[(size_t)r * N + n];
            }
        CUDA_CHECK(cudaDeviceSynchronize());
        const bool rows_eq = same_bits(y, y64, (size_t)t * N * 4);
        printf("basics n %d k %d t %2d: rows = the 64-row call's rows bit for bit %d\n", N, K, t, (int)rows_eq);
        EXPECT(rows_eq);
        EXPECT(rerun);
        EXPECT(i8_eq);
        EXPECT(worst <= 1.0);
        EXPECT(worst_o <= 1.0);
        printf("basics n %d k %d t %2d: rerun bit-equal %d; int8 codes + scales = x_to_i8 (W4A8 on its own vs on d8's int8: "
               "bit-equal %d); d8 vs exact fp64 sum of the int8 products max %.3f of tol, vs W4A8 output (gemm_w4_i8 G 64) "
               "max %.3f of tol (tol = 1e-6 x sum |chunk terms|; %zu of %zu outputs differ in fp32 bits: sum order)\n",
               N, K, t, (int)rerun, (int)i8_eq, worst, worst_o, diff_bits, (size_t)t * N);
    }
    cudaFree(x); cudaFree(y); cudaFree(y2); cudaFree(yo); cudaFree(y64); cudaFree(xq); cudaFree(xs);
}

// GLU hand-off: down's int8 input from the d8 GLU epilogue = its own pre-pass over act, bit for bit
void test_handoff() {
    const int H = 2048, I = 4096;
    Mat GU = make_mat(2 * I, H, true), D = make_mat(H, I, false);
    bf16* x = rand_x(64, H);
    bf16* act = dev_alloc<bf16>((size_t)64 * I);
    float* y1 = dev_alloc<float>((size_t)64 * H);
    float* y2 = dev_alloc<float>((size_t)64 * H);
    // ([q27-r64 review M1] 56 / 57 / 64: the MT 2 GLU epilogue of NT 7 / NT 8 and its token-63 records)
    for (int t : {17, 24, 32, 56, 57, 64}) {
        gemm_d8_drop();
        gemm_d8(GU.w, x, H, (float*)act, I, t, 0);
        gemm_d8(D.w, act, I, y1, H, t, 0);  // takes the epilogue's int8 copy
        gemm_d8_drop();
        gemm_d8(D.w, act, I, y2, H, t, 0);  // its own pre-pass
        CUDA_CHECK(cudaDeviceSynchronize());
        const bool eq = same_bits(y1, y2, (size_t)t * H * 4);
        EXPECT(eq);
        printf("handoff t %d: down from the GLU int8 copy = down from its pre-pass, bit for bit: %d\n", t, (int)eq);
    }
    cudaFree(x); cudaFree(act); cudaFree(y1); cudaFree(y2);
}

// ---------------------------------------------------------------- h1: Worker::mm4, gate_up d8 + down H16
void test_h1() {
    const int H = 5120, I = 4608;  // down K = 4608 <= 6144 (a 3-card shard is 5760 / 5888), N = H; gate_up 9216 x 5120 = 1440 d8 units ([q27-tp3s]: >= 1200; not a [q27-r64] L3 shape)
    Config cfg;
    cfg.hidden = H;
    std::vector<CardPlan> plan(1);
    Comm comm;
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    Worker* wk = new Worker(cfg, plan, 0, dev, comm);  // (only the decode-matmul state below is used)
    wk->h16_ = true;
    wk->rows_cap_ = 64;  // batched decode passes above 32 rows (dec_gemm_rows)
    wk->xh_tmp_ = dev_alloc<__half>((size_t)64 * I);
    gemv_workspace_init();
    Mat GU = make_mat(2 * I, H, true), D = make_mat(H, I, false);
    bf16* xn = rand_x(64, H);
    bf16* other = rand_x(64, I);  // the layer's attention / DeltaNet output: what xh_act_ held before the MLP
    __half* xh_xn = dev_alloc<__half>((size_t)64 * H);
    __half* xh_act = dev_alloc<__half>((size_t)64 * I);
    __half* xh_ref = dev_alloc<__half>((size_t)64 * I);
    bf16* act = dev_alloc<bf16>((size_t)64 * I);
    bf16* act_d8 = dev_alloc<bf16>((size_t)64 * I);
    float* y = dev_alloc<float>((size_t)64 * H);
    float* yref = dev_alloc<float>((size_t)64 * H);
    // ([q27-r64 review M1] 56 / 57 / 64: above 32 rows down (K 4096 <= 6144) runs d8 on the GLU's int8 copy; the
    // reference is d8 down on its own pre-pass of act, bit-equal by the hand-off rule)
    for (int m : {17, 24, 32, 56, 57, 64}) {
        EXPECT(wk->dec_gemm_rows(m));
        EXPECT(gemm_d8_ok(GU.w, m));
        gemm_d8_drop();
        xh_pack(xn, H, H, m, xh_xn, H, 0);
        xh_pack(other, I, I, m, xh_act, I, 0);
        // forward_batch's MLP: gate_up (XH in, XH act copy requested), then down on the act buffer and its XH copy
        wk->mm4(GU.w, xn, H, (float*)act, I, m, 0, xh_xn, H, xh_act, I);
        wk->mm4(D.w, act, I, y, H, m, 0, xh_act, I);
        // reference: gate_up on d8 directly (act must match: the d8 path was taken), down on the XH of act
        gemm_d8_drop();
        gemm_d8(GU.w, xn, H, (float*)act_d8, I, m, 0);
        gemm_d8_drop();
        if (m <= kMaxGemvW4Tokens) {
            xh_pack(act_d8, I, I, m, xh_ref, I, 0);
            gemv_w4h(D.w, xh_ref, I, yref, H, m, 0);
        } else {
            gemm_d8(D.w, act_d8, I, yref, H, m, 0);
            gemm_d8_drop();
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        const bool act_eq = same_bits(act, act_d8, (size_t)m * I * 2);
        const bool y_eq = same_bits(y, yref, (size_t)m * H * 4);
        EXPECT(act_eq);
        EXPECT(y_eq);
        double dmax = 0, rmax = 0;
        const std::vector<float> hy = to_host(y, (size_t)m * H), hr = to_host(yref, (size_t)m * H);
        for (size_t i = 0; i < hy.size(); i++) {
            dmax = std::max(dmax, (double)std::fabs(hy[i] - hr[i]));
            rmax = std::max(rmax, (double)std::fabs(hr[i]));
        }
        printf("h1 m %d: gate_up act = d8 bit for bit: %d; down = %s bit for bit: %d "
               "(max |diff| %.3g, max |ref| %.3g)\n", m, (int)act_eq,
               m <= kMaxGemvW4Tokens ? "gemv_w4h(xh_pack(act))" : "d8(act)", (int)y_eq, dmax, rmax);
    }
    // (wk leaked on purpose: its destructor tears down engine state this test never built)
}

}  // namespace

int main() {
    // the engine defaults (QE_DEC_D8 17, QE_DEC_GEMM 33, H16 GEMV), whatever the caller's environment holds
    setenv("QE_DEC_D8", "17", 1);
    setenv("QE_DEC_GEMM", "33", 1);
    setenv("QE_D8_GLUQ", "1", 1);
    setenv("QE_D8_MAX", "64", 1);  // [q27-r64 review N1]
    test_l3();
    test_m1_rules();
    test_r64_rules();
    test_tp3s_rules();
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) {
        printf("d8_unit: no CUDA card: GPU parts skipped\n");
        return fails ? 1 : 77;
    }
    CUDA_CHECK(cudaSetDevice(0));
    cudaDeviceProp p{};
    CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
    if (p.major < 8) {
        printf("d8_unit: card 0 is sm_%d%d (d8 needs sm_80+): GPU parts skipped\n", p.major, p.minor);
        return fails ? 1 : 77;
    }
    // 8 row blocks x 32 groups = 256 units over the card's grid: the minimal accepted shape (m1), split-K fixups
    test_basics(2048, 4096);
    test_handoff();
    test_h1();
    printf(fails ? "d8_unit: %d FAILED\n" : "d8_unit: all passed\n", fails);
    return fails ? 1 : 0;
}
