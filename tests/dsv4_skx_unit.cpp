// DSV4 3-tier CPU ISA dispatch and AVX-512BW (Skylake-SP / Cascade Lake) kernel exactness unit test.
// Pure CPU (no GPU, no libcuda): tests cpu_isa_select default-off behavior, and when the host CPU
// supports AVX-512BW, verifies 0-ULP bit-exactness of cpu_skx vs cpu_avx2 across all 11 expert
// formats (engine and native GGUF layouts, R=1 and R=6) and all 4 R16 PfCpu formats.
#include "models/dsv4/tier_lane.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

using namespace dsv4;

static int fails = 0;
#define CHECK(c, ...)                                          \
    do {                                                       \
        if (!(c)) {                                            \
            fails++;                                           \
            printf("FAIL %s:%d %s: ", __FILE__, __LINE__, #c); \
            printf(__VA_ARGS__);                               \
            printf("\n");                                      \
        }                                                      \
    } while (0)

// Portable float32 -> float16 / bfloat16 converters (no -march or <immintrin.h> required on the test TU).
static uint16_t f32_to_f16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    int e = (int)((u >> 23) & 0xffu) - 127 + 15;
    uint32_t m = u & 0x007fffffu;
    if (e <= 0) {
        if (e < -10) return (uint16_t)s;
        m |= 0x00800000u;
        const int sh = 14 - e;
        uint32_t half_m = m >> sh;
        if ((m >> (sh - 1)) & 1u) half_m++;
        return (uint16_t)(s | half_m);
    }
    if (e >= 31) return (uint16_t)(s | 0x7c00u);
    uint32_t half_m = m >> 13;
    if ((m & 0x1fffu) > 0x1000u || ((m & 0x1fffu) == 0x1000u && (half_m & 1u))) {
        half_m++;
        if (half_m == 0x400u) {
            half_m = 0;
            e++;
            if (e >= 31) return (uint16_t)(s | 0x7c00u);
        }
    }
    return (uint16_t)(s | ((uint32_t)e << 10) | half_m);
}

static uint16_t f32_to_bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static void test_isa_select() {
    bool unk = false;
    // Flag off / auto / avx512 must keep upstream default: 1 on Zen 4, 0 on Skylake-SP, 0 on AVX2, -1 otherwise.
    for (const char* env : {static_cast<const char*>(nullptr), "", "auto", "avx512"}) {
        CHECK(cpu_isa_select(env, false, false, false, &unk) == -1 && !unk, "env=%s none", env ? env : "(null)");
        CHECK(cpu_isa_select(env, true, false, false, &unk) == 0 && !unk, "env=%s v3", env ? env : "(null)");
        CHECK(cpu_isa_select(env, true, true, false, &unk) == 0 && !unk, "env=%s skx default off", env ? env : "(null)");
        CHECK(cpu_isa_select(env, true, true, true, &unk) == 1 && !unk, "env=%s z4", env ? env : "(null)");
    }
    // Opt-in skx selects 2 only when AVX-512BW is present; falls back to 0 on AVX2-only.
    CHECK(cpu_isa_select("skx", false, false, false, &unk) == -1 && !unk, "skx none");
    CHECK(cpu_isa_select("skx", true, false, false, &unk) == 0 && !unk, "skx fallback to avx2");
    CHECK(cpu_isa_select("skx", true, true, false, &unk) == 2 && !unk, "skx on skx");
    CHECK(cpu_isa_select("skx", true, true, true, &unk) == 2 && !unk, "skx on z4");
    // Explicit avx2 always selects 0 when v3 is available.
    CHECK(cpu_isa_select("avx2", true, true, true, &unk) == 0 && !unk, "avx2 on z4");
    CHECK(cpu_isa_select("avx2", false, false, false, &unk) == -1 && !unk, "avx2 none");
    // Unknown value warns and falls back to default (flag off).
    CHECK(cpu_isa_select("bogus", true, true, false, &unk) == 0 && unk, "bogus on skx");
    CHECK(cpu_isa_select("bogus", true, true, true, &unk) == 1 && unk, "bogus on z4");
}

static void test_sparse_isa_gate() {
    // Only Zen 4 AVX-512 (tier 1) provides tier_lane_colform.h sparse kernels.
    CHECK(!cpu_isa_has_sparse(-1), "none has no sparse");
    CHECK(!cpu_isa_has_sparse(cpu_isa_select("avx2", true, true, true)), "avx2 has no sparse");
    CHECK(!cpu_isa_has_sparse(cpu_isa_select("skx", true, true, false)), "skx on skx has no sparse");
    CHECK(!cpu_isa_has_sparse(cpu_isa_select("skx", true, true, true)), "skx on z4 has no sparse");
    CHECK(cpu_isa_has_sparse(cpu_isa_select(nullptr, true, true, true)), "z4 flag off keeps sparse");
    CHECK(cpu_isa_has_sparse(cpu_isa_select("auto", true, true, true)), "z4 auto keeps sparse");
    CHECK(cpu_isa_has_sparse(cpu_isa_select("avx512", true, true, true)), "z4 avx512 keeps sparse");
    CHECK(!cpu_isa_has_sparse(cpu_isa_select(nullptr, true, true, false)), "skx flag off has no sparse");
    CHECK(strcmp(cpu_isa_name(1), "AVX-512") == 0, "tier 1 name");
    CHECK(strcmp(cpu_isa_name(2), "AVX-512BW") == 0, "tier 2 name");
    CHECK(strcmp(cpu_isa_name(0), "AVX2") == 0, "tier 0 name");
    CHECK(!cpu_isa_supported(-1) && !cpu_isa_supported(3), "invalid tiers unsupported");
}

static void fill_expert(XFmt f, std::mt19937& rng, std::vector<uint8_t>& eng, std::vector<uint8_t>* nat[3],
                        std::vector<uint8_t> nat_buf[3]) {
    eng.assign(expert_bytes(f), 0);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_real_distribution<float> scale_d(0.01f, 0.25f);
    std::uniform_int_distribution<int> e8m0_d(120, 128);
    const int Nm[3] = {INTER, INTER, D}, Km[3] = {D, D, INTER};
    size_t off = 0;
    for (int m = 0; m < 3; m++) {
        const XFmt mf = mat_fmt(f, m);
        const int N = Nm[m], K = Km[m];
        if (is_iq(mf)) {
            const int nb = K / 256, cb = gg_cbytes(mf), sb = gg_sbytes(mf);
            const size_t qb = (size_t)N * nb * cb;
            uint8_t* qp = eng.data() + off;
            uint16_t* sp = (uint16_t*)(eng.data() + off + qb);
            for (size_t i = 0; i < qb; i++) qp[i] = (uint8_t)byte_d(rng);
            for (size_t i = 0; i < (size_t)N * nb * (sb / 2); i++) sp[i] = f32_to_f16(scale_d(rng));
            if (nat) {
                nat_buf[m].assign((size_t)N * nb * (cb + sb), 0);
                for (int r = 0; r < N; r++) {
                    for (int b = 0; b < nb; b++) {
                        uint8_t* dst = nat_buf[m].data() + ((size_t)r * nb + b) * (cb + sb);
                        const uint8_t* src_c = qp + ((size_t)r * nb + b) * cb;
                        const uint8_t* src_s = (const uint8_t*)(sp + ((size_t)r * nb + b) * (sb / 2));
                        if (mf == XF_Q2K) {
                            memcpy(dst, src_c, cb);
                            memcpy(dst + cb, src_s, sb);
                        } else {
                            memcpy(dst, src_s, sb);
                            memcpy(dst + sb, src_c, cb);
                        }
                    }
                }
                nat[m] = &nat_buf[m];
            }
            off += (size_t)N * nb * (cb + sb);
        } else if (mf == XF_FP4) {
            const size_t qb = (size_t)N * K / 2, sb = (size_t)N * K / 32;
            for (size_t i = 0; i < qb; i++) eng[off + i] = (uint8_t)byte_d(rng);
            for (size_t i = 0; i < sb; i++) eng[off + qb + i] = (uint8_t)e8m0_d(rng);
            off += qb + sb;
        } else {
            const int gb = mf == XF_CB3 ? 48 : 32;
            const size_t qb = (size_t)N * (K / 128) * gb;
            const size_t sn = (size_t)N * (K / 128);
            for (size_t i = 0; i < qb; i++) eng[off + i] = (uint8_t)byte_d(rng);
            uint16_t* sp = (uint16_t*)(eng.data() + off + qb);
            for (size_t i = 0; i < sn; i++) sp[i] = f32_to_f16(scale_d(rng));
            off += qb + sn * 2;
        }
    }
}

static int count_diffs(const std::vector<float>& a, const std::vector<float>& b) {
    int diffs = 0;
    for (size_t i = 0; i < a.size(); i++) {
        uint32_t ua, ub;
        memcpy(&ua, &a[i], 4);
        memcpy(&ub, &b[i], 4);
        if (ua != ub) diffs++;
    }
    return diffs;
}

static void test_lane_exact(bool has_skx, bool has_z4) {
    if (!cpu_isa_supported(0)) {
        printf("dsv4_skx_unit: CPU lacks x86-64-v3, skipping kernel execution tests\n");
        return;
    }
    const int nt = std::min(4, std::max(1, (int)std::thread::hardware_concurrency()));
    CpuLane lane;
    lane.start(nt, 0);
    const float cb3[8] = {-1.0f, -0.55f, -0.25f, -0.05f, 0.05f, 0.25f, 0.55f, 1.0f};
    const float cb2[4] = {-1.0f, -0.33f, 0.33f, 1.0f};
    lane.set_codebooks(cb3, cb2);

    std::mt19937 rng(20261220u);
    std::uniform_real_distribution<float> act_d(-2.0f, 2.0f);
    std::vector<float> xq((size_t)6 * D);
    for (size_t i = 0; i < xq.size(); i++) xq[i] = act_d(rng);
    // Include extremal values that quantize to -128 in int8.
    for (int r = 0; r < 6; r++) xq[(size_t)r * D + 0] = -127.0f;

    const XFmt fmts[] = {
        XF_FP4, XF_CB3, XF_CB2, XF_M23,
        gg_expert_fmt(XF_IQ2XXS, XF_IQ2XXS, XF_IQ2XXS),
        gg_expert_fmt(XF_IQ3XXS, XF_IQ3XXS, XF_IQ3XXS),
        gg_expert_fmt(XF_IQ2S, XF_IQ2S, XF_IQ2S),
        gg_expert_fmt(XF_IQ3S, XF_IQ3S, XF_IQ3S),
        gg_expert_fmt(XF_IQ1S, XF_IQ1S, XF_IQ1S),
        gg_expert_fmt(XF_IQ2XS, XF_IQ2XS, XF_IQ2XS),
        gg_expert_fmt(XF_Q2K, XF_Q2K, XF_Q2K),
    };

    if (!has_skx) {
        std::vector<uint8_t> eng;
        std::vector<uint8_t> nb[3];
        fill_expert(XF_FP4, rng, eng, nullptr, nb);
        CpuJob job{eng.data(), XF_FP4, 0, 1.0f};
        std::vector<float> y(D, 0.f);
        lane.set_isa(0);
        lane.run(1, xq.data(), 1, &job, y.data());
        CHECK(std::isfinite(y[0]), "avx2 smoke output finite");
        lane.stop();
        printf("dsv4_skx_unit: CPU lacks AVX-512BW, skipped cpu_skx bit-exactness checks\n");
        return;
    }

    // Verify set_isa() checks exact feature support (not <= tier number): on Skylake-SP, tier 1 must fall back to 0.
    if (!has_z4) {
        lane.set_isa(1);
        CHECK(lane.isa() == 0, "set_isa(1) on non-Zen4 must fall back to 0, got %d", lane.isa());
    }
    lane.set_isa(2);
    CHECK(lane.isa() == 2, "set_isa(2) on AVX-512BW CPU must select 2, got %d", lane.isa());

    int checked = 0;
    for (XFmt f : fmts) {
        std::vector<uint8_t> eng, nat_buf[3];
        std::vector<uint8_t>* nat_ptr[3] = {nullptr, nullptr, nullptr};
        fill_expert(f, rng, eng, is_gg(f) ? nat_ptr : nullptr, nat_buf);
        const int modes = is_gg(f) ? 2 : 1;
        for (int nat = 0; nat < modes; nat++) {
            for (int R : {1, 6}) {
                std::vector<CpuJob> jobs(R);
                for (int r = 0; r < R; r++) {
                    jobs[r].base = nat ? nat_buf[0].data() : eng.data();
                    jobs[r].fmt = f;
                    jobs[r].row = r;
                    jobs[r].w = 0.25f + 0.1f * r;
                    if (nat)
                        for (int m = 0; m < 3; m++) jobs[r].nat[m] = nat_buf[m].data();
                }
                std::vector<float> y_avx2((size_t)R * D, 0.f), y_skx((size_t)R * D, 0.f);
                lane.set_isa(0);
                lane.run(R, xq.data(), R, jobs.data(), y_avx2.data());
                lane.set_isa(2);
                lane.run(R, xq.data(), R, jobs.data(), y_skx.data());
                const int d1 = count_diffs(y_avx2, y_skx);
                CHECK(d1 == 0, "fmt=%u nat=%d R=%d skx vs avx2 diffs=%d", (unsigned)f, nat, R, d1);
                checked++;
                if (has_z4) {
                    std::vector<float> y_z4((size_t)R * D, 0.f);
                    lane.set_isa(1);
                    lane.run(R, xq.data(), R, jobs.data(), y_z4.data());
                    const int d2 = count_diffs(y_avx2, y_z4);
                    CHECK(d2 == 0, "fmt=%u nat=%d R=%d avx512 vs avx2 diffs=%d", (unsigned)f, nat, R, d2);
                }
            }
        }
    }
    lane.stop();
    printf("dsv4_skx_unit: %d lane format/layout/batch checks bit-exact (cpu_skx vs cpu_avx2)\n", checked);
}

static void test_pfcpu_exact(bool has_skx) {
    if (!has_skx) return;
    cpu_avx2::pf_init();
    cpu_skx::pf_init();
    std::mt19937 rng(987654u);
    std::uniform_real_distribution<float> act_d(-1.5f, 1.5f);
    std::vector<uint16_t> xq((size_t)8 * D);
    for (size_t i = 0; i < xq.size(); i++) xq[i] = f32_to_bf16(act_d(rng));
    const int rows[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    const float wt[8] = {0.3f, 0.2f, 0.15f, 0.1f, 0.08f, 0.07f, 0.06f, 0.04f};
    std::vector<uint16_t> xg((size_t)8 * D), hq((size_t)8 * INTER);
    std::vector<float> h13((size_t)8 * 2 * INTER);

    int checked = 0;
    for (XFmt mf : {XF_IQ2XXS, XF_IQ3XXS, XF_IQ2S, XF_IQ3S}) {
        const XFmt f = gg_expert_fmt(mf, mf, mf);
        std::vector<uint8_t> eng, nb[3];
        fill_expert(f, rng, eng, nullptr, nb);
        for (int m : {1, 2, 3, 4, 5, 8}) {
            std::vector<float> y_avx2((size_t)m * D, 0.f), y_skx((size_t)m * D, 0.f);
            PfCpu::Job j2{eng.data(), f, m, rows, wt, y_avx2.data()};
            PfCpu::Job j1{eng.data(), f, m, rows, wt, y_skx.data()};
            cpu_avx2::pf_job(j2, xq.data(), nullptr, xg.data(), h13.data(), hq.data());
            cpu_skx::pf_job(j1, xq.data(), nullptr, xg.data(), h13.data(), hq.data());
            const int d = count_diffs(y_avx2, y_skx);
            CHECK(d == 0, "pfcpu mf=%u m=%d skx vs avx2 diffs=%d", (unsigned)mf, m, d);
            checked++;
        }
    }
    printf("dsv4_skx_unit: %d PfCpu checks bit-exact (cpu_skx vs cpu_avx2)\n", checked);
}

int main() {
    test_isa_select();
    test_sparse_isa_gate();
    const bool has_skx = cpu_isa_supported(2);
    const bool has_z4 = cpu_isa_supported(1);
    test_lane_exact(has_skx, has_z4);
    test_pfcpu_exact(has_skx);
    if (fails) {
        printf("dsv4_skx_unit: %d checks FAILED\n", fails);
        return 1;
    }
    printf("dsv4_skx_unit: passed\n");
    return 0;
}
