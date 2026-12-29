// The row forms of GLM's K/V cache (GLM_KV, src/models/glm/format_kv.h: the functions the kernels call). CPU only (ctest).
//  1. E3M4: every code there and back, nearest value, cut off at the range's end, sign, zero, NaN
//  2. 4 bits: the levels are bf16 values in rising order, a code is the nearest level, the product keeps its bf16 bits
//  3. a row of every form: each value at its place, the error a normal distribution leaves, load16 = pack_row
//  4. names, sizes, the region of a card, GLM_KV by value
#include "models/glm/format_kv.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using namespace glm;
static int fails = 0;
#define CHECK(c, ...)                                      \
    do {                                                   \
        if (!(c) && fails++ < 20) {                        \
            printf("FAIL line %d %s: ", __LINE__, #c);     \
            printf(__VA_ARGS__);                           \
            printf("\n");                                  \
        }                                                  \
    } while (0)

static float bf(uint16_t b) { return kv_f32((uint32_t)b << 16); }
static float value(int b, int T) { return (b & 128 ? -1.f : 1.f) * ldexpf(1.f + (b & 15) / 16.f, (b >> 4 & 7) - 7 + T); }

template <class F> static std::vector<float> read_row(const void* row) {
    std::vector<float> o(KV_LAT);
    for (int q = 0; q < KV_LAT / 16; q++) {
        typename F::Raw r;
        F::load16(static_cast<const typename F::lat_t*>(row), q, r);
        uint4 u[2];
        F::bf16x16(r, u);
        uint16_t h[16];
        memcpy(h, u, 32);
        for (int i = 0; i < 16; i++) o[q * 16 + i] = bf(h[i]);
    }
    return o;
}

template <class F> static void row_test(double lo, double hi, float rms) {
    const KvForm f = kv_form<F>();
    std::mt19937 g(7);
    std::normal_distribution<float> nd(0.f, rms);
    double e = 0, n = 0;
    std::vector<float> v(KV_LAT);
    alignas(16) uint8_t buf[2048];
    for (int k = 0; k < 400; k++) {
        for (auto& x : v) x = nd(g);
        memset(buf, 0xAA, sizeof buf);
        f.pack_row(v.data(), buf);
        for (size_t i = f.lat_b; i < sizeof buf; i++) CHECK(buf[i] == 0xAA, "%s wrote past its row at %zu", f.name, i);
        const auto o = read_row<F>(buf);
        for (int i = 0; i < KV_LAT; i++) e += (o[i] - v[i]) * (double)(o[i] - v[i]), n += (double)v[i] * v[i];
        if (F::ID_ != KV_BF16) {   // what a row gives back is packed again to the same bytes (k4: its largest value too)
            uint8_t again[2048];
            memset(again, 0xAA, sizeof again);
            f.pack_row(o.data(), again);
            CHECK(!memcmp(buf, again, f.lat_b), "%s: a second pass changes the row (row %d)", f.name, k);
        }
    }
    const double r = std::sqrt(e / n);
    printf("%-4s rms %.2f: relative error %.4f\n", f.name, rms, r);
    CHECK(r > lo && r < hi, "%s: relative error %.5f not in (%.4f, %.4f)", f.name, r, lo, hi);
    for (int i = 0; i < KV_LAT; i++) {   // one large value in a row of small ones comes back at its own place
        for (auto& x : v) x = 0.25f;
        v[i] = -4.f;
        f.pack_row(v.data(), buf);
        const auto o = read_row<F>(buf);
        for (int j = 0; j < KV_LAT; j++) CHECK((o[j] == -4.f) == (i == j), "%s: value %d read at %d", f.name, i, j);
    }
}

int main() {
    for (int T : {LAT_T, KEY_T})
        for (int b = 0; b < 256; b++) {
            const float v = value(b, T);
            CHECK(e3m4_f32((uint32_t)b, T) == v, "code %d T %d: %g, not %g", b, T, e3m4_f32((uint32_t)b, T), v);
            CHECK(e3m4_f32((uint32_t)b | 0xabcdef00u, T) == v, "bits above the code count (code %d)", b);
            CHECK((int)e3m4_code(v, T) == b, "code %d T %d -> %u", b, T, e3m4_code(v, T));
            for (int c = 0; c < 256; c += 5) {
                const uint32_t p = e3m4_bf16x2((uint32_t)b | (uint32_t)c << 16, T);
                CHECK(bf((uint16_t)p) == v && bf((uint16_t)(p >> 16)) == value(c, T), "pair %d %d", b, c);
            }
        }
    for (int i = 0; i < 200000; i++) {   // nearest value
        const float v = -9.f + 18.f * i / 200000.f;
        float best = 1e9f;
        for (int b = 0; b < 256; b++)
            if ((b >= 128) == (v < 0.f)) best = std::fmin(best, std::fabs(value(b, LAT_T) - v));
        const float d = std::fabs(e3m4_f32(e3m4_code(v, LAT_T), LAT_T) - v);
        CHECK(d <= best * 1.000001f + 1e-7f, "%g: off by %g, best %g", v, d, best);
    }
    CHECK(e3m4_code(1e30f, LAT_T) == 127 && e3m4_code(-INFINITY, LAT_T) == 255, "end of the range");
    CHECK(e3m4_code(0.f, LAT_T) == 0 && e3m4_code(NAN, LAT_T) == 0, "zero and NaN");
    for (int i = 0; i < 8; i++) {
        CHECK(i == 0 || k4_level(i) > k4_level(i - 1), "levels rise (%d)", i);
        CHECK(k4_code(k4_level(i), 1.f) == (uint32_t)i && k4_code(-k4_level(i) * 3.5f, 3.5f) == (uint32_t)(i | 8), "level %d", i);
    }
    CHECK(k4_level(7) == 1.f, "largest level");
    for (uint32_t c = 0; c < 65536; c++)
        for (int sb = 0; sb < 128; sb += 9) {
            const float s = e3m4_f32((uint32_t)sb, LAT_T);
            const uint2 o = k4_bf16x4(c, s);
            uint16_t h[4];
            memcpy(h, &o, 8);
            for (int j = 0; j < 4; j++) {
                const uint32_t k = c >> 4 * j & 15;
                const float w = (k & 8 ? -1.f : 1.f) * k4_level(k & 7) * s;
                CHECK(h[j] == kv_u32(w) >> 16, "codes %04x value %d scale %g", c, j, s);
            }
        }
    row_test<RowBf16>(0.0005, 0.0025, 0.8f);
    for (float r : {0.44f, 0.8f, 1.05f}) {
        row_test<RowFp8>(0.010, 0.018, r);
        row_test<RowK4>(0.070, 0.090, r);
    }
    for (int i = 0; i < KV_KEY; i++) {   // index keys
        alignas(16) uint8_t k[KV_KEY] = {};
        RowFp8::put_key(k, i, 2.5f);
        const float4 a = RowFp8::key4(k, i / 4);
        const float w[4] = {a.x, a.y, a.z, a.w};
        for (int j = 0; j < 4; j++) CHECK(w[j] == (j == i % 4 ? 2.5f : value(0, KEY_T)), "key value %d", i);
    }
    KvForm f;
    CHECK(kv_parse(nullptr, &f) && f.id == KV_BF16 && f.lat_b == 1024 && f.key_b == 512 && f.pos_b(4) == 1152, "default");
    CHECK(kv_parse("", &f) && f.id == KV_BF16, "empty");
    CHECK(kv_parse("fp8", &f) && f.id == KV_FP8 && f.lat_b == 512 && f.key_b == 128 && f.pos_b(4) == 544, "fp8");
    CHECK(kv_parse("k4", &f) && f.id == KV_K4 && f.lat_b == 272 && f.key_b == 128 && f.pos_b(4) == 304, "k4");
    for (auto [v, id] : {std::pair<const char*, KvId>{"16", KV_BF16}, {"8", KV_FP8}, {"4", KV_K4}}) CHECK(kv_parse(v, &f) && f.id == id && f.bits == atoi(v), "GLM_KV=%s: by its bits", v);
    for (const char* v : {"fp4", "BF16 ", "12", "8bit", "-4", "0", " 4"}) CHECK(!kv_parse(v, &f) && f.id == KV_K4, "an unknown one (%s) changes nothing", v);
    char nm[64];
    kv_names(nm, sizeof nm);
    CHECK(std::string(nm) == "bf16 (16), fp8 (8), k4 (4)", "names: %s", nm);
    kv_parse("bf16", &f);   // the region as the engine sized it before the forms
    for (size_t ctx : {8192, 65536, 262144}) {
        CHECK(kv_lat_region(f, ctx, 12) == ((ctx * 12 * 512 * 2 + 255) & ~(size_t)255), "latents at %zu", ctx);
        CHECK(kv_key_region(f, ctx, 12, 4) == (((ctx / 4 + 1) * 12 * 128 * 4 + 255) & ~(size_t)255), "keys at %zu", ctx);
    }
    int n = 0;
    for (KvId id : {KV_BF16, KV_FP8, KV_K4}) kv_dispatch(id, [&](auto x) { n += decltype(x)::ID_ == id; });
    CHECK(n == 3, "dispatch reached %d of 3 forms", n);
    printf(fails ? "FAILED: %d\n" : "ok\n", fails);
    return fails != 0;
}
