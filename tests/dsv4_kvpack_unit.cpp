// DSV4_KV_PACKED: a packed 4-bit K/V row must give back exactly the bf16 row the engine stores without the flag
// (src/models/dsv4/format_kvpack.h, the same functions the kernels call). CPU only (ctest).
//  1. every code x every scale through every reader, also the sign of zero
//  2. every dim of a row at its place (nibble order, block borders, each kernel's piece of a row)
//  3. the writer against k_q_fp4's rule, written out here: every scale, values on, at and beside the ties
//  4. row and page sizes, and DSV4_KV_PACKED read by value (1 on; 0, empty and unset off)
#include "models/dsv4/format_kvpack.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace dsv4;

static int fails = 0;
#define CHECK(c, ...)                                          \
    do {                                                       \
        if (!(c)) {                                            \
            if (fails++ < 20) {                                \
                printf("FAIL line %d %s: ", __LINE__, #c);     \
                printf(__VA_ARGS__);                           \
                printf("\n");                                  \
            }                                                  \
        }                                                      \
    } while (0)

static const float MAG[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
static uint32_t f2u(float f) { return kvpk_u32(f); }
static uint16_t bits(const void* p) {
    uint16_t u;
    memcpy(&u, p, 2);
    return u;
}
static uint16_t bf(float f) {
    const __nv_bfloat16 b = __float2bfloat16(f);
    return bits(&b);
}
static uint16_t hf(float f) {
    const __half h = __float2half_rn(f);
    return bits(&h);
}
static float e4m3(int b) { return b >> 3 ? ldexpf(1.f + (b & 7) / 8.f, (b >> 3) - 7) : ldexpf((float)(b & 7), -9); }

struct Row {   // a packed row at the alignment the kernels rely on
    alignas(32) uint8_t b[KVPK_RB] = {};
    int blk, codes;
    Row(bool kv) : blk(kv ? 16 : 32), codes(kv ? HD / 2 : IDIM / 2) {}
    void put(int d, int code, int scale) {
        b[d >> 1] = (uint8_t)(d & 1 ? (b[d >> 1] & 15) | code << 4 : (b[d >> 1] & 240) | code);
        b[codes + d / blk] = (uint8_t)scale;
    }
};
// every reader of a K/V row against want[HD]
static void read_kv(const Row& r, const std::vector<float>& want, const char* what) {
    uint4 v[8];
    uint16_t o[64];
    for (int p = 0; p < 8; p++) {
        kvpk_load64(r.b, p, v);
        memcpy(o, v, 128);
        for (int i = 0; i < 64; i++) CHECK(o[i] == bf(want[p * 64 + i]), "%s: load64 dim %d: %04x, bf16 row %04x", what, p * 64 + i, o[i], bf(want[p * 64 + i]));
    }
    for (int p = 0; p < 16; p++) {
        kvpk_load32_fp16(r.b, p, v);
        memcpy(o, v, 64);
        for (int i = 0; i < 32; i++) CHECK(o[i] == hf(want[p * 32 + i]), "%s: load32 dim %d: %04x, want %04x", what, p * 32 + i, o[i], hf(want[p * 32 + i]));
    }
    for (int p = 0; p < 64; p++) {
        uint4 raw = {};
        kvpk_raw8(r.b, p, &raw);
        v[0] = kvpk_fp16x8(raw);
        memcpy(o, v, 16);
        for (int i = 0; i < 8; i++) CHECK(o[i] == hf(want[p * 8 + i]), "%s: raw8 dim %d: %04x, want %04x", what, p * 8 + i, o[i], hf(want[p * 8 + i]));
    }
}
static void read_ik(const Row& r, const std::vector<float>& want, const char* what) {
    float a[IDIM], b[4];
    ikpk_load128(r.b, a);
    for (int d = 0; d < IDIM; d++) CHECK(f2u(a[d]) == f2u(want[d]), "%s: load128 dim %d: %g, want %g", what, d, a[d], want[d]);
    for (int p = 0; p < IDIM / 4; p++) {
        ikpk_load4(r.b, p, b);
        for (int i = 0; i < 4; i++) CHECK(f2u(b[i]) == f2u(want[p * 4 + i]), "%s: load4 dim %d: %g, want %g", what, p * 4 + i, b[i], want[p * 4 + i]);
    }
    for (int p = 0; p < IDIM / 8; p++) {   // k_idx_pf: codes and scale byte kept in registers, then this
        const uint4 v = e2m1_bf16x8(*(const uint32_t*)(r.b + p * 4), ikpk_e8m0(r.b[IDIM / 2 + (p >> 2)]));
        uint16_t o[8];
        memcpy(o, &v, 16);
        for (int i = 0; i < 8; i++) CHECK(o[i] == bf(want[p * 8 + i]), "%s: bf16x8 dim %d: %04x, want %04x", what, p * 8 + i, o[i], bf(want[p * 8 + i]));
    }
}
static float val(int code, float sc) { return (code & 8 ? -1.f : 1.f) * MAG[code & 7] * sc; }

static void codes_and_scales() {
    long n = 0;
    for (int kv = 0; kv < 2; kv++)
        for (int s = 1; s <= (kv ? 126 : 254); s++) {   // what the writers can store: E4M3 2^-9 .. 448, 2^-126 .. 2^127
            const float sc = kv ? e4m3(s) : ldexpf(1.f, s - 127);
            CHECK((kv ? kvpk_e4m3(s) : ikpk_e8m0(s)) == sc, "scale byte %d", s);
            Row r(kv);
            const int K = kv ? HD : IDIM;
            std::vector<float> w(K);
            for (int d = 0; d < K; d++) {
                const int c = (d * 7 + d / 16 + s) & 15;
                r.put(d, c, s);
                w[d] = val(c, sc);
                CHECK(std::isinf(w[d]) || __bfloat162float(__float2bfloat16(w[d])) == w[d], "bf16 does not hold %g", w[d]);
                n++;
            }
            kv ? read_kv(r, w, "one scale") : read_ik(r, w, "one scale");
        }
    printf("codes x scales: %ld values\n", n);
}
static void places() {   // neighbours differ in code and scale: a swapped nibble or a shifted block shows
    for (int kv = 0; kv < 2; kv++)
        for (int t = 0; t < 64; t++) {
            Row r(kv);
            const int K = kv ? HD : IDIM;
            std::vector<float> w(K);
            for (int d = 0; d < K; d++) {
                const int c = (d * 11 + t + d / 16 * 3) & 15, s = kv ? 1 + (d / 16 * 37 + t * 5) % 126 : 100 + (d / 32 * 13 + t) % 50;
                r.put(d, c, s);
                w[d] = val(c, kv ? e4m3(s) : ldexpf(1.f, s - 127));
            }
            kv ? read_kv(r, w, "places") : read_ik(r, w, "places");
        }
}
// k_q_fp4's rule for one value and its scale: clamp to 6 scales, round the magnitude to the grid (ties to even), sign x
// magnitude x scale; the magnitude as the kernels hand it to e2m1_code
static float rule(float v, float sc, float* q, float* m) {
    *q = fminf(fmaxf(v / sc, -6.f), 6.f);
    const float a = fabsf(*q);
    *m = a < 2.f ? rintf(a * 2.f) * .5f : a < 4.f ? rintf(a) : rintf(a * .5f) * 2.f;
    return (*q > 0.f ? 1.f : *q < 0.f ? -1.f : 0.f) * *m * sc;
}
static void writer() {
    long n = 0, neg0 = 0;
    for (int kv = 0; kv < 2; kv++)
        for (int s = 1; s <= (kv ? 126 : 253); s++) {
            const float sc = kv ? e4m3(s) : ldexpf(1.f, s - 127);
            if (!kv) CHECK(ikpk_scale(sc) == s, "scale 2^%d stored as %d", s - 127, ikpk_scale(sc));
            std::vector<float> in;
            for (float g : {0.f, .1f, .25f, .5f, .75f, 1.f, 1.25f, 1.5f, 1.75f, 2.f, 2.5f, 3.f, 3.5f, 4.f, 5.f, 6.f, 9.f})
                for (float x : {g, nextafterf(g, 10.f), g > 0.f ? nextafterf(g, 0.f) : g, g * .97f}) in.push_back(x * sc), in.push_back(-x * sc);
            while (in.size() % (kv ? HD : IDIM)) in.push_back(in[in.size() % 131]);
            for (size_t o = 0; o < in.size(); o += kv ? HD : IDIM) {
                Row r(kv);
                std::vector<float> w(kv ? HD : IDIM);
                for (size_t d = 0; d < w.size(); d++) {
                    float q, m;
                    w[d] = rule(in[o + d], sc, &q, &m);
                    r.put((int)d, e2m1_code(q, m), s);
                    neg0 += f2u(w[d]) == 0x80000000u;
                    n++;
                }
                kv ? read_kv(r, w, "writer") : read_ik(r, w, "writer");
            }
        }
    CHECK(neg0 > 1000, "%ld negative zeros: the case is not covered", neg0);
    printf("writer: %ld values, %ld of them -0\n", n, neg0);
}
static void sizes(bool on) {
    CHECK(kv_row_b() == (on ? 288u : 1024u) && ik_row_b() == (on ? 68u : 256u), "%zu / %zu B per row", kv_row_b(), ik_row_b());
    CHECK(E_kvpk == on, "flag");
}
int main(int argc, char** argv) {
    if (argc > 1) {   // child: the flag is read once at start
        sizes(!strcmp(argv[1], "on"));
        return fails != 0;
    }
    codes_and_scales();
    places();
    writer();
    static_assert(KVPK_RB == 288 && IKP_RB == 68 && KVPK_RB + IKP_RB == 356);
    static_assert(KVPK_RB % 32 == 0 && IKP_RB % 4 == 0, "rows start where the whole-word loads need them; the card exchange sends u32");
    static_assert(256 * KVPK_RB == 73728 && 256 * IKP_RB == 17408, "a page of 256 rows");
    const char* cases[][2] = {{"DSV4_KV_PACKED=1", "on"}, {"DSV4_KV_PACKED=on", "on"}, {"DSV4_KV_PACKED=0", "off"}, {"DSV4_KV_PACKED=", "off"}, {"-u DSV4_KV_PACKED", "off"}};
    for (auto& c : cases) CHECK(std::system((std::string("env ") + c[0] + " \"" + argv[0] + "\" " + c[1]).c_str()) == 0, "%s", c[0]);
    if (fails) return printf("dsv4_kvpack_unit: %d checks FAILED\n", fails), 1;
    printf("dsv4_kvpack_unit: passed\n");
}
