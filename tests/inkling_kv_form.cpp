// [ink-kv-bits] src/models/inkling/kv_form.h on the CPU: sizes, layout, pack / unpack, the fragments the attention
// kernels build from a word of codes, and their arithmetic (scores and P V over packed rows) against plain doubles.
// Built and run by tests/test_inkling_kv_form.py.
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "../src/models/inkling/exchange_plan.h"
#include "../src/models/inkling/kv_form.h"

using namespace ink;
static int bad = 0, checks = 0;
#define EXPECT(c, ...)                                   \
    do {                                                 \
        checks++;                                        \
        if (!(c)) {                                      \
            bad++;                                       \
            printf("FAIL line %d: ", __LINE__);          \
            printf(__VA_ARGS__);                         \
            printf("\n");                                \
        }                                                \
    } while (0)

// pair() of the kernels in fp16 bits: what __byte_perm / shifts + one fp16 subtraction give
template <class F>
static void pair_host(uint32_t w, int k, float out[2]) {
    for (int e = 0; e < 2; e++) {
        const uint32_t h = w >> (16 * e) & 0xffff;
        if (F::BITS == 8) out[e] = kv_half_value((uint16_t)(0x6400 | (h >> (8 * k) & 255))) - 1152.f;
        else out[e] = kv_half_value((uint16_t)(0x6000 | ((k ? h >> (4 * k - 1) : h << 1) & 0x1e))) - 519.5f;
    }
}
static void fill(std::mt19937& g, float* x, int kind) {   // rows as the engine makes them: K clipped to an L2 norm, V of RMS 1
    std::normal_distribution<float> n(0.f, 1.f);
    for (int d = 0; d < HD; d++) x[d] = n(g);
    if (kind == 1) x[g() % HD] = 40.f;                         // one large value (what the rotation is for)
    if (kind == 2) for (int d = 0; d < HD; d++) x[d] *= 1e-3f;   // a short key: only longer ones are clipped
    double s = 0;
    for (int d = 0; d < HD; d++) s += (double)x[d] * x[d];
    if (kind != 2) for (int d = 0; d < HD; d++) x[d] *= (float)(sqrt(HD) / sqrt(s));
}
template <class F>
static void form(const char* nm, double tol, double tol_out) {
    std::mt19937 g(7);
    // sizes and layout: every value has bits of its own inside the row
    EXPECT(F::CB * 8 == HD * F::BITS && F::SCB == 4 * F::GROUPS && F::CB % 16 == 0, "%s: sizes", nm);
    std::set<int> at;
    for (int d = 0; d < HD; d++) {
        const int b = KvPos<F>::elem(d) * 16 + KvPos<F>::shift(d);
        EXPECT(b % F::BITS == 0 && b + F::BITS <= F::CB * 8 && at.insert(b).second, "%s: bits of dim %d", nm, d);
    }
    double worst = 0;
    for (int r = 0; r < 3000; r++) {
        float x[HD], y[HD], z[HD];
        fill(g, x, r % 3);
        uint8_t c[F::CB], s[2 * F::SCB];
        memset(s, 0xaa, sizeof s);
        const int v = r & 1;
        kv_pack_host<F>(x, c, s, v);
        for (int i = 0; i < 2 * F::GROUPS; i++) EXPECT(s[2 * (!v) * F::GROUPS + i] == 0xaa, "%s: K / V scales overlap", nm);
        kv_unpack_host<F>(c, s, v, y);
        double e = 0, n = 0;
        for (int d = 0; d < HD; d++) e += (y[d] - x[d]) * (double)(y[d] - x[d]), n += (double)x[d] * x[d];
        worst = std::max(worst, sqrt(e / n));
        // a word's pairs are the dims the fragment needs: dims 8 (u PW + k) + 2x, + 1
        memcpy(z, x, sizeof z);
        kv_rotate_host(z, false);
        for (int w = 0; w < F::CB / 4; w++)
            for (int k = 0; k < F::PW; k++) {
                uint32_t cw;
                memcpy(&cw, c + 4 * w, 4);
                float p[2];
                pair_host<F>(cw, k, p);
                const int d0 = 8 * (w / 4 * F::PW + k) + 2 * (w % 4);
                for (int i = 0; i < 2; i++) {
                    uint16_t h;
                    memcpy(&h, s + 2 * (v * F::GROUPS + KvPos<F>::group(d0)), 2);
                    const float val = p[i] * kv_half_value(h);
                    if (r < 60) EXPECT(fabsf(val - z[d0 + i]) <= kv_half_value(h) * 1.01f * (F::BITS == 4 ? 2.6f : 0.5f) + 1e-6f, "%s: pair %d of word %d", nm, k, w);
                }
            }
    }
    EXPECT(worst < tol, "%s: relative error of a row %.4f (limit %.4f)", nm, worst, tol);
    // attention of one query over n keys: scores from the scale groups, P x V scale (x 4096, fp16) as the A fragment, the
    // output turned back; against the same formula over the unpacked rows
    const int n = 512;
    std::vector<uint8_t> K(n * F::CB), V(n * F::CB), S(n * F::SCB);
    std::vector<double> xk(n * HD), xv(n * HD);
    float q[HD], qr[HD];
    fill(g, q, 0);
    for (int d = 0; d < HD; d++) q[d] *= 2.f;
    memcpy(qr, q, sizeof q);
    kv_rotate_host(qr, false);
    for (int i = 0; i < n; i++) {
        float x[HD], y[HD];
        for (int v = 0; v < 2; v++) {
            fill(g, x, i % 3 == 2 && v ? 0 : i % 3);
            kv_pack_host<F>(x, (v ? V : K).data() + i * F::CB, S.data() + i * F::SCB, v);
            kv_unpack_host<F>((v ? V : K).data() + i * F::CB, S.data() + i * F::SCB, v, y);
            for (int d = 0; d < HD; d++) (v ? xv : xk)[i * HD + d] = y[d];
        }
    }
    std::vector<double> a(n), b(n);
    double ma = -1e30, mb = -1e30;
    for (int i = 0; i < n; i++) {
        double t = 0;
        for (int d = 0; d < HD; d++) t += q[d] * xk[i * HD + d];
        a[i] = t / sqrt(HD);
        float u = 0;
        for (int gr = 0; gr < F::GROUPS; gr++) {
            float c = 0;
            for (int d = gr * HD / F::GROUPS; d < (gr + 1) * HD / F::GROUPS; d++) {
                uint16_t e;
                memcpy(&e, K.data() + i * F::CB + 2 * KvPos<F>::elem(d), 2);
                c += kv_half_round(fabsf(qr[d])) * (qr[d] < 0 ? -1.f : 1.f) * F::level(e >> KvPos<F>::shift(d) & ((1 << F::BITS) - 1));
            }
            uint16_t h;
            memcpy(&h, S.data() + i * F::SCB + 2 * gr, 2);
            u += c * kv_half_value(h);
        }
        b[i] = u / sqrt(HD);
        ma = std::max(ma, a[i]);
        mb = std::max(mb, b[i]);
    }
    double la = 0, lb = 0;
    for (int i = 0; i < n; i++) la += a[i] = exp(a[i] - ma), lb += b[i] = exp(b[i] - mb);
    double oa[HD] = {};
    float ob[HD] = {};
    for (int i = 0; i < n; i++)
        for (int d = 0; d < HD; d++) {
            oa[d] += a[i] * xv[i * HD + d];
            uint16_t e, h;
            memcpy(&e, V.data() + i * F::CB + 2 * KvPos<F>::elem(d), 2);
            memcpy(&h, S.data() + i * F::SCB + 2 * (F::GROUPS + KvPos<F>::group(d)), 2);
            const float p = kv_half_round(kv_half_round((float)b[i] * 4096.f) * kv_half_value(h));
            EXPECT(p < 65504.f, "%s: P x V scale overflows", nm);
            ob[d] += p * F::level(e >> KvPos<F>::shift(d) & ((1 << F::BITS) - 1));
        }
    for (int d = 0; d < HD; d++) ob[d] *= 1.f / 4096.f;
    kv_rotate_host(ob, true);
    double e = 0, m = 0;
    for (int d = 0; d < HD; d++) e += (ob[d] / lb - oa[d] / la) * (ob[d] / lb - oa[d] / la), m += oa[d] / la * oa[d] / la;
    EXPECT(sqrt(e / m) < tol_out, "%s: attention over packed rows differs by %.2e (limit %.0e)", nm, sqrt(e / m), tol_out);
    // a zero row and the zero-filled cache read as zeros
    float zr[HD] = {}, back[HD];
    uint8_t c[F::CB] = {}, s[F::SCB] = {};
    kv_unpack_host<F>(c, s, 0, back);
    for (int d = 0; d < HD; d++) EXPECT(back[d] == 0.f, "%s: zero-filled cache", nm);
    kv_pack_host<F>(zr, c, s, 0);
    kv_unpack_host<F>(c, s, 0, back);
    for (int d = 0; d < HD; d++) EXPECT(back[d] == 0.f, "%s: zero row", nm);
    printf("%s: %d + %d B a row and scale pair, worst row error %.4f, attention arithmetic %.1e\n", nm, F::CB, F::SCB, worst, sqrt(e / m));
}
int main() {
    // fp16 helpers against the compiler's own type
    for (int i = 0; i < 65536; i++) {
        const uint16_t h = (uint16_t)i;
        if ((h & 0x7c00) == 0x7c00 || h >> 15) continue;
        _Float16 f;
        memcpy(&f, &h, 2);
        if (kv_half_value(h) != (float)f || kv_half_bits((float)f) != h) EXPECT(false, "fp16 bits %04x", h);
    }
    std::mt19937 g(3);
    for (int i = 0; i < 200000; i++) {
        const float x = ldexpf((float)(g() & 0xffffff) / 0x1000000 + 1.f, (int)(g() % 44) - 28);
        const float r = kv_half_round(x), t = std::min((float)(_Float16)x, 65504.f);
        if (r != t) EXPECT(false, "round %g: %g, %g expected", x, r, t);
    }
    // the rotation keeps dot products and is undone by its inverse
    float a[HD], b[HD], ra[HD], rb[HD];
    fill(g, a, 1);
    fill(g, b, 0);
    memcpy(ra, a, sizeof a);
    memcpy(rb, b, sizeof b);
    kv_rotate_host(ra, false);
    kv_rotate_host(rb, false);
    double p = 0, r = 0, mx = 0;
    for (int d = 0; d < HD; d++) p += (double)a[d] * b[d], r += (double)ra[d] * rb[d], mx = std::max(mx, (double)fabsf(ra[d]));
    EXPECT(fabs(p - r) < 1e-4, "rotated dot product %g, %g expected", r, p);
    EXPECT(mx < 5, "one value of %g is still %g after the rotation", 11.3, mx);
    kv_rotate_host(ra, true);
    for (int d = 0; d < HD; d++) EXPECT(fabsf(ra[d] - a[d]) < 1e-5f, "rotation and back, dim %d", d);

    // the arithmetic on top of the rounded rows: q and P in fp16 (2 to 4e-4; with q in BF16, as the BF16 form has it, 1.5e-3)
    form<KvInt8>("int8", 0.02, 5e-4);
    form<KvK4>("k4", 0.20, 5e-4);

    // names, bits, sizes: what the start line, the pool and the archive use
    struct {
        const char *v, *name;
        size_t row;
    } want[] = {{nullptr, KV_DEFAULT.name, KV_DEFAULT.row()}, {"", KV_DEFAULT.name, KV_DEFAULT.row()}, {"bf16", "bf16", 512}, {"16", "bf16", 512}, {"int8", "int8", 260}, {"8", "int8", 260},
                {"fp8", "int8", 260}, {"k4", "k4", 144}, {"4", "k4", 144}};
    for (auto& w : want) {
        const KvForm* f = kv_form_find(w.v);
        EXPECT(f && std::string(f->name) == w.name && f->row() == w.row, "INK_KV=%s", w.v ? w.v : "(unset)");
    }
    for (const char* v : {"12", "5", "k5", "8bit", "bf", "-8", "0"}) EXPECT(!kv_form_find(v), "INK_KV=%s must be refused", v);
    // the pool: rows, or GiB of every card with the bytes of the form
    const size_t tok[3][3] = {{34880, 18496, 14400}, {18752, 10432, 8352}, {11328, 6720, 5568}};
    for (const KvForm& f : KV_FORMS)
        for (int n = 1; n <= 3; n++) {
            const int heads = tp_kv_heads(tp_plan(n));
            EXPECT(kv_token_bytes(f, heads) == tok[f.id][n - 1], "%s: %zu bytes a token on %d cards", f.name, kv_token_bytes(f, heads), n);
            const int rows = kv_pool_rows("5.5G", f, heads);
            const double b = (double)rows * kv_token_bytes(f, heads), want = 5.5 * 1073741824.;
            EXPECT(rows % 1024 == 0 && b <= want && b > want - 1024. * kv_token_bytes(f, heads), "%s: 5.5G on %d cards: %d rows", f.name, n, rows);
        }
    // every split of the planner, uneven ones (QE_TP_W) too: the card with the most KV heads stays within the amount
    for (int n = 1; n <= TP_MAX; n++)
        for (int uneven = 0; uneven < 2; uneven++) {
            std::vector<double> w(n, 1.);
            if (uneven) w[0] = 1.7;
            const std::vector<TpShard> plan = tp_plan(n, w);
            for (const KvForm& f : KV_FORMS)
                for (const TpShard& r : plan) {
                    const double b = (double)kv_pool_rows("5.5G", f, tp_kv_heads(plan)) * (8. * r.nkv() * f.row() + 2. * NKV * (HD + 4));
                    EXPECT(b <= 5.5 * 1073741824., "%s: 5.5G on %d cards%s: a card with %d heads takes %.2f GiB", f.name, n, uneven ? ", uneven" : "", r.nkv(), b / 1073741824.);
                }
        }
    // an amount counts with the form that runs: a packed form that a check keeps out leaves BF16 rows, 1.9 to 3.1 times as large
    for (const KvForm& f : KV_FORMS) {
        const KvStart as = kv_start(f, nullptr, "5.5G", NKV), fb = kv_start(f, "INK_AB", "5.5G", NKV);
        EXPECT(as.form.id == f.id && as.rows == kv_pool_rows("5.5G", f, NKV), "%s runs as asked: %s, %d rows", f.name, as.form.name, as.rows);
        EXPECT(fb.form.id == KvBf16::ID && (double)fb.rows * kv_token_bytes(fb.form, NKV) <= 5.5 * 1073741824., "%s asked, %s runs: %d rows take more than 5.5G", f.name, fb.form.name, fb.rows);
        EXPECT(kv_start(f, "INK_AB", "65536", NKV).rows == 65536 && kv_start(f, nullptr, "", NKV).rows == 0, "%s: rows stay rows", f.name);
    }
    EXPECT(kv_pool_rows("65536", KV_FORMS[1], NKV) == 65536 && kv_pool_rows("0.001g", KV_FORMS[0], NKV) == 1024, "INK_POOL: rows, a small amount");
    for (const char* v : {(const char*)nullptr, "", "0", "x", "-5", "-5G", "0G"}) EXPECT(kv_pool_rows(v, KV_FORMS[0], NKV) == 0, "INK_POOL=%s: what fits", v ? v : "(unset)");
    int ids = 0;
    for (const KvForm& f : KV_FORMS) {
        kv_dispatch(f, [&](auto F) {
            EXPECT(decltype(F)::ID == f.id && decltype(F)::CB == f.cb && decltype(F)::SCB == f.scb && decltype(F)::PACKED == f.packed(), "dispatch of %s", f.name);
        });
        ids |= 1 << f.id;
    }
    EXPECT(ids == (1 << sizeof(KV_FORMS) / sizeof(KV_FORMS[0])) - 1, "form ids");
    printf("%d checks, %d failed\n", checks, bad);
    return bad ? 1 : 0;
}
