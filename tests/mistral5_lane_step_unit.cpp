// The CPU lane of a step (src/models/mistral5/moe_lane_step.h) without a card. The reference (ref_use: scalar, from the definitions; measured against a card's stored values, see the
// header) is the truth here; the lane's forms read the homes' packed layout in parts and must give its bits:
//   1. every form, both arms, cut into 1, 3, 8 and 16 parts of w1: the 768 values of every use and its flag;
//   2. a use with a tanh input from 0.6 on: flagged by the reference and by every form, its part zero;
//   3. the parts of several uses on 1 to 12 threads at once (a stand-in for the pool's submit_calls): the same bits;
//   4. planted faults that must each change a result: one code of w1, one of w2, one scale byte of each, the other arm, one latent one bf16 step off.
// Weights: made up (seeded) by default; with a file of real experts ([w1 codes 4096 x 384][w1 scales 4096 x 24][w2 codes by column 4096 x 384][w2 scales 768 x 128] an expert, row-major
// nibbles) those. --clock: also the time of a use by part on one thread, and of E uses of one layer on 8 spinning threads from the hand-over to the result, beside a memcpy.
// mistral5_lane_step_unit [--real FILE] [--uses N] [--clock]; exit 0: all equal and every fault found
#include "../src/models/mistral5/moe_lane_step.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>
#ifdef __linux__
#include <pthread.h>
#endif
using namespace m5::lstep;
typedef uint8_t u8;
struct Raw {                                               // an expert as the checkpoint has it
    std::vector<u8> w1, s1, w2c, s2;                       // [4096][384], [4096][24], by column [4096][384] (nibble r of column c), [768][128]
    int c1(int r, int c) const { return (w1[(size_t)r * 384 + (c >> 1)] >> (4 * (c & 1))) & 15; }
    int s1_(int r, int b) const { return s1[(size_t)r * 24 + b]; }
    int s1f(int r, int b) const { return s1_(r, b); }
    int c2(int r, int c) const { return (w2c[(size_t)c * 384 + (r >> 1)] >> (4 * (r & 1))) & 15; }
    int s2f(int r, int p) const { return s2[(size_t)r * 128 + p]; }
};
struct RawW { const Raw& x; int c1(int r, int c) const { return x.c1(r, c); } int s1(int r, int b) const { return x.s1f(r, b); } int c2(int r, int c) const { return x.c2(r, c); } int s2(int r, int p) const { return x.s2f(r, p); } };
struct Rng { unsigned long long s; unsigned next() { s = s * 6364136223846793005ull + 1442695040888963407ull; return (unsigned)(s >> 33); } double uni() { return next() / 2147483648.; } };
static void make(Raw& x, unsigned long long seed) {
    Rng g{seed};
    x.w1.resize(4096 * 384), x.s1.resize(4096 * 24), x.w2c.resize(4096 * 384), x.s2.resize(768 * 128);
    for (auto& b : x.w1) b = (u8)g.next();
    for (auto& b : x.w2c) b = (u8)g.next();
    for (auto& b : x.s1) b = (u8)(117 + g.next() % 5);
    for (auto& b : x.s2) b = (u8)(116 + g.next() % 7);
}
// the homes of an expert: the step kernels' packed layout, through the header's maps
static void pack(const Raw& x, std::vector<u8>& h1, std::vector<u8>& h2) {
    h1.assign(HALF, 0), h2.assign(HALF, 0);
    auto put = [](std::vector<u8>& h, size_t n, int code) { h[n >> 1] |= (u8)(code << (4 * (n & 1))); };
    for (int r = 0; r < ROWS; r++) { for (int c = 0; c < LATS; c++) put(h1, w1_code(r, c), x.c1(r, c)); for (int b = 0; b < NB1; b++) h1[w1_scale(r, b)] = (u8)x.s1f(r, b); }
    for (int r = 0; r < LATS; r++) { for (int c = 0; c < ROWS; c++) put(h2, w2_code(r, c), x.c2(r, c)); for (int p = 0; p < NB2; p++) h2[w2_scale(r, p)] = (u8)x.s2f(r, p); }
}
static void latents(uint16_t* l, unsigned long long seed, double scale) {
    Rng g{seed};
    for (int c = 0; c < LATS; c++) { double v = 0; for (int k = 0; k < 6; k++) v += g.uni() - .5; l[c] = f2b((float)(v * 1.4 * scale * (c % 97 == 0 ? 1e-4 : 1.))); }   // (some values far below their block's largest: the grid moves those)
}
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void pin(int c) {
#ifdef __linux__
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(c, &cs); pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
#endif
}
// the card's own act2 as the engine gives it to the lane (Impl::lane_act), here from the host's tanhf: a stand-in, the same for the reference and the forms
static float card_act2(float s) { const float a = fmaxf(0.f, 16.f * tanhf(s * 0.0625f)); return a * a; }
static double g_wrong = 1.;                               // a planted fault: the card's answer times this
static void card_act(void*, const float* s, float* a, int n) { for (int i = 0; i < n; i++) a[i] = card_act2(s[i]) * (float)g_wrong; }
static long g_asked = 0;
// one use through a form, its w1 in n parts, on this thread. act: the card answers; else a use that needs it ends
static uint8_t lane(Work& w, const Use& u, int n, Form f, bool act = true) {
    begin(w, u, n);
    for (int k = 0; k < n; k++) w1_part(w, k, n, f);
    if (w.need_act) { if (act) { float a[Work::PEND]; card_act(nullptr, w.psum, a, w.np.load()); resolve(w, a); g_asked++; } else fail(w, CARD_TANH); }
    if (!w.live) return *u.flag;
    for (int k = 0; k < W2_PARTS; k++) w2_part(w, k, f);
    done(w);
    return *u.flag;
}
// the stand-in for the pool: `parts` calls of fn on `threads` threads, any order
static void calls(void (*fn)(void*, int), void* ctx, int parts, int threads) {
    std::atomic<int> next{0};
    std::vector<std::thread> th;
    auto work = [&] { for (int i; (i = next++) < parts;) fn(ctx, i); };
    for (int t = 1; t < threads; t++) th.emplace_back(work);
    work();
    for (auto& t : th) t.join();
}
int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--fp16") {   // fp16_round (by bits, for every compiler) against the compiler's own 16-bit float: every float
#if defined(__GNUC__) && defined(__FLT16_MANT_DIG__)
        std::atomic<long> diff{0}; std::vector<std::thread> th;
        for (int t = 0; t < 16; t++) th.emplace_back([&, t] {
            long d = 0;
            for (uint64_t u = (uint64_t)t << 28; u < (uint64_t)(t + 1) << 28; u++) {
                const float v = bfloat((uint32_t)u), a = fp16_round(v), b = (float)(_Float16)v;
                d += fbits(a) != fbits(b) && !(a != a && b != b);
            }
            diff += d;
        });
        for (auto& x : th) x.join();
        printf("fp16_round against _Float16: %ld of 4294967296 floats differ (NaNs compared as NaNs): %s\n", diff.load(), diff.load() ? "FAILED" : "ok");
        return diff.load() != 0;
#else
        printf("fp16_round: this compiler has no 16-bit float to compare with\n");
        return 0;
#endif
    }
    const char *real = nullptr, *input = nullptr; int NU = 12; bool clock = false;
    for (int i = 1; i < argc; i++) { const std::string a = argv[i]; if (a == "--real" && i + 1 < argc) real = argv[++i]; else if (a == "--input" && i + 1 < argc) input = argv[++i]; else if (a == "--uses" && i + 1 < argc) NU = atoi(argv[++i]); else if (a == "--clock") clock = true; }
    // --real FILE --input IN: real uses: IN = {int32 magic, tokens, layer, has-ref; float z[tokens][768]; int32 ids[tokens][10]; float ew[tokens][10]} of the layer whose experts FILE holds;
    // use u = an (token, expert) pair of it, with the expert's own weights
    std::vector<float> in_z, in_ew; std::vector<int> in_ids; int in_T = 0;
    if (input) {
        FILE* f = fopen(input, "rb"); int h[4];
        if (!f || fread(h, 4, 4, f) != 4 || h[0] != 0x42495431) { fprintf(stderr, "%s: no input file\n", input); return 2; }
        in_T = h[1], in_z.resize((size_t)in_T * 768), in_ids.resize((size_t)in_T * 10), in_ew.resize((size_t)in_T * 10);
        if (fread(in_z.data(), 4, in_z.size(), f) != in_z.size() || fread(in_ids.data(), 4, in_ids.size(), f) != in_ids.size() || fread(in_ew.data(), 4, in_ew.size(), f) != in_ew.size()) { fprintf(stderr, "%s: short\n", input); return 2; }
        fclose(f);
    }
    auto pair_of = [&](int u) { return (int)(((long)u * 37) % (in_T * 10)); };
    const int NE = input ? NU : 6;
    std::vector<Raw> raw(NE);
    if (real) {
        FILE* f = fopen(real, "rb"); if (!f) { perror(real); return 2; }
        const long EB = 4096 * 384 * 2 + 4096 * 24 + 768 * 128;
        for (int e = 0; e < NE; e++) { Raw& x = raw[e]; x.w1.resize(4096 * 384), x.s1.resize(4096 * 24), x.w2c.resize(4096 * 384), x.s2.resize(768 * 128);
            fseek(f, EB * (input ? in_ids[pair_of(e)] : e), SEEK_SET);
            if (fread(x.w1.data(), 1, x.w1.size(), f) != x.w1.size() || fread(x.s1.data(), 1, x.s1.size(), f) != x.s1.size() || fread(x.w2c.data(), 1, x.w2c.size(), f) != x.w2c.size() || fread(x.s2.data(), 1, x.s2.size(), f) != x.s2.size()) { fprintf(stderr, "%s: short\n", real); return 2; } }
        fclose(f);
    } else for (int e = 0; e < NE; e++) make(raw[e], 1000 + e);
    std::vector<std::vector<u8>> h1(NE), h2(NE);
    for (int e = 0; e < NE; e++) pack(raw[e], h1[e], h2[e]);
    printf("lane of a step: %d experts (%s), %d uses a case; forms that run here:%s%s\n", NE, real ? "real" : "made up", NU, form_has(AVX512) ? " scalar, AVX2, AVX-512" : form_has(AVX2) ? " scalar, AVX2" : " scalar", "");
    long bad = 0;
    std::vector<Form> forms = {SCALAR}; if (form_has(AVX2)) forms.push_back(AVX2); if (form_has(AVX512)) forms.push_back(AVX512);
    auto W = std::make_unique<Work>();
    const double scale = real ? 1. : 1.;

    // ---- 1: forms, arms, cuts against the reference; 2: flagged uses
    std::vector<std::vector<float>> refp((size_t)NU * 2, std::vector<float>(LATS));
    std::vector<uint8_t> reff((size_t)NU * 2), needs((size_t)NU * 2);
    std::vector<std::vector<uint16_t>> lat(NU, std::vector<uint16_t>(LATS));
    std::vector<float> ews(NU);
    double nzsum = 0, maxin = 0; long flagged = 0;
    {
        std::vector<std::thread> th; std::atomic<int> next{0};
        for (int u = 0; u < NU; u++) {
            if (input) { const int pr = pair_of(u); for (int c = 0; c < LATS; c++) lat[u][c] = f2b(in_z[(size_t)(pr / 10) * 768 + c] * (u % 6 == 5 ? 6.f : 1.f)); ews[u] = in_ew[pr]; }
            else latents(lat[u].data(), 77 + u, scale * (u % 6 == 5 ? 12. : 1.)), ews[u] = 0.1f + 0.05f * (u % 7);   // every sixth use: large latents, a tanh input from 0.6 on
        }
        std::vector<double> nz(NU), mx(NU);
        for (int t = 0; t < 12; t++) th.emplace_back([&] {
            std::vector<float> x(LATS), rs(ROWS); std::vector<uint16_t> a1(ROWS);
            for (int i; (i = next++) < NU * 2;) {
                const int u = i / 2, arm = i & 1;
                for (int c = 0; c < LATS; c++) x[c] = b2f(lat[u][c]);
                needs[i] = ref_use(RawW{raw[u % NE]}, 0, ROWS, x.data(), ews[u], arm, nullptr, nullptr, nullptr) != DONE;   // without the card's answer: flagged
                reff[i] = ref_use(RawW{raw[u % NE]}, 0, ROWS, x.data(), ews[u], arm, rs.data(), a1.data(), refp[i].data(), card_act2);
                if (!arm) { int n = 0; float m = 0; for (int r = 0; r < ROWS; r++) n += a1[r] != 0, m = std::max(m, rs[r] * 0.0625f); nz[u] = n / (double)ROWS, mx[u] = m; }
            }
        });
        for (auto& t : th) t.join();
        for (int u = 0; u < NU; u++) { flagged += needs[2 * u]; if (!needs[2 * u]) nzsum += nz[u], maxin = std::max(maxin, mx[u]); }
        printf("reference: %ld of %d uses have a tanh input from 0.6 on (the card's own activation is asked for); the others: %.1f %% of w2's columns are not zero, largest tanh input %.3f\n", flagged, NU, 100 * nzsum / std::max(1L, NU - flagged), maxin);
        if (!flagged || flagged == NU) printf("  NOTE: the inputs give %s flagged use: case 2 tests less than it should\n", flagged ? "only" : "no");
    }
    for (Form f : forms) for (int n : {1, 3, 8, 16}) {
        long eq = 0, tot = 0, feq = 0, need = 0;
        g_asked = 0;
        for (int i = 0; i < NU * 2; i++) {
            const int u = i / 2;
            std::vector<float> part(LATS, 1.f); uint8_t flag = 99;
            lane(*W, Use{h1[u % NE].data(), h2[u % NE].data(), lat[u].data(), ews[u], i & 1, part.data(), &flag}, n, f);
            feq += flag == reff[i] && flag == DONE, need += needs[i];
            for (int r = 0; r < LATS; r++) tot++, eq += fbits(part[r]) == fbits(refp[i][r]);
        }
        const bool ok = eq == tot && feq == NU * 2 && g_asked == need;
        printf("%-7s w1 in %2d parts: values equal to the reference %ld of %ld, uses done %ld of %d, uses that asked for the card's activation %ld of %ld that need it: %s\n", form_name(f), n, eq, tot, feq, NU * 2, g_asked, need, ok ? "ok" : "FAILED");
        bad += !ok;
    }
    // ---- 2: no use may stay without a flag. The card does not answer: a use that needs it ends (flag, part NaN). An input beyond fp16: the same
    for (Form f : forms) {
        long ended = 0, need = 0, nan_ok = 0, done_ok = 0, range_ok = 0;
        for (int i = 0; i < NU * 2; i += 2) {
            const int u = i / 2;
            std::vector<float> part(LATS, 1.f); uint8_t flag = 99;
            lane(*W, Use{h1[u % NE].data(), h2[u % NE].data(), lat[u].data(), ews[u], 0, part.data(), &flag}, 8, f, false);
            need += needs[i];
            if (flag == CARD_TANH) { ended++; bool z = true; for (float v : part) z &= v != v; nan_ok += z; }
            else done_ok += flag == DONE && !needs[i];
            std::vector<uint16_t> big = lat[u]; big[300] = f2b(70000.f);
            std::fill(part.begin(), part.end(), 1.f), flag = 99;
            lane(*W, Use{h1[u % NE].data(), h2[u % NE].data(), big.data(), ews[u], 0, part.data(), &flag}, 8, f, true);
            bool z = flag == CARD_RANGE; for (float v : part) z &= v != v;
            range_ok += z;
        }
        const bool ok = ended == need && nan_ok == ended && done_ok == NU - need && range_ok == NU;
        printf("%-7s the card does not answer: uses that need it end with their flag and a part of NaN %ld of %ld, the others are done %ld of %ld; a latent of 70,000: ended with its flag and NaN %ld of %d: %s\n", form_name(f), nan_ok, need, done_ok, NU - need, range_ok, NU, ok ? "ok" : "FAILED");
        bad += !ok;
    }
    // ---- 3: several uses, their parts on 1 to 12 threads
    for (Form f : forms) for (int T : {1, 2, 5, 8, 12}) {
        struct Ctx { std::vector<std::unique_ptr<Work>> w; Form f; int n1; } cx; cx.f = f, cx.n1 = 8;
        const int M = std::min(NU, 6);
        std::vector<std::vector<float>> part(M, std::vector<float>(LATS, 1.f)); std::vector<uint8_t> flag(M, 99);
        for (int u = 0; u < M; u++) { cx.w.emplace_back(new Work); begin(*cx.w[u], Use{h1[u % NE].data(), h2[u % NE].data(), lat[u].data(), ews[u], u & 1, part[u].data(), &flag[u]}, cx.n1); }
        calls([](void* c, int p) { Ctx& x = *(Ctx*)c; w1_part(*x.w[p / x.n1], p % x.n1, x.n1, x.f); }, &cx, M * cx.n1, T);
        std::vector<int> live;
        for (int u = 0; u < M; u++) { Work& w = *cx.w[u]; if (w.need_act) { float a[Work::PEND]; card_act(nullptr, w.psum, a, w.np.load()); resolve(w, a); } if (w.live) live.push_back(u); }
        struct C2 { Ctx* x; std::vector<int>* live; } c2{&cx, &live};
        calls([](void* c, int p) { C2& y = *(C2*)c; w2_part(*y.x->w[(*y.live)[p / W2_PARTS]], p % W2_PARTS, y.x->f); }, &c2, (int)live.size() * W2_PARTS, T);
        for (int u : live) done(*cx.w[u]);
        long eq = 0, tot = 0, feq = 0;
        for (int u = 0; u < M; u++) { const int i = 2 * u + (u & 1); feq += flag[u] == reff[i]; for (int r = 0; r < LATS; r++) tot++, eq += fbits(part[u][r]) == fbits(refp[i][r]); }
        const bool ok = eq == tot && feq == M;
        printf("%-7s %d uses at once on %2d threads: values equal %ld of %ld, flags %ld of %d: %s\n", form_name(f), M, T, eq, tot, feq, M, ok ? "ok" : "FAILED");
        bad += !ok;
    }
    // ---- 3b: a layer's uses as the placer runs them (Batch), 1 to 12 threads, a flagged use among them
    for (Form f : forms) for (int T : {1, 8, 12}) {
        const int M = std::min(NU, 12);
        std::vector<Work> ws(M); Batch b; b.w = ws.data();
        std::vector<std::vector<float>> part(M, std::vector<float>(LATS, 1.f)); std::vector<uint8_t> flag(M, 99); std::vector<Use> us(M);
        for (int u = 0; u < M; u++) us[u] = Use{h1[u % NE].data(), h2[u % NE].data(), lat[u].data(), ews[u], 1, part[u].data(), &flag[u]};
        calls(Batch::call1, &b, b.begin(us.data(), M, T, f), T);
        calls(Batch::call2, &b, b.mid(card_act, nullptr), T);
        b.end();
        if (b.errors) bad++;
        long eq = 0, tot = 0, feq = 0;
        for (int u = 0; u < M; u++) { const int i = 2 * u + 1; feq += flag[u] == reff[i]; for (int r = 0; r < LATS; r++) tot++, eq += fbits(part[u][r]) == fbits(refp[i][r]); }
        const bool ok = eq == tot && feq == M;
        printf("%-7s a layer of %d uses through Batch on %2d threads: values equal %ld of %ld, flags %ld of %d: %s\n", form_name(f), M, T, eq, tot, feq, M, ok ? "ok" : "FAILED");
        bad += !ok;
    }
    // ---- 4: planted faults: each must change the result of use 0 (arm 0)
    int found = 0, faults = 0;
    {
        const int u = 0;
        auto differs = [&](const u8* a1, const u8* a2, const uint16_t* l, int arm, Form f) {
            std::vector<float> part(LATS); uint8_t flag = 99;
            lane(*W, Use{a1, a2, l, ews[u], arm, part.data(), &flag}, 4, f);
            long d = flag != reff[0]; for (int r = 0; r < LATS; r++) d += fbits(part[r]) != fbits(refp[0][r]);
            return d;
        };
        if (reff[0] != DONE || needs[0]) { printf("use 0 is flagged: the faults cannot be planted\n"); bad++; }
        for (Form f : forms) {
            struct F { const char* name; long d; } fs[6];
            std::vector<u8> a = h1[0], b = h2[0]; std::vector<uint16_t> l = lat[0];
            // codes and scales that act: a row of w1 whose activation is not zero, the same as a column of w2
            { begin(*W, Use{a.data(), b.data(), l.data(), ews[u], 0, refp[1].data(), &reff[1]}, 4); for (int k = 0; k < 4; k++) w1_part(*W, k, 4, f); int col = 0; for (int r = 0; r < ROWS; r++) if (b2f(W->a16[r]) > b2f(W->a16[col])) col = r;   // the largest activation
              { std::vector<u8> t = a; const size_t n = w1_code(col, 101); t[n >> 1] ^= (u8)(4 << (4 * (n & 1))); fs[0] = {"one code of w1", differs(t.data(), b.data(), l.data(), 0, f)}; }   // (a row whose activation is not zero)
              { std::vector<u8> t = a; t[w1_scale(col, 3)] += 1; fs[2] = {"one scale byte of w1", differs(t.data(), b.data(), l.data(), 0, f)}; }
              std::vector<u8> t = b; const size_t n = w2_code(300, col); t[n >> 1] ^= (u8)(1 << (4 * (n & 1))); fs[1] = {"one code of w2", differs(a.data(), t.data(), l.data(), 0, f)};
              std::vector<u8> t2 = b; t2[w2_scale(300, col >> 5)] += 1; fs[3] = {"one scale byte of w2", differs(a.data(), t2.data(), l.data(), 0, f)}; }
            fs[4] = {"the other arm's order", differs(a.data(), b.data(), l.data(), 1, f)};
            { std::vector<uint16_t> t = l; t[40] += 1; fs[5] = {"one latent one bf16 step off", differs(a.data(), b.data(), t.data(), 0, f)}; }
            // (reff[1] / refp[1] were used as scratch above: put them back)
            { std::vector<float> x(LATS); for (int c = 0; c < LATS; c++) x[c] = b2f(lat[0][c]); reff[1] = ref_use(RawW{raw[0]}, 0, ROWS, x.data(), ews[0], 1, nullptr, nullptr, refp[1].data(), card_act2); }
            for (auto& x : fs) { faults++, found += x.d != 0; printf("%-7s fault, %-28s: %s (%ld of %d values differ)\n", form_name(f), x.name, x.d ? "found" : "NOT FOUND", x.d, LATS); }
        }
    }
    for (Form f : forms) {                                // a wrong answer of the card must show in a use that asked for it; and a Batch without the card's answer must count its ended uses
        int u = -1; for (int i = 0; i < NU; i++) if (needs[2 * i]) { u = i; break; }
        if (u < 0) { printf("no use asks for the card's activation: this fault cannot be planted\n"); bad++; break; }
        std::vector<float> part(LATS); uint8_t flag = 99;
        g_wrong = 1.05;
        lane(*W, Use{h1[u % NE].data(), h2[u % NE].data(), lat[u].data(), ews[u], 0, part.data(), &flag}, 4, f);
        g_wrong = 1.;
        long d = 0; for (int r = 0; r < LATS; r++) d += fbits(part[r]) != fbits(refp[2 * u][r]);
        faults++, found += d != 0;
        printf("%-7s fault, the card's activation off by 5 %% (bf16 keeps 8 bits): %s (%ld of %d values differ)\n", form_name(f), d ? "found" : "NOT FOUND", d, LATS);
        std::vector<Work> ws(2); Batch b; b.w = ws.data(); std::vector<std::vector<float>> pp(2, std::vector<float>(LATS)); uint8_t fl[2] = {99, 99};
        const int v = (u + 1) % NU;
        Use us[2] = {Use{h1[u % NE].data(), h2[u % NE].data(), lat[u].data(), ews[u], 0, pp[0].data(), &fl[0]}, Use{h1[v % NE].data(), h2[v % NE].data(), lat[v].data(), ews[v], 0, pp[1].data(), &fl[1]}};
        calls(Batch::call1, &b, b.begin(us, 2, 4, f), 4);
        calls(Batch::call2, &b, b.mid(), 4);              // no answer from the card
        b.end();
        const bool ok = b.errors == 1 + needs[2 * v] && fl[0] == CARD_TANH && fl[1] != 99 && pp[0][5] != pp[0][5];
        faults++, found += ok;
        printf("%-7s fault, a Batch without the card's answer: %s (ended uses counted %d, flags %d %d)\n", form_name(f), ok ? "found" : "NOT FOUND", b.errors, fl[0], fl[1]);
    }
    printf("lane of a step: %ld cases failed; planted faults found %d of %d\n", bad, found, faults);
    if (clock) {
        // ---- the clock. More experts, so that a use's weights come from memory, not from a cache
        const int NC = input ? NE : 48;
        std::vector<std::vector<u8>> c1(NC), c2(NC);
        for (int e = 0; e < NC; e++) { if (e < NE) c1[e] = h1[e], c2[e] = h2[e]; else { c1[e] = h1[e % NE], c2[e] = h2[e % NE]; c1[e][e] ^= 1; } }
        std::vector<u8> src(64 << 20, 1), dst(64 << 20);
        std::atomic<bool> stop{false};
        std::thread cp([&] { pin(20); while (!stop) memcpy(dst.data(), src.data(), src.size()); });
        int usable = 0; for (int u = 0; u < NU; u++) if (!needs[2 * u]) usable++;
        std::vector<int> good; for (int u = 0; u < NU; u++) if (!needs[2 * u]) good.push_back(u);
        for (Form f : forms) {
            pin(2);
            double ph[4] = {}; const int N = 200; Rng g{5};
            std::vector<float> part(LATS); uint8_t flag;
            for (int i = 0; i < N; i++) {
                const int e = g.next() % NC, u = good[i % good.size()];
                const double t0 = now(); begin(*W, Use{c1[e].data(), c2[e].data(), lat[u].data(), ews[u], i & 1, part.data(), &flag}, 1);
                const double t1 = now(); w1_part(*W, 0, 1, f);
                const double t3 = now(); if (W->live) for (int k = 0; k < W2_PARTS; k++) w2_part(*W, k, f);
                ph[0] += t1 - t0, ph[1] += t3 - t1, ph[3] += now() - t3;
            }
            printf("%-7s one thread, one use, beside a memcpy: %.1f us (latents %.1f, w1 with the activations and their grid %.1f, w2 %.1f)\n", form_name(f), (ph[0] + ph[1] + ph[3]) / N * 1e6, ph[0] / N * 1e6, ph[1] / N * 1e6, ph[3] / N * 1e6);
        }
        printf("E uses of one layer handed to T spinning threads (the caller is one of them here); us from the hand-over to the last result, median / 90 %% / least of 300\nform   | uses | threads | us\n");
        for (Form f : forms) for (int T : {8, 12}) for (int E : {1, 2, 3, 4, 6, 8, 12}) {
            struct Ctx { std::vector<std::unique_ptr<Work>> w; std::vector<int> live; Form f; int n1; } cx; cx.f = f;
            cx.n1 = std::clamp(2 * T / E, 1, W1_PARTS);
            for (int j = 0; j < E; j++) cx.w.emplace_back(new Work);
            std::vector<std::vector<float>> part(E, std::vector<float>(LATS)); std::vector<uint8_t> flag(E);
            struct Phase { void (*fn)(void*, int); int parts; };
            std::atomic<int> gen{0}, next{0}, donec{0}, nparts{0}; std::atomic<bool> quit{false}; Phase cur{};
            auto work = [&] { for (;;) { int i = next.load(); if (i >= nparts.load()) break; if (!next.compare_exchange_weak(i, i + 1)) continue; cur.fn(&cx, i); donec.fetch_add(1); } };
            std::vector<std::thread> th;
            for (int t = 1; t < T; t++) th.emplace_back([&, t] { pin(2 + t); int seen = 0; while (!quit) { const int gg = gen.load(); if (gg == seen) { __builtin_ia32_pause(); continue; } seen = gg; work(); } });
            pin(2);
            auto phase = [&](void (*fn)(void*, int), int parts) { if (!parts) return; cur = {fn, parts}; donec = 0, next = 0, nparts = parts; gen.fetch_add(1); work(); while (donec.load() < parts) __builtin_ia32_pause(); nparts = 0; };
            std::vector<double> us; Rng g{4242};
            for (int rep = 0; rep < 300; rep++) {
                Use uu[16];
                for (int j = 0; j < E; j++) { const int e = g.next() % NC, u = good[(rep + j) % good.size()]; uu[j] = Use{c1[e].data(), c2[e].data(), lat[u].data(), ews[u], rep & 1, part[j].data(), &flag[j]}; }
                std::this_thread::sleep_for(std::chrono::microseconds(150));
                const double t0 = now();
                for (int j = 0; j < E; j++) begin(*cx.w[j], uu[j], cx.n1);
                phase([](void* c, int p) { Ctx& x = *(Ctx*)c; w1_part(*x.w[p / x.n1], p % x.n1, x.n1, x.f); }, E * cx.n1);
                cx.live.clear();
                for (int j = 0; j < E; j++) if (cx.w[j]->live) cx.live.push_back(j);
                phase([](void* c, int p) { Ctx& x = *(Ctx*)c; w2_part(*x.w[x.live[p / W2_PARTS]], p % W2_PARTS, x.f); }, (int)cx.live.size() * W2_PARTS);
                us.push_back((now() - t0) * 1e6);
            }
            quit = true; gen.fetch_add(1); for (auto& x : th) x.join();
            std::sort(us.begin(), us.end());
            printf("%-7s | %4d | %7d | %7.1f / %7.1f / %7.1f\n", form_name(f), E, T, us[150], us[270], us[0]);
            fflush(stdout);
        }
        stop = true; cp.join();
        (void)usable;
    }
    return bad || found != faults;
}
