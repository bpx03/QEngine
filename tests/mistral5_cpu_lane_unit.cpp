// CPU test of the Mistral 5 CPU lane (src/models/mistral5/moe_lane.h): routed experts of a prompt chunk computed on the host. No card, no model: made-up weights in the kernels'
// packed layout and made-up latents. Checked: the scalar form against the kernels' rule written out a second time, straight from the unpacked weights (NAIVE below); every vector form
// this CPU has against the scalar form, value by value (w1's sums, w2's input bytes and exponents, w2's sums, the bf16 output, the flags), for 1 to 64 rows an expert, both halves,
// 1 to 12 threads and a cut at every slab border; the "to the card" flags; the ready word; and that the comparison reports a planted fault (Cfg::fault).
// That the scalar form gives the CARD's bits is not shown here (that needs the card's own values, kept outside the tree); this test keeps the forms together.
// By hand:  g++ -std=c++20 -O2 -pthread -Isrc/models/mistral5 tests/mistral5_cpu_lane_unit.cpp src/models/mistral5/moe_lane.cpp -o lane_unit && ./lane_unit
//           ./lane_unit --fault 1|2|3   plants the fault in the main runs: the test has to fail
#include "moe_lane.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace m5::lane;
typedef uint8_t u8;
static int bad = 0, runs = 0;
static void verdict(bool ok, const std::string& what) { runs++, bad += !ok; printf("%-6s %s\n", ok ? "ok" : "FAILED", what.c_str()); fflush(stdout); }
static uint64_t rng_s = 0x9E3779B97F4A7C15ull;
static uint32_t rnd() { rng_s = rng_s * 6364136223846793005ull + 1442695040888963407ull; return (uint32_t)(rng_s >> 33); }
static uint32_t fbits(float v) { uint32_t u; memcpy(&u, &v, 4); return u; }
static void set_nib(u8* p, size_t n, int v) { p[n >> 1] = (u8)((p[n >> 1] & ~(15 << (4 * (n & 1)))) | v << (4 * (n & 1))); }
static const int M2[8] = {0, 1, 2, 3, 4, 6, 8, 12};

// A made-up half of an expert: unpacked (codes and scale bytes by row and column, as a checkpoint has them) and packed as k_pack does
struct Half {
    std::vector<u8> c1, s1, c2, s2;                        // w1 [ROWS][LATS] codes, [ROWS][NB1] scales; w2 [LATS][ROWS], [LATS][NB2]
    std::vector<u8> w1, w2, lo1, lo2;
    int wide = 0;
    long lost = 0;                                         // codes of w2 whose block lies more than 3 bits below its row's largest and that lose bits
};
static const int OFF[NSLAB] = {0, 0, 1, 0, 2, 6, 0, 3, 0, 0, 4, 0, 12, 0, 0, 0};   // slabs of w1's rows with smaller scales: their steps fall below the token's largest (k_pf_level)
static Half make_half(int wide_rows) {
    Half h;
    h.c1.resize((size_t)ROWS * LATS), h.s1.resize((size_t)ROWS * NB1), h.c2.resize((size_t)LATS * ROWS), h.s2.resize((size_t)LATS * NB2);
    h.w1.assign(W1_BYTES, 0), h.w2.assign(W2_BYTES, 0), h.lo1.resize(ROWS), h.lo2.resize(LATS);
    for (auto& c : h.c1) c = (u8)(rnd() & 15);
    for (auto& c : h.c2) c = (u8)(rnd() & 15);
    for (int r = 0; r < ROWS; r++) for (int b = 0; b < NB1; b++) h.s1[(size_t)r * NB1 + b] = (u8)(118 - OFF[r / SLAB] + rnd() % 4);
    for (int i = 0; i < wide_rows; i++) h.s1[(size_t)(700 + 331 * i) * NB1 + 5] -= 6;          // rows that the load refuses
    for (int r = 0; r < LATS; r++) for (int b = 0; b < NB2; b++) h.s2[(size_t)r * NB2 + b] = (u8)(121 + rnd() % 4 - (r % 37 == 5 && rnd() % 3 == 0 ? 1 + rnd() % 9 : 0));
    h.s2[(size_t)0 * NB2 + 0] = 124;                       // row 0, block 0 keeps its bits: the planted fault of w2 changes the first code there
    for (int r = 0; r < ROWS; r++) {
        for (int c = 0; c < LATS; c++) set_nib(h.w1.data(), w1_code(r, c), h.c1[(size_t)r * LATS + c]);
        for (int b = 0; b < NB1; b++) h.w1[w1_scale(r, b)] = h.s1[(size_t)r * NB1 + b];
    }
    for (int r = 0; r < LATS; r++) {
        for (int c = 0; c < ROWS; c++) set_nib(h.w2.data(), w2_code(r, c), h.c2[(size_t)r * ROWS + c]);
        for (int b = 0; b < NB2; b++) h.w2[w2_scale(r, b)] = h.s2[(size_t)r * NB2 + b];
    }
    h.wide = low(h.w1.data(), h.w2.data(), h.lo1.data(), h.lo2.data());
    for (int r = 0; r < LATS; r++) for (int c = 0; c < ROWS; c++) { const int d = h.lo2[r] + 3 - h.s2[(size_t)r * NB2 + c / 32], m = M2[h.c2[(size_t)r * ROWS + c] & 7] << 3; h.lost += d > 0 && ((m >> std::min(d, 31)) << std::min(d, 31)) != m; }
    return h;
}
// what an entry gives: everything the lane can show (Tap) and its result
struct Val { std::vector<int32_t> s1, s2; std::vector<u8> a8, e, e0; std::vector<uint16_t> out; u8 flag = 0xee; Val() : s1(ROWS), s2(LATS), a8(ROWS), e(NSLAB), e0(NSLAB), out(LATS) {} };
// NAIVE: the kernels' rule (NOTES of the bit comparison with the card) for one entry, from the unpacked weights, int64 sums, ldexp / frexp / nearbyint in place of the bit tricks
static void naive(const Half& h, const int8_t* x8, float f, float ew, Val& v) {
    std::vector<float> y(ROWS);
    bool high = false;
    for (int r = 0; r < ROWS; r++) {
        const u8* sc = &h.s1[(size_t)r * NB1];
        const int lo = std::max((int)*std::min_element(sc, sc + NB1), (int)*std::max_element(sc, sc + NB1) - 3);
        long long s = 0;
        for (int c = 0; c < LATS; c++) { const int q = h.c1[(size_t)r * LATS + c]; s += (long long)x8[xl8(c)] * (q & 8 ? -1 : 1) * M2[q & 7] * (1ll << (sc[c / 32] - lo)); }
        v.s1[r] = (int)s;
        float t = (float)s * ldexpf(f, lo - 128);
        high |= t >= 0.6f;
        t = t > 0.f ? fminf(t, 1.f) : 0.f;
        const float z = t * t;
        float p;
        const uint32_t c0 = 0x3c80f082u;
        memcpy(&p, &c0, 4);
        for (float c : {-0.052303962409496307373f, 0.1331529766321182251f, -0.33332768082618713379f}) p = fmaf(p, z, c);
        const float th = fmaf(t, p * z, t);
        y[r] = th * th;
    }
    v.flag = high ? CARD_TANH : DONE;
    if (high) return;
    const float wq = ldexpf(ew, 8);
    int top = 0;
    std::vector<u8> pre(ROWS);
    for (int p = 0; p < NSLAB; p++) {
        const float m = *std::max_element(y.begin() + p * SLAB, y.begin() + (p + 1) * SLAB) * wq;
        int ex = 0, ee = 1;
        if (m > 1e-30f) { frexpf(m * (256.f / 255.f), &ex); ee = ex + 119; }
        v.e0[p] = (u8)ee, top = std::max(top, ee);
        for (int r = 0; r < SLAB; r++) pre[p * SLAB + r] = (u8)(int)nearbyintf(ldexpf(y[p * SLAB + r] * wq, 127 - ee));
    }
    for (int p = 0; p < NSLAB; p++) {
        const int d = top - 5 - v.e0[p];
        v.e[p] = (u8)(d > 0 ? top - 5 : v.e0[p]);
        for (int r = 0; r < SLAB; r++) v.a8[p * SLAB + r] = (u8)(d <= 0 ? pre[p * SLAB + r] : d > 8 ? 0 : (pre[p * SLAB + r] + (1 << (d - 1))) >> d);
    }
    for (int r = 0; r < LATS; r++) {
        const u8* sc = &h.s2[(size_t)r * NB2];
        const int lo = std::max((int)*std::min_element(sc, sc + NB2), (int)*std::max_element(sc, sc + NB2) - 3);
        long long c = 0;
        for (int p = 0; p < NSLAB; p++) {
            const int k = p ? v.e[p - 1] - v.e[p] : 0;
            c = k >= 0 ? c * (1ll << k) : c >> -k;         // to this slab's unit; to the right: rounded down
            for (int col = p * SLAB; col < (p + 1) * SLAB; col++) { const int q = h.c2[(size_t)r * ROWS + col], mg = (M2[q & 7] * 8) >> std::min(lo + 3 - sc[col / 32], 31); c += (long long)v.a8[col] * (q & 8 ? -mg : mg); }
        }
        v.s2[r] = (int)c;
        v.out[r] = (uint16_t)((fbits(ldexpf((float)(int)c, lo - 128 + v.e[NSLAB - 1] - 127)) + 0x8000u) >> 16);
    }
}

constexpr int NT = 64;                                     // made-up tokens
struct Tok { int8_t x8[LATS]; float f, ew; };
struct Cnt {
    long eq[6] = {}, n[6] = {};
    long diff() const { long d = 0; for (int i = 0; i < 6; i++) d += n[i] - eq[i]; return d; }
    void operator+=(const Cnt& o) { for (int i = 0; i < 6; i++) eq[i] += o.eq[i], n[i] += o.n[i]; }
    std::string str() const {
        static const char* nm[6] = {"flags", "w1 sums", "bytes and exponents for w2", "w2 sums", "bf16 out", "ready / done"};
        std::string s;
        for (int i = 0; i < 6; i++) if (n[i]) s += std::string(s.empty() ? "" : ", ") + nm[i] + " " + std::to_string(eq[i]) + " of " + std::to_string(n[i]);
        return s + " equal";
    }
};
template <class T> static void cmp(Cnt& c, int k, const T* a, const T* b, size_t n) { for (size_t i = 0; i < n; i++) c.eq[k] += a[i] == b[i]; c.n[k] += (long)n; }
static void cmp_val(Cnt& c, const Val& a, const Val& ref, bool taps = true) {
    cmp(c, 0, &a.flag, &ref.flag, 1);
    cmp(c, 4, a.out.data(), ref.out.data(), LATS);
    if (!taps) return;
    cmp(c, 1, a.s1.data(), ref.s1.data(), ROWS);
    if (ref.flag) return;
    cmp(c, 2, a.a8.data(), ref.a8.data(), ROWS), cmp(c, 2, a.e.data(), ref.e.data(), NSLAB), cmp(c, 2, a.e0.data(), ref.e0.data(), NSLAB);
    cmp(c, 3, a.s2.data(), ref.s2.data(), LATS);
}

// a work list over made-up halves and tokens, with everything it writes to
struct Spec { int half; std::vector<int> toks; uint16_t cut1, cut2; };
static bool g_home = false;                               // the jobs read w2 as one card keeps it: the share's 64 blocks inside each of the six parts of a whole w2 (Job::w2_step), garbage beside them
struct Work {
    std::vector<Job> jobs;
    std::vector<std::vector<Row>> rows;
    std::vector<Tap> taps;
    std::vector<std::vector<int32_t>> s1, s2;
    std::vector<std::vector<u8>> a8, e, e0, flag;
    std::vector<std::vector<uint16_t>> out;
    std::vector<std::vector<u8>> whole;                   // g_home: a whole w2 a job, [6 parts][128 blocks][W2_PIECE]
    Work(const std::vector<Spec>& sp, const std::vector<Half>& hv, const std::vector<Tok>& tk) {
        const size_t J = sp.size();
        jobs.resize(J), rows.resize(J), taps.resize(J), s1.resize(J), s2.resize(J), a8.resize(J), e.resize(J), e0.resize(J), flag.resize(J), out.resize(J);
        for (size_t i = 0; i < J; i++) {
            const size_t m = sp[i].toks.size();
            s1[i].assign(m * ROWS, 0x5a5a5a5a), s2[i].assign(m * LATS, 0x5a5a5a5a), a8[i].assign(m * ROWS, 0x5a), e[i].assign(m * NSLAB, 0x5a), e0[i].assign(m * NSLAB, 0x5a), flag[i].assign(m, 0xee), out[i].assign(m * LATS, 0xabcd);
            for (size_t t = 0; t < m; t++) { const Tok& k = tk[sp[i].toks[t]]; rows[i].push_back({k.x8, k.f, k.ew, out[i].data() + t * LATS, flag[i].data() + t}); }
            taps[i] = {s1[i].data(), a8[i].data(), e[i].data(), e0[i].data(), s2[i].data()};
            const Half& h = hv[sp[i].half];
            jobs[i] = {0, sp[i].half, sp[i].half & 1, h.w1.data(), h.w2.data(), h.lo1.data(), h.lo2.data(), rows[i].data(), (int)m, sp[i].cut1, sp[i].cut2, &taps[i]};
            if (g_home) {
                const size_t sh = (size_t)(sp[i].half & 1) * NB2 * W2_PIECE, step = 2 * (size_t)NB2 * W2_PIECE;
                whole.emplace_back(6 * step, (u8)0xa5);
                for (int p = 0; p < 6; p++) memcpy(whole.back().data() + p * step + sh, h.w2.data() + (size_t)p * NB2 * W2_PIECE, (size_t)NB2 * W2_PIECE);
                jobs[i].w2 = whole.back().data() + sh, jobs[i].w2_step = step;
            }
        }
    }
    Val val(size_t i, size_t t) const {
        Val v;
        memcpy(v.s1.data(), s1[i].data() + t * ROWS, ROWS * 4), memcpy(v.s2.data(), s2[i].data() + t * LATS, LATS * 4), memcpy(v.a8.data(), a8[i].data() + t * ROWS, ROWS);
        memcpy(v.e.data(), e[i].data() + t * NSLAB, NSLAB), memcpy(v.e0.data(), e0[i].data() + t * NSLAB, NSLAB), memcpy(v.out.data(), out[i].data() + t * LATS, LATS * 2), v.flag = flag[i][t];
        return v;
    }
};
// run a list: `threads` threads in all; the caller's thread is one of them (it works in wait()), or it only polls the ready word
static Cnt run(const std::vector<Spec>& sp, const std::vector<Half>& hv, const std::vector<Tok>& tk, const std::vector<std::vector<Val>>& ref, Form form, int threads, bool caller_works, long spins, int fault, int lists = 1) {
    Cfg cf;
    cf.workers = caller_works ? threads - 1 : threads, cf.spins = spins, cf.form = form, cf.fault = fault;
    Lane lane(cf);
    Cnt c;
    std::vector<std::unique_ptr<Work>> w;
    std::vector<List*> ls;
    for (int k = 0; k < lists; k++) {                      // several lists in flight at once
        w.emplace_back(new Work(sp, hv, tk));
        ls.push_back(lane.submit(w.back()->jobs.data(), (int)w.back()->jobs.size()));
    }
    for (int k = lists - 1; k >= 0; k--) {
        uint32_t entries = 0;
        for (const Spec& s : sp) entries += (uint32_t)s.toks.size();
        if (caller_works) lane.wait(ls[k]);
        else while (!ls[k]->ready.load()) std::this_thread::yield();
        const uint32_t done = ls[k]->done.load();          // read after `ready`: every entry is counted and stored by then
        c.eq[5] += done == entries && ls[k]->entries == entries, c.n[5]++;
        for (size_t i = 0; i < sp.size(); i++) for (size_t t = 0; t < sp[i].toks.size(); t++) cmp_val(c, w[k]->val(i, t), ref[sp[i].half][sp[i].toks[t]]);
        lane.release(ls[k]);
    }
    return c;
}

int main(int argc, char** argv) {
    int plant = 0;
    for (int i = 1; i < argc; i++) if (!strcmp(argv[i], "--fault") && i + 1 < argc) plant = atoi(argv[++i]);
    // ---- layout: every nibble and scale byte of a half has one owner
    {
        std::vector<u8> seen(W1_BYTES * 2, 0), seen2(W2_BYTES * 2, 0);
        bool once = true;
        for (int r = 0; r < ROWS; r++) { for (int c = 0; c < LATS; c++) once &= !seen[w1_code(r, c)]++; for (int b = 0; b < NB1; b++) once &= !seen[2 * w1_scale(r, b)]++ && !seen[2 * w1_scale(r, b) + 1]++; }
        for (int r = 0; r < LATS; r++) { for (int c = 0; c < ROWS; c++) once &= !seen2[w2_code(r, c)]++; for (int b = 0; b < NB2; b++) once &= !seen2[2 * w2_scale(r, b)]++ && !seen2[2 * w2_scale(r, b) + 1]++; }
        for (u8 s : seen) once &= s == 1;
        for (u8 s : seen2) once &= s == 1;
        verdict(once, "layout: codes and scale bytes fill the 835,584 B of w1 and of w2 exactly once");
    }
    // ---- made-up halves: 0 and 1 the two halves of an expert, 2 one with rows of w1 more than 3 bits wide
    std::vector<Half> hv;
    hv.push_back(make_half(0)), hv.push_back(make_half(0)), hv.push_back(make_half(3));
    verdict(hv[0].wide == 0 && hv[1].wide == 0 && hv[2].wide == 3, "low(): rows of w1 more than 3 bits wide are counted (0, 0, 3)");
    verdict(hv[0].lost > 0 && hv[1].lost > 0, "made-up w2: " + std::to_string(hv[0].lost + hv[1].lost) + " codes lose bits (block more than 3 bits below its row's largest)");
    // ---- made-up tokens. The step is set from the size of w1's sums, so that inputs of tanh have a spread of 0.10 to 0.25: some entries reach 0.6
    std::vector<Tok> tk(NT);
    for (Tok& t : tk) for (int c = 0; c < LATS; c++) { int v = 0; for (int k = 0; k < 6; k++) v += (int)(rnd() % 81) - 40; t.x8[c] = (int8_t)std::clamp(v * 2 / 3, -127, 127); }
    double rms = 0;
    for (int r = 0; r < 64; r++) { long long s = 0; for (int c = 0; c < LATS; c++) { const int q = hv[0].c1[(size_t)r * LATS + c]; s += (long long)tk[0].x8[xl8(c)] * (q & 8 ? -1 : 1) * M2[q & 7] * (1 << (hv[0].s1[(size_t)r * NB1 + c / 32] - hv[0].lo1[r])); } rms += (double)s * s * ldexp(1., 2 * (hv[0].lo1[r] - 128)); }
    rms = sqrt(rms / 64);
    static const float spread[8] = {0.10f, 0.12f, 0.10f, 0.17f, 0.08f, 0.25f, 0.11f, 0.14f};
    for (int t = 0; t < NT; t++) tk[t].f = (float)(spread[t % 8] / rms), tk[t].ew = 0.05f + (rnd() % 1000) / 1000.f;
    memset(tk[9].x8, 0, LATS);                             // a token of zeros
    tk[17].f = 0.f;                                        // a step of zero
    tk[25].ew = 1e-36f;                                    // sums below every step
    tk[33].x8[xl8(0)] = -128;                              // the byte that the router never writes
    // ---- the reference: the scalar form, one thread, no cuts, an entry at a time
    std::vector<std::vector<Val>> ref(3, std::vector<Val>(NT));
    {
        std::vector<Spec> sp;
        for (int h = 0; h < 3; h++) for (int t = 0; t < (h == 2 ? 4 : NT); t++) sp.push_back({h, {t}, 0, 0});
        Cfg cf;
        cf.form = SCALAR;
        Lane lane(cf);
        Work w(sp, hv, tk);
        List* l = lane.submit(w.jobs.data(), (int)w.jobs.size());
        const bool before = l->ready.load() == 0 && l->done.load() == 0 && l->entries == sp.size();
        lane.wait(l);
        verdict(before && l->ready.load() == 1 && l->done.load() == sp.size(), "ready word: 0 after submit, 1 after the last result; entries done = entries of the list");
        for (size_t i = 0; i < sp.size(); i++) ref[sp[i].half][sp[i].toks[0]] = w.val(i, 0);
        lane.release(l);
        long raised = 0, zeroed = 0, up = 0, down = 0, card = 0, widef = 0;
        for (int h = 0; h < 2; h++) for (const Val& v : ref[h]) {
            card += v.flag == CARD_TANH;
            if (v.flag) continue;
            const int top = *std::max_element(v.e0.begin(), v.e0.end());
            for (int p = 0; p < NSLAB; p++) raised += v.e[p] != v.e0[p], zeroed += top - 5 - v.e0[p] > 8;
            for (int p = 1; p < NSLAB; p++) up += v.e[p] > v.e[p - 1], down += v.e[p] < v.e[p - 1];
        }
        for (int t = 0; t < 4; t++) widef += (ref[2][t].flag & CARD_WIDE) != 0;
        verdict(card > 0 && card < 2 * NT, "to the card: " + std::to_string(card) + " of " + std::to_string(2 * NT) + " made-up entries have an input of tanh from 0.6 on (flag CARD_TANH), the others are computed");
        verdict(widef == 4, "to the card: " + std::to_string(widef) + " of 4 entries of the half with wide rows of w1 (flag CARD_WIDE)");
        verdict(raised > 0 && zeroed > 0 && up > 0 && down > 0, "paths taken: slabs raised by the level rule " + std::to_string(raised) + " (" + std::to_string(zeroed) + " to zero), borders where w2's sum moves right " + std::to_string(up) + ", left " + std::to_string(down));
        bool zeros = true;
        for (int h = 0; h < 2; h++) for (int t : {9, 17}) for (uint16_t o : ref[h][t].out) zeros &= (o & 0x7fff) == 0;
        verdict(zeros, "a token of zeros and a step of zero give zeros");
    }
    // ---- the scalar form against NAIVE
    {
        Cnt c;
        for (int h = 0; h < 2; h++) for (int t : {0, 1, 3, 5, 12, 25, 33}) {
            Val v;
            naive(hv[h], tk[t].x8, tk[t].f, tk[t].ew, v);
            if (v.flag) { cmp(c, 0, &v.flag, &ref[h][t].flag, 1), cmp(c, 1, v.s1.data(), ref[h][t].s1.data(), ROWS); continue; }
            cmp_val(c, v, ref[h][t]);
        }
        verdict(c.diff() == 0, "scalar form = the rule from the unpacked weights (int64, ldexp, frexp, nearbyint): " + c.str());
    }
    // ---- every form: rows, halves, threads, cuts
    std::vector<Spec> rows64, mixed, cutsl, widel, small;
    for (int m = 1; m <= 64; m++) for (int h = 0; h < 2; h++) {
        Spec s{h, {}, cuts(1 + m % 5), cuts(1 + (m / 2) % 4)};
        for (int i = 0; i < m; i++) s.toks.push_back((m * 7 + i) % NT);
        rows64.push_back(s);
    }
    for (int m : {1, 1, 2, 3, 5, 8, 13, 1, 2, 40}) for (int h = 0; h < 2; h++) {
        Spec s{h, {}, 0, 0};
        for (int i = 0; i < m; i++) s.toks.push_back((m * 11 + 3 * i + h) % NT);
        mixed.push_back(s);
    }
    for (int k = 1; k < NSLAB; k++) for (int h = 0; h < 2; h++) {
        const uint16_t b = (uint16_t)(1u << k);
        cutsl.push_back({h, {k, k + 16, k + 40}, b, b}), cutsl.push_back({h, {k + 1, k + 20}, b, 0}), cutsl.push_back({h, {k + 2, k + 30}, 0, b});
    }
    for (int h = 0; h < 2; h++) cutsl.push_back({h, {2, 4, 6, 8}, 0xfffe, 0xfffe});
    widel.push_back({2, {0, 1, 2, 3}, 0, 0}), widel.push_back({2, {1, 2}, cuts(4), cuts(3)});
    for (int h = 0; h < 2; h++) small.push_back({h, {0, 2, 4, 6}, 0, 0}), small.push_back({h, {0, 2, 4, 6}, cuts(2), cuts(4)});
    int forms = 0;
    for (Form f : {SCALAR, AVX2, AVX512}) {
        if (!form_has(f)) { printf("       %s: not on this CPU or in this build, not tested\n", form_name(f)); continue; }
        forms += f != SCALAR;
        const std::string nm = form_name(f);
        const int pl = f == SCALAR ? 0 : plant;
        {
            std::vector<Spec> sp = mixed;
            if (f == SCALAR) sp.resize(8);
            g_home = true;
            const Cnt c = run(sp, hv, tk, ref, f, 3, true, -1, pl);
            g_home = false;
            verdict(c.diff() == 0, nm + ", w2 read from a whole one-card home (the share's 64 blocks inside each of six parts, garbage beside them): " + c.str());
        }
        if (f != SCALAR) {
            const Cnt c = run(rows64, hv, tk, ref, f, 4, true, -1, pl);
            verdict(c.diff() == 0, nm + ", 1 to 64 rows an expert, both halves, 4 threads: " + c.str());
        }
        Cnt ct;
        for (int T = 1; T <= 12; T++) {
            std::vector<Spec> sp = mixed;
            for (Spec& s : sp) s.cut1 = cuts(T), s.cut2 = cuts(T % 2 ? T : 1);
            if (f == SCALAR) sp.resize(8);
            ct += run(sp, hv, tk, ref, f, T, T % 3 != 0, T == 4 ? -1 : T == 5 ? 0 : 2000, pl, T == 6 ? 2 : 1);
        }
        verdict(ct.diff() == 0, nm + ", 1 to 12 threads (the caller's thread works or only polls; workers that spin, sleep at once, sleep after 2,000 looks; two lists at once): " + ct.str());
        const Cnt cc = run(cutsl, hv, tk, ref, f, 3, true, 2000, pl);
        verdict(cc.diff() == 0, nm + ", a cut at each of the 15 slab borders of w1, of w2, of both, and at all: " + cc.str());
        const Cnt cw = run(widel, hv, tk, ref, f, 2, true, 2000, 0);
        verdict(cw.diff() == 0, nm + ", a half with wide rows of w1: every entry flagged, zeros stored: " + cw.str());
        if (f == SCALAR) continue;
        // the planted faults have to show
        for (int k = 1; k <= 3; k++) {
            const Cnt cf = run(small, hv, tk, ref, f, 2, true, 2000, k);
            verdict(cf.diff() > 0, nm + ", planted fault " + std::to_string(k) + (k == 1 ? " (one wrong code of w1)" : k == 2 ? " (one wrong code of w2)" : " (one slab border without its shift)") + " is reported: " +
                                       std::to_string(cf.diff()) + " values differ (" + cf.str() + ")");
        }
    }
    // ---- lists of calls (submit_calls: the lane of a step runs its parts on these workers): every part once, `ready` behind the last, `first` in front of what waits
    {
        struct Ctx { std::atomic<int> hit[64]; std::atomic<int> seq{0}; int at[64]; std::atomic<uint32_t>* ready; std::atomic<int> early{0}; };
        auto fn = [](void* c, int part) { Ctx& x = *(Ctx*)c; if (x.ready && x.ready->load()) x.early++; x.at[part] = x.seq++; x.hit[part]++; };
        for (int workers : {0, 1, 3, 8, 12}) {
            Cfg cf; cf.workers = workers, cf.spins = 2000;
            Lane ln(cf);
            bool ok = true;
            for (int rep = 0; rep < 200; rep++) {
                Ctx x; for (auto& h : x.hit) h = 0; x.ready = nullptr;
                const int parts = 1 + rep % 48;
                List* l = ln.submit_calls(fn, &x, parts, rep & 1);
                x.ready = &l->ready;
                ln.wait(l);
                for (int i = 0; i < 64; i++) ok &= x.hit[i] == (i < parts);
                ok &= l->done.load() == (uint32_t)parts && l->entries == (uint32_t)parts && !x.early.load();
                ln.release(l);
            }
            { Ctx x; List* l = ln.submit_calls(fn, &x, 0, true); ok &= l->ready.load() == 1; ln.release(l); }
            verdict(ok, "lists of calls on " + std::to_string(workers) + " workers: 200 lists of 1 to 48 parts, every part once, done = parts, no part behind the ready word; an empty list is ready at once");
        }
        {   // the caller alone: a list that waits, then one with `first`: all of the second run before any of the first
            Cfg cf; cf.workers = 0;
            Lane ln(cf);
            Ctx x; for (auto& h : x.hit) h = 0; x.ready = nullptr;
            List* a = ln.submit_calls(fn, &x, 8, false);
            auto fn2 = [](void* c, int part) { Ctx& y = *(Ctx*)c; y.at[32 + part] = y.seq++; y.hit[32 + part]++; };
            List* b = ln.submit_calls(fn2, &x, 4, true);
            ln.wait(b);
            bool ok = a->ready.load() == 0;
            ln.wait(a);
            for (int i = 0; i < 4; i++) ok &= x.hit[32 + i] == 1 && x.at[32 + i] == i;   // first: in the order of the parts, in front
            for (int i = 0; i < 8; i++) ok &= x.hit[i] == 1 && x.at[i] >= 4;
            ln.release(a), ln.release(b);
            verdict(ok, "a list of calls with `first` runs in front of one that waits, its parts in order");
        }
    }
    {   // the pool leaves half of the processors to the threads that write the reply (before: all but four, at most 32: 16 of 20)
        bool ok = pool_threads(20) == 10 && pool_threads(48) == 16 && pool_threads(1) == 1;
        for (int n = 1; n <= 256; n++) ok &= pool_threads(n) >= 1 && pool_threads(n) <= 16 && (n < 2 || 2 * pool_threads(n) <= n);
        verdict(ok, "threads of the pool on 1 to 256 processors: at least one, at most half of them and 16");
    }
    if (!forms) printf("       no vector form on this CPU or in this build: only the scalar form was tested\n");
    printf("%d of %d ok\n", runs - bad, runs);
    return bad != 0;
}
