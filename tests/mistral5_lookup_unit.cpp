// CPU check of the Mistral 5 engine's lookup-draft rules (src/models/mistral5/step_plan.h: lk_cand, lk_take, lk_chances, lk_after, rows_alloc).
// Build: g++ -std=c++20 -O2 -I src tests/mistral5_lookup_unit.cpp -o /tmp/m5lk && /tmp/m5lk (or ctest)
// 1. No copies while lookup is off, the sequence's lookup is off, the back-off runs, or no room is left; a match too short drafts nothing.
// 2. A long match drafts up to lk_max at once (strong), a shorter one lk_lo and only with the MTP layer's agreement; never past the history or `most`.
// 3. Back-off: a step of copies that keeps fewer than half turns copies off for LK_OFF steps, doubling, up to LK_OFFMAX; one that keeps half ends it.
// 4. The running chance follows what holds; the chances of a chain fall; the agreeing MTP draft lifts the first one only.
// 5. Buffers: 8 rows with lookup (7 drafts), as before without.
// 6. LkRest [m5-turn-index]: over random turns of several conversations (goes on, branches off, goes back, edited or compacted history, a reply given up, another slot, a repeated prompt, a cut in the
//    middle of a reply) a history taken back has the index and the drafts of one made anew; what the turns add to it, too; never more histories than sequences.
#include "models/mistral5/step_plan.h"

#include <cstdio>
#include <random>

#define EXPECT(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
static int fails = 0;
using namespace m5;

int main() {
    Config c;
    c.mtp = 5, c.lookup = 1;                               // lk_min 6, lk_lo 4, lk_hi 12, lk_max 7
    std::vector<int> file;
    for (int i = 0; i < 200; i++) file.push_back(500 + (i * 131) % 211);
    auto hist = [&](int copied) {                          // prompt = the file; the reply copies its first `copied` tokens after two others
        LkSeq s;
        std::vector<int> h = file;
        h.push_back(7), h.push_back(8);
        h.insert(h.end(), file.begin(), file.begin() + copied);
        s.h.set(h.data(), (int)h.size()), s.on = true;
        return s;
    };
    // 1
    {
        LkSeq s = hist(20);
        EXPECT(!lk_cand(s, c, 7).dr.empty());
        Config off = c; off.lookup = 0;
        EXPECT(lk_cand(s, off, 7).dr.empty());
        s.on = false;
        EXPECT(lk_cand(s, c, 7).dr.empty());
        s.on = true, s.a.off = 3;
        EXPECT(lk_cand(s, c, 7).dr.empty());
        s.a.off = 0;
        EXPECT(lk_cand(s, c, 0).dr.empty());
        EXPECT(lk_cand(hist(5), c, 7).dr.empty());          // 5 < lk_min
    }
    // 2
    {
        const LkCand a = lk_cand(hist(20), c, 7);
        EXPECT(a.strong && a.dr.size() == 7);
        for (int i = 0; i < 7; i++) EXPECT(a.dr[i] == file[20 + i]);
        EXPECT(lk_take(a, -1) && lk_take(a, file[20]));      // long: taken whatever the MTP layer drafts
        const LkCand b = lk_cand(hist(8), c, 7);
        EXPECT(!b.strong && b.dr.size() == 4 && b.dr[0] == file[8]);
        EXPECT(lk_take(b, file[8]) && !lk_take(b, file[8] + 1));   // short: only with the agreement
        EXPECT(lk_cand(hist(20), c, 3).dr.size() == 3);     // most
        LkSeq e;                                             // the match ends next to the history's end: a period of 9 tokens
        std::vector<int> h;
        for (int i = 0; i < 40; i++) h.push_back(900 + i % 9);
        e.h.set(h.data(), (int)h.size()), e.on = true;
        const LkCand p = lk_cand(e, c, 7);
        EXPECT(p.dr.size() == 7 && p.dr[0] == 900 + 40 % 9);
        EXPECT(!lk_take(LkCand{}, 0));
    }
    // 3
    {
        LkSeq s = hist(20);
        s.n = 7, lk_after(s, 7, 2);                          // 1 of 7 held
        EXPECT(s.a.off == LK_OFF && s.n == 0);
        for (int i = 0; i < LK_OFF; i++) lk_after(s, 5, 6); // MTP steps count the back-off down
        EXPECT(s.a.off == 0 && lkb::lk_allowed(s.a));
        s.n = 7, lk_after(s, 7, 1);
        EXPECT(s.a.off == 2 * LK_OFF);
        for (int i = 0; i < 6; i++) { s.a.off = 0, s.n = 7, lk_after(s, 7, 1); }
        EXPECT(s.a.off == LK_OFFMAX);
        s.a.off = 0, s.n = 7, lk_after(s, 7, 5);            // 4 of 7: at least half
        EXPECT(s.a.off == 0 && s.a.miss == 0);
        s.n = 0, lk_after(s, 5, 1);                         // a bad MTP step is no failure of the copies
        EXPECT(s.a.off == 0 && s.a.miss == 0);
    }
    // 4
    {
        LkSeq s;
        const float p0 = s.p;
        s.n = 7, lk_after(s, 7, 8);                          // all held
        EXPECT(s.p > p0);
        const float p1 = s.p;
        s.n = 7, lk_after(s, 7, 1);                          // none held
        EXPECT(s.p < p1);
        const auto P = lk_chances(s, 4);
        EXPECT(P.size() == 4 && P[0] == s.p && P[3] < P[2] && P[2] < P[1] && P[1] < P[0]);
        const auto Q = lk_chances(s, 4, 0.99f);
        EXPECT(Q[0] == 0.99f && Q[1] == 0.99f * s.p);
        EXPECT(lk_chances(s, 2, 0.1f)[0] == s.p);           // a weak MTP chance does not lower the copy's
    }
    // 5
    {
        Config a; a.mtp = 5;
        EXPECT(rows_alloc(a) == 6);
        a.lookup = 1;
        EXPECT(rows_alloc(a) == 8);
        a.seqs = 4, a.rows = 4;
        EXPECT(rows_alloc(a) == 8);
        a.seqs = a.rows = 32;
        EXPECT(rows_alloc(a) == 32);
        a.mtp = 0, a.seqs = a.rows = 1;
        EXPECT(rows_alloc(a) == 1);                          // lookup needs the MTP layer
    }
    // 6
    {
        std::mt19937 rng(11);
        auto rnd = [&](int n) { return (int)(rng() % (unsigned)n); };
        auto grow = [&](std::vector<int>& t, int n) {        // new text, a quarter of it copied from before
            for (const size_t to = t.size() + n; t.size() < to;) {
                if (t.size() > 100 && !rnd(4)) { const int from = rnd((int)t.size() - 60), len = 5 + rnd(50); for (int i = 0; i < len && t.size() < to; i++) t.push_back(t[from + i]); }
                else t.push_back(rnd(3) ? rnd(40) : rnd(VOCAB));
            }
        };
        long turns = 0, back = 0, given_up = 0;
        for (int round = 0; round < 12; round++) {
            const int S = 1 + round % 5;                     // sequences
            std::vector<LkSeq> s(S);
            LkRest rest;
            std::vector<int> sys;
            grow(sys, 3000);
            std::vector<std::vector<int>> conv(S + 2, sys);   // more conversations than sequences
            for (auto& x : conv) grow(x, 9000 + rnd(9000));
            auto same = [&](const lkb::Hist& h, const std::vector<int>& t) {
                lkb::Hist f;
                f.set(t.data(), (int)t.size());
                const auto a = h.find(), b = f.find();
                return h.t == f.t && h.prev == f.prev && h.head == f.head && h.known == f.known && a.len == b.len && a.j == b.j;
            };
            std::vector<int> of(S, -1);                      // the conversation a sequence writes
            for (int turn = 0; turn < 60; turn++) {
                const int q = rnd(S), c0 = rnd((int)conv.size());
                if (of[q] >= 0) { rest.end(s, q), of[q] = -1; EXPECT(s[q].h.size() == 0); }
                if (std::count(of.begin(), of.end(), c0)) continue;
                std::vector<int>& t = conv[c0];
                switch (rnd(8)) {
                    case 0: t.resize(t.size() - rnd((int)t.size() / 2)); break;                                  // back to an earlier place
                    case 1: t[rnd((int)t.size())] = rnd(VOCAB); break;                                             // edited
                    case 2: { std::vector<int> x(sys); grow(x, 6000), x.insert(x.end(), t.end() - 2000, t.end()), t = x; break; }   // compacted
                    case 3: t = conv[rnd((int)conv.size())]; break;                                              // a branch of another one
                    case 4: break;                                                                              // the same prompt again
                    default: grow(t, 1 + rnd(400));
                }
                if (t.size() < 9000) grow(t, 9000);
                size_t held = 0;
                for (auto& h : rest.v) held += h.t.size();
                rest.begin(s, q, t.data(), (int)t.size()), of[q] = c0, turns++;
                size_t now = 0;
                for (auto& h : rest.v) now += h.t.size();
                back += now < held;
                EXPECT(same(s[q].h, t));
                std::vector<int> x(t);                       // the reply; the client may leave before it has all of it
                const size_t from = x.size();
                grow(x, 1 + rnd(300));
                for (size_t i = from; i < x.size();) { const int k = std::min<int>(1 + rnd(8), (int)(x.size() - i)); s[q].h.add(&x[i], k), i += k; }
                EXPECT(same(s[q].h, x));
                if (rnd(4)) t = x; else t.assign(x.begin(), x.begin() + from + rnd((int)(x.size() - from))), given_up++;
                int used = 0;
                for (auto& y : s) used += y.h.size() > 0;
                EXPECT((int)rest.v.size() + used <= S && (int)rest.v.size() <= LK_REST);
            }
        }
        EXPECT(turns > 300 && back > 100 && given_up > 50);
        printf("histories: %ld turns, %ld went on in a kept index, %ld replies given up\n", turns, back, given_up);
        // the choice: the longest useful one, never one that costs more than a new index; short ones do not wait; off: none does
        std::vector<LkSeq> s(3);
        LkRest rest;
        std::vector<int> a, b;
        grow(a, 20000), b.assign(a.begin(), a.begin() + 9000), grow(b, 15000);
        rest.begin(s, 0, a.data(), 20000), rest.begin(s, 1, b.data(), 24000), rest.end(s, 0), rest.end(s, 1);
        EXPECT(rest.v.size() == 2 && rest.v[0].size() == 24000);
        rest.begin(s, 2, a.data(), 9000);                    // both would give up more than they bring
        EXPECT(rest.v.size() == 2 && s[2].h.size() == 9000);
        rest.begin(s, 0, a.data(), 15000);
        EXPECT(rest.v.size() == 1 && rest.v[0].size() == 24000);
        rest.end(s, 0), rest.end(s, 2);
        rest.begin(s, 0, b.data(), LK_REST_MIN - 1), rest.end(s, 0);
        for (auto& h : rest.v) EXPECT(h.size() >= LK_REST_MIN);
        rest.v.clear(), rest.on = false;
        rest.begin(s, 0, a.data(), 20000), rest.end(s, 0);
        EXPECT(rest.v.empty() && s[0].h.size() == 0);
    }
    printf("mistral5_lookup_unit: %d failures\n", fails);
    return fails ? 1 : 0;
}
