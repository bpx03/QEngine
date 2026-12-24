// CPU check of the Mistral 5 engine's lookup-draft rules (src/models/mistral5/step_plan.h: lk_cand, lk_take, lk_chances, lk_after, rows_alloc).
// Build: g++ -std=c++20 -O2 -I src tests/mistral5_lookup_unit.cpp -o /tmp/m5lk && /tmp/m5lk (or ctest)
// 1. No copies while lookup is off, the sequence's lookup is off, the back-off runs, or no room is left; a match too short drafts nothing.
// 2. A long match drafts up to lk_max at once (strong), a shorter one lk_lo and only with the MTP layer's agreement; never past the history or `most`.
// 3. Back-off: a step of copies that keeps fewer than half turns copies off for LK_OFF steps, doubling, up to LK_OFFMAX; one that keeps half ends it.
// 4. The running chance follows what holds; the chances of a chain fall; the agreeing MTP draft lifts the first one only.
// 5. Buffers: 8 rows with lookup (7 drafts), as before without.
#include "models/mistral5/step_plan.h"

#include <cstdio>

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
    printf("mistral5_lookup_unit: %d failures\n", fails);
    return fails ? 1 : 0;
}
