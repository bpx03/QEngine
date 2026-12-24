// Which experts of a prompt block the CPU lane takes (src/models/mistral5/moe_lane_pick.h). No card, no model.
//   g++ -std=c++20 -O2 -Isrc/models/mistral5 tests/mistral5_lane_pick_unit.cpp -o lane_pick_unit && ./lane_pick_unit
// Random routings and random maps. Checked: every entry is computed exactly once (by the lane if its expert is skipped on the card, else by the card); the lane takes only experts whose two
// halves lie at home only and that have at most `most` rows; an expert with a flagged entry goes back to the card as a whole; the same input gives the same choice; and a planted fault
// (an expert that is on the card taken all the same) is found.
#include "moe_lane_pick.h"

#include <cstdio>
#include <numeric>

using namespace m5;
static long long checks = 0, bad = 0;
static void chk(bool ok, const char* what) { checks++; if (!ok && bad++ < 20) printf("MISMATCH %s\n", what); }

static long long run(unsigned seed, bool plant) {
    unsigned r = seed;
    auto rnd = [&](int n) { r = r * 1664525u + 1013904223u; return (int)((r >> 8) % (unsigned)n); };
    const int nl = 1 + rnd(3), ne = 16 + rnd(48), n = nl * ne * 2, K = 10, T = 1 + rnd(200), most = 1 + rnd(20), layer = rnd(nl);
    XMap m;
    std::vector<int> order(n);
    for (int i = 0; i < n / 2; i++) order[2 * i] = 2 * i, order[2 * i + 1] = 2 * i + 1;   // whole experts side by side, in a random order
    for (int i = n / 2 - 1; i > 0; i--) { const int j = rnd(i + 1); std::swap(order[2 * i], order[2 * j]); std::swap(order[2 * i + 1], order[2 * j + 1]); }
    const int slots = 2 * rnd(n / 2 + 1);
    chk(m.init(n, slots, rnd(slots + 1), 2, order), "init");
    if (plant) for (int e = 0; e < ne; e++) { const int x = xhalf(layer, e, 0, ne); if (m.slot[x] >= 0) { m.slot[x] = m.slot[x + 1] = -1; break; } }   // the map lies: a half on the card looks as if at home
    std::vector<int> ids(T * K);
    for (int t = 0; t < T; t++) for (int k = 0; k < K; k++) { int e; bool dup; do { e = rnd(ne); dup = false; for (int j = 0; j < k; j++) dup |= ids[t * K + j] == e; } while (dup); ids[t * K + k] = e; }
    LanePick p, q;
    p.pick(m, layer, ne, ids.data(), T * K, most), q.pick(m, layer, ne, ids.data(), T * K, most);
    chk(p.rows == q.rows && p.skip == q.skip, "the same input gave another choice");
    std::vector<unsigned char> flags(p.rows.size(), 0);
    for (size_t i = 0; i < flags.size(); i++) flags[i] = !rnd(40);
    const int went = p.back(flags.data());
    std::vector<int> by(T * K, 0);                        // who computes an entry: +1 the lane, +2 the card
    for (const LanePick::Take& t : p.take) for (int i = 0; i < t.n; i++) {
        const int en = p.rows[t.first + i];
        by[en] += 1;
        chk(ids[en] == t.expert, "an entry in the list of another expert");
        chk(!flags[t.first + i], "a flagged entry stayed with the lane");
    }
    for (int i = 0; i < T * K; i++) if (!p.skip[ids[i]]) by[i] += 2;
    long long wrong = 0;
    for (int i = 0; i < T * K; i++) chk(by[i] == 1 || by[i] == 2, "an entry is computed twice or not at all");
    std::vector<int> cnt(ne, 0);
    for (int e : ids) cnt[e]++;
    XMap t0;                                              // the true map for the planted case: taken experts must really be at home only
    (void)t0;
    for (const LanePick::Take& t : p.take) {
        chk(cnt[t.expert] == t.n && t.n <= most, "the lane took an expert with too many rows, or not all of its rows");
        const int x = xhalf(layer, t.expert, 0, ne);
        wrong += m.who[m.at[x]] != x || m.kind[m.at[x]] != XK_HOME || m.kind[m.at[x + 1]] != XK_HOME;   // (what the card's table says: a taken expert lies at home)
    }
    long long sum = 0;
    for (const LanePick::Take& t : p.take) sum += t.n;
    chk(sum == p.taken && went >= 0, "the count of the lane's entries");
    return wrong;
}
int main() {
    long long w = 0, found = 0;
    for (unsigned s = 1; s <= 2000; s++) w += run(s, false);
    chk(w == 0, "the lane took an expert that the table has on the card");
    for (unsigned s = 1; s <= 2000; s++) found += run(s, true) > 0;
    chk(found > 0, "the planted fault (an expert on the card taken by the lane) was NOT found");
    printf("lane pick unit: %lld checks, %lld failed; planted fault found in %lld of 2000 cases\n", checks, bad, found);
    return bad ? 1 : 0;
}
