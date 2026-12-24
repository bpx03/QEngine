// The expert places of Mistral 5 on one card (src/models/mistral5/moe_place.h): random policies never break the rule that keeps a text right. No card.
//   g++ -std=c++20 -O2 -Isrc/models/mistral5 tests/mistral5_place_unit.cpp -o place_unit && ./place_unit
// A model of the memory beside the map: every place holds the half whose bytes are complete there (-1: garbage, -2: being written). After every call: XMap::broken() is 0, and the
// place that the table names holds exactly that half, complete: what a kernel would read. Copies land in any order, as on two streams.
#include "moe_place.h"

#include <cstdio>
#include <cstdlib>
#include <numeric>

using namespace m5;
static long long checks = 0, bad = 0;
static void chk(bool ok, const char* what) { checks++; if (!ok && bad++ < 20) printf("MISMATCH %s\n", what); }

struct Pending { int x; XCopy c; int kind; };             // kind 0: in as sole, 1: in as copy, 2: out, 3: keep (a home for a sole half)
static void run(unsigned seed, int n, int slots, int copies, int spare, int ops) {
    XMap m;
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    unsigned r = seed;
    auto rnd = [&](int k) { r = r * 1664525u + 1013904223u; return (int)((r >> 8) % (unsigned)k); };
    for (int i = n - 1; i > 0; i--) std::swap(order[i], order[rnd(i + 1)]);
    chk(m.init(n, slots, copies, spare, order), "init");
    std::vector<int> mem(m.places(), -1);
    for (int x = 0; x < n; x++) { if (m.slot[x] >= 0) mem[m.slot[x]] = x; if (m.home[x] >= 0) mem[m.home[x]] = x; }   // the loader
    auto right = [&](const char* what) {
        chk(m.broken() == 0, what);
        for (int x = 0; x < n; x++) chk(mem[m.at[x]] == x, "the table names a place that does not hold the half");
    };
    right("after init");
    chk(m.count(XS_COPY) == std::min(copies, std::min(slots, n)) && m.count(XS_SOLE) == std::min(slots, n) - m.count(XS_COPY), "init: sole and copy slots");
    std::vector<Pending> fly;
    std::vector<int> lent;
    for (int i = 0; i < ops; i++) {
        const int x = rnd(n), what = rnd(10);
        XCopy c{};
        if (what < 3) { if (m.in_begin(x, c)) { chk(mem[c.from] == x && m.kind[c.to] == XK_SLOT, "in: from the home into a slot"); mem[c.to] = -2; fly.push_back({x, c, rnd(2)}); } }
        else if (what < 5) { if (m.slot[x] >= 0 && m.st[m.slot[x]] == XS_COPY) { const int s = m.slot[x]; chk(m.drop(x), "drop"); mem[s] = -1; } else chk(!m.drop(x), "drop of what is no copy"); }
        else if (what < 7) { if (m.out_begin(x, c)) { chk(mem[c.from] == x && m.kind[c.to] == XK_HOME, "out: from the slot into a home"); mem[c.to] = -2; fly.push_back({x, c, 2 + (rnd(4) == 0)}); } }
        else if (what == 7 && !fly.empty()) {             // a copy lands, any of those in flight
            const int k = rnd((int)fly.size());
            const Pending p = fly[k];
            fly.erase(fly.begin() + k);
            mem[p.c.to] = p.x;
            if (p.kind < 2) { const int h = m.home[p.x]; m.in_done(p.x, p.kind == 0); if (p.kind == 0) mem[h] = -1; }
            else if (p.kind == 2) { const int s = m.slot[p.x]; m.out_done(p.x); mem[s] = -1; }
            else m.keep_done(p.x);
        } else if (what == 8) {
            if (!m.free_slot.empty() && rnd(2)) { const int p = m.free_slot[rnd((int)m.free_slot.size())]; chk(m.lend(p), "lend a free slot"); lent.push_back(p); }
            else if (!lent.empty()) { m.give_back(lent.back()); lent.pop_back(); }
            if (m.slot[x] >= 0) chk(!m.lend(m.slot[x]), "a slot with a half was lent");
        } else if (what == 9 && rnd(50) == 0) { const int p0 = m.add_homes(3); if (p0 >= 0) mem.resize(m.places(), -1); }
        right("after a call");
        m.take_changed();
    }
    // everything lands; then every half can leave the card and come back
    for (const Pending& p : fly) { mem[p.c.to] = p.x; if (p.kind < 2) { const int h = m.home[p.x]; m.in_done(p.x, p.kind == 0); if (p.kind == 0) mem[h] = -1; } else if (p.kind == 2) { const int s = m.slot[p.x]; m.out_done(p.x); mem[s] = -1; } else m.keep_done(p.x); }
    right("all landed");
    chk(m.count(XS_IN) == 0 && m.count(XS_OUT) == 0, "nothing in flight at the end");
}

int main() {
    XMap m;
    std::vector<int> o(10);
    std::iota(o.begin(), o.end(), 0);
    chk(!m.init(10, 4, 5, 0, o), "init: more copies than slots");
    chk(!m.init(10, 70000, 0, 0, o), "init: more places than 16 bits");
    chk(m.init(10, 4, 1, 0, o) && m.count(XS_SOLE) == 3 && m.count(XS_COPY) == 1 && m.places() == 4 + 7 && m.spare_home.empty(), "init: 3 sole, 1 copy, 7 homes");
    XCopy c{};
    chk(!m.out_begin(0, c), "out without a spare home");
    chk(m.drop(3) && m.in_begin(9, c) && c.from == m.home[9] && c.to == 3, "drop a copy, fill its slot");
    m.in_done(9, true);
    chk(m.broken() == 0 && m.at[9] == 3 && m.home[9] < 0 && m.spare_home.size() == 1 && m.out_begin(0, c), "a sole fill frees its home for a write-back");
    // the real sizes: 29 layers x 512 x 2 halves, 8,640 slots of which 960 are copies, 128 spare homes
    for (unsigned s = 1; s <= 3; s++) run(s, 29696, 8640, 960, 128, 20000);
    for (unsigned s = 1; s <= 40; s++) run(100 + s, 200 + (int)s * 7, (int)(s * 13 % 150), (int)(s * 5 % 40) % ((int)(s * 13 % 150) + 1), (int)(s % 9), 4000);
    run(7, 64, 64, 0, 0, 2000);                           // everything on the card, no home at all
    run(8, 64, 80, 64, 4, 2000);                          // more slots than halves
    printf("%s: %lld of %lld checks failed\n", bad ? "FAILED" : "ok", bad, checks);
    return bad != 0;
}
