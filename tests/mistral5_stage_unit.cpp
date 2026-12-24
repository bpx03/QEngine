// Prompts on one card, a layer's experts copied ahead (src/models/mistral5/moe_stage.h): the order of the two streams keeps every read right. No card, no model.
//   g++ -std=c++20 -O2 -Isrc/models/mistral5 tests/mistral5_stage_unit.cpp -o stage_unit && ./stage_unit
// A model of the card: every place holds the half whose bytes are complete there (-2 while a copy writes it), the card's own table, and two streams of operations: S (the policy's: copies,
// table words, waits for K) and K (the experts' launches: a READ of a layer looks every expert up in the card's table, as expert_off does, and must find that half complete; waits for S).
// The host issues whole chunks ahead; then the two streams run in a random interleaving that keeps their waits. Checked: every read, XMap::broken() after every call, that halves do come
// onto the card (reads from slots), that a chunk below the least size brings nothing, and that the two planted faults (Stage::fault) ARE found: a launch looks its places up (LOOK) and
// reads the weights later (READ), so a slot that is written between the two is a wrong read. The second fault needs a directed schedule (`lead`): the experts' stream a chunk ahead of the policy's.
// A chunk that an error of the host breaks off (`stop`): the host waits for both streams, and what was brought leaves (Stage::broke), before a step reads; waiting for K alone is the fault that
// has to be found, and slots that nobody gives back are the other one.
#include "moe_stage.h"

#include <cstdio>
#include <cstdlib>
#include <numeric>

using namespace m5;
static long long checks = 0, bad = 0;
static void chk(bool ok, const char* what) { checks++; if (!ok && bad++ < 20) printf("MISMATCH %s\n", what); }

enum { BEGIN, END, WORD, WAIT, LOOK, READ };              // BEGIN / END: a copy starts to write its target, has written it; LOOK: a launch takes the places from the table; READ: it reads the weights there
struct Op { int kind, a, b; };                           // BEGIN: from, to; END: from, to; WORD: half, place; WAIT: operations of the other stream that must be done; READ: layer
struct Sim {
    XMap* m; std::vector<Op> s, k;
    void copies(const std::vector<XCopy>& v) { for (const XCopy& c : v) s.push_back({BEGIN, c.from, c.to}), s.push_back({END, c.from, c.to}); }
    void words() { for (int x : m->take_changed()) s.push_back({WORD, x, m->at[x]}); }
    void k_waits_s() { k.push_back({WAIT, (int)s.size(), 0}); }
    void s_waits_k() { s.push_back({WAIT, (int)k.size(), 0}); }
};
// one case: `chunks` chunks of the given sizes over `nl` layers; returns reads that found a wrong or torn half
static long long run(unsigned seed, int nl, int ne, int slots, int nfree, int fault, long long& from_slots, long long& reads, bool mixed, int lead = -1, int stop = 0, long long* kept = nullptr) {   // lead >= 0: all is issued first, then S runs as far as it can, K `lead` operations, S again. stop: chunks 1, 3 and 5 break off somewhere; 1: the host waits for both streams and broke(), 2: it waits for K alone, as before 12-23; kept: chunks that left slots taken
    unsigned r = seed;
    auto rnd = [&](int n) { r = r * 1664525u + 1013904223u; return (int)((r >> 8) % (unsigned)n); };
    const int n = nl * ne * 2;
    XMap m;
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    for (int i = n - 1; i > 0; i--) std::swap(order[i], order[rnd(i + 1)]);
    chk(m.init(n, slots, slots / 2, 4, order), "init");
    for (int i = n - 1, f = nfree; i >= 0 && f > 0; i--) if (m.slot[order[i]] >= 0 && m.drop(order[i])) f--;   // free slots, as M5_XFREE makes them
    m.take_changed();
    std::vector<int> mem(m.places(), -1), tab(n), cap(n, 0);
    for (int x = 0; x < n; x++) { if (m.slot[x] >= 0) mem[m.slot[x]] = x; if (m.home[x] >= 0) mem[m.home[x]] = x; tab[x] = m.at[x]; }
    std::vector<unsigned short> heat((size_t)nl * ne);
    for (int l = 0; l < nl; l++) { for (int e = 0; e < ne; e++) heat[(size_t)l * ne + e] = (unsigned short)e; for (int e = ne - 1; e > 0; e--) std::swap(heat[(size_t)l * ne + e], heat[(size_t)l * ne + rnd(e + 1)]); }
    Stage st;
    st.init(&m, nl, ne, heat.data(), nl), st.fault = fault;
    Sim d{&m, {}, {}};
    size_t ps = 0, pk = 0;
    long long wrong = 0;
    auto step = [&](bool S) {                             // one operation of a stream, if it may run; false: it waits or is empty
        std::vector<Op>& q = S ? d.s : d.k; size_t& p = S ? ps : pk;
        if (p >= q.size()) return false;
        const Op o = q[p];
        if (o.kind == WAIT && (size_t)o.a > (S ? pk : ps)) return false;
        if (o.kind == BEGIN) mem[o.b] = -2;
        if (o.kind == END) mem[o.b] = mem[o.a];
        if (o.kind == WORD) tab[o.a] = o.b;
        if (o.kind == LOOK) for (int e = 0; e < ne; e++) for (int h = 0; h < 2; h++) { const int x = xhalf(o.a, e, h, ne); cap[x] = tab[x]; }
        if (o.kind == READ) for (int e = 0; e < ne; e++) for (int h = 0; h < 2; h++) { const int x = xhalf(o.a, e, h, ne); wrong += mem[cap[x]] != x; if (!o.b) reads++, from_slots += m.kind[cap[x]] == XK_SLOT; }   // (b: a step's read, not counted as a chunk's)
        p++;
        return true;
    };
    // the card runs behind the host as far as it likes; at times only one of the two streams gets on (the other is busy with long work)
    auto drain = [&](bool all) { const int mode = all ? 0 : rnd(4); for (;;) { if (!all && !rnd(4)) break; if (mode == 1 ? step(false) : mode == 2 ? step(true) : step(rnd(2)) || step(true) || step(false)) continue; break; } };
    for (int c = 0; c < 6; c++) {
        const int T = mixed && c % 2 ? 100 : 8192;
        const size_t free0 = m.free_slot.size();
        st.chunk(d, T, STAGE_MIN, 0);
        chk(m.broken() == 0, "the map after chunk()");
        const int brk = stop && c % 2 ? rnd(nl) : nl; const bool half = brk < nl && rnd(2);   // the chunk ends behind layer brk, or between the hook in front of its launches and them
        for (int l = 0; l < nl; l++) {
            if (mixed && c == 2 && l == 1 && nl > 2) continue;   // a block that is not issued in this chunk (never the last layer's: the engine refuses that pattern, prefill_stage.cuh)
            const int next = l + 1 < nl ? l + 1 : -1;
            st.before(d, l, next);
            chk(m.broken() == 0, "the map after before()");
            if (l == brk && half) break;
            d.k.push_back({LOOK, l, 0}), d.k.push_back({READ, l, 0});
            st.after(d, l, next);
            chk(m.broken() == 0, "the map after after()");
            if (lead < 0) drain(false);
            if (l == brk) break;
        }
        auto wait = [&] { while (pk < d.k.size() || (stop == 1 && ps < d.s.size())) if (!step(rnd(2)) && !step(false) && !step(true)) { chk(false, "a stream waits for ever behind a chunk that broke off"); break; } };
        if (brk < nl) {
            wait();
            if (stop == 1) {
                st.broke(d), wait();
                chk(m.broken() == 0 && m.free_slot.size() == free0 && m.count(XS_IN) == 0, "behind a chunk that broke off a slot is not given back");
                for (int x = 0; x < n; x++) chk(tab[x] == m.at[x], "behind a chunk that broke off the card's table and the map differ");
            } else if (kept) *kept += m.free_slot.size() != free0;
        }
        for (int l = 0; l < nl; l++) {                    // a decode step behind the chunk: it reads every layer, and no hook stands in front of it
            d.k.push_back({LOOK, l, 0}), d.k.push_back({READ, l, 1});
        }
    }
    st.chunk(d, 0, STAGE_MIN, 0);                         // (what a skipped block left behind goes home)
    if (lead >= 0) { while (step(true)) {} for (int i = 0; i < lead && step(false); i++) {} for (int i = rnd(4 * ne) + 1; i > 0 && step(true); i--) {} step(false); }
    drain(true);
    chk(ps == d.s.size() && pk == d.k.size(), "a stream waits for ever");
    chk(m.count(XS_IN) == 0, "a half is left on its way");
    if (!fault) for (int x = 0; x < n; x++) chk(mem[m.at[x]] == x && tab[x] == m.at[x], "the card's table and the map differ at the end");
    return wrong;
}
int main() {
    long long slots = 0, reads = 0, w = 0, found[5] = {}, kept = 0;
    for (unsigned seed = 1; seed <= 300; seed++) {
        const int nl = 2 + seed % 5, ne = 8 + seed % 9, n = nl * ne * 2, sl = n / 4 + (int)(seed % 7) * 2, fr = std::min(sl / 2, 2 + (int)(seed % 3) * ne);
        w += run(seed, nl, ne, sl, fr, 0, slots, reads, seed % 2);
        long long a = 0, b = 0;
        found[1] += run(seed, nl, ne, sl, fr, 1, a, b, false) > 0;
        bool f2 = false;
        for (int lead = 1; lead < 6 * nl * 3 && !f2; lead++) f2 = run(seed, nl, ne, sl, fr, 2, a, b, false, lead) > 0;
        found[2] += f2;
        bool f3 = run(seed, nl, ne, sl, fr, 3, a, b, false) > 0;
        for (int lead = 1; lead < 6 * (nl * 4 + 1) && !f3; lead++) f3 = run(seed, nl, ne, sl, fr, 3, a, b, false, lead) > 0;
        found[3] += f3;
        for (int i = 0; i < 8; i++) w += run(seed + 1000 * i, nl, ne, sl, fr, 0, a, b, false, -1, 1), found[4] += run(seed + 1000 * i, nl, ne, sl, fr, 0, a, b, false, -1, 2, &kept) > 0;
        if (seed % 10 == 0) for (int lead = 1; lead < 6 * nl * 3; lead += 3) w += run(seed, nl, ne, sl, fr, 0, slots, reads, false, lead);   // the same schedules with the right order
    }
    chk(w == 0, "a launch read a half that was not complete at the table's place");
    chk(slots * 5 > reads * 2, "fewer than 40 of 100 reads came from a slot: the copies are not used");
    chk(found[1] > 0, "planted fault 1 (slots written again before the layer's last launch) was NOT found");
    chk(found[2] > 0, "planted fault 2 (the experts' stream never waits for the policy's) was NOT found");
    chk(found[3] > 0, "planted fault 3 (no wait at the chunk's end: a step behind it reads a slot that is written again) was NOT found");
    chk(found[4] > 0, "planted fault 4 (behind a chunk that broke off the host does not wait for the policy's stream) was NOT found");
    chk(kept > 0, "planted fault 5 (a chunk that broke off keeps slots) was NOT found");
    {   // a short chunk brings nothing
        XMap m; std::vector<int> o(64); std::iota(o.begin(), o.end(), 0);
        m.init(64, 16, 16, 2, o); for (int x = 15; x >= 8; x--) m.drop(x); m.take_changed();
        Stage st; st.init(&m, 2, 16, nullptr, 0);
        Sim d{&m, {}, {}};
        st.chunk(d, 604, STAGE_MIN, 0); st.before(d, 0, 1); st.after(d, 0, 1);
        chk(d.s.empty() && st.copied == 0, "a chunk below the least size brought halves");
    }
    printf("stage unit: %lld checks, %lld failed; %lld reads, %lld from slots, wrong %lld; planted faults found in %lld, %lld and %lld of 300 cases, behind chunks that broke off wrong reads in %lld of 2400 cases, slots kept %lld times\n", checks, bad, reads, slots, w, found[1], found[2], found[3], found[4], kept);
    return bad ? 1 : 0;
}
