// The exchange of routed experts (src/models/mistral5/moe_swap.h) without a card: stored routing (int32 [tokens][40 blocks][10 ids], the taps' .ids files; blocks without experts are all 0) is replayed
// through the policy, and a model of the card executes its operations in the order of one copy stream, with copies that land LATE (at a random moment up to the next step's begin).
// Checked at every layer of every step:
//   1. the map's own rules (XMap::broken; the whole map now and then, not at every layer: it is a scan of all places): every half has a complete place and the table points at one;
//   2. every place a job reads holds the bytes of its half at that moment (the table word the router saw, or the place number the host sent in front of the ready word);
//   3. no place is written while the layer's jobs read it, and every copy's source holds the half it is said to carry;
//   4. nothing is sent in front of a ready word unless the CARD saw a half in no slot (the layer's w1 job waits only then): the policy is told the card's view, as the placer tells it.
// Controls that must FAIL: a victim taken out of the step's own experts, and a w1 number sent without its copy.
// mistral5_swap_unit FILE.ids ... ; exit 0: all cases pass and both controls fail
#include "../src/models/mistral5/moe_swap.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <numeric>
#include <random>
#include <string>
using namespace m5;
constexpr int NL = 28, NE = 512, K = 10;
struct Text { int T; std::vector<int> id; };   // [token][layer][K]
static bool load(const char* f, Text& x) {
    FILE* h = fopen(f, "rb"); if (!h) return false;
    fseek(h, 0, SEEK_END); const long n = ftell(h) / 4; fseek(h, 0, SEEK_SET);
    std::vector<int> a(n); if (fread(a.data(), 4, n, h) != (size_t)n) { fclose(h); return false; } fclose(h);
    int T = (int)(n / 400); std::vector<int> act;
    for (int b = 0; b < 40; b++) { long s = 0; for (int t = 0; t < T; t++) for (int k = 0; k < K; k++) s += a[(t * 40l + b) * K + k] > 0; if (s > 10) act.push_back(b); }
    if ((int)act.size() != NL) return false;
    x.T = T = std::min(T, getenv("SWAP_TOKENS") ? atoi(getenv("SWAP_TOKENS")) : 2400), x.id.resize((size_t)T * NL * K);   // (a unit test: the first tokens of a text)
    for (int t = 0; t < T; t++) for (int l = 0; l < NL; l++) for (int k = 0; k < K; k++) x.id[((size_t)t * NL + l) * K + k] = a[(t * 40l + act[l]) * K + k];
    return true;
}
// Made-up routing with the skew of recorded texts: a layer's experts by a popularity of 1 / (rank + 6) in an order of the text's own, and half of a token's ten are experts of the
// token before (so that the ten of a row repeat as they do in a text). No file from outside the tree is needed
static void make(Text& x, int T, unsigned seed) {
    std::mt19937 g(seed);
    x.T = T, x.id.resize((size_t)T * NL * K);
    std::vector<double> cum(NE); double c = 0;
    for (int r = 0; r < NE; r++) c += 1. / (r + 6), cum[r] = c;
    std::vector<int> perm(NE);
    for (int l = 0; l < NL; l++) {
        std::iota(perm.begin(), perm.end(), 0);
        for (int i = 0; i < NE; i++) if (g() % 4 == 0) std::swap(perm[i], perm[g() % NE]);   // the text's own order: the common one with a quarter of the experts moved
        for (int t = 0; t < T; t++) {
            int* d = &x.id[((size_t)t * NL + l) * K]; int n = 0;
            auto has = [&](int e) { for (int i = 0; i < n; i++) if (d[i] == e) return true; return false; };
            if (t) { const int* pr = d - NL * K; for (int k = 0; k < K && n < K / 2; k++) if (g() % 2) d[n++] = pr[k]; }
            while (n < K) { const double u = (g() >> 8) * (c / 16777216.); const int e = perm[std::lower_bound(cum.begin(), cum.end(), u) - cum.begin()]; if (!has(e)) d[n++] = e; }
        }
    }
}
struct Res { long fails = 0, events = 0, reads = 0, late = 0, tok = 0, take_q3 = 0, lent = 0, free_end = 0; std::string first; XSwap sw; };   // take_q3: experts taken when three quarters of the steps were done
// control: 0 none, 1 the victim is the expert used last (of this step), 2 the copy of a taken w1 left out
// copies >= 0: so many slots keep a home (a host that pins a part of the homes), every taken half keeps its home; lend_at >= 0: at that step 960 slots are lent (XSwap::lend) and stay
// free, and the exchange takes free slots without a victim (cfg.fill); one_list: the control of the review's M1
static Res run(const std::vector<Text>& tx, const std::vector<int>& order, int slots, bool keep, int rows, unsigned seed, int control, bool nums = true, bool lane = false, int copies = -1, long lend_at = -1, bool one_list = false) {
    Res r; XMap m; const int n = NL * NE * 2;
    if (!m.init(n, slots, copies >= 0 ? copies : keep ? slots : 960, copies >= 0 || keep ? 0 : 128, order)) { r.fails = 1, r.first = "the map does not fit"; return r; }
    long total = 0; for (const Text& x : tx) total += x.T / rows;
    XSwapCfg cfg; cfg.keep_homes = keep, cfg.nums = nums, cfg.test_wrong_victim = control == 1, cfg.test_tab_first = control == 4, cfg.test_one_half = control == 5, cfg.lane = lane, cfg.fill = lend_at >= 0, cfg.test_one_list = one_list;
    std::vector<XOp> ops, behind; std::deque<XOp> q;
    std::vector<int> content(m.places(), -1); std::vector<int> tab(n);
    for (int x = 0; x < n; x++) { if (m.slot[x] >= 0) content[m.slot[x]] = x; if (m.home[x] >= 0) content[m.home[x]] = x; }
    XSwap& sw = r.sw;
    sw.init(m, NL, NE, cfg, ops);
    for (int x = 0; x < n; x++) tab[x] = m.at[x];        // (the init's table words are in it)
    ops.clear();
    std::mt19937 g(seed);
    auto fail = [&](const char* what, long step, int layer) { if (!r.fails++) { char b[200]; snprintf(b, 200, "%s (step %ld, layer %d)", what, step, layer); r.first = b; } };
    std::vector<char> reading(m.places() + 4096, 0);
    auto land = [&](const XOp& o, long step, int layer, bool job) {
        if ((int)content.size() < m.places()) content.resize(m.places(), -1);
        if (o.k == XO_COPY) {
            if (content[o.a] != o.c) fail("a copy's source does not hold its half", step, layer);
            if (job && reading[o.b]) fail("a place is written while a launch reads it", step, layer);
            content[o.b] = content[o.a] == o.c ? o.c : -1;
        } else if (o.k == XO_TAB) tab[o.a] = o.b;
    };
    long step = 0;
    for (const Text& x : tx) for (int t = 0; t + rows <= x.T; t += rows, step++) {
        sw.step_begin(rows);
        while (!q.empty()) land(q.front(), step, -1, false), q.pop_front();     // the caller ties the streams at a step's begin
        if (step == total * 3 / 4) r.take_q3 = sw.n_take;
        if (step == lend_at) { std::vector<XOp> lo; r.lent = sw.lend(960, lo); for (const XOp& o : lo) land(o, step, -1, false); if ((int)m.free_slot.size() < 960) fail("lend did not free the slots asked for", step, -1); }
        if (step % 211 == 0) {                            // the list of experts that can leave is what the map says (review M1): every expert on the card with both halves in slots that keep a home, nobody else
            long in2 = 0, can = 0;
            for (int e = 0; e < NL * NE; e++) { const bool c2 = sw.on_card(e) && sw.can_leave(e); can += c2; if (c2 != (sw.lru2.count({sw.used[e], e}) != 0)) { fail("the list of experts that can leave differs from the map", step, -1); break; } }
            in2 = (long)sw.lru2.size();
            if (in2 != can) fail("the list of experts that can leave has entries the map does not have", step, -1);
        }
        for (int l = 0; l < NL; l++) {
            std::vector<int> ids((size_t)rows * K), p1((size_t)rows * K), p2((size_t)rows * K);
            for (int w = 0; w < rows; w++) for (int k = 0; k < K; k++) ids[w * K + k] = x.id[((size_t)(t + w) * NL + l) * K + k];
            for (int i = 0; i < rows * K; i++) p1[i] = tab[xhalf(l, ids[i], 0, NE)], p2[i] = tab[xhalf(l, ids[i], 1, NE)];   // the router's job translates by the card's table
            bool waits = false;                          // the card's own count: a half that its table has in no slot
            for (int i = 0; i < rows * K; i++) waits |= m.kind[p1[i]] != XK_SLOT || m.kind[p2[i]] != XK_SLOT;
            ops.clear(), behind.clear();
            sw.route(l, ids.data(), rows, ops, behind, waits);
            if (!waits && !ops.empty()) fail("operations in front of a ready word of a layer that does not wait", step, l);
            if (r.events % 997 == 0 || (control && !ops.empty() && r.events % 13 == 0)) if (const int b = m.broken()) { char s[64]; snprintf(s, 64, "the map breaks its rule %d", b); fail(s, step, l); }   // (the whole map: after every layer that changed it, and now and then)
            if (!ops.empty()) {
                while (!q.empty()) land(q.front(), step, l, false), q.pop_front();   // one stream: what waits in it lands first
                bool skipped = false;
                for (const XOp& o : ops) {
                    if (lane && o.k != XO_TAB && o.k != XO_READY) fail("the lane's form sends more than table words in front of a ready word", step, l);
                    if (control == 2 && o.k == XO_COPY && !skipped && sw.n_take > 20) { skipped = true; continue; }
                    if (o.k == XO_NUM) p1[o.a] = o.b; else land(o, step, l, false);
                }
                if (!nums && waits && !lane) for (int i = 0; i < rows * K; i++) p1[i] = tab[xhalf(l, ids[i], 0, NE)], p2[i] = tab[xhalf(l, ids[i], 1, NE)];   // the wait job translates again behind the ready word
            }
            for (int i = 0; i < rows * K; i++) {          // the layer's jobs read
                r.reads += 2;
                if (content[p1[i]] != xhalf(l, ids[i], 0, NE) || content[p2[i]] != xhalf(l, ids[i], 1, NE)) fail("a job reads a place that does not hold its half", step, l);
                reading[p1[i]] = reading[p2[i]] = 1;
            }
            for (const XOp& o : behind) q.push_back(o);
            for (int k = (int)(g() % (q.size() + 1)); k > 0; k--) land(q.front(), step, l, true), q.pop_front(), r.late++;   // some of the queue lands while the jobs run
            for (int i = 0; i < rows * K; i++) reading[p1[i]] = reading[p2[i]] = 0;
            r.events++;
        }
        r.tok += rows;
    }
    r.free_end = (long)m.free_slot.size();
    return r;
}
int main(int argc, char** argv) {
    std::vector<Text> tx;
    for (int i = 1; i < argc; i++) { Text x; if (!load(argv[i], x)) { fprintf(stderr, "%s: not a routing file\n", argv[i]); return 2; } tx.push_back(std::move(x)); }
    if (tx.empty()) {                                     // without arguments (ctest): made-up routing
        const int T = getenv("SWAP_TOKENS") ? atoi(getenv("SWAP_TOKENS")) : 1200;
        for (unsigned v = 0; v < 4; v++) { Text x; make(x, T, 100 + v); tx.push_back(std::move(x)); }
        printf("made-up routing: 4 texts of %d tokens\n", T);
    }
    // the loader's order: whole experts, the most routed of every layer first (here: counted on the given files)
    std::vector<long> cnt((size_t)NL * NE, 0);
    for (auto& x : tx) for (int t = 0; t < x.T; t++) for (int l = 0; l < NL; l++) for (int k = 0; k < K; k++) cnt[l * NE + x.id[((size_t)t * NL + l) * K + k]]++;
    std::vector<int> order;
    { std::vector<std::vector<int>> by(NL, std::vector<int>(NE));
      for (int l = 0; l < NL; l++) { std::iota(by[l].begin(), by[l].end(), 0); std::stable_sort(by[l].begin(), by[l].end(), [&](int a, int b) { return cnt[l * NE + a] > cnt[l * NE + b]; }); }
      for (int rank = 0; rank < NE; rank++) for (int l = 0; l < NL; l++) for (int h = 0; h < 2; h++) order.push_back(xhalf(l, by[l][rank], h, NE)); }
    long bad = 0; int cases = 0;
    printf("%-58s | events | reads | landed late | misses a token | taken | transit | direct | written back | no victim | result\n", "case");
    for (int slots : {8300, 2000}) for (int keep = 1; keep >= 0; keep--) for (int rows : {1, 4}) for (unsigned seed : {1u, 2u}) {
        if (slots == 2000 && seed == 2) continue;
        Res r = run(tx, order, slots, keep, rows, seed, 0);
        char name[100]; snprintf(name, 100, "%d slots, %s, %d rows a step, seed %u", slots, keep ? "every half keeps its home" : "960 slots with a home, 128 spare", rows, seed);
        printf("%-58s | %6ld | %ld | %ld | %.1f | %ld | %ld | %ld | %ld | %ld | %s\n", name, r.events, r.reads, r.late, (double)r.sw.n_miss / r.tok, (long)r.sw.n_take, (long)r.sw.n_transit, (long)r.sw.n_direct, (long)r.sw.n_back, (long)r.sw.n_novictim,
               r.fails ? ("FAILED " + std::to_string(r.fails) + ": " + r.first).c_str() : "ok");
        bad += r.fails != 0, cases++;
    }
    for (int rows : {1, 4, 8}) for (int keep = 1; keep >= 0; keep--) {   // the form of several rows: no numbers from the host, the card translates again behind the ready word
        Res r = run(tx, order, 8300, keep, rows, 5, 0, false);
        char name[100]; snprintf(name, 100, "8300 slots, %s, %d rows, translated again", keep ? "every half keeps its home" : "960 with a home", rows);
        printf("%-58s | %6ld | %ld | %ld | %.1f | %ld | %ld | %ld | %ld | %ld | %s\n", name, r.events, r.reads, r.late, (double)r.sw.n_miss / r.tok, (long)r.sw.n_take, (long)r.sw.n_transit, (long)r.sw.n_direct, (long)r.sw.n_back, (long)r.sw.n_novictim,
               r.fails ? ("FAILED " + std::to_string(r.fails) + ": " + r.first).c_str() : "ok");
        bad += r.fails != 0, cases++;
    }
    for (int rows : {1, 3, 8}) for (int slots : {8300, 2000}) {   // the processor lane's form: the card's jobs read what the router translated (homes for the lane's uses), nothing waits at w1
        Res r = run(tx, order, slots, true, rows, 7, 0, false, true);
        char name[100]; snprintf(name, 100, "%d slots, lane's form, %d rows a step", slots, rows);
        printf("%-58s | %6ld | %ld | %ld | %.1f | %ld | %ld | %ld | %ld | %ld | %s\n", name, r.events, r.reads, r.late, (double)r.sw.n_miss / r.tok, (long)r.sw.n_take, (long)r.sw.n_transit, (long)r.sw.n_direct, (long)r.sw.n_back, (long)r.sw.n_novictim,
               r.fails ? ("FAILED " + std::to_string(r.fails) + ": " + r.first).c_str() : "ok");
        bad += r.fails != 0, cases++;
    }
    // ---- review M1: only a part of the slots keep a home: the exchange must go on taking to the end; the control with the old search (one list of all experts) must stop
    int ctl = 0, ctls = 3;
    long good_last = 0;                                   // taken in the last quarter with 1,100 homes, one row: the control is held against it
    for (int cp : {3000, 1100}) for (int ln = 0; ln < 2; ln++) {
        Res r = run(tx, order, 8600, true, ln ? 3 : 1, 11, 0, !ln, ln != 0, cp);
        const long last = r.sw.n_take - r.take_q3;
        char name[100]; snprintf(name, 100, "8600 slots, %d of them keep a home, %s", cp, ln ? "lane's form, 3 rows" : "1 row");
        const bool ok = !r.fails && last > 0;
        printf("%-58s | taken in all %ld, in the last quarter of the steps %ld, no victim %ld | %s\n", name, (long)r.sw.n_take, last, (long)r.sw.n_novictim, r.fails ? ("FAILED " + std::to_string(r.fails) + ": " + r.first).c_str() : last > 0 ? "ok" : "FAILED: the exchange stopped");
        bad += !ok, cases++;
        if (cp == 1100 && !ln) good_last = last;
    }
    { Res r = run(tx, order, 8600, true, 1, 11, 0, true, false, 1100, -1, true);
      const long last = r.sw.n_take - r.take_q3;       // (it does not fall to nothing: now and then an expert that can leave is among the first of the list)
      const bool stops = last * 20 < good_last;
      printf("control M1 (victims searched in the one list of all experts, 1,100 slots keep a home): %s (taken in the last quarter %ld against %ld, in all %ld)\n", stops ? "the exchange all but stops, as it must" : "DOES NOT STOP", last, good_last, (long)r.sw.n_take);
      ctl += stops, ctls++; }
    // ---- slots lent between two steps (the prompts' staging) and taken again without a victim
    for (int ln = 0; ln < 2; ln++) {
        Res r = run(tx, order, 8300, true, ln ? 3 : 1, 12, 0, !ln, ln != 0, -1, 300);
        const bool ok = !r.fails && r.lent > 0 && r.free_end < 2 + 4;
        char name[100]; snprintf(name, 100, "8300 slots, 960 lent at step 300, %s", ln ? "lane's form, 3 rows" : "1 row");
        printf("%-58s | experts dropped for the loan %ld, free slots at the end %ld, taken %ld, no victim %ld | %s\n", name, r.lent, r.free_end, (long)r.sw.n_take, (long)r.sw.n_novictim, r.fails ? ("FAILED " + std::to_string(r.fails) + ": " + r.first).c_str() : ok ? "ok" : "FAILED: the lent slots were not taken again");
        bad += !ok, cases++;
    }
    { Res r = run(tx, order, 2000, true, 3, 3, 1, false, true);   // the lane's form with a victim out of the step's own experts
      printf("control 1 in the lane's form: %s\n", r.fails ? ("fails as it must, " + std::to_string(r.fails) + " times: " + r.first).c_str() : "DOES NOT FAIL");
      ctl += r.fails != 0; }
    for (int c : {5}) for (int ln = 0; ln < 2; ln++) {   // a control of the placer's stand-in, in this card model too. (A table word in front of its copy is found by the stand-in, where the word lands)
        Res r = run(tx, order, 2000, true, ln ? 3 : 1, 3, c, !ln, ln != 0);
        printf("control %d (%s, %s): %s\n", c, c == 4 ? "a table word in front of its copy" : "an expert with one half in place", ln ? "lane's form" : "exchange alone", r.fails ? ("fails as it must, " + std::to_string(r.fails) + " times: " + r.first).c_str() : "DOES NOT FAIL");
        ctl += r.fails != 0, ctls++;
    }
    for (int c : {1, 2}) {
        Res r = run(tx, order, 2000, true, 4, 3, c);
        printf("control %d (%s): %s\n", c, c == 1 ? "a victim out of the step's own experts" : "a taken w1's copy left out", r.fails ? ("fails as it must, " + std::to_string(r.fails) + " times: " + r.first).c_str() : "DOES NOT FAIL");
        ctl += r.fails != 0;
    }
    fflush(stdout);
    printf("swap: %d of %d cases ok, %d of %d controls fail as they must\n", cases - (int)bad, cases, ctl, ctls);
    return bad || ctl != ctls;
}
