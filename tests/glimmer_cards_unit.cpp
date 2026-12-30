// Which cards the Glimmer engine takes on machines with 0 to 8 of them (src/models/glimmer/exchange_cards.h), and the threads of exchange_team.h whose card
// is missing. The machines are made up. Which samples count when the rate of the links is measured beside another program, and which card passes on whose words. And whether launches that wait for other cards
// end on cards of any size. No GPU:
//   g++ -std=c++20 -O1 -pthread -o /tmp/gc tests/glimmer_cards_unit.cpp && /tmp/gc
#include <cmath>
#include <stdexcept>
#include "../src/models/glimmer/exchange_cards.h"
#include "../src/models/glimmer/exchange_team.h"

using namespace gl;
using V = std::vector<int>;
static int failed = 0;
static void res(const std::string& what, bool ok, const std::string& more = "") { printf("%-104s %s%s\n", what.c_str(), ok ? "OK" : "FAILED", ok ? "" : ("  " + more).c_str()), failed += !ok; }
static std::string str(const V& v) { std::string s; for (int x : v) s += (s.empty() ? "" : ",") + std::to_string(x); return s; }

struct Machine { std::vector<double> free; std::vector<int> sms, arch; };   // GB; 82 SMs and arch 86 where nothing is said
static Cards on(const Machine& m, const V& asked, int most = 3) {
    std::vector<Gpu> g;
    for (int d : asked) {
        const bool here = d >= 0 && d < (int)m.free.size();
        g.push_back({d, here && m.free[d] > 0, here && d < (int)m.arch.size() ? m.arch[d] : 86, here && d < (int)m.sms.size() ? m.sms[d] : 82, here ? m.free[d] * 1e9 : 0.});
    }
    return choose_cards(g, (int)m.free.size(), 16, most);
}
static void want(const char* what, const Machine& m, const V& asked, const V& use, size_t lines, int most = 3) {
    const Cards c = on(m, asked, most);
    std::string log;
    for (const auto& l : c.log) log += " | " + l;
    res(std::string(what) + ": " + str(use), c.use == use && c.log.size() == lines, "got " + str(c.use) + log);
}

int main() {
    const double F = 24.9, D = 23.8;                         // free on an empty RTX 3090, on one that shows a desktop
    want("one card", {{F}}, {0}, {0}, 0);
    want("two cards", {{F, F}}, {0, 1}, {0, 1}, 0);
    want("three cards, a desktop on card 1", {{F, D, F}}, {0, 1, 2}, {0, 1, 2}, 0);
    want("three cards, the third one named only", {{F, D, F}}, {2}, {2}, 0);
    want("four cards", {{F, F, F, F}}, {0, 1, 2, 3}, {0, 1, 2}, 1);
    want("eight cards, card 0 in use by another program", {{3., F, F, F, F, F, F, F}}, {0, 1, 2, 3, 4, 5, 6, 7}, {1, 2, 3}, 5);
    want("one card, app.py's list 0,1,2", {{F}}, {0, 1, 2}, {0}, 2);
    want("two cards, app.py's list 0,1,2", {{F, F}}, {0, 1, 2}, {0, 1}, 1);
    {   // built with ARCHS=120 on a computer with an RTX 3090 beside an RTX 5080
        const Cards c = choose_cards({{0, true, 86, 82, F * 1e9, KEEP_LEAST, false}, {1, true, 120, 84, F * 1e9}}, 2, 16);
        res("a card this build has no code for is left out, with the build that has it", c.use == V{1} && c.log.size() == 1 && c.log[0].find("with 86 in it") != std::string::npos, c.log.empty() ? "" : c.log[0]);
    }
    want("a card named twice", {{F, F}}, {0, 0, 1}, {0, 1}, 0);
    want("a number below 0", {{F, F}}, {-1, 1}, {1}, 1);
    want("no card at all: the start itself says so", {{}}, {0, 1, 2}, {0}, 3);
    want("a card that does not answer", {{F, 0., F}}, {0, 1, 2}, {0, 2}, 1);
    want("three cards, 9 GB free on the desktop card: it takes part with its rows", {{F, 9., F}}, {0, 1, 2}, {0, 1, 2}, 0);
    want("three cards, 9 GB free on card 0: it goes to the middle", {{9., F, F}}, {0, 1, 2}, {1, 0, 2}, 0);
    want("three cards, 9 GB free on card 2: it goes to the middle", {{F, F, 9.}}, {0, 1, 2}, {0, 2, 1}, 0);
    want("three cards, 4 GB free on the desktop card: without it", {{F, 4., F}}, {0, 1, 2}, {0, 2}, 1);
    want("two cards, 4 GB free on the second one", {{F, 4.}}, {0, 1}, {0}, 1);
    want("two cards, 4 GB free on the first one", {{4., F}}, {0, 1}, {1}, 1);
    want("two cards, 14 GB free on the second one: takes part, a full context still fits", {{F, 14.}}, {0, 1}, {0, 1}, 0);
    want("three cards with 12 GB each: together, none could alone", {{11.6, 11.6, 11.6}}, {0, 1, 2}, {0, 1, 2}, 0);
    want("a small card beside a large one (28 of 82 SMs)", {{F, 11.6}, {82, 28}}, {0, 1}, {0}, 1);
    want("a card of an older generation", {{F, F}, {}, {86, 75}}, {0, 1}, {0}, 1);
    want("three cards, all nearly full: one, whose start says what is missing", {{2., 2., 2.}}, {0, 1, 2}, {0}, 2);
    want("four cards, GLIMMER_CARDS=4", {{F, F, F, F}}, {0, 1, 2, 3}, {0, 1, 2, 3}, 0, 4);
    want("GLIMMER_CARDS=4 with three cards", {{F, F, F}}, {0, 1, 2}, {0, 1, 2}, 0, 4);
    want("five cards, GLIMMER_CARDS=4", {{F, F, F, F, F}}, {0, 1, 2, 3, 4}, {0, 1, 2, 3}, 1, 4);
    want("four cards, 15 GB free on the first and the last one: they go to the middle", {{15., F, F, 15.}}, {0, 1, 2, 3}, {2, 3, 0, 1}, 0, 4);
    {   // who has the K/V heads
        bool ok = true;
        for (int ng = 2; ng <= NG_MAX; ng++) { int n = 0; for (int r = 0; r < ng; r++) n += holds_kv(ng, r); ok &= n == 2 && holds_kv(ng, 0) && holds_kv(ng, ng - 1); }
        res("two cards of any number hold the K/V heads: the first and the last one", ok);
    }
    {   // no choice may shorten the longest conversation, and all of them name cards that exist, once
        int bad = 0;
        unsigned x = 1;
        auto rnd = [&](int n) { x = x * 1664525u + 1013904223u; return (int)((x >> 8) % (unsigned)n); };
        for (int t = 0; t < 20000; t++) {
            Machine m;
            V asked;
            for (int i = 0, n = 1 + rnd(5); i < n; i++) m.free.push_back(rnd(5) ? rnd(250) / 10. : 0.), m.sms.push_back(rnd(4) ? 82 : 28 + rnd(100)), m.arch.push_back(rnd(9) ? 86 : 75);
            for (int i = 0, n = 1 + rnd(6); i < n; i++) asked.push_back(rnd(8) - 1);
            const int most = 3 + rnd(2);
            const Cards c = on(m, asked, most);
            const int ng = (int)c.use.size();
            double one = 0, all = 1e18;
            bool any = false;
            for (int d : asked) if (d >= 0 && d < (int)m.free.size() && m.free[d] > 0 && m.arch[d] >= 86) any = true, one = std::max(one, positions(1, 0, m.free[d] * 1e9, 16));
            bool ok = ng >= 1 && ng <= most;
            for (int r = 0; r < ng && any; r++) {
                ok &= c.use[r] >= 0 && c.use[r] < (int)m.free.size() && m.free[c.use[r]] > 0 && std::count(c.use.begin(), c.use.end(), c.use[r]) == 1 && std::count(asked.begin(), asked.end(), c.use[r]);
                all = std::min(all, positions(ng, r, m.free[c.use[r]] * 1e9, 16));
            }
            if (any) ok &= std::min(all, FULL_CONTEXT) >= std::min(one, FULL_CONTEXT);
            bad += !ok;
        }
        res("20,000 random machines: cards that exist, each once, no more than allowed, no shorter context than on the best one", !bad, std::to_string(bad) + " wrong");
    }
    {   // GLIMMER_KEEP_GB: the value belongs to the card that was named in its place, wherever that card stands now
        const std::vector<double> list{1.5e9, 0.7e9, 0.8e9};
        auto keeps = [&](const Machine& m, const V& asked) { std::vector<double> k; for (int d : on(m, asked).use) k.push_back(keep_of(list, asked, d)); return k; };
        using D3 = std::vector<double>;
        res("GLIMMER_KEEP_GB: three equal cards, each its own value", keeps({{F, F, F}}, {0, 1, 2}) == D3{1.5e9, 0.7e9, 0.8e9});
        res("a 16 GB display card 0 goes to the middle (1,0,2) and keeps its 1.5 GB", keeps({{15., F, F}}, {0, 1, 2}) == D3{0.7e9, 1.5e9, 0.8e9});
        res("a slow display card 0 is left out (1,2): its value goes with it", keeps({{11.6, F, F}, {28, 82, 82}}, {0, 1, 2}) == D3{0.7e9, 0.8e9});
        res("the order is that of --devices: with 2,0 the first value is card 2's", keeps({{F, F, F}}, {2, 0}) == D3{1.5e9, 0.7e9});
        res("the start on one card alone: that card's value", keep_of(list, {0, 1, 2}, on({{11.6, F, F}, {28, 82, 82}}, {0, 1, 2}).alone) == 0.7e9);
        res("no list, a short list, a value below 0.6: 0.6", keep_of({}, {0}, 0) == KEEP_LEAST && keep_of({1.5e9}, {0, 1}, 1) == KEEP_LEAST && keep_of({0.1e9}, {0}, 0) == KEEP_LEAST && keep_of(list, {0}, 7) == KEEP_LEAST);
    }
    {   // all weights on a card: only if its pool still has room beside the memory that stays free and the embedding
        res("a reserve of 0.6 GB and the embedding in host memory change no sum", plan_free(18.8e9, KEEP_LEAST, false) == 18.8e9);
        const double raw = 18.8e9, kept = plan_free(raw, 1.5e9, false), with = plan_free(raw, KEEP_LEAST, true);
        res("18.8 GB free on card 0 of three: all weights fit, not beside 1.5 GB kept free", fits_whole(3, 0, raw, 16) && !fits_whole(3, 0, kept, 16) && positions(3, 0, kept, 16) > FULL_CONTEXT);
        res("nor beside the embedding on the card", !fits_whole(3, 0, with, 16) && positions(3, 0, with, 16) > FULL_CONTEXT);
        std::vector<Gpu> g{{0, true, 86, 82, 19.2e9, 1.5e9}, {1, true, 86, 82, 20.3e9}, {2, true, 86, 82, 20.3e9}};
        const Cards c = choose_cards(g, 3, 16);
        double least = 1e18;
        for (int r = 0; r < (int)c.use.size(); r++) least = std::min(least, positions((int)c.use.size(), r, plan_free(g[c.use[r]].free, g[c.use[r]].keep, false), 16));
        res("three cards, 19.2 GB free on the display card: it takes part, a full context fits", c.use == V{0, 1, 2} && least > FULL_CONTEXT, str(c.use));
        const std::vector<Gpu> one{{0, true, 86, 82, 23e9}, {1, true, 86, 82, 14e9}};
        res("the embedding counts for the number of cards that has it", choose_cards(one, 2, 16, [](int n) { return n == 2; }).use.size() == 2 && choose_cards(one, 2, 16).use.size() == 2);
    }
    {   // the start on several fails
        Cards c = on({{F, D, F}}, {0, 1, 2});
        V tried;
        int lines = 0;
        const int got = start_on(c, [&](const V& v) { tried.push_back((int)v.size()); if (v.size() > 1) throw std::runtime_error("out of memory"); return v[0]; }, [&](const std::string&) { lines++; });
        res("a start that fails on three cards is tried once more on one", tried == V{3, 1} && got == c.alone && c.use == V{c.alone} && lines == 1);
        bool thrown = false;
        try { start_on(c, [&](const V&) -> int { throw std::runtime_error("no"); }, [&](const std::string&) { lines++; }); } catch (const std::runtime_error&) { thrown = true; }
        res("a start that fails on one card fails", thrown && lines == 1);
        res("only a start without enough memory is tried with less: not one with a missing or wrong tensor", short_of_memory("engine.cu:42 out of memory") && !short_of_memory("model.layers.3.mlp.up_proj: unexpected shape") && !short_of_memory("config.json: missing"));
    }
    {   // a thread whose card is missing: an error in every round, not the end of the process, and never work on a wrong card
        Team t;
        std::atomic<int> done{0};
        t.start(3, [](int r) { if (r == 2) throw std::runtime_error("no such card"); });
        int errors = 0;
        for (int i = 0; i < 3; i++) try { t.run([&](int) { done++; }); } catch (const std::runtime_error&) { errors++; }
        res("a thread without its card: each of 3 rounds reports it, the other two cards work", errors == 3 && done == 6);
    }
    {   // the links give 12 bytes a tick; another program slows them down from sample `from` on, for `many` samples; every sample is off by up to 1.5 %
        auto rate = [](double slow, int from, int many, unsigned seed) {
            return link_rate([=](int i) { const double noise = 0.985 + 0.03 * ((seed * 7919u + i * 104729u) % 1000) / 999.; return (i >= from && i < from + many ? 12. / slow : 12.) * noise; });
        };
        auto right = [](const LinkRate& r) { return std::abs(r.rate - 12.) < 1.; };
        int good = 0, all = 0, must = 0, must_all = 0, told = 0;
        for (double slow : {1.5, 2., 3.}) for (int from = 0; from < 5; from++) for (int many : {1, 2, 3, 5, 10, 20}) {
            const LinkRate r = rate(slow, from, many, all);
            const bool lost = (from == 0 && many >= 5) || ((from == 1 || from == 2) && many == 20);   // the first five are all slow, or at most two samples of all 20 are not
            all++, good += right(r), must_all += !lost, must += !lost && right(r), told += right(r) || !r.quiet;
        }
        printf("  (the right rate in %d of %d cases; the right rate or a warning in %d)\n", good, all, told);
        res("another program beside the links: the right rate in every case in which the samples can show it", must == must_all && must_all == 75, std::to_string(must) + " of " + std::to_string(must_all));
        bool ok = true;
        for (int from : {3, 4}) for (int many : {10, 20}) ok &= right(rate(2., from, many, 1));
        res("it begins at the 4th or 5th sample and stays: the first five count, not the next five, which agree and are slow", ok);
        const LinkRate calm = rate(1., 0, 0, 1), begin = rate(2., 1, 9, 1), stays = rate(2., 4, 20, 1);
        res("quiet links: five samples and no warning", right(calm) && calm.samples == 5 && calm.quiet);
        res("five that agree but are slower than a sample before them do not end the measurement", right(begin) && begin.samples == 15);
        res("a program that stays: all 20 samples and a warning", stays.samples == 20 && !stays.quiet);
        const LinkRate fast = link_rate([](int i) { return i % 5 < 2 ? 18. : 12.; });   // two of every five: the cards did not send at the same time
        res("two samples of every five that are too fast do not count", fast.rate == 12.);
    }
    {   // launches whose blocks take rows b, b + blocks, .. and wait in each row for the other cards (issue #201). fit: blocks of the kernel on the card at once, started by their number
        struct Side { int blocks, fit; };
        auto ends = [](int rows, const std::vector<Side>& cards) {
            const int n = (int)cards.size();
            std::vector<std::vector<int>> at(n);             // [card][block]: the row it stands in; -1: not started, rows and more: done
            std::vector<V> seen(n, V(rows, 0));
            V next(n, 0), live(n, 0);
            for (int c = 0; c < n; c++) at[c].assign(cards[c].blocks, -1);
            for (bool moved = true; moved;) {
                moved = false;
                for (int c = 0; c < n; c++) while (live[c] < cards[c].fit && next[c] < cards[c].blocks) at[c][next[c]] = next[c], seen[c][next[c]] = 1, next[c]++, live[c]++, moved = true;
                for (int c = 0; c < n; c++) for (int& r : at[c]) {
                    if (r < 0 || r >= rows) continue;
                    bool all = true;
                    for (int o = 0; o < n; o++) all &= seen[o][r] == 1;
                    if (!all) continue;
                    r += cards[c].blocks, moved = true;
                    if (r < rows) seen[c][r] = 1; else live[c]--;
                }
            }
            for (int c = 0; c < n; c++) if (live[c] || next[c] < cards[c].blocks) return false;
            return true;
        };
        const V sms{28, 34, 36, 46, 48, 56, 60, 66, 68, 70, 76, 80, 82, 84, 128, 170};
        auto two = [&](int rows, const V& c) { std::vector<Side> s; for (int x : c) s.push_back({std::min(rows, 2 * x), x}); return ends(rows, s); };       // before: two blocks an SM, one fits
        auto now = [&](int rows, const V& c) { std::vector<Side> s; for (int x : c) s.push_back({waiting_blocks(rows, x), x}); return ends(rows, s); };
        res("control: two blocks an SM of which one fits, 66 and 28 SMs: 192 rows end, 224 stand (as reported)", two(192, {66, 28}) && !two(224, {66, 28}));
        res("control: the same on equal cards ends", two(256, {82, 82}) && two(256, {82, 82, 82}));
        int stood = 0, n = 0;
        for (size_t a = 0; a < sms.size(); a++) for (size_t b = a; b < sms.size(); b++) for (int rows = 1; rows <= 256; rows++) n++, stood += !now(rows, {sms[a], sms[b]});
        res("two cards of any size, 1 to 256 rows: every launch ends", !stood, std::to_string(stood) + " of " + std::to_string(n) + " stand");
        stood = n = 0;
        for (int a : sms) for (int b : sms) for (int c : sms) for (int rows : {29, 57, 113, 129, 170, 199, 225, 256}) n++, stood += !now(rows, {a, b, c});
        res("three cards of any size and order: every launch ends", !stood, std::to_string(stood) + " of " + std::to_string(n) + " stand");
    }
    {   // the words of three cards: into both others, or into one that passes them on
        auto routes = [](const std::array<double, 3>& both, const std::array<double, 3>& one, bool ring = false) { return choose_routes(3, both.data(), one.data(), ring); };
        const std::array<double, 3> one{26., 26., 26.};
        res("links that share their way, or are apart: every card stores into both others", routes({26., 26., 26.}, one) == Routes{-1, -1, -1, -1} && routes({52., 52., 52.}, one) == Routes{-1, -1, -1, -1});
        res("half the rate into two cards is not slow yet", routes({13., 13., 13.}, one) == Routes{-1, -1, -1, -1});
        res("one slow card, in every place: the next one passes its words on, the others store into both", routes({2., 26., 26.}, one) == Routes{1, -1, -1, -1} && routes({26., 2., 26.}, one) == Routes{-1, 2, -1, -1} && routes({26., 26., 2.}, one) == Routes{-1, -1, 0, -1});
        res("two or three slow cards: a ring", routes({2., 2., 26.}, one) == Routes{1, 2, 0, -1} && routes({2., 26., 2.}, one) == Routes{1, 2, 0, -1} && routes({2., 2., 2.}, one) == Routes{1, 2, 0, -1});
        res("the ring asked for, links as they may be", routes({52., 52., 52.}, one, true) == Routes{1, 2, 0, -1});
        const double slow[3] = {2., 2., 2.};
        res("one or two cards: nothing to pass on", choose_routes(1, slow, one.data(), true) == Routes{-1, -1, -1, -1} && choose_routes(2, slow, one.data(), true) == Routes{-1, -1, -1, -1});
        int bad = 0;
        for (int m = 0; m < 8; m++) {                        // every set of slow cards: each word reaches both others once, and no slow card stores into two
            std::array<double, 3> both;
            for (int r = 0; r < 3; r++) both[r] = m >> r & 1 ? 2. : 26.;
            const Routes via = routes(both, one);
            int got[3][3] = {}, into[3][3] = {};             // [card][whose words], [from][to]
            for (int r = 0; r < 3; r++) for (int g = 0; g < 3; g++) if (g != r && (via[r] < 0 || via[r] == g)) {
                got[g][r]++, into[r][g]++;
                if (via[r] == g) got[third_card(r, g)][r]++, into[g][third_card(r, g)]++;
            }
            for (int r = 0; r < 3; r++) {
                for (int g = 0; g < 3; g++) bad += got[r][g] != (r != g);
                bad += (m >> r & 1) && (into[r][0] > 0) + (into[r][1] > 0) + (into[r][2] > 0) != 1;
            }
        }
        res("every set of slow cards: each word arrives once at both others, and a slow card stores into one", !bad, std::to_string(bad) + " wrong");
    }
    printf(failed ? "%d cases FAILED\n" : "all passed\n", failed);
    return failed != 0;
}
