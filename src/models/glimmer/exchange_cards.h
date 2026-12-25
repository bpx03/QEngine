// Which of the machine's cards the engine runs on, and in which place. Several cards are faster than one in everything measured, so all that
// can help are used, at most three; four with GLIMMER_CARDS=4 (`most`). Host code, no CUDA: tests/glimmer_cards_unit.cpp
#pragma once
#include <algorithm>
#include <array>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>
#include "attention_plan.h"
#include "config.h"

namespace gl {

constexpr int DRAFT_RINGS = 40;                               // rings of the drafter: layers x K/V heads
constexpr double FULL_CONTEXT = 1 << 20;                      // positions of the longest conversation

// Cards with a K/V head of the global layers when there are several: both of two, the first and the last one of more. The ones between compute only
inline bool holds_kv(int ng, int r) { return ng < 3 || r == 0 || r == ng - 1; }

constexpr double KEEP_LEAST = 6e8;                            // bytes of a card that stay free for other programs in any case
struct Gpu { int dev; bool ok; int arch, sms; double free, keep = KEEP_LEAST; bool code = true; };  // as asked for by number; ok: it exists and can be used; arch: 86 = Ampere; free bytes, those that stay free; code: this build has machine code for it

// GLIMMER_KEEP_GB belongs to the card the user named: its values stand in the order of `named` (--devices; the list of QE_RESERVE_GB goes the same way), whatever place the card
// gets below and whichever cards are left out. A card without a value, or with less: KEEP_LEAST
inline double keep_of(const std::vector<double>& list, const std::vector<int>& named, int dev) {
    const size_t at = std::find(named.begin(), named.end(), dev) - named.begin();
    return std::max(KEEP_LEAST, at < named.size() && at < list.size() ? list[at] : 0.);
}

// Blocks of a launch whose blocks take rows b, b + blocks, .. one after the other and wait in each row for the other cards: never more than the card holds at once. A block that waits for its place
// on the card has sent nothing, and another card may stand in front of just that row, in a block that must end before ours can start: with 2 blocks an SM, of which one fits, cards of 66 and 28 SMs
// stood from 198 rows on (issue #201). One block of 416 threads fits an SM with any number of registers
inline int waiting_blocks(int rows, int sms) { return std::min(rows, sms); }

// Bytes a card needs beside its global pages: weights, drafter (card 0 also logits and samples), buffers, the rings of all slots.
// whole: all weights, for prompt chunks of its own; else its rows of the matrices only
inline double card_need(int ng, int r, bool whole, int slots) {
    const bool kv = holds_kv(ng, r);
    const double rings = (double)slots * ((whole || kv ? kv_set.rings() : 0) + DRAFT_RINGS / ng) * PAGE_B;
    return (whole ? 13.0e9 : 13.0e9 / ng) + 0.9e9 + (whole ? 1.6e9 : 0.5e9) + (r ? 0. : 0.7e9) + rings;
}
constexpr double PAGES_LEAST = 0.55e9;                        // a card holds all weights only if pages for 256K positions fit beside them
inline bool fits_whole(int ng, int r, double free, int slots) { return free >= card_need(ng, r, true, slots) + (holds_kv(ng, r) ? PAGES_LEAST : 0.); }
// free bytes as card_need, fits_whole and positions count them: they know of KEEP_LEAST and of an embedding in host memory. embed: it lies on the card (GLIMMER_EMBED_VRAM)
inline double plan_free(double free, double keep, bool embed) { return free - (keep - KEEP_LEAST) - (embed ? 0.7e9 : 0.); }
// positions its pool holds; a card without a K/V head: any number, if the card can take part at all
inline double positions(int ng, int r, double free, int slots) {
    const double left = free - KEEP_LEAST - card_need(ng, r, ng == 1 || fits_whole(ng, r, free, slots), slots);
    if (!holds_kv(ng, r)) return left > 0 ? 1e18 : 0.;
    return std::max(0., left) / PAGE_B / (ng == 1 ? KV_HEADS : 1) * PAGE_POS;
}

struct Cards { std::vector<int> use; int alone = 0; std::vector<std::string> log; };   // alone: the card to run on if the start on several fails

inline std::string no_code(const Gpu& x) { return "this build has no code for it: run ./build.sh glimmer without ARCHS, or with " + std::to_string(x.arch) + " in it"; }

// asked: the cards in the order the user gave. Never empty: with nothing better the first one, whose start then says what is missing. embed(cards): do so many have the embedding? most: the most cards to use, up to four
inline Cards choose_cards(const std::vector<Gpu>& asked, int present, int slots, int most_cards, bool (*embed)(int) = nullptr);
inline Cards choose_cards(const std::vector<Gpu>& asked, int present, int slots, bool (*embed)(int) = nullptr) {
    return choose_cards(asked, present, slots, 3, embed);
}
inline Cards choose_cards(const std::vector<Gpu>& asked, int present, int slots, int most_cards, bool (*embed)(int)) {
    Cards c;
    auto say = [&](int dev, const std::string& why) { c.log.push_back("card " + std::to_string(dev) + " is not used: " + why); };
    auto gb = [](double b) { char s[32]; snprintf(s, sizeof s, "%.1f GB", b / 1e9); return std::string(s); };
    std::vector<Gpu> g;
    for (const Gpu& x : asked) {
        if (std::any_of(g.begin(), g.end(), [&](const Gpu& y) { return y.dev == x.dev; })) continue;
        if (x.dev < 0 || x.dev >= present) say(x.dev, "there are " + std::to_string(present) + " cards, numbered from 0");
        else if (!x.ok) say(x.dev, "it does not answer or has no free memory");
        else if (x.arch < 86) say(x.dev, "the engine needs an RTX 30 card or a newer one");
        else if (!x.code) say(x.dev, no_code(x));
        else g.push_back(x);
    }
    if (g.empty()) { c.use = {asked.empty() ? 0 : asked[0].dev}, c.alone = c.use[0]; return c; }
    auto room = [&](const Gpu& x, int ng) { return plan_free(x.free, x.keep, embed && embed(ng)); };
    auto alone = [&](const Gpu& x) { return std::min(positions(1, 0, room(x, 1), slots), FULL_CONTEXT); };
    auto best = [&] { return *std::max_element(g.begin(), g.end(), [&](const Gpu& a, const Gpu& b) { return alone(a) < alone(b); }); };   // the first of equals
    // every card gets the same part of a step, so a much slower one would make all wait
    if (const Gpu b = best(); alone(b) >= 4096) std::erase_if(g, [&](const Gpu& x) {
        const bool slow = x.sms < 0.6 * b.sms;
        if (slow) say(x.dev, "much slower than card " + std::to_string(b.dev));
        return slow;
    });
    c.alone = best().dev;
    const double least = std::max(4096., alone(best()));     // more cards must not shorten the longest conversation
    most_cards = std::clamp(most_cards, 1, NG_MAX);
    for (int ng = std::min(most_cards, (int)g.size()); ng > 1; ng--) {
        // the ones with more free memory (in steps of 2 GB), in the order given; of three the one with the least in the middle, if it is clearly less
        std::vector<int> i(g.size());
        for (size_t k = 0; k < i.size(); k++) i[k] = (int)k;
        std::stable_sort(i.begin(), i.end(), [&](int a, int b) { return (int)(g[a].free / 2e9) > (int)(g[b].free / 2e9); });
        i.resize(ng), std::sort(i.begin(), i.end());
        if (ng == 3) for (int k : {0, 2}) if (g[i[k]].free < std::min(g[i[1]].free, g[i[2 - k]].free) - 2e9) { std::swap(i[k], i[1]); break; }
        if (ng == 4) for (int k : {0, 3}) {                  // of four the two with the least
            const int m = g[i[1]].free > g[i[2]].free ? 1 : 2;
            if (g[i[k]].free < g[i[m]].free - 2e9) std::swap(i[k], i[m]);
        }
        double most = 1e18;
        for (int r = 0; r < ng; r++) most = std::min(most, positions(ng, r, room(g[i[r]], ng), slots));
        if (std::min(most, FULL_CONTEXT) < least) continue;
        for (int k : i) c.use.push_back(g[k].dev);
        break;
    }
    if (c.use.empty()) c.use = {c.alone};
    for (const Gpu& x : g) if (std::find(c.use.begin(), c.use.end(), x.dev) == c.use.end())
        say(x.dev, (int)c.use.size() == most_cards ? most_cards == 3 ? std::string("the engine runs on at most three (four: GLIMMER_CARDS=4)") : "the engine runs on at most " + std::to_string(most_cards) : "with its " + gb(x.free) + " of free memory the others would hold less than card " + std::to_string(c.alone) + " alone");
    return c;
}

// make(cards); should the start on several fail (another program took the memory meanwhile), once more on one of them
// A start that failed for want of memory (the text of CUDA's error, or a check of a common header, which does not say): worth another try with less. A missing or wrong tensor is not
inline bool short_of_memory(const std::string& why) { return why.find("out of memory") != std::string::npos || why.find("a check of a common header failed") != std::string::npos; }

template <class Make, class Log> auto start_on(Cards& c, Make make, Log log) {
    try { return make(c.use); } catch (const std::exception& x) {
        if (c.use.size() < 2) throw;
        log("the start on " + std::to_string(c.use.size()) + " cards failed (" + x.what() + "): once more on card " + std::to_string(c.alone) + " alone");
    }
    c.use = {c.alone};
    return make(c.use);
}

// The rate of the links from samples that another program may disturb for a while: sample(i) takes the i-th one. Five at a time, until five lie within a tenth of the fastest sample so far, up to
// four times. What counts is the highest middle value of a five: a disturbance only slows, and it may begin in the middle of a five and stay, so five that agree can all be slow. Not the fastest
// sample: in that one the cards may not have sent at the same time; the middle one of five stands two of those. Slow from the first sample on for five and more: nothing here can tell
struct LinkRate { double rate = 0., low = 0., high = 0.; int samples = 0; bool quiet = false; };   // low, high: of all samples
template <class Sample> LinkRate link_rate(Sample sample) {
    LinkRate r;
    while (r.samples < 20 && !r.quiet) {
        double five[5];
        for (double& x : five) x = sample(r.samples++);
        std::sort(five, five + 5);
        r.rate = std::max(r.rate, five[2]), r.high = std::max(r.high, five[4]), r.low = r.samples == 5 ? five[0] : std::min(r.low, five[0]);
        r.quiet = 1.1 * five[0] >= r.high;
    }
    return r;
}

// Which card passes the words of card r on to the third one ([r]); -1: r stores into both others itself. On some boards (EPYC, each card behind a root complex of its own) a card whose stores are on
// their way to two others over PCIe at the same time gets 2 GB/s, to one of them 26. Such a card stores into the next one only, which passes the words on as it takes them. If more than one card is
// so, all do that: a ring, in which every card still stores into one. both, one: bytes a tick of each card into the two others at once and into the next one
using Routes = std::array<int, NG_MAX>;
constexpr double SLOW_BOTH = 0.4;                             // of the rate into one card. Two cards behind one way give about 1, one over NVLink and one over PCIe 0.5; a slow card 0.07
inline int third_card(int a, int b) { return 3 - a - b; }
inline bool slow_both(double both, double one) { return both < SLOW_BOTH * one; }
inline Routes choose_routes(int ng, const double* both, const double* one, bool ring = false) {
    Routes via;
    via.fill(-1);
    if (ng != 3) return via;
    int slow = 0;
    for (int r = 0; r < ng; r++) slow += ring || slow_both(both[r], one[r]);
    for (int r = 0; r < ng; r++) if (slow > 1 || (slow && slow_both(both[r], one[r]))) via[r] = (r + 1) % ng;
    return via;
}

}  // namespace gl
