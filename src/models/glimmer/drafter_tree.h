// The drafts of a step as a tree, grown best first from the drafter's table (engine.h, Choices): a place's candidates have a score behind every
// candidate of the place before, so any path has a probability. Host code, no CUDA. Nothing here reaches the text: drafts only decide how many
// tokens a step yields.
//
// A sampled token is the largest score + noise (sample_rule.h), and the noise is known before the token: the drafts are chosen with it too.
// How far the drafter's scores can be trusted was fitted on replies of the engine (tools/glimmer/draft_replay.py).
//
// Copies: the tokens behind an earlier occurrence of the text's end (src/common/lookup_host.h). The drafter sees them itself: where it doubts a copied token,
// that token is nearly never right. So they only go on behind its last place, on the path that has been the copy so far. A table without places
// (Choices::places 0): the copy alone.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "engine.h"

namespace gl {

struct DraftNode { int parent, depth, cand, tok; float p; };  // parent: a node, -1: the last token; p: probability that the text takes this path

class DraftTree {
public:
    // temp 0: greedy, else the noise of `seed`; pos: of the last token. At most `depth` drafts behind each other and `branches` chains. copy [copied]: the
    // tokens that would follow; it must stay where it is
    DraftTree(const Choices& c, float temp, uint64_t seed, int pos, int depth, int branches, const int* copy = nullptr, int copied = 0)
        : c_(&c), copy_(copy), temp_(temp), seed_(seed), pos_(pos), depth_(depth), copied_(copied), left_(branches) { open(-1), tidy(); }
    float next() const { return best_ < 0 ? 0.f : kids_[best_].next(); }   // of the best node that is not taken, 0: none is left
    void take() {
        Kids& k = kids_[best_];
        const int i = k.order[k.taken++], n = (int)nodes.size();
        left_ -= k.taken > 1 || !n;                           // not the first one behind its parent: a branch
        const int tok = k.depth < c_->places ? c_->id[k.depth][i] : copy_[k.depth];
        same_.push_back((k.node < 0 || same_[k.node]) && k.depth < copied_ && copy_[k.depth] == tok);
        nodes.push_back({k.node, k.depth, i, tok, k.p * k.q[i]});
        open(n), tidy();
    }
    std::vector<DraftNode> nodes;                            // in the order they were taken
    // as rows of a run (engine.h): row 0 is the last token, chains follow each other, the most probable one first. deepest: positions of the run
    void rows(int last, std::vector<int>& tok, std::vector<int>& parent, int& deepest) const {
        tok = {last}, parent = {-1}, deepest = 1;
        std::vector<int> row(nodes.size()), first(nodes.size() + 1, -1), start;   // first[node + 1]: its first child; start: nodes that begin a chain
        for (int i = 0; i < (int)nodes.size(); i++) { int& f = first[nodes[i].parent + 1]; if (f < 0) f = i; else start.push_back(i); }
        auto chain = [&](int i) {
            for (; i >= 0; i = first[i + 1]) row[i] = (int)tok.size(), parent.push_back(nodes[i].parent < 0 ? 0 : row[nodes[i].parent]), tok.push_back(nodes[i].tok), deepest = std::max(deepest, nodes[i].depth + 2);
        };
        chain(first[0]);
        for (int i : start) chain(i);                         // in the order taken: a chain's parent has its row already
    }
private:
    struct Kids {                                            // the candidates behind a node, by probability
        int node, depth, taken;
        float p, q[CANDS];
        int order[CANDS];
        float next() const { return taken < CANDS ? p * q[order[taken]] : 0.f; }
    };
    void open(int node) {
        Kids k;
        k.node = node, k.depth = node < 0 ? 0 : nodes[node].depth + 1, k.taken = 0, k.p = node < 0 ? 1.f : nodes[node].p;
        if (k.depth >= depth_) return;
        if (k.depth >= c_->places) {
            if ((node >= 0 && !same_[node]) || k.depth >= copied_) return;
            for (int i = 0; i < CANDS; i++) k.order[i] = i, k.q[i] = i ? 0.f : 0.985f;
            kids_.push_back(k);
            return;
        }
        const float* s = node < 0 ? c_->first : c_->next[k.depth - 1][nodes[node].cand];
        float m = -1e38f, sum = 0.f;
        for (int i = 0; i < CANDS; i++) k.q[i] = temp_ > 0.f ? 0.6f * s[i] + 0.5f * temp_ * noise(k.depth, i) : 0.7f * s[i], m = std::max(m, k.q[i]), k.order[i] = i;
        for (float& x : k.q) x = std::exp(x - m), sum += x;
        for (float& x : k.q) x = std::min(0.98f, x / sum);
        std::sort(k.order, k.order + CANDS, [&](int a, int b) { return k.q[a] > k.q[b] || (k.q[a] == k.q[b] && a < b); });
        kids_.push_back(k);
    }
    void tidy() {
        best_ = -1;
        for (int i = 0; i < (int)kids_.size(); i++) if ((!kids_[i].taken || left_ > 0) && kids_[i].next() > (best_ < 0 ? 0.f : kids_[best_].next())) best_ = i;
    }
    float noise(int depth, int i) {
        if ((int)g_.size() <= depth * CANDS) {
            const uint64_t key = noise_key(seed_, pos_ + 1 + depth);
            for (int k = 0; k < CANDS; k++) g_.push_back(gumbel(key, (uint32_t)c_->id[depth][k]));
        }
        return g_[depth * CANDS + i];
    }
    const Choices* c_;
    const int* copy_;
    float temp_;
    uint64_t seed_;
    int pos_, depth_, copied_, left_, best_ = -1;
    std::vector<char> same_;                                 // by node: its path is the copy so far
    std::vector<Kids> kids_;
    std::vector<float> g_;                                   // noise by depth, as far as it was needed (depths are opened in order)
};

// What a step costs on 1, 2 and 3 cards, ms, by glimmer_run --speed: verifying by rows, in fours, at a short
// history; drafting by conversations, eight to a pass; a row's attention per thousand tokens of its history. The steps in it are those of the product
// kernels: a row more costs little inside one and up to 1.8 ms at its edge
// deep, least: a proposal, with GLIMMER_DEPTH_PRICE=1. One row at a long history costs as much as several: a block works on a key tile whatever its rows
struct StepPrice { double verify[17], draft[9], depth, deep = 0.0010; int least = 12; };
inline bool deep_prices = [] { const char* e = getenv("GLIMMER_DEPTH_PRICE"); return e && atoi(e); }();
// One card, 12-23: 17 to 32 rows as the round kernels make them (GLIMMER_ROUND, on by default from the fourth common build on: 20 / 24 / 28 / 32 rows 19.6 to 19.9 / 19.7 to
// 20.3 / 20.9 to 21.4 / 20.9 to 21.2 ms; before them 20.65 / 20.9 / 21.6 / 21.6: STEP_OLD); the drafter's pass for 1, 2, 4, 6 conversations 2.49 / 2.88 / 3.81 / 3.70 (3, 5, 7, 8: between
// them, not measured); the history 1.73 ms per row and million tokens for each conversation's max(rows, 5) (p1)
// With k_winzero steps of 1 to 16 rows take 0.47 to 0.20 ms less, but with those times the planner took 1.2 rows less a round and gained nothing: -0.02 % over 24 texts
// (standard error 0.23), two of eight prompts slower than in build 5 ("Build 6"). The table stays
constexpr StepPrice STEP_OLD = {{18.1, 18.25, 18.45, 18.9, 19.1, 20.65, 20.9, 21.6, 21.6, 23.05, 23.2, 23.9, 24.3, 26.2, 26.35, 26.4, 26.6}, {0., 3.2, 3.65, 4.05, 4.5, 4.5, 4.3, 4.5, 4.7}, 0.0018, 0.0020, 6};
constexpr StepPrice STEP_PRICE[] = {
    {{18.1, 18.25, 18.45, 18.9, 19.1, 20.0, 20.3, 21.4, 21.4, 23.05, 23.2, 23.9, 24.3, 26.2, 26.35, 26.4, 26.6}, {0., 2.5, 2.9, 3.35, 3.8, 3.8, 3.7, 3.85, 4.0}, 0.0018, 0.0017, 5},
    {{11.0, 11.3, 11.55, 11.95, 12.25, 12.75, 13.0, 13.95, 14.3, 15.5, 15.8, 16.4, 16.55, 17.6, 17.85, 18.15, 18.45}, {0., 2.15, 2.45, 2.9, 3.25, 3.25, 3.15, 3.25, 3.4}, 0.0011},
    // three cards, 12-23 (p3): the drafter's pass for 1, 2, 4, 6 conversations 1.49 / 1.84 / 2.69 / 2.38 ms (the others between them); the history 0.84 ms per row and
    // million tokens for each conversation's max(rows, 6).
    // The launches of the fifth common build are faster (9 to 12 / 13 to 16 / 17 to 20 / 21 to 24 / 25 to 28 / 29 to 32 rows 8.5 / 8.9 / 9.9 / 10.4 / 11.05 / 11.6 ms), but with
    // those times the planners take up to 3 rows more a round and gain nothing by it (46 texts, -0.6 to +0.6 %, "Build 5"): the table stays
    {{7.45, 7.65, 7.9, 8.8, 9.25, 10.5, 10.9, 11.75, 12.2, 13.5, 13.9, 14.3, 14.7, 16.2, 16.7, 17.0, 17.4}, {0., 1.5, 1.85, 2.25, 2.7, 2.7, 2.4, 2.6, 2.8}, 0.0011, 0.00084, 6},
    // four cards: those of three times what glimmer_run --speed gave on four over three, both on one machine (4 x RTX 3090 at 275 W, PCIe 4.0 x16, relaxed ordering), behind 12K:
    // 0.84 to 0.90 up to 16 rows, 0.93 to 0.95 up to 32, the same beyond. The planner has not been tuned with them
    {{6.45, 6.45, 6.7, 7.85, 8.35, 9.7, 10.25, 11.1, 11.55, 13.3, 13.9, 14.3, 14.7, 16.0, 16.5, 17.0, 17.4}, {0., 1.43, 1.8, 2.15, 2.6, 2.6, 2.3, 2.5, 2.7}, 0.0011, 0.00084, 6}};
// Three cards, a reply that writes alone: 1 to 32 rows as they are since the new window attention, the helper warp and gates from the first row on.
// With the planner before it brought +1.1 % tok/s; with the one that a lone reply has here nothing: -0.07 % (32 texts, standard error 0.20, "Build 6"). It stays because it says what a step costs.
// Several replies keep the table above: with these prices four at once took 24.8 rows a step, not 28.6, and were 3.4 % slower, two were level (C99). The times are right for them too; what a
// further row brings them is not measured
constexpr StepPrice STEP_ALONE3 = {{6.8, 6.95, 7.2, 8.05, 8.4, 9.75, 10.2, 10.9, 11.5, 13.5, 13.9, 14.3, 14.7, 16.2, 16.7, 17.0, 17.4}, {0., 1.5, 1.85, 2.25, 2.7, 2.7, 2.4, 2.6, 2.8}, 0.0011, 0.00084, 6};
constexpr StepPrice STEP_ALONE4 = {{5.9, 5.9, 6.1, 7.15, 7.6, 9.0, 9.6, 10.3, 10.9, 13.3, 13.9, 14.3, 14.7, 16.0, 16.5, 17.0, 17.4}, {0., 1.43, 1.8, 2.15, 2.6, 2.6, 2.3, 2.5, 2.7}, 0.0011, 0.00084, 6};   // the same way
// The drafter's pass: rows of a block by the conversations that draft. A pass has 64 rows, so from nine conversations on there are two with 8 rows a block. pack: nine to twelve in one, with
// 7, 6, 5, 5 rows: the second pass costs more than the last places of a block bring beside so many others (9 / 10 / 12 at once: one card +6.6 / 3.2 / 3.0 %, three +8.1 / 6.2 / 5.3 %)
constexpr int PASS_ROWS = 64, PACK_FROM = 9, PACK_TO = 12;
inline int draft_pack = [] { const char* e = getenv("GLIMMER_DRAFT_PACK"); return !e || !*e || atoi(e) == 1; }();   // 0: nine to twelve conversations draft in two passes, as before; measurements change it between arms
inline int pass_blocks = draft_pack ? PACK_TO : 8;            // blocks a pass has buffers for, read when an engine starts: without the switch no more than before. Measurements that turn it on later set it first
inline bool packed(int n, int pack = draft_pack) { return pack && n >= PACK_FROM && n <= PACK_TO; }
inline int block_rows(int n, int pack = draft_pack) { return n <= 4 ? DRAFTS + 1 : n == 5 ? 12 : packed(n, pack) ? PASS_ROWS / n : 8; }
// rows its attention tables are laid out for: a block of 5 to 7 rows has two row tiles a K/V head, as one of 8 has, so more blocks need more room than 64 rows say
inline int pass_table(int blocks) { return blocks > 8 ? 96 : PASS_ROWS; }
// ms with the drafter's passes behind it; added one after the other, as before there was a switch: another order rounds otherwise, and the planner compares such sums
inline double and_drafts(double ms, const StepPrice& p, int replies) { return packed(replies) ? ms + p.draft[8] : ms + replies / 8 * p.draft[8] + p.draft[replies % 8]; }
inline double step_ms(int rows, int replies, double depth, const StepPrice& p = STEP_PRICE[0]) {
    return and_drafts(p.verify[std::min(16, (rows + 3) / 4)], p, replies) + (deep_prices ? p.deep * std::max(rows, p.least * replies) : p.depth * rows) * depth;
}
// Grows the trees of a step's replies together, the most probable node first, and keeps as many nodes as bring the most tokens per ms. rows: of the
// step so far, the trees' last tokens included; replies: that draft behind the step
inline void grow_trees(const std::vector<DraftTree*>& t, int rows, int most, int replies, double depth, const StepPrice& price = STEP_PRICE[0]) {
    std::vector<DraftTree*> taken;
    double e = std::max(1, replies), best = e / step_ms(rows, replies, depth, price);
    size_t keep = 0;
    while (rows < most) {
        DraftTree* b = nullptr;
        for (DraftTree* x : t) if (!b || x->next() > b->next()) b = x;
        if (!b || !(b->next() > 0.f)) break;
        e += b->next(), rows++, b->take(), taken.push_back(b);
        const double r = e / step_ms(rows, replies, depth, price);
        if (r > best) best = r, keep = taken.size();
    }
    while (taken.size() > keep) taken.back()->nodes.pop_back(), taken.pop_back();
}

// ---- Several conversations in a round, each behind a history of its own. The attention of a conversation costs
// deep x its history x max(its rows, least): its first `least` rows are free there, later ones cost more the longer its history is. So a row is
// worth its probability less what it costs at the rate of the rounds so far (tokens per ms), and the round keeps the rows that bring more than they
// cost. With no rate yet: the most tokens per ms of this round.
// By default on one card for a reply that writes alone, with the table's prices (fourth common build, behind 57K, four runs: alone +0.8 %, above in 4 of 4;
// 4 at once -0.7 %, below in 4 of 4, so several replies keep grow_trees), and for several replies behind long histories (behind 152K 4 at once +3.1 and +3.6 %).
// Three cards ("Build 5"): a reply that writes alone (three sets of 20, 16 and 23 texts: +0.8, +1.2 and +0.8 %, standard error 0.4 to 0.55), and from three replies with a mean history
// of 40K on (4 and 6 at once behind 41K and 57K: +1.1 to +2.9 %, ahead in 15 of 16 rounds). Two replies, or several with less history: no gain that comes again. Two cards: not measured, the
// planner before it.
// GLIMMER_TOGETHER=1: always, on any number of cards. learn=1: step prices learned from the steps that run.
// GLIMMER_TOGETHER=0: the planner before it (grow_trees). GLIMMER_TOGETHER=1,deep=0.86,least=13 sets the attention's price (deep in ms per row and million tokens)
struct Together {
    int on = -1;                                             // -1: by the number of cards, the replies in the round and their mean history (uses())
    static constexpr double LONG = 100.;                     // thousands of tokens: between 57K (4 at once -0.7 %) and 152K (+3.3 %), the two histories measured
    static constexpr double LONG3 = 40.;                     // three cards
    bool uses(int cards, int replies, double depth) const { return on < 0 ? (cards >= 3 && (replies == 1 || (replies >= 3 && depth >= LONG3))) || (cards == 1 && (replies == 1 || depth >= LONG)) : on != 0; }
    double deep = -1;                                        // below 0: StepPrice::deep of the cards
    int least = -1;
    double gain = 1.;                                        // tests: the rate is multiplied by it
    int learn = 0;                                           // 1: the price of a step by rows follows the steps that run (Learned), not the table. Off: on the fourth common build
                                                             // it was behind alone in 4 of 4 runs (-0.9 %, m1b and m1c)
    int old = 0;                                             // measurements, also for the planner of today: one card: the table of before the round kernels (STEP_OLD); three: a lone reply by the table of several
    int pack = -1;                                           // measurements: draft_pack of this arm, -1: as at the start
    int again = 0;                                           // measurements (--together-many): the learned prices start from the table once more
};
inline const bool round_off = [] { const char* e = getenv("GLIMMER_ROUND"); return e && !atoi(e); }();   // the kernels of before
inline const StepPrice& step_table(int cards, bool old, int replies) { return (old || round_off) && cards == 1 ? STEP_OLD : cards >= 3 && replies == 1 && !old ? cards == 3 ? STEP_ALONE3 : STEP_ALONE4 : STEP_PRICE[cards - 1]; }
inline Together together_of(const char* e) {                  // "1,deep=0.86,least=13"
    Together t;
    if (!e) return t;
    t.on = atoi(e);
    for (const char* p = e; (p = strchr(p, ',')); ) {
        p++;
        if (!strncmp(p, "deep=", 5)) t.deep = atof(p + 5) / 1000.;
        else if (!strncmp(p, "least=", 6)) t.least = atoi(p + 6);
        else if (!strncmp(p, "gain=", 5)) t.gain = atof(p + 5);
        else if (!strncmp(p, "learn=", 6)) t.learn = atoi(p + 6);
        else if (!strncmp(p, "old=", 4)) t.old = atoi(p + 4);
        else if (!strncmp(p, "again=", 6)) t.again = atoi(p + 6);
        else if (!strncmp(p, "pack=", 5)) t.pack = atoi(p + 5);
    }
    return t;
}
inline Together together = together_of(getenv("GLIMMER_TOGETHER"));
struct TreeOf { DraftTree* t; double depth; int rows; };      // t: null for a conversation whose rows are given; depth: its history, thousands of tokens; rows: it has so far
struct Rate {                                                 // tokens and ms the planner expected of the last rounds
    double tokens = 0, ms = 0;
    double now() const { return ms > 0 ? tokens / ms : 0; }
    void add(double e, double t) { tokens = 0.95 * tokens + e, ms = 0.95 * ms + t; }
};
// One for every number of replies: six bring more tokens a ms than one, so at their rate a reply that is left alone got too few drafts for some 60 rounds
struct Rates {
    Rate of[33];
    Rate& at(int replies) { return of[std::clamp(replies, 0, 32)]; }
};
// The price of a step by rows, learned from the steps that run: the table is only where it starts, so a faster kernel or another card needs no new table.
// A step of a size teaches that size (15 % a step) and, much less, all others (2 %: the pace of the machine). A size that is never taken is never measured:
// every LOOK-th round takes the next size up or down (`nudge`), if there are drafts for it.
struct Learned {
    static constexpr int LOOK = 32;
    double verify[17] = {};
    long rounds = 0, taught = 0;
    void start(const StepPrice& p, bool again = false) { if (again || !(verify[0] > 0)) for (int i = 0; i < 17; i++) verify[i] = p.verify[i]; }   // again: from this table once more
    StepPrice price(StepPrice p) const { if (verify[0] > 0) for (int i = 0; i < 17; i++) p.verify[i] = verify[i]; return p; }
    int nudge() { return ++rounds % LOOK ? 0 : rounds / LOOK % 2 ? 1 : -1; }
    void teach(int rows, double ms) {                        // ms: of the step without what its history added
        if (!(verify[0] > 0) || rows < 1 || rows > 64 || !(ms > 0)) return;
        const int b = std::min(16, (rows + 3) / 4);
        const double q = std::clamp(ms / verify[b], 0.5, 1.3) - 1.;   // an outlier (a graph recorded, another program) counts little
        for (int i = 0; i < 17; i++) verify[i] *= 1. + (i == b ? 0.15 : 0.02) * q;
        taught++;
    }
};
struct Planned { int rows = 0; double history_ms = 0; };      // of the round as planned: its rows; what the histories add to the step
inline Planned grow_together(std::vector<TreeOf>& t, int most, Rate& rate, const StepPrice& price = STEP_PRICE[0], const Together& set = together, int nudge = 0) {
    const double deep = set.deep < 0 ? price.deep : set.deep, lam = rate.now() * set.gain;
    const int least = set.least < 0 ? price.least : set.least, replies = (int)t.size();
    int rows = 0;
    double att = 0, e = replies;
    for (const TreeOf& x : t) rows += x.rows, att += deep * x.depth * std::max(x.rows, least);
    auto ms = [&] { return and_drafts(price.verify[std::min(16, (rows + 3) / 4)], price, replies) + att; };
    auto value = [&] { return lam > 0 ? e - lam * ms() : e / ms(); };
    std::vector<TreeOf*> taken;
    double best = value(), best_e = e, best_ms = ms();
    size_t keep = 0;
    while (rows < most) {
        TreeOf* b = nullptr;
        double bw = 0;
        for (TreeOf& x : t) if (x.t && x.t->next() > 0.f) {
            const double w = x.t->next() - lam * (x.rows >= least ? deep * x.depth : 0.);
            if (!b || w > bw) b = &x, bw = w;
        }
        if (!b || (lam > 0 && bw <= 0)) break;                // no row is worth its attention; the products' price can only add to that
        e += b->t->next(), rows++, att += b->rows >= least ? deep * b->depth : 0., b->rows++, b->t->take(), taken.push_back(b);
        const double v = value();
        if (v > best) best = v, keep = taken.size(), best_e = e, best_ms = ms();
    }
    if (nudge) {                                              // the next size of step up or down, to learn its price
        const int base = rows - (int)taken.size(), size = (base + (int)keep + 3) / 4 + nudge, want = nudge > 0 ? 4 * size - 3 - base : 4 * size - base;   // up: its first row count, down: its last
        if (want >= 0 && want <= (int)taken.size() && size >= 1) keep = (size_t)want;
    }
    while (taken.size() > keep) taken.back()->t->nodes.pop_back(), taken.back()->rows--, taken.pop_back();
    rate.add(best_e, best_ms);
    Planned p;
    for (const TreeOf& x : t) p.rows += x.rows, p.history_ms += deep * x.depth * std::max(x.rows, least);
    return p;
}

}  // namespace gl
