// Steps with several rows: the parts of step() and commit() that only count. No CUDA here: tests/mistral5_layout_unit.cpp compiles it too.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <numeric>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "../../common/drafter_lookup.h"
#include "../../common/lookup_host.h"
#include "engine.h"

namespace m5 {

// Blocks of T threads of one kernel that an SM holds at the same time. Registers go to a warp in pieces of 8; an SM has `file` of them for all its threads
struct SmLimits { int file = 65536, threads = 1536, shared = 102400; };
inline int sm_blocks(int regs, int shared, int T, const SmLimits& s = {}) {
    const int a = std::max(8, (regs + 7) / 8 * 8), w = (T + 31) / 32;
    return std::min({s.file / 32 / a / w, s.threads / (w * 32), s.shared / std::max(1, shared)});
}

// The blocks of a row's selection wait for each other, so a card has to hold all of them at once: one for every 4,096 rows that it selects among (its share of the positions). How many it holds follows from the
// launches that carry a selection, which differ by the form of the K/V rows, the number of cards and the rows of a step: Engine::Impl::longest_context (step.cuh) goes through those that will run and leaves
// here what the tightest one said
struct SelProbe {
    int holds = 1 << 30, most = 0; const char* name = "";   // blocks that the card holds at once in the tightest launch, its name; the most blocks that a launch asked for
    bool fits = true;
    void see(const char* n, int blocks, int h) { fits &= blocks <= h, most = std::max(most, blocks); if (h < holds) holds = h, name = n; }
};
constexpr int SEL_ROWS = 4096;                            // rows of a block of a selection
// the longest context up to `asked` (whole steps of 4,096, at least one) for which fits() holds; fits: true up to some context and false from there on
template <class F> int longest_that_fits(int asked, const F& fits) {
    int lo = 1, hi = std::max(1, (asked + 4095) / 4096);
    if (fits(hi * 4096)) return hi * 4096;
    while (lo + 1 < hi) { const int m = (lo + hi) / 2; if (fits(m * 4096)) lo = m; else hi = m; }
    return lo * 4096;
}

// Batches: the sizes of their steps and passes. size_for: index of the smallest one that holds n rows
constexpr int SIZES[] = {1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32}, NSIZES = sizeof SIZES / 4;
inline int size_for(int n) { int i = 0; while (i + 1 < NSIZES && SIZES[i] < n) i++; return i; }
// The rows an engine has buffers for. A pass over the rows of a full step is rounded up to a size, so the buffers have to hold one
inline int rows_alloc(const Config& c) {
    const int n = std::max({c.rows, c.seqs, c.mtp + 1, c.lookup && c.mtp ? 8 : 0});   // copied drafts: up to 7, all a group of 8 places holds
    return c.seqs > 1 && n <= MAXR ? SIZES[size_for(n)] : n;
}

// ms of a step with that many rows of different conversations: first values, Batch measures its own. Three cards, behind 20,000 tokens, 1, 2 or 4 rows a conversation ("Planner"). Above 16
// rows the kernels are those for 32: from 16 to 20 rows a step grows by 2.7 ms. BATCH_OLD: those of 2.6.2, for M5_PLAN=0
static const float BATCH_MS[2][NSIZES] = {{2.75f, 3.46f, 3.89f, 4.35f, 4.76f, 5.27f, 5.76f, 6.24f, 7.01f, 7.68f, 8.56f, 9.21f, 11.86f, 13.37f, 15.48f, 16.78f}, {3.51f, 4.23f, 4.56f, 5.01f, 5.47f, 5.91f, 6.39f, 6.85f, 7.94f, 8.67f, 9.55f, 10.31f, 12.97f, 14.63f, 16.94f, 18.3f}};
static const float BATCH_OLD[2][NSIZES] = {{2.9f, 3.4f, 3.8f, 4.35f, 4.9f, 5.35f, 5.8f, 6.2f, 7.2f, 8.2f, 9.2f, 10.1f, 12.f, 13.8f, 15.6f, 17.2f}, {3.7f, 4.2f, 4.6f, 5.05f, 5.55f, 6.f, 6.4f, 6.8f, 7.9f, 9.f, 10.f, 10.95f, 13.f, 15.f, 17.f, 18.9f}};
// Learned times by size: level x table x (1 + tilt x log2(size / 8)). The level is the pace of the machine and moves fast; the tilt is what further rows cost against the table and learns from sizes above and
// below the usual ones only. Both learn from the same steps with the same error, so neither a skewed spread of the times nor delays that do not grow with the rows can pull them apart. A slow pull takes the
// tilt back to the table: what a change of pace left in it goes away
struct Times {
    float level = 1.f, tilt = 0.f, mid = 0.f, spread = 0.1f, often = 0.f;   // mid, spread: running mean and variance of log2(size / 8); often: share of the times that are far off
    static float at(int i) { return std::log2(SIZES[i] / 8.f); }
    void set(const float* table, float* ms) const { for (int i = 0; i < NSIZES; i++) ms[i] = level * table[i] * (1.f + tilt * at(i)); }
    bool learn(const float* table, float* ms, int size, double t) {   // false: a time that is far off teaches nothing as long as such times are rare (a graph captured, the host was elsewhere)
        const bool far = t > 3 * ms[size];
        often += 0.05f * (far - often);
        if (far && often < 0.15f) return false;
        const float q = std::clamp((float)t / ms[size] - 1.f, -0.5f, 1.f), dx = at(size) - mid;
        level = std::max(level * (1.f + 0.1f * q), 0.02f);
        tilt = std::clamp(0.999f * tilt + 0.01f * q * dx / (spread + 0.02f), -0.25f, 0.25f);
        mid += 0.02f * dx, spread += 0.02f * (dx * dx - spread);
        set(table, ms);
        return true;
    }
};
// The choice of rows and passes in batches [m5-plan-round]. A further row or pass has to come at least at the speed, tokens per ms, of the last whole rounds with that many conversations: the passes and the
// host are part of a round. A size that is never used is never measured: every LOOK-th step takes the next one up or down if there are drafts for it. What only passes can measure (their pace, the chance of a
// first draft) goes back to a usual value while none is made: a slow time or a hard passage would else end the drafts for long
struct BatchCosts {
    static constexpr int LOOK = 32;
    static constexpr float NEXT = 0.65f, BACK = 0.05f;     // chance of a draft that is not made yet; the way back, a round
    static constexpr float LIKELY = 0.95f, DOUBT = 0.35f;  // the two kinds of drafts that a mean chance stands for: nearly certain ones and others
    const bool learns;                                     // false: the planner of 2.6.2 (M5_PLAN=0)
    const float* table; float ptable[NSIZES], ms[NSIZES], pass[NSIZES], fill[NSIZES];
    Times st, pt;                                          // of steps and passes
    struct Speed { float tok = 0.f, ms = 0.f; } speed[MAXR + 1];   // running sums of the last rounds, by conversations
    double over = 0.; int steps = 0; bool skip = false;    // end of the last round, s; skip: its step taught nothing
    explicit BatchCosts(bool gdp8, bool learns_ = true) : learns(learns_), table((learns_ ? BATCH_MS : BATCH_OLD)[!gdp8]) {
        for (int i = 0; i < NSIZES; i++) ms[i] = table[i], pass[i] = ptable[i] = learns ? 0.15f + 0.03f * SIZES[i] : 0.3f + 0.022f * SIZES[i], fill[i] = 0.04f + 0.0025f * SIZES[i];
    }
    static void learn(float& m, double ms_) { m += 0.05f * (std::min((float)ms_, 2 * m) - m); }   // an outlier (a graph captured) counts little
    // Tokens per ms of whole rounds with c conversations; before the first one a guess
    Speed guess(int c) const { return {1.7f * c, ms[size_for(std::min(2 * c, MAXR))] + pass[size_for(c)]}; }
    float rate(int c) const { const Speed& s = speed[std::min(c, MAXR)], g = s.ms > 0.f ? s : guess(c); return g.tok / g.ms; }
    // The best size of a step for c certain rows and drafts with these chances, best first; what they are worth in it above its price, in tokens
    std::pair<int, float> worth(int c, const std::vector<float>& P, int most) const {
        int best = size_for(c); float top = -1e9f, sum = 0.f; size_t n = 0; const float r = rate(c);
        for (int i = size_for(c); i < NSIZES && SIZES[i] <= most; i++) {
            for (; n < P.size() && (int)n < SIZES[i] - c; n++) sum += P[n];
            const float g = sum - r * ms[i];
            if (g > top) top = g, best = i;
            if (n == P.size()) break;
        }
        return {best, top};
    }
    // 2.6.2: the size with the most tokens per ms of the step, with `extra` ms beside it
    std::pair<int, float> plan(int c, const std::vector<float>& P, float extra, int most) const {
        int best = size_for(c); float rate = -1.f, sum = 0.f; size_t n = 0;
        for (int i = size_for(c); i < NSIZES && SIZES[i] <= most; i++) {
            for (; n < P.size() && (int)n < SIZES[i] - c; n++) sum += P[n];
            const float q = (c + sum) / (ms[i] + extra);
            if (q > rate) rate = q, best = i;
            if (n == P.size()) break;
        }
        return {best, rate};
    }
    // The size of the next step; P: chances of the drafts, best first
    int step_size(int c, const std::vector<float>& P, int most) {
        if (!learns) return plan(c, P, 0.f, most).first;
        const int i = worth(c, P, most).first;
        if (++steps % LOOK) return i;
        const int z = i + (steps / LOOK % 2 ? 1 : -1);
        return z >= size_for(c) && z < NSIZES && SIZES[z] <= most && SIZES[z] - c <= (int)P.size() ? z : i;
    }
    float next() const { return learns ? NEXT : 0.6f; }
    // Pass number d of a round: for which conversations it makes a next draft; empty: it does not pay. up: per conversation the chance that its drafts so far all hold (d = 0: the running average of its first
    // draft). have: chances of the drafts that are there, best first. in: rows of the first pass. extra: ms of the passes so far. probe: the first pass runs whatever it is worth
    std::vector<int> pass_for(int d, int c, const std::vector<float>& have, const std::vector<float>& up, int in, float extra, bool probe, int most) const {
        std::vector<int> go;
        std::vector<float> with = have;
        const float r = learns ? rate(c) : 0.f, least = learns && d ? r * 0.75f * (ms[size_for(8)] - ms[size_for(4)]) / 4 : 0.f;   // three quarters of the price of a row: less can never pay
        float sure = 0.f;
        for (int k = 0; k < (int)up.size(); k++) {
            const float p = d ? up[k] * next() : up[k];
            if (p < least) continue;
            go.push_back(k), with.push_back(learns && !d ? DOUBT : p), sure += std::clamp((up[k] - DOUBT) / (LIKELY - DOUBT), 0.f, 1.f);
        }
        if (go.empty()) return go;
        if (learns && !d) for (int k = 0; k < (int)(sure + 0.5f); k++) with[have.size() + k] = LIKELY;   // as many nearly certain ones as the averages promise
        std::sort(with.begin(), with.end(), std::greater<float>());
        const int i = size_for(learns && d ? (int)go.size() : in);
        const bool pays = learns ? worth(c, with, most).second - r * (d ? pass[i] : pass[i] - fill[i]) > worth(c, have, most).second : plan(c, with, extra + pass[i], most).second > plan(c, have, d ? extra : fill[i], most).second;
        if (!pays && !(probe && !d)) return {};
        if (d) {                                           // only those whose next draft can win a place
            const float floor_ = with[std::min((int)with.size(), std::max(most - c, 1)) - 1];
            std::erase_if(go, [&](int k) { return up[k] * next() < floor_; });
        }
        return go;
    }
    // A round of c conversations gave that many tokens; its step took step_ms. The time since the round before counts, unless the caller waited for something else
    void round(int c, int tokens, double t0, double t1, double step_ms) {
        const float t = (float)((t1 - (over > 0. && t0 - over < 2e-3 ? over : t0)) * 1e3);
        over = t1;
        if (skip || t > 3 * step_ms + 3) return;           // a graph of the step or of a pass was captured
        Speed& s = speed[std::min(c, MAXR)];
        if (s.ms <= 0.f) s = guess(c);
        s.tok += 0.03f * (tokens - s.tok), s.ms += 0.03f * (t - s.ms);
    }
    void passed(int size, double t) { if (learns) pt.learn(ptable, pass, size, t); else learn(pass[size], t); }
    void no_pass() { if (learns) pt.level += BACK * (1.f - pt.level), pt.set(ptable, pass); }
    double busy = 0.;                                      // s: until then a fill pass runs, for which nobody waits: the step after it takes that much longer
    void filled(int size, double t) { busy = t + fill[size] * 1e-3; }   // started at t
    void stepped(int size, double t0, double t1) {         // a step of that size (index) ran from t0 to t1
        const double t = (t1 - t0 - std::max(busy - t0, 0.)) * 1e3;
        busy = 0.;
        if (learns) { skip = !st.learn(table, ms, size, t); return; }
        learn(ms[size], t);
        for (int i = 0; i < NSIZES; i++) if (i != size) ms[i] += 0.005f * (table[i] * ms[size] / table[size] - ms[i]);   // 2.6.2: to the table's shape at the present speed
    }
};

// One conversation (Engine::round): ms of a step by its rows and of a pass of the chain, and the tokens per ms that a further row has to beat. The table is a short conversation's; what the
// history adds is a line in its length. Both are first values: `cost` / `pc` are the running ratios of measured to expected time, so what one length taught holds for the others
constexpr int RCOST = 8;                                   // rows of a step at most (MTPR)
static const float ROUND_MS[2][RCOST] = {{2.57f, 3.41f, 3.67f, 4.12f, 4.60f, 5.04f, 5.45f, 5.88f}, {3.30f, 4.21f, 4.44f, 4.86f, 5.29f, 5.72f, 6.14f, 6.54f}};   // GDP INT8, bf16 (measured)
struct RoundCosts {
    const float* table; float cost[RCOST], pc = 1.f, tok = 0.f, ms = 0.f;   // tok, ms: running sums of the last rounds, their ratio is the present speed
    explicit RoundCosts(bool gdp8) : table(ROUND_MS[!gdp8]) { for (float& x : cost) x = 1.f; }
    float base(int rows, int pos) const { return table[rows - 1] + (pos < 2048 ? 0.f : 0.22f + 0.0005e-3f * pos); }   // the selection, and one scan for all rows
    float step(int rows, int pos) const { return base(rows, pos) * cost[rows - 1]; }
    float pass() const { return 0.2f * pc; }
    float rate(int pos) const { return ms > 0.f ? tok / ms : 1.6f / (step(1, pos) + pass()); }
    static void learn(float& r, float x, float w) { r += w * (std::min(x, 1.5f * r) - r); }   // an outlier (a graph captured, a prompt's piece in front) counts little
    void stepped(int rows, int pos, double t) {
        float& c = cost[rows - 1];
        learn(c, (float)t / base(rows, pos), 0.05f);
        for (float& x : cost) if (&x != &c) x += 0.01f * (c - x);   // sizes that are not in use follow, so that one that was slow once is tried again
    }
    void passed(double t) { learn(pc, (float)t / 0.2f, 0.05f); }
    void round(int tokens, int rows, int pos, double t) {
        if (t > 3 * (step(rows, pos) + 3 * pass())) return;
        tok += 0.03f * (tokens - tok), ms += 0.03f * ((float)t - ms);
        if (ms < 0.05f * t) tok = tokens, ms = (float)t;      // the first one
    }
};

struct Places { int n = 0; std::vector<int> at; };       // places of a step with its gaps, 0: they do not fit; the first place of every sequence

inline bool pack_rows(const std::vector<int>& size, const std::vector<int>& order, size_t k, std::vector<int>& room, std::vector<int>& group, std::set<std::pair<size_t, std::vector<int>>>& failed) {
    if (k == order.size()) return true;
    std::pair<size_t, std::vector<int>> key(k, room);
    std::sort(key.second.begin(), key.second.end());
    if (failed.count(key)) return false;
    const int m = size[order[k]];
    for (size_t g = 0; g < room.size(); g++) {
        if (room[g] < m || std::find(room.begin(), room.begin() + g, room[g]) != room.begin() + g) continue;   // a group with the same room has been tried
        room[g] -= m, group[order[k]] = (int)g;
        if (pack_rows(size, order, k + 1, room, group, failed)) return true;
        room[g] += m;
    }
    failed.insert(key);
    return false;
}
// The rows of a sequence have to lie in one group of 8 places. size: rows of every sequence, 1..8; the fewest places, at most cap, that hold them all. Largest first
inline Places place_rows(const std::vector<int>& size, int cap) {
    Places p;
    std::vector<int> order(size.size()), group(size.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return size[a] > size[b]; });
    for (int n = std::accumulate(size.begin(), size.end(), 0); n <= cap && !p.n; n++) {
        std::vector<int> room((n + 7) / 8, 8);
        if (n % 8) room.back() = n % 8;
        std::set<std::pair<size_t, std::vector<int>>> failed;
        if (pack_rows(size, order, 0, room, group, failed)) p.n = n;
    }
    if (!p.n) return p;
    std::vector<int> next((p.n + 7) / 8);
    for (size_t g = 0; g < next.size(); g++) next[g] = (int)g * 8;
    for (size_t i = 0; i < size.size(); i++) p.at.push_back(next[group[i]]), next[group[i]] += size[i];
    return p;
}

// What is wrong with the list of a commit() after a step over `rows`; empty: every sequence of the step is there once, with a number of rows that it has
inline std::string commit_error(const std::vector<Row>& rows, const std::vector<std::pair<int, int>>& accepted) {
    size_t known = 0;
    for (size_t i = 0, j; i < rows.size(); i = j) {
        for (j = i; j < rows.size() && rows[j].seq == rows[i].seq; j++) {}
        const std::string s = "sequence " + std::to_string(rows[i].seq);
        int n = -1;
        for (auto [q, a] : accepted) if (q == rows[i].seq) {
            if (n >= 0) return s + " is listed twice";
            if (a < (int)rows[i].sure || a > (int)(j - i)) return s + ": " + std::to_string(a) + " of " + std::to_string(j - i) + " rows accepted, " + std::to_string((int)rows[i].sure) + " certain";
            n = a, known++;
        }
        if (n < 0) return s + " of the step is missing";
    }
    return known == accepted.size() ? "" : "a sequence that is not in the step";
}

// ---- lookup drafts beside the MTP drafts (Config::lookup). A step's drafts are either the MTP layer's or copies: a copy whose match is long (>= lk_hi) is taken at once, a shorter one
// (>= lk_min) only when the MTP layer's first draft is its first token, and then it goes on past that draft as far as the copy reaches. The text does not depend on them: a draft only decides how
// many rows a step has. Steps of copies run no chain of passes; the pass over the rows that count still runs, so the MTP cache stays whole. The match: lkb::Hist (src/common/drafter_lookup.h).
constexpr float LK_P0 = 0.8f;                              // first chance that a copied draft holds
constexpr float LK_CONF = 0.97f;                           // Gen::conf of a copy: it has no probability of the drafter (batch_add and the server see LkSeq::n)
constexpr int LK_OFF = 16, LK_OFFMAX = 256;               // steps without copies after a step that kept fewer than half of its copies, doubling (lkb::lk_after_step, as Qwen4's FLASH_LK_DFL_OFF)
struct LkSeq {                                             // of a sequence
    lkb::Hist h; lkb::LkAdapt a;
    float p = LK_P0;                                       // running chance that a copied draft holds, given the ones before it held
    int n = 0;                                             // its planned drafts are copies: how many
    bool on = false;
};
// The histories of replies that have ended, the last used first. The next turn of a conversation takes its own back, gives up what it does not share and adds what is new: made anew at every turn
// the index took 1.3 ms at 187K tokens and 3.1 at 450K, on the worker, before the first token [m5-turn-index]. The tokens alone decide which one fits, whatever slot, branch or edit they come from.
// Index and drafts are those of a history made anew (Hist::cut)
constexpr int LK_REST = 8, LK_REST_MIN = 8192;            // so many at most; a shorter one is made anew in no time
inline int lk_same(const int* a, const int* b, int n) {    // how many tokens are the same from the start on
    int i = 0;
    while (i + 1024 <= n && !memcmp(a + i, b + i, 1024 * sizeof(int))) i += 1024;
    while (i < n && a[i] == b[i]) i++;
    return i;
}
struct LkRest {
    std::deque<lkb::Hist> v;
    bool on = true;
    void trim(const std::vector<LkSeq>& s) {               // with those in use never more than there are sequences
        const int used = (int)std::count_if(s.begin(), s.end(), [](const LkSeq& x) { return x.h.size() > 0; });
        while ((int)v.size() > std::clamp((int)s.size() - used, 0, LK_REST)) v.pop_back();
    }
    void end(std::vector<LkSeq>& s, int seq) {             // the sequence's history rests, it gets an empty one
        if (on && s[seq].h.size() >= LK_REST_MIN) v.push_front(std::move(s[seq].h));
        s[seq] = LkSeq{};
        trim(s);
    }
    void begin(std::vector<LkSeq>& s, int seq, const int* t, int n) { end(s, seq), take(s[seq].h, t, n), trim(s); }
    void take(lkb::Hist& h, const int* t, int n) {         // h: the history of t [n]
        int best = -1, same = 0, won = 0;
        for (int i = 0; i < (int)v.size(); i++) {          // a token given up costs as much as one added
            const int s = lk_same(v[i].t.data(), t, std::min(v[i].size(), n)), w = s - (v[i].size() - s);
            if (w > won) best = i, same = s, won = w;
        }
        if (best < 0) { h.set(t, n); return; }
        h = std::move(v[best]), v.erase(v.begin() + best);
        h.cut(same), h.add(t + same, n - same);
    }
};
struct LkCand { std::vector<int> dr; bool strong = false; };
// The copies a sequence may get for its next step, at most `most`; empty: none
inline LkCand lk_cand(const LkSeq& s, const Config& c, int most) {
    LkCand k;
    if (!c.lookup || !s.on || most <= 0 || !lkb::lk_allowed(s.a)) return k;
    const lkb::Hist::Match m = s.h.find();
    const int L = std::min(lkb::lk_len(m.len, s.h.follow(m), c.lk_min, c.lk_lo, c.lk_hi, c.lk_max), most);
    for (int i = 0; i < L; i++) {   // the copies stop at an id outside the vocabulary: image rows of the prompt (content ids >= kImgToken), which a step refuses (review 8 L-H1)
        const int t = s.h.t[m.j + 1 + i];
        if (t < 0 || t >= VOCAB) break;
        k.dr.push_back(t);
    }
    k.strong = !k.dr.empty() && m.len >= c.lk_hi;
    return k;
}
inline bool lk_take(const LkCand& k, int mtp_first) { return !k.dr.empty() && (k.strong || k.dr[0] == mtp_first); }
// The chances that the first 1, 2, .. copies all hold; first: the chance of the first one when the MTP layer agrees with it (else 0)
inline std::vector<float> lk_chances(const LkSeq& s, int n, float first = 0.f) {
    std::vector<float> P;
    for (int i = 0; i < n; i++) P.push_back((i ? P.back() : 1.f) * (i ? s.p : std::max(s.p, first)));
    return P;
}
// After every step of a sequence while lookup is on: `drafts` drafts verified, `emitted` tokens. Back-off and the running chance count steps of copies only
inline void lk_after(LkSeq& s, int drafts, int emitted) {
    const bool lk = s.n > 0 && drafts > 0;
    lkb::lk_after_step(s.a, lk, drafts, emitted, LK_OFF, LK_OFFMAX);
    if (lk) {
        const int acc = std::max(emitted - 1, 0), miss = acc < drafts;
        s.p += 0.2f * ((float)acc / std::max(acc + miss, 1) - s.p);
    }
    s.n = 0;
}

// Where card h's share of n tokens starts that select over the cards, the first of them at position pos: equal shares, groups of pg positions stay whole. A lane gives a card up to 2 rows more
// than its share for every conversation in it (the rest of the division, a group that stays whole): SEL_SPARE
constexpr int SEL_SPARE = 2 * MAXR;
inline int sel_part(int n, int pos, int h, int pg, int cards) {
    const int t = (int)((long long)n * h / cards);
    return h ? std::min(n, t + (pos + t) % pg) : t;
}

}  // namespace m5
