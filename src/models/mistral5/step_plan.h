// Steps with several rows: the parts of step() and commit() that only count. No CUDA here: tests/mistral5_layout_unit.cpp compiles it too.
#pragma once
#include <algorithm>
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

// Batches: the sizes of their steps and passes. size_for: index of the smallest one that holds n rows
constexpr int SIZES[] = {1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32}, NSIZES = sizeof SIZES / 4;
inline int size_for(int n) { int i = 0; while (i + 1 < NSIZES && SIZES[i] < n) i++; return i; }
// The rows an engine has buffers for. A pass over the rows of a full step is rounded up to a size, so the buffers have to hold one
inline int rows_alloc(const Config& c) {
    const int n = std::max({c.rows, c.seqs, c.mtp + 1, c.lookup && c.mtp ? 8 : 0});   // copied drafts: up to 7, all a group of 8 places holds
    return c.seqs > 1 && n <= MAXR ? SIZES[size_for(n)] : n;
}

// ms of a step with that many rows of different conversations, and of a pass: first values, the running averages of Batch replace them
static const float BATCH_MS[2][NSIZES] = {{2.9f, 3.4f, 3.8f, 4.35f, 4.9f, 5.35f, 5.8f, 6.2f, 7.2f, 8.2f, 9.2f, 10.1f, 12.f, 13.8f, 15.6f, 17.2f}, {3.7f, 4.2f, 4.6f, 5.05f, 5.55f, 6.f, 6.4f, 6.8f, 7.9f, 9.f, 10.f, 10.95f, 13.f, 15.f, 17.f, 18.9f}};
struct BatchCosts {
    const float* table; float ms[NSIZES], pass[NSIZES], fill[NSIZES];
    explicit BatchCosts(bool gdp8) : table(BATCH_MS[!gdp8]) { for (int i = 0; i < NSIZES; i++) ms[i] = table[i], pass[i] = 0.3f + 0.022f * SIZES[i], fill[i] = 0.04f + 0.0025f * SIZES[i]; }
    static void learn(float& m, double ms_) { m += 0.05f * (std::min((float)ms_, 2 * m) - m); }   // an outlier (a graph captured) counts little
    // The best size of a step for c certain rows and drafts with these chances, best first; its tokens per ms, with `extra` ms beside it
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
    double busy = 0.;                                      // s: until then a fill pass runs, for which nobody waits: the step after it takes that much longer
    void filled(int size, double t) { busy = t + fill[size] * 1e-3; }   // started at t
    // A step of that size (index) ran from t0 to t1. The other sizes go slowly to the table's shape at the present speed: a size that was slow once would else never be tried again
    void stepped(int size, double t0, double t1) {
        learn(ms[size], (t1 - t0 - std::max(busy - t0, 0.)) * 1e3), busy = 0.;
        for (int i = 0; i < NSIZES; i++) if (i != size) ms[i] += 0.005f * (table[i] * ms[size] / table[size] - ms[i]);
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

}  // namespace m5
