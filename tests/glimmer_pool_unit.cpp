// Page pool of the Glimmer engine (src/models/glimmer/kv_pool.h), the work plan of its attention (attention_plan.h) and trees of drafts (drafter_tree.h). No GPU:
//   g++ -std=c++20 -O1 -o /tmp/gp tests/glimmer_pool_unit.cpp && /tmp/gp
#include <algorithm>
#include <cstdio>
#include <map>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include "../src/models/glimmer/attention_plan.h"
#include "../src/models/glimmer/drafter_tree.h"
#include "../src/models/glimmer/kv_copies.h"
#include "../src/models/glimmer/kv_pool.h"

static int bad = 0;
#define CHECK(...) do { if (!(__VA_ARGS__)) { printf("line %d: %s\n", __LINE__, #__VA_ARGS__); bad++; } } while (0)

static void pool() {
    gl::KvPool p;
    p.resize(4);
    const uint32_t a = p.take(), b = p.take(), c = p.take(), d = p.take();
    CHECK((std::set<uint32_t>{a, b, c, d}.size() == 4) && p.take() == gl::KvPool::NONE);
    p.share(a), p.drop(a);
    CHECK(p.free_pages() == 0 && p.owners(a) == 1);           // still held by the other owner
    p.drop(a);
    CHECK(p.free_pages() == 1 && p.take() == a);
    p.resize(2);                                             // a smaller pool: pages past its end are not given out again
    for (uint32_t q : {a, b, c, d}) p.drop(q);
    std::set<uint32_t> got;
    for (uint32_t q; (q = p.take()) != gl::KvPool::NONE;) got.insert(q);
    CHECK((got == std::set<uint32_t>{0, 1}));
    p.resize(4);                                             // and back: the pages set aside can be taken again
    for (uint32_t q; (q = p.take()) != gl::KvPool::NONE;) got.insert(q);
    CHECK(got.size() == 4);
}

// The entries of every block's list played as the kernels play them (stage 1 and 2 of kernels/attention.cuh: entries that go on with the sums of the one before, the
// same tile once per branch, a break in the middle of a sum), sums as text: "[a-b)" over key tiles, "(x y)" y folded into x. A row's text may depend on its position alone, whatever
// else is in the step and however the work is cut
static std::string fold(const std::string& x, const std::string& y) { return x.empty() ? y : y.empty() ? x : "(" + x + y + ")"; }   // a sum without a visible key changes no bit
struct Texts { std::map<std::pair<int, int>, std::string> all, half; };   // K/V head, token -> text; of a first half behind it
// front: the texts that another card's plan gave (KEYS_FRONT), kv0: this card's first head among theirs; out: this is that plan, its texts
static void folds(const gl::AttPlan& p, const std::vector<gl::AttRun>& runs, const gl::AttDims& d, bool global, const Texts* front = nullptr, int kv0 = 0, Texts* out = nullptr) {
    using namespace gl;
    const auto tok = att_tokens(runs, d, [](int, int, int) { return 0u; });
    auto first = [&](int pos) { return global ? 0 : std::max(0, pos - WINDOW + 1) / KT; };
    auto text = [](int a, int b) { return a < b ? "[" + std::to_string(a) + "-" + std::to_string(b) + ")" : std::string(); };
    std::map<std::pair<int, int>, std::pair<std::string, bool>> part;   // part, row tile of it -> text, open
    std::map<std::pair<int, int>, std::string> got, halves;    // K/V head, token
    const int W = UTILES, blocks = (int)p.off.size() - OFF_X;
    for (int b = 0; b < blocks; b++) for (int w = 0; w < W; w++) {
        std::string F, H;
        int sa = -1, sb = -1, pn = -1;                       // the sum: tiles [sa, sb) with visible keys; the next part
        for (int is = p.off[b]; is < p.off[b + 1]; is++) {
            const AttSeg& s = p.seg[is];
            const bool on = w >= s.w0 && w < s.w1 && w * 16 < s.nrow;
            CHECK(s.nrow <= W * 16);
            if (!(s.fold & GOES_ON)) pn = s.part, sa = sb = -1, F.clear();
            if (w * 16 >= s.nrow) continue;
            const int at = s.tok + (s.row0 + w * 16) / d.nh;
            const AttTok& k = tok[at];
            for (int tile = s.a; tile < s.b;) {
                auto goal = [&](int t) { return std::min(s.t1, global ? sum_end(t, s.st) : (t / s.st + 1) * s.st); };
                for (const int end = std::min(goal(tile), s.b); tile < end; tile++) if (on && tile >= first(k.pos) && tile <= k.pos / KT) {
                    if (tile >= s.pos / KT && s.last < 0 && !runs[k.win].br.empty()) CHECK(-1 - s.last == (k.tail & 255));   // its own branch's copy
                    CHECK(sa < 0 || sb == tile);
                    if (sa < 0) sa = tile;
                    sb = tile + 1;
                }
                if (tile < goal(tile - 1) || (s.fold & SAME_TILE)) break;   // the next entry goes on with it
                const bool again = (s.fold & 1) && (tile - 1) / s.st * s.st > s.t0, all = s.fold & 1, last = tile >= s.t1;
                bool open = false, hold = false, second = false;
                if (const int h = global ? half_of(s.st) : 0; h) {
                    const int base = (tile - 1) / s.st * s.st;
                    if (tile <= base + h) hold = !last, open = last && tile == base + h && (s.fold & 2); else second = s.t0 < base + h;
                }
                std::string v = text(sa, sb);
                if (second) v = fold(H, v);
                if (all && !hold && again) v = fold(F, v);
                if (hold) H = v; else if (all && !last) F = v; else if (s.part >= 0) part[{pn++, w}] = {v, open}; else got[{s.kv, at}] = v;
                if (!last) sa = sb = -1;
            }
        }
    }
    for (const AttSplit& s : p.split) {
        std::string all, H;
        bool open = false;
        const std::pair<int, int> key{s.kv, s.tok + s.row0 / d.nh};
        CHECK(!s.front || front);
        if (s.front) { all = front->all.at({kv0 + s.kv, key.second}); CHECK((s.front == 2) == (front->half.count({kv0 + s.kv, key.second}) > 0)); }
        if (s.front == 2) open = true, H = front->half.at({kv0 + s.kv, key.second});
        for (int i = 0; i < s.nparts + s.nparts2; i++) {
            const int e = i - s.nparts;
            auto [v, o] = part.at({e < 0 ? s.part + i : s.part2 + e, e < 0 ? s.w : s.w2});
            if (open) v = fold(H, v);
            open = o;
            if (open) H = v; else all = fold(all, v);
        }
        CHECK(!open || out);
        got[key] = all;
        if (open) halves[key] = H;
    }
    if (out) { *out = {got, halves}; return; }
    CHECK(got.size() == tok.size() * d.nk);
    for (const auto& [k, x] : got) {
        const int pos = tok[k.second].pos, st = seg_tiles(global, pos), half = global ? half_of(st) : 0;
        auto sum = [&](int a, int b) { return text(std::max(a, first(pos)), std::min(b, pos / KT + 1)); };
        std::string want;
        for (int b = first(pos) / st * st; b <= pos / KT; b += st) want = fold(want, half ? fold(sum(b, b + half), sum(b + half, b + st)) : sum(b, b + st));
        CHECK(x == want);
    }
}

// Three cards: the fronts of both K/V heads on one card, what is behind them by head on the others. segs: halves of segments of a front; most: key tiles with a copy
static int fronts(std::vector<gl::AttRun> runs, bool dec, int segs, int most = 1 << 30) {
    int n = 0;
    for (gl::AttRun& r : runs) r.front = segs, r.front_most = most, n += gl::front_tiles(r) > 0;
    Texts f;
    const gl::AttPlan a = gl::att_plan(runs, {32, 2, 16}, 82, true, true, gl::MAX_PARTS, gl::KEYS_FRONT);
    CHECK(a.parts <= gl::MAX_PARTS);
    folds(a, runs, {32, 2, 16}, true, nullptr, 0, &f);
    {   // as the engine asks for the fronts of a chunk (dec false), with so little room that units stay whole: every front is still written
        Texts g;
        const gl::AttPlan b = gl::att_plan(runs, {32, 2, 16}, 82, true, false, 400, gl::KEYS_FRONT);
        folds(b, runs, {32, 2, 16}, true, nullptr, 0, &g);
        CHECK(g.all == f.all && g.half == f.half && b.split.size() == a.split.size());   // (what folds in its block without a split is written nowhere)
    }
    for (const gl::AttSplit& s : a.split) CHECK(!s.front);
    for (const gl::AttSeg& s : a.seg) CHECK(s.t1 <= gl::front_tiles(runs[s.win]) && s.t1 <= most && (gl::front_tiles(runs[s.win]) + gl::PAGE_TILES - 1) / gl::PAGE_TILES * gl::PAGE_POS <= s.pos);   // full pages only
    for (int h = 0; h < 2; h++) {
        const gl::AttPlan b = gl::att_plan(runs, {16, 1, 16}, 82, true, dec, 6000, gl::KEYS_REST);
        CHECK(b.parts <= 6000);
        folds(b, runs, {16, 1, 16}, true, &f, h);
        size_t with = 0;
        for (const gl::AttSplit& s : b.split) with += s.front;
        CHECK(b.split.size() < 5000 && with >= f.all.size() / 2 && with <= f.all.size());
        size_t whole = 0; for (const gl::AttSplit& s : b.split) whole += s.front > 0;
        CHECK(whole * 2 == f.all.size());                     // every front is used, by the card of its head
        // prompt chunks: the same rows in two launches, cut anywhere: a piece takes the front of its run
        int T = 0; for (const gl::AttRun& r : runs) T += r.n;
        const bool tree = std::any_of(runs.begin(), runs.end(), [](const gl::AttRun& r) { return !r.br.empty(); });
        int bound = 0, made = 0;
        if (!tree) for (const gl::AttRun& r : runs) bound += gl::parts_behind(r, 2);
        for (int own : {T / 3, 2 * T / 3}) for (int q = 0; q < 2 && own && !tree; q++) {
            if (!q) made = 0;
            const int from = q ? own : 0, to = q ? T : own;
            std::vector<gl::AttRun> v;
            int at = 0;
            for (const gl::AttRun& r : runs) {
                const int lo = std::max(from, at), hi = std::min(to, at + r.n);
                if (lo < hi) v.push_back(r), v.back().win = v.size() - 1, v.back().pos = r.pos + lo - at, v.back().n = hi - lo, v.back().front_pos = r.pos;
                at += r.n;
            }
            Texts g;
            for (const auto& [k, x] : f.all) if (k.second >= from && k.second < to) g.all[{k.first, k.second - from}] = x;
            for (const auto& [k, x] : f.half) if (k.second >= from && k.second < to) g.half[{k.first, k.second - from}] = x;
            // room only for what the bound allows, of the first launch less what the second one may need: more parts than that would stop a server
            int need = 0, later = 0;
            for (const gl::AttRun& r : v) need += gl::parts_behind(r, 1);
            at = 0;
            for (const gl::AttRun& r : runs) {
                const int lo = std::max(own, at), hi = std::min(T, at + r.n);
                if (!q && lo < hi) { gl::AttRun x = r; x.pos = r.pos + lo - at, x.n = hi - lo, x.front_pos = r.pos, later += gl::parts_behind(x, 1); }
                at += r.n;
            }
            CHECK(need + later <= bound - made || q);
            const gl::AttPlan c = gl::att_plan(v, {16, 1, 16}, 82, true, dec, bound - made - later, gl::KEYS_REST);
            made += c.parts;
            CHECK(made + later <= bound);
            folds(c, v, {16, 1, 16}, true, &g, h);
        }
    }
    return n;
}
static void front_chunks() {
    {   // a front of 6 1/2 segments of 153 tiles leaves its last half as a part of its own
        gl::AttRun r{0, 0, 196000, 32};
        r.front = 13;
        const int st = gl::seg_tiles(true, r.pos);
        CHECK(gl::front_tiles(r) == 6 * gl::seg_tiles(true, r.pos + 31) + gl::half_of(st));
        r.front_most = 6 * st + 5;                            // not all copies are there: whole segments only
        CHECK(gl::front_tiles(r, st) == 6 * st);
    }
    {   // 128 SMs, a prompt behind 61,000 tokens, copies of 9 of its pages: whole fronts leave room for the parts behind them, these short ones do not. Asked with whole fronts only, the chunk threw
        const int segs = gl::att_set.segs, room = 3661;
        gl::att_set.segs = gl::segs_for(128);
        int fits = 0, not_short = 0;
        for (int halves = 2; halves <= gl::att_set.segs; halves += 2) {
            std::vector<gl::AttRun> v{{0, 0, 61000, 1536}};
            v[0].front = halves;
            if (!gl::fronts_fit(v, room)) continue;
            fits++, v[0].front_most = 9 * gl::PAGE_TILES;
            not_short += !gl::fronts_fit(v, room);
        }
        CHECK(fits && not_short);
        gl::att_set.segs = segs;
    }
    for (int segs : {2, 3, 11, 12, 13, 14, 15, 21, 39, 60}) {
        CHECK(fronts({{0, 0, 196000, 600}}, false, segs) && fronts({{0, 0, 196000, 2048}}, false, segs) && fronts({{0, 0, 24000, 2048}}, false, segs) && fronts({{0, 0, 350000, 16}, {1, 1, 100, 16}}, false, segs));
        CHECK(fronts({{0, 0, 60000, 900}, {1, 1, 0, 700}, {2, 2, 19000, 400}}, false, segs) == 2);
        CHECK(!fronts({{0, 0, 900, 600}}, false, segs));      // a history of less than two segments has no front
        {   // many conversations in a chunk, each with a front
            std::vector<gl::AttRun> v;
            for (int i = 0; i < 16; i++) v.push_back({(uint64_t)i, (uint64_t)i, 21000 + 11777 * i, 128});
            CHECK(fronts(v, false, segs) == 16);
        }
        for (int most : {0, 8, 150, 160, 1000}) fronts({{0, 0, 196000, 600}, {1, 1, 90000, 64}}, false, segs, most);   // copies of some pages only
    }
}

// The number of key segments by the SMs of a card: 20 for 82 SMs as it always was; the work of real steps is shared evenly, the rows' sums stay a
// matter of their position, and the pieces have room in a step's tables
static void segments() {
    using namespace gl;
    unsetenv("GLIMMER_SEGMENTS");
    att_switches(82);
    CHECK(att_set.segs == SEG_N);                             // an RTX 3090 keeps its texts
    att_switches(76);
    CHECK(att_set.segs == 19);
    setenv("GLIMMER_SEGMENTS", "20", 1), att_switches(76), unsetenv("GLIMMER_SEGMENTS");
    CHECK(att_set.segs == 20);                                // the way back
    att_set = {};
    std::mt19937 rnd(23);
    auto R = [&](int a, int b) { return a + (int)(rnd() % (unsigned)(b - a + 1)); };
    double mean[2] = {};
    int cards = 0;
    size_t most = 0;
    for (int sms = 60; sms <= 170; sms += sms < 90 ? 2 : 10, cards++) {
        double sum[2] = {};
        int n = 0;
        for (int rule = 0; rule < 2; rule++) {
            att_set.segs = rule ? segs_for(sms) : SEG_N, n = 0;
            for (int nk : {1, 2}) for (int H : {25000, 60000, 200000}) for (int rows : {8, 16, 32}) {
                const AttPlan p = att_plan({{0, 0, H, rows}}, {16 * nk, nk, 16}, sms, true, true, 2048);
                sum[rule] += p.most / (p.tiles / sms), n++;
            }
            mean[rule] += sum[rule] / n;
        }
        CHECK(sum[1] <= sum[0] + 1e-9 && sum[1] / n < 1.12);
        if (sms > 60 && sms <= 82) CHECK(sum[1] / n < 1.08);
        for (int run = 0; run < 12; run++) {                  // with the rule
            std::vector<AttRun> runs;
            for (int left = 64; left > 0;) { const int k = std::min(left, R(1, 24)); runs.push_back({(uint64_t)runs.size(), (uint64_t)runs.size(), R(0, 2) ? R(0, 60000) : R(0, 1000000), k}), left -= k; }
            for (int nk : {1, 2}) {
                const AttPlan p = att_plan(runs, {16 * nk, nk, 16}, sms, true, true, 2048);
                if (run < 2) folds(p, runs, {16 * nk, nk, 16}, true);
                most = std::max(most, p.seg.size());
                CHECK(p.parts <= 2048);
            }
        }
    }
    printf("key segments by SMs, 60 to 170: busiest SM over the mean %.2f, with 20 segments everywhere %.2f; at most %zu entries\n", mean[1] / cards, mean[0] / cards, most);
    att_set = {};
}

// every row of every K/V head sees each of its key tiles exactly once, in segments cut by its position alone, parts in key order
static void plan(const std::vector<gl::AttRun>& runs, bool global, bool dec, int cap) {
    const gl::AttDims d{32, 2, 16};
    const gl::AttPlan p = gl::att_plan(runs, d, 82, global, dec, cap);
    CHECK((int)p.off.size() == 82 + gl::OFF_X && p.parts <= cap);
    folds(p, runs, d, global);
    for (int grid : {82, 28, 1}) folds(gl::att_plan(runs, {16, 1, 16}, grid, global, dec, 2048), runs, {16, 1, 16}, global);   // a card with one K/V head
    std::map<std::tuple<int, int, int>, std::set<int>> tiles;   // (K/V head, token, row tile of the token) -> key tiles
    std::map<int, std::pair<int, int>> part_keys;            // part -> its key tiles
    for (const gl::AttSeg& s : p.seg) {
        CHECK(s.t0 < s.t1 && s.nrow <= gl::UROWS && s.nrow % 16 == 0);
        CHECK(s.a == s.t0 && s.b == s.t1 && !s.w0 && s.w1 == gl::UTILES && !(s.fold & (gl::GOES_ON | gl::SAME_TILE)));   // a chain: one entry
        CHECK(s.part >= 0 || !dec);
        for (int r = 0; r < s.nrow; r += 16) {
            const int tok = (s.row0 + r) / 16, pos = s.pos + tok;
            CHECK(s.st == gl::seg_tiles(global, pos));
            for (int t = s.t0; t < s.t1; t++) CHECK(tiles[{s.kv, s.tok + tok, 0}].insert(t).second);
        }
        CHECK(s.t0 % s.st == 0 || s.t0 % s.st == gl::half_of(s.st) || s.t0 == (global ? 0 : std::max(0, s.pos + s.row0 / 16 - gl::WINDOW + 1) / gl::KT));
        if (s.part >= 0)
            for (int t = s.t0, k = s.part; t < s.t1; k++) {
                const int e = s.fold & 1 ? s.t1 : std::min(s.t1, (t / s.st + 1) * s.st);
                CHECK(part_keys.emplace(k, std::make_pair(t, e)).second);
                t = e;
            }
    }
    int tok = 0;
    for (const gl::AttRun& r : runs)
        for (int i = 0; i < r.n; i++, tok++)
            for (int k = 0; k < 2; k++) {
                const auto& t = tiles[{k, tok, 0}];
                const int pos = r.pos + i, first = global ? 0 : std::max(0, pos - gl::WINDOW + 1) / gl::KT;
                for (int x = first; x <= pos / gl::KT; x++) CHECK(t.count(x));
            }
    for (const gl::AttSplit& s : p.split) {
        for (int i = 1; i < s.nparts; i++) CHECK(part_keys[s.part + i].first == part_keys[s.part + i - 1].second);
        CHECK(s.nparts >= 1 && part_keys.count(s.part + s.nparts - 1));
    }
}

// Trees of drafts beside chains: a row's parts hold every key tile it may see once, in key order, cut where the plan of a chain cuts them; tiles
// from the tree's first position on come from the copy of the row's own branch
static void trees() {
    std::mt19937 rnd(3);
    auto R = [&](int a, int b) { return a + (int)(rnd() % (unsigned)(b - a + 1)); };
    const gl::AttDims d{32, 2, 16};
    int with_front = 0;
    for (int run = 0; run < 2000; run++) {
        std::vector<gl::AttRun> runs;
        int ver = 1, total = 0;
        for (int k = R(1, 4); k > 0; k--) {
            gl::AttRun a{(uint64_t)runs.size(), (uint64_t)runs.size(), R(0, 2) ? R(0, 9000) : R(0, 300000), R(1, 16)};
            if (R(0, 4) && gl::seg_tiles(true, a.pos) == gl::seg_tiles(true, a.pos + 15)) {
                a.ver = ver;
                for (int i = 0; i < a.n; i++) {
                    const int q = !i ? -1 : R(0, 2) || ver > 23 ? i - 1 : R(0, i - 1);
                    a.at.push_back(i ? a.at[q] + 1 : a.pos);
                    if (!i || q != i - 1) a.br.push_back({i, 0}), ver += i > 0;
                    a.br.back().n++;
                }
            }
            total += a.n, runs.push_back(a);
        }
        for (bool global : {false, true}) {
            const gl::AttPlan p = gl::att_plan(runs, d, 82, global, true, 2048);
            CHECK((int)p.seg.size() <= gl::segs_of(64, 82) && (int)p.split.size() == 2 * total);
            folds(p, runs, d, global);
            const gl::AttPlan one = gl::att_plan(runs, {16, 1, 16}, 82, global, true, 2048);
            CHECK((int)one.seg.size() <= gl::segs_of(64, 82) && (int)one.split.size() == total && one.parts <= 2048);
            folds(one, runs, {16, 1, 16}, global);
            if (global) with_front += fronts(runs, true, R(2, 25), R(0, 3) ? 1 << 30 : R(0, 2000)) > 0;
            std::map<int, std::vector<std::tuple<int, int, int>>> part;   // part -> [(first tile, end, copy)] of its segments, and which rows of which run
            std::map<int, const gl::AttSeg*> from;
            const auto tok = gl::att_tokens(runs, d, [](int, int, int) { return 0u; });
            for (size_t i = 0; i < p.seg.size(); i++) {
                const gl::AttSeg& s = p.seg[i];
                if (s.fold & gl::GOES_ON) continue;
                size_t end = i + 1;                          // the entries of this run of tiles, on one block
                while (end < p.seg.size() && (p.seg[end].fold & gl::GOES_ON)) end++;
                CHECK(std::none_of(p.off.begin(), p.off.begin() + 83, [&](int o) { return o > (int)i && o < (int)end; }));
                CHECK(!(p.seg[end - 1].fold & gl::SAME_TILE) && p.seg[end - 1].b == s.t1 && s.a == s.t0);
                for (int w = 0; w * 16 < s.nrow; w++) {       // every row meets every tile up to its own position once, in order, those of the tail in its own copy
                    const gl::AttTok& k = tok[s.tok + s.row0 / 16 + w];
                    const int tail = s.pos / gl::KT, copy = k.tail & 255;
                    int want = s.t0;
                    for (size_t j = i; j < end; j++) {
                        const gl::AttSeg& e = p.seg[j];
                        CHECK(e.t0 == s.t0 && e.t1 == s.t1 && e.part == s.part && e.row0 == s.row0 && e.nrow == s.nrow && e.a < e.b);
                        CHECK(j == i || e.a == p.seg[j - 1].b - !!(p.seg[j - 1].fold & gl::SAME_TILE));
                        if (w < e.w0 || w >= e.w1) continue;
                        CHECK(e.a == want);
                        want = e.b;
                        CHECK(e.b - 1 < tail || runs[k.win].br.empty() || -1 - e.last == copy);
                    }
                    CHECK(want >= std::min(s.t1, k.pos / gl::KT + 1));
                }
                for (int t = s.t0, k = s.part; t < s.t1;) {
                    const int e = std::min(s.t1, (t / s.st + 1) * s.st);
                    part[k].push_back({t, e, 0}), from[k] = &s;
                    if (!(s.fold & 1)) k++;
                    t = e;
                }
            }
            for (const gl::AttSplit& s : p.split) {
                const int row = s.row0 / 16, at = s.tok + row;
                const gl::AttTok& k = tok[at];
                const gl::AttRun& u = runs[k.win];
                const int st = gl::seg_tiles(global, k.pos);
                int next = -1;
                bool folded = true;
                for (int i = 0; i < s.nparts + s.nparts2; i++) {
                    const int e = i - s.nparts, q = e < 0 ? s.part + i : s.part2 + e, w = e < 0 ? s.w : s.w2;
                    const gl::AttSeg& g = *from.at(q);
                    CHECK(g.kv == s.kv && g.win == k.win && g.row0 + w * 16 == s.row0 && s.row0 < g.row0 + g.nrow && g.st == st);
                    CHECK(folded || part[q].size() == 1);         // only the first part may hold several segments
                    for (const auto& [a, b, c] : part[q]) {
                        CHECK(next < 0 || a == next);
                        if (next < 0) CHECK(a == (global ? 0 : std::max(0, u.pos - gl::WINDOW + 1) / gl::KT) || (u.br.empty() && a <= std::max(0, k.pos - gl::WINDOW + 1) / gl::KT));
                        CHECK(next < 0 || a % st == 0 || a % st == gl::half_of(st));
                        next = b;
                    }
                    folded = false;
                }
                CHECK(next > k.pos / gl::KT);
            }
        }
    }
    CHECK(with_front > 500);
}

// Cards with other numbers of SMs (RTX 4060 Ti 34 .. RTX 5090 170, workstation cards 188): the plans of steps of up to 64 rows fit the step's tables, looked for uphill from random
// steps. With the 768 places that were enough for 82 SMs a 5090 had steps that failed with "attention plan larger than its table"
static void cards() {
    struct One { int pos, n; unsigned tree; };                // tree: 0, or the seed of its shape
    std::mt19937 rnd(5);
    auto R = [&](int a, int b) { return a + (int)(rnd() % (unsigned)(b - a + 1)); };
    auto segments = [&](const std::vector<One>& v, int grid) {
        std::vector<gl::AttRun> runs;
        int ver = 1, rows = 0;
        for (const One& x : v) {
            gl::AttRun a{(uint64_t)runs.size(), (uint64_t)runs.size(), x.pos, x.n};
            if (x.tree && gl::seg_tiles(true, a.pos) == gl::seg_tiles(true, a.pos + 15)) {
                std::mt19937 r(x.tree);
                a.ver = ver;
                for (int i = 0; i < a.n; i++) {
                    const int q = !i ? -1 : r() % 3 || ver > 23 ? i - 1 : (int)(r() % i);
                    a.at.push_back(i ? a.at[q] + 1 : a.pos);
                    if (!i || q != i - 1) a.br.push_back({i, 0}), ver += i > 0;
                    a.br.back().n++;
                }
            }
            rows += x.n, runs.push_back(a);
        }
        size_t most = 0;
        for (int nk : {1, 2}) for (bool global : {false, true}) {
            const gl::AttPlan p = gl::att_plan(runs, {16 * nk, nk, 16}, grid, global, true, gl::MAX_PARTS);
            CHECK((int)p.off.size() == grid + gl::OFF_X && (int)p.split.size() == rows * nk && p.parts <= gl::MAX_PARTS);
            most = std::max(most, p.seg.size());
        }
        return most;
    };
    for (int grid : {34, 76, 82, 84, 128, 170, 188}) for (bool rule : {true, false}) {   // key segments by the SMs, the default, and 20 as before
        if (!rule && grid == 82) continue;
        gl::att_set.segs = rule ? gl::segs_for(grid) : gl::SEG_N;
        size_t top = 0;
        for (int start = 0; start < 3; start++) {
            const int deep = start == 0 ? 1000000 : start == 1 ? 260000 : 30000;
            std::vector<One> s;
            for (int left = 64; left > 0;) { const int n = std::min(left, R(1, 16)); s.push_back({R(0, deep), n, R(0, 1) * (unsigned)R(1, 1 << 20)}); left -= n; }
            size_t now = segments(s, grid);
            for (int i = 0; i < (grid == 170 ? 700 : 100); i++) {
                std::vector<One> t = s;
                One& x = t[rnd() % t.size()];
                const int what = R(0, 2);
                if (what == 0) x.pos = R(0, deep);
                else if (what == 1) x.tree = x.tree ? 0 : R(1, 1 << 20);
                else if (x.n > 1) { const int k = R(1, x.n - 1); x.n -= k; t.push_back({R(0, deep), k, R(0, 1) * (unsigned)R(1, 1 << 20)}); }
                const size_t m = segments(t, grid);
                if (m >= now) now = m, s = t;
            }
            top = std::max(top, now);
        }
        CHECK((int)top <= gl::segs_of(64, grid));
        if (grid == 170 && rule) CHECK(top > 768);            // the search is good enough to find what did not fit once
        printf("%3d SMs, %2d key segments: a step of 64 rows with trees has at most %zu entries found, room for %d\n", grid, gl::att_set.segs, top, gl::segs_of(64, grid));
    }
    gl::att_set = {};
}

// stretches: owners and contents follow their pages, whatever is in the way
static void stretches() {
    std::mt19937 r(1);
    for (int run = 0; run < 300; run++) {
        gl::KvPool p;
        const uint32_t N = 20 + r() % 200;
        p.resize(N);
        std::vector<int> what(N, -1);                        // contents of the pages
        std::vector<std::pair<uint32_t, int>> own;           // one entry per owner: page, contents
        for (int i = 0; i < 400; i++) {
            const uint32_t k = r() % 10;
            if (k < 5) { const uint32_t q = p.take(); if (q != gl::KvPool::NONE) what[q] = i, own.push_back({q, i}); }
            else if (k < 6 && !own.empty()) { const auto o = own[r() % own.size()]; p.share(o.first), own.push_back(o); }
            else if (k < 8 && !own.empty()) { const size_t j = r() % own.size(); p.drop(own[j].first), own.erase(own.begin() + j); }
            else if (const uint32_t n = r() % (N / 2) + 1; k == 8 && p.free_pages() >= n) {
                uint32_t used = 0;
                const uint32_t had = p.free_pages(), first = p.stretch(n, used);
                CHECK(first != gl::KvPool::NONE && first + n <= N);
                uint32_t c = 0;
                for (uint32_t q = first; q < first + n; q++) c += p.owners(q) > 0;
                CHECK(c == used);
                for (uint32_t q = first; q < first + n; q++) if (p.owners(q)) {
                    const uint32_t t = p.take_outside(first, n);
                    CHECK(t != gl::KvPool::NONE && (t < first || t >= first + n));
                    what[t] = what[q], p.move(q, t);
                    for (auto& o : own) if (o.first == q) o.first = t;
                }
                p.take_stretch(first, n);
                for (uint32_t q = first; q < first + n; q++) what[q] = -2;
                CHECK(p.free_pages() == had - n);
                for (uint32_t q = first; q < first + n; q++) p.drop(q);
                CHECK(p.free_pages() == had);
            }
            for (const auto& o : own) CHECK(what[o.first] == o.second && p.owners(o.first) == std::count_if(own.begin(), own.end(), [&](const auto& x) { return x.first == o.first; }));
        }
    }
}

// Copies of full pages on another card: conversations grow, share, are cut back and rewritten, pages move, the memory of the copies shrinks and grows. A copy that is
// found holds what the page holds now, and no two copies of a step have one place
static void copies() {
    std::mt19937 r(11);
    long found = 0, made = 0, full = 0, swept = 0;
    {
        gl::KvCopies q;
        q.resize(3), q.next_step();
        CHECK(q.place(0, 7, 1) == 0 && q.place(1, 7, 1) == 1);   // the lowest places first: a smaller area loses as little as it can
        q.resize(5);
        CHECK(q.place(0, 9, 1) == 2 && q.place(0, 11, 1) == 3 && q.place(0, 12, 1) == 4 && q.place(0, 13, 1) == gl::KvCopies::NONE);
        q.resize(2);
        CHECK(q.find(0, 7, 1) == 0 && q.find(1, 7, 1) == 1 && q.find(0, 9, 1) == gl::KvCopies::NONE && q.find(0, 7, 2) == gl::KvCopies::NONE && !q.unused());
        q.next_step(), q.find(0, 7, 1);
        CHECK(q.place(0, 20, 1) == 1 && q.find(1, 7, 1) == gl::KvCopies::NONE);   // the one this step does not use goes
    }
    for (int run = 0; run < 200; run++) {
        gl::KvPool p[2];
        gl::KvCopies q;
        const uint32_t N = 30 + r() % 100, M = 4 + r() % 40;
        std::vector<long> page[2], copy(M, -1);              // contents
        for (int h = 0; h < 2; h++) p[h].resize(N), page[h].assign(N, -1);
        q.resize(M);
        struct Conv { std::vector<uint32_t> pages[2]; int n = 0; };
        std::vector<Conv> c(4);
        long text = 0;
        for (int step = 0; step < 300; step++) {
            Conv& x = c[r() % c.size()];
            const uint32_t k = r() % 14;
            if (k == 0) { for (int h = 0; h < 2; h++) { for (uint32_t i : x.pages[h]) p[h].drop(i); x.pages[h].clear(); } x.n = 0; }
            else if (k == 1 && x.n) x.n = (int)(r() % (uint32_t)x.n);   // a turn taken back: its pages stay and are written again
            else if (k == 2) {                                // a branch: shares the full pages
                Conv& y = c[r() % c.size()];
                if (&y != &x && y.pages[0].empty()) { for (int h = 0; h < 2; h++) for (int i = 0; i < x.n / 512; i++) p[h].share(x.pages[h][i]), y.pages[h].push_back(x.pages[h][i]); y.n = x.n / 512 * 512; }
            } else if (k == 3) q.resize(1 + r() % M);          // another program takes memory of that card, or gives it back
            else if (k == 4) {                                // a stretch of the pool is cleared: pages move
                const int h = r() % 2;
                const uint32_t n = 1 + r() % 8, first = r() % (N - n);
                if (p[h].free_pages() >= n) for (uint32_t i = first; i < first + n; i++) if (p[h].owners(i)) {
                    const uint32_t t = p[h].take_outside(first, n);
                    page[h][t] = page[h][i], p[h].move(i, t);
                    for (Conv& y : c) for (uint32_t& z : y.pages[h]) if (z == i) z = t;
                }
            }
            // a step: rows [n, n + m) are written, after that the pages before them may be read from copies
            const int m = 1 + (int)(r() % 900), need = (x.n + m + 511) / 512;
            bool room = true;
            for (int h = 0; h < 2; h++) {
                for (int i = x.n / 512; i < (int)x.pages[h].size() && room; i++) if (p[h].owners(x.pages[h][i]) > 1) { const uint32_t t = p[h].take(); if (t == gl::KvPool::NONE) room = false; else page[h][t] = page[h][x.pages[h][i]], p[h].drop(x.pages[h][i]), x.pages[h][i] = t; }
                while (room && (int)x.pages[h].size() < need) { const uint32_t t = p[h].take(); if (t == gl::KvPool::NONE) room = false; else x.pages[h].push_back(t); }
            }
            if (!room) { full++; continue; }
            q.next_step();
            if (!q.unused()) q.sweep(p[0], p[1]), swept += q.unused();
            std::set<uint32_t> used;
            for (int h = 0; h < 2; h++) {
                for (int i = 0; i < x.n / 512; i++) {
                    const uint32_t g = x.pages[h][i], v = p[h].version(g);
                    uint32_t at = q.find(h, g, v);
                    if (at != gl::KvCopies::NONE) { found++; CHECK(copy[at] == page[h][g]); }
                    else if ((at = q.place(h, g, v)) != gl::KvCopies::NONE) made++, copy[at] = page[h][g];
                    if (at != gl::KvCopies::NONE) CHECK(at < q.size() && used.insert(at).second);
                }
                CHECK(used.size() + q.unused() <= q.size());
                for (int i = x.n / 512; i < need; i++) p[h].written(x.pages[h][i]), page[h][x.pages[h][i]] = ++text;
            }
            x.n += m;
        }
    }
    CHECK(found > 10000 && made > 1000 && full > 100 && swept > 1000);
}

// Trees grown from random tables: rows in a valid order, probabilities that fall along a path, branches and depth within their limits, copies only behind
// the drafter's last place and only on the path that is the copy
static void drafts() {
    std::mt19937 rnd(5);
    auto R = [&](int a, int b) { return a + (int)(rnd() % (unsigned)(b - a + 1)); };
    long deep = 0;
    for (int run = 0; run < 3000; run++) {
        gl::Choices c;
        const bool sure = R(0, 1);
        for (int j = 0; j < gl::DRAFTS; j++) for (int k = 0; k < gl::CANDS; k++) c.id[j][k] = 100 * j + k;
        for (float& x : c.first) x = R(0, 60) * 0.1f;
        for (auto& p : c.next) for (auto& q : p) for (float& x : q) x = R(0, 60) * 0.1f;
        if (sure) { c.first[3] = 30.f; for (auto& p : c.next) p[3][3] = 30.f; }   // the path 3, 103, 203, ..
        std::vector<int> copy;
        for (int i = R(0, 80); i > 0; i--) { const int d = (int)copy.size(); copy.push_back(d < gl::DRAFTS ? 100 * d + (R(0, 60) ? 3 : 4) : 5000 + d); }
        const int depth = R(0, 63), branches = R(1, 8), most = R(1, 64);
        gl::DraftTree t(c, R(0, 1) * 0.8f, run, R(0, 100000), depth, branches, copy.data(), (int)copy.size());
        gl::grow_trees({&t}, 1, most, 1, R(0, 200));
        std::vector<int> tok, parent, at{0};
        int deepest = 0, chains = 1, most_deep = 1;
        t.rows(7, tok, parent, deepest);
        CHECK(tok.size() == t.nodes.size() + 1 && (int)tok.size() <= most && tok[0] == 7 && parent[0] == -1);
        for (size_t i = 1; i < tok.size(); i++) {
            CHECK(parent[i] >= 0 && parent[i] < (int)i);
            chains += parent[i] != (int)i - 1, at.push_back(at[parent[i]] + 1), most_deep = std::max(most_deep, at[i] + 1);
            for (size_t k = 1; k < i; k++) CHECK(parent[k] != parent[i] || tok[k] != tok[i]);   // no row twice
            if (at[i] <= gl::DRAFTS) CHECK(tok[i] / 100 == at[i] - 1);
            else {
                deep++;
                bool same = true;
                for (int r = (int)i; r > 0; r = parent[r]) same &= copy[at[r] - 1] == tok[r];
                CHECK(same && at[i] <= (int)copy.size());
            }
        }
        CHECK(deepest == most_deep && deepest <= depth + 1 && chains <= branches);
        for (const gl::DraftNode& n : t.nodes) CHECK(n.p > 0.f && n.p <= (n.parent < 0 ? 1.f : t.nodes[n.parent].p));
    }
    CHECK(deep > 1000);
}

// The drafter's pass: its blocks fit 64 rows, its attention plan the tables, for all cards and shares of the eight K/V heads; every conversation is in one pass up to twelve when they are packed
static void passes() {
    using namespace gl;
    for (int pack : {0, 1}) for (int n = 1; n <= 32; n++) {
        const int B = block_rows(n, pack), most = PASS_ROWS / B;
        CHECK(B >= 5 && B <= DRAFTS + 1 && (n + most - 1) / most == (n <= 8 || (pack && n <= 12) ? 1 : (n + 7) / 8));
        if (!pack && n > 5) CHECK(B == 8);
        for (int sms : {48, 60, 82, 128, 170}) for (int nk : {8, 4, 3, 2}) for (int pos : {1, 700, 2047, 5000, 150001}) {
            const int blocks = std::min(n, most);
            std::vector<AttRun> v;
            for (int i = 0; i < blocks; i++) v.push_back({0, 0, pos + 37 * i, B, true});
            const AttPlan p = att_plan(v, {4 * nk, nk, 4}, sms, false, nk == 8, MAX_PARTS);
            CHECK((int)p.seg.size() <= segs_of(64, sms) && (int)p.split.size() <= 2 * pass_table(blocks) && p.parts <= MAX_PARTS);
            int rows = 0;                                     // of the split units; one card splits all: every query row of the pass is there once
            for (const AttSplit& s : p.split) rows += s.nrow;
            CHECK(nk == 8 ? rows == blocks * B * 4 * nk : rows <= blocks * B * 4 * nk);
        }
    }
    // without the switch the buffers and the prices are those of before it, to the last bit
    CHECK(draft_pack || (pass_blocks == 8 && pass_table(pass_blocks) == 64));
    const int was = draft_pack;
    for (int on : {0, 1}) for (const StepPrice& p : STEP_PRICE) for (int n = 1; n <= 32; n++) for (int r = 1; r <= 64; r++) {
        draft_pack = on;
        const double v = p.verify[std::min(16, (r + 3) / 4)], two = v + n / 8 * p.draft[8] + p.draft[n % 8] + p.depth * r * 41.3;
        CHECK(on && n >= 9 && n <= 12 ? step_ms(r, n, 41.3, p) < two : step_ms(r, n, 41.3, p) == two);
    }
    draft_pack = was;
}
// The memory of a pool: the card without global pages has the window rings of every slot (review 3: rounded down to chunks the last of 16 slots had none)
static void memory() {
    const uint64_t page = gl::PAGE_B, chunk = 64u << 20;
    for (int rings : {78, 93}) for (int slots = 1; slots <= 32; slots++) CHECK(gl::pool_mapped((uint64_t)slots * rings * page, page, chunk, false) / page == (uint64_t)slots * rings);
    std::mt19937_64 r(3);
    for (int i = 0; i < 20000; i++) {
        const uint64_t bytes = r() % (20ull << 30), m = gl::pool_mapped(bytes, page, chunk, true);
        CHECK(m <= bytes && bytes - m < chunk && m % chunk == 0);
        const double had = (double)m, least = had * (double)(r() % 1000) / 1000., missing = (double)(r() % (4ull << 30));
        const uint64_t k = gl::pool_stays(least, had, missing, chunk);
        CHECK(k % chunk == 0 && (double)k >= least && k <= m && ((double)k <= least + chunk || had - (double)k >= missing - chunk));
    }
}

int main() {
    pool(), stretches(), copies(), trees(), front_chunks(), cards(), drafts(), passes(), memory(), segments();
    gl::att_set.shared = false, trees(), gl::att_set = {};    // GLIMMER_SHARED_KEYS=0
    const std::vector<std::vector<gl::AttRun>> steps = {
        {{0, 0, 5000, 16}}, {{0, 0, 0, 1}}, {{0, 0, 200000, 16}, {1, 1, 90000, 9}, {2, 2, 37, 3}}, {{0, 0, 60000, 600}}, {{0, 0, 81900, 2048}},
        {{0, 0, 1 << 19, 1000}, {1, 1, 400, 1000}, {2, 2, 10239, 48}},
        {{0, 0, 19190, 16}}, {{0, 0, 20470, 64}}, {{0, 0, 60000, 24}}, {{0, 0, 196000, 32}}, {{0, 0, 196000, 8}, {1, 1, 21000, 8}}};
    for (const auto& s : steps)
        for (bool global : {false, true}) {
            int n = 0;
            for (const auto& r : s) n += r.n;
            for (int cap : {2048, 100}) {
                plan(s, global, false, cap);
                if (n <= 160) plan(s, global, true, cap);
            }
        }
    printf(bad ? "%d checks failed\n" : "all checks passed\n", bad);
    return bad ? 1 : 0;
}
