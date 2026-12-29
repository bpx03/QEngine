// Attention of Muse Glimmer 1.5: K/V layouts and the work plan of one launch (kernels/attention.cuh). Host code, no CUDA.
//
// K/V rows lie in tiles of 64 keys, one K/V head of one layer; tile = position / 64.
//   T8, window layers, INT8, 17,024 B:  K 8,192 | V 8,192 | K scales 64 x {S, -MAGIC S} fp32 | V scales 64 x 256 S fp16
//       K, dim d = 32 G + 16 b + 4 t + e:  key * 128 + ((G >> 1) ^ (key & 1)) * 64 + t * 16 + (G & 1) * 8 + b * 4 + e
//       V, key = 16 q + 8 h + 2 t + e:     (d * 4 + t) * 16 + q * 4 + 2 h + e
//       V scales, key = 8 j + 2 t + e: place 16 t + 2 j + e; K scales in key order
//       = the fragments of the tensor operations: the kernel copies a tile to shared memory as it is
//   T16, window layers of GLIMMER_KV=16, BF16, 32,768 B: K 16,384 | V 16,384, both as the fragments of the fp16 tensor operations (k16_at, v16_at)
//   T4, global layers (GLIMMER_KV=4: window layers too), 4-bit, 10,240 B: K codes 4,096 | V codes 4,096 | K records 1,024 | V records 1,024
//       codes: byte key * 64 + t * 16 + G * 4 + e = dim 32 G + 4 t + e (low nibble), 32 G + 16 + 4 t + e (high)
//       record of a key: a word per group G of 32 dims: m (13 bits) | 3 bits of the row's scale S | c << 16;
//       INT8 value of a code n = (n m + c) >> 8 = (n + offset) * scale / S to 1/16 of a step. Same size as the published
//       fp16 scale and offset per group. GLIMMER_KV=16 keeps those themselves: scale | offset << 16
// Which format a layer has: kv_form.h.
// All K/V memory of a card is one pool of pages of PAGE_B bytes, addressed by number:
//   global page: 512 positions of one conversation and one K/V head, [global layer][8 tiles T4]; found by pt[K/V head][position / 512]
//   ring page:   one window layer and K/V head of a conversation, [64 tiles T8] = 4,096 positions (a chunk of up to 2,048 tokens is
//                written in place; up to 2,048 tokens can be taken back); found by rt[window layer * 2 + K/V head]. In the other formats a ring has
//                two pages (T16), or 13 rings share 8 of them (T4): ring_page, ring_byte in kv_form.h
//
// A step's tokens come in runs (consecutive tokens of one conversation). Rows of a K/V head = (token of the run, query
// head), 16 to a row tile. Unit = up to 192 rows of one run and K/V head: what one SM can hold.
//
// Same bits alone and in a batch, in a prompt chunk and in a decode step: the keys of a row are cut into segments that depend on
// the row's own position only (seg_tiles). The sum of a segment starts at zero and is rounded to fp16 (mean of V, with its
// maximum and weight); segments are folded in key order, every step rounded to fp16. So a unit may be computed by one block
// (folding in place), or its segments by many (each leaves a "part"; the kernel folds them behind a grid barrier).
// Long segments have two halves, each a sum of its own; the halves fold first. A card with both K/V heads has work enough to cut
// between segments, a card with one of them cuts at the halves: the bits do not depend on it.
//
// Three cards, long histories: the card without conversations has copies of their oldest pages and computes the beginning of a row's fold, its front: the
// first AttRun::front halves of segments, folded from left to right as far as they go. The card with the conversation starts from it and folds its own segments
// behind. That is the same chain of folds, so the bits stay. A front that ends with a first half is handed over in two pieces: the fold before, and that half.
//
// A tree of drafts: rows of a run at any position behind its first one, in branches (chains of rows). All rows have the same keys up to the run's
// first position; from the tile of that position on (its tail, one or two tiles) a branch has private copies, in which its ancestors lie at their
// true positions. So every row sees the tiles it would see in a chain, and has the same bits. Two ways, in global layers the plan takes the shorter one: rows of all
// branches stay together, and a tile of the tail comes once per branch, for its rows (pieces that carry the sums on, GOES_ON); or the segments before the
// tail's are shared and the last ones are computed branch by branch, on blocks that would be idle.
#pragma once
#include <functional>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <queue>
#include <utility>
#include <vector>
#include "kv_form.h"

namespace gl {

constexpr int HD = 128, KT = 64, WINDOW = 2048;
constexpr int PAGE_POS = PAGE_TILES * KT, RING_POS = RING_TILES * KT, PT_N = 2048;   // positions of a page, of a ring; pages of the longest conversation
GL_HD constexpr int k16_at(int key, int dim) { return ((((key >> 3) * 8 + (dim >> 4)) * 2 + (dim >> 3 & 1)) * 8 + (key & 7)) * 16 + (dim & 7) * 2; }   // T16: byte of a value of K; of V, behind the 16,384 of K
GL_HD constexpr int v16_at(int key, int dim) { return ((((dim >> 3) * 4 + (key >> 4)) * 2 + (key >> 3 & 1)) * 8 + (dim & 7)) * 16 + (key & 7) * 2; }
GL_HD constexpr int rec_at(int key) { return ((key >> 1) & 3) * 16 + (key >> 3) * 2 + (key & 1); }   // place of a key's scales
constexpr int UTILES = 12, UROWS = UTILES * 16;              // row tiles and rows of a unit: a block's warps
constexpr int PART_O = UROWS * 8, PART_B = PART_O + UROWS * HD * 2;   // a part: UROWS x {max, sum}, then fp16 rows

constexpr int FOLD_TH = UTILES * 32;                         // threads of a block
inline size_t fold_bytes(int blocks) { return (size_t)blocks * (2 * PART_B + 2 * FOLD_TH * 16); }   // AttP::fold, by block: values of the segments so far, of a first half;
                                                             // by thread the maxima and weights of the half, of the segments

struct AttDims {                                             // query and K/V heads of this card
    int nq, nk;                                              // rows of a token: q [nq], k [nk], v [nk], gate [nq], 128 values each
    int nh;                                                  // query heads of a K/V head, even: k * nh .. use K/V head k. nq = 0: K and V are only stored
};
struct AttTok { uint64_t win; uint32_t page[2]; int pos, idx, rt, tail; };  // ring table; pages of its position by K/V head; index in its run; row tile where the run starts; tail_word
struct AttSeg {                                              // some key tiles of a unit. 64 bytes: read behind a grid barrier
    uint64_t win, pt;                                        // the conversation's tables rt and pt (uint32, device memory)
    int rt, row0;                                            // first row tile, first row in the run
    int tok, pos, t0, t1;                                    // the run's first token in the step and its position; key tiles
    int part;                                                // first part, -1: a whole unit (its rows are written at once)
    int last;                                                // >= 0: all rows see keys up to this one; else a row sees those up to its own position, and
                                                             // tiles from pos / KT on lie in private copy -1 - last (0: the conversation's own)
    int a, b;                                                // the tiles of this entry. More than one entry for t0 .. t1: a tree whose branches share the block
    uint16_t st;                                             // tiles of a segment
    uint8_t nrow, kv;                                        // rows; K/V head
    uint8_t fold;                                            // & 1: into one part (whole segments from the unit's first on), else one part per segment;
                                                             // & 2: the unit goes on behind t1; GOES_ON, SAME_TILE
    uint8_t w0, w1, pad;                                     // the unit's row tiles that see the tiles
};
constexpr int GOES_ON = 4, SAME_TILE = 8;                    // AttSeg::fold: rows and sums of the entry before; the next entry holds the same tile for other rows
// a row tile of a split unit: first row in the run, rows; its parts in key order: it is the w-th of theirs. In a tree: of the shared unit, then of its branch
// front: the fold of its first segments comes from another card; 2: and behind it a first half
struct AttSplit { int kv, row0, nrow, tok, part, nparts, w, part2, nparts2, w2, front, pad; };
static_assert(sizeof(AttTok) == 32 && sizeof(AttSeg) == 64 && sizeof(AttSplit) == 48, "device layouts");
constexpr int OFF_X = 4;                                     // AttPlan::off: entries beyond the blocks': end of the last one, splits, tokens, rows stored twice
constexpr int TAIL_TILES = 2;                                // a tail: positions pos .. pos + 63 at most
// a private copy, one K/V head: window layers, then global ones. A window tile has a place of T8_B bytes, or of T16_B where the formats are wide
GL_HD constexpr size_t tail_place(bool wide) { return wide ? T16_B : T8_B; }
GL_HD constexpr size_t tail_bytes(bool wide) { return (size_t)TAIL_TILES * (WINDOW_LAYERS * tail_place(wide) + GLOBAL_LAYERS * T4_B); }
constexpr size_t TAIL_KV_B = tail_bytes(false);
GL_HD constexpr int tail_word(int copy, int tile) { return copy ? copy | tile << 8 : 0; }   // where a row's K and V go: 0: the conversation's own tiles

struct AttBranch { int row, n; };                            // rows [row, row + n) of a run, at consecutive positions
struct AttRun {
    uint64_t win, pt;
    int pos, n;
    bool open = false;                                       // every row sees the whole run (the drafter's block)
    std::vector<int> at = {};                                // a tree: position of every row; nh = 16, all positions with the same seg_tiles
    std::vector<AttBranch> br = {};                          // its branches; the first one has the conversation's own tiles, branch b private copy ver + b - 1
    int ver = 0;
    int front = 0, front_most = 1 << 30;                     // global layers: so many halves of the first segments are another card's work, within so many first key tiles (what it has copies of)
    int front_pos = -1;                                      // a piece of a run: the position of the whole run, from which card 1 counts too. -1: pos
};
constexpr int FRONT_B = 256 * 16 + 8 * 16;                   // the front of a token's 16 query heads: fp16 rows in the order of the kernel's threads, {max, sum} of two rows by group
enum { KEYS_ALL, KEYS_FRONT, KEYS_REST };                     // the keys that a plan covers: all; the fronts of its runs; what is behind them
struct AttPlan {
    std::vector<int> off;                                    // [grid + 1] segments of block b; then: splits, tokens, 0 (OFF_X)
    std::vector<AttSeg> seg;
    std::vector<AttSplit> split;
    int parts = 0, rowtiles = 0, urt = 0;                    // row tiles per K/V head; row tiles of a unit
    double tiles = 0, most = 0;                              // cost in tiles of a full unit: in all, of the busiest block
};

inline int row_tiles(int n, int nh) { return (n * nh + 15) / 16; }
constexpr int MAX_PARTS = 2048;                               // of an attention launch, PART_B each
// Room for the segments of a plan in a step's tables (step.cuh). More SMs cut the work into more pieces: a step of up to 64 rows (88 units of up to 20 key segments, most of them in one
// piece) had 489 of them on 82 SMs, 754 on 128, 944 on 170 at most (tests/glimmer_pool_unit.cpp). The tables of all cards have one layout, that of the most SMs
inline int segs_of(int rows, int sms) { return rows <= 64 ? 8 * std::max(96, sms) : 2 * rows + MAX_PARTS; }
// tiles of a key segment for the row of position pos (nothing else may enter here). Window: small, for decode steps of 33 tiles; global: up to 20 segments; a decode step's
// 16 rows x 2 K/V heads in units of 8 rows make 80 pieces for the 82 SMs of a card
constexpr int SEG_WIN = 4, SEG_MIN = 8, SEG_N = 20, SEG_HALVES = 16;   // halves from segments of 16 tiles on: histories of 19,200 positions
// Switches, read at the start (att_switches) and the same for all cards of a run
struct AttSet {
    int segs = SEG_N;                                        // key segments of a global layer, by default segs_for: other numbers give other bits
    bool shared = true;                                      // the branches of a tree share the keys in front of the drafts. false: each its whole last segment
};
inline AttSet att_set;
inline int seg_tiles(bool global, int pos) { return global ? std::max(SEG_MIN, (pos / KT + att_set.segs) / att_set.segs) : SEG_WIN; }
// Segments for a card's SMs: four pieces of each (above) fill it, 20 for 82 SMs. With 20 of them on 60 to 76 SMs the busiest SM has up to twice the mean
inline int segs_for(int sms) { return std::clamp(sms / 4, 10, 48); }
inline void att_switches(int sms) {                          // sms: the fewest of a card with K/V heads: all cards cut the keys in the same way
    att_set = {}, att_set.segs = segs_for(sms);
    if (const char* e = getenv("GLIMMER_SEGMENTS")) if (strcmp(e, "auto")) att_set.segs = std::clamp(atoi(e), 8, 48);   // 20: as every card had it before. Changes bits
    if (const char* e = getenv("GLIMMER_SHARED_KEYS")) att_set.shared = atoi(e) != 0;
}
GL_HD constexpr int half_of(int st) { return st >= SEG_HALVES ? st / 2 : 0; }   // tiles of a segment's first half, 0: no halves
// the end of what is summed from tile t on: a half, or a segment without halves
GL_HD constexpr int sum_end(int t, int st) { const int b = t / st * st, h = half_of(st); return h && t < b + h ? b + h : b + st; }
// parts that a run of tiles leaves: its halves of one segment fold in the block
inline int parts_of(int t0, int t1, int st, bool fold) { return fold ? 1 : (t1 - 1) / st - t0 / st + 1; }
// cost of a key tile by the row tiles (warps) at work on it, in tiles of a full unit (measured: att_bench)
constexpr double TAIL_COST = 0.6;                            // of a tail's tile for one branch
inline double tile_cost(int rt) { return rt > 8 ? 0.7 + 0.025 * rt : rt > 4 ? 0.5 + 0.025 * rt : 0.55; }

// Key tiles of the front of a run's rows with segments of st tiles: whole segments, a half behind them where segments have halves
inline int front_tiles(const AttRun& r, int st) {
    const int most = std::min(r.front_most / st, (r.front_pos < 0 ? r.pos : r.front_pos) / KT / st - 1), whole = r.front / 2;
    if (whole >= most || most < 1) return std::max(0, most) * st;
    return whole * st + (whole && r.front % 2 ? half_of(st) : 0);
}
// ... of all its rows, the most: the copies that another card needs. They lie before the run's first position by a segment at least: full pages
inline int front_tiles(const AttRun& r) {
    int most = 0;
    for (int st = seg_tiles(true, r.pos); r.front && st <= seg_tiles(true, r.pos + r.n - 1); st++) most = std::max(most, front_tiles(r, st));
    return most;
}

// At least as many parts as the rows of a run must have behind their fronts (KEYS_REST, nh = 16, units of UTILES tokens), in one launch or shared out over so many: a plan with this
// room, summed over its runs, keeps to it. A run is cut at its units, twice where its segments grow and where the launches part; every segment of a unit has a part of its own
inline int parts_behind(const AttRun& r, int launches) {
    const int st = seg_tiles(true, r.pos), last = seg_tiles(true, r.pos + r.n - 1), units = r.n / UTILES + launches + 2 * (last - st);
    int least = 1 << 30;
    for (int s = st; s <= last; s++) least = std::min(least, front_tiles(r, s) / s);
    return units * ((r.pos + r.n - 1) / KT / st - least + 1);
}
// Room for the parts behind the fronts of a chunk? To be asked again when copies are missing (front_most): a shorter front leaves more segments to the other cards
inline bool fronts_fit(const std::vector<AttRun>& v, int room) {
    long n = 0;
    for (const AttRun& r : v) n += parts_behind(r, 2);
    return n <= room;
}

// dec: every unit goes through the merge, whose last stage writes the INT8 rows
// max_parts: room for parts; units that would need more stay whole.
// keys: a front ends at least one whole segment before that of the run's first row: a tree needs a part that all its rows share to take the front over
inline AttPlan att_plan(const std::vector<AttRun>& runs, const AttDims& d, int grid, bool global, bool dec, int max_parts, int keys = KEYS_ALL) {
    if (!global) keys = KEYS_ALL;
    auto front_of = [&](const AttRun& r, int st) { return keys == KEYS_ALL ? 0 : front_tiles(r, st); };
    AttPlan best;
    const bool trees = keys != KEYS_FRONT && std::any_of(runs.begin(), runs.end(), [](const AttRun& r) { return r.br.size() > 1; });
    // (window layers: sharing is shorter in 4 of 100 trees, by 0.2 % in the mean, and planning both ways is 15 to 30 us of host time a step)
    for (int shared = trees && global && att_set.shared; shared >= 0; shared--) {
    if (!best.off.empty() && best.most < 1.05 * best.tiles / grid) break;   // the blocks are evenly busy: the other way has more work in all
    for (int form = 0; form < 6; form++) {                   // units of 12 row tiles, smaller ones if the blocks are then busier; cuts between segments, then also at halves
        const int urt = UTILES - form % 3 * 4;
        const bool halves = form > 2;
        if (halves && !(global && std::any_of(runs.begin(), runs.end(), [&](const AttRun& r) { return half_of(seg_tiles(true, r.pos + r.n - 1)); }))) break;
        struct Tail { int tile, copy, w0, w1; };             // a tile for the rows of one branch
        struct Unit { AttSeg s; double c; int half; std::vector<Tail> tails; };   // half: -1, or of a tree: 0 shared tiles, 1 a branch's
        std::vector<Unit> u;
        AttPlan p;
        p.urt = urt;
        int tok = 0, rt = 0;
        for (const AttRun& r : runs) {
            const int nh = d.nh, rts = row_tiles(r.n, nh);
            auto upto = [&](int a, int end) { return end - a > urt && end - a < 2 * urt ? a + (end - a + 1) / 2 : std::min(end, a + urt); };   // the last two of equal height
            // rows of the row tiles a .. a + height - 1 against tiles t0 .. t1 - 1
            auto seg = [&](int k, int a, int rows, int t0, int t1, int st, int fold, int last) {
                AttSeg s{};
                s.win = r.win, s.pt = r.pt, s.kv = (uint8_t)k, s.rt = rt + a, s.row0 = a * 16, s.nrow = (uint8_t)rows, s.tok = tok, s.pos = r.pos;
                s.t0 = t0, s.t1 = t1, s.st = (uint16_t)st, s.part = -1, s.fold = (uint8_t)fold, s.last = last;
                return s;
            };
            auto add = [&](const AttSeg& s, int height, int half) { u.push_back({s, (s.t1 - s.t0) * tile_cost(height), half, {}}), p.tiles += u.back().c; };
            if (shared && r.br.size() > 1) {
                const int st = seg_tiles(global, r.pos), t0 = global ? front_of(r, st) : std::max(0, r.pos - WINDOW + 1) / KT, tail = r.pos / KT;
                for (int k = 0; k < d.nk; k++)
                    for (int a = 0, e; a < rts; a = e) {
                        e = upto(a, rts);
                        std::vector<Tail> tails;
                        for (int i = 0; i < TAIL_TILES; i++)
                            for (size_t b = 0; b < r.br.size(); b++) {
                                const int from = std::max(a, r.br[b].row), to = std::min(e, r.br[b].row + r.br[b].n);
                                if (from < to && r.at[to - 1] / KT >= tail + i) tails.push_back({tail + i, b ? r.ver + (int)b - 1 : 0, from - a, to - a});
                            }
                        const int t1 = tails.back().tile + 1;
                        add(seg(k, a, (e - a) * 16, t0, t1, st, 1, -1), e - a, -1);
                        const double more = (int)tails.size() * TAIL_COST - (t1 - tail) * tile_cost(e - a);
                        u.back().c += more, p.tiles += more, u.back().tails = std::move(tails);
                    }
                rt += rts, tok += r.n;
                continue;
            }
            if (!r.br.empty()) {
                const int st = seg_tiles(global, r.pos), front = front_of(r, st), t0 = !global ? std::max(0, r.pos - WINDOW + 1) / KT : keys == KEYS_FRONT ? 0 : front;
                const int cut = keys == KEYS_FRONT ? front : std::max(t0, r.pos / KT / st * st);
                for (int k = 0; k < d.nk; k++) {
                    for (int a = 0, e; cut > t0 && a < rts; a = e) e = upto(a, rts), add(seg(k, a, (e - a) * 16, t0, cut, st, 1, -1), e - a, 0);
                    if (keys == KEYS_FRONT) continue;
                    for (size_t b = 0; b < r.br.size(); b++)
                        for (int a = r.br[b].row, end = a + r.br[b].n, e; a < end; a = e)
                            e = upto(a, end), add(seg(k, a, (e - a) * 16, cut, r.at[e - 1] / KT + 1, st, 0, b ? -(r.ver + (int)b) : -1), e - a, 1);
                }
                rt += rts, tok += r.n;
                continue;
            }
            for (int k = 0; k < d.nk; k++)
                for (int a = 0; a < rts;) {
                    int e = upto(a, rts);
                    const int first = r.pos + a * 16 / nh, st = seg_tiles(global, first);
                    while (seg_tiles(global, r.pos + (e * 16 - 1) / nh) != st && e > a + 1) e--;
                    const int rows = std::min(r.n * nh, e * 16) - a * 16, last = r.open ? r.pos + r.n - 1 : r.pos + (a * 16 + rows - 1) / nh;
                    const int front = front_of(r, st), t0 = !global ? std::max(0, first - WINDOW + 1) / KT : keys == KEYS_FRONT ? 0 : front, t1 = keys == KEYS_FRONT ? front : last / KT + 1;
                    if (t0 < t1) add(seg(k, a, rows, t0, t1, st, 1, r.open ? last : -1), e - a, -1);
                    a = e;
                }
            rt += rts;
            tok += r.n;
        }
        p.rowtiles = rt;
        std::stable_sort(u.begin(), u.end(), [](const Unit& a, const Unit& b) { return a.c > b.c; });
        std::vector<std::vector<AttSeg>> of(grid);
        std::vector<double> load(grid, 0.);
        const double target = p.tiles / grid;
        std::vector<Unit> rest;
        std::vector<int> place(rt * d.nk, -1);               // of a tree's row tiles in p.split, by K/V head
        auto fronted = [&](const Unit& x) { return keys == KEYS_REST && x.half < 1 && x.s.t0 > 0 ? 1 + (x.s.t0 % x.s.st != 0) : 0; };   // its first segments come from another card: what is computed here leaves parts
        auto open_end = [&](const Unit& x) { return keys == KEYS_FRONT && x.s.t1 % x.s.st != 0; };   // a front that ends with a first half: a part of its own
        auto split_of = [&](const Unit& x, int part0, int nparts) {
            const AttSeg& s = x.s;
            for (int w = 0; w * 16 < s.nrow; w++) {
                const AttSplit one{s.kv, s.row0 + w * 16, std::min(16, s.nrow - w * 16), s.tok, part0, nparts, w, 0, 0, 0, fronted(x), 0};
                if (x.half < 0) { p.split.push_back(one); continue; }
                int& i = place[s.kv * rt + s.rt + w];
                if (i < 0) i = (int)p.split.size(), p.split.push_back(one), p.split[i].nparts = 0;
                AttSplit& t = p.split[i];
                if (x.half) t.part2 = part0, t.nparts2 = nparts, t.w2 = w; else t.part = part0, t.nparts = nparts, t.w = w, t.front = fronted(x);
            }
        };
        auto put = [&](int b, AttSeg s, const std::vector<Tail>& tails) {   // tiles t0 .. t1 of a unit to a block: one entry, or those of a tree's shared unit
            const int tail = tails.empty() ? s.t1 : std::min(s.t1, tails[0].tile);
            s.w0 = 0, s.w1 = UTILES;
            int on = 0;
            if (s.t0 < tail) s.a = s.t0, s.b = tail, of[b].push_back(s), on = GOES_ON;
            for (size_t i = 0; i < tails.size(); i++) {
                const Tail& x = tails[i];
                if (x.tile < s.t0 || x.tile >= s.t1) continue;
                AttSeg q = s;
                q.a = x.tile, q.b = x.tile + 1, q.w0 = (uint8_t)x.w0, q.w1 = (uint8_t)x.w1, q.last = -1 - x.copy;
                q.fold |= on | (i + 1 < tails.size() && tails[i + 1].tile == x.tile ? SAME_TILE : 0), on = GOES_ON;
                of[b].push_back(q);
            }
        };
        std::priority_queue<std::pair<double, int>, std::vector<std::pair<double, int>>, std::greater<>> q;   // (load, block)
        for (int b = 0; b < grid; b++) q.push({0., b});
        for (Unit& x : u) {
            const auto [l, b] = q.top();
            if (dec || keys == KEYS_FRONT || fronted(x) || l + x.c > target * 1.03) { rest.push_back(x); continue; }
            q.pop(), q.push({l + x.c, b}), load[b] += x.c, put(b, x.s, x.tails);
        }
        // the rest: runs of whole segments, in key order, to the emptiest blocks. The first run of a unit folds in place
        q = {};
        for (int b = 0; b < grid; b++) q.push({load[b], b});
        auto least = [&](const Unit& x) { return fronted(x) ? (halves ? 2 : 1) * ((x.s.t1 - 1) / x.s.st - x.s.t0 / x.s.st + 1) : 1; };   // parts it needs: behind a front one for every segment, or half
        int left = 0;                                        // for the units still to come
        for (const Unit& x : rest) left += least(x);
        if (form && keys == KEYS_REST && left > max_parts) continue;   // forms with more units are not for large chunks
        for (Unit& x : rest) {
            left -= least(x);
            const double c = tile_cost((x.s.nrow + 15) / 16), more = x.c - (x.s.t1 - x.s.t0) * c;   // of a tile; of the last piece, for a tree's tail
            if (x.half < 0 && !fronted(x) && !open_end(x) && p.parts + ((x.s.t1 - 1) / x.s.st - x.s.t0 / x.s.st + 1) * (halves ? 2 : 1) + left > max_parts) {   // one part in place of many
                const auto [l, b] = q.top();
                q.pop(), q.push({l + x.c, b}), load[b] += x.c;
                if (dec || keys == KEYS_FRONT) x.s.part = p.parts++, split_of(x, x.s.part, 1);   // (a front goes to another card: it is always written)
                put(b, x.s, x.tails);
                continue;
            }
            const int part0 = p.parts, st = x.s.st;
            for (int t = x.s.t0; t < x.s.t1;) {
                auto [l, b] = q.top();
                q.pop();
                auto next = [&](int at) { return std::min(x.s.t1, halves ? sum_end(at, st) : (at / st + 1) * st); };
                int e = t;
                do e = next(e); while (e < x.s.t1 && l + (next(e) - t) * c + (next(e) == x.s.t1 ? more : 0.) <= target * 1.0001);
                const bool first = t == x.s.t0 && x.half < 1 && !fronted(x);
                if (first && e > (t / st + 1) * st && e < x.s.t1) e = e / st * st;   // what folds in place ends with a segment
                if (first && open_end(x) && e == x.s.t1) e = e / st * st;
                AttSeg s = x.s;
                s.t0 = t, s.t1 = e, s.part = p.parts, s.fold = (first && (e % st == 0 || e == x.s.t1)) | (e < x.s.t1 || open_end(x)) << 1;
                p.parts += parts_of(t, e, st, s.fold & 1);
                put(b, s, x.tails);
                load[b] += (e - t) * c + (e == x.s.t1 ? more : 0.), q.push({load[b], b});
                t = e;
            }
            split_of(x, part0, p.parts - part0);
        }
        p.off.push_back(0);
        for (int i = 0; i < grid; i++) {
            p.seg.insert(p.seg.end(), of[i].begin(), of[i].end());
            p.off.push_back((int)p.seg.size());
            p.most = std::max(p.most, load[i]);
        }
        p.off.push_back((int)p.split.size()), p.off.push_back(tok), p.off.push_back(0);
        if (best.off.empty() || p.most + 0.01 * p.parts / grid < 0.97 * best.most) best = std::move(p);
        if (best.most < 1.05 * best.tiles / grid && (best.urt == UTILES || form > 2)) break;
    }
    }
    return best;
}

// the tokens of the same runs; page(run, K/V head, position) = number of the page that holds it
template <class Page>
inline std::vector<AttTok> att_tokens(const std::vector<AttRun>& runs, const AttDims& d, Page page) {
    std::vector<AttTok> t;
    int rt = 0;
    for (size_t r = 0; r < runs.size(); r++) {
        const AttRun& u = runs[r];
        size_t b = 0;
        for (int i = 0; i < u.n; i++) {
            const int p = u.at.empty() ? u.pos + i : u.at[i];
            while (b + 1 < u.br.size() && u.br[b + 1].row <= i) b++;
            t.push_back({u.win, {page((int)r, 0, p), page((int)r, 1, p)}, p, i, rt, tail_word(b ? u.ver + (int)b - 1 : 0, u.pos / KT)});
        }
        rt += row_tiles(runs[r].n, d.nh);
    }
    return t;
}

// ---- The plan of k_winzero (kernels/attention_zero.cuh): the window attention of a round of one run (a chain or a tree of drafts) on one launch without lists to walk.
// A piece = (K/V head, key segment, up to 4 row tiles = tokens) for one block; a piece that holds keys of the round itself (the tail) has rows of one path of the tree
// only, and builds those keys in the block. The same table serves all window layers of a step (the ring pages by layer)
constexpr int WZ_KEYS = 2;                                   // K and V rows of the tail that a warp makes: a round no deeper than 8 x this (16 warps, two rows a key)
constexpr int WZ_TOK = 32, WZ_PIECES = 192, WZ_SEGS = 10, WZ_PART = 4096 + 128, WZ_FOLDS = 14;   // tokens; pieces; parts a row tile; bytes of a part; folding warps of a block
struct WzPiece {                                              // 44 bytes: a block's warp 0 brings it into shared memory with one load a lane
    uint16_t ta; uint8_t kv, tok0, nrt, nt, var, seg, next, pad[3];   // first tile; K/V head, first token, row tiles, tiles; 1 + the token whose path the tail holds (0: no tail); part number;
                                                              // next: the block's next piece, 0: none. Block b starts with piece b
    uint8_t path[WZ_TOK];                                     // tail pieces: [depth] the token at that depth on the path of token var - 1 (depth = position - pos0)
};
struct WzLocal {                                              // what a block keeps of the plan in shared memory (27 words): the head, its layer's ring pages, its piece
    int T, np, nseg, pos0, ntw, ga;
    uint32_t ring[2];
    uint8_t depth[WZ_TOK];
    WzPiece pc;
};
struct WzP {
    int T, np, nseg, pos0, ntw, ga;                           // tokens, blocks with a piece, segments (parts a row tile), the run's first position, rows stored twice (AttP::twice); ga: tiles a phase
                                                              // of stage 1 by the piece's row tiles, a nibble each (1 row tile: bits 0-3, ..); bits 16-19: phases that tiles are asked for ahead
    uint8_t depth[WZ_TOK];                                    // position - pos0 of a token
    int tail[WZ_TOK];                                         // tail_word of a token's K and V rows
    uint32_t ring[WINDOW_LAYERS][2];                          // the conversation's ring page by window layer and K/V head of the launch
    WzPiece piece[WZ_PIECES];
    int pieces;                                               // of the launch (host only)
};
static_assert(sizeof(WzPiece) == 44 && sizeof(WzLocal) == 108 && offsetof(WzLocal, pc) == 64 && offsetof(WzP, depth) == 24, "the plan's words as k_winzero loads them");
static_assert((size_t)WZ_TOK * 2 * WZ_SEGS * WZ_PART <= (size_t)MAX_PARTS * PART_B, "k_winzero's parts in the place of k_attention's (AttP::part)");
constexpr int WZ_GA = 0x02124;                                // (without effect since all tiles go in one phase; its word stays, or the kernel's loads move)
// false: not a round that the kernel takes (the caller launches k_attention). parent: of each row, -1 for the first (null: a chain). rings: [window layer * heads + head] of the
// conversation, kv0: the launch's first head, nk: its heads. rt_most: row tiles of a piece (1 to 4), 0: the fewest with which every piece still has
// a block of its own, else 4 (measured); + WZ_SPLIT: then the heaviest pieces are halved by row tiles while blocks are free
constexpr int WZ_SPLIT = 16;
inline bool wz_plan(const AttRun& r, const int* parent, int ntw, const uint32_t* rings, int heads, int kv0, int nk, int nh, int grid, int rt_most, int ga, WzP& p) {
    if ((rt_most & (WZ_SPLIT - 1)) == 0) {
        for (int rt = 1; rt < 4; rt++) if (wz_plan(r, parent, ntw, rings, heads, kv0, nk, nh, grid, rt, ga, p) && p.pieces <= grid) return !rt_most || wz_plan(r, parent, ntw, rings, heads, kv0, nk, nh, grid, rt | rt_most, ga, p);
        rt_most |= 4;
    }
    memset(&p, 0, sizeof p);
    const int T = r.n;
    if (T < 1 || T > WZ_TOK || nh != 16 || nk < 1 || nk > 2 || T * nk * 8 > grid * WZ_FOLDS || r.open || r.front) return false;
    std::vector<int> pos(T), br(T, 0);
    std::vector<std::vector<uint8_t>> path(T);               // [token][depth]: the token at that depth on its path
    for (size_t b = 0; b < r.br.size(); b++) for (int i = r.br[b].row; i < r.br[b].row + r.br[b].n; i++) br[i] = (int)b;
    int most = r.pos;
    for (int i = 0; i < T; i++) {
        const int q = parent ? parent[i] : i - 1;
        pos[i] = r.at.empty() ? r.pos + i : r.at[i];
        const int d = pos[i] - r.pos;
        if (d < 0 || d >= WZ_KEYS * 8 || (i ? q < 0 || q >= i || pos[q] != pos[i] - 1 : d != 0)) return false;
        most = std::max(most, pos[i]);
        p.depth[i] = (uint8_t)d, p.tail[i] = tail_word(br[i] ? r.ver + br[i] - 1 : 0, r.pos / KT);
        if (i) path[i] = path[q];
        path[i].push_back((uint8_t)i);
    }
    for (int l = 0; l < WINDOW_LAYERS; l++) for (int k = 0; k < nk; k++) p.ring[l][k] = rings[l * heads + kv0 + k];
    const int t0 = std::max(0, r.pos - WINDOW + 1) / KT, t1 = most / KT + 1, tail = r.pos / KT;
    p.T = T, p.pos0 = r.pos, p.nseg = (t1 - 1) / SEG_WIN - t0 / SEG_WIN + 1, p.ntw = ntw, p.ga = ga;
    if (p.nseg > WZ_SEGS) return false;
    int np = 0;
    const bool split = rt_most & WZ_SPLIT;
    rt_most &= WZ_SPLIT - 1;
    for (int k = 0; k < nk; k++)
        for (int s = t0 / SEG_WIN; s <= (t1 - 1) / SEG_WIN; s++) {
            const int ta = std::max(t0, s * SEG_WIN), tb = std::min(t1, (s + 1) * SEG_WIN);
            auto chunks = [&](int a, int e, bool var) {      // tokens a .. e - 1, in pieces of rt_most row tiles, the last two of equal height
                for (int c; a < e; a = c) {
                    c = e - a > rt_most && e - a < 2 * rt_most ? a + (e - a + 1) / 2 : std::min(e, a + rt_most);
                    if (np < WZ_PIECES) {
                        WzPiece& x = p.piece[np];
                        x.ta = (uint16_t)ta, x.kv = (uint8_t)k, x.tok0 = (uint8_t)a, x.nrt = (uint8_t)(c - a), x.nt = (uint8_t)(tb - ta), x.var = (uint8_t)(var ? c : 0), x.seg = (uint8_t)(s - t0 / SEG_WIN);
                        if (var) memcpy(x.path, path[c - 1].data(), path[c - 1].size());
                    }
                    np++;
                }
            };
            if (tb - 1 < tail) chunks(0, T, false);
            else if (r.br.empty()) chunks(0, T, true);
            else for (const AttBranch& b : r.br) chunks(b.row, b.row + b.n, true);
        }
    if (np > WZ_PIECES) return false;
    // the heaviest pieces start a block each; the others go behind the piece of the block with the least work (work: tiles x row tiles, a tail counts two tiles more)
    auto cost = [](const WzPiece& x) { return (x.nt + (x.var ? 2 : 0)) * x.nrt; };
    while (split && np < std::min(grid, WZ_PIECES)) {
        WzPiece* x = std::max_element(p.piece, p.piece + np, [&](const WzPiece& a, const WzPiece& b) { return (a.nrt > 1) * cost(a) < (b.nrt > 1) * cost(b); });
        if (x->nrt < 2) break;
        WzPiece& y = p.piece[np++] = *x;                     // the later rows; both halves lie on the one's path
        x->nrt = (uint8_t)((x->nrt + 1) / 2), y.tok0 = (uint8_t)(x->tok0 + x->nrt), y.nrt = (uint8_t)(y.nrt - x->nrt);
        if (x->var) x->var = (uint8_t)(x->tok0 + x->nrt);    // its last token's path is the beginning of the piece's
    }
    std::stable_sort(p.piece, p.piece + np, [&](const WzPiece& x, const WzPiece& y) { return cost(x) > cost(y); });
    const int heads_n = std::min(np, grid);
    std::vector<int> load(heads_n), last(heads_n);
    for (int i = 0; i < heads_n; i++) load[i] = cost(p.piece[i]), last[i] = i;
    for (int i = heads_n; i < np; i++) { const int b = (int)(std::min_element(load.begin(), load.end()) - load.begin()); p.piece[last[b]].next = (uint8_t)i, last[b] = i, load[b] += cost(p.piece[i]); }
    // blocks by their load, the least last: they take the K/V store rows
    std::vector<int> by(heads_n);
    for (int i = 0; i < heads_n; i++) by[i] = i;
    std::stable_sort(by.begin(), by.end(), [&](int x, int y) { return load[x] > load[y]; });
    const std::vector<WzPiece> first(p.piece, p.piece + heads_n);
    for (int i = 0; i < heads_n; i++) p.piece[i] = first[by[i]];
    p.np = heads_n, p.pieces = np;
    return true;
}

}  // namespace gl
