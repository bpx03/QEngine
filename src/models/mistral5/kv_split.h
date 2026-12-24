// The split K/V cache (Config::kv_split): which card holds a position, and where. No CUDA here: tests/mistral5_layout_unit.cpp compiles it too.
// Positions go round the cards in blocks of 32, the tile of the prefill's attention and eight index tiles. A card keeps its blocks side by side, so a row's place grows with its position:
// the selection's order by position is also the order on a card. Card 1, the desktop card with the least free memory, comes last: it never holds more rows than another.
#pragma once
#include <cstdlib>
#include <string>
#ifdef __CUDACC__
#define M5_KVHD __host__ __device__ constexpr
#else
#define M5_KVHD constexpr
#endif
#ifdef __CUDACC__
#define M5_KVFN __host__ __device__ __forceinline__
#else
#define M5_KVFN inline
#endif
// Cards of the tensor parallel split: 3, or 1, 2 or 4 in a build with -DM5_NG (libraries of their own, build_mistral5_1, _2 and _4; AGENTS.md "2 and 4 cards"). Who has what: state_split.h
#ifndef M5_NG
#define M5_NG 3
#endif
namespace m5 {
constexpr int NG = M5_NG;
static_assert(NG >= 1 && NG <= 4, "M5_NG: 1, 2, 3 or 4 cards");
// A value that depends on the number of cards: all four have to be given. The rule for everything that does: no "NG == 3 ? a : b", and every arm behind #if M5_NG names its numbers of cards, no bare
// #else (tests/mistral5_ng_arms_test.py): such an else meant "2 cards" and would be taken by 4 as well
template <class T> M5_KVHD T ng_pick(T one, T two, T three, T four) { return NG == 1 ? one : NG == 2 ? two : NG == 3 ? three : four; }
constexpr int KVBL = 32, KVRND = KVBL * NG;               // rows of a block, of a round over the cards
M5_KVHD int kv_turn(int card) { return card ? NG - card : 0; }                      // cards 0, 2, 1 take turns 0, 1, 2 (2 cards: 0, 1; 4 cards: 0, 3, 2, 1; one card: every block is its own)
M5_KVHD int kv_turn_of(int pos) { return pos / KVBL % NG; }                         // the turn that holds a position
M5_KVHD int kv_place(int pos) { return pos / KVRND * KVBL + pos % KVBL; }           // its row there
M5_KVHD int kv_pos(int turn, int row) { return (row / KVBL * NG + turn) * KVBL + row % KVBL; }   // and back
M5_KVHD int kv_held(int turn, int n) {                                              // rows of the first n positions that a turn holds
    const int x = n % KVRND - KVBL * turn;
    return n / KVRND * KVBL + (x < 0 ? 0 : x > KVBL ? KVBL : x);
}
// Pages: the rows of a conversation lie in pages of the pool (kv_pool.h) of KVPG positions = 32 rounds, so a page holds the same number of rows on every card: KVPG / NG of a split cache, KVPG of a
// copied one. A page holds the rows of all layers, layer by layer; its size is a whole number of K/V rows and of index rows (`kv`, `ix`), so a row anywhere in the pool has a row number.
constexpr int KVPG = KVRND * 32;
constexpr int kv_pr(bool split) { return split ? KVPG / NG : KVPG; }
struct Pages {
    const int* t; int np, kv, ix;                         // [sequence][np] pages; K/V rows and index rows in the bytes of a page
    M5_KVHD int at_pr(int seq, int place, int step, int pr) const { return t[seq * np + place / pr] * step + place % pr; }   // pr: rows of a page on this card (KvMap)
    template <bool SP> M5_KVHD int at(int seq, int place, int step) const { return t[seq * np + place / kv_pr(SP)] * step + place % kv_pr(SP); }
};
// The uneven split (M5_KV=ram on 3 cards, M5_KV_SPLIT): the KVBP blocks of a page are dealt out by a pattern that is fixed at the start and the same in every page, h[t] blocks for turn t, spread
// over the page. What the equal split promises holds here too: blocks of 32 rows, side by side on their card, places that grow with the positions; and a page holds whole blocks on every
// card, so its number is the same on all of them, only its bytes differ. The equal split does not read these tables on the cards (kernels: SP 1, uneven: SP 2); on the host the
// functions of a map with `even` are the ones above. Plain data: a copy lies in the constant memory of every card (kernels.cuh g_kvm)
constexpr int KVBP = KVPG / KVBL;                         // blocks of a page: 32 per card
static_assert(KVBP <= 255, "KvMap counts the blocks of a page in bytes");
struct KvMap {
    int h[NG], own, even;                                 // blocks of a page by turn; rows of a page on the card that has this copy (cards only)
    unsigned char turn[KVBP], cum[NG][KVBP], blk[NG][KVBP];   // turn of a block; blocks of a turn before it; the i-th block of a turn
    M5_KVFN int pr(int t) const { return h[t] * KVBL; }       // rows of a page
    M5_KVFN int turn_of(int pos) const { return turn[pos / KVBL % KVBP]; }
    M5_KVFN int place(int pos) const { const int b = pos / KVBL % KVBP, t = turn[b]; return (pos / KVPG * h[t] + cum[t][b]) * KVBL + pos % KVBL; }
    M5_KVFN int pos(int t, int row) const { const int b = row / KVBL; return b / h[t] * KVPG + blk[t][b % h[t]] * KVBL + row % KVBL; }
    M5_KVFN int held(int t, int n) const { const int b = n / KVBL % KVBP; return (n / KVPG * h[t] + cum[t][b]) * KVBL + (turn[b] == t ? n % KVBL : 0); }
    int most(int n) const { int m = 0; for (int t = 0; t < NG; t++) m = held(t, n) > m ? held(t, n) : m; return m; }   // rows of the first n positions on the card that has the most
};
// blocks per turn -> the map. Each block goes to the turn that is furthest behind its share, ties to the lowest one: h equal gives turns 0, 1, 2, 0, .. as kv_turn_of
inline KvMap kv_map(const int (&h)[NG]) {
    KvMap m{};
    int n[NG] = {};
    m.even = 1;
    for (int t = 0; t < NG; t++) m.h[t] = h[t], m.even &= h[t] == KVBP / NG;
    for (int b = 0; b < KVBP; b++) {
        int g = -1;
        for (int t = 0; t < NG; t++) {
            m.cum[t][b] = (unsigned char)n[t];
            if (n[t] < h[t] && (g < 0 || h[t] * (b + 1) - KVBP * n[t] > h[g] * (b + 1) - KVBP * n[g])) g = t;
        }
        m.turn[b] = (unsigned char)g, m.blk[g][n[g]++] = (unsigned char)b;
    }
    return m;
}
inline KvMap kv_even() { int h[NG]; for (int& x : h) x = KVBP / NG; return kv_map(h); }
// rows of turn t that the prefill has room for, for contexts up to n (PfCard::rows): the equal split takes those of turn 0 for all
inline int kv_ring(const KvMap& m, int t, int n) { return m.held(m.even ? 0 : t, n); }
// shares of the cards 0, 1, 2 ("4,1,4") -> blocks of a page by turn: rounded down, what is left to the largest remainders, card 1 last; every card at least one block. false: not usable
inline bool kv_shares(const double (&s)[NG], int (&h)[NG]) {
    double sum = 0, rest[NG];
    int left = KVBP;
    for (double x : s) { if (!(x > 0) || x > 1e6) return false; sum += x; }
    for (int c = 0; c < NG; c++) {
        const double x = s[c] * KVBP / sum;
        int& b = h[kv_turn(c)];
        b = x < 1 ? 1 : (int)(x + 1e-9), rest[kv_turn(c)] = x - b, left -= b;
    }
    for (; left; left += left > 0 ? -1 : 1) {              // (below 0: a card was lifted to one block)
        int g = -1;
        for (int t = 0; t < NG; t++) if (left > 0 ? g < 0 || rest[t] > rest[g] + 1e-9 : h[t] > 1 && (g < 0 || h[t] > h[g])) g = t;
        h[g] += left > 0 ? 1 : -1, rest[g] -= left > 0 ? 1 : -1;
    }
    return true;
}
// M5_KV_SPLIT, --kv-split: "auto" (mode -1), "equal" (0), or the cards' shares "4,1,4" (1, with their blocks by turn)
inline bool kv_split_arg(const char* s, int& mode, int (&h)[NG]) {
    const std::string a = s;
    if (a == "auto" || a == "equal") { mode = a == "auto" ? -1 : 0; return true; }
    double x[NG];
    const char* p = s;
    for (int c = 0; c < NG; c++) {
        char* e = nullptr;
        x[c] = std::strtod(p, &e);
        if (e == p || *e != (c + 1 < NG ? ',' : 0)) return false;
        p = e + 1;
    }
    if (!kv_shares(x, h)) return false;
    mode = 1;
    return true;
}
// A recurrent state takes SPG pages, each with SLY of its 32 layers. 2 cards: a layer of 12 heads is 0.93 MB, 8 of them do not fit a page of 5.4 MB. 4 cards: one of 6 heads is 0.47 MB, 11 fit;
// 3 pages instead of 4 are 6 MB less per conversation and card. One card: a layer of 24 heads is 1.87 MB, 2 fit the smallest page (5.41 MB, 8 layers of K/V), 3 only the one with the MTP layer: 16 pages of 2
constexpr int SPG = ng_pick(16, 7, 4, 3), SLY = ng_pick(2, 5, 8, 11);
static_assert(SPG * SLY >= 32, "every recurrent layer has a place");
}  // namespace m5
