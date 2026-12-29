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
namespace m5 {
// The number of cards `ng` is a value of the engine: 1 to MAXCARDS, the devices given at the start (Engine::cards). Host code carries it (Shape::ng, state_split.h) and bounds its arrays by MAXCARDS; the
// kernels that depend on it are compiled for each number (engine_cards.cuh) and give it to these functions as a constant
constexpr int MAXCARDS = 4;
constexpr int KVBL = 32;                                  // rows of a block
constexpr int KVCB = 32, KVCR = KVCB * KVBL;              // blocks and rows of a page on a card, with the equal split
M5_KVHD int kv_page(int ng) { return KVCR * ng; }       // positions of a page (Shape::KVPG)
M5_KVHD int kv_turn(int card, int ng) { return card ? ng - card : 0; }              // cards 0, 2, 1 take turns 0, 1, 2 (2 cards: 0, 1; 4 cards: 0, 3, 2, 1; one card: every block is its own)
M5_KVHD int kv_turn_of(int pos, int ng) { return pos / KVBL % ng; }                 // the turn that holds a position
M5_KVHD int kv_place(int pos, int ng) { return pos / (KVBL * ng) * KVBL + pos % KVBL; }           // its row there
M5_KVHD int kv_pos(int turn, int row, int ng) { return (row / KVBL * ng + turn) * KVBL + row % KVBL; }   // and back
M5_KVHD int kv_held(int turn, int n, int ng) {                                      // rows of the first n positions that a turn holds
    const int x = n % (KVBL * ng) - KVBL * turn;
    return n / (KVBL * ng) * KVBL + (x < 0 ? 0 : x > KVBL ? KVBL : x);
}
// Pages: the rows of a conversation lie in pages of the pool (kv_pool.h) of kv_page() positions = 32 rounds over the cards, so a page holds the same number of rows on every card: KVCR of a split cache, all of a
// copied one. A page holds the rows of all layers, layer by layer; its size is a whole number of K/V rows and of index rows (`kv`, `ix`), so a row anywhere in the pool has a row number.
M5_KVHD int kv_pr(bool split, int ng) { return split ? KVCR : kv_page(ng); }
struct Pages {
    const int* t; int np, kv, ix;                         // [sequence][np] pages; K/V rows and index rows in the bytes of a page
    M5_KVHD int at_pr(int seq, int place, int step, int pr) const { return t[seq * np + place / pr] * step + place % pr; }   // pr: rows of a page on this card (KvMap)
};
// The uneven split (M5_KV=ram on 3 cards, M5_KV_SPLIT): the bp blocks of a page are dealt out by a pattern that is fixed at the start and the same in every page, h[t] blocks for turn t, spread
// over the page. What the equal split promises holds here too: blocks of 32 rows, side by side on their card, places that grow with the positions; and a page holds whole blocks on every
// card, so its number is the same on all of them, only its bytes differ. The equal split does not read these tables on the cards (kernels: SP 1, uneven: SP 2); on the host the
// functions of a map with `even` are the ones above. Plain data: a copy lies in the constant memory of every card (kernels/kv_place.cuh g_kvm)
static_assert(MAXCARDS * KVCB <= 255, "KvMap counts the blocks of a page in bytes");
template <int N> struct KvMapOf {                         // N: cards; a kernel's own number, the host's KvMap has room for all
    int h[N], own, even;                                  // blocks of a page by turn; rows of a page on the card that has this copy (cards only)
    unsigned char turn[N * KVCB], cum[N][N * KVCB], blk[N][N * KVCB];   // turn of a block; blocks of a turn before it; the i-th block of a turn
    // bp: blocks of a page, KVCB per card; the kernels give the constant
    M5_KVFN int pr(int t) const { return h[t] * KVBL; }       // rows of a page
    M5_KVFN int turn_of(int pos, int bp) const { return turn[pos / KVBL % bp]; }
    M5_KVFN int place(int pos, int bp) const { const int b = pos / KVBL % bp, t = turn[b]; return (pos / (bp * KVBL) * h[t] + cum[t][b]) * KVBL + pos % KVBL; }
    M5_KVFN int pos(int t, int row, int bp) const { const int b = row / KVBL; return b / h[t] * (bp * KVBL) + blk[t][b % h[t]] * KVBL + row % KVBL; }
    M5_KVFN int held(int t, int n, int bp) const { const int b = n / KVBL % bp; return (n / (bp * KVBL) * h[t] + cum[t][b]) * KVBL + (turn[b] == t ? n % KVBL : 0); }
};
struct KvMap : KvMapOf<MAXCARDS> {
    using Of = KvMapOf<MAXCARDS>;
    int ng;
    int blocks() const { return ng * KVCB; }
    int turn_of(int pos) const { return Of::turn_of(pos, blocks()); }
    int place(int pos) const { return Of::place(pos, blocks()); }
    int pos(int t, int row) const { return Of::pos(t, row, blocks()); }
    int held(int t, int n) const { return Of::held(t, n, blocks()); }
    int most(int n) const { int m = 0; for (int t = 0; t < ng; t++) m = held(t, n) > m ? held(t, n) : m; return m; }   // rows of the first n positions on the card that has the most
    template <int N> KvMapOf<N> of() const {              // for the kernels of N cards
        KvMapOf<N> m{};
        m.own = own, m.even = even;
        for (int b = 0; b < N * KVCB; b++) m.turn[b] = turn[b];
        for (int t = 0; t < N; t++) { m.h[t] = h[t]; for (int b = 0; b < N * KVCB; b++) m.cum[t][b] = cum[t][b], m.blk[t][b] = blk[t][b]; }
        return m;
    }
};
// blocks per turn -> the map. Each block goes to the turn that is furthest behind its share, ties to the lowest one: h equal gives turns 0, 1, 2, 0, .. as kv_turn_of
inline KvMap kv_map(const int (&h)[MAXCARDS], int ng) {
    KvMap m{};
    const int bp = ng * KVCB;
    int n[MAXCARDS] = {};
    m.even = 1, m.ng = ng;
    for (int t = 0; t < ng; t++) m.h[t] = h[t], m.even &= h[t] == KVCB;
    for (int b = 0; b < bp; b++) {
        int g = -1;
        for (int t = 0; t < ng; t++) {
            m.cum[t][b] = (unsigned char)n[t];
            if (n[t] < h[t] && (g < 0 || h[t] * (b + 1) - bp * n[t] > h[g] * (b + 1) - bp * n[g])) g = t;
        }
        m.turn[b] = (unsigned char)g, m.blk[g][n[g]++] = (unsigned char)b;
    }
    return m;
}
inline KvMap kv_even(int ng) { int h[MAXCARDS]; for (int& x : h) x = KVCB; return kv_map(h, ng); }
// rows of turn t that the prefill has room for, for contexts up to n (PfCard::rows): the equal split takes those of turn 0 for all
inline int kv_ring(const KvMap& m, int t, int n) { return m.held(m.even ? 0 : t, n); }
constexpr bool uneven_can(int ng) { return ng == 3; }     // the kernels of an uneven split are compiled and measured for three cards
constexpr bool kv_uneven_can(int form) { return form != 1; }   // and not for BF16 rows (kv_form.h KV_BF16): nobody has asked for them where VRAM is short
// shares of the cards 0, 1, 2 ("4,1,4") -> blocks of a page by turn: rounded down, what is left to the largest remainders, card 1 last; every card at least one block. false: not usable
inline bool kv_shares(const double (&s)[MAXCARDS], int (&h)[MAXCARDS], int ng) {
    double sum = 0, rest[MAXCARDS];
    const int bp = ng * KVCB;
    int left = bp;
    for (int c = 0; c < ng; c++) { if (!(s[c] > 0) || s[c] > 1e6) return false; sum += s[c]; }
    for (int c = 0; c < ng; c++) {
        const double x = s[c] * bp / sum;
        int& b = h[kv_turn(c, ng)];
        b = x < 1 ? 1 : (int)(x + 1e-9), rest[kv_turn(c, ng)] = x - b, left -= b;
    }
    for (; left; left += left > 0 ? -1 : 1) {              // (below 0: a card was lifted to one block)
        int g = -1;
        for (int t = 0; t < ng; t++) if (left > 0 ? g < 0 || rest[t] > rest[g] + 1e-9 : h[t] > 1 && (g < 0 || h[t] > h[g])) g = t;
        h[g] += left > 0 ? 1 : -1, rest[g] -= left > 0 ? 1 : -1;
    }
    return true;
}
// M5_KV_SPLIT, --kv-split: "auto" (mode -1), "equal" (0), or the cards' shares "4,1,4" (1, with their blocks by turn)
inline bool kv_split_arg(const char* s, int& mode, int (&h)[MAXCARDS], int ng) {
    const std::string a = s;
    if (a == "auto" || a == "equal") { mode = a == "auto" ? -1 : 0; return true; }
    double x[MAXCARDS];
    const char* p = s;
    for (int c = 0; c < ng; c++) {
        char* e = nullptr;
        x[c] = std::strtod(p, &e);
        if (e == p || *e != (c + 1 < ng ? ',' : 0)) return false;
        p = e + 1;
    }
    if (!kv_shares(x, h, ng)) return false;
    mode = 1;
    return true;
}
}  // namespace m5
