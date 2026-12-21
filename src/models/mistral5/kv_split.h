// The split K/V cache (Config::kv_split): which card holds a position, and where. No CUDA here: tests/mistral5_layout_unit.cpp compiles it too.
// Positions go round the cards in blocks of 32, the tile of the prefill's attention and eight index tiles. A card keeps its blocks side by side, so a row's place grows with its position:
// the selection's order by position is also the order on a card. Card 1, the desktop card with the least free memory, comes last: it never holds more rows than another.
#pragma once
#ifdef __CUDACC__
#define M5_KVHD __host__ __device__ constexpr
#else
#define M5_KVHD constexpr
#endif
// Cards of the tensor parallel split: 3, or 2 in a build with -DM5_NG=2 (its own library, build_mistral5_2; AGENTS.md "2 cards")
#ifndef M5_NG
#define M5_NG 3
#endif
namespace m5 {
constexpr int NG = M5_NG;
static_assert(NG == 2 || NG == 3, "M5_NG: 2 or 3 cards");
constexpr int KVBL = 32, KVRND = KVBL * NG;               // rows of a block, of a round over the cards
M5_KVHD int kv_turn(int card) { return card ? NG - card : 0; }                      // cards 0, 2, 1 take turns 0, 1, 2 (2 cards: 0, 1)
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
    template <bool SP> M5_KVHD int at(int seq, int place, int step) const { return t[seq * np + place / kv_pr(SP)] * step + place % kv_pr(SP); }
};
// A recurrent state takes SPG pages, each with SLY of its layers
constexpr int SPG = NG == 3 ? 4 : 7, SLY = NG == 3 ? 8 : 5;   // 2 cards: a layer of 12 heads is 0.93 MB, 8 of them do not fit a page of 5.4 MB
}  // namespace m5
