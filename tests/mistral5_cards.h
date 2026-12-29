// For the unit tests of Mistral 5: one number of cards for a test program (-DCARDS=1 to 4, default 3) as constants, and the functions of the engine's headers in the short forms the tests use. The engine itself
// takes the number at the start (Config::cards, state_split.h).
#pragma once
#if __has_include("kv_plan.h")
#include "kv_plan.h"
#else
#include "../src/models/mistral5/kv_plan.h"
#endif

#ifndef CARDS
#define CARDS 3
#endif
namespace m5 {
constexpr int NG = CARDS;
constexpr Shape TS = shape_of(NG);
constexpr int KVPG = TS.KVPG, SPG = TS.SPG, SLY = TS.SLY, KVBP = NG * KVCB, KVRND = NG * KVBL;
inline int kv_turn(int card) { return kv_turn(card, NG); }
inline int kv_turn_of(int pos) { return kv_turn_of(pos, NG); }
inline int kv_place(int pos) { return kv_place(pos, NG); }
inline int kv_pos(int turn, int row) { return kv_pos(turn, row, NG); }
inline int kv_held(int turn, int n) { return kv_held(turn, n, NG); }
inline int kv_pages(int rows) { return kv_pages(rows, KVPG); }
inline KvMap kv_map(const int (&h)[MAXCARDS]) { return kv_map(h, NG); }
inline KvMap kv_even() { return kv_even(NG); }
inline bool kv_split_arg(const char* s, int& mode, int (&h)[MAXCARDS]) { return kv_split_arg(s, mode, h, NG); }
inline bool kv_shares(const double (&s)[MAXCARDS], int (&h)[MAXCARDS]) { return kv_shares(s, h, NG); }
inline KvEnds kv_ends(int np, int keep, long long sb, const long long (&pb)[MAXCARDS], bool more) { return kv_ends(np, keep, sb, pb, NG, more); }
}  // namespace m5
#ifdef M5_FAKE_ENGINE                                      // the fake engines: what every one of them answers alike about its cards
namespace m5 {
int engine_cards(int asked) { return asked ? asked : NG; }
int Engine::cards() const { return NG; }
const Shape& Engine::shape() const { return TS; }
}  // namespace m5
#endif
