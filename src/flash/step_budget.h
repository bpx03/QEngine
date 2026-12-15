#pragma once
#include <algorithm>

namespace flashstep {

constexpr int kRows = 64;
constexpr int kStride = 64;
constexpr int kDrafts = kRows - 1;

static_assert(kRows <= kStride, "a step must fit one slot's output stride");

inline int accepted(int rows, int lim) {
    const int kl = std::min(std::max(rows - 1, 0), lim);
    return std::min(std::max(kl, 0), kDrafts);
}

inline int tokens(int rows, int lim) { return 1 + accepted(rows, lim); }

inline int offset(int slot) { return slot * kStride; }

inline bool fits(int n) { return n >= 0 && n <= kStride; }

inline bool overlaps(int slot, int n) { return n > 0 && offset(slot) + n > offset(slot + 1); }

}
