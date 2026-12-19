#pragma once
// Split plan of the DSV4 engine: what each card holds for a given card count (attention heads by wo_a group, wo_b rows,
// output head rows, the layer cut). Pure host arithmetic, no CUDA: tests/dsv4_plan_unit.cpp runs it on the CPU.
// 3 cards give the numbers the engine always had; the arithmetic is general up to MAXCARDS, the engine runs 3, 4 and 6
// (card_count; 6 needs CUDA peer access between every pair of cards, checked in create()).
#include <algorithm>
#include <cstdlib>
#include <string>
#include <vector>

namespace dsv4 {

constexpr int MAXCARDS = 8;   // size of every array indexed by a card
constexpr int WOB_UNIT = 32;  // wo_b rows go in blocks of 32 (the weight's scale blocks)
constexpr int WOB_MAX = 1728; // the largest wo_b share for 3 and more cards (row stride of d_ysl, X3 words per row)
constexpr int WOA_MAX = 3;    // the largest wo_a share in groups for 3 and more cards (X2 words per row)

// Shares by position: position 0 = the layer's owner, then the other cards in ascending order.
struct AttnShares {
    int nc = 0;
    int g0[MAXCARDS] = {}, ng[MAXCARDS] = {};   // wo_a groups (8 heads each)
    int n0[MAXCARDS] = {}, nn[MAXCARDS] = {};   // wo_b rows
};
// groups: an even split, the spare groups on the last positions (the owner also runs the layer's unsplit work);
// rows: cumulative rounding of rows / unit * i / nc (3 cards: 1696 / 1728 / 1696)
inline AttnShares attn_shares(int nc, int groups, int rows) {
    AttnShares s;
    s.nc = nc;
    const int base = groups / nc, spare = groups % nc, u = rows / WOB_UNIT;
    auto cut = [&](int i) { return (2 * u * i + nc) / (2 * nc) * WOB_UNIT; };   // round(u * i / nc)
    for (int i = 0, g = 0; i < nc; i++) {
        s.g0[i] = g;
        s.ng[i] = base + (i >= nc - spare ? 1 : 0);
        g += s.ng[i];
        s.n0[i] = cut(i);
        s.nn[i] = cut(i + 1) - cut(i);
    }
    return s;
}
// cards in share order: the owner, then the others ascending
inline void share_order(int nc, int owner, int* order) {
    int q = 0;
    order[q++] = owner;
    for (int k = 0; k < nc; k++)
        if (k != owner) order[q++] = k;
}
// first vocabulary row of card k's head slice (multiples of 8 = the GEMV's rows per block); k = nc: the end
inline int head_row(int nc, int k, int vocab) { return k == nc ? vocab : (int)((size_t)vocab * k / nc / 8 * 8); }

// Bytes the per-layer estimate (a layer's full wq_b / wo_a / wo_b on its owner) is off for a card that owns L of nl
// layers once these matrices are shared, + staging and rings
inline double share_correction(int nc, int L, int nl) {
    const double full = 117.4e6;
    double own = 32.7e6, other = 42.3e6;   // 3 cards: the measured shares
    if (nc != 3) {
        const AttnShares s = attn_shares(nc, 8, 5120);
        own = 75.5e6 * s.ng[0] / 8 + 41.9e6 * s.nn[0] / 5120;   // wq_b + wo_a by heads, wo_b by rows
        other = (full - own) / (nc - 1);
    }
    return 124e6 + other * (nl - L) - (full - own) * L;
}

// The layer cut that maximizes the smallest value over the cards: cut[0] = 0 < cut[1] < .. < cut[nc] = nl, card k runs
// [cut[k], cut[k + 1]). value(k, a, b) = how well card k fares with layers [a, b). Ties: the lexicographically first
// cut. last_max: the last card starts at this layer or before. Returns the smallest value (-1e30 and an even start
// 0, 1, 2, .. when no cut beats that).
template <class F>
double layer_cut(int nc, int nl, int last_max, F value, std::vector<int>& cut) {
    double best = -1e30;
    cut.resize(nc + 1);
    for (int k = 0; k < nc; k++) cut[k] = k;
    cut[nc] = nl;
    std::vector<int> cur(cut);
    auto rec = [&](auto&& self, int k, double m) -> void {   // cur[0 .. k] chosen; m = min over the cards below k
        if (k == nc - 1) {
            if (cur[k] > last_max) return;
            m = std::min(m, value(k, cur[k], nl));
            if (m > best) {
                best = m;
                cut = cur;
            }
            return;
        }
        for (int b = cur[k] + 1; b <= nl - (nc - 1 - k); b++) {
            const double v = std::min(m, value(k, cur[k], b));
            if (!(v > best)) continue;   // (a longer cut only lowers the minimum)
            cur[k + 1] = b;
            self(self, k + 1, v);
        }
    };
    rec(rec, 0, 1e300);
    return best;
}

// DSV4_NC: unset / empty = 3 (whatever the box has), "3", "4", "6" (six cards with CUDA peer access between every
// pair, see create()); anything else is refused. Returns the card count, or 0 with the reason in err.
inline int card_count(const char* v, int visible, std::string& err) {
    if (!v || !*v) return 3;
    char* end = nullptr;
    const long n = strtol(v, &end, 10);
    if (end == v || *end || (n != 3 && n != 4 && n != 6)) {
        err = std::string("DSV4_NC=") + v +
              ": DeepSeek runs on 3 cards (the default), 4 (DSV4_NC=4) or 6 (DSV4_NC=6, peer access between every pair)";
        return 0;
    }
    if (visible < n) {
        err = std::string("DSV4_NC=") + v + " needs " + std::to_string(n) + " visible GPUs, found " + std::to_string(visible) +
              " (CUDA_VISIBLE_DEVICES); unset DSV4_NC for 3 cards";
        return 0;
    }
    return (int)n;
}

}  // namespace dsv4
