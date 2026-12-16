#pragma once
#include <algorithm>
#include <array>
#include <limits>

namespace dsv4 {

constexpr int NCMAX = 6, D = 5120, NL = 40, V = 129280, NH = 64, OG = 8;
constexpr int WO_ROWS_MAX = 1728, WO_GROUPS_MAX = 3;

// Rank zero owns the layer. The other ranks are in CUDA ordinal order.
constexpr int tp_card(int owner, int rank) {
    return rank == 0 ? owner : rank - (rank <= owner);
}
struct TpShare { int g0, ng, n0, nn; };
constexpr auto tp_shares(int nc, int owner) {
    std::array<TpShare, NCMAX> shares{};
    int g0 = 0, n0 = 0;
    for (int r = 0; r < nc; r++) {
        // Split whole wo_a groups (8 heads each); wo_b rows are independent, in 32-row tiles.
        const int ng = nc == 3 ? (r == 0 ? 2 : 3) : (r == 1 || r == 2 ? 2 : 1);
        const int nn = 32 * (D / 32 / nc + (r > 0 && r <= D / 32 % nc));
        shares[tp_card(owner, r)] = {g0, ng, n0, nn};
        g0 += ng;
        n0 += nn;
    }
    return shares;
}
constexpr int tp_head_cut(int nc, int k) { return V * k / nc / 8 * 8; }

// Maximize the weakest card's spare, with lexicographically earliest cuts on ties (stock TP3 order).
// `score` is the minimum over a contiguous nonempty layer range [lo, hi); the last range must cover DSpark's targets.
template <class Score>
auto tp_layer_cuts(int nc, int last_start_max, Score score) {
    constexpr double bad = -std::numeric_limits<double>::infinity();
    double best[NCMAX][NL]{};
    for (int lo = 0; lo < NL; lo++)
        best[nc - 1][lo] = lo <= last_start_max ? score(nc - 1, lo, NL) : bad;
    for (int k = nc - 2; k >= 0; k--)
        for (int lo = 0; lo < NL; lo++) {
            best[k][lo] = bad;
            for (int hi = lo + 1; hi < NL; hi++)
                best[k][lo] = std::max(best[k][lo], std::min(score(k, lo, hi), best[k + 1][hi]));
        }
    std::array<int, NCMAX + 1> cut{};
    cut[nc] = NL;
    for (int k = 0; k + 1 < nc; k++)
        for (int hi = cut[k] + 1; hi < NL; hi++)
            if (std::min(score(k, cut[k], hi), best[k + 1][hi]) >= best[0][0]) {
                cut[k + 1] = hi;
                break;
            }
    return cut;
}

}  // namespace dsv4
