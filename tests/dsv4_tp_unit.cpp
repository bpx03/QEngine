// CPU-only planner checks: g++ -std=c++20 -O2 -Isrc tests/dsv4_tp_unit.cpp -o /tmp/dsv4_tp_unit
#include "dsv4/dsv4_tp.h"

#include <cstdio>

using namespace dsv4;

constexpr bool shares_fit(int nc) {
    for (int owner = 0; owner < nc; owner++) {
        const auto plan = tp_shares(nc, owner);
        bool used[NCMAX]{};
        int g = 0, n = 0;
        for (int r = 0; r < nc; r++) {
            const int k = tp_card(owner, r);
            if (k < 0 || k >= nc || used[k] || (r == 0) != (k == owner)) return false;
            used[k] = true;
            const auto s = plan[k];
            // No holes/overlap in wq_b, wo_a and wo_b; positive g/row counts within the LL12 ring bounds.
            if (s.g0 != g || s.n0 != n || s.ng < 1 || s.ng > WO_GROUPS_MAX || s.nn < 32 || s.nn > WO_ROWS_MAX
                || s.nn % 32 || s.n0 % 32) return false;
            g += s.ng;
            n += s.nn;
        }
        if (g != 8 || n != 5120) return false;
    }
    return true;
}
static_assert(shares_fit(3) && shares_fit(6));
static_assert(tp_shares(3, 0)[0].ng == 2 && tp_shares(3, 0)[1].nn == 1728 && tp_shares(3, 0)[2].nn == 1696);
static_assert(tp_shares(6, 0)[2].ng == 2 && tp_shares(6, 0)[5].ng == 1 && tp_shares(6, 0)[5].n0 == 4288);
static_assert(tp_head_cut(3, 1) == 43088 && tp_head_cut(3, 2) == 86184);
static_assert(tp_head_cut(6, 1) == 21544 && tp_head_cut(6, 3) == 64640 && tp_head_cut(6, 5) == 107728);
static_assert(tp_head_cut(6, 6) == 129280);

int main() {
    const auto uniform = [](int, int lo, int hi) { return -(double)(hi - lo); };
    if (tp_layer_cuts(3, 37, uniform) != std::array<int, 7>{0, 12, 26, 40} ||
        tp_layer_cuts(6, 37, uniform) != std::array<int, 7>{0, 5, 12, 19, 26, 33, 40} ||
        tp_layer_cuts(6, 20, uniform) != std::array<int, 7>{0, 1, 2, 3, 4, 20, 40}) {
        puts("FAIL: balanced ownership, stable ties or the final-card constraint");
        return 1;
    }
    const int cap[6] = {6, 7, 5, 8, 7, 7};
    const auto cut = tp_layer_cuts(6, 37, [&](int k, int lo, int hi) { return (double)(cap[k] - (hi - lo)); });
    if (cut != std::array<int, 7>{0, 6, 13, 18, 26, 33, 40}) {
        puts("FAIL: partition doesn't account for different GPU budgets");
        return 1;
    }
    puts("DSV4 TP3/TP6: projection/head ranges, five-peer coverage and layer placement passed");
}
