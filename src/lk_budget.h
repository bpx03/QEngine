#pragma once
#include <algorithm>
#include <vector>

namespace lkb {

inline int cap(int maxm, int nrun, int kb) {
    const int n = std::max(1, nrun);
    return std::max(kb, maxm - (n - 1) * (kb + 1) - 1);
}

inline void fit(std::vector<int>& rows, std::vector<int>& lims, int kb, int maxm) {
    int m = 0;
    for (int r : rows) m += r;
    while (m > maxm) {
        const size_t j = std::max_element(rows.begin(), rows.end()) - rows.begin();
        if (rows[j] <= kb + 1) break;
        const int cut = std::min(rows[j] - (kb + 1), m - maxm);
        rows[j] -= cut;
        lims[j] = std::min(lims[j], rows[j] - 1);
        m -= cut;
    }
}

}
