#pragma once
#include <algorithm>
#include <vector>

#ifdef __CUDACC__
#define LKB_HD __host__ __device__
#else
#define LKB_HD
#endif

namespace lkb {

struct ScanWin { int nc, start, total; bool ok; };

LKB_HD inline ScanWin scan_win(int nc_all, int ring, int scan_cap) {
    const int total = ring > 0 ? ring : nc_all;
    if (nc_all < 2 || total < 2) return {0, 0, total, false};
    const int nc = (scan_cap > 0 && total > scan_cap) ? scan_cap : total;
    return {nc, nc_all - nc, total, true};
}

LKB_HD inline int scan_pos(const ScanWin& w, int ring, int jj) {
    return ring > 0 ? (w.start + jj + w.total) % w.total : w.start + jj;
}

struct Ring {
    int cap = 0, pos = 0, fill = 0;
    bool wrapped = false;
    int begin(int n) {
        if (pos + n + 1 > cap) pos = 0, wrapped = true;
        return pos;
    }
    void end(int n) {
        pos += n + 1;
        fill = std::max(fill, pos);
    }
    int head() const { return wrapped ? pos : fill; }
    int size_word() const { return wrapped ? fill : 0; }
};

inline int cap(int maxm, int nrun, int kb) {
    const int n = std::max(1, nrun);
    return std::max(kb, maxm - (n - 1) * (kb + 1) - 1);
}

struct SegRows { int rows, lim; };

inline SegRows seg_rows(int want_rows, int rem, int k, int maxp) {
    const int r0 = want_rows > 0 ? want_rows : k + 1;
    const int remcap = rem > 0 ? rem - 1 : (1 << 20);
    const int cr = std::max(std::min(r0, std::min(maxp, remcap + 1)), k + 1);
    return {cr, std::min(cr - 1, remcap)};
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
