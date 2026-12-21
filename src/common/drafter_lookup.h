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

// [q4-lk-dfl-adapt] lookup steps beside the DFlash2 drafter. A history match must be longer when the history is long
// (chance matches of 16 tokens grow with it: the RULER failure was a 16-token match at 32K, while 132 of 158 lookup
// steps of HE+ / edit replies had matches of >= 32): hi_long tokens past ctx history tokens (ctx <= 0: off)
LKB_HD inline int dfl_hi(int n, int hi, int hi_long, int ctx) { return (ctx > 0 && n > ctx && hi_long > hi) ? hi_long : hi; }

// per conversation: a lookup step that accepts fewer than half of its drafts turns lookup steps off for `off` steps
// (base, doubling with each failure in a row up to max); a lookup step that accepts at least half ends the run
struct LkAdapt {
    int off = 0;   // steps left without lookup
    int miss = 0;  // failed lookup steps in a row
};
inline void lk_after_step(LkAdapt& s, bool lookup, int drafts, int emitted, int base, int max) {
    if (lookup && drafts > 0) {
        const int acc = emitted - 1;
        if (2 * acc >= drafts) { s.miss = 0; return; }  // (review L6: any step that is not a failure ends the run)
        if (base > 0) {
            s.miss = std::min(s.miss + 1, 20);
            long long o = (long long)base << (s.miss - 1);
            s.off = (int)std::min<long long>(o, std::max(base, max));
            return;
        }
        return;
    }
    if (s.off > 0) s.off--;
}
inline bool lk_allowed(const LkAdapt& s) { return s.off == 0; }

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
