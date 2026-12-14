#pragma once
#include <algorithm>
#include <climits>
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
    const int rest = maxm - (n - 1) * (kb + 1) - 1;
    if (rest <= kb) return kb;
    const int share = (maxm - (n - 1) * (kb + 1)) / n;
    return std::max(kb, std::min(rest, n == 1 ? rest : share));
}

inline int row_ceiling(int maxm, int nrun, int kb) {
    const int n = std::max(1, nrun);
    const int k = std::max(1, kb);
    const int plain = n > INT_MAX / (k + 1) ? INT_MAX : n * (k + 1);
    const int paid = plain > INT_MAX - 14 ? INT_MAX : plain + 14;
    return maxm > 0 ? std::min(maxm, paid) : paid;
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


inline int alloc_rows(const int* match, const int* val, int kb, int n, int maxm, int* out, int ceiling) {
    if (n <= 0 || !out) return 0;
    const int base = std::max(0, kb) + 1;
    int sum = 0;
    for (int i = 0; i < n; i++) out[i] = base, sum += base;
    if (maxm <= n * base) return sum;
    const int slack = maxm - n * base;
    std::vector<int> room((size_t)n, 0);
    std::vector<long long> w((size_t)n, 0);
    long long wsum = 0;
    for (int i = 0; i < n; i++) {
        const int m = match ? std::max(0, std::min(match[i], maxm)) : 0;
        int hi = 1 + m;
        if (ceiling > 0) hi = std::min(hi, ceiling);
        room[i] = std::max(0, hi - base);
        w[i] = val ? std::max(0, val[i]) : 0;
        if (w[i] == 0) w[i] = m;
        wsum += w[i];
    }
    if (wsum <= 0) return sum;
    int left = slack;
    for (int i = 0; i < n; i++) {
        const int add = (int)std::min<long long>((long long)slack * w[i] / wsum, room[i]);
        out[i] += add;
        left -= add;
    }
    while (left > 0) {
        int best = -1;
        for (int i = 0; i < n; i++) {
            if (out[i] - base >= room[i]) continue;
            if (best < 0) { best = i; continue; }
            const int ri = out[i] - base, rb = out[best] - base;
            const long long li = w[i] * out[best], lb = w[best] * out[i];
            bool take;
            if (li != lb) take = li > lb;
            else if (w[i] != w[best]) take = w[i] > w[best];
            else take = (room[i] - ri) > (room[best] - rb);
            if (take) best = i;
        }
        if (best < 0) break;
        out[best]++;
        left--;
    }
    sum = 0;
    for (int i = 0; i < n; i++) sum += out[i];
    return sum;
}
}
