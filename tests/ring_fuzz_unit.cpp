#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "models/qfn/drafter_lookup.h"

static int fails = 0;
#define EXPECT(c) do { if (!(c)) { if (fails++ < 20) printf("FAIL line %d: %s\n", __LINE__, #c); } } while (0)

static unsigned long long kernel_key(const std::vector<int>& cd, int head, int ring, int scan_cap, const std::vector<int>& hd, size_t& max_read) {
    const lkb::ScanWin win = lkb::scan_win(head, ring, scan_cap);
    if (!win.ok) return 0;
    const int n = (int)hd.size();
    if (n < 1) return 0;
    const int last = hd[n - 1];
    unsigned long long key = 0;
    for (int jj = 0; jj < win.nc - 1; jj++) {
        const int j = lkb::scan_pos(win, ring, jj);
        max_read = std::max(max_read, (size_t)j + 1);
        if (j + 1 < win.total && cd[j] == last && cd[j + 1] >= 0) {
            int s = 1;
            while (s < 32 && j - s >= 0 && n - 1 - s >= 0 && cd[j - s] == hd[n - 1 - s]) s++;
            const unsigned long long k2 = ((unsigned long long)s << 32) | (unsigned)j;
            key = k2 > key ? k2 : key;
        }
    }
    return key;
}

static unsigned long long ref_key(const std::vector<int>& cd, const lkb::Ring& rg, int scan_cap, const std::vector<int>& hd) {
    std::vector<int> chron;
    std::vector<int> phys;
    if (rg.wrapped) {
        for (int p = rg.pos; p < rg.fill; p++) chron.push_back(cd[p]), phys.push_back(p);
        for (int p = 0; p < rg.pos; p++) chron.push_back(cd[p]), phys.push_back(p);
    } else {
        for (int p = 0; p < rg.fill; p++) chron.push_back(cd[p]), phys.push_back(p);
    }
    const int tot = (int)chron.size();
    if (tot < 2 || rg.head() < 2) return 0;
    const int nc = (scan_cap > 0 && tot > scan_cap) ? scan_cap : tot;
    const int n = (int)hd.size();
    if (n < 1) return 0;
    const int last = hd[n - 1];
    unsigned long long key = 0;
    for (int i = tot - nc; i <= tot - 2; i++) {
        if (chron[i] != last || chron[i + 1] < 0) continue;
        int s = 1;
        while (s < 32 && i - s >= 0 && n - 1 - s >= 0 && chron[i - s] == hd[n - 1 - s]) s++;
        const unsigned long long k2 = ((unsigned long long)s << 32) | (unsigned)phys[i];
        key = k2 > key ? k2 : key;
    }
    return key;
}

int main(int argc, char** argv) {
    const double seconds = argc > 1 ? atof(argv[1]) : 0.0;
    const long long max_rounds = seconds > 0 ? -1 : 3000;
    const unsigned seed = argc > 2 ? (unsigned)strtoul(argv[2], nullptr, 10) : 7;
    std::mt19937 rng(seed);
    auto R = [&](int n) { return (int)(rng() % (unsigned)n); };
    const auto t0 = std::chrono::steady_clock::now();
    long long rounds = 0, compared = 0, matched = 0;
    while (max_rounds >= 0 ? rounds < max_rounds : std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < seconds) {
        rounds++;
        const int cap = 6 + R(200);
        const int alpha = 2 + R(5);
        lkb::Ring rg{cap, 0, 0, false};
        std::vector<int> cd(cap + 64, -1);
        const int adds = 1 + R(80);
        for (int a = 0; a < adds; a++) {
            int n = 1 + R(R(3) == 0 ? cap : cap / 3 + 1);
            if (n > cap - 1) n = cap - 1;
            const int wp = rg.begin(n);
            if (wp < 0 || wp + n + 1 > cap) { EXPECT(false); continue; }
            for (int i = 0; i < n; i++) cd[wp + i] = R(alpha);
            cd[wp + n] = -1;
            rg.end(n);
            const int head = rg.head(), ring = rg.size_word();
            for (int q = 0; q < 3; q++) {
                std::vector<int> hd(1 + R(40));
                for (auto& x : hd) x = R(alpha);
                if (R(2) && head > 12) {
                    const int st = R(head - 10), len = 1 + R(std::min(33, head - st - 1));
                    hd.clear();
                    for (int i = 0; i < len; i++) if (cd[st + i] >= 0) hd.push_back(cd[st + i]); else hd.clear();
                    if (hd.empty()) hd.push_back(R(alpha));
                }
                const int scan_cap = R(3) == 0 ? 0 : 1 + R(cap * 2);
                size_t max_read = 0;
                const auto k = kernel_key(cd, head, ring, scan_cap, hd, max_read);
                const auto r = ref_key(cd, rg, scan_cap, hd);
                compared++;
                matched += k != 0;
                if (k != r) { EXPECT(k == r); printf("  cap %d pos %d fill %d wrapped %d scan %d key %llx ref %llx\n", cap, rg.pos, rg.fill, rg.wrapped, scan_cap, k, r); }
                EXPECT(max_read <= (size_t)cap + 64);
            }
        }
    }
    printf("ring_fuzz_unit: %lld rounds, %lld scans compared (%lld with a match), %d failures\n", rounds, compared, matched, fails);
    return fails ? 1 : 0;
}
