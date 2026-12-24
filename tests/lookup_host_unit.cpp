// CPU check of src/common/lookup_host.h, the host twin of the device lookup scan (k_lk_scan + k_lk_emit of
// src/models/qfn/kernels/drafter_lookup.cuh, without regions and corpus).
// Build: g++ -std=c++20 -O2 -I src tests/lookup_host_unit.cpp -o /tmp/lhu && /tmp/lhu (or ctest)
// 1. lkb::Hist::find with an unbounded candidate list gives the device's answer (longest match <= 32, newest on ties) whenever
//    that match has >= 4 tokens, on random texts of small alphabets (many repeats) and on texts with copied spans.
// 2. With the default candidate cap: never a longer match than the device's, and every match it reports is real.
// 3. Adding tokens one by one, in pieces or all at once gives the same index.
// 5. cut: tokens taken back and others added give the index of a history that never had them.
// 4. lk_len: the device's length rule (k_lk_emit, rp = null): thresholds, the end of the history.
#include "common/lookup_host.h"

#include <cstdio>
#include <random>
#include <vector>

#define EXPECT(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
static int fails = 0;

struct Dev { int len = 0, j = -1; };
static Dev device_scan(const std::vector<int>& hd) {     // k_lk_scan: max over (s << 32 | j) of the candidates j < n - 1
    const int n = (int)hd.size();
    Dev b;
    unsigned long long best = 0;
    for (int j = 0; j < n - 1; j++) {
        if (hd[j] != hd[n - 1]) continue;
        int s = 1;
        while (s < 32 && j - s >= 0 && hd[j - s] == hd[n - 1 - s]) s++;
        const unsigned long long key = ((unsigned long long)s << 32) | (unsigned)j;
        if (key > best) best = key, b = {s, j};
    }
    return b;
}
static int device_len(const std::vector<int>& hd, const Dev& d, int mmin, int llo, int hi, int lmax) {   // k_lk_emit, rp = null
    const int n = (int)hd.size();
    int L = 0;
    if (d.len >= mmin) L = std::min(d.len >= hi ? lmax : llo, n - 1 - d.j);
    return L;
}

int main() {
    std::mt19937 rng(7);
    long cmp = 0, matched = 0, capped = 0;
    for (int round = 0; round < 400; round++) {
        const int alpha = 2 + round % 6, n = 50 + (int)(rng() % 1500);
        std::vector<int> t;
        while ((int)t.size() < n) {
            if (t.size() > 40 && rng() % 4 == 0) {           // a copied span, as an edit reply copies the file
                const int from = (int)(rng() % (t.size() - 20)), len = 5 + (int)(rng() % 40);
                for (int i = 0; i < len && (int)t.size() < n; i++) t.push_back(t[from + i]);
            } else t.push_back((int)(rng() % alpha) * 4099 + 17);
        }
        lkb::Hist full, cap, step;
        full.cand = 1 << 30;
        full.set(t.data(), 1), cap.set(t.data(), 1), step.set(t.data(), 1);
        for (int k = 1; k < n;) {
            const int piece = 1 + (int)(rng() % 7), m = std::min(piece, n - k);
            full.add(t.data() + k, m), cap.add(t.data() + k, m);
            for (int i = 0; i < m; i++) step.add(t.data() + k + i, 1);
            k += m;
            const std::vector<int> pre(t.begin(), t.begin() + k);
            const Dev d = device_scan(pre);
            const lkb::Hist::Match a = full.find(), c = cap.find(), s = step.find();
            cmp++;
            EXPECT(s.len == c.len && s.j == c.j);           // 3
            if (d.len >= lkb::Hist::G) {
                matched++;
                EXPECT(a.len == d.len && a.j == d.j);       // 1
                if (a.len != d.len || a.j != d.j) { printf("  round %d at %d: host %d@%d, device %d@%d\n", round, k, a.len, a.j, d.len, d.j); if (fails > 5) return 1; }
                for (int mmin : {4, 6, 8}) for (int hi : {8, 12, 16}) EXPECT(lkb::lk_len(a.len, full.follow(a), mmin, 4, hi, 7) == device_len(pre, d, mmin, 4, hi, 7));
            } else EXPECT(a.len == 0 || a.len < lkb::Hist::G);
            EXPECT(c.len <= d.len);                         // 2
            if (c.len) {
                capped += c.len < d.len;
                EXPECT(c.j >= 0 && c.j < k - 1);
                for (int q = 0; q < c.len; q++) EXPECT(pre[c.j - q] == pre[k - 1 - q]);
            }
        }
    }
    // 5. tokens taken back
    for (int round = 0; round < 400; round++) {
        const int alpha = 2 + round % 5;
        std::vector<int> t;
        lkb::Hist h;
        for (int op = 0; op < 60; op++) {
            if (rng() % 3 == 0) { const int n = (int)(rng() % (t.size() + 1)); t.resize(n), h.cut(n); }
            std::vector<int> more(rng() % 30);
            for (int& x : more) x = (int)(rng() % alpha);
            t.insert(t.end(), more.begin(), more.end()), h.add(more.data(), (int)more.size());
            lkb::Hist fresh;
            fresh.set(t.data(), (int)t.size());
            const lkb::Hist::Match a = h.find(), b = fresh.find();
            EXPECT(h.t == t && h.prev == fresh.prev && h.head == fresh.head && h.known == fresh.known && a.len == b.len && a.j == b.j);
            if (fails > 5) return 1;
        }
    }
    // 4. the rule
    EXPECT(lkb::lk_len(5, 100, 6, 4, 12, 7) == 0);
    EXPECT(lkb::lk_len(6, 100, 6, 4, 12, 7) == 4);
    EXPECT(lkb::lk_len(11, 100, 6, 4, 12, 7) == 4);
    EXPECT(lkb::lk_len(12, 100, 6, 4, 12, 7) == 7);
    EXPECT(lkb::lk_len(32, 3, 6, 4, 12, 7) == 3);        // the match ends 3 tokens before the history does
    EXPECT(lkb::lk_len(32, 0, 6, 4, 12, 7) == 0);
    // an edit: the reply copies a file of the prompt; after 12 copied tokens the next 7 come from the file
    {
        std::vector<int> file;
        for (int i = 0; i < 300; i++) file.push_back(1000 + (i * 7919) % 523);
        std::vector<int> h = {1, 2, 3};
        h.insert(h.end(), file.begin(), file.end());
        h.insert(h.end(), {4, 5});
        h.insert(h.end(), file.begin() + 100, file.begin() + 112);
        lkb::Hist x;
        x.set(h.data(), (int)h.size());
        const auto m = x.find();
        EXPECT(m.len == 12 && m.j == 3 + 111);
        EXPECT(lkb::lk_len(m.len, x.follow(m), 6, 4, 12, 7) == 7 && h[m.j + 1] == file[112]);
    }
    printf("lookup_host_unit: %ld positions compared, %ld with a device match >= 4, %ld shorter under the cap of 64; %d failures\n", cmp, matched, capped, fails);
    return fails ? 1 : 0;
}
