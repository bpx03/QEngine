// KvPool with K/V in host RAM (sr = 5: a recurrent state's page q takes pool pages 5q .. 5q + 4, from the top): no page is held twice, the fixed pages (0 and 5 .. 9) are never
// dealt out, everything comes back, and sr = 1 deals out the same pages as before. Build: g++ -std=c++20 -I src/models/mistral5 tests/mistral5_kvram_pool_unit.cpp -o /tmp/kp && /tmp/kp
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <set>

#include "kv_pool.h"

using namespace m5;
static int bad = 0;
static void check(bool ok, const char* what) { if (!ok) bad++, printf("FAILED %s\n", what); }

int main() {
    const int N = 200, SR = 5;
    KvPool p(N, SR);
    check(p.total() == N - 1 - SR, "total");
    std::vector<PageSet> v(6);
    std::set<int> held;
    for (PageSet& s : v) {
        check(p.start(s, KVPG * 3 + 100), "start");
        for (int x : s.kv) check(held.insert(x).second && x != 0 && (x < SR || x >= 2 * SR), "K/V page once, not fixed");
        for (int q : s.st) { check(q >= 2 && (q + 1) * SR <= N, "state page in range"); for (int i = q * SR; i < (q + 1) * SR; i++) check(held.insert(i).second, "state pages once"); }
    }
    std::array<int, SPG> st{};
    check(p.take_st(st), "take_st");
    for (int q : st) for (int i = q * SR; i < (q + 1) * SR; i++) check(held.insert(i).second, "snapshot pages once");
    p.give_st(st);
    for (PageSet& s : v) p.give(s);
    check(p.left() == p.total(), "all back");
    PageSet big;
    check(!p.start(big, KVPG * 1000), "too large refused");
    check(p.left() == p.total(), "nothing kept after a refusal");
    KvPool a(40), b(40, 1);                                   // sr = 1: as before (states first, the lowest pages)
    PageSet x, y;
    a.start(x, KVPG * 2), b.start(y, KVPG * 2);
    check(x.kv == y.kv && x.st == y.st && x.st[0] == 2 && x.kv[0] == 6, "sr 1 unchanged");
    std::vector<char> m((100 << 20) + 123 + 64, (char)195);   // zero_host: all of it and nothing behind it, whatever its length
    const auto t0 = std::chrono::steady_clock::now();
    zero_host(m.data(), m.size() - 64);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    check(std::count(m.begin(), m.end() - 64, 0) == (long)m.size() - 64 && std::count(m.end() - 64, m.end(), (char)195) == 64, "zero_host");
    zero_host(m.data(), 0);
    printf("zero_host: %.0f GB/s\n", m.size() / s / 1e9);
    printf("%s: %d failures\n", bad ? "FAILED" : "ok", bad);
    return bad != 0;
}
