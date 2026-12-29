// KvPool with K/V in host RAM (sr = 5: a recurrent state's page q takes pool pages 5q .. 5q + 4, from the top): no page is held twice, the fixed pages (0 and 5 .. 9) are never
// dealt out, everything comes back, and sr = 1 deals out the same pages as before. Build: g++ -std=c++20 -I src/models/mistral5 tests/mistral5_kvram_pool_unit.cpp -o /tmp/kp && /tmp/kp
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <set>

#include "kv_pool.h"
#include "mistral5_cards.h"

using namespace m5;
static int bad = 0;
static void check(bool ok, const char* what) { if (!ok) bad++, printf("FAILED %s\n", what); }

static void spans(const int N, const int SR) {
    KvPool p(TS, N, SR);
    check(p.total() == N - 1 - SR, "total");
    std::vector<PageSet> v(6);
    std::set<int> held;
    for (PageSet& s : v) {
        check(p.start(s, KVPG * 3 + 100), "start");
        for (int x : s.kv) check(held.insert(x).second && x != 0 && (x < SR || x >= 2 * SR), "K/V page once, not fixed");
        for (int q : s.st) { check(q >= 2 && (q + 1) * SR <= N, "state page in range"); for (int i = q * SR; i < (q + 1) * SR; i++) check(held.insert(i).second, "state pages once"); }
    }
    StPages st{};
    check(p.take_st(st), "take_st");
    for (int q : st) for (int i = q * SR; i < (q + 1) * SR; i++) check(held.insert(i).second, "snapshot pages once");
    p.give_st(st);
    for (PageSet& s : v) p.give(s);
    check(p.left() == p.total(), "all back");
    PageSet big;
    check(!p.start(big, KVPG * 1000), "too large refused");
    check(p.left() == p.total(), "nothing kept after a refusal");
    // pages lent to the image encoder come from the bottom, the states from the top: with a conversation there and pages lent, another still finds its state [m5-kv-bits]
    PageSet a, b;
    const long long pb = kv_page_bytes((long long)KVCR * 9, kv_row_bytes(KV_K4), IXB8);
    check(p.start(a, KVPG) && p.lend(40 * pb, pb, 2 << 20, true, 4 * SPG) && p.start(b, KVPG), "a state beside lent pages");
    for (int q : b.st) for (int i = q * SR; i < (q + 1) * SR; i++) check(std::count(p.lent().begin(), p.lent().end(), i) == 0, "no state on a lent page");
    p.unlend(), p.give(a), p.give(b);
    check(p.left() == p.total(), "all back after a loan");
}
int main() {
    spans(200, 5), spans(300, 2);
    // the state page of every number of cards fits one page of 8- and 16-bit rows, whose bytes stay what the rows take, and two of 4-bit rows; on one card, where one misses it by 0.3 %, a larger one
    for (int ng = 1; ng <= MAXCARDS; ng++) for (int f = 0; f < KV_NFORMS; f++) {
        const Shape s = shape_of(ng);
        const long long st = s.SLY * (long long)(s.SBYTES + s.RBYTES), rows = kv_page_bytes((long long)KVCR * 9, kv_row_bytes(f), IXB8), pb = kv_page_bytes((long long)KVCR * 9, kv_row_bytes(f), IXB8, st);
        check((st + pb - 1) / pb == (f == KV_K4 && ng > 1 ? 2 : 1), "pages of a state");
        check(f == KV_K4 && ng == 1 ? pb > rows && pb < rows * 1.005 : pb == rows, "bytes of a page");
        check(pb % kv_row_bytes(f) == 0 && pb % IXB8 == 0 && pb % 16 == 0, "whole rows of both kinds");
        const long long few = kv_page_bytes((long long)KVCR * 8, kv_row_bytes(f), IXB8);   // without the MTP layer
        check(kv_page_bytes((long long)KVCR * 8, kv_row_bytes(f), IXB8, st) == few && (st + few - 1) / few == (f == KV_K4 ? 2 : 1), "no MTP layer: pages as they were");
    }
    // whole contexts from the start (pool 0): the pages that pool_init hands out, a state at a multiple of sr behind the rows, fit into the count, which load_own.cuh asks for too
    for (int ng = 1; ng <= MAXCARDS; ng++) for (int sr : {1, 2, 4, 5}) for (int ctx : {4096, 65536, 262144}) for (int seqs : {1, 3, 8}) {
        const Shape s = shape_of(ng);
        const int fixed = sr > 1 ? 2 * sr : POOL_FIXED;
        int at = fixed;
        for (int i = 0; i < seqs; i++) { at += kv_pages(ctx, s.KVPG); for (int g = 0; g < s.SPG; g++) at = ((at + sr - 1) / sr + 1) * sr; }
        check(at <= seqs * seat_pages(s, ctx, sr) + fixed, "every conversation finds its pages");
        check(seat_pages(s, ctx, sr) - kv_pages(ctx, s.KVPG) >= s.SPG * sr, "the whole state is counted");
    }
    KvPool a(TS, 40), b(TS, 40, 1);                                   // sr = 1: as before (states first, the lowest pages)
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
