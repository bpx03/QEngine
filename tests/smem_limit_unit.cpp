// CPU-only unit test of src/common/smem_limit.h: the per-card shared-memory limit of a kernel is never lowered.
#include "common/smem_limit.h"

#include <cstdio>

static int fails = 0;
#define EXPECT(c)                                                     \
    do {                                                              \
        if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); fails++; } \
    } while (0)

int main() {
    SmemLimits lim;
    int card[2] = {0, 0}, calls = 0;  // the "driver": one limit per card for kernel a
    const int a = 0, b = 0;
    auto set = [&](int dev, const void* k, int bytes) {
        return lim.raise(dev, k, bytes, [&] { calls++; if (k == &a) card[dev] = bytes; return 0; });
    };
    // Qwen4, 2 cards, context 600,000: the TP rank needs 37 segments (75,776 B), the D3 worker (context 262,144) 32
    EXPECT(set(0, &a, 75776) == 0 && card[0] == 75776);
    EXPECT(set(0, &a, 65536) == 0 && card[0] == 75776);  // the last worker to load does not lower it
    // the default context: the D3 worker needs more than the TP rank (65,536 against 32,768 B): raised, as before
    EXPECT(set(1, &a, 32768) == 0 && set(1, &a, 65536) == 0 && card[1] == 65536);
    // the same value again: no call; another kernel on the card has its own limit
    const int c0 = calls;
    EXPECT(set(1, &a, 65536) == 0 && calls == c0);
    EXPECT(set(0, &b, 1024) == 0 && calls == c0 + 1 && card[0] == 75776);
    // a refused value is reported and not remembered: the next worker's smaller one is applied
    SmemLimits l2;
    int v = 0;
    EXPECT(l2.raise(0, &a, 200000, [&] { return 1; }) == 1);
    EXPECT(l2.raise(0, &a, 4096, [&] { v = 4096; return 0; }) == 0 && v == 4096);
    if (!fails) printf("smem_limit_unit: PASS\n");
    return fails != 0;
}
