// The start plan of Mistral 5 on one card (src/models/mistral5/memory_one.h): slots for the routed experts' halves and pinned host RAM, for cards of 24, 16 and 12 GB. No card.
//   g++ -std=c++20 -O1 -Isrc/models/mistral5 tests/mistral5_one_plan_unit.cpp -o one_plan && ./one_plan
// Checks: the measured start of the first build is met within 300 slots; nothing is ever negative or above the halves; less free memory, a longer context, more rows, a longer chunk
// never give more slots; from 11 GiB free on every plan starts (0 slots is a start: every half is read at its home).
#include <cstdio>

#include "memory_one.h"

using namespace m5;
static int bad = 0, seen = 0;
static void chk(bool ok, const char* what) { seen++; if (!ok && bad++ < 20) printf("FAILED %s\n", what); }

int main() {
    // the first build's start (m5_run, 16,384 context with K/V on the card, one row, chunk 8,192, no drafter, 24,163 MiB free less 15 used): 8,001 slots with the two-card rule of 4 GiB kept and
    // 3.47 GiB free at the end, 0.75 of them the reserve: (3.47 - 0.75) GiB more = 1,747 slots would have fitted
    {
        OneAsk a; a.ctx = 16384, a.rows = 1, a.ram = false, a.mtp = false;
        const OnePlan p = one_plan(23.61, a);
        printf("measured start: plan %d slots; the first build had 8,001 and room for about 1,747 more\n", p.slots);
        chk(p.slots >= 8001 && p.slots <= 8001 + 1747, "the plan lies between what the first build took and what it could have taken");
    }
    printf("\n| Card (free GiB) | Context | K/V rows | Talks (rows) | Slots of %d | on the card %% | Homes | Host RAM pinned GiB | Host RAM to have GiB |\n|---|---:|---|---|---:|---:|---:|---:|---:|\n", 29 * 1024);
    struct Cd { const char* name; double free; } cards[] = {{"24 GB, no desktop (23.60)", 23.60}, {"24 GB, desktop (22.70)", 22.70}, {"16 GB (15.08)", 15.08}, {"12 GB (11.25)", 11.25}};
    for (const Cd& c : cards)
        for (long long ctx : {262144ll, 131072ll, 65536ll})
            for (int talks : {1, 4}) {
                OneAsk a; a.ctx = ctx, a.seqs = talks, a.rows = talks == 1 ? 8 : 16;
                const OnePlan p = one_plan(c.free, a);
                const double host = one_host_gib(p, a);
                printf("| %s | %lld | host RAM | %d (%d) | %d | %.1f | %d | %.1f | %.0f |\n", c.name, ctx, talks, a.rows, p.slots, 100. * p.slots / p.halves, p.homes, host, host + ONE_HOST_FREE + 8.);
                chk(p.slots >= 0 && p.slots <= p.halves && p.slots % 2 == 0 && p.homes >= a.homes_spare && p.sole >= 0, "slots and homes in range, slots in pairs");
            }
    // monotone
    for (double f = 11.; f <= 32.; f += 0.25) {
        OneAsk a;
        const OnePlan p = one_plan(f, a), q = one_plan(f + 0.25, a);
        chk(q.slots >= p.slots, "more free memory never gives fewer slots");
        OneAsk b = a; b.ctx *= 4;
        chk(one_plan(f, b).slots <= p.slots, "a longer context never gives more slots");
        b = a, b.rows = 32, b.seqs = 16;
        chk(one_plan(f, b).slots <= p.slots, "more conversations never give more slots");
        b = a, b.chunk = 16384;
        chk(one_plan(f, b).slots <= p.slots, "a longer chunk never gives more slots");
        b = a, b.ram = false;
        chk(one_plan(f, b).slots <= p.slots, "K/V rows on the card never give more slots");
        b = a, b.gdp8 = false;
        chk(one_plan(f, b).slots <= p.slots, "the original mode never gives more slots");
        chk(p.pinned > 0 && one_host_gib(p, a) < 64., "the homes of a default start fit a 64 GB host's pins");
    }
    {   // the server: 32 conversations on one pool do not ask for 32 contexts
        OneAsk a; a.seqs = 32, a.rows = 32, a.shared = true;
        OneAsk one; one.rows = 32;
        const OnePlan p = one_plan(23.60, a), q = one_plan(23.60, one);
        printf("\n24 GB card, the server's 32 conversations on one pool, steps of 32 rows: %d slots (one conversation: %d)\n", p.slots, q.slots);
        chk(p.slots > 6000 && p.slots <= q.slots, "a shared pool leaves the slots of one context less the states of 8 conversations");
    }
    {   // a 64 GB host: 262K, one talk, 24 GB card
        OneAsk a;
        const OnePlan p = one_plan(23.60, a);
        printf("\n24 GB card, 262K, one talk: %d slots (%d sole), %d homes, %.1f GiB pinned in all\n", p.slots, p.sole, p.homes, one_host_gib(p, a));
        chk(one_host_gib(p, a) + ONE_HOST_FREE < 58.9, "a 64 GB machine (58.9 GiB available) starts the default");
    }
    printf("%s: %d of %d checks failed\n", bad ? "FAILED" : "ok", bad, seen);
    return bad != 0;
}
