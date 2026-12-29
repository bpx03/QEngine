// The start plan of Mistral 5 on one card (src/models/mistral5/memory_one.h): slots for the routed experts' halves and pinned host RAM, for cards of 24, 16 and 12 GB. No card.
//   g++ -std=c++20 -O1 -Isrc/models/mistral5 tests/mistral5_one_plan_unit.cpp -o one_plan && ./one_plan
// Checks: the measured start of the first build is met within 300 slots; nothing is ever negative or above the halves; less free memory, a longer context, more rows
// never give more slots; from 11 GiB free on every plan starts (0 slots is a start: every half is read at its home).
#include <cstdio>

#include "memory_one.h"

using namespace m5;
static int bad = 0, seen = 0;
static void chk(bool ok, const char* what) { seen++; if (!ok && bad++ < 20) printf("FAILED %s\n", what); }

// What the engine counts for one card (memory_need.cuh), as `m5_run --need 23.6` prints it ("slots" lines: front, later); the engine's own numbers against the measured ones: tests/mistral5_need_test.py
static OneAsk counted(OneAsk a) {
    a.tensors = (a.gdp8 ? 6.02 : 7.74) + a.rows * (0.0055 + a.ctx * 4 / ONE_GIB), a.later = 1.28 + std::min<double>((double)a.ctx, 264192.) * 528 / ONE_GIB * (a.ram ? 1.5 : 0.5);
    return a;
}
static OnePlan plan_of(double free, const OneAsk& a) { return one_plan(free, counted(a)); }

// one_after() as it was before a pool could be asked for: with nothing asked every bit stays
static double after_before(const OneAsk& a) {
    const double state = (a.ram ? 16 * 4 * 1081344. : 16 * 6082560.) / ONE_GIB;
    const int live = a.shared ? std::min(a.seqs, ONE_LIVE) : a.seqs, ctxs = a.shared ? 1 : a.seqs;
    return ONE_LATE + a.spare + a.later + (live + 1) * state + (a.ram ? 9. * a.cache * 536. / ONE_GIB : 0.) + (double)a.ctx * ctxs * 9. * (a.ram ? 136 : 660) / ONE_GIB;
}
static void pools() {
    auto ask = [](long long ctx, long long tokens, bool ram = true, bool gdp8 = true) { OneAsk a; a.ctx = ctx, a.seqs = a.rows = 32, a.shared = true, a.tokens = tokens, a.ram = ram, a.gdp8 = gdp8; return a; };
    for (long long ctx = 4096; ctx <= 1 << 20; ctx += 4096) for (bool ram : {true, false}) for (bool shared : {true, false}) for (int seqs : {1, 4, 32}) {
        OneAsk a = counted(ask(ctx, 0, ram)); a.shared = shared, a.seqs = seqs;
        chk(one_after(a) == after_before(a), "nothing asked: as before, every bit");
    }
    // measured 12-29, one RTX 3090, 32 conversations, 262,144 tokens, K/V rows in host RAM: 5.1 GiB kept by hand gave a pool of 2,936,832 tokens and 7,046 slots, about 8,700 with nothing asked
    const OnePlan none = plan_of(23.6, ask(262144, 0)), three = plan_of(23.6, ask(262144, 3000000));
    printf("\n24 GB card, 32 conversations, a pool of 3,000,000 tokens asked for: %d slots instead of %d (measured with 2,936,832: 7,046 instead of about 8,700)\n", three.slots, none.slots);
    chk(std::abs((none.slots - three.slots) - (8700 - 7046)) < 100, "the price in slots is the measured one");
    {
        OneAsk a = counted(ask(262144, 3000000));
        const double pool = one_after(a) - ONE_LATE - a.spare - a.later - 9. * a.cache * 536. / ONE_GIB;   // what is left for the pool: pages of 1,224 B a position
        chk((long long)(pool * ONE_GIB / 1253376.) * 1024 - 8192 >= 3000000 - 1024, "the pool that pool_init makes of it has what was asked for");
        chk(one_after(a) > 5.1 && one_after(a) - a.spare < 5.4, "about the 5.1 GiB that were kept by hand");
    }
    for (bool ram : {true, false}) for (bool gdp8 : {true, false}) for (double free : {23.6, 22.7, 15.08, 11.25}) for (long long ctx : {65536ll, 262144ll, 1048576ll}) {
        const OnePlan base = plan_of(free, ask(ctx, 0, ram, gdp8));
        int last = base.slots;
        for (long long tokens = 1 << 16; tokens < 100000000; tokens = tokens * 5 / 4) {
            const OnePlan p = plan_of(free, ask(ctx, tokens, ram, gdp8));
            chk(p.slots <= last, "a larger pool never gives more slots"), last = p.slots;
            chk(p.slots >= std::min(base.slots, ONE_LEAST) - 2, "the experts keep ONE_LEAST slots, or what they had");
            if (tokens <= ctx) chk(p.slots == base.slots, "a pool that has room anyway costs nothing");
        }
        // host RAM: with none free nothing but the context's rows; what is granted fits
        OneAsk a = counted(ask(ctx, 20000000, ram, gdp8));
        for (double host : {-5., 0., 4., 20., 80.}) {
            const long long got = one_grant(a, base.slots, host);
            const double need = (std::max(0ll, got - ctx) * (ram ? one_host_row() : 0.)) / ONE_GIB + (ram ? one_more(a, got) : 0.);   // the K/V rows, and the homes of the experts that leave the card
            chk(got <= a.tokens && need <= std::max(host, 0.) + 1e-3, "the host has room for what is granted");
            chk(!ram || host > 0 || got <= ctx, "no host RAM: no more than the context");
            chk(one_more(a, got) * ONE_GIB <= std::max(0, base.slots - ONE_LEAST) * ONE_PLACE + 1, "and the card");
        }
    }
    // K/V rows on the card: a state takes 16 pages, also with 4 bits, whose pages are 0.5 % too small for a state by themselves [m5-kv-bits]
    for (int kvb : {528, 272, 1024}) {
        const double mb = one_state(false, kvb) * ONE_GIB / 1e6, page = one_row(false, kvb) * 1024;
        printf("  K/V rows of %d B on the card: pages of %.0f B, %.1f MB a conversation's state\n", kvb, page, mb);
        chk(one_state(false, kvb) * ONE_GIB == 16 * page && mb * 1e6 >= 32. * (double)(shape_of(1).SBYTES + shape_of(1).RBYTES), "a state takes 16 pages, and they hold it");
        chk(page >= 9216. * (kvb + 132) && page < 9216. * (kvb + 132) * 1.006, "a page is as large as its rows, up to half a percent");
    }
    // 32 conversations on 24 GB with the K/V rows in host RAM: a short one takes 65 pages of index rows (its state 64), and what the plan leaves beyond its own count was 177 pages in a real start (2.7.3, 2026-12-29: 1,017 with
    // ONE_LIVE 8). 16 of them have to fit, as in 2.7.2 (1,080 pages): with 15 the last one waits for a whole reply
    chk(256 + (ONE_LIVE + 1) * 64 + one_fixed(true) / 1024 + 177 >= 16 * 65 + one_fixed(true) / 1024, "16 short conversations run at once on one card of 24 GB");
    chk(one_row(false) == 9 * 660 && one_state(false) * ONE_GIB == 16 * 6082560. && one_fixed(false) == 2048, "8 bits: every byte as before");
    {
        OneAsk a = counted(ask(262144, 0, false)), b = a; a.kvb = b.kvb = 272, b.mtp = false;
        const double pages = 256 * 3742992. + (ONE_LIVE + 1) * 16 * 3742992.;   // pool_init: the context, the live conversations' states and the spare's
        chk(std::abs((one_after(a) - ONE_LATE - a.spare - a.later) * ONE_GIB - pages) < 1, "4 bits: the plan keeps room for the pages that pool_init makes");
        chk(one_state(false, 272, false) * ONE_GIB > 2 * 16 * 3312144., "without the MTP layer a page of 4-bit rows is 13 % too small: two each");
        chk(one_after(b) > one_after(a), "and the plan knows it");
    }
    const OneAsk big = counted(ask(262144, 50000000));
    printf("  50,000,000 asked for: %lld tokens, %d slots stay; with 10 GiB of host RAM free: %lld\n", one_grant(big, none.slots, 1e6), plan_of(23.6, ask(262144, 50000000)).slots, one_grant(big, none.slots, 10));
    const OnePlan card = plan_of(23.6, ask(262144, 1000000, false));
    printf("  K/V rows on the card, 1,000,000 asked for: %d slots instead of %d\n", card.slots, plan_of(23.6, ask(262144, 0, false)).slots);
}

int main() {
    pools();
    // the first build's start (m5_run, 16,384 context with K/V on the card, one row, chunk 8,192, no drafter, 24,163 MiB free less 15 used): 8,001 slots with the two-card rule of 4 GiB kept and
    // 3.47 GiB free at the end, 0.75 of them the reserve: (3.47 - 0.75) GiB more = 1,747 slots would have fitted
    {
        OneAsk a; a.ctx = 16384, a.rows = 1, a.ram = false, a.mtp = false;
        a.tensors = 5.94, a.later = 1.28;                  // (the tensors as measured)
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
                const OnePlan p = plan_of(c.free, a);
                const double host = one_host_gib(p, a);
                printf("| %s | %lld | host RAM | %d (%d) | %d | %.1f | %d | %.1f | %.0f |\n", c.name, ctx, talks, a.rows, p.slots, 100. * p.slots / p.halves, p.homes, host, host + ONE_HOST_FREE + 8.);
                chk(p.slots >= 0 && p.slots <= p.halves && p.slots % 2 == 0 && p.homes >= a.homes_spare && p.sole >= 0, "slots and homes in range, slots in pairs");
            }
    // monotone
    for (double f = 11.; f <= 32.; f += 0.25) {
        OneAsk a;
        const OnePlan p = plan_of(f, a), q = plan_of(f + 0.25, a);
        chk(q.slots >= p.slots, "more free memory never gives fewer slots");
        OneAsk b = a; b.ctx *= 4;
        chk(plan_of(f, b).slots <= p.slots, "a longer context never gives more slots");
        b = a, b.rows = 32, b.seqs = 16;
        chk(plan_of(f, b).slots <= p.slots, "more conversations never give more slots");
        b = a, b.ram = false;
        chk(plan_of(f, b).slots <= p.slots, "K/V rows on the card never give more slots");
        b = a, b.gdp8 = false;
        chk(plan_of(f, b).slots <= p.slots, "the original mode never gives more slots");
        chk(p.pinned > 0 && one_host_gib(p, a) < 64., "the homes of a default start fit a 64 GB host's pins");
    }
    {   // the server: 32 conversations on one pool do not ask for 32 contexts
        OneAsk a; a.seqs = 32, a.rows = 32, a.shared = true;
        OneAsk one; one.rows = 32;
        const OnePlan p = plan_of(23.60, a), q = plan_of(23.60, one);
        printf("\n24 GB card, the server's 32 conversations on one pool, steps of 32 rows: %d slots (one conversation: %d)\n", p.slots, q.slots);
        chk(p.slots > 6000 && p.slots <= q.slots, "a shared pool leaves the slots of one context less the states of 8 conversations");
    }
    {   // a 64 GB host: 262K, one talk, 24 GB card
        OneAsk a;
        const OnePlan p = plan_of(23.60, a);
        printf("\n24 GB card, 262K, one talk: %d slots (%d sole), %d homes, %.1f GiB pinned in all\n", p.slots, p.sole, p.homes, one_host_gib(p, a));
        chk(one_host_gib(p, a) + ONE_HOST_FREE < 58.9, "a 64 GB machine (58.9 GiB available) starts the default");
    }
    printf("%s: %d of %d checks failed\n", bad ? "FAILED" : "ok", bad, seen);
    return bad != 0;
}
