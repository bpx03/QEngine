// The start on four cards (capi.cpp): what gives way when the cards are too small for everything at once. 16 GB cards hold the model and hardly more, 24 and 32 GB cards have room for all of it: which one
// it is follows from the free memory at the start, not from the card's name. No CUDA here: tests/mistral5_start_plan_unit.cpp goes through cards of 16 to 32 GB.
// Order, each step only when the one before is not enough for the target (context and pool):
//   1. the K/V rows go to host RAM (M5_KV=ram): 306 instead of 1,485 B a position and card; 1 to 2 % of the decode speed
//   2. buffers for steps of 16, then 8 rows instead of 32, and as many conversations at once; the others wait for their turn
//   3. a row cache of 8,192 instead of 32,768 rows a layer, 16,384 for steps of 32 rows (a card may need 512 for each row of a step; what does not fit is read from host RAM, slowly)
//   4. the least routed experts of each layer in host RAM, only as many as the target still lacks and at most COLD_MOST: every prompt chunk reads nearly all of them, so they cost the most
// Then the target shrinks: first the pool to one conversation, then the context, down to LEAST_CTX. A card that is too small for that too starts all the same (never refuse what loads): with as many
// experts in host RAM as it takes, slowly and with a warning, and where the machine cannot hold them there (StartNeed::most) with a smaller context, down to 8,192. A pool of a million comes before
// "no cold experts": several agents share it, and one that waits for room loses more than the 2 % that eight cold experts a layer cost.
// What is set (M5_KV, M5_SLOTS, M5_ROWS, M5_KV_CACHE_ROWS, M5_COLD) stays as it is.
// All of it is a guess from bytes that are counted, not measured, on four cards; pool_init takes what is really free after the load. A start that fails for lack of memory is planned again with less
#pragma once
#include <algorithm>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace m5 {
struct StartNeed {                     // of a card, GiB; step_vram.cuh
    double free = 0;                   // on the card with the least, less the reserve beside the pool
    double fixed = 0;                  // before the pool: 32 rows, all experts, without what grows with the context
    double row = 0, cold = 0;          // buffers of a row; one expert of every layer
    double state = 0;                  // recurrent state of a conversation, as pages of the pool
    int layers = 9;                    // with K/V
    int most = 512;                    // experts a layer that can lie in host RAM: 0 where a card or driver cannot map host memory for them, else what host RAM has room for
    double (*grows)(int rows) = nullptr;       // bytes a token of the context
    double (*pool)(bool ram) = nullptr;        // bytes a position of the pool
};
struct StartSet { bool kv = false, rows = false, cache = false, cold = false; int least = 1; };   // set by the user; least: rows for the conversations at once that were asked for (M5_SLOTS)
struct StartPlan {
    bool ram = false; int rows = 32, cache = 32768, cold = 0, ctx = 0;
    long long pool = 0;                // positions the target asks for
    bool ok = true, small = false;     // small: something gave way
};
constexpr int COLD_MOST = 32, COLD_ASKED = 96;   // experts a layer: that the plan takes by itself; for a context above PLAN_CTX, which somebody asked for
constexpr int PLAN_CTX = 262144, LEAST_CTX = 65536;   // LEAST_CTX: below it agents cannot work: many cold experts are better than that
constexpr long long PLAN_POOL = 1000000;

inline double start_gib(const StartNeed& n, const StartPlan& p) {   // what the plan needs on a card
    const int talks = std::min(p.rows, 8);     // conversations whose states have room beside the target's positions
    return n.fixed - (32 - p.rows) * n.row - p.cold * n.cold + talks * n.state + (p.ctx * n.grows(p.rows) + (double)p.pool * n.pool(p.ram) + (p.ram ? (double)n.layers * p.cache * 536 : 0.)) / 1073741824.;
}
// p: as set, or the defaults; want: the context that was asked for
inline StartPlan start_plan(const StartNeed& n, StartPlan p, const StartSet& set, int want) {
    p.cold = std::min(p.cold, 512);        // (as load.cuh)
    const StartPlan first = p;
    auto fits = [&](const StartPlan& q) { return start_gib(n, q) <= n.free; };
    struct Target { int ctx; long long pool; int cold; };
    std::vector<Target> to;                // the largest first
    auto target = [&](int ctx, long long pool, int cold) { to.push_back({ctx, std::max<long long>(ctx, pool), std::min(cold, n.most)}); };
    want = std::max((want + 4095) / 4096 * 4096, 8192);   // (the engine's own steps)
    const int most = want > PLAN_CTX ? COLD_ASKED : COLD_MOST;
    target(want, PLAN_POOL, most), target(want, want, most);
    if (want > PLAN_CTX) target(PLAN_CTX, PLAN_POOL, COLD_MOST), target(PLAN_CTX, PLAN_CTX, COLD_MOST);
    int c = std::min(want, PLAN_CTX);
    for (; c / 2 >= LEAST_CTX; c = c / 2 / 4096 * 4096) target(c / 2 / 4096 * 4096, 0, COLD_MOST);
    for (; c >= 8192; c = c / 2 / 4096 * 4096) target(c, 0, 512);
    for (size_t step = 0; step < to.size(); step++) {
        p = first, p.ctx = to[step].ctx, p.pool = to[step].pool;
        auto done = [&] { p.small = p.ram != first.ram || p.rows != first.rows || p.cache != first.cache || p.cold != first.cold || step; return p; };
        if (fits(p)) return done();
        if (!set.kv) { p.ram = true; if (fits(p)) return done(); }
        if (!set.rows) for (int r : {16, 8}) if (r < p.rows && r >= set.least) { p.rows = r; if (fits(p)) return done(); }
        if (p.ram && !set.cache) { p.cache = std::min(p.cache, std::max(8192, 512 * p.rows)); if (fits(p)) return done(); }
        if (!set.cold) {
            const int k = std::max(0, (int)((start_gib(n, p) - n.free) / n.cold) + 1);
            if (k <= to[step].cold) { p.cold = k; return done(); }
        }
    }
    p.ctx = 8192, p.pool = 8192, p.ok = false, p.small = true;
    return p;
}
// one line: what was chosen and what it costs
inline std::string start_line(const StartNeed& n, const StartPlan& p, const StartPlan& first, int want) {
    char b[1024];
    std::string s;
    snprintf(b, sizeof b, "mistral5: 4 cards, %.1f GiB free on the fullest beside the reserve: ", n.free);
    s = b;
    if (!p.small) return s + (first.ram || first.cold > 0 ? "your settings fit as they are" : "everything stays in VRAM");
    if (!p.ok) {
        const int lacks = std::min(512, (int)((start_gib(n, p) - n.free) / n.cold) + 1 + p.cold);   // experts a layer in host RAM that would make it fit
        snprintf(b, sizeof b, "not enough. The engine needs %.1f GiB a card with a context of 8,192 tokens, %d rows and %d experts a layer in host RAM. ", start_gib(n, p), p.rows, p.cold);
        s += b;
        if (lacks <= n.most) snprintf(b, sizeof b, "Free VRAM on every card, or set M5_COLD=%d (experts a layer in host RAM; slow), M5_KV=ram, M5_ROWS=8, QE_RESERVE_GB=0.5", lacks);
        else if (!n.most) snprintf(b, sizeof b, "It would fit with %d of them there, but a card or its driver cannot map host memory for them. Free VRAM on every card, or set M5_KV=ram, M5_ROWS=8, QE_RESERVE_GB=0.5", lacks);
        else snprintf(b, sizeof b, "It would fit with %d of them there, but host RAM has room for %d. Free VRAM on every card or host RAM, or set M5_KV=ram, M5_ROWS=8, QE_RESERVE_GB=0.5", lacks, n.most);
        return s + b;
    }
    if (p.ram && !first.ram) s += "K/V rows in host RAM (decode 1 to 2 % slower; M5_KV=split keeps them on the cards), ";
    if (p.rows != first.rows) { snprintf(b, sizeof b, "at most %d rows a step and %d conversations at once, more wait for their turn (M5_ROWS), ", p.rows, p.rows); s += b; }
    if (p.cache != first.cache) { snprintf(b, sizeof b, "row cache of %d rows a layer (M5_KV_CACHE_ROWS), ", p.cache); s += b; }
    if (p.cold > first.cold) { snprintf(b, sizeof b, "%d of 512 experts a layer in host RAM, the least routed (M5_COLD; estimate: one conversation %.0f %% slower, every prompt chunk %.0f ms more), ", p.cold, 0.3 * p.cold, 1.8 * p.cold); s += b; }
    if (p.cold > first.cold && p.cold > COLD_MOST && p.ctx <= PLAN_CTX) s += "WARNING this is slow, the cards are nearly full (free VRAM on every card, or QE_RESERVE_GB=0.5), ";
    if (p.ctx < want) { snprintf(b, sizeof b, "context %d instead of %d tokens, ", p.ctx, want); s += b; }
    snprintf(b, sizeof b, "for a context of %d and a pool of about %lld tokens", p.ctx, p.pool);
    return s + b;
}
}  // namespace m5
