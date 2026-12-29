// When the whole matrices of the prefill's owner (load_own.cuh) are worth their VRAM. No CUDA here: tests/mistral5_own_plan_unit.cpp compiles it too.
// They take VRAM from the K/V pool, up to 0.8 GiB a card, on every card. The pool with and without them is found here with the arithmetic that lays it out later (pool_init, KvRoom), card by card: a desktop on one
// card bounds an equal split, an uneven one goes round it. A context never gets shorter for them, and the image encoder keeps what it can borrow
#pragma once
#include "kv_plan.h"

namespace m5 {
struct OwnRoom {
    int ng = 0;                        // cards
    KvRoom q;                          // for an uneven split: Impl::kv_room()
    double free[MAXCARDS] = {};              // bytes that the equal split's pool can have on a card
    double page = 1; int fixed = 0, state = 0;   // equal split: bytes of a page on a card, pages of the spare sequence, of a conversation's state
    bool uneven = false;               // M5_KV_SPLIT=auto, where the cards can do it
    bool given = false; KvMap map;     // shares set by hand (M5_KV_SPLIT=4,1,4), where the cards can do it
    long long ask = 0;                 // positions that were asked for at most; 0: as many as fit
    long long host = 0;                // positions that host RAM has room for (K/V rows there); 0: does not bound the pool
    bool whole = false;                // the pool is given out before it is made (m5_run): it cannot be smaller
    int ctx = 0; bool p2p = true;
    int vis = -1; double image = 0;    // the card that encodes images, bytes of the largest one: borrowed from free pages of the pool there
};
struct OwnPool { long long n = 0, one = 0; double lend = 0; bool even = true; };   // positions, those of a single conversation; bytes of pages on the card that encodes images; the equal split
constexpr long long OWN_POOL = 1000000;   // without P2P the pool keeps at least this and one whole context (memory_start.h: PLAN_POOL, for the same reason), with P2P twice that: there they win less
// where the pool stays smaller than that, or where a size was asked for, they may cost KV_POOL_LOSS of it
constexpr double OWN_SLACK = 64 << 20;    // the driver's rounding and what comes later: a start that fails for a few MB loads the model again

// the pool with `more` bytes in use on every card, as pool_init and pool_uneven will find it
inline OwnPool own_pool(const OwnRoom& r, const double (&more)[MAXCARDS]) {
    KvRoom q = r.q;
    const int ng = r.ng, pg = kv_page(ng);
    for (int g = 0; g < ng; g++) q.free[g] -= (long long)more[g];
    auto uneven = [&](const KvMap& m, int u) { return OwnPool{(u - 1ll) * pg, (u - 1ll) * pg, r.vis >= 0 ? (double)u * q.page(m, r.vis) : 0., false}; };
    auto bound = [&](int u) {
        if (r.ask) u = std::min<long long>(u, (r.ask + pg - 1) / pg + 1);
        return r.host ? (int)std::min<long long>(u, r.host / pg + 1) : u;
    };
    if (r.given) return uneven(r.map, std::max(bound(q.pages(r.map)), 1));
    double least = 1e30;
    for (int g = 0; g < ng; g++) least = std::min(least, r.free[g] - more[g]);
    const int most = (int)std::clamp(least / r.page, 0., 1e9);
    int n = most;
    if (r.ask) n = std::min<long long>(n, r.ask / pg + r.fixed);
    if (r.host) n = std::min<long long>(n, r.host / pg + r.fixed);
    const long long even = (long long)std::max(n - r.fixed - r.state, 0) * pg;
    OwnPool p{(long long)std::max(n - r.fixed, 0) * pg, even, n * r.page};
    if (!r.uneven || n < most || (!r.ask && even >= 2ll * r.ctx)) return p;
    const int u = bound(q.pages(q.choose(1 << 24)));
    if (u < 2 || !kv_uneven_pays(even, (u - 1ll) * pg, r.ctx, r.ask, p.n - even)) return p;
    const KvMap m = q.choose(u);
    return uneven(m, std::min(u, q.pages(m)));
}
// was: the pool without them, is: with them. To be asked with OWN_SLACK more in use too: the split changes with the memory, so a little less of it can also mean a larger pool
inline bool own_worth(const OwnRoom& r, const OwnPool& was, const OwnPool& is) {
    if (is.n <= 0 || (is.one < r.ctx && is.one < was.one)) return false;
    if (was.even && !is.even) return false;                // an uneven split costs a step 2.3 % (four conversations behind 110K): on a day of agents, 94 % of it writing, more than the matrices bring
    if (r.vis >= 0 && is.lend < std::min(was.lend, r.image)) return false;
    if (is.n >= was.n) return true;                        // the pool does not feel it
    if (r.whole) return false;
    if (is.n >= was.n * (1 - KV_POOL_LOSS)) return true;
    return !r.ask && is.n >= (r.p2p ? 2 : 1) * std::max<long long>(OWN_POOL, r.ctx);
}
}  // namespace m5
