// When the prefill's owner gets whole matrices (src/models/mistral5/load_own_plan.h): what the K/V pool may lose for them. No cards. Three cards of 24 GB
// Build: g++ -std=c++20 -I src -I src/models/mistral5 tests/mistral5_own_plan_unit.cpp -o /tmp/op && /tmp/op
#include <cstdio>
#include <string>

#include "models/mistral5/load_own_plan.h"
#include "mistral5_cards.h"

using namespace m5;
static int bad = 0, seen = 0;
static void chk(bool ok, const std::string& what) { seen++; if (!ok && bad++ < 20) printf("FAILED %s\n", what.c_str()); }
constexpr double GI = 1073741824., MI = 1048576.;
constexpr double WHOLE[4] = {0, 98 * MI, 641 * MI, 839 * MI}, BUFS[4] = {126 * MI, 130 * MI, 107 * MI, 80 * MI};   // the GDP's wo, with the experts' feed-forward, with the dense ones; the prompts' buffers beside them
static_assert(NG == 3);

// GiB of the cards above their reserve, with the buffers of the equal split and before the pool: K/V rows in host RAM (ram) or on the cards; rows of a step
static OwnRoom three(double a, double b, double c, int ctx, bool ram = true, int rows = 32) {
    OwnRoom r;
    const double g[3] = {a, b, c};
    const KvMap e = kv_even();
    KvRoom& q = r.q;
    r.ng = q.ng = NG, q.nl = 9, q.kvb = 528, q.ixb = 132, q.ctx = ctx, q.win = 129 * KVPG, q.rows = rows, q.cache = 32768, q.sb = 4980736, q.keep = KV_KEEP_SEQS * SPG + 1, q.counts = true;
    for (int i = 0; i < 3; i++) {
        q.free[i] = (long long)((g[i] - UNEVEN_SPARE) * GI) + kv_rsc_bytes(e, rows, ctx, true) + kv_isc_bytes(e, i, rows, ctx) + kv_rows_bytes(e, i, ctx, q.win, 528, 132, true);
        r.free[i] = g[i] * GI - (ram ? 9. * 32768 * 536 : 0.);
    }
    r.page = 1024. * 9 * (ram ? 136 : 660), r.state = ram ? 20 : 4, r.fixed = ram ? 10 : 2, r.uneven = ram, r.ctx = ctx;
    return r;
}
static OwnPool pool(const OwnRoom& r, int k, double slack = 0) { double x[MAXCARDS]; for (double& y : x) y = WHOLE[k] + BUFS[k] + slack; return own_pool(r, x); }
static int pick(const OwnRoom& r) { for (int k : {3, 2, 1}) if (own_worth(r, pool(r, 0), pool(r, k)) && own_worth(r, pool(r, 0), pool(r, k, OWN_SLACK))) return k; return 0; }   // as Impl::own_plan

int main() {
    // equal cards
    OwnRoom r = three(2.5, 2.5, 2.5, 262144);
    const long long n0 = pool(r, 0).n, n3 = pool(r, 3).n;
    printf("  2.5 GiB a card: pool %lld positions, %lld with all of the matrices\n", n0, n3);
    chk(n0 > 5000000 && n0 - n3 > 1700000 && n0 - n3 < 2100000, "the pool shrinks by the bytes of every card");
    chk(pick(r) == 3, "with P2P a pool of 2 million and more is enough");
    r = three(1.6, 1.6, 1.6, 262144);
    chk(pool(r, 0).n > 2500000 && pick(r) == 1, "with P2P the pool does not fall under 2 million for them: the output projections alone cost less than a twelfth");
    r.p2p = false;
    chk(pick(r) == 3, "without P2P a pool of a million is enough");
    r = three(1.6, 1.6, 1.6, 1 << 20), r.p2p = false;
    chk(pool(r, 3, OWN_SLACK).one >= 1 << 20 ? pick(r) == 3 : pick(r) < 3, "also for a context of a million, where it still fits");
    r = three(1.6, 1.6, 1.6, 262144), r.ask = 1200000;
    chk(pick(r) == 3, "1.2 million asked for: both fit");
    r.ask = 2600000;
    chk(pick(r) == 1, "2.6 million asked for: they come first");
    r.ask = 0, r.host = 900000;
    chk(pick(r) == 3, "host RAM bounds the pool: the VRAM is free");
    // images: the encoder borrows free pages of the pool on its card
    r = three(1.6, 1.6, 1.6, 262144), r.p2p = false, r.vis = 2, r.image = 900 * MI;
    chk(pool(r, 0).lend > r.image && pool(r, 3).lend < r.image && pick(r) < 3, "never at the cost of the largest image");
    r.image = 400 * MI;
    chk(pick(r) == 3, "a smaller one still finds its room");
    // shares set by hand (M5_KV_SPLIT=4,1,4): the pool is the one of those shares, not of equal ones. Three equal cards: the outer two hold four times as much each
    int h414[MAXCARDS] = {43, 43, 43};
    h414[kv_turn(1)] = 10;
    r = three(1.9, 1.9, 1.9, 1 << 20), r.uneven = false, r.given = true, r.map = kv_map(h414), r.ask = 2000000;
    printf("  shares 43 / 10 / 43 set by hand, 1.9 GiB a card: %lld positions, %lld with all of the matrices\n", pool(r, 0).n, pool(r, 3).n);
    chk(pool(r, 0).n > 1900000 && pool(r, 3).n < 1 << 20 && pick(r) < 3, "shares set by hand: the context is not cut for the matrices");
    r = three(3.89, 1.2, 4.3, 1 << 20), r.uneven = false, r.given = true, r.map = kv_map(h414), r.ask = 3000000;
    chk(pool(r, 0).n >= 2950000 && pick(r) > 0, "shares set by hand that go round the desktop's card leave room for matrices");
    // The owner's machine, three RTX 3090, card 1 with the desktop: 1M context, 3 million positions asked for, images on card 2. The log of 12-22 19:46, with what the one range and the buffers of the
    // scores give back; then a desktop that takes more, and less
    printf("  the owner's start, by what the desktop takes more than on 12-22:\n");
    int last = 3, evens = 0;
    bool was_even = true;
    for (int more = -600; more <= 1000; more += 50) {
        OwnRoom u = three(3.89, 1.705 - more / 1024., 4.30, 1 << 20);
        u.ask = 3000000, u.vis = 2, u.image = 1084 * MI;
        const int k = pick(u);
        const OwnPool was = pool(u, 0), is = pool(u, k);
        if (more % 200 == 0) printf("  %5d MiB: %s, pool %lld instead of %lld positions\n", more, k == 3 ? "all of them" : k == 2 ? "without the dense ones" : k ? "wo alone" : "none", is.n, was.n);
        const std::string s = "the owner's start, desktop " + std::to_string(more) + " MiB larger";
        chk(k <= last || was.even != was_even, s + ": a larger desktop never brings more matrices, while the split is the same"), last = k, was_even = was.even;
        chk(!was.even || is.even, s + ": the equal split stays, writing is slower without it"), evens += was.even;
        if (more <= -500) chk(k == 3 && is.n >= 2750000, s + ": all of them, and the pool of 3 million");
        if (more <= 150) chk(k >= 1 && is.n >= 2750000, s + ": at least the output projections");
        chk(is.one >= std::min<long long>(was.one, 1 << 20) && is.n >= std::min(was.n, 2750000ll), s + ": never less than the context and what was asked for");
    }
    chk(last == 0 && evens > 10, "the owner's start: there is a desktop that leaves no room");
    // whatever is decided, the context fits beside them (a start that fails loads the model again), and every card can hold them
    int on[4] = {};
    for (int i = 0; i < 4000; i++) {
        auto rnd = [s = (unsigned)i * 2654435761u + 12345u]() mutable { s ^= s << 13, s ^= s >> 17, s ^= s << 5; return s / 4294967296.; };
        const double a = rnd() * 4, b = rnd() * 4, c = rnd() * 4;
        const bool ram = rnd() < 0.7;
        OwnRoom u = three(a, b, c, rnd() < 0.5 ? 262144 : 1 << 20, ram, rnd() < 0.5 ? 32 : 8);
        u.uneven &= rnd() < 0.7, u.p2p = rnd() < 0.5, u.ask = rnd() < 0.5 ? 0 : (long long)(rnd() * 4e6), u.host = rnd() < 0.7 ? 0 : (long long)(rnd() * 5e6), u.whole = !u.uneven && u.ask && rnd() < 0.3;
        const int k = pick(u);
        on[k]++;
        if (!k) continue;
        const OwnPool was = pool(u, 0), is = pool(u, k);
        chk(is.n > 0 && is.one >= std::min<long long>(was.one, u.ctx) && std::min({a, b, c}) * GI > WHOLE[k] + BUFS[k], "random cards: the context and every card's own bytes fit");
        chk(!u.ask || is.n >= was.n * (1 - KV_POOL_LOSS), "random cards: what was asked for");
        chk(!u.whole || is.n >= was.n, "random cards: a pool that is given out already");
        chk(!was.even || is.even, "random cards: the equal split stays");
    }
    printf("  random cards: none %d, wo alone %d, without the dense ones %d, all %d\n", on[0], on[1], on[2], on[3]);
    chk(on[1] > 40 && on[2] > 40 && on[3] > 400, "random cards: every choice comes up");
    printf("%s: %d of %d checks failed\n", bad ? "FAILED" : "ok", bad, seen);
    return bad != 0;
}
