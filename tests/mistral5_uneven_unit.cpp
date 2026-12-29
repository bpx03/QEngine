// The uneven split of the positions over the cards (kv_split.h KvMap, kv_plan.h, kv_pool.h KvEnds; M5_KV_SPLIT, [m5-uneven-index]). No cards.
// Build: g++ -std=c++20 -I src/models/mistral5 [-DCARDS=1|2|4] tests/mistral5_uneven_unit.cpp -o /tmp/un && /tmp/un
#include <cstdio>
#include <cstring>
#include <set>
#include <vector>

#include "mistral5_cards.h"

using namespace m5;
static int bad = 0, seen = 0;
static void chk(bool ok, const char* what) { seen++; if (!ok && bad++ < 20) printf("FAILED %s\n", what); }
static unsigned rs = 1;
static int rnd(int n) { rs = rs * 1664525u + 1013904223u; return (int)((rs >> 8) % n); }

static KvMap by_card(std::array<double, NG> s) {
    double x[MAXCARDS]; int h[MAXCARDS];
    std::copy(s.begin(), s.end(), x);
    chk(kv_shares(x, h), "shares");
    return kv_map(h);
}

// every position has one place, places grow with the positions, held() counts them for every n, pos() goes back, the rows of a page of positions lie in that page on every card
static void layout(const KvMap& m) {
    int held[NG] = {}, sum = 0;
    for (int t = 0; t < NG; t++) sum += m.h[t], chk(m.h[t] >= 1, "a card without a block");
    chk(sum == KVBP, "blocks of a page");
    for (int p = 0; p < 7 * KVPG + 100; p++) {
        const int t = m.turn_of(p);
        for (int k = 0; k < NG; k++) chk(m.held(k, p) == held[k], "held");
        chk(m.place(p) == held[t] && m.pos(t, m.place(p)) == p, "place and back");
        chk(m.place(p) / m.pr(t) == p / KVPG, "page of a place");
        chk(p % KVBL == 0 || (m.turn_of(p - 1) == t && m.place(p) == m.place(p - 1) + 1), "blocks stay whole");   // so tiles of 4 index rows and tiles of 32 rows do too
        held[t]++;
    }
    // the shares hold in every stretch, not only over a page: at most two blocks from the ideal line
    for (int b = 0; b <= KVBP; b++) for (int t = 0; t < NG; t++) chk(std::abs(m.held(t, b * KVBL) / KVBL * KVBP - m.h[t] * b) <= 2 * KVBP, "spread over the page");
}
static void even() {                                       // the equal pattern is today's arithmetic
    const KvMap m = kv_even();
    chk(m.even, "even");
    for (int p = 0; p < 300000; p++) {
        chk(m.turn_of(p) == kv_turn_of(p) && m.place(p) == kv_place(p), "even: turn and place");
        for (int t = 0; t < NG; t++) chk(m.held(t, p) == kv_held(t, p) && m.pos(t, p) == kv_pos(t, p) && kv_ring(m, t, p) == kv_held(0, p), "even: held, pos, ring");
        chk(m.most(p) == kv_held(0, p), "even: most");
    }
    for (int t = 0; t < NG; t++) chk(m.pr(t) == kv_pr(true, NG), "even: rows of a page");
}
static void shares() {
    int h[MAXCARDS], mode;
    if constexpr (NG == 3) {
        chk(kv_split_arg("4,1,4", mode, h) && mode == 1 && h[kv_turn(0)] == 43 && h[kv_turn(1)] == 10 && h[kv_turn(2)] == 43, "4,1,4");
        chk(kv_split_arg("1,1,1", mode, h) && kv_map(h).even, "1,1,1 is the equal split");
        chk(kv_split_arg("1000,1,1000", mode, h) && h[kv_turn(1)] == 1, "every card has a block");
        chk(kv_split_arg("45,7,44", mode, h) && h[kv_turn(0)] == 45 && h[kv_turn(1)] == 7 && h[kv_turn(2)] == 44, "blocks as they are given");
        for (const char* s : {"", "4,1", "4,1,4,1", "4,0,4", "a,b,c", "4,-1,4", "4,1,4x", "4,nan,4"}) chk(!kv_split_arg(s, mode, h), s);
    }
    chk(kv_split_arg("auto", mode, h) && mode == -1 && kv_split_arg("equal", mode, h) && mode == 0, "auto, equal");
}

// The pool with two ends: 600 random starts, growths, snapshots, ends and loans; no page and no state has two owners, and on no card a state's bytes reach a held page's
static void pool(const KvMap& m, int np, int keepn) {
    const long long sb = 4980736;
    long long pb[MAXCARDS];
    for (int r = 0; r < NG; r++) pb[r] = (long long)m.pr(kv_turn(r)) * 9 * 132;
    const KvEnds e = kv_ends(np, keepn * SPG + 1, sb, pb, true);
    chk(e.nst >= e.keep && e.below(e.nst - e.keep) == np && e.below(0) >= 1, "ends: room of the kept states");
    for (int r = 0; r < NG; r++) chk(e.bytes(r) == np * pb[r] + e.keep * sb, "ends: bytes");
    KvPool p(TS, e);
    chk(p.total() == np - 1 && p.left() == p.total() && p.tokens() == (np - 1ll) * KVPG, "ends: counts");
    std::vector<PageSet> run(32);
    std::vector<int> rows(32);
    int starts = 0, no = 0, over = 0;
    auto check = [&] {
        std::set<int> kv{0}, st{e.nst - 1};
        size_t n = 1, k = 1;
        for (auto& x : run) if (x.on) { for (int i : x.kv) kv.insert(i), n++; for (int i : x.st) st.insert(i), k++; }
        for (int i : p.lent()) kv.insert(i), n++;
        chk(n == kv.size() && k == st.size(), "ends: two owners");
        chk(*kv.begin() == 0 && *kv.rbegin() < np && *st.begin() >= 0 && *st.rbegin() == e.nst - 1, "ends: out of range");
        for (int r = 0; r < NG; r++) chk((*kv.rbegin() + 1) * pb[r] <= e.top[r] + *st.begin() * sb && e.top[r] + e.nst * sb <= e.bytes(r), "ends: a state over index rows");
        chk(p.left() <= p.total() - (int)n + 1, "ends: more left than there is");
        over += (int)k > e.keep;
    };
    for (int i = 0; i < 600; i++) {
        const int k = rnd(32), before = p.left(), n = 1 + rnd(i % 3 ? 20000 : 60000);
        if (!run[k].on) {
            const bool ok = p.admits(n, 1 << 20, false);
            if (p.start(run[k], n)) rows[k] = n, starts++, chk((int)run[k].kv.size() == kv_pages(n), "ends: pages of a start");
            else no++, chk(!ok && !run[k].on && p.left() == before, "ends: a refused start");
        } else if (rnd(2)) {
            const size_t had = run[k].kv.size();
            if (p.grow(run[k], rows[k] + n)) rows[k] += n; else chk(p.left() == before && run[k].kv.size() == had, "ends: a refused growth");
        } else p.give(run[k]);
        check();
        if (i % 50 == 20 && p.lend(300ll << 20, pb[0], 2 << 20, true, 2)) { chk(KvPool::covered(p.lent(), pb[0], 2 << 20) >= 300ll << 20, "ends: loan"); check(); }
        if (i % 50 == 40) p.unlend(), check();
    }
    p.unlend();
    for (auto& x : run) p.give(x);
    chk(p.left() == p.total(), "ends: all back");
    printf("  %d pages, %d states (%d kept): %d starts, %d refused, %d times more states than kept\n", np, e.nst, e.keep, starts, no, over);
    PageSet all;
    chk(p.admits((int)p.tokens() - START_ROWS, 1 << 30, true) && p.start(all, (int)p.tokens()) && !p.left(), "ends: one conversation with the whole pool");
    PageSet two;
    chk(!p.start(two, 1) && !two.on, "ends: a start in a full pool");
    StPages st{};
    if (keepn > 1) { chk(p.take_st(st), "ends: a snapshot beside a full pool"); p.give_st(st); }
    p.give(all);
    chk(p.left() == p.total(), "ends: all back again");
}

// A page to the archive and back, as Engine::move lays it out: each card's rows of a page behind those of the cards before it, whole tiles of index rows; into other pages, for every number of rows
static void archive(const KvMap& m) {
    const int nl = 2, N = 2 * KVPG;
    std::vector<int> card[NG];                             // [page of 8][layer][row] position
    for (int r = 0; r < NG; r++) card[r].assign((size_t)8 * nl * m.pr(kv_turn(r)), -1);
    const int from[2] = {5, 2}, to[2] = {1, 7};
    auto cell = [&](int r, int page, int l, int row) -> int& { return card[r][((size_t)page * nl + l) * m.pr(kv_turn(r)) + row]; };
    for (int p = 0; p < N; p++) for (int l = 0; l < nl; l++) { const int t = m.turn_of(p), r = kv_turn(t); cell(r, from[p / KVPG], l, m.place(p) % m.pr(t)) = p * nl + l; }
    long long all = 0;
    for (int r = 0; r < NG; r++) all += m.pr(kv_turn(r));
    chk(all == KVPG, "archive: a page has the same bytes with every split");
    for (int n : {1, 31, 32, 33, 1000, KVPG - 1, KVPG, KVPG + 5, N}) {
        for (int i = 0; i * KVPG < n; i++) {
            const int h = std::min(KVPG, n - i * KVPG);
            std::vector<int> host((size_t)nl * KVPG, -1);
            for (int out = 1; out >= 0; out--) for (int r = 0, before = 0; r < NG; before += m.pr(kv_turn(r)), r++) for (int l = 0; l < nl; l++) for (int x = 0; x < m.held(kv_turn(r), h); x++) {
                int& a = host[(size_t)before * nl + (size_t)l * m.pr(kv_turn(r)) + x];
                if (out) chk(a == -1, "archive: two rows in one place"), a = cell(r, from[i], l, x); else cell(r, to[i], l, x) = a;
            }
        }
        for (int p = 0; p < n; p++) for (int l = 0; l < nl; l++) { const int t = m.turn_of(p); chk(cell(kv_turn(t), to[p / KVPG], l, m.place(p) % m.pr(t)) == p * nl + l, "archive: a row came back elsewhere"); }
    }
}

// The choice: three cards of 24 GB with a desktop on card 1, and that an equal machine keeps the equal split
static void plan() {
#if CARDS == 3
    KvRoom q;
    q.ng = NG, q.nl = 9, q.kvb = 528, q.ixb = 132, q.ctx = 1 << 20, q.win = 129 * KVPG, q.rows = 32, q.cache = 32768, q.sb = 4980736, q.keep = KV_KEEP_SEQS * SPG + 1;
    const KvMap e = kv_even();
    auto room = [&](double g0, double g1, double g2) { const double g[3] = {g0, g1, g2}; for (int r = 0; r < 3; r++) q.free[r] = (long long)(g[r] * 1073741824.) + kv_rsc_bytes(e, 32, q.ctx) + kv_rows_bytes(e, r, q.ctx, q.win, 528, 132, true); };
    room(2.34, 0.66, 2.85);
    for (int want : {(4000000 + KVPG - 1) / KVPG + 1, 700, 1 << 24}) {
        const KvMap m = q.choose(want);
        int card = -1;
        const int n = q.pages(m, &card);
        printf("  want %d pages: blocks of cards 0 / 1 / 2: %d / %d / %d, %d pages = %lld tokens (card %d bounds them); index rows %.2f / %.2f / %.2f GB, beside them %.2f / %.2f / %.2f GB\n", want, m.h[0], m.h[2], m.h[1], n,
               (n - 1ll) * KVPG, card, n * q.page(m, 0) / 1e9, n * q.page(m, 1) / 1e9, n * q.page(m, 2) / 1e9, q.beside(m, 0) / 1e9, q.beside(m, 1) / 1e9, q.beside(m, 2) / 1e9);
        chk(m.h[kv_turn(1)] < m.h[0] && m.h[kv_turn(1)] < m.h[kv_turn(2)], "plan: the desktop card holds the least");
        if (want == 700) chk(n >= want, "plan: what was asked for, with no more on one card than needed");
    }
    int hs[MAXCARDS]; double four[MAXCARDS] = {4, 1, 4};
    kv_shares(four, hs);
    const KvMap f = kv_map(hs);
    printf("  4,1,4 there: %d pages = %lld tokens\n", q.pages(f), (q.pages(f) - 1ll) * KVPG);
    room(2.5, 2.5, 2.5);
    chk(q.choose(q.pages(e)).even, "plan: equal cards, equal split");
    // the buffers of the scores with the selection by a cutoff (KvRoom::counts): a card's own positions, whole blocks of 4,096; counts from a peer. Every row that a launch can write or read has its place
    for (const KvMap& m : {e, f}) for (int r = 0; r < NG; r++) for (int ctx : {4096, 16384, 262144, 1 << 20}) {
        const int s = kv_score_rows(m, r, ctx), own = m.held(kv_turn(r), ctx);
        chk(s >= (own + 15) / 16 * 16 && s % 4096 == 0 && s <= std::max(own, m.even ? kv_held(0, ctx) : 0) + 4095, "scores: a card's own positions");
        chk(kv_isc_bytes(m, r, 32, ctx) == 32ll * 4 * s && kv_rsc_bytes(m, 32, ctx, true) == 32ll * (NG - 1) * 16384, "scores: bytes");
        chk(kv_isc_bytes(m, r, 32, ctx) + kv_rsc_bytes(m, 32, ctx, true) <= 32ll * 4 * ctx + kv_rsc_bytes(m, 32, ctx), "scores: never more than all of them");
    }
    const int before = q.pages(f);
    q.counts = true;                                       // (the same free memory, which a start would have more of)
    printf("  buffers of the scores, 1M context, 32 rows, 4,1,4: %.0f / %.0f / %.0f MB instead of %.0f and %.0f for all positions; %d -> %d pages\n", (kv_isc_bytes(f, 0, 32, 1 << 20) + kv_rsc_bytes(f, 32, 1 << 20, true)) / 1e6,
           (kv_isc_bytes(f, 1, 32, 1 << 20) + kv_rsc_bytes(f, 32, 1 << 20, true)) / 1e6, (kv_isc_bytes(f, 2, 32, 1 << 20) + kv_rsc_bytes(f, 32, 1 << 20, true)) / 1e6, 32 * 4. * (1 << 20) / 1e6, kv_rsc_bytes(f, 32, 1 << 20) / 1e6, before, q.pages(f));
    chk(q.pages(f) > before, "scores: a larger pool");
    // when an uneven split pays
    chk(!kv_uneven_pays(2000000, 2400000, 262144, 0) && kv_uneven_pays(2000000, 2500000, 262144, 0), "pays: a quarter more");
    chk(kv_uneven_pays(200000, 210000, 262144, 0), "pays: a context that fits");
    chk(kv_uneven_pays(2700000, 3000000, 262144, 3000000) && !kv_uneven_pays(2800000, 3000000, 262144, 3000000), "pays: what was asked for, if the equal split misses it by more than 8 %");
    chk(!kv_uneven_pays(2000000, 2050000, 262144, 3000000), "pays: not for a few");
    chk(!kv_uneven_pays(979968 - 61440, 1001472, 262144, 1000000, 61440), "pays: not where the equal pool holds 98 % of what was asked for (one conversation's state pages are part of it)");
    chk(kv_uneven_pays(900000 - 61440, 1001472, 262144, 1000000, 61440), "pays: at 90 % of it");
#endif
}

int main() {
    even();
    std::vector<KvMap> v{kv_even()};
#if CARDS == 3
    for (std::array<double, NG> s : {std::array<double, NG>{4, 1, 4}, {45, 7, 44}, {1, 1, 94}, {94, 1, 1}, {39, 7, 50}, {3, 2, 3}, {2, 3, 1}}) v.push_back(by_card(s));
#elif CARDS == 2
    for (std::array<double, NG> s : {std::array<double, NG>{4, 1}, {1, 63}, {33, 31}}) v.push_back(by_card(s));
#elif CARDS == 4
    for (std::array<double, NG> s : {std::array<double, NG>{4, 1, 4, 4}, {45, 7, 44, 32}, {1, 1, 1, 125}, {125, 1, 1, 1}, {33, 31, 33, 31}, {4, 3, 2, 1}}) v.push_back(by_card(s));
#endif
    for (auto& m : v) layout(m), archive(m);
    int splits = 0;
    for (const KvMap& m : KvRoom::splits(NG)) { splits++; for (int t = 0; t < NG; t++) if (m.h[t] < 1) splits = -1 << 30; }
    chk(splits == (NG == 1 ? 1 : NG == 2 ? KVBP - 1 : NG == 3 ? (KVBP - 1) * (KVBP - 2) / 2 : 4495), "every split once, with a block on every card");
    for (const KvMap& m : KvRoom::splits(NG)) { for (int t = 0; t < NG; t++) { chk(m.held(t, KVPG) == m.pr(t), "every split: a page"); for (int i = 0; i < m.pr(t); i += KVBL) chk(m.turn_of(m.pos(t, i)) == t && m.place(m.pos(t, i)) == i, "every split: there and back"); } }
    shares();
    for (auto& m : v) if (std::min_element(m.h, m.h + NG)[0] > 4) pool(m, 400, 4), pool(m, 1300, 8);
    // what a joint chunk takes stays within every peer's rows
    for (auto& m : v) for (int i = 0; i < 2000; i++) {
        const int room = 86 * KVPG;
        JointRoom j(room, m);
        int at[NG] = {}, n = 0;
        for (int k = 0; k < 6; k++) { const int a = rnd(4000) * 32, x = 25 + rnd(4000); if (!j.fits(a, x)) continue; j.add(a, x), n++; for (int t = 0; t < NG; t++) at[t] += (m.held(t, a + x) + 63) / 32 * 32; }
        for (int t = 0; t < NG; t++) chk(n < 2 || at[t] <= kv_ring(m, t, room), "joint chunk: rows of a peer");
    }
    plan();
    {   // #195: the place of a row as the lists of a prompt keep it (attention_history.cuh, PfHistRows::at and ptr): 31 bits of 16 bytes and a flag. Right for every row of a pool that
        // kv_pages_listed allows, wrong for the first row behind 32 GiB
        long long looked = 0, wrong = 0;
        auto there = [](long long row, long long kvb) { const unsigned a = 0x80000000u | (unsigned)row * (unsigned)(kvb / 16); return (long long)(a & 0x7fffffffu) * 16; };
        for (long long kvb : {528ll, 1024ll}) for (int nl : {8, 9}) for (int ng : {1, 2, 3, 4}) {
            const long long pr = KVPG / ng, page = pr * nl * (kvb + kvb / 4), step = page / kvb;   // rows of a page; its bytes with the index rows; rows from page to page
            const int n = kv_pages_listed(page);
            for (int p : {0, 1, n / 2, n - 2, n - 1}) for (long long x : {0ll, pr - 1}) looked++, wrong += there(p * step + x, kvb) != (p * step + x) * kvb;
            const long long far = (KV_LISTED + kvb - 1) / kvb;
            chk(there(far, kvb) != far * kvb, "pool: the first row behind 32 GiB is read right: the limit is not needed any more");
        }
        chk(wrong == 0, "pool: a row that the limit allows is read at another place");
        printf("  pool of a card: %lld rows of the largest pools looked at, %lld at another place\n", looked, wrong);
    }
    printf("%s: %d of %d checks failed\n", bad ? "FAILED" : "ok", bad, seen);
    return bad != 0;
}
