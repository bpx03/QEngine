// The choice of an uneven split of the positions over the cards (kv_split.h KvMap) from the free VRAM of each card. No CUDA here: tests/mistral5_uneven_unit.cpp compiles it too.
// With K/V rows in host memory only the index rows take VRAM with the pool, and the card with the least free memory (the desktop's) bounds an equal split. An uneven one gives it fewer rows; what a
// card needs beside them depends on the split too: its peers' rows during a prompt and their scores (more where the peers hold more), its row cache (in step with its share), its states (the same for all).
#pragma once
#include <vector>

#include "kv_pool.h"

namespace m5 {
// Scores of a step. counts: the selection by a cutoff (kernels/attention_topk.cuh): a card scores its own positions alone, whole blocks of 4,096 of them, and a peer sends SelectG::bytes of counts a row. Else
// every card has a row's scores of all positions, those of the peers by exchange
inline long long kv_rstr(const KvMap& m, int ctx, bool counts = false) { return counts ? 16384ll : std::max((long long)m.most(ctx) / 8 * 48, 16384ll); }   // bytes from a peer for a row
inline long long kv_rsc_bytes(const KvMap& m, int rows, int ctx, bool counts = false) { return (NG - 1) * rows * kv_rstr(m, ctx, counts); }   // Card::rsc
inline int kv_score_rows(const KvMap& m, int card, int ctx) { return ((m.even ? kv_held(0, ctx) : m.held(kv_turn(card), ctx)) + 4095) / 4096 * 4096; }   // with counts: from a row's scores to the next one's
inline long long kv_isc_bytes(const KvMap& m, int card, int rows, int ctx) { return 4ll * rows * kv_score_rows(m, card, ctx); }   // Card::isc then
inline long long kv_rows_bytes(const KvMap& m, int card, int ctx, int win, int kvb, int ixb, bool ram) {   // PfCard::rows; win: positions of the K/V rows in it; ram: with those of the card itself, in all contexts
    long long n = 0, kv = 0;
    for (int g = 0; g < NG; g++) {
        if (g != card || ram) kv += (long long)kv_ring(m, kv_turn(g), std::min(ctx, win)) * kvb;
        if (g != card) n += (long long)kv_ring(m, kv_turn(g), ctx) * ixb;
    }
    return n + (ram ? std::max(kv, (long long)kv_ring(m, kv_turn(card), ctx) * kvb) : kv);
}
inline int kv_cache_rows(const KvMap& m, int card, int rows) { return std::max(256, (int)((long long)rows * m.h[kv_turn(card)] * NG / KVBP)); }   // rows: a card's with the equal split

struct KvRoom {                        // what a card has for the pool and all that depends on the split
    long long free[NG] = {};           // VRAM that may be used, with those buffers of the equal split given back
    int nl = 0, kvb = 0, ixb = 0, ctx = 0, win = 0, rows = 0, cache = 0;   // layers with K/V; bytes of a K/V and of an index row; Config::ctx, positions of the prefill's window rows, rows of a step, kv_cache
    bool rsc = true, pf = true;        // the scores are received in VRAM (P2P); there are prefill buffers
    bool counts = false;               // the selection by a cutoff: its buffers
    long long sb = 0; int keep = 0;    // bytes of a state page, state pages kept free of pages
    static constexpr long long SLACK = 8 << 20;   // allocations and the pool's chunks are whole pieces of 2 MB
    long long page(const KvMap& m, int r) const { return (long long)m.pr(kv_turn(r)) * nl * ixb; }        // index rows of a page
    long long beside(const KvMap& m, int r) const {
        return (long long)kv_cache_rows(m, r, cache) * nl * (kvb + 8) + (rsc ? kv_rsc_bytes(m, rows, ctx, counts) : 0) + (counts ? kv_isc_bytes(m, r, rows, ctx) : 0) + (pf ? kv_rows_bytes(m, r, ctx, win, kvb, ixb, true) : 0) + keep * sb + SLACK;
    }
    int pages(const KvMap& m, int r) const { return (int)std::clamp((free[r] - beside(m, r)) / (page(m, r) + (long long)m.pr(kv_turn(r)) * nl * 4), 0ll, 1ll << 24); }   // + the map of the row cache
    int pages(const KvMap& m, int* card = nullptr) const {
        int n = 1 << 24;
        for (int r = 0; r < NG; r++) if (const int x = pages(m, r); x < n) { n = x; if (card) *card = r; }
        return n;
    }
    // the split for `want` pages (page 0 included): of those that give them the one whose fullest card has the fewest rows (the index scan of a step takes as long as that card's), then the
    // one with the most pages. None does: the same among those within 3 % of the most there is
    KvMap choose(int want) const {
        static const std::vector<KvMap> all = [] { std::vector<KvMap> v; each([&](const int (&h)[NG]) { v.push_back(kv_map(h)); }); return v; }();   // 3 MB; a start asks several times (own_plan)
        int most = 0, bp = -1, bm = KVBP + 1;
        const KvMap* best = &all[0];
        std::vector<int> n(all.size());
        for (size_t i = 0; i < all.size(); i++) most = std::max(most, n[i] = pages(all[i]));
        const int least = most >= want ? want : (int)std::min((long long)want, most * 97ll / 100);
        for (size_t i = 0; i < all.size(); i++) {
            int x = 0;
            for (int t : all[i].h) x = std::max(x, t);
            if (n[i] >= least && (x < bm || (x == bm && n[i] > bp))) bm = x, bp = n[i], best = &all[i];
        }
        return *best;
    }
    static constexpr int GRAIN = ng_pick(1, 1, 1, 4);         // blocks by which the shares differ: 4 cards have 333,375 splits block by block, 4,495 in steps of four
    template <class F> static void each(const F& f) {      // every split with a block for each card
        int h[NG];
        if constexpr (NG == 1) { h[0] = KVBP, f(h); }
        else if constexpr (NG == 2) { for (h[0] = 1; h[0] < KVBP; h[0]++) h[1] = KVBP - h[0], f(h); }
        else if constexpr (NG == 3) { for (h[0] = 1; h[0] < KVBP - 1; h[0]++) for (h[1] = 1; h[0] + h[1] < KVBP; h[1]++) h[2] = KVBP - h[0] - h[1], f(h); }
        else for (h[0] = GRAIN; h[0] < KVBP; h[0] += GRAIN) for (h[1] = GRAIN; h[0] + h[1] < KVBP; h[1] += GRAIN) for (h[2] = GRAIN; h[0] + h[1] + h[2] < KVBP; h[2] += GRAIN) h[3] = KVBP - h[0] - h[1] - h[2], f(h);
    }
    static_assert(NG <= 4 && KVBP % GRAIN == 0);
};
constexpr double UNEVEN_SPARE = 0.2;        // GiB that an uneven split leaves free on every card beside its reserve
// M5_KV_SPLIT=auto: does an uneven split pay? The equal one scans fastest. even, got: positions of one conversation with the equal and with an uneven split; ask: positions that were asked for at most
// (0: as many as fit); state: what the equal pool holds beside `even`, a conversation's state pages: ask counts the whole pool
constexpr double KV_UNEVEN_GAIN = 1.25, KV_POOL_LOSS = 0.08;   // a pool at least so many times as large; or, where a size was asked for, the equal split misses it by more than this
inline bool kv_uneven_pays(long long even, long long got, int ctx, long long ask, long long state = 0) {
    return got >= KV_UNEVEN_GAIN * even || (even < ctx && got > even) || (ask > 0 && even + state < ask * (1 - KV_POOL_LOSS) && got > (even + state) * 1.05);
}
constexpr int KV_KEEP_SEQS = 12;          // conversations whose states have their place beside the pages of an uneven split; more take theirs from the pages' room
}  // namespace m5
