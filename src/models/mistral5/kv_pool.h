// Pages of the pool: who has which. No CUDA here: tests/mistral5_layout_unit.cpp compiles it too. What a page holds: kv_split.h (Pages).
// A conversation takes its pages when its request starts and as it grows. After the reply it keeps them (Handle::warm) until somebody needs a page. Pages whose rows are still being
// copied to the archive belong to the copy (the caller holds the list) until it calls give().
#pragma once
#include <sys/mman.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <set>
#include <thread>
#include <vector>

#include "state_split.h"

namespace m5 {

// Fresh host memory, whole pages: the system gives them now (pool: step_pool.cuh, archive: capi_archive.h)
#ifndef MADV_POPULATE_WRITE
#define MADV_POPULATE_WRITE 23
#endif
inline void fault_in(char* p, size_t n) {                  // fresh memory, whole pages: the system gives them now
#ifdef M5_TEST_DIRTY                                      // test builds: garbage as cudaHostAlloc may give it on Windows. 195 is a scale that decodes to infinity
    memset(p, 195, n);
    return;
#endif
#ifndef _WIN32
    if (!madvise(p, n, MADV_POPULATE_WRITE)) return;       // (Linux 5.14)
#endif
    for (size_t i = 0; i < n; i += 4096) ((volatile char*)p)[i] = 0;
}

// Memory that nobody has cleared, for the K/V rows in host memory on Windows (cudaHostAlloc promises nothing): the drafter may read rows of its layer that were never written, behind a prompt that
// was given up (Handle::rest_of), and garbage there could be an infinity that turns its streams into NaN. Zeros are what Linux gives
inline void zero_host(char* p, size_t n, int threads = 6) {
    constexpr size_t PIECE = 16 << 20;
    std::atomic<size_t> at{0};
    auto f = [&] { for (size_t a; (a = at.fetch_add(PIECE)) < n;) memset(p + a, 0, std::min(PIECE, n - a)); };
    std::vector<std::thread> t;
    for (int i = 1; i < threads; i++) t.emplace_back(f);
    f();
    for (auto& x : t) x.join();
}

constexpr int POOL_FIXED = 2;
constexpr int START_ROWS = 8;          // a request starts with room for so many rows beyond its prompt (capi_cache.cpp start)          // pages of the spare sequence at the front: its K/V rows, its state
inline int kv_pages(int rows, int page) { return (rows + page - 1) / page; }   // page: positions of a page (Shape::KVPG)
// Pages of a conversation that has its whole context from the start (Config::pool 0): K/V rows, state (sr: pages that a page of it takes), and with sr > 1 room to align the state
inline int seat_pages(const Shape& s, int ctx, int sr) { return kv_pages(ctx, s.KVPG) + s.SPG * sr + (sr > 1 ? sr : 0); }
// Pages of a card's pool that the lists of a prompt can name: attention_history.cuh (PfHistRows) keeps a row's place in 31 bits, in units of 16 bytes, so it reaches 32 GiB; behind that it would
// read the pool's beginning, other conversations' rows (#195, cards of 64 GB). Not with the K/V rows in host memory: there the lists name rows of the prompt's own copy. page: bytes of a page
constexpr long long KV_LISTED = 1ll << 35;
constexpr int kv_pages_listed(long long page) { return (int)std::min(KV_LISTED / page, 1ll << 30); }
// a page that the pool deals out: not page 0 (the spare's K/V rows) nor its state page (1; with sr > 1 the pages sr .. 2 sr - 1)
inline bool pool_page(int p, int pages, int sr) { return p > 0 && p < pages && (sr == 1 ? p >= POOL_FIXED : p < sr || p >= 2 * sr); }

// The pages of a recurrent state: Shape::SPG of them, the same number for every sequence of an engine
struct StPages {
    int p[SPG_MOST] = {}, n = 0;
    StPages() = default;
    StPages(int count, int page) : n(count) { std::fill(p, p + n, page); }
    int size() const { return n; }
    int& operator[](int i) { return p[i]; }
    int operator[](int i) const { return p[i]; }
    int *begin() { return p; }
    int *end() { return p + n; }
    const int *begin() const { return p; }
    const int *end() const { return p + n; }
    bool operator==(const StPages& o) const { return n == o.n && std::equal(begin(), end(), o.begin()); }
};
// The state pages of the spare sequence, and of a sequence without pages: all SPG of them are page 1. Never page 0: rows of the spare sequence write their projections into these pages, and page 0
// holds the K/V rows that every attention with nothing selected reads (2 cards, SPG 7: a list of four ones left three zeros, and those rows turned into NaN for all conversations)
inline StPages spare_state(int spg, int page = 1) { return {spg, page}; }

// The pool of an uneven split (kv_split.h KvMap; K/V in host memory): a page has other bytes on every card and a state the same on all, so states do not fit into runs of pages as with `sr`
// (the card with the smallest pages would need 14 and more of them, and the others as many). The memory of a card is used from both ends instead: page p lies at p pb[r], state page q at
// top[r] + q sb, the last one (the spare's) at the end. Page numbers and state page numbers are the same on all cards. Pages below `np` are never taken by the first `keep` state pages;
// further states go down into what the pages have not reached, and stop pages from growing there while they are held
struct KvEnds {
    int np = 0, nst = 0, keep = 0;     // pages, page 0 included; state pages, the spare's (nst - 1) included, and those that only states use. nst 0: no such pool
    long long sb = 0, pb[MAXCARDS] = {}, top[MAXCARDS] = {}; int ng = 0;
    explicit operator bool() const { return nst > 0; }
    int below(int q) const {           // pages that lie wholly below state page q on every card
        long long m = np;
        for (int r = 0; r < ng; r++) m = std::min(m, (top[r] + q * sb) / pb[r]);
        return (int)m;
    }
    long long bytes(int r) const { return top[r] + nst * sb; }
};
inline KvEnds kv_ends(int np, int keep, long long sb, const long long (&pb)[MAXCARDS], int ng, bool more) {   // more: state pages beyond `keep` where they fit
    KvEnds e{np, keep, keep, sb};
    e.ng = ng;
    long long n = more ? 1 << 20 : keep;
    for (int r = 0; r < ng; r++) e.pb[r] = pb[r], n = std::min(n, ((np - 1) * pb[r] + keep * sb) / sb);   // page 0 stays the spare's
    e.nst = std::max((int)n, keep);
    for (int r = 0; r < ng; r++) e.top[r] = np * pb[r] - (long long)(e.nst - keep) * sb;
    return e;
}

struct PageSet {                       // of one conversation
    std::vector<int> kv;               // in the order of the positions
    StPages st;                        // recurrent state
    bool on = false;
    int same = 0;                      // for Engine::give: the first `same` pages have stayed with the conversation, so the rows of them that lie in the row caches (K/V in host RAM) are right
};
class KvPool {
    std::set<int> free_;
    std::vector<int> lent_;            // lend()
    int total_ = 0, sr_ = 1, pages_ = 0, pg_ = 1, spg_ = 0;   // pg_, spg_: Shape::KVPG, SPG
    KvEnds e_;                         // the pool of an uneven split; then free_ are pages only, and
    std::set<int> stf_, used_;         // free state pages; pages that are held or lent
    // pages that can be had now if `more` further state pages are taken first (the highest free ones); -1: those cannot be had
    int room(int more) const {
        if (!e_) return left() - more * sr_;
        if (more > (int)stf_.size()) return -1;
        int q = e_.nst - 1;                                // the lowest state page held then
        for (int i = e_.nst - 2; i >= 0; i--) if (!stf_.count(i)) q = i;
        if (more) q = std::min(q, *std::next(stf_.rbegin(), more - 1));
        const int lim = e_.below(q);
        if (more && !used_.empty() && *used_.rbegin() >= lim) return -1;
        return (int)std::distance(free_.begin(), free_.lower_bound(lim));
    }
    void back(int p) { free_.insert(p), used_.erase(p); }
    bool span_free(int q) const { for (int i = q * sr_; i < (q + 1) * sr_; i++) if (!free_.count(i)) return false; return true; }
public:
    KvPool() = default;
    // sr: pages that a page of a recurrent state takes (K/V in host memory: 5, 4-bit rows on the cards: 2, state page q = pages q sr .. q sr + sr - 1, taken from the top). Fixed: page 0 and state page 1
    KvPool(const Shape& s, int pages, int sr = 1) : sr_(std::max(sr, 1)), pages_(pages), pg_(s.KVPG), spg_(s.SPG) {
        const int fixed = sr_ == 1 ? POOL_FIXED : 1 + sr_;
        total_ = std::max(pages - fixed, 0);
        for (int i = 1; i < pages; i++) if (pool_page(i, pages, sr_)) free_.insert(free_.end(), i);
    }
    KvPool(const Shape& s, const KvEnds& e) : total_(e.np - 1), pages_(e.np), pg_(s.KVPG), spg_(s.SPG), e_(e) {
        for (int i = 1; i < e.np; i++) free_.insert(free_.end(), i);
        for (int i = 0; i < e.nst - 1; i++) stf_.insert(stf_.end(), i);
    }
    int total() const { return total_; }
    int left() const { return e_ ? room(0) : (int)free_.size(); }
    int nth_free(int n) const {        // the n-th lowest of the pages that can be had now, the last one if there are fewer; -1: none
        const int k = std::min(n, left());
        return k > 0 ? *std::next(free_.begin(), k - 1) : -1;
    }
    int st_pages() const { return e_ ? 0 : spg_ * sr_; }    // pages of a recurrent state
    bool take(int n, std::vector<int>& to) {   // the lowest ones, so that neighbours often stay neighbours; nothing if there are not enough
        if (n > left()) return false;
        for (int i = 0; i < n; i++) {
            to.push_back(*free_.begin()), free_.erase(free_.begin());
            if (e_) used_.insert(to.back());
        }
        return true;
    }
    bool take_st(StPages& st) {   // the pages of a recurrent state; nothing if there are not enough
        if (e_) {
            if (room(spg_) < 0) return false;
            st = StPages(spg_, 0);
            for (int& q : st) q = *stf_.rbegin(), stf_.erase(q);
            return true;
        }
        st = StPages(spg_, 0);
        if (sr_ == 1) { std::vector<int> v; if (!take(spg_, v)) return false; std::copy(v.begin(), v.end(), st.begin()); return true; }
        int n = 0;
        for (int q = pages_ / sr_ - 1; q >= 2 && n < spg_; q--) if (span_free(q)) { st[n++] = q; for (int i = q * sr_; i < (q + 1) * sr_; i++) free_.erase(i); }
        if (n == spg_) return true;
        for (int g = 0; g < n; g++) for (int i = st[g] * sr_; i < (st[g] + 1) * sr_; i++) free_.insert(i);
        return false;
    }
    bool start(PageSet& p, int rows) {         // state and room for that many rows
        if (kv_pages(rows, pg_) > room(spg_)) return false;
        StPages st;
        if (!take_st(st)) return false;
        std::vector<int> v;
        if (!take(kv_pages(rows, pg_), v)) { give_st(st); return false; }
        p.st = st, p.kv = v, p.on = true;
        return true;
    }
    void give_st(const StPages& st) {
        if (e_) { stf_.insert(st.begin(), st.end()); return; }
        for (int q : st) for (int i = q * sr_; i < (q + 1) * sr_; i++) free_.insert(i);
    }
    bool grow(PageSet& p, int rows) { return kv_pages(rows, pg_) <= (int)p.kv.size() || take(kv_pages(rows, pg_) - (int)p.kv.size(), p.kv); }
    void shrink(PageSet& p, size_t keep) {     // K/V pages past the first `keep` back to the pool (a grow that cannot be used)
        for (size_t i = keep; i < p.kv.size(); i++) back(p.kv[i]);
        if (p.kv.size() > keep) p.kv.resize(keep);
    }
    void give(PageSet& p) {
        if (p.on) { for (int x : p.kv) back(x); give_st(p.st); }
        p = PageSet{};
    }
    // a new conversation of `rows` rows beside running ones: room for a reply as well, so that the others can still grow; alone it may take everything but what its start takes
    bool admits(int rows, int ctx, bool alone) const {
        const int reply = alone ? 0 : std::min({2048, total_ * pg_ / 16, std::max(ctx - rows, 0)});
        return kv_pages(std::max(std::min(rows + START_ROWS, ctx), rows + reply), pg_) <= room(spg_);
    }
    long long tokens() const { return (long long)std::max(total_ - st_pages(), 0) * pg_; }   // rows of one conversation that has the pool for itself
    // Pages lent to a borrower outside the engine (the vision encoder, capi.cpp qe_vram_lend): free pages from the top (bottom: from the bottom, where the states
    // take their runs from the top) until the chunks of `chunk` bytes that lie wholly inside them cover `bytes`, page p being bytes [p pb, (p + 1) pb). At least `keep` pages stay
    // free. All or nothing; lent pages count as taken until unlend(). pb: of the card that lends
    bool lend(long long bytes, long long pb, long long chunk, bool bottom, int keep) {
        if (!lent_.empty() || bytes <= 0 || pb <= 0 || chunk <= 0) return false;
        std::vector<int> v;
        const int have = left();                           // (an uneven split: those that no state is in the way of; they are the lowest ones)
        for (auto i = free_.begin(), j = free_.end(); have - (int)v.size() > keep && (bottom ? i != free_.end() : j != free_.begin());) {
            v.push_back(bottom ? *i++ : *--j);
            if (covered(v, pb, chunk) >= bytes) {
                for (int x : v) { free_.erase(x); if (e_) used_.insert(x); }
                lent_ = std::move(v);
                return true;
            }
        }
        return false;
    }
    void unlend() { for (int x : lent_) back(x); lent_.clear(); }
    const std::vector<int>& lent() const { return lent_; }
    // bytes of whole chunks inside runs of consecutive pages
    static long long covered(std::vector<int> v, long long pb, long long chunk) {
        std::sort(v.begin(), v.end());
        long long n = 0;
        for (size_t i = 0, j; i < v.size(); i = j) {
            for (j = i + 1; j < v.size() && v[j] == v[j - 1] + 1; j++) {}
            const long long a = (v[i] * pb + chunk - 1) / chunk, b = (v[j - 1] + 1LL) * pb / chunk;
            n += b > a ? (b - a) * chunk : 0;
        }
        return n;
    }
};

// Where the next piece of a prompt ends that has rows [at, end) to go, in equal pieces of at most b rows, b a multiple of 32. The first piece starts anywhere (behind a reply), the others start at multiples
// of 32, where the groups of the delta rule end (pf_group): so the state behind the prompt is the same bit for bit whatever b is, and it may change from piece to piece
inline int piece_end(int at, int end, int b) {
    const int a0 = at / 32 * 32, k = end - at <= b ? 1 : (end - a0 + b - 1) / b;
    return k == 1 ? end : std::min(end, a0 + ((end - a0 + k - 1) / k + 31) / 32 * 32);
}

// The room of a joint prefill chunk (Handle::prompt_multi -> Engine::prefill_multi): what Prefill::setup() and run_chunk
// accept for several conversations. Each conversation's positions + 96 within `room` (Engine::prefill_room: positions the
// conversations of a chunk may have together, two windows at most), and the rows of turn 0 of each, in whole 32-row tiles
// plus a spare one (setup's charge), within a peer's ring, kv_held(0, room); an uneven split: the rows of every turn within its ring. One conversation alone always goes. (Review 7
// M2: the positions alone let pieces through whose tiles setup() refused near the edge; all their requests failed.)
struct JointRoom {
    KvMap km;
    int room, held = 0, tiles[MAXCARDS] = {}, n = 0;
    JointRoom(int r, const KvMap& m) : km(m), room(r) {}
    int tiles_of(int t, int end) const { return (km.held(t, end) + 63) / 32 * 32; }
    bool fits(int at, int m) const {
        if (!n) return true;
        if (held + at + m + 96 > room) return false;
        for (int t = 0; t < km.ng; t++) if (tiles[t] + tiles_of(t, at + m) > kv_ring(km, t, room)) return false;
        return true;
    }
    void add(int at, int m) { held += at + m + 96, n++; for (int t = 0; t < km.ng; t++) tiles[t] += tiles_of(t, at + m); }
};

}  // namespace m5
