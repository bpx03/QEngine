// The exchange of routed experts on one card: which expert comes onto the card and which goes, decided by one host thread from the routing record. No CUDA here: tests/mistral5_swap_unit.cpp
// compiles it and replays stored routing through it. It only uses the calls of XMap (moe_place.h); the engine's part (streams, the copies, the ready word) is the caller's.
//
// Unit of the policy: a WHOLE expert (its two halves get two slots). Without a lane that computes a missing expert elsewhere a missing w2 costs a whole half over the link, so w1 alone saves nothing.
// A layer of a step (route): the router's job has written the rows' experts to the record and, if a half of them lies at home, waits for the ready word. For every missing expert, by counters only:
//   taken:   its last miss lies at most `win` tokens back. Slots: those of the least recently used expert that this layer does not use and that can be dropped at once (both halves have a home).
//            w1 is copied now, in front of the ready word; w2 is read at home this time and copied behind the layer.
//   transit: the first miss of the layer if nothing was taken yet: w1 into a slot of the ring (slots lent from the map, used again by every layer); it lands while the mixer runs.
//   direct:  everything else is read at home by the kernels.
// At most `urgent` halves in front of a ready word. The result is a list of operations in the order of ONE copy stream:
//   in front of the ready word (ops): table words of the victims (to their homes), copies of w1, their table words, the place numbers of this layer's w1 job, the ready word;
//   behind the layer (behind): copies of w2 and their table words, and write-backs of sole experts into spare homes.
// Why that order is enough (the unit test replays it with copies that land late):
//   - the compute stream stands at this layer's wait until the ready word, so no router translates and no expert job runs meanwhile but this layer's own;
//   - a victim is never an expert of this layer's step, so this layer's job reads none of the slots that are written in front of its ready word;
//   - a table word that leads TO a place is queued behind the copy that fills it; a place is written only behind the table word that leads away from it;
//   - a home that a sole half left (and a ring slot) is written again only two steps later: what is queued behind a layer has landed by the next step's begin (the caller ties the streams there),
//     and a job that read the old table word has ended a step after that.
// With the processor lane (cfg.lane; moe_lane_step.h): a use whose half the CARD's table has at a home is computed on the host from the homes, and the card's w1 job waits for nothing; the
// layer's sum of the ten experts waits for the ready word instead (the lane's results are copied in front of it by the caller). The policy then brings nothing in front of a ready word:
//   taken:   as above by the counters, but BOTH halves are copied behind the layer (this use is the lane's); only the victim's table words go in front of the ready word;
//   no ring, no place numbers: every other missing use is the lane's too.
// The order holds for the same reason: the compute stream stands at this layer's sum until the ready word, the victim is no expert of this layer's step, and every later router translates
// behind that word, so nobody reads the victim's slots when the copies behind the layer land. Which uses the lane computes is the card's word (its marks in the record), never the map's:
// the map may already have a half in a slot whose table word is still on its way. This form needs every half with a home (keep_homes).
#pragma once
#include "moe_place.h"
#include <algorithm>
#include <set>
#include <utility>
#include <vector>

namespace m5 {
enum XOpKind : unsigned char { XO_COPY, XO_TAB, XO_NUM, XO_READY };
struct XOp { XOpKind k; int a, b, c; };   // COPY: place a -> place b, c: the half; TAB: half a gets the word b; NUM: use a (row x TOPK + its place among the row's ten) reads w1 at place b; READY
struct XSwapCfg { int win = 64, urgent = 4, ring = 4, reserve = 32, scan = 96; bool keep_homes = true; bool nums = true; bool test_wrong_victim = false; bool lane = false; bool fill = false; bool test_one_list = false; bool test_tab_first = false; bool test_one_half = false; };   // test_tab_first, test_one_half: controls of tests/mistral5_placer_mock.cpp, never set elsewhere: behind a layer the table words go in front of their copies; every second copy behind a layer is left out (an expert with one half in place)   // test_one_list: the unit test's control, never set elsewhere: victims are looked for in the list of ALL experts on the card, as before the review (M1)   // fill: an admitted expert takes free slots when the map has two, with no victim (slots that the prompts' staging borrowed and gave back: lend())   // lane: see "With the processor lane" above   // nums false: the card translates again by the table behind the ready word (steps of several rows): no XO_NUM, no ring   // test_wrong_victim: the unit test's control, never set elsewhere   // keep_homes false: a taken half gives its home up (hosts that cannot pin a home for every half)
struct XSwap {
    XMap* m = nullptr;
    int nl = 0, nexp = 0, topk = 10;
    XSwapCfg cfg;
    std::vector<long long> used, missed;                       // [expert of a layer] step of its last use; token count at its last miss
    std::set<std::pair<long long, int>> lru;                   // the experts whose w1 has a slot, the least recently used first
    // (review M1) the same order for those that can leave at once (both halves in slots that keep a home): the victims are looked for here. With the others in the one list, a host that
    // keeps a home for a part of the slots saw them gather at the old end until the scan met nothing else, and the exchange stopped for good after a few tokens
    std::set<std::pair<long long, int>> lru2;
    std::vector<int> ring;                                // transit slots
    unsigned long ring_at = 0;
    std::vector<std::pair<int, long long>> young;         // homes that became spare: place, step
    long long step = 0, tok = 0;
    long long n_use = 0, n_miss = 0, n_take = 0, n_transit = 0, n_direct = 0, n_back = 0, n_novictim = 0;
    int h1(int e) const { return e * 2; }                 // the halves of expert e (layer x nexp + id): xhalf
    int h2(int e) const { return e * 2 + 1; }
    bool on_card(int e) const { return m->slot[h1(e)] >= 0; }
    bool can_leave(int e) const { const int s1 = m->slot[h1(e)], s2 = m->slot[h2(e)]; return s1 >= 0 && s2 >= 0 && m->st[s1] == XS_COPY && m->st[s2] == XS_COPY; }
    void ins(int e) { lru.insert({used[e], e}); if (can_leave(e)) lru2.insert({used[e], e}); }
    void del(int e) { lru.erase({used[e], e}), lru2.erase({used[e], e}); }
    // the map as the loader made it; `layers` of it are exchanged (the MTP layer's experts, if they are the last layer, stay where they are: its routing is not in the record yet)
    bool init(XMap& map, int layers, int experts, const XSwapCfg& c, std::vector<XOp>& ops) {
        m = &map, nl = layers, nexp = experts, cfg = c;
        if (m->halves < nl * nexp * 2) return false;
        used.assign((size_t)nl * nexp, 0), missed.assign((size_t)nl * nexp, -(1ll << 40)), lru.clear(), lru2.clear(), ring.clear(), young.clear();
        // the ring: free slots, or the slots of the experts that got theirs last (they can be dropped at once if they kept their home)
        for (int p = m->places() - 1; p >= 0 && (int)ring.size() < cfg.ring; p--) {
            if (m->kind[p] != XK_SLOT) continue;
            if (m->st[p] == XS_COPY && m->who[p] >= 0 && m->who[p] < nl * nexp * 2) {
                const int e = m->who[p] / 2;              // drop the whole expert: a half alone on the card is of no use here
                for (int x : {h2(e), h1(e)}) if (m->slot[x] >= 0 && m->st[m->slot[x]] == XS_COPY) m->drop(x);
            }
            if (m->st[p] == XS_FREE && m->lend(p)) ring.push_back(p);
        }
        emit_tabs(ops);
        for (int e = 0; e < nl * nexp; e++) if (on_card(e)) used[e] = -1 - m->slot[h1(e)], ins(e);   // the loader's order: the hottest got the first slots
        return true;
    }
    void emit_tabs(std::vector<XOp>& ops) { for (int x : m->take_changed()) ops.push_back({XO_TAB, x, m->at[x], 0}); }
    void step_begin(int rows) {
        step++, tok += rows;
        young.erase(std::remove_if(young.begin(), young.end(), [&](const std::pair<int, long long>& y) { return y.second + 2 <= step; }), young.end());
    }
    bool is_young(int p) const { for (auto& y : young) if (y.first == p) return true; return false; }
    bool aged_spare() {                                   // a spare home that may be written now to the back of the map's list
        auto& v = m->spare_home;
        for (int i = (int)v.size() - 1; i >= 0; i--) if (!is_young(v[i])) { std::swap(v[i], v.back()); return true; }
        return false;
    }
    void touch(int e) {
        if (on_card(e)) del(e);
        used[e] = step;
        if (on_card(e)) ins(e);
    }
    // the least recently used expert that can be dropped at once; -1: none among the first `scan`
    int victim() const {
        int n = 0;
        if (cfg.test_wrong_victim)                        // WRONG on purpose: the expert used last, which this step's jobs may read
            for (auto it = lru.rbegin(); it != lru.rend(); ++it) { const int e = it->second, s1 = m->slot[h1(e)], s2 = m->slot[h2(e)]; if (s1 >= 0 && s2 >= 0 && m->st[s1] == XS_COPY && m->st[s2] == XS_COPY) return e; }
        const auto& from = cfg.test_one_list ? lru : lru2;
        for (auto it = from.begin(); it != from.end() && n < cfg.scan; ++it, n++) {
            const int e = it->second, s1 = m->slot[h1(e)], s2 = m->slot[h2(e)];
            if (it->first >= step) break;                 // used in this step: nobody older is left
            if (s1 >= 0 && s2 >= 0 && m->st[s1] == XS_COPY && m->st[s2] == XS_COPY) return e;
        }
        return -1;
    }
    // Slots for somebody else (the prompts' staging, between two steps): the least recently used experts whose halves keep their homes are dropped until `need` slots of the map are free;
    // their table words into ops. Returns the experts dropped. With cfg.fill the exchange takes the slots again when they are free and an expert is admitted
    int lend(int need, std::vector<XOp>& ops) {
        int n = 0;
        while ((int)m->free_slot.size() < need) {
            int v = -1;
            for (auto it = lru2.begin(); it != lru2.end() && v < 0; ++it) { const int e = it->second, s1 = m->slot[h1(e)], s2 = m->slot[h2(e)]; if (s1 >= 0 && s2 >= 0 && m->st[s1] == XS_COPY && m->st[s2] == XS_COPY) v = e; }
            if (v < 0) break;
            del(v);
            m->drop(h2(v)), m->drop(h1(v)), n++;
        }
        emit_tabs(ops);
        return n;
    }
    // ids [rows][topk] of MoE layer `layer` (its number among the exchanged layers). ops: in front of the ready word; behind: behind the layer. Returns the number of missing experts.
    // waits: the CARD says that this layer's w1 job waits for the ready word (its router's own count of halves in no slot). Without it nothing may be written that a job could read: no victim,
    // no copy in front, no ready word; the misses the map sees are read at home (they can only be halves whose table word was already on its way)
    int route(int layer, const int* ids, int rows, std::vector<XOp>& ops, std::vector<XOp>& behind, bool waits = true) { return route_n(layer, ids, rows * topk, ops, behind, waits); }
    // the same for any list of n experts of the layer: a row's ten, the ids of all rows, or the entries of the list of a step of several rows (one a expert; an expert twice is fine).
    // XO_NUM's index is the place in this list (the row's k, or the entry u of UnionJ's list)
    int route_n(int layer, const int* ids, int n, std::vector<XOp>& ops, std::vector<XOp>& behind, bool waits = true) {
        std::vector<int> u(ids, ids + n);
        std::sort(u.begin(), u.end()), u.erase(std::unique(u.begin(), u.end()), u.end());
        for (int id : u) touch(layer * nexp + id);
        int miss = 0, urgent = 0;
        for (int id : u) {
            const int e = layer * nexp + id;
            n_use++;
            if (on_card(e)) continue;
            miss++, n_miss++;
            const bool adm = tok - missed[e] <= cfg.win;
            missed[e] = tok;
            const int x1 = h1(e), x2 = h2(e);
            auto nums = [&](int place) { if (cfg.nums) for (int i = 0; i < n; i++) if (ids[i] == id) ops.push_back({XO_NUM, i, place, 0}); };
            // v: the victim; -2: none needed, two slots are free (cfg.fill); -1: the expert is not taken
            const int v = waits && adm && urgent < cfg.urgent && m->home[x1] >= 0 && m->home[x2] >= 0 && m->slot[x2] < 0 ? (cfg.fill && m->free_slot.size() >= 2 ? -2 : victim()) : -1;
            if (waits && adm && v == -1) n_novictim++;
            if (v != -1 && cfg.lane) {                    // the lane computes this use: table words of the victim in front, both copies and their table words behind
                if (v >= 0) del(v), m->drop(h2(v)), m->drop(h1(v));
                emit_tabs(ops);
                for (int x : {x1, x2}) {
                    XCopy c{};
                    if (!m->in_begin(x, c)) continue;
                    behind.push_back({XO_COPY, c.from, c.to, x});
                    m->in_done(x, false);
                    for (int y : m->take_changed()) behind.push_back({XO_TAB, y, m->at[y], 0});
                }
                ins(e);
                urgent++, n_take++;
            } else if (cfg.lane) n_direct++;              // (counted as before: a use that is not brought; the lane's)
            else if (v != -1) {
                if (v >= 0) del(v), m->drop(h2(v)), m->drop(h1(v));   // w2's slot first: w1 of the taken expert gets the victim's w1 slot, the pair stays side by side
                emit_tabs(ops);
                XCopy c{};
                m->in_begin(x1, c);
                const int old1 = m->home[x1];
                ops.push_back({XO_COPY, c.from, c.to, x1});
                m->in_done(x1, !cfg.keep_homes);
                emit_tabs(ops);
                nums(c.to);
                if (!cfg.keep_homes) young.push_back({old1, step});
                const int old2 = m->home[x2];
                if (m->in_begin(x2, c)) {                 // (the victim's second slot is free: both were dropped)
                    behind.push_back({XO_COPY, c.from, c.to, x2});
                    m->in_done(x2, !cfg.keep_homes);
                    for (int x : m->take_changed()) behind.push_back({XO_TAB, x, m->at[x], 0});
                    if (!cfg.keep_homes) young.push_back({old2, step + 1});
                }   // read at home by this layer's w2 job and by any job that got the old word before the copy landed
                ins(e);
                urgent++, n_take++;
            } else if (waits && cfg.nums && !urgent && !ring.empty() && m->home[x1] >= 0) {
                const int t = (int)(ring_at++ % ring.size());   // the w1 job of the layer before has ended when this layer's router has written its word: its ring slot is free again
                ops.push_back({XO_COPY, m->home[x1], ring[t], x1});
                nums(ring[t]);
                urgent++, n_transit++;
            } else n_direct++;
        }
        if (cfg.test_tab_first) std::stable_partition(behind.begin(), behind.end(), [](const XOp& o) { return o.k == XO_TAB; });   // WRONG on purpose
        if (cfg.test_one_half) { int nc = 0; behind.erase(std::remove_if(behind.begin(), behind.end(), [&](const XOp& o) { return o.k == XO_COPY && (nc++ & 1); }), behind.end()); }   // WRONG on purpose
        if (miss && waits) ops.push_back({XO_READY, layer, 0, 0});
        // the reserve: a sole expert near the cold end gets homes (it becomes a copy that can be dropped at once); one a layer at most
        int seen = 0, cp = 0;
        for (auto it = lru.begin(); it != lru.end() && seen < cfg.reserve; ++it, seen++) {
            const int e = it->second, s1 = m->slot[h1(e)], s2 = m->slot[h2(e)];
            if (it->first >= step || s1 < 0 || s2 < 0) continue;
            if (m->st[s1] == XS_COPY && m->st[s2] == XS_COPY) { cp++; continue; }
            bool any = false;                             // every sole half of it into a spare home that may be written now; with one home only the other half follows another time
            for (int x : {h1(e), h2(e)}) {
                XCopy c{};
                if (m->st[m->slot[x]] != XS_SOLE || !aged_spare() || !m->out_begin(x, c)) continue;
                behind.push_back({XO_COPY, c.from, c.to, x}), m->keep_done(x), any = true;
            }
            if (any) { n_back++; if (can_leave(e)) lru2.insert({used[e], e}); break; }
        }
        (void)cp;
        return miss;
    }
};
}  // namespace m5
