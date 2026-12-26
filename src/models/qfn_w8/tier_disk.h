#pragma once
// [disk-tier-r0] Qwen4 expert tiers on small hosts: how many of the host-backed (cold)
// routed experts the host can keep in pinned RAM, and how many would have to live on disk.
//
// The host-RAM plan of memory_budget.h pins every cold expert ("never reduced"): a 16 GB host is refused at load by the pin
// guard (exit 3) and a 24 GB host starts with nothing it can give back. This plan sizes a RAM tier instead, from a start-up
// probe (MemTotal / MemAvailable / the cgroup limit / the WDDM pin cap), and never refuses: what does not fit is counted as
// disk experts (the tier itself is at least its floor, see floor_experts).
// Below 48 GB (the effective MemTotal, cgroup included):
//   reserve (OS + desktop + browser): 5 GB at <= 16 GB rising linearly to 8 GB at 48 GB (QE_HOST_RESERVE_GB wins);
//   base (the server process): 3.5 GB at <= 16 GB rising to 6 GB at 48 GB (QE_HOST_BASE_GB wins);
//   margin: max(1.5 GB, 8 % of MemTotal): the tier gives memory back within a step (the archive did not);
//   n-gram rows: the pinned table's bytes, or (table in the page cache) a 1.5 GB share kept for its hot rows, at least the
//     disk tier's n-gram row cache ([disk-tier-r45fix] review M2: counted here, before the tier is sized; with the row cache on,
//     its O_DIRECT reads replace the page cache for the decode rows, so the share holds the cache);
//   other pins: what memory_budget.h pins at start besides the experts and the n-gram table (the FLASH_KV=ram pool);
//   room     = MemTotal - reserve - base - engine buffers - other pins - n-gram rows - margin  (the machine's size)
//   room now = MemAvailable - margin - other pins - n-gram rows                                (what is free at start)
//   tier     = min(cold, room, room now, the pin cap left, FLASH_DISK_RAM_GB), at least the floor.
// From 48 GB up the tier follows memory_budget.h's own decision exactly ([disk-tier-r01fix], review M2): the cold experts are
// all in RAM unless memory_budget.h itself finds they do not fit (its room - the experts < 0, or the pin cap left < the
// experts: the two cases it warns about); what is free at start only warns there, as in memory_budget.h. So every host that
// memory_budget.h plans without an expert warning keeps "no disk", whatever MemAvailable says at start.
// No CUDA dependency: tests/disk_tier_plan_unit.cpp builds it with a plain C++ compiler.
#include "../../common/memory_budget.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <mutex>
#include <string>
#include <vector>

namespace qe_disktier {

using qe_hostbudget::GB;

struct In {
    double total = 0, avail = 0;        // MemTotal / MemAvailable (bytes)
    double cg_limit = 0, cg_anon = 0;   // cgroup v2 memory.max of the process and its anonymous bytes (0: no limit)
    double reserve = -1, base = -1;     // explicit QE_HOST_RESERVE_GB / QE_HOST_BASE_GB (bytes; < 0: the scaled defaults)
    double pin_cap = 0;                 // [win-pin-cap] host memory one card may map (WDDM; 0: no cap)
    double fixed = 0;                   // the engine's other pinned buffers (embeddings, head rows)
    double pinned_other = 0;            // other pins at start: memory_budget.h's FLASH_KV=ram pool (Out::kv) (review M3)
    double ngram = 0;                   // the n-gram table's bytes (0: none)
    bool ngram_pinned = false;          // the host-RAM plan pins it
    double ngram_rowcache = 0;          // the disk tier's n-gram row cache (bytes, tier_disk_ngram.h rowcache_bytes; table not pinned)
    double cold = 0;                    // host-backed routed expert bytes (estimate before the load, real after)
    double unit = 0;                    // bytes of one routed expert (all its groups)
    double floor = 0;                   // the tier's minimum (bytes): floor_experts(...) x unit
    double ram_cap = -1;                // FLASH_DISK_RAM_GB (bytes; < 0: unset)
};

struct Out {
    double reserve = 0, base = 0, margin = 0, ngram_rows = 0;
    double room = 0, room_now = 0, cap_left = 0;  // cap_left: infinite without a pin cap
    double tier = 0;                     // pinned RAM tier for cold experts (bytes)
    long long n_cold = 0, n_ram = 0, n_disk = 0;
    bool needed = false;                 // the cold experts do not all fit the RAM tier (unit > 0: n_disk > 0)
    bool hb_rule = false;                // >= 48 GB: sized by memory_budget.h's decision (no margin, free now ignored)
    std::string bound;                   // what sized the tier: "fits", "room", "free now", "pin cap", "FLASH_DISK_RAM_GB", "floor"
};

// The tier's minimum in experts ([disk-tier-r01fix], review M1): a decode step needs the experts of two layers at once (the
// gate of layer l may evict only what layer l's jobs do not use; the previous layer is done), at most 2 x TOPK x the step's
// rows (verify rows of every slot), never more than two layers hold (2 x NE). A prefill batch reads a whole layer through
// the gate (every expert of the layer may be routed) while the expert cache's copies out of RAM slots are in flight (<= 128
// groups = 32 experts per launch, two launches): one layer + 64 experts is the least the tier can serve at all.
//   floor = min(2 x NE, max(NE + 64, 2 x TOPK x rows_per_step))
inline long long floor_experts(int ne, int topk, long long rows_per_step) {
    const long long two = 2LL * ne, step = 2LL * topk * std::max(1LL, rows_per_step);
    return std::min(two, std::max<long long>(ne + 64, step));
}

inline double lerp48(double total, double at16, double at48) {
    const double t = std::clamp((total - 16 * GB) / (32 * GB), 0.0, 1.0);
    return at16 + (at48 - at16) * t;
}
inline double scaled_reserve(double total) {
    return total >= 48 * GB ? qe_hostbudget::default_reserve(total) : lerp48(total, 5 * GB, 8 * GB);
}
inline double scaled_base(double total) { return total >= 48 * GB ? 6 * GB : lerp48(total, 3.5 * GB, 6 * GB); }
// [disk-tier-r45fix] (review M2) the bytes the disk tier's n-gram row cache takes for a budget of `bytes` (tier_disk_ngram.h
// RowCache: power-of-two sets of 8 rows, row + 8-byte key each; tests/ngram_rowcache_unit.cpp checks the two agree)
inline double ngram_rowcache_bytes(size_t bytes, int row_bytes) {
    const size_t per = (size_t)row_bytes + 8, rows = bytes / per;
    if (rows < 8) return 0.0;
    size_t nsets = 1;
    while (nsets * 2 * 8 <= rows) nsets *= 2;
    return (double)(nsets * 8 * per);
}
inline double tier_margin(double total) { return std::max(1.5 * GB, 0.08 * total); }

inline Out plan(const In& in) {
    Out o;
    qe_hostbudget::In hi;
    hi.total = in.total;
    hi.avail = in.avail;
    hi.cg_limit = in.cg_limit;
    hi.cg_anon = in.cg_anon;
    const double total = qe_hostbudget::eff_total(hi), avail = qe_hostbudget::eff_avail(hi);
    const double cold = std::max(0.0, in.cold);
    o.ngram_rows = in.ngram <= 0 ? 0.0 : in.ngram_pinned ? in.ngram : std::max(std::min(in.ngram, 1.5 * GB), std::max(0.0, in.ngram_rowcache));
    double t = cold;
    o.bound = "fits";
    auto lower = [&](double v, const char* why) {
        if (v < t) { t = v; o.bound = why; }
    };
    if (total >= 48 * GB) {
        // memory_budget.h's decision (review M2): its room (no margin), what is free now only warns
        o.hb_rule = true;
        hi.reserve = in.reserve;
        hi.base = in.base >= 0 ? in.base : 6 * GB;
        hi.fixed = in.fixed;
        hi.experts = cold;
        hi.pin_cap = in.pin_cap;
        hi.qfn = true;
        const qe_hostbudget::Out h = qe_hostbudget::plan(hi);
        o.reserve = h.reserve;
        o.base = hi.base;
        o.margin = 0;
        o.room = h.room;
        o.room_now = h.room_now;
        o.cap_left = in.pin_cap > 0 ? in.pin_cap - in.fixed : INFINITY;
        lower(o.room, "room");
        lower(o.cap_left, "pin cap");
    } else {
        o.reserve = in.reserve >= 0 ? in.reserve : scaled_reserve(total);
        o.base = in.base >= 0 ? in.base : scaled_base(total);
        o.margin = tier_margin(total);
        const double other = std::max(0.0, in.pinned_other);
        o.room = total - o.reserve - o.base - in.fixed - other - o.ngram_rows - o.margin;
        o.room_now = avail - o.margin - other - o.ngram_rows;
        o.cap_left = in.pin_cap > 0 ? in.pin_cap - in.fixed - other - (in.ngram_pinned ? in.ngram : 0.0) : INFINITY;
        lower(o.room, "room");
        lower(o.room_now, "free now");
        lower(o.cap_left, "pin cap");
    }
    if (in.ram_cap >= 0) lower(in.ram_cap, "FLASH_DISK_RAM_GB");
    const double fl = std::min(cold, std::max(0.0, in.floor));
    if (t < fl) { t = fl; o.bound = "floor"; }
    o.tier = std::max(0.0, t);
    if (in.unit > 0) {
        o.n_cold = (long long)std::llround(cold / in.unit);
        o.n_ram = std::min(o.n_cold, (long long)std::floor(o.tier / in.unit + 1e-9));
        if (o.tier >= cold) o.n_ram = o.n_cold;
        o.n_disk = o.n_cold - o.n_ram;
        o.needed = o.n_disk > 0;  // (review L3: counted in whole experts, as the line prints them)
        if (!o.needed) o.bound = "fits";
    } else {
        o.needed = o.tier < cold;
    }
    return o;
}

// the start-up line's probe part
inline std::string probe(const In& in, const Out& o) {
    using qe_hostbudget::fmt;
    const double tot = in.cg_limit > 0 ? std::min(in.total, in.cg_limit) : in.total;
    std::string s = fmt("RAM tier %.1f GB of %.1f GB host-backed", o.tier / GB, in.cold / GB) + " (" + o.bound;
    if (o.hb_rule) {  // (>= 48 GB: memory_budget.h's room, no tier margin; review N1: signed values)
        s += fmt("; host plan room %.1f GB = MemTotal %.1f - reserve %.1f", o.room / GB, tot / GB, o.reserve / GB) +
             fmt(" - server base %.1f - engine buffers %.1f (>= 48 GB: the host plan's rule, free now only warns)", o.base / GB, in.fixed / GB);
    } else {
        s += fmt("; probe: room %.1f GB = MemTotal %.1f - reserve %.1f", o.room / GB, tot / GB, o.reserve / GB) +
             fmt(" - server base %.1f - engine buffers %.1f", o.base / GB, in.fixed / GB);
        if (in.pinned_other > 0) s += fmt(" - other pins %.1f", in.pinned_other / GB);
        s += fmt(" - n-gram rows %.1f", o.ngram_rows / GB) +
             (in.ngram_rowcache > 0 && !in.ngram_pinned ? fmt(" (row cache %.2f inside)", in.ngram_rowcache / GB) : std::string()) +
             fmt(" - margin %.1f", o.margin / GB) +
             fmt("; free now %.1f GB above the margin", o.room_now / GB);
    }
    if (in.cg_limit > 0) s += fmt("; cgroup limit %.1f GB", in.cg_limit / GB);
    if (in.pin_cap > 0) s += fmt("; pin cap left %.1f GB", o.cap_left / GB);
    if (in.ram_cap >= 0) s += fmt("; FLASH_DISK_RAM_GB %.1f", in.ram_cap / GB);
    return s + ")";
}

// [disk-tier-r5b] before the expert budget (alloc_state): the disk tier is likely on when the host plan's RAM tier (tier, bytes; < 0:
// no plan) is smaller than all routed experts (routed) by more than one expert (unit), or forced (mode 1); mode 0 = off. Then the
// prefill batches are big (one disk pass per prompt). A wrong "likely" only costs batch memory, restored when the tier stays off
inline bool one_pass_likely(double tier, double routed, double unit, int mode) {
    if (mode == 0) return false;
    if (mode == 1) return true;
    return tier >= 0 && tier + unit < routed;
}

// [disk-tier-r5bfix] dt_decide's rule on one card (cold: the host-backed bytes after the budget; tier < 0: no host plan): on when
// forced (mode 1) or when the RAM tier is smaller than the cold experts by more than one expert; mode 0 off; other modes = auto.
// one_pass_likely(tier, routed, unit, mode) is true whenever this is true for some cold <= routed (unit-tested: a superset)
inline bool one_card_on(int mode, double cold, double tier, double unit) {
    if (mode == 0 || cold <= 0) return false;
    if (mode == 1) return true;
    return tier >= 0 && cold > tier + unit;
}

// [disk-tier-r5bfix] (review L3) the worker layouts the disk tier serves, shared by dt_decide and the one-pass candidate: 1 one card
// running the whole model alone, 2 two cards in plain TP (no band arena), 0 none (pipeline stages, shared expert views, several
// workers per card, context-parallel workers)
inline int tier_shape(int ngpu, bool pp, bool views, int card_workers, bool cp, bool arena_empty) {
    if (pp || views || card_workers != 1 || cp) return 0;
    if (ngpu == 1) return 1;
    return ngpu == 2 && arena_empty ? 2 : 0;
}
// the one-pass candidate's engine conditions besides one_pass_likely: a tier layout without a band arena, a small card, deferred
// expert loading (else load_deferred_groups never reaches the budget and dt_decide: FLASH_EC=0 / FLASH_EC_BUDGET=0), and
// FLASH_DISK_PFB > 0
inline bool pf_candidate_ok(int shape, bool arena_empty, bool small_card, bool ec_defer, int disk_pfb) {
    return shape != 0 && arena_empty && small_card && ec_defer && disk_pfb > 0;
}

// [disk-tier-r5bfix] (review M2) the disk tier's big batch, decided after the expert budget: the most rows (base + whole steps, at
// most want) whose extra bytes (cost(rows), non-decreasing in rows) fit room (the VRAM free above the margin, before any resident
// group); base when not even one more step fits. So FLASH_DISK_PFB larger than the card takes what fits instead of failing the load
template <class Cost>
inline int big_rows(int base, int want, int step, double room, Cost cost) {
    int best = base;
    if (step <= 0) return best;
    for (int r = base + step; r <= want; r += step) {
        if (cost(r) > room) break;
        best = r;
    }
    return best;
}

// ---- [q4-two-small-r3] the disk tier on two small cards (plain TP2 "R3 results") ----
// Design: one group file per model (the same file as one card: its layout does not depend on the cards), read by both ranks; one
// RAM-tier budget per process (the host plan's), split over the ranks by their host-backed bytes; each rank keeps its own slabs,
// LRU, gate, service thread and reader pool. The ranks hold disjoint groups of every expert (make_plan's interleave: groups 0 / 2
// on rank 0, 1 / 3 on rank 1), route the same experts at the same step, and so miss the same experts at the same time: each reads
// only its own groups (no byte read twice, no byte held twice), and nothing is shared between the ranks' steps (no cross-rank
// lock or eviction epoch). The n-gram row cache is one per process (both ranks ask for the same rows).

// a RAM-tier slot of a rank holds only that rank's groups of the expert: each local group's position in the slot (pos[e * ngrp +
// g], -1 not on this rank) and the slot's group count (the most any expert has here). One card: position = group, ngrp per slot
inline int slot_layout(const std::vector<int>& gcard, int rank, int ne1, int ngrp, std::vector<int>& pos) {
    pos.assign((size_t)ne1 * ngrp, -1);
    int gpe = 0;
    for (int e = 0; e < ne1; e++) {
        int n = 0;
        for (int g = 0; g < ngrp; g++) {
            const size_t k = (size_t)e * ngrp + g;
            if (gcard.empty() ? rank == 0 : (k < gcard.size() && gcard[k] == rank)) pos[k] = n++;
        }
        gpe = std::max(gpe, n);
    }
    return gpe;
}

// the file reads of one expert's cold groups ci in [c0, c0 + nc) (ascending group): runs of groups adjacent both in the file (fg:
// the group's index in the file record) and in the slot (sg: its slot position); (first ci, groups) per run. One card: one run per
// expert, as before (fg = sg, and the cold groups of an expert are a prefix: the expert budget cuts in group order). A TP rank:
// one run per group (its groups are every other one in the file)
struct Run {
    int c = 0, n = 0;
};
inline std::vector<Run> read_runs(const int* fg, const int* sg, int c0, int nc) {
    std::vector<Run> r;
    for (int c = c0; c < c0 + nc;) {
        int e = c + 1;
        while (e < c0 + nc && fg[e] == fg[e - 1] + 1 && sg[e] == sg[e - 1] + 1) e++;
        r.push_back({c, e - c});
        c = e;
    }
    return r;
}

// a rank's share of the process's RAM tier: its host-backed bytes over all ranks'
inline double rank_share(double mine, double total) { return total > 0 ? std::clamp(mine / total, 0.0, 1.0) : 0.0; }

// the process's decision on two cards (the same on every rank: both must agree, their prefill batches depend on it). 1: on (forced,
// or the plan's tier (< 0: no plan, everything fits) holds less than all ranks' host-backed bytes minus one expert); 0: off, it
// fits; 2: on, but a rank has no host-backed group (its card holds all of them): that rank only writes / checks its part of the
// group file and keeps no RAM tier; the other rank's tier is the process's ([q4-two-small-r3fix] review M4: before, 2 meant off,
// and every host-backed group of the other card stayed pinned exactly when the host was short)
inline int tp_decision(int mode, double total, double min_rank, double tier, double unit) {
    if (mode == 0 || total <= 0) return 0;
    if (mode != 1 && (tier < 0 || total <= tier + unit)) return 0;
    return min_rank > 0 ? 1 : 2;
}
// [q4-two-small-r3fix] (review L2) whether the ranks meet at all: without a host plan's tier (everything fits) and not forced, the
// decision is off whatever the ranks post (tp_decision), so no rank waits for the other (the same inputs on every rank)
inline bool tp_meet_needed(int mode, double tier) { return mode != 0 && (mode == 1 || tier >= 0); }

// the rendezvous of a process's TP ranks: each posts a value (and an optional second one); returns when every rank posted (sum and
// smallest post, the second values' sum), or early when abort() says the load stopped (another rank ran out of device memory: the
// in-process retry), or at the timeout (a rank that never comes). The last arrival resets it, so the next start (a retry) meets
// again. [q4-two-small-r3fix] (review L3) a timeout marks the meeting: a rank that arrives late returns at once with the same
// "timed out" (before: it waited the full timeout again, and a start took up to twice the timeout); the meeting resets when the
// last rank has come, or by reset() (the load's retry gate: both ranks are there, nobody is inside a meeting)
class RankMeet {
public:
    struct R {
        bool ok = false, aborted = false, timed_out = false;
        double sum = 0, min = 0, sum2 = 0;
        unsigned gen = 0;  // (which meeting: every rank of one meeting gets the same number)
    };
    template <class Abort>
    R meet(int n, int rank, double v, Abort abort, double timeout_s, double v2 = 0) {
        std::unique_lock<std::mutex> l(mu_);
        if (n < 1 || n > kMax || rank < 0 || rank >= n) return R{};
        if (timed_) {  // (a late rank of a meeting that timed out: the same answer at once)
            R r;
            r.timed_out = true;
            r.aborted = abort();
            if (++arrived_ >= n) clear_();
            return r;
        }
        v_[rank] = v;
        w_[rank] = v2;
        const unsigned g = gen_;
        if (++arrived_ == n) {
            double s = 0, m = v_[0], s2 = 0;
            for (int i = 0; i < n; i++) s += v_[i], m = std::min(m, v_[i]), s2 += w_[i];
            last_ = R{true, false, false, s, m, s2, gen_ + 1};
            arrived_ = 0;
            gen_++;
            cv_.notify_all();
            return last_;
        }
        const auto t0 = std::chrono::steady_clock::now();
        while (gen_ == g) {
            if (abort()) {
                arrived_--;
                R r;
                r.aborted = true;
                return r;
            }
            if (timed_ || std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > timeout_s) {
                timed_ = true;  // (this rank stays counted: the late ones complete the count and reset it)
                R r;
                r.timed_out = true;
                cv_.notify_all();
                return r;
            }
            cv_.wait_for(l, std::chrono::milliseconds(20));
        }
        return last_;
    }
    void reset() {
        std::lock_guard<std::mutex> l(mu_);
        clear_();
    }

private:
    void clear_() {
        arrived_ = 0;
        timed_ = false;
        gen_++;
        cv_.notify_all();
    }
    static constexpr int kMax = 8;
    std::mutex mu_;
    std::condition_variable cv_;
    unsigned gen_ = 0;
    int arrived_ = 0;
    bool timed_ = false;
    double v_[kMax] = {}, w_[kMax] = {};
    R last_;
};

// ---- [q4-two-small-r3fix] (review L6) the shared group file's bookkeeping, without I/O (flash_disk.cuh DtSess holds the descriptors
// and calls these under its lock; tests/disk_tier_plan_unit.cpp drives them from two threads) ----
struct SessState {
    unsigned gen = 0;  // the ranks' meeting this decision belongs to
    int users = 0, members = 0, done = 0;
    int state = 0;     // 1 reused, 2 writing, 3 written (sealed + renamed), -1 failed (no disk tier)
    bool bad = false;  // (review L1) a read of this file failed before it was sealed: the sealing rank names it <file>.bad
    // a rank finished writing its groups: true = it is the last one and seals the file
    bool finish() { return state == 2 && ++done >= members; }
    // a rank leaves (its release): true = the last one out (removes an unfinished temp file, the lock, the descriptor)
    bool leave() { return --users <= 0; }
    // (review L1) a read failed: true = the file is under its name, rename it to .bad now; false = not sealed yet, marked for the
    // sealing rank (a rename now would find no file and the bad file would be sealed under its name)
    bool read_failed() {
        if (state == 2) {
            bad = true;
            return false;
        }
        return state == 1 || state == 3;
    }
};
// (review M2) the ranks' probe verdicts: the file is kept only when no rank found its groups different (each rank checks only its
// own groups, so one rank's "equal" says nothing about the other's); a meeting that failed (timeout) counts as different: a
// rewrite is always correct, a kept stale file is not
inline bool probe_keep(const RankMeet::R& m, bool mine_bad) {
    if (mine_bad) return false;
    return m.ok && m.sum == 0;
}

// [q4-two-small-r3fix] (review L4) the bytes a rank gives back when the host is short: its share of the deficit (two samplers watch
// one host), plus what the other rank could not give (it is at its floor), minus what is already on its way out
inline double pressure_give(double deficit, double share, double other_short, double leaving) {
    return deficit * share + std::max(0.0, other_short) - leaving;
}
// what a rank could not give of its own part (the floor stopped it): the other rank adds it to its give. want: its give before the
// floor, can: the bytes above its floor
inline double pressure_short(double want, double can) { return std::max(0.0, want - std::max(0.0, can)); }

// [q4-two-small-r3fix] (review M3) every rank must run the same prefill batch rows (the callers size batches from rank 0, and a rank
// whose big batch lives in its KV tails checks the tails' room only against its own rows): after the existing all-or-none step, the
// smallest batch on every rank, its middle rows no larger. r: (rows, middle rows) per rank. true: something changed
inline bool agree_rows(std::vector<std::pair<int, int>>& r) {
    if (r.empty()) return false;
    int m = r[0].first;
    for (auto& x : r) m = std::min(m, x.first);
    bool ch = false;
    for (auto& x : r) {
        if (x.first != m) x.first = m, ch = true;
        if (x.second > m) x.second = m, ch = true;
    }
    return ch;
}

}  // namespace qe_disktier
