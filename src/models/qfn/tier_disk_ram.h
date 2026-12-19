#pragma once
// [disk-tier-r3] the RAM tier's bookkeeping (DECISIONS 2026-12-09: LRU): slots of one
// expert each (its cold groups, NGRP x the group size, in pinned slabs), an LRU list, and the rules that make eviction safe
// while the GPU runs ahead:
//   - pinned: a copy out of the slot is in flight (a VRAM expert-cache admission); never evicted until it is done;
//   - protected: the slot is read by the layer whose gate is being served (its job list was built before the gate);
//     only the gate's own service may evict, and only what the current layer does not read (stamp != the gate's stamp);
//   - loading: a disk read into the slot is in flight;
//   - retiring: the slot's slab is being given back (host memory pressure): it gets no new expert, its expert is evicted
//     at the next gate that may (or by the idle path while no step runs), and an empty retiring slab at the end is released.
// Slots are added and released in whole slabs at the end, so slot indices stay stable. No slab is added while slabs retire
// ([disk-tier-r23fix] review M4: a slab behind retiring ones would keep them from ever being released). Retiring rounds the
// kept slots UP to whole slabs (review M5: the tier never goes below what the caller keeps, i.e. its floor). Pins are counted
// per slot (pinned_slots: distinct experts with a copy in flight), so the engine can cap them below the floor's headroom. No CUDA, no threads: the engine
// holds its mutex around every call. tests/disk_tier_ram_unit.cpp checks the order and the rules.
// [disk-tier-r45fix] (review M4 / N5) the free slots that are not retiring are kept in an ordered set and the retiring slots
// counted, so take / take_free / free_slots / retiring_slots no longer scan every slot (a prefill gate called them per named
// expert while the GPU waited); the lowest free index still goes first.
#include <algorithm>
#include <cstdint>
#include <set>
#include <vector>

namespace qe_disktier {

class RamTier {
public:
    enum State : char { kFree = 0, kRes = 1, kLoad = 2 };
    explicit RamTier(int per_slab = 1) : per_(std::max(1, per_slab)) {}
    int per_slab() const { return per_; }
    int slots() const { return (int)key_.size(); }
    int slabs() const { return slots() / per_; }
    int used() const { return used_; }
    int capacity() const { return slots() - retiring_slots(); }
    int retiring_slots() const { return nret_; }
    void set_keys(int nkeys) { slot_of_.assign(nkeys, -1); }
    int slot_of(int key) const { return key >= 0 && key < (int)slot_of_.size() ? slot_of_[key] : -1; }
    int key_of(int s) const { return key_[s]; }
    State state(int s) const { return (State)st_[s]; }
    bool retiring(int s) const { return retire_[s] != 0; }
    int pins(int s) const { return pin_[s]; }
    int pinned_slots() const { return npin_; }

    // one more slab of free slots at the end; returns its first slot. -1 while slabs retire (review M4: refused; the caller
    // gives the new memory back)
    int add_slab() {
        if (retiring_slots() > 0) return -1;
        const int s0 = slots();
        for (int i = 0; i < per_; i++) {
            key_.push_back(-1);
            st_.push_back(kFree);
            pin_.push_back(0);
            prot_.push_back(0);
            retire_.push_back(0);
            prev_.push_back(-1);
            next_.push_back(-1);
            free_.insert(s0 + i);
        }
        return s0;
    }

    // a slot for a new expert: a free slot (lowest index), else the least recently used resident slot that is not pinned, not
    // protected by this stamp and not retiring. -1: none. *evicted: the expert that left (-1: a free slot)
    int take(unsigned stamp, int* evicted) {
        *evicted = -1;
        if (!free_.empty()) return *free_.begin();
        for (int s = tail_; s >= 0; s = prev_[s])
            if (st_[s] == kRes && !pin_[s] && prot_[s] != stamp && !retire_[s]) {
                *evicted = key_[s];
                drop(s);
                return s;
            }
        return -1;
    }
    // [disk-tier-r4] a free slot only (lowest index, not retiring), no eviction; -1: none. Lookahead / prefill-ahead reads take
    // only these: a free slot has no table entry pointing at it, so a read may fill it while kernels run
    int take_free() const { return free_.empty() ? -1 : *free_.begin(); }
    // [disk-tier-r4] free slots that are not retiring
    int free_slots() const { return (int)free_.size(); }
    // [disk-tier-r4] the least recently used resident slot that may go (not pinned, not protected by this stamp, not retiring) is
    // evicted and left free; returns it (-1: none), its expert in *evicted
    int evict_lru(unsigned stamp, int* evicted) {
        *evicted = -1;
        for (int s = tail_; s >= 0; s = prev_[s])
            if (st_[s] == kRes && !pin_[s] && prot_[s] != stamp && !retire_[s]) {
                *evicted = key_[s];
                drop(s);
                return s;
            }
        return -1;
    }
    // [disk-tier-r5] as evict_lru, only a slot for which ok(key, slot) holds (the staging ring's reads: only experts no table entry
    // points at may go outside a gate)
    template <class Ok>
    int evict_lru_if(unsigned stamp, int* evicted, Ok ok) {
        *evicted = -1;
        for (int s = tail_; s >= 0; s = prev_[s])
            if (st_[s] == kRes && !pin_[s] && prot_[s] != stamp && !retire_[s] && ok(key_[s], s)) {
                *evicted = key_[s];
                drop(s);
                return s;
            }
        return -1;
    }
    // the expert key starts loading into slot s (from take)
    void load(int s, int key) {
        free_.erase(s);
        key_[s] = key;
        st_[s] = kLoad;
        slot_of_[key] = s;
        used_++;
    }
    // the load of slot s is done: resident, at the most recently used end (mru) or the least recently used end (a prefill's
    // reads: they leave first and keep decode's working set)
    void loaded(int s, bool mru) {
        st_[s] = kRes;
        link(s, mru);
    }
    // a load failed: the slot is free again
    void unload(int s) {
        if (key_[s] >= 0) slot_of_[key_[s]] = -1;
        key_[s] = -1;
        st_[s] = kFree;
        used_--;
        if (!retire_[s]) free_.insert(s);
    }
    void touch(int s) {
        if (st_[s] != kRes) return;
        unlink(s);
        link(s, true);
    }
    void protect(int s, unsigned stamp) { prot_[s] = stamp; }
    void pin(int s) { if (pin_[s]++ == 0) npin_++; }
    void unpin(int s) { if (pin_[s] > 0 && --pin_[s] == 0) npin_--; }

    // evict slot s (resident, the caller checked the rules); returns its expert
    int evict(int s) {
        const int k = key_[s];
        drop(s);
        return k;
    }
    // the slabs past the first keep_slots slots retire (whole slabs from the end, rounded UP: capacity >= keep_slots, review
    // M5); returns the slots retiring now
    int retire_to(int keep_slots) {
        const int keep_slabs = std::max(0, (keep_slots + per_ - 1) / per_);
        int n = 0;
        for (int s = keep_slabs * per_; s < slots(); s++)
            if (!retire_[s]) {
                retire_[s] = 1;
                free_.erase(s);
                n++;
            }
        nret_ += n;
        return n;
    }
    // retiring slabs come back (growth before they were released)
    void unretire_all() {
        for (int s = 0; s < slots(); s++)
            if (retire_[s]) {
                retire_[s] = 0;
                if (st_[s] == kFree) free_.insert(s);
            }
        nret_ = 0;
    }
    // the residents of retiring slots that may go now (not pinned, not protected by this stamp, not loading)
    std::vector<int> evictable_retiring(unsigned stamp) const {
        std::vector<int> v;
        if (!nret_) return v;
        for (int s = 0; s < slots(); s++)
            if (retire_[s] && st_[s] == kRes && !pin_[s] && prot_[s] != stamp) v.push_back(s);
        return v;
    }
    // whole retiring slabs at the end with every slot free: how many can be released
    int releasable_slabs() const {
        int n = 0;
        for (int b = slabs() - 1; b >= 0; b--) {
            bool ok = true;
            for (int s = b * per_; s < (b + 1) * per_ && ok; s++) ok = retire_[s] && st_[s] == kFree && !pin_[s];
            if (!ok) break;
            n++;
        }
        return n;
    }
    // release n slabs from the end (releasable_slabs() of them)
    void release_slabs(int n) {
        const int ns = std::max(0, slots() - n * per_);
        for (int s = ns; s < slots(); s++) {
            nret_ -= retire_[s] != 0;
            free_.erase(s);
        }
        key_.resize(ns);
        st_.resize(ns);
        pin_.resize(ns);
        prot_.resize(ns);
        retire_.resize(ns);
        prev_.resize(ns);
        next_.resize(ns);
    }
    // LRU order (most recent first), for the tests and the log
    std::vector<int> order() const {
        std::vector<int> v;
        for (int s = head_; s >= 0; s = next_[s]) v.push_back(s);
        return v;
    }

private:
    void drop(int s) {
        unlink(s);
        if (key_[s] >= 0) slot_of_[key_[s]] = -1;
        key_[s] = -1;
        st_[s] = kFree;
        used_--;
        if (!retire_[s]) free_.insert(s);
    }
    void link(int s, bool front) {
        if (front) {
            prev_[s] = -1;
            next_[s] = head_;
            if (head_ >= 0) prev_[head_] = s;
            head_ = s;
            if (tail_ < 0) tail_ = s;
        } else {
            next_[s] = -1;
            prev_[s] = tail_;
            if (tail_ >= 0) next_[tail_] = s;
            tail_ = s;
            if (head_ < 0) head_ = s;
        }
    }
    void unlink(int s) {
        if (prev_[s] >= 0) next_[prev_[s]] = next_[s];
        else if (head_ == s) head_ = next_[s];
        if (next_[s] >= 0) prev_[next_[s]] = prev_[s];
        else if (tail_ == s) tail_ = prev_[s];
        prev_[s] = next_[s] = -1;
    }
    int per_;
    std::vector<int> key_, slot_of_, pin_, prev_, next_;
    std::vector<unsigned> prot_;
    std::vector<char> st_, retire_;
    int head_ = -1, tail_ = -1, used_ = 0, npin_ = 0, nret_ = 0;
    std::set<int> free_;  // free slots that are not retiring
};

}  // namespace qe_disktier
