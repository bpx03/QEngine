#pragma once
// [disk-tier-r3 / r23fix] the host side of one gate request (flash_disk.cuh k_dt_gate / dt_serve), CUDA-free so the unit test can
// drive it ([disk-tier-r23fix] review L9). The engine holds the tier's mutex around every call.
//   begin: the gate's layer protected (its job list was built before the gate: its RAM experts are read by its jobs), the
//          retiring slots' residents out (the patch budget kept for the misses), the missed experts collected;
//   place: a slot per missed expert (free, else the LRU victim that is not protected / pinned / retiring); what finds none
//          waits in `need` (the engine reaps copy pins and calls place again, at most a few seconds);
//   end:   after the reads: read experts resident (decode at the MRU end, prefill at the LRU end), the mirror and the device
//          patches absent -> slot; a failed read frees its slot again. Every miss gets its answer: the slot's group, or,
//          when its expert could not be read / placed, the poison group (review M3 / M5: the bytes the engine answers with
//          there make the rows that use the expert non-finite, the NaN guard fails exactly those requests, nothing aborts;
//          the table entry stays absent, so the next step asks for it again).
// Table entries: a RAM slot's group is (address | 1) (host / zero-copy), absent is kAbsent | j << 2 | 2 (j = the group's index
// in its layer's cold list), an expert-cache slot is a plain device address. Patches are [ci, old (0: any), new]; the gate
// kernel applies a patch only where the device entry still equals old (an expert-cache slot that took the group stays).
#include "disk_tier_ram.h"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace qe_disktier {

constexpr uint64_t kAbsent = (uint64_t)1 << 62;
inline uint64_t absent_of(int j) { return kAbsent | ((uint64_t)j << 2) | 2; }
inline bool is_absent(uint64_t p) { return (p >> 62) & 1; }

// the cold groups' maps (fixed after the load). Keys: layer x ne1 + expert. ci_g: the group's position in its expert's RAM-tier
// slot; ci_f: its group index in the group file's record ([q4-two-small-r3]: they differ on a TP rank, which holds every other
// group of an expert; one card: equal)
struct ColdMap {
    std::vector<int> ci_key, ci_g, ci_j, key_ci0, key_nci, lay_coff, lay_nc, ci_f;
    int ne1 = 0, ngrp = 0;
    int layer_of(int ci) const { return (int)(std::upper_bound(lay_coff.begin(), lay_coff.end(), ci) - lay_coff.begin()) - 1; }
};

struct Patches {
    unsigned long long* buf = nullptr;
    int cap = 0, n = 0;
    bool push(uint64_t ci, uint64_t old, uint64_t nv) {
        if (n >= cap) return false;
        buf[3 * n] = ci;
        buf[3 * n + 1] = old;
        buf[3 * n + 2] = nv;
        n++;
        return true;
    }
};

// key leaves slot s: mirror entries that point into the slot go absent (an expert-cache slot's entry stays), one conditional
// patch per group. false: the patch buffer is full (review L3: an eviction patch must never be dropped, the caller stops)
template <class SlotAddr>
bool evict_key(const ColdMap& m, int key, int s, uint64_t* mirror, Patches& p, SlotAddr addr) {
    for (int ci = m.key_ci0[key]; ci < m.key_ci0[key] + m.key_nci[key]; ci++) {
        const uint64_t was = addr(ci, s) | 1, nv = absent_of(m.ci_j[ci]);
        if (mirror[ci] == was) mirror[ci] = nv;
        if (!p.push((uint64_t)ci, was, nv)) return false;
    }
    return true;
}

struct GateWork {
    int layer = -1, nm = 0, evicted = 0;
    std::vector<int> mk;                   // the key of each miss
    std::vector<int> need;                 // missed keys still without a slot
    std::vector<std::pair<int, int>> rd;   // (key, slot) to read
};

// false: patch overflow (the caller aborts: never happens with the budget kept below)
template <class SlotAddr>
bool gate_begin(RamTier& t, const ColdMap& m, unsigned stamp, int layer, const int* miss_ci, int nm, uint64_t* mirror, Patches& p,
                SlotAddr addr, GateWork& w) {
    w = GateWork();
    w.layer = layer;
    w.nm = nm;
    w.mk.assign(nm, -1);
    for (int e = 0; e < m.ne1; e++) {
        const int s = t.slot_of(layer * m.ne1 + e);
        if (s >= 0) t.protect(s, stamp);
    }
    // a pending shrink: the retiring slots' experts leave (each eviction of a miss's victim needs <= ngrp patches, each read
    // ngrp: that much stays free)
    for (int s : t.evictable_retiring(stamp)) {
        if (p.n + m.ngrp + 2 * m.ngrp * (nm + 1) > p.cap) break;
        const int key = t.evict(s);
        if (!evict_key(m, key, s, mirror, p, addr)) return false;
        w.evicted++;
    }
    for (int i = 0; i < nm; i++) {
        const int key = m.ci_key[miss_ci[i]];
        w.mk[i] = key;
        if (t.slot_of(key) < 0 && std::find(w.need.begin(), w.need.end(), key) == w.need.end()) w.need.push_back(key);
    }
    return true;
}

// slots for w.need (in order); what finds none stays in w.need. false: patch overflow
template <class SlotAddr>
bool gate_place(RamTier& t, const ColdMap& m, unsigned stamp, uint64_t* mirror, Patches& p, SlotAddr addr, GateWork& w) {
    size_t i = 0;
    for (; i < w.need.size(); i++) {
        const int key = w.need[i];
        int ev = -1;
        const int s = t.take(stamp, &ev);
        if (s < 0) break;
        if (ev >= 0) {
            if (!evict_key(m, ev, s, mirror, p, addr)) return false;
            w.evicted++;
        }
        t.load(s, key);
        t.protect(s, stamp);
        w.rd.push_back({key, s});
    }
    w.need.erase(w.need.begin(), w.need.begin() + i);
    return true;
}

// after the reads (ok[i] for w.rd[i]): answers (device addresses, miss order) and the patches; poison(ci): the answer for a miss
// whose expert is not in RAM (a failed read, no slot). Returns whether retiring slots still hold experts (keep asking)
template <class SlotAddr, class Poison>
bool gate_end(RamTier& t, const ColdMap& m, const GateWork& w, const std::vector<char>& ok, bool mru, const int* miss_ci,
              uint64_t* mirror, Patches& p, SlotAddr addr, Poison poison, unsigned long long* answer, std::vector<int>* failed) {
    for (size_t r = 0; r < w.rd.size(); r++) {
        const int key = w.rd[r].first, s = w.rd[r].second;
        if (!ok[r]) {
            t.unload(s);
            if (failed) failed->push_back(key);
            continue;
        }
        t.loaded(s, mru);
        for (int ci = m.key_ci0[key]; ci < m.key_ci0[key] + m.key_nci[key]; ci++) {
            const uint64_t nv = addr(ci, s) | 1;
            if (is_absent(mirror[ci])) mirror[ci] = nv;
            p.push((uint64_t)ci, absent_of(m.ci_j[ci]), nv);  // (a dropped absent -> RAM patch only costs a later round trip)
        }
    }
    for (int i = 0; i < w.nm; i++) {
        const int ci = miss_ci[i], s = t.slot_of(w.mk[i]);
        if (s < 0 || t.state(s) != RamTier::kRes) {
            answer[i] = poison(ci);
            continue;
        }
        answer[i] = addr(ci, s);
        if (is_absent(mirror[ci])) {  // (its expert was in RAM already: the table catches up)
            mirror[ci] = addr(ci, s) | 1;
            p.push((uint64_t)ci, absent_of(m.ci_j[ci]), addr(ci, s) | 1);
        }
    }
    if (!t.retiring_slots()) return false;  // ([disk-tier-r45fix] review M4: no slot scan in the gate without a shrink)
    for (int s = 0; s < t.slots(); s++)
        if (t.retiring(s) && t.state(s) != RamTier::kFree) return true;
    return false;
}

// no step in flight (the engine made sure): every retiring resident that is not pinned leaves; patches as at a gate. Returns
// how many left; false in *ok: patch overflow
template <class SlotAddr>
int idle_evict(RamTier& t, const ColdMap& m, unsigned stamp, uint64_t* mirror, Patches& p, SlotAddr addr, bool* ok) {
    int n = 0;
    *ok = true;
    for (int s : t.evictable_retiring(stamp)) {
        if (p.n + m.ngrp > p.cap) break;
        const int key = t.evict(s);
        if (!evict_key(m, key, s, mirror, p, addr)) { *ok = false; break; }
        n++;
    }
    return n;
}

}  // namespace qe_disktier
