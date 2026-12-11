#pragma once
// [disk-tier-r4 / r5] reads that start before a gate asks for them:
//   - decode lookahead: layer l + 1's router on layer l's MoE input names its top-k experts per row; the absent ones are read
//     into free RAM-tier slots while the GPU still computes layer l (src: k_dt_hint, flash_disk.cuh);
//   - prefill ahead: a prefill gate of layer l queues every absent expert of layer l + 1 (a big batch uses nearly all of them),
//     in file order, into slots its own service freed.
// The queue holds (key, slot, layer) in order; hint reader threads pop and read. A gate that needs a queued key takes the op over
// (steal: the gate reads it with its own batch), one that is being read is waited for. A gate of layer L drops what is still
// queued for layers <= L (the GPU is past them: the reads would come too late). Per slot: 0 none, 1 queued, 2 reading.
// No locks, no CUDA: the engine holds the tier's mutex around every call; tests/disk_tier_ram_unit.cpp checks the rules.
// [disk-tier-r45fix] (review: unit-test gaps) the gate's use of the queue together with the tier (dt_serve) lives here too
// (ahead_*): misses whose read started ahead (used / waited for / taken over), failed reads taken over after the wait, drops
// past the gate, the lookahead's free-slot reserve and the prefill's next-layer queue, with their evictions and patches.
#include "disk_tier_gate.h"
#include "disk_tier_ram.h"

#include <algorithm>
#include <deque>
#include <vector>

namespace qe_disktier {

class HintQueue {
public:
    struct Op { int key, slot, layer, kind; };  // kind: 0 decode lookahead, 1 prefill ahead
    enum : char { kNone = 0, kQueued = 1, kReading = 2, kFailed = 3 };
    void set_slots(int n) { if ((int)st_.size() < n) st_.resize(n, kNone); }
    int state(int s) const { return s >= 0 && s < (int)st_.size() ? st_[s] : kNone; }
    // an op a reader may take (failed ones wait for a gate to take them over, or to be dropped)
    bool has_poppable() const {
        for (const Op& o : q_)
            if (st_[o.slot] == kQueued) return true;
        return false;
    }
    int queued() const { return (int)q_.size(); }
    int reading() const { return nread_; }
    void push(int key, int slot, int layer, int kind = 0) {
        set_slots(slot + 1);
        q_.push_back({key, slot, layer, kind});
        st_[slot] = kQueued;
    }
    // a reader thread takes the next queued op (false: none); the slot is reading until done()
    bool pop(Op* o) {
        for (auto it = q_.begin(); it != q_.end(); ++it)
            if (st_[it->slot] == kQueued) {
                *o = *it;
                q_.erase(it);
                st_[o->slot] = kReading;
                nread_++;
                return true;
            }
        return false;
    }
    // the read of o is over: ok -> no state (the caller made the slot resident); failed -> kept for the gate (kFailed)
    void done(const Op& o, bool ok) {
        if (state(o.slot) == kReading) nread_--;
        if (ok) {
            st_[o.slot] = kNone;
        } else {
            st_[o.slot] = kFailed;
            q_.push_front(o);
        }
    }
    // a gate takes the queued (or failed) op of slot s over (true; *o: it): the caller reads it
    bool steal(int s, Op* o = nullptr) {
        const int st = state(s);
        if (st != kQueued && st != kFailed) return false;
        for (auto it = q_.begin(); it != q_.end(); ++it)
            if (it->slot == s) {
                if (o) *o = *it;
                q_.erase(it);
                break;
            }
        st_[s] = kNone;
        return true;
    }
    // queued / failed ops of layers <= layer leave the queue (their slots: the caller frees them); returns them
    std::vector<Op> drop_upto(int layer) {
        std::vector<Op> out;
        for (auto it = q_.begin(); it != q_.end();) {
            if (it->layer <= layer) {
                out.push_back(*it);
                st_[it->slot] = kNone;
                it = q_.erase(it);
            } else {
                ++it;
            }
        }
        return out;
    }
    // everything queued leaves (stop)
    std::vector<Op> drop_all() { return drop_upto(0x7fffffff); }

private:
    std::deque<Op> q_;
    std::vector<char> st_;
    int nread_ = 0;
};

// per kind (0 decode lookahead, 1 prefill ahead): what the gates did with reads ahead
struct AheadCount {
    long long hit = 0, wait = 0, stolen = 0, drop = 0, nofree = 0, named = 0, queued = 0;
};

// a gate's misses whose read started ahead (after gate_begin, before gate_place): read already (used: ahead_of cleared, decode
// touches it), being read (its slot into *waits: the gate waits for it), queued or failed (taken over: into w.rd, the gate reads it)
inline void ahead_misses(RamTier& t, HintQueue& q, GateWork& w, std::vector<char>& ahead_of, int kind, AheadCount c[2],
                         std::vector<int>* waits) {
    std::vector<int> keys(w.mk);
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    for (int key : keys) {
        const int s = key >= 0 ? t.slot_of(key) : -1;
        if (s < 0) continue;
        const int ak = ahead_of[key] - 1;
        if (t.state(s) == RamTier::kRes) {
            if (ak >= 0) {
                c[ak].hit++;
                ahead_of[key] = 0;
                if (kind == 0) t.touch(s);  // (decode: used now)
            }
            continue;
        }
        const int hs = q.state(s);
        HintQueue::Op o{-1, -1, -1, 0};
        if ((hs == HintQueue::kQueued || hs == HintQueue::kFailed) && q.steal(s, &o)) {
            c[o.kind].stolen++;
            w.rd.push_back({key, s});
        } else if (hs == HintQueue::kReading) {
            waits->push_back(s);
        }
    }
}

// after the gate waited for the reads in waits: a failed one is taken over (into w.rd), a finished one counted as used
inline void ahead_after_wait(RamTier& t, HintQueue& q, GateWork& w, const std::vector<int>& waits, std::vector<char>& ahead_of,
                             int kind, AheadCount c[2]) {
    for (int s : waits) {
        const int key = t.key_of(s);
        HintQueue::Op o{-1, -1, -1, 0};
        if (q.state(s) == HintQueue::kFailed && q.steal(s, &o)) {
            c[o.kind].stolen++;
            w.rd.push_back({key, s});
        } else if (key >= 0 && t.state(s) == RamTier::kRes) {
            const int ak = ahead_of[key] - 1;
            if (ak >= 0) c[ak].wait++, ahead_of[key] = 0;
            if (kind == 0) t.touch(s);
        }
    }
}

// queued (or failed) reads for layers <= layer come too late: out of the queue, their slots free again
inline void ahead_drop(RamTier& t, HintQueue& q, int layer, AheadCount c[2]) {
    for (const HintQueue::Op& o : q.drop_upto(layer)) {
        t.unload(o.slot);
        c[o.kind].drop++;
    }
}

// the lookahead's free slots: LRU experts the gate may evict (not this stamp's, not pinned / retiring) until `reserve` are free or
// the patch budget is near. false: patch overflow
template <class SlotAddr>
bool ahead_reserve(RamTier& t, const ColdMap& m, unsigned stamp, uint64_t* mirror, Patches& p, SlotAddr addr, int reserve, int* evicted) {
    for (int fs = t.free_slots(); fs < reserve && p.n + 2 * m.ngrp <= p.cap; fs++) {
        int ev = -1;
        const int s = t.evict_lru(stamp, &ev);
        if (s < 0) break;
        if (!evict_key(m, ev, s, mirror, p, addr)) return false;
        (*evicted)++;
    }
    return true;
}

// a big prefill batch: layer `next`'s absent experts (not in RAM, a group absent in the mirror: groups in the VRAM cache need
// no read) queued in file order into free slots, LRU experts evicted for them (this stamp's stay). false: patch overflow
template <class SlotAddr>
bool ahead_queue_layer(RamTier& t, HintQueue& q, const ColdMap& m, unsigned stamp, uint64_t* mirror, Patches& p, SlotAddr addr, int next,
                       AheadCount& c, int* evicted, int* nq) {
    *nq = 0;
    for (int e = 0; e < m.ne1; e++) {
        const int key = next * m.ne1 + e;
        if (m.key_nci[key] == 0 || t.slot_of(key) >= 0) continue;
        bool absent = false;
        for (int ci = m.key_ci0[key]; ci < m.key_ci0[key] + m.key_nci[key]; ci++) absent |= is_absent(mirror[ci]);
        if (!absent) continue;
        c.named++;
        if (t.free_slots() == 0) {
            int ev = -1;
            const int s = p.n + 2 * m.ngrp <= p.cap ? t.evict_lru(stamp, &ev) : -1;
            if (s < 0) { c.nofree++; continue; }
            if (!evict_key(m, ev, s, mirror, p, addr)) return false;
            (*evicted)++;
        }
        const int s = t.take_free();
        if (s < 0) { c.nofree++; continue; }
        t.load(s, key);
        q.push(key, s, next, 1);
        (*nq)++;
    }
    c.queued += *nq;
    return true;
}

}  // namespace qe_disktier
