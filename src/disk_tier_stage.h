#pragma once
// [disk-tier-r45fix] the staging ring's request in disk mode (flash_disk.cuh dt_stage_serve / dt_stage_poll, [disk-tier-r5]),
// CUDA-free so tests/disk_tier_ram_unit.cpp can drive it (disk_tier_r45_review: the state machine had no test). One request per
// staged layer, served by the service thread without blocking it:
//   begin:  the layer; state 1 (its prediction may still be coming);
//   choose: the experts to stage: the layer's planned ring positions, cut to the predicted experts (pred[e]), file order;
//   start:  each one pinned: in RAM already, or a read ahead of it queued / running / failed (a queued one becomes this
//           request's), else a slot from slot_of_new (free, or an unpublished LRU expert) and a read queued for the reader
//           threads. No slot: the expert is NOT staged (review M1: its positions are answered 0, the table entry goes absent and
//           the gate reads it if a row uses it; the old code answered the poison group, which failed requests with no disk error);
//   poll:   false while a read is queued or running; a failed read is queued again up to kTries times per op (review L9: the
//           count was per request), then its slot is freed and the key reported failed (its positions get the poison group:
//           a real read failure fails the requests that use it, as at a gate);
//   answer: per planned position: 0 not staged, the group's address in its slot, or the poison group (read failed).
// The engine holds the tier's mutex around every call.
#include "disk_tier_gate.h"
#include "disk_tier_hint.h"
#include "disk_tier_ram.h"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace qe_disktier {

class StageReq {
public:
    static constexpr int kTries = 4;  // reads of one op after its first failure
    int state = 0;                    // 0 none, 1 waiting for the prediction, 2 reads running
    int layer = -1;
    std::vector<int> keys;            // staged experts (sorted); a key whose read failed stays (poison answer)
    std::vector<int> slots;           // pinned slots (their pins go after the ring copy ran)
    std::vector<int> tries;           // per slot: re-queued reads after failures

    void begin(int li) {
        state = 1;
        layer = li;
        keys.clear();
        slots.clear();
        tries.clear();
    }
    // plan: the layer's planned cold positions j; pred[e] (size ne1): expert e predicted. *skipped: positions not predicted
    void choose(const ColdMap& m, int coff, const std::vector<int>& plan, const std::vector<char>& pred, long long* skipped) {
        for (int j : plan) {
            const int key = m.ci_key[coff + j];
            if (key < 0) continue;
            const int e = key % m.ne1;
            if (!pred[e]) {
                (*skipped)++;
                continue;
            }
            keys.push_back(key);
        }
        std::sort(keys.begin(), keys.end());  // (file order)
        keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    }
    // returns the reads queued; *nostage: experts left unstaged for want of a slot
    template <class SlotFn>
    int start(RamTier& t, HintQueue& q, SlotFn slot_of_new, long long* nostage) {
        int nq = 0;
        std::vector<int> kept;
        kept.reserve(keys.size());
        for (int key : keys) {
            int s = t.slot_of(key);
            if (s >= 0 && t.state(s) == RamTier::kRes) {
                pin(t, s);
                kept.push_back(key);
                continue;
            }
            if (s >= 0) {  // (a read of it is queued / running / failed: pinned; a queued one becomes this request's, so no gate drops it)
                HintQueue::Op o{-1, -1, -1, 0};
                if (q.state(s) == HintQueue::kQueued && q.steal(s, &o)) q.push(key, s, layer, 1), nq++;
                pin(t, s);
                kept.push_back(key);
                continue;
            }
            s = slot_of_new();
            if (s < 0) {
                (*nostage)++;
                continue;
            }
            t.load(s, key);
            pin(t, s);
            q.push(key, s, layer, 1);
            kept.push_back(key);
            nq++;
        }
        keys.swap(kept);
        state = 2;
        return nq;
    }
    // true: every read is over (failed keys in *failed, their slots freed and unpinned). *requeued: a failed read was queued again
    bool poll(RamTier& t, HintQueue& q, std::vector<int>* failed, bool* requeued) {
        *requeued = false;
        for (size_t i = 0; i < slots.size(); i++) {
            const int hs = q.state(slots[i]);
            if (hs == HintQueue::kQueued || hs == HintQueue::kReading) return false;
        }
        for (size_t i = 0; i < slots.size(); i++) {
            const int s = slots[i];
            if (q.state(s) != HintQueue::kFailed) continue;
            HintQueue::Op o{-1, -1, -1, 0};
            q.steal(s, &o);
            if (tries[i]++ < kTries) {
                q.push(o.key, s, layer, 1);
                *requeued = true;
                continue;
            }
            t.unpin(s);
            t.unload(s);
            failed->push_back(o.key);
            slots.erase(slots.begin() + (long)i);
            tries.erase(tries.begin() + (long)i);
            i--;
        }
        return !*requeued;
    }
    // the answers for the planned positions (j << 48 | address; 0 address: not staged); returns how many
    template <class Addr, class Poison>
    int answer(const RamTier& t, const ColdMap& m, int coff, const std::vector<int>& plan, Addr addr, Poison poison,
               unsigned long long* out) const {
        int n = 0;
        for (int j : plan) {
            const int ci = coff + j, key = m.ci_key[ci];
            uint64_t a = 0;
            if (key >= 0 && std::binary_search(keys.begin(), keys.end(), key)) {
                const int s = t.slot_of(key);
                a = s >= 0 && t.state(s) == RamTier::kRes ? addr(ci, s) : poison(ci);
            }
            out[n++] = ((unsigned long long)j << 48) | (a & 0xFFFFFFFFFFFFull);
        }
        return n;
    }
    void done() { state = 0; }

private:
    void pin(RamTier& t, int s) {
        t.pin(s);
        slots.push_back(s);
        tries.push_back(0);
    }
};

}  // namespace qe_disktier
