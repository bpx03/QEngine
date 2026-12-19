#pragma once
// [q4-ondemand] pure host rules of the on-demand KV / expert-cache memory (FLASH_EC_REFILL
// 3.7): admission-time placement (capi_kv.inc admit_place) and the bulk refill's pick (tier_cache.cuh ec_refill). No CUDA,
// no engine state: tests/kv_place_unit.cpp.
#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

namespace kvplace {

// the pool top (periods) once a region of `need` periods takes the lowest gap among `used` ([base, end) of the other
// regions) or, without a gap, after packing them down; np = the pool's periods
inline int place_top(std::vector<std::pair<int, int>> used, int need, int np) {
    int caps = 0, top = 0;
    for (auto& [a, b] : used) { caps += b - a; top = std::max(top, b); }
    std::sort(used.begin(), used.end());
    int at = 0;
    for (auto& [a, b] : used) {
        if (a - at >= need) return std::max(top, at + need);
        at = std::max(at, b);
    }
    if (np - at >= need) return std::max(top, at + need);
    return std::min(np, caps + need);
}

// is a rise of the pool top worth asking the workers whether it makes the expert cache short? Only from 1/16 of the pool
// (the idle reclaim's "the idle regions are what keeps it short" threshold): the probe is a round trip through every
// worker thread, which waits for a running decode step; a short chat's one-period rise skipped it (ramp_1c: the 2nd
// user's first token +5.5 ms with the probe on every arrival)
inline bool admit_probe(int top_now, int top_new, int np) {
    return top_new > top_now && (long long)(top_new - top_now) * 16 >= np;
}

// may the least recently used idle conversation leave VRAM for a new region? Only when the new region raises the pool top
// (top_new > top_now) far enough to make the expert cache short while it is not short now, when its leaving lowers the
// top the new region ends at (top_without < top_new), and when its archive copy is whole or the write it still needs
// (per card) fits the request's bound. Without a whole copy it must also fit the archive without pushing anything else out
// (fits: slotp::copy_fits), and a parked reply never leaves on a write (it leaves only with its copy, as reclaim_idle;
// review M1). The candidate is the least recently used idle one only: a newer one never leaves before an older (LRU for
// every conversation; review L5)
inline bool admit_evict(int top_now, int top_new, int top_without, bool short_now, bool short_new, bool whole,
                        long long need_card, long long cap, bool fits, bool parked) {
    if (top_new <= top_now || short_now || !short_new) return false;
    if (top_without >= top_new) return false;
    if (whole) return true;
    return !parked && fits && need_card <= cap;
}

// may the bulk refill copy now? Only while no decode launch ran in the last quiet_ms: its host-to-device copies share the
// host link with a running decode's host reads and with an arriving user's short prefill (ramp_1c after a 254K prompt:
// the idle reclaim revived thousands of slots under a decoding user; the refill then cost the next user's first token
// +17.5 ms and the decoding user's longest gap +6 ms). A long prompt alone (no decode beside it) and idle time still
// refill; under decode the revived slots fill through the admissions, as before
inline bool refill_quiet(double now_ms, double last_decode_ms, double quiet_ms) {
    return last_decode_ms < 0 || now_ms - last_decode_ms >= quiet_ms;
}

// the bulk refill's candidates: the k eligible groups with the highest score (decayed count), best first; ties by index
inline std::vector<int> refill_pick(const std::vector<double>& score, const std::vector<char>& eligible, size_t k) {
    std::vector<int> c;
    for (int i = 0; i < (int)score.size(); i++)
        if (i < (int)eligible.size() && eligible[i]) c.push_back(i);
    k = std::min(k, c.size());
    std::partial_sort(c.begin(), c.begin() + k, c.end(), [&](int a, int b) { return score[a] > score[b] || (score[a] == score[b] && a < b); });
    c.resize(k);
    return c;
}

}  // namespace kvplace
