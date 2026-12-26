// [qfn2-ecdecay-p2p] expert-cache prior seeds and the [q4-ec-adapt] policy trigger (pure helpers, CPU-testable:
// tests/ec_seed_unit.cpp).
// ec_init seeds a cold group's log score with the steady-state count of a group routed with probability p per token,
// ~3 tokens per launch, under the per-launch decay d: log(3 p / (1 - d)). The host-backed rule switches the decay at the
// first tick (after every rank's expert budget): the seeds must then read as if ec_init had used the new decay, i.e. be
// shifted by log((1 - d0) / (1 - d1)) (without it the 0.999 seeds stayed 10x too hot: 2-card c4 45.2 vs 43.5 ms/step).
#pragma once

#include <cmath>
#include <vector>

namespace ec_seed {

inline double seed(double p, double decay) { return std::log(3.0 * p / (1.0 - decay)); }

inline double shift(double d0, double d1) { return std::log((1.0 - d0) / (1.0 - d1)); }

// live seeds (> -1e299; empty entries stay -1e300) moved from decay d0 to d1
inline void rescale(std::vector<double>& ls, double d0, double d1) {
    const double sh = shift(d0, d1);
    for (double& v : ls)
        if (v > -1e299) v += sh;
}

// [q4-ec-adapt] mid-run decay switch at decode clock `now` (log decays l0 -> l1). A score is stored as
// log(count) - t * log(d), so its count at `now` is exp(ls + now * log(d)). After the move the count at `now` is the old
// one times (1 - d0) / (1 - d1) (the same rate estimate, read as a steady state of the new decay, as rescale does for
// seeds), and it decays by d1 from then on.
inline void rescale_at(std::vector<double>& ls, double l0, double l1, long long now) {
    const double sh = std::log(-std::expm1(l0) / -std::expm1(l1)) + (double)now * (l0 - l1);
    for (double& v : ls)
        if (v > -1e299) v += sh;
}

// [q4-ec-adapt] FLASH_EC_ADAPT: an expert-cache policy (log decay per decode launch, admissions per single-sequence /
// batched launch) and the trigger that switches a miss-bound card to the small-card constants ([small-vram-ec]) and back.
struct AdaptPolicy {
    double logd = 0;
    int c = 0, cb = 0;
};
struct Adapt {
    // trigger: moving means (weight kAlpha per decode launch, ~8 launches) of the host-read misses and of the cold-group
    // reads per launch; their ratio is the miss rate, so the batch width alone does not trip it. On at a rate >= kOnRate
    // with >= kOnMin misses per launch, off below kOffRate; no switch within kDwell launches of the start or of the last
    // switch. 24 GB card, 1-card server, RULER (decode miss rate): 128K 34-42 % with the old policy, about half with the
    // new one; 32K 4-11 %; short context ~0. Low thresholds: the policy only acts on misses (admissions are missed
    // groups), so it costs nothing where there are few, and filling the cache during 32K turns helps the next long one
    // (a 20 % / 8 % trigger with dwell 8 gave +2.3 % at 128K, switching on only inside the first 128K turn)
    static constexpr double kAlpha = 1.0 / 8.0, kOnRate = 0.06, kOffRate = 0.02, kOnMin = 16.0;
    static constexpr int kDwell = 4;
    static constexpr double kDecay = 0.99;
    static constexpr int kCopies = 64, kCopiesB = 128;
    double m = 0, t = 0;          // moving means: misses, cold-group reads
    bool fast = false;            // the small-card constants in force
    long long launches = 0, fast_launches = 0, flips = 0, last = 0;  // (last: launch count at the last switch)
    AdaptPolicy base;             // the policy in force before the switch on
    // one decode launch; true when `fast` flipped
    bool note(long long misses, long long reads) {
        m += kAlpha * ((double)misses - m);
        t += kAlpha * ((double)reads - t);
        launches++;
        fast_launches += fast;
        if (launches - last < kDwell) return false;
        const double rate = t > 0 ? m / t : 0.0;
        const bool want = fast ? rate >= kOffRate : (rate >= kOnRate && m >= kOnMin);
        if (want == fast) return false;
        fast = want;
        flips++;
        last = launches;
        return true;
    }
    // the policy after a flip, from the one in force `cur`: on saves `cur` and takes the small-card constants (never
    // fewer admissions than `cur`); off gives back the saved policy. Optional max_c / max_cb cap scales the single/batch
    // copy budget for wider group formats (e.g., W8A16 1 MB/group on non-P2P host links).
    AdaptPolicy next(const AdaptPolicy& cur, int max_c = kCopies, int max_cb = kCopiesB) {
        if (!fast) return base;
        base = cur;
        AdaptPolicy p;
        p.logd = std::log(kDecay);
        p.c = cur.c > max_c ? cur.c : max_c;
        p.cb = cur.cb > max_cb ? cur.cb : max_cb;
        return p;
    }
};

}  // namespace ec_seed
