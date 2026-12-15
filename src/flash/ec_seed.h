// [qfn2-ecdecay-p2p] expert-cache prior seeds (pure helpers, CPU-testable: tests/ec_seed_unit.cpp).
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

}  // namespace ec_seed
