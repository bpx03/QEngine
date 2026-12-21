// Host RAM that the cards' cold routed experts pin (load.cuh, experts in host memory). The cards load at once (par(NG, load_card)), so the
// headroom is read once before they start and every card's pins count against it (review of a87960862, M2: a check per card let the three
// cards together pin up to three times what any one check allowed)
#pragma once
#include <mutex>

namespace m5 {
struct PinPlan {
    double room = 0;     // host RAM headroom before the cards load (bytes, qe_hostmem::headroom)
    double taken = 0;    // bytes the cards were allowed to pin so far
    std::mutex mu;
    // true: `bytes` more may be pinned beside what the other cards took, and `guard` bytes stay free
    bool take(double bytes, double guard) {
        std::lock_guard<std::mutex> l(mu);
        if (room <= taken + bytes + guard) return false;
        taken += bytes;
        return true;
    }
};
}  // namespace m5
