#pragma once
#include <algorithm>

namespace ycond {

inline int ceiling(int raw, int maxm) { return raw < 0 ? maxm : std::min(raw, maxm); }

struct Plan {
    bool hcs;
    bool mid;
    bool flush;
};

inline Plan plan(int m, int hc_dec_max, bool uq, bool split_ok, bool fuse, bool r2) {
    const bool hcs = split_ok && uq && m <= hc_dec_max;
    const bool mid = uq && m > hc_dec_max;
    const bool flush = !hcs && (m > hc_dec_max || !fuse || !r2);
    return Plan{hcs, mid, flush};
}

}
