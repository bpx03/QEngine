#pragma once
// [disk-tier-r45fix] one layer's expert-group map (Worker::load_groups), CUDA-free so tests/disk_tier_ram_unit.cpp can check it
// (disk_tier_r45_review: the cold-list fix had no test). Group k = e * ngrp + g of experts 0..ne (ne = the shared expert):
//   gm[k]: -1 not on this card; [0, nl) a resident (VRAM) slot; [nl, nl + nh) a host-backed (cold) group's index + nl;
//          an INT8 shared expert's local groups get the marker 0 (no INT4 slot; the job builders take its record);
//   cexp: the expert of each cold group (cold order); cgk: the group ids of the cold groups, in cold order ([disk-tier-r3]:
//          the disk tier's cold list). [disk-tier-r5] fix: with no resident routed group (nl = 0) the INT8 shared expert's
//          marker 0 is >= nl, so it must be left out by its id, not by the marker (it was put into cgk: a null-tensor gather).
#include <vector>

namespace qe_cold {

struct Lists {
    std::vector<int> gm, cexp, cgk;
    int nl = 0, nh = 0;
};

// mine(k): group k lives on this card; cold(k): it is host-backed; sh8: the shared expert is an INT8 record
template <class Mine, class Cold>
inline Lists build(int ne, int ngrp, bool sh8, Mine mine, Cold cold) {
    Lists o;
    const int n = (ne + 1) * ngrp;
    auto shk = [&](int k) { return sh8 && k >= ne * ngrp; };
    o.gm.assign(n, -1);
    for (int k = 0; k < n; k++)
        if (mine(k) && shk(k)) o.gm[k] = 0;
        else if (mine(k) && !cold(k)) o.gm[k] = o.nl++;
    for (int k = 0; k < n; k++)
        if (mine(k) && cold(k) && !shk(k)) { o.gm[k] = o.nl + o.nh++; o.cexp.push_back(k / ngrp); }
    for (int k = 0; k < n; k++)
        if (o.gm[k] >= o.nl && !shk(k)) o.cgk.push_back(k);
    return o;
}

}  // namespace qe_cold
