#pragma once
// Pure-host heterogeneous GPU expert-group balancing math for Qwen3.8-Flash-Next W8A16.
// No CUDA dependency so CPU unit tests (qfn_w8_topo_unit) validate symmetric, asymmetric-PCIe,
// mixed-VRAM, and 3-GPU desktop/headless rigs directly.
#include <algorithm>
#include <cmath>
#include <vector>

namespace flash {

struct BalanceResult {
    std::vector<double> weights;
    bool applied = false;
    bool pcie_asym = false;
    bool vram_asym = false;
    double pcie_ratio = 1.0;
    double vram_ratio = 1.0;
};

// Computes normalized per-GPU expert-group weights (sum == ng) balancing both:
//   1. Asymmetric concurrent H2D PCIe bandwidths (Zipf-damped alpha, default 0.25) when experts spill to host RAM, and
//   2. Heterogeneous free VRAM capacities (e.g. mixed 48+24 GB, 24+16 GB, or a desktop card holding display VRAM).
// Exact no-op ({1.0, ...}) on symmetric rigs or equal-VRAM 100%-resident rigs.
inline BalanceResult qfn_compute_balanced_weights(const std::vector<double>& bw_conc,
                                                  const std::vector<double>& free_bytes,
                                                  double fixed_b, double grp_bytes, double n_tot,
                                                  double pcie_thresh = 1.20, double alpha = 0.25,
                                                  double vram_thresh = 1.15, double vram_min_diff_bytes = 1.5e9) {
    BalanceResult res;
    const int ng = (int)free_bytes.size();
    if (ng < 2 || grp_bytes <= 0.0 || n_tot <= 0.0) {
        res.weights.assign(std::max(1, ng), 1.0);
        return res;
    }
    res.weights.assign(ng, 1.0);

    bool bw_ok = ((int)bw_conc.size() == ng);
    double bmin = 1e30, bmax = 0.0;
    if (bw_ok) {
        for (double b : bw_conc) {
            if (b <= 0.0) { bw_ok = false; break; }
            bmin = std::min(bmin, b);
            bmax = std::max(bmax, b);
        }
    }
    res.pcie_ratio = (bw_ok && bmin > 0.0) ? (bmax / bmin) : 1.0;
    res.pcie_asym = bw_ok && (res.pcie_ratio >= std::max(1.05, pcie_thresh));

    std::vector<double> cap(ng, 0.0);
    double cmin = 1e30, cmax = 0.0, csum = 0.0;
    for (int r = 0; r < ng; r++) {
        cap[r] = std::max(0.0, (free_bytes[r] - fixed_b) / grp_bytes);
        cmin = std::min(cmin, cap[r]);
        cmax = std::max(cmax, cap[r]);
        csum += cap[r];
    }
    res.vram_ratio = (cmin > 0.0) ? (cmax / cmin) : (cmax > 0.0 ? 1e6 : 1.0);
    res.vram_asym = (csum > 0.0) && (res.vram_ratio >= std::max(1.05, vram_thresh)) &&
                    ((cmax - cmin) * grp_bytes >= vram_min_diff_bytes);

    if (!res.pcie_asym && !res.vram_asym) return res;

    const double u_tot = std::max(0.0, n_tot - csum);
    if (!res.vram_asym && u_tot < 0.05 * n_tot) return res;  // equal-VRAM all-resident: exact no-op

    const double avg = n_tot / ng;
    std::vector<double> w(ng, 1.0);
    double wsum = 0.0;
    const double lo_clamp = res.vram_asym ? 0.35 : 0.50;
    const double hi_clamp = res.vram_asym ? 2.25 : 1.50;

    if (u_tot < 0.05 * n_tot && res.vram_asym) {
        // Mixed-VRAM pool where all (or nearly all) experts fit across the combined VRAM:
        // assign expert groups strictly proportional to each card's available expert VRAM capacity.
        for (int r = 0; r < ng; r++) {
            const double gr = n_tot * (cap[r] / csum);
            w[r] = std::clamp(gr / avg, lo_clamp, hi_clamp);
            wsum += w[r];
        }
    } else {
        const double a = std::clamp(alpha, 0.1, 1.5);
        std::vector<double> bpow(ng, 1.0);
        double psum = 0.0;
        for (int r = 0; r < ng; r++) {
            bpow[r] = res.pcie_asym ? std::pow(bw_conc[r], a) : 1.0;
            psum += bpow[r];
        }
        for (int r = 0; r < ng; r++) {
            const double gr = cap[r] + u_tot * (bpow[r] / psum);
            w[r] = std::clamp(gr / avg, lo_clamp, hi_clamp);
            wsum += w[r];
        }
    }
    if (wsum > 0.0) {
        for (double& x : w) x = x * ng / wsum;
    }
    res.weights = std::move(w);
    res.applied = true;
    return res;
}

}  // namespace flash
