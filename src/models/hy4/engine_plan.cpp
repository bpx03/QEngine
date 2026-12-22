#include "engine_plan.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace hy4 {

namespace {

constexpr int TP_DFLY_INTER = 9216;
constexpr int TP_DFLY_HC_INTER = 3072;
static_assert(DINTER % 128 == 0 && TP_DFLY_INTER % 128 == 0 && TP_DFLY_HC_INTER % 128 == 0 &&
                  INTER % GRP == 0 && V % 8 == 0,
              "Hy4 TP dimensions must align to kernel block granularities");

// Parse HY4_TP_GROUPS="g0,g1,..." for heterogeneous VRAM setups. Returns empty vector if unset.
std::vector<int> parse_tp_groups(int ngpu) {
    const char* env = getenv("HY4_TP_GROUPS");
    if (!env || !*env) return {};
    std::vector<int> g;
    std::istringstream is(env);
    std::string tok;
    while (std::getline(is, tok, ',')) {
        if (tok.empty()) continue;
        g.push_back(atoi(tok.c_str()));
    }
    DCHECK((int)g.size() == ngpu, "HY4_TP_GROUPS='%s' has %zu entries, expected ngpu=%d", env, g.size(), ngpu);
    int sum = 0;
    for (int i = 0; i < ngpu; i++) {
        DCHECK(g[i] >= 1, "HY4_TP_GROUPS[%d]=%d must be >= 1", i, g[i]);
        sum += g[i];
    }
    DCHECK(sum == NGRP, "HY4_TP_GROUPS='%s' sums to %d, must equal NGRP=%d", env, sum, NGRP);
    return g;
}

// Split `total` units proportionally to weights `w[0..n-1]`, guaranteeing >= 1 unit per rank if total >= n.
// When `rev` is true, distributes remainders toward lower ranks so SWA and DSA head remainders cancel out.
void split_weighted(int total, const std::vector<int>& w, int wsum, int* starts, int* counts, bool rev = false) {
    const int n = (int)w.size();
    std::vector<int> wr = w;
    if (rev) std::reverse(wr.begin(), wr.end());
    int c_tmp[HY4_MAX_GPUS];
    int cur = 0, wacc = 0;
    for (int i = 0; i < n; i++) {
        wacc += wr[i];
        int end = (i == n - 1) ? total : (int)((long long)total * wacc / wsum);
        if (total >= n) {
            const int rem_ranks = n - 1 - i;
            if (end <= cur) end = cur + 1;
            if (total - end < rem_ranks) end = total - rem_ranks;
        }
        c_tmp[i] = end - cur;
        cur = end;
    }
    DCHECK(cur == total, "split_weighted: sum %d != total %d", cur, total);
    cur = 0;
    for (int i = 0; i < n; i++) {
        const int cnt = rev ? c_tmp[n - 1 - i] : c_tmp[i];
        starts[i] = cur;
        counts[i] = cnt;
        cur += cnt;
    }
}

bool probe_and_enable_p2p(int ngpu, const int* devs) {
    if (ngpu <= 1) return false;
    if (const char* no = getenv("HY4_NOP2P"); no && atoi(no) != 0) return false;
    for (int i = 0; i < ngpu; i++) {
        for (int j = 0; j < ngpu; j++) {
            if (i == j) continue;
            int can = 0;
            DCK(cudaDeviceCanAccessPeer(&can, devs[i], devs[j]));
            if (!can) return false;
        }
    }
    std::vector<std::pair<int, int>> enabled;
    enabled.reserve((size_t)ngpu * (size_t)(ngpu - 1));
    for (int i = 0; i < ngpu; i++) {
        DCK(cudaSetDevice(devs[i]));
        for (int j = 0; j < ngpu; j++) {
            if (i == j) continue;
            cudaError_t e = cudaDeviceEnablePeerAccess(devs[j], 0);
            if (e == cudaErrorPeerAccessAlreadyEnabled) {
                (void)cudaGetLastError();
            } else if (e == cudaSuccess) {
                enabled.emplace_back(devs[i], devs[j]);
            } else {
                (void)cudaGetLastError();
                fprintf(stderr,
                        "hy4-tp: P2P enable failed on dev %d -> dev %d (%s); "
                        "rolling back partial peer mappings and using host-RAM collectives\n",
                        devs[i], devs[j], cudaGetErrorString(e));
                for (const auto& pr : enabled) {
                    if (cudaSetDevice(pr.first) == cudaSuccess) {
                        (void)cudaDeviceDisablePeerAccess(pr.second);
                    }
                    (void)cudaGetLastError();
                }
                (void)cudaSetDevice(devs[0]);
                return false;
            }
        }
    }
    DCK(cudaSetDevice(devs[0]));
    return true;
}

}  // namespace

Hy4Plan build_tp_plan(int ngpu, const int* devs) {
    DCHECK(ngpu >= 1 && ngpu <= HY4_MAX_GPUS && ngpu <= NGRP,
           "hy4 TP: ngpu=%d outside supported range [1 .. %d]", ngpu, NGRP);

    Hy4Plan p{};
    p.ngpu = ngpu;
    const unsigned hc = std::thread::hardware_concurrency();
    p.hw_threads = hc > 0 ? (int)hc : 8;

    int dev_list[HY4_MAX_GPUS];
    for (int i = 0; i < ngpu; i++) dev_list[i] = devs ? devs[i] : i;
    p.p2p = probe_and_enable_p2p(ngpu, dev_list);

    std::vector<int> egroups = parse_tp_groups(ngpu);
    if (egroups.empty()) {
        egroups.resize(ngpu);
        for (int i = 0; i < ngpu; i++) egroups[i] = NGRP / ngpu + (i < (NGRP % ngpu) ? 1 : 0);
    }

    int dsa_s[HY4_MAX_GPUS], dsa_c[HY4_MAX_GPUS];
    int swa_s[HY4_MAX_GPUS], swa_c[HY4_MAX_GPUS];
    int d_s[HY4_MAX_GPUS], d_c[HY4_MAX_GPUS];
    int df_s[HY4_MAX_GPUS], df_c[HY4_MAX_GPUS];
    int dhc_s[HY4_MAX_GPUS], dhc_c[HY4_MAX_GPUS];
    int v_s[HY4_MAX_GPUS], v_c[HY4_MAX_GPUS];

    // Weight attention/dense/vocab splits proportionally; reverse SWA remainder so DSA+SWA VRAM balances across ranks
    split_weighted(NH, egroups, NGRP, dsa_s, dsa_c, false);
    split_weighted(SWA_NH, egroups, NGRP, swa_s, swa_c, true);
    split_weighted(DINTER / 128, egroups, NGRP, d_s, d_c, false);
    split_weighted(TP_DFLY_INTER / 128, egroups, NGRP, df_s, df_c, true);
    split_weighted(TP_DFLY_HC_INTER / 128, egroups, NGRP, dhc_s, dhc_c, false);
    split_weighted(V / 8, egroups, NGRP, v_s, v_c, false);

    int g_cur = 0;
    for (int i = 0; i < ngpu; i++) {
        Hy4RankPlan& rp = p.r[i];
        rp.rank = i;
        rp.dev = dev_list[i];

        rp.dsa_h0 = dsa_s[i];
        rp.dsa_nh = dsa_c[i];
        rp.dsa_h1 = rp.dsa_h0 + rp.dsa_nh;

        rp.swa_h0 = swa_s[i];
        rp.swa_nh = swa_c[i];
        rp.swa_h1 = rp.swa_h0 + rp.swa_nh;

        rp.e_g0 = g_cur;
        rp.e_ng = egroups[i];
        rp.e_inter = rp.e_ng * GRP;
        g_cur += rp.e_ng;

        rp.sl_gu_s = (size_t)2 * rp.e_inter * ELAT;
        rp.sl_dn_q = rp.sl_gu_s + (size_t)2 * rp.e_inter * (ELAT / 128) * 2;
        rp.sl_dn_s = rp.sl_dn_q + (size_t)ELAT * rp.e_inter;
        rp.sl_bytes = rp.sl_dn_s + (size_t)ELAT * (rp.e_inter / 128) * 2;
        DCHECK(rp.sl_bytes == (size_t)rp.e_ng * GRP_BYTES,
               "hy4 TP: rank %d slice bytes %zu != %zu", i, rp.sl_bytes, (size_t)rp.e_ng * GRP_BYTES);

        rp.sh_i0 = rp.e_g0 * GRP;
        rp.sh_inter = rp.e_inter;

        rp.d_i0 = d_s[i] * 128;
        rp.d_inter = d_c[i] * 128;

        rp.dfly_i0 = df_s[i] * 128;
        rp.dfly_inter = df_c[i] * 128;

        rp.dfly_hc_i0 = dhc_s[i] * 128;
        rp.dfly_hc_inter = dhc_c[i] * 128;

        rp.v0 = v_s[i] * 8;
        rp.vr = v_c[i] * 8;
        rp.v1 = rp.v0 + rp.vr;
    }
    DCHECK(g_cur == NGRP, "hy4 TP: expert group sum %d != %d", g_cur, NGRP);

    // Distribute the 12 DSA layer indexers evenly across ranks by DSA layer index (0..11)
    int dsa_idx = 0;
    for (int l = 0; l < NL; l++) {
        if (is_dsa(l)) {
            int own = dsa_idx % ngpu;
            p.idx_owner[l] = own;
            p.dsa_rank_count[own]++;
            dsa_idx++;
        } else {
            p.idx_owner[l] = -1;
        }
    }
    return p;
}

void print_tp_plan(const Hy4Plan& p) {
    fprintf(stderr, "hy4-tp: TP=%d (%s, hw_threads=%d)\n",
            p.ngpu, p.ngpu == 1 ? "single-GPU" : (p.p2p ? "P2P" : "no-P2P host-RAM collectives"),
            p.hw_threads);
    for (int i = 0; i < p.ngpu; i++) {
        const Hy4RankPlan& rp = p.r[i];
        fprintf(stderr,
                "  rank %d (dev %d): DSA %2d heads [%2d..%2d), SWA %2d heads [%2d..%2d), "
                "MoE %2d/12 grps (%4d cols, %.2f MB/exp), dense %4d, vocab %6d [%6d..%6d), idx %d layers\n",
                rp.rank, rp.dev, rp.dsa_nh, rp.dsa_h0, rp.dsa_h1, rp.swa_nh, rp.swa_h0, rp.swa_h1,
                rp.e_ng, rp.e_inter, (double)rp.sl_bytes / 1e6, rp.d_inter, rp.vr, rp.v0, rp.v1,
                p.dsa_rank_count[i]);
    }
    fflush(stderr);
}

}  // namespace hy4
