#pragma once
// Dynamic multi-NUMA topology discovery, worker pinning plan, and expert-arena page mapping
// for the DSV4 CPU expert lane (opt-in via DSV4_NUMA_SHARD=1; no libnuma dependency).
#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <functional>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#ifdef __linux__
#include <sched.h>
#endif

namespace dsv4 {

constexpr int MAX_NUMA_NODES = 16;

// Parse a Linux cpulist / nodelist string such as "0-3,8,10-12" into sorted unique non-negative IDs.
inline std::vector<int> parse_cpulist(const char* s) {
    std::vector<int> out;
    if (!s) return out;
    const char* p = s;
    while (*p) {
        while (*p && (std::isspace((unsigned char)*p) || *p == ',')) p++;
        if (!*p) break;
        if (!std::isdigit((unsigned char)*p)) break;
        char* end = nullptr;
        const long a = std::strtol(p, &end, 10);
        if (end == p || a < 0) break;
        p = end;
        long b = a;
        if (*p == '-') {
            p++;
            if (!std::isdigit((unsigned char)*p)) break;
            b = std::strtol(p, &end, 10);
            if (end == p || b < a) break;
            p = end;
        }
        // Guard against malformed huge ranges.
        if (b - a > 65536) break;
        for (long v = a; v <= b; v++) out.push_back((int)v);
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

struct NumaNodeCpus {
    int node_id = 0;
    std::vector<int> phys;               // primary allowed CPU of each physical core
    std::vector<int> smt;                // remaining allowed SMT siblings across the node
    std::vector<std::vector<int>> sibs;  // parallel to phys: allowed SMT siblings of phys[i]
};

struct NumaTopology {
    std::vector<NumaNodeCpus> nodes;
};

// Build topology from sysfs-like strings, intersected with allowed_cpus (taskset / cpuset safe).
// Keeps online NUMA nodes that have at least 2 primary physical cores, up to MAX_NUMA_NODES.
inline NumaTopology build_numa_topology(const std::string& online_nodes_str,
                                        const std::function<std::string(int)>& node_cpulist_fn,
                                        const std::function<std::string(int)>& cpu_siblings_fn,
                                        const std::vector<int>& allowed_cpus) {
    NumaTopology topo;
    std::set<int> allowed(allowed_cpus.begin(), allowed_cpus.end());
    const bool filter_allowed = !allowed.empty();
    const std::vector<int> nids = parse_cpulist(online_nodes_str.c_str());
    for (int nid : nids) {
        if ((int)topo.nodes.size() >= MAX_NUMA_NODES) break;
        const std::vector<int> raw = parse_cpulist(node_cpulist_fn(nid).c_str());
        std::vector<int> node_cpus;
        for (int c : raw)
            if (!filter_allowed || allowed.count(c)) node_cpus.push_back(c);
        if (node_cpus.size() < 2) continue;
        std::set<int> seen_core;
        std::set<int> node_set(node_cpus.begin(), node_cpus.end());
        NumaNodeCpus nc;
        nc.node_id = nid;
        for (int c : node_cpus) {
            std::vector<int> sib_all = parse_cpulist(cpu_siblings_fn(c).c_str());
            std::vector<int> sib_ok;
            for (int s : sib_all)
                if (node_set.count(s)) sib_ok.push_back(s);
            if (sib_ok.empty()) sib_ok.push_back(c);
            const int primary = sib_ok.front();
            if (seen_core.count(primary)) continue;
            seen_core.insert(primary);
            nc.phys.push_back(primary);
            std::vector<int> extra;
            for (int s : sib_ok) {
                if (s != primary) {
                    extra.push_back(s);
                    nc.smt.push_back(s);
                }
            }
            nc.sibs.push_back(std::move(extra));
        }
        if (nc.phys.size() >= 2) topo.nodes.push_back(std::move(nc));
    }
    return topo;
}

#ifdef __linux__
inline std::string numa_read_file_line(const std::string& path) {
    std::ifstream ifs(path);
    std::string line;
    if (ifs) std::getline(ifs, line);
    return line;
}

inline std::vector<int> capture_allowed_cpus() {
    std::vector<int> out;
    cpu_set_t cs;
    CPU_ZERO(&cs);
    if (sched_getaffinity(0, sizeof(cs), &cs) != 0) return out;
    for (int c = 0; c < CPU_SETSIZE; c++)
        if (CPU_ISSET(c, &cs)) out.push_back(c);
    return out;
}

inline NumaTopology read_host_numa_topology(const std::vector<int>& allowed_cpus) {
    const std::string online = numa_read_file_line("/sys/devices/system/node/online");
    return build_numa_topology(
        online,
        [](int nid) { return numa_read_file_line("/sys/devices/system/node/node" + std::to_string(nid) + "/cpulist"); },
        [](int cpu) {
            return numa_read_file_line("/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                                       "/topology/thread_siblings_list");
        },
        allowed_cpus);
}
#endif

struct NumaLanePlan {
    bool active = false;
    int nt = 0;
    int n_nodes = 0;
    int enq_cpu = -1;
    int node_id[MAX_NUMA_NODES] = {};
    int node_w0[MAX_NUMA_NODES] = {};
    int node_w1[MAX_NUMA_NODES] = {};
    std::vector<int> worker_cpu;
    std::vector<int> srv_cpus;
    std::vector<int> pf_helper_cpus;   // dedicated CPUs for GPU prefill helpers (disjoint from worker/enq/srv/pf_smt)
    std::vector<int> node_touch_cpus[MAX_NUMA_NODES];
    std::vector<int> pf_smt_cpus;      // node-local SMT siblings of workers 1..nt-1 (collision-free)

    int worker_node_slot(int id) const {
        for (int u = 0; u < n_nodes; u++)
            if (id >= node_w0[u] && id < node_w1[u]) return u;
        return 0;
    }
};

// Thread-safe plan cache backed by std::deque so references remain valid across insertions.
struct NumaPlanCache {
    std::mutex mu;
    std::deque<NumaLanePlan> entries;

    template <class MakeFn>
    const NumaLanePlan& get(int nt, MakeFn&& make_fn) {
        std::lock_guard<std::mutex> lk(mu);
        for (const auto& p : entries)
            if (p.nt == nt) return p;
        NumaLanePlan p = make_fn(nt);
        p.nt = nt;   // preserve cache key even for inactive/failed plans
        entries.push_back(std::move(p));
        return entries.back();
    }
};

// Build a balanced, collision-free CPU assignment across K >= 2 NUMA nodes.
inline NumaLanePlan make_numa_lane_plan(const NumaTopology& topo, int nt, int first_cpu = 0) {
    NumaLanePlan P;
    P.nt = nt;   // always preserve requested thread count as cache key even when inactive
    const int K = (int)topo.nodes.size();
    if (first_cpu != 0 || K < 2 || nt < 2 * K) return P;

    std::vector<std::vector<int>> avail_phys(K), avail_smt(K);
    size_t total_phys = 0, total_all = 0;
    for (int u = 0; u < K; u++) {
        avail_phys[u] = topo.nodes[u].phys;
        avail_smt[u] = topo.nodes[u].smt;
        total_phys += avail_phys[u].size();
        total_all += avail_phys[u].size() + avail_smt[u].size();
    }
    if ((size_t)nt > total_all) return P;

    std::set<int> reserved;
    auto erase_val = [](std::vector<int>& v, int val) {
        v.erase(std::remove(v.begin(), v.end(), val), v.end());
    };

    // Reserve node 0's first physical core (+ its SMT siblings) for the caller/server thread when spare cores exist.
    if (total_phys >= (size_t)nt + 1 && !avail_phys[0].empty()) {
        const int s0 = avail_phys[0].front();
        P.srv_cpus.push_back(s0);
        reserved.insert(s0);
        avail_phys[0].erase(avail_phys[0].begin());
        if (!topo.nodes[0].sibs.empty()) {
            for (int sib : topo.nodes[0].sibs[0]) {
                P.srv_cpus.push_back(sib);
                reserved.insert(sib);
                erase_val(avail_smt[0], sib);
            }
        }
        total_phys--;
    }

    // Reserve a dedicated physical core for enq_th when at least one spare physical core remains.
    // Pick the node with the most remaining physical cores (tie-breaking to the last node) to keep symmetry.
    if (total_phys >= (size_t)nt + 1) {
        int best_u = -1;
        for (int u = 0; u < K; u++) {
            if (!avail_phys[u].empty() && (best_u < 0 || avail_phys[u].size() >= avail_phys[best_u].size()))
                best_u = u;
        }
        if (best_u >= 0) {
            const int ec = avail_phys[best_u].back();
            avail_phys[best_u].pop_back();
            P.enq_cpu = ec;
            reserved.insert(ec);
            // Also keep its SMT siblings off the worker pool when we only need physical cores.
            for (size_t i = 0; i < topo.nodes[best_u].phys.size(); i++) {
                if (topo.nodes[best_u].phys[i] == ec && i < topo.nodes[best_u].sibs.size()) {
                    for (int sib : topo.nodes[best_u].sibs[i]) {
                        reserved.insert(sib);
                        erase_val(avail_smt[best_u], sib);
                    }
                    break;
                }
            }
            total_phys--;
        }
    }

    // Build per-node ordered pools: physical cores first, then remaining SMT siblings.
    std::vector<std::vector<int>> pool(K);
    size_t pool_sum = 0;
    for (int u = 0; u < K; u++) {
        pool[u] = avail_phys[u];
        for (int s : avail_smt[u]) pool[u].push_back(s);
        pool_sum += pool[u].size();
    }
    if ((size_t)nt > pool_sum) return P;

    // Distribute nt workers proportionally to node capacity (symmetric nodes receive equal counts).
    std::vector<int> cnt(K, 0);
    int assigned = 0;
    for (int u = 0; u < K; u++) {
        cnt[u] = (int)((long long)nt * (long long)pool[u].size() / (long long)pool_sum);
        if (cnt[u] < 1) cnt[u] = 1;
        if (cnt[u] > (int)pool[u].size()) cnt[u] = (int)pool[u].size();
        assigned += cnt[u];
    }
    while (assigned < nt) {
        int best_u = -1;
        double best_gap = -1e9;
        for (int u = 0; u < K; u++) {
            if (cnt[u] >= (int)pool[u].size()) continue;
            const double target = (double)nt * (double)pool[u].size() / (double)pool_sum;
            const double gap = target - (double)cnt[u];
            if (best_u < 0 || gap > best_gap) {
                best_u = u;
                best_gap = gap;
            }
        }
        if (best_u < 0) return P;
        cnt[best_u]++;
        assigned++;
    }
    while (assigned > nt) {
        int best_u = -1;
        double best_excess = -1e9;
        for (int u = 0; u < K; u++) {
            if (cnt[u] <= 1) continue;
            const double target = (double)nt * (double)pool[u].size() / (double)pool_sum;
            const double excess = (double)cnt[u] - target;
            if (best_u < 0 || excess > best_excess) {
                best_u = u;
                best_excess = excess;
            }
        }
        if (best_u < 0) return P;
        cnt[best_u]--;
        assigned--;
    }

    P.active = true;
    P.nt = nt;
    P.n_nodes = K;
    P.worker_cpu.resize(nt);
    std::set<int> used_workers;
    int w = 0;
    for (int u = 0; u < K; u++) {
        P.node_id[u] = topo.nodes[u].node_id;
        P.node_w0[u] = w;
        for (int i = 0; i < cnt[u]; i++) {
            const int c = pool[u][i];
            P.worker_cpu[w++] = c;
            used_workers.insert(c);
        }
        P.node_w1[u] = w;
        const size_t ntouch = std::min<size_t>(8, topo.nodes[u].phys.size());
        for (size_t i = 0; i < ntouch; i++) P.node_touch_cpus[u].push_back(topo.nodes[u].phys[i]);
    }

    // If enq_th did not get a dedicated physical core (e.g. nt fills all physical cores),
    // pick an unused SMT sibling from the last node with one.
    if (P.enq_cpu < 0) {
        for (int u = K - 1; u >= 0 && P.enq_cpu < 0; u--) {
            for (auto it = avail_smt[u].rbegin(); it != avail_smt[u].rend(); ++it) {
                if (!used_workers.count(*it) && !reserved.count(*it)) {
                    P.enq_cpu = *it;
                    reserved.insert(*it);
                    break;
                }
            }
        }
    }

    // Reserve up to MAX_PF_HELPERS CPUs for GPU-prefill helper threads before allocating pf_smt_cpus.
    // Pick highest unused SMT siblings (then highest unused physical cores) so helpers never collide
    // with lane workers, enq_th, srv, or DSV4_CPUPF_SMT prefill workers.
    constexpr int MAX_PF_HELPERS = 3;
    std::vector<int> helper_smt, helper_phys;
    for (int u = 0; u < K; u++) {
        for (int c : avail_smt[u])
            if (!used_workers.count(c) && !reserved.count(c)) helper_smt.push_back(c);
        for (int c : avail_phys[u])
            if (!used_workers.count(c) && !reserved.count(c)) helper_phys.push_back(c);
    }
    std::sort(helper_smt.begin(), helper_smt.end(), std::greater<int>());
    std::sort(helper_phys.begin(), helper_phys.end(), std::greater<int>());
    for (int c : helper_smt) {
        if ((int)P.pf_helper_cpus.size() >= MAX_PF_HELPERS) break;
        P.pf_helper_cpus.push_back(c);
        reserved.insert(c);
    }
    for (int c : helper_phys) {
        if ((int)P.pf_helper_cpus.size() >= MAX_PF_HELPERS) break;
        P.pf_helper_cpus.push_back(c);
        reserved.insert(c);
    }

    // Optional node-local SMT siblings for DSV4_CPUPF_SMT (excluding worker, srv, enq, and pf_helper CPUs).
    for (int i = 1; i < nt; i++) {
        const int wc = P.worker_cpu[i];
        const int u = P.worker_node_slot(i);
        for (size_t p = 0; p < topo.nodes[u].phys.size(); p++) {
            if (topo.nodes[u].phys[p] == wc && p < topo.nodes[u].sibs.size()) {
                for (int sib : topo.nodes[u].sibs[p]) {
                    if (!used_workers.count(sib) && !reserved.count(sib)) P.pf_smt_cpus.push_back(sib);
                }
                break;
            }
        }
    }

    return P;
}

// Safe multi-word bitmask builder for set_mempolicy(2). Returns false if nid is negative or out of bounds.
inline bool fill_mempolicy_mask(int nid, unsigned long* mask, size_t nwords) {
    if (!mask || nwords == 0 || nid < 0) return false;
    const size_t bits = sizeof(unsigned long) * 8;
    const size_t w = (size_t)nid / bits;
    if (w >= nwords) return false;
    for (size_t i = 0; i < nwords; i++) mask[i] = 0;
    mask[w] = 1UL << ((size_t)nid % bits);
    return true;
}

// Exact K-node matrix row-block to NUMA node map matching CpuLane's split_blocks(Nm[m]/16, id, nt).
struct NumaExpertLayout {
    int n_nodes = 0;
    size_t arena_bytes = 0;
    size_t xb = 0;
    size_t mat_off[3] = {};
    size_t mat_qb[3] = {};
    size_t mat_tot[3] = {};
    size_t q_cut[3][MAX_NUMA_NODES] = {};
    size_t s_cut[3][MAX_NUMA_NODES] = {};

    static NumaExpertLayout make(const NumaLanePlan& P, const int Nm[3], const size_t rb[3], const size_t sb[3],
                                 size_t arena_bytes) {
        NumaExpertLayout L;
        L.n_nodes = P.n_nodes;
        L.arena_bytes = arena_bytes;
        size_t cur = 0;
        for (int m = 0; m < 3; m++) {
            const size_t qb = (size_t)Nm[m] * rb[m];
            const size_t totm = qb + (size_t)Nm[m] * sb[m];
            L.mat_off[m] = cur;
            L.mat_qb[m] = qb;
            L.mat_tot[m] = totm;
            for (int u = 1; u < P.n_nodes; u++) {
                const int blk_cut = (int)((long long)(Nm[m] / 16) * P.node_w0[u] / P.nt);
                const size_t row_cut = (size_t)blk_cut * 16;
                L.q_cut[m][u] = row_cut * rb[m];
                L.s_cut[m][u] = row_cut * sb[m];
            }
            cur += totm;
        }
        L.xb = cur;
        return L;
    }

    int page_owner_slot(size_t pg) const {
        if (n_nodes <= 1 || xb == 0 || arena_bytes == 0) return 0;
        const size_t pos = std::min(arena_bytes - 1, pg * 4096 + 2048);
        const size_t in_exp = pos % xb;
        for (int m = 0; m < 3; m++) {
            if (in_exp < mat_off[m] + mat_tot[m]) {
                const size_t in_m = in_exp - mat_off[m];
                if (in_m < mat_qb[m]) {
                    for (int u = 1; u < n_nodes; u++)
                        if (in_m < q_cut[m][u]) return u - 1;
                    return n_nodes - 1;
                }
                const size_t in_s = in_m - mat_qb[m];
                for (int u = 1; u < n_nodes; u++)
                    if (in_s < s_cut[m][u]) return u - 1;
                return n_nodes - 1;
            }
        }
        return 0;
    }
};

}  // namespace dsv4
