// DSV4 multi-NUMA topology discovery, collision-free pinning, and expert-arena page mapping unit test.
// Pure CPU (no GPU, no libnuma): tests synthetic 2x24C contiguous, 2x24C interleaved, 4x16C NPS4,
// non-contiguous node IDs, taskset restriction, single-node fallback, and row-block page ownership.
#include "models/dsv4/tier_lane_numa.h"
#ifdef DSV4_NUMA_UNIT_HAS_LANE
#include "models/dsv4/tier_lane.h"
#endif

#include <algorithm>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

using namespace dsv4;

static int fails = 0;
#define CHECK(c, ...)                                          \
    do {                                                       \
        if (!(c)) {                                            \
            fails++;                                           \
            printf("FAIL %s:%d %s: ", __FILE__, __LINE__, #c); \
            printf(__VA_ARGS__);                               \
            printf("\n");                                      \
        }                                                      \
    } while (0)

static void check_no_collisions(const NumaLanePlan& P, const char* label) {
    std::set<int> all;
    for (int c : P.worker_cpu) {
        CHECK(all.insert(c).second, "%s: duplicate worker CPU %d", label, c);
    }
    for (int c : P.srv_cpus) {
        CHECK(all.insert(c).second, "%s: srv CPU %d collides", label, c);
    }
    if (P.enq_cpu >= 0) {
        CHECK(all.insert(P.enq_cpu).second, "%s: enq CPU %d collides", label, P.enq_cpu);
    }
    for (int c : P.pf_helper_cpus) {
        CHECK(all.insert(c).second, "%s: pf_helper CPU %d collides", label, c);
    }
    for (int c : P.pf_smt_cpus) {
        CHECK(all.insert(c).second, "%s: pf_smt CPU %d collides", label, c);
    }
    CHECK(P.node_w0[0] == 0 && P.node_w1[P.n_nodes - 1] == P.nt, "%s: contiguous range ends", label);
    for (int u = 1; u < P.n_nodes; u++) {
        CHECK(P.node_w0[u] == P.node_w1[u - 1], "%s: contiguous range gap at %d", label, u);
    }
}

static NumaTopology make_2x24_contiguous() {
    auto node_list = [](int nid) {
        return nid == 0 ? "0-23,48-71" : "24-47,72-95";
    };
    auto sibs = [](int c) {
        const int base = c < 48 ? c : c - 48;
        return std::to_string(base) + "," + std::to_string(base + 48);
    };
    std::vector<int> allowed;
    for (int i = 0; i < 96; i++) allowed.push_back(i);
    return build_numa_topology("0-1", node_list, sibs, allowed);
}

static NumaTopology make_2x24_interleaved() {
    auto node_list = [](int nid) {
        std::string s;
        for (int i = 0; i < 48; i++) {
            const int c = 2 * i + nid;
            if (!s.empty()) s += ",";
            s += std::to_string(c);
        }
        return s;
    };
    auto sibs = [](int c) {
        const int base = c < 48 ? c : c - 48;
        return std::to_string(base) + "," + std::to_string(base + 48);
    };
    std::vector<int> allowed;
    for (int i = 0; i < 96; i++) allowed.push_back(i);
    return build_numa_topology("0,1", node_list, sibs, allowed);
}

static NumaTopology make_4x16_nps4() {
    auto node_list = [](int nid) {
        const int a = nid * 16, b = a + 15;
        const int sa = 64 + nid * 16, sb = sa + 15;
        return std::to_string(a) + "-" + std::to_string(b) + "," + std::to_string(sa) + "-" + std::to_string(sb);
    };
    auto sibs = [](int c) {
        const int base = c < 64 ? c : c - 64;
        return std::to_string(base) + "," + std::to_string(base + 64);
    };
    std::vector<int> allowed;
    for (int i = 0; i < 128; i++) allowed.push_back(i);
    return build_numa_topology("0-3", node_list, sibs, allowed);
}

static void test_cpulist_parser() {
    CHECK(parse_cpulist("") == std::vector<int>{}, "empty");
    CHECK(parse_cpulist("0") == std::vector<int>({0}), "single");
    CHECK(parse_cpulist("0-3,8,10-12,2") == std::vector<int>({0, 1, 2, 3, 8, 10, 11, 12}), "mixed/dedup");
    CHECK(parse_cpulist("abc").empty(), "non-numeric empty");
    CHECK(parse_cpulist("4 - 6") == std::vector<int>({4}), "stops on space after number");
    CHECK(parse_cpulist("1-3, 5-6\n") == std::vector<int>({1, 2, 3, 5, 6}), "newline");
}

static void test_2x24_contiguous() {
    const NumaTopology t = make_2x24_contiguous();
    CHECK(t.nodes.size() == 2 && t.nodes[0].phys.size() == 24 && t.nodes[1].phys.size() == 24, "2x24 topology");

    // nt=46: 23 on node 0, 23 on node 1, srv on CPU 0+48, enq on node 1 dedicated physical core.
    const NumaLanePlan p46 = make_numa_lane_plan(t, 46, 0);
    CHECK(p46.active && p46.n_nodes == 2, "p46 active");
    CHECK(p46.node_w1[0] - p46.node_w0[0] == 23 && p46.node_w1[1] - p46.node_w0[1] == 23, "p46 23+23");
    CHECK(p46.srv_cpus == std::vector<int>({0, 48}), "p46 srv CPU 0,48");
    CHECK(p46.enq_cpu >= 24 && p46.enq_cpu < 48, "p46 enq on node 1 physical core (%d)", p46.enq_cpu);
    check_no_collisions(p46, "2x24_nt46");

    // nt=48: uses all 48 physical cores (24+24), enq falls back to unused SMT sibling (>= 48).
    const NumaLanePlan p48 = make_numa_lane_plan(t, 48, 0);
    CHECK(p48.active && p48.node_w1[0] == 24 && p48.node_w1[1] == 48, "p48 24+24");
    CHECK(p48.srv_cpus.empty(), "p48 no spare srv core");
    CHECK(p48.enq_cpu >= 48, "p48 enq on SMT sibling (%d)", p48.enq_cpu);
    check_no_collisions(p48, "2x24_nt48");

    // nt=24: 12+12 balanced.
    const NumaLanePlan p24 = make_numa_lane_plan(t, 24, 0);
    CHECK(p24.active && p24.node_w1[0] == 12 && p24.node_w1[1] == 24, "p24 12+12");
    check_no_collisions(p24, "2x24_nt24");

    // Non-zero first_cpu disables multi-NUMA sharding.
    CHECK(!make_numa_lane_plan(t, 24, 4).active, "first_cpu!=0 inactive");
}

static void test_2x24_interleaved() {
    const NumaTopology t = make_2x24_interleaved();
    const NumaLanePlan p = make_numa_lane_plan(t, 46, 0);
    CHECK(p.active && p.node_w1[0] == 23 && p.node_w1[1] == 46, "interleaved 23+23");
    for (int w = p.node_w0[0]; w < p.node_w1[0]; w++) CHECK(p.worker_cpu[w] % 2 == 0, "node 0 even CPU %d", p.worker_cpu[w]);
    for (int w = p.node_w0[1]; w < p.node_w1[1]; w++) CHECK(p.worker_cpu[w] % 2 == 1, "node 1 odd CPU %d", p.worker_cpu[w]);
    check_no_collisions(p, "2x24_interleaved");
}

static void test_4x16_nps4() {
    const NumaTopology t = make_4x16_nps4();
    CHECK(t.nodes.size() == 4, "4 nodes");
    const NumaLanePlan p60 = make_numa_lane_plan(t, 60, 0);
    CHECK(p60.active && p60.n_nodes == 4, "4x16 nt=60 active");
    for (int u = 0; u < 4; u++) CHECK(p60.node_w1[u] - p60.node_w0[u] == 15, "4x16 nt=60 node %d == 15", u);
    check_no_collisions(p60, "4x16_nt60");

    const NumaLanePlan p62 = make_numa_lane_plan(t, 62, 0);
    CHECK(p62.active && !p62.srv_cpus.empty() && p62.enq_cpu >= 0, "4x16 nt=62 reserves srv+enq");
    check_no_collisions(p62, "4x16_nt62");

    const NumaLanePlan p64 = make_numa_lane_plan(t, 64, 0);
    CHECK(p64.active && p64.srv_cpus.empty() && p64.enq_cpu >= 64, "4x16 nt=64 SMT enq");
    check_no_collisions(p64, "4x16_nt64");
}

static void test_noncontiguous_and_fallback() {
    // Non-contiguous node IDs (0 and 2) + taskset single-node restriction.
    auto nlist = [](int nid) { return nid == 0 ? "0-15" : "32-47"; };
    auto sibs = [](int c) { return std::to_string(c); };
    std::vector<int> all_ok;
    for (int i = 0; i < 48; i++) all_ok.push_back(i);
    const NumaTopology t = build_numa_topology("0,2", nlist, sibs, all_ok);
    CHECK(t.nodes.size() == 2 && t.nodes[0].node_id == 0 && t.nodes[1].node_id == 2, "non-contiguous node ids");
    const NumaLanePlan p = make_numa_lane_plan(t, 28, 0);
    CHECK(p.active && p.node_id[0] == 0 && p.node_id[1] == 2, "plan carries real node ids");
    check_no_collisions(p, "noncontig");

    // Taskset restricted to node 0 only -> inactive.
    std::vector<int> n0_only;
    for (int i = 0; i < 16; i++) n0_only.push_back(i);
    const NumaTopology restricted = build_numa_topology("0,2", nlist, sibs, n0_only);
    CHECK(restricted.nodes.size() == 1, "restricted to 1 node");
    CHECK(!make_numa_lane_plan(restricted, 8, 0).active, "1-node inactive");

    // Multi-word mempolicy bitmask (nid > 63 safe, negative rejected).
    unsigned long mask[4] = {};
    CHECK(!fill_mempolicy_mask(-1, mask, 4), "negative nid rejected");
    CHECK(!fill_mempolicy_mask(256, mask, 4), "out-of-range nid rejected");
    CHECK(fill_mempolicy_mask(70, mask, 4), "nid=70 accepted");
    const size_t bits = sizeof(unsigned long) * 8;
    CHECK(mask[70 / bits] == (1UL << (70 % bits)), "nid=70 bit position");
}

static void test_expert_layout_alignment() {
    // Check K=2 and K=4 page_owner_slot agrees with split_blocks(Nm/16, id, nt).
    const int Nm[3] = {2304, 2304, 5120};
    const size_t rb[3] = {20 * 64, 20 * 64, 9 * 64};
    const size_t sb[3] = {20 * 2, 20 * 2, 9 * 2};
    size_t xb = 0;
    for (int m = 0; m < 3; m++) xb += (size_t)Nm[m] * (rb[m] + sb[m]);
    const size_t arena = xb * 8;

    for (auto [topo, nt] : {std::pair{make_2x24_contiguous(), 46}, std::pair{make_4x16_nps4(), 60}}) {
        const NumaLanePlan P = make_numa_lane_plan(topo, nt, 0);
        const NumaExpertLayout L = NumaExpertLayout::make(P, Nm, rb, sb, arena);
        CHECK(L.xb == xb, "xb exact");
        // Sample the middle of each node's block range for every matrix in expert 0.
        for (int m = 0; m < 3; m++) {
            const int nblk = Nm[m] / 16;
            for (int u = 0; u < P.n_nodes; u++) {
                const int b0 = (int)((long long)nblk * P.node_w0[u] / nt);
                const int b1 = (int)((long long)nblk * P.node_w1[u] / nt);
                const size_t mid_row = (size_t)((b0 + b1) / 2) * 16 + 8;
                const size_t pg_q = (L.mat_off[m] + mid_row * rb[m]) / 4096;
                const size_t pg_s = (L.mat_off[m] + L.mat_qb[m] + mid_row * sb[m]) / 4096;
                CHECK(L.page_owner_slot(pg_q) == u, "K=%d m=%d u=%d q owner mismatch", P.n_nodes, m, u);
                CHECK(L.page_owner_slot(pg_s) == u, "K=%d m=%d u=%d s owner mismatch", P.n_nodes, m, u);
            }
        }
    }
}

static void test_failed_plan_cache_key() {
    const NumaTopology t = make_2x24_contiguous();
    const NumaLanePlan bad = make_numa_lane_plan(t, 2, 0);
    CHECK(!bad.active && bad.nt == 2, "failed plan nt=%d (expected 2)", bad.nt);

    NumaPlanCache cache;
    const NumaLanePlan& c1 = cache.get(2, [&](int n) { return make_numa_lane_plan(t, n, 0); });
    const NumaLanePlan& c2 = cache.get(2, [&](int n) { return make_numa_lane_plan(t, n, 0); });
    CHECK(&c1 == &c2 && cache.entries.size() == 1, "failed plan cached once (size=%zu)", cache.entries.size());

#ifdef DSV4_NUMA_UNIT_HAS_LANE
    const NumaLanePlan& b1 = numa_lane_plan(2, 0);
    const NumaLanePlan& b2 = numa_lane_plan(2, 0);
    CHECK(&b1 == &b2, "repeated failed numa_lane_plan(2,0) returned different addresses (%p vs %p)", (const void*)&b1, (const void*)&b2);
#endif
}

static void test_plan_cache_ref_stability() {
    const NumaTopology t = make_2x24_contiguous();
    NumaPlanCache cache;
    const NumaLanePlan& r4 = cache.get(4, [&](int n) { return make_numa_lane_plan(t, n, 0); });
    const int* wptr = r4.worker_cpu.data();
    for (int nt : {6, 8, 10, 12, 14, 16, 18, 20, 22, 24}) (void)cache.get(nt, [&](int n) { return make_numa_lane_plan(t, n, 0); });
    const NumaLanePlan& r4b = cache.get(4, [&](int n) { return make_numa_lane_plan(t, n, 0); });
    CHECK(&r4 == &r4b && r4.worker_cpu.data() == wptr, "deque cache reference invalidated (%p -> %p)", (const void*)&r4, (const void*)&r4b);

#ifdef DSV4_NUMA_UNIT_HAS_LANE
    const NumaLanePlan& g4 = numa_lane_plan(4, 0);
    const int* gwptr = g4.worker_cpu.data();
    for (int nt : {6, 8, 10, 12, 14, 16, 18, 20, 22, 24}) (void)numa_lane_plan(nt, 0);
    const NumaLanePlan& g4b = numa_lane_plan(4, 0);
    CHECK(&g4 == &g4b && g4.worker_cpu.data() == gwptr, "cached plan reference invalidated (%p -> %p)", (const void*)&g4, (const void*)&g4b);
#endif
}

static void test_pf_helper_cpus_disjoint() {
    const NumaLanePlan p46 = make_numa_lane_plan(make_2x24_contiguous(), 46, 0);
    CHECK(p46.active && p46.pf_helper_cpus.size() == 3, "p46 reserves 3 pf_helper_cpus (got %zu)", p46.pf_helper_cpus.size());
    for (int hc : {94, 93}) {
        const bool hit = std::find(p46.pf_smt_cpus.begin(), p46.pf_smt_cpus.end(), hc) != p46.pf_smt_cpus.end();
        CHECK(!hit, "pf_smt_cpus collides with GPU prefill helper CPU %d", hc);
    }
    check_no_collisions(p46, "pf_helper_disjoint");
}

int main() {
    test_cpulist_parser();
    test_2x24_contiguous();
    test_2x24_interleaved();
    test_4x16_nps4();
    test_noncontiguous_and_fallback();
    test_expert_layout_alignment();
    test_failed_plan_cache_key();
    test_plan_cache_ref_stability();
    test_pf_helper_cpus_disjoint();
    if (fails) {
        printf("dsv4_numa_unit: %d checks FAILED\n", fails);
        return 1;
    }
    printf("dsv4_numa_unit: passed\n");
    return 0;
}
