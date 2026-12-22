// Synthetic CPU topology, TP=1..12 + heterogeneous TP_GROUPS, and MXFP4 CPU-lane parity unit test (no GPU required).
// Covers bare-metal EPYC 64C, flattened-L3 VM (ESXi/KVM), 1-CCD & 2-CCD Ryzen X3D,
// Intel Hybrid P+E (with and without HT, verifying tp_lane_shared -> auto spin_us=0),
// 2P Xeon/EPYC (44C-192C), high-TP (1..12 GPUs) + heterogeneous M5_TP_GROUPS,
// and M5_CPU_ISA=scalar + INT16 vpmaddwd vs FP32 AVX2 MXFP4 slice parity.
#undef NDEBUG
#include "engine.h"
#include "tier_lane.h"
#include "moe.h"
#include "attention.h"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <vector>

using namespace m5;

static std::vector<CpuTopoEntry> make_epyc(int sockets, int ccds_per_sock, int cores_per_ccd, bool smt, bool flat_l3 = false) {
    std::vector<CpuTopoEntry> t;
    const int total_phys = sockets * ccds_per_sock * cores_per_ccd;
    int cpu = 0;
    for (int s = 0; s < sockets; s++) {
        for (int ccd = 0; ccd < ccds_per_sock; ccd++) {
            for (int c = 0; c < cores_per_ccd; c++) {
                const int core_id = ccd * cores_per_ccd + c;
                const int l3 = flat_l3 ? 0 : ccd;
                t.push_back(CpuTopoEntry{cpu, s, core_id, l3, false});
                if (smt) t.push_back(CpuTopoEntry{cpu + total_phys, s, core_id, l3, false});
                cpu++;
            }
        }
    }
    return t;
}

static std::vector<CpuTopoEntry> make_intel_hybrid(int p_cores, bool p_ht, int e_cores) {
    std::vector<CpuTopoEntry> t;
    int cpu = 0;
    for (int p = 0; p < p_cores; p++) {
        t.push_back(CpuTopoEntry{cpu++, 0, p, 0, false});
        if (p_ht) t.push_back(CpuTopoEntry{cpu++, 0, p, 0, false});
    }
    for (int e = 0; e < e_cores; e++) {
        t.push_back(CpuTopoEntry{cpu++, 0, p_cores + e, 0, true});
    }
    return t;
}

static void check_disjoint(const std::vector<int>& a, const std::vector<int>& b, const char* msg) {
    std::set<int> sa(a.begin(), a.end());
    for (int x : b) {
        if (sa.count(x)) {
            fprintf(stderr, "FAIL %s: overlapping CPU %d\n", msg, x);
            std::abort();
        }
    }
}

static void test_epyc_64c_baremetal() {
    auto topo = make_epyc(1, 8, 8, true, false);
    auto m = build_cpu_core_map_from_topo(topo, 4, 0);
    assert(m.phys_cores == 64 && m.l3_domains == 8 && m.sockets == 1);
    assert(!m.hybrid_intel && !m.compact_tp && !m.tp_lane_shared && m.default_spin_us == 3000);
    assert(m.os_cpus.size() == 4 && m.tp_cpus.size() == 4 && m.lane_cpus.size() == 32);  // 1P auto-cap = 32
    check_disjoint(m.os_cpus, m.tp_cpus, "epyc64 os/tp");
    check_disjoint(m.os_cpus, m.lane_cpus, "epyc64 os/lane");
    check_disjoint(m.tp_cpus, m.lane_cpus, "epyc64 tp/lane");
    auto m48 = build_cpu_core_map_from_topo(topo, 4, 48);
    assert(m48.lane_cpus.size() == 48);  // explicit override unlocks above 1P cap
    printf("PASS test_epyc_64c_baremetal (os=%zu tp=%zu lane=%zu spin=%d)\n",
           m.os_cpus.size(), m.tp_cpus.size(), m.lane_cpus.size(), m.default_spin_us);
}

static void test_epyc_32c_flat_vm() {
    auto topo = make_epyc(1, 4, 8, false, true);  // ESXi/KVM flattened single L3 domain
    auto m = build_cpu_core_map_from_topo(topo, 4, 0);
    assert(m.phys_cores == 32 && m.l3_domains == 0 && m.sockets == 1);  // stride-8 fallback active
    assert(!m.compact_tp && !m.tp_lane_shared && m.default_spin_us == 3000);
    assert(m.os_cpus.size() == 4 && m.tp_cpus.size() == 4 && m.lane_cpus.size() == 24);
    check_disjoint(m.os_cpus, m.lane_cpus, "vm32 os/lane");
    check_disjoint(m.tp_cpus, m.lane_cpus, "vm32 tp/lane");
    printf("PASS test_epyc_32c_flat_vm (l3_domains=%d stride-8 fallback, lane=%zu spin=%d)\n",
           m.l3_domains, m.lane_cpus.size(), m.default_spin_us);
}

static void test_intel_hybrid_ht_and_noht() {
    // 1. 14900K (8P/16T + 16E): TP on P-core SMT siblings -> shares physical P-core with lane -> tp_lane_shared=true, spin=0!
    auto topo_ht = make_intel_hybrid(8, true, 16);
    auto m = build_cpu_core_map_from_topo(topo_ht, 4, 0);
    assert(m.hybrid_intel && m.p_cores == 8 && m.e_cores == 16 && m.compact_tp);
    assert(m.tp_lane_shared && m.default_spin_us == 0);
    assert(m.os_cpus.size() == 2);
    for (int c : m.os_cpus) assert(c >= 16);  // OS strictly on E-cores
    assert(m.admit_cpu >= 16);
    assert(m.tp_cpus.size() == 4);
    for (int c : m.tp_cpus) assert(c < 16);   // TP strictly on P-cores
    assert(m.lane_cpus.size() == 8);
    for (int c : m.lane_cpus) assert(c < 16 && (c % 2 == 0));

    // 2. Core Ultra 285K (8P no-HT + 16E): TP shares P-cores with lane -> tp_lane_shared=true, default_spin_us=0!
    auto topo_noht = make_intel_hybrid(8, false, 16);
    auto m2 = build_cpu_core_map_from_topo(topo_noht, 4, 0);
    assert(m2.hybrid_intel && m2.compact_tp && m2.tp_lane_shared && m2.default_spin_us == 0);
    assert(m2.os_cpus.size() == 2);
    for (int c : m2.os_cpus) assert(c >= 8);
    for (int c : m2.tp_cpus) assert(c < 8);
    assert(m2.lane_cpus.size() == 8);
    printf("PASS test_intel_hybrid_ht_and_noht (HT: shared=%d spin=%d; noHT: shared=%d spin=%d)\n",
           (int)m.tp_lane_shared, m.default_spin_us, (int)m2.tp_lane_shared, m2.default_spin_us);
}

static void test_ryzen_x3d_1ccd_and_2ccd() {
    // 1-CCD Ryzen 9800X3D (8C/16T)
    auto t8 = make_epyc(1, 1, 8, true, false);
    auto m8 = build_cpu_core_map_from_topo(t8, 2, 0);
    assert(m8.phys_cores == 8 && m8.compact_tp && m8.tp_lane_shared && m8.default_spin_us == 0);
    assert(m8.os_cpus.size() == 1 && m8.tp_cpus.size() == 2 && m8.lane_cpus.size() == 7);

    // 2-CCD Ryzen 9950X3D (16C/32T) with TP=2
    auto t16 = make_epyc(1, 2, 8, true, false);
    auto m16 = build_cpu_core_map_from_topo(t16, 2, 0);
    assert(m16.phys_cores == 16 && m16.l3_domains == 2 && !m16.compact_tp && !m16.tp_lane_shared && m16.default_spin_us == 3000);
    assert(m16.os_cpus.size() == 2 && m16.tp_cpus.size() == 2 && m16.lane_cpus.size() == 12);
    printf("PASS test_ryzen_x3d_1ccd_and_2ccd (8C compact/spin=%d, 16C dedicated/spin=%d)\n",
           m8.default_spin_us, m16.default_spin_us);
}

static void test_2p_servers_44c_and_192c() {
    // 2P Xeon 44C (2 x 22C) with TP=8
    auto t44 = make_epyc(2, 1, 22, true, false);
    auto m44 = build_cpu_core_map_from_topo(t44, 8, 0);
    assert(m44.sockets == 2 && m44.phys_cores == 44 && !m44.compact_tp && !m44.tp_lane_shared);
    assert(m44.os_cpus.size() == 4 && m44.tp_cpus.size() == 8 && m44.lane_cpus.size() == 32);

    // 2P EPYC 192C (2 x 12 CCDs x 8C) with TP=12 -> 2P auto-cap = 48
    auto t192 = make_epyc(2, 12, 8, true, false);
    auto m192 = build_cpu_core_map_from_topo(t192, 12, 0);
    assert(m192.sockets == 2 && m192.phys_cores == 192 && !m192.compact_tp && !m192.tp_lane_shared);
    assert(m192.os_cpus.size() == 4 && m192.tp_cpus.size() == 12 && m192.lane_cpus.size() == 48);
    printf("PASS test_2p_servers_44c_and_192c (44C/TP8 lane=%zu, 192C/TP12 lane=%zu cap=48)\n",
           m44.lane_cpus.size(), m192.lane_cpus.size());
}

static void test_tp_geometry_1_to_12_and_heterogeneous() {
    for (int R = 1; R <= MAXG; R++) {
        int s_gh = 0, s_hq = 0, s_nf = 0, s_ns = 0, s_nl = 0, s_eh = 0, s_nv = 0, s_dc = 0;
        size_t s_exp = 0;
        for (int r = 0; r < R; r++) {
            int o = 0, n = 0;
            tp_gh(R, r, o, n); assert(o == s_gh && n > 0); s_gh += n;
            if (R <= 4) assert((n * GV) % 128 == 0);
            tp_hq(R, r, o, n); assert(o == s_hq && n > 0); s_hq += n;
            assert(aw1_of(n) <= AW1_MAX);
            tp_dff(R, r, o, n); assert(o == s_nf && n > 0 && n % 128 == 0); s_nf += n;
            tp_sh(R, r, o, n); assert(o == s_ns && n > 0 && n % 128 == 0); s_ns += n;
            tp_lat(R, r, o, n); assert(o == s_nl && n > 0 && n % 64 == 0); s_nl += n;
            if (R <= 4) assert(n % 128 == 0);
            tp_eh(R, r, o, n); assert(o == s_eh && n > 0 && n % 128 == 0);
            assert(exp_off_of(R, r) == s_exp);
            assert(w1qr_of(n) + w1sr_of(n) + w2qr_of(n) + w2sr_of(n) == expr_of(n));
            s_eh += n;
            s_exp += expr_of(n);
            tp_vocab(R, r, o, n); assert(o == s_nv && n > 0 && n % 128 == 0); s_nv += n;
            tp_d(R, r, o, n); assert(o == s_dc && n > 0 && n % 128 == 0); s_dc += n;
        }
        assert(s_gh == GH && s_hq == NHQ && s_nf == DFF && s_ns == SH && s_nl == LAT && s_eh == EH && s_nv == VOCAB && s_dc == D);
        assert(s_exp == EXPB);
    }
    // Heterogeneous M5_TP_GROUPS=4,4,2,2 (e.g. 2x 24GB + 2x 12/16GB cards)
    std::vector<int> w = {4, 4, 2, 2};
    int s_gh = 0, s_hq = 0, s_nf = 0, s_ns = 0, s_nl = 0, s_eh = 0, s_nv = 0, s_dc = 0;
    size_t s_exp = 0;
    int ehr0 = 0, ehr2 = 0;
    for (int r = 0; r < 4; r++) {
        int o = 0, n = 0;
        tp_gh_w(w, r, o, n); assert(o == s_gh && n > 0); s_gh += n;
        tp_hq_w(w, r, o, n); assert(o == s_hq && n > 0); s_hq += n;
        tp_dff_w(w, r, o, n); assert(o == s_nf && n > 0 && n % 128 == 0); s_nf += n;
        tp_sh_w(w, r, o, n); assert(o == s_ns && n > 0 && n % 128 == 0); s_ns += n;
        tp_lat_w(w, r, o, n); assert(o == s_nl && n > 0 && n % 64 == 0); s_nl += n;
        tp_eh_w(w, r, o, n); assert(o == s_eh && n > 0 && n % 128 == 0);
        if (r == 0) ehr0 = n;
        if (r == 2) ehr2 = n;
        s_eh += n;
        s_exp += expr_of(n);
        tp_vocab_w(w, r, o, n); assert(o == s_nv && n > 0 && n % 128 == 0); s_nv += n;
        tp_d_w(w, r, o, n); assert(o == s_dc && n > 0 && n % 128 == 0); s_dc += n;
    }
    assert(s_gh == GH && s_hq == NHQ && s_nf == DFF && s_ns == SH && s_nl == LAT && s_eh == EH && s_nv == VOCAB && s_dc == D);
    assert(s_exp == EXPB && ehr0 > ehr2);
    printf("PASS test_tp_geometry_1_to_12_and_heterogeneous (TP=1..12 + M5_TP_GROUPS=4,4,2,2: ehr0=%d > ehr2=%d)\n", ehr0, ehr2);
}

static void test_isa_dispatch_and_slice_parity() {
    double i16_rel = 0.0, f32_rel = 0.0;
    assert(m5_cpu_slice_ref_test(&i16_rel, &f32_rel));
    // Verify M5_CPU_ISA=scalar env override works cleanly without crashing
    setenv("M5_CPU_ISA", "scalar", 1);
    assert(!cpu_use_avx2());
    assert(strstr(cpu_isa_name(), "scalar") != nullptr);
    unsetenv("M5_CPU_ISA");
    assert(cpu_use_avx2() == cpu_has_avx2_fma_f16c());
    printf("PASS test_isa_dispatch_and_slice_parity (i16_rel=%.2e, f32_rel=%.2e, isa=%s)\n",
           i16_rel, f32_rel, cpu_isa_name());
}

static void test_live_host_topo() {
    auto m = build_cpu_core_map(4, 0);
    assert(m.phys_cores >= 4 && m.tp_cpus.size() == 4 && !m.lane_cpus.empty());
    printf("PASS test_live_host_topo (phys=%d l3=%d tp=%zu lane=%zu admit=%d spin=%d)\n",
           m.phys_cores, m.l3_domains, m.tp_cpus.size(), m.lane_cpus.size(), m.admit_cpu, m.default_spin_us);
}

int main() {
    test_epyc_64c_baremetal();
    test_epyc_32c_flat_vm();
    test_intel_hybrid_ht_and_noht();
    test_ryzen_x3d_1ccd_and_2ccd();
    test_2p_servers_44c_and_192c();
    test_tp_geometry_1_to_12_and_heterogeneous();
    test_isa_dispatch_and_slice_parity();
    test_live_host_topo();
    printf("ALL PORTABILITY CPU/TOPOLOGY/TP12/PARITY TESTS PASSED\n");
    return 0;
}
