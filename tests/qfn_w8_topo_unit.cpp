// Committed synthetic multi-rig CPU topology + lane parity unit test for Qwen3.8-Flash-Next W8A16
// (per QEngine generalizations.md §2 & §6.3). Pure host C++: runs on any x86-64/ARM64 machine without GPUs.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <vector>

#include "models/qfn_w8/balance_plan.h"
#include "models/qfn_w8/tier_lane.h"

using namespace flash;

static void check(bool cond, const char* msg) {
    if (!cond) {
        fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

static bool has_overlap(const std::vector<int>& a, const std::vector<int>& b) {
    std::set<int> s(a.begin(), a.end());
    for (int x : b) if (s.count(x)) return true;
    return false;
}

static std::vector<CpuTopoEntry> make_amd_epyc(int sockets, int ccds_per_sock, int cores_per_ccd, bool smt) {
    std::vector<CpuTopoEntry> v;
    int cpu = 0;
    const int tot_phys = sockets * ccds_per_sock * cores_per_ccd;
    for (int s = 0; s < sockets; s++) {
        for (int ccd = 0; ccd < ccds_per_sock; ccd++) {
            for (int k = 0; k < cores_per_ccd; k++) {
                const int core_id = ccd * cores_per_ccd + k;
                v.push_back({cpu, s, core_id, ccd, false});
                if (smt) v.push_back({cpu + tot_phys, s, core_id, ccd, false});
                cpu++;
            }
        }
    }
    return v;
}

static std::vector<CpuTopoEntry> make_flat_vm(int vcpus) {
    std::vector<CpuTopoEntry> v;
    for (int c = 0; c < vcpus; c++) v.push_back({c, 0, c, 0, false});
    return v;
}

static std::vector<CpuTopoEntry> make_intel_hybrid(int np, int ne, bool ht_p) {
    std::vector<CpuTopoEntry> v;
    int cpu = 0;
    for (int i = 0; i < np; i++) {
        v.push_back({cpu++, 0, i, 0, false});
        if (ht_p) v.push_back({cpu++, 0, i, 0, false});
    }
    for (int i = 0; i < ne; i++) {
        v.push_back({cpu++, 0, np + i, 0, true});
    }
    return v;
}

static uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static void test_topologies() {
    // 1. Bare-metal AMD EPYC 64C/128T (8 CCDs, 1 socket, 4 GPUs) -> 32 lane cap, 0 SMT siblings, striped across 8 CCDs
    {
        auto t = make_amd_epyc(1, 8, 8, true);
        auto m = qfn_cpu_build_core_map_from_topo(t, 4, 0);
        check(m.physical_cores == 64 && m.l3_domains == 8 && m.sockets == 1, "epyc64 counts");
        check(m.os_cores.size() == 4 && m.gpu_cores.size() == 4 && m.lane_cores.size() == 32, "epyc64 split 4/4/32");
        check(!m.compact_tp && !m.tp_lane_shared && m.default_spin_us == 3000, "epyc64 dedicated spin=3000");
        check(!has_overlap(m.os_cores, m.gpu_cores) && !has_overlap(m.gpu_cores, m.lane_cores) &&
              !has_overlap(m.os_cores, m.lane_cores), "epyc64 disjoint");
        for (int c : m.lane_cores) check(c < 64, "epyc64 no SMT sibling in default lane");
        std::set<int> ccds;
        for (int c : m.lane_cores) ccds.insert(c / 8);
        check(ccds.size() == 8, "epyc64 striped across all 8 CCDs");
    }

    // 2. Flattened-L3 ESXi / KVM VM 32 vCPUs / 4 GPUs -> 4 synthetic stride-8 CCD groups
    {
        auto t = make_flat_vm(32);
        auto m = qfn_cpu_build_core_map_from_topo(t, 4, 0);
        check(m.physical_cores == 32 && m.l3_domains == 0, "vm32 flattened L3 detected");
        check(m.os_cores.size() == 4 && m.gpu_cores.size() == 4 && m.lane_cores.size() == 24, "vm32 auto 4/4/24");
        check(m.os_cores == std::vector<int>({0, 8, 16, 24}), "vm32 OS striped 1 per 8-core group");
        check(m.gpu_cores == std::vector<int>({1, 9, 17, 25}), "vm32 TP striped 1 per 8-core group");
        check(!m.tp_lane_shared && m.default_spin_us == 3000, "vm32 dedicated spin=3000");
        // Explicit os_reserve=2 -> 2 OS / 4 TP / 26 lane
        auto m2 = qfn_cpu_build_core_map_from_topo(t, 4, 0, 2);
        check(m2.os_cores.size() == 2 && m2.gpu_cores.size() == 4 && m2.lane_cores.size() == 26, "vm32 os=2 -> 26 lane");
        check(!has_overlap(m2.gpu_cores, m2.lane_cores) && !m2.tp_lane_shared, "vm32 os=2 disjoint");
    }

    // 3. 1-CCD Ryzen 9800X3D (8C/16T, 4 GPUs) -> compact_tp, TP on P-core SMT siblings, tp_lane_shared -> spin=0
    {
        auto t = make_amd_epyc(1, 1, 8, true);
        auto m = qfn_cpu_build_core_map_from_topo(t, 4, 0);
        check(m.physical_cores == 8 && m.os_cores.size() == 1 && m.compact_tp, "ryzen8 compact_tp");
        check(m.gpu_cores.size() == 4 && m.lane_cores.size() == 7, "ryzen8 1 OS + 7 lane + compact TP");
        check(m.tp_lane_shared && m.default_spin_us == 0, "ryzen8 tp_lane_shared disables spin");
    }

    // 4. 2-CCD Ryzen 9950X3D (16C/32T, 2 GPUs) -> 2 L3 domains, compact_tp (rem_p=14 == 2+12 -> dedicated!)
    {
        auto t = make_amd_epyc(1, 2, 8, true);
        auto m2 = qfn_cpu_build_core_map_from_topo(t, 2, 0);
        check(m2.physical_cores == 16 && m2.l3_domains == 2 && m2.os_cores.size() == 2, "ryzen16 tp2");
        check(!m2.compact_tp && !m2.tp_lane_shared && m2.lane_cores.size() == 12 && m2.default_spin_us == 3000, "ryzen16 tp2 dedicated");
        auto m4 = qfn_cpu_build_core_map_from_topo(t, 4, 0);
        check(m4.compact_tp && m4.tp_lane_shared && m4.default_spin_us == 0, "ryzen16 tp4 compact_tp spin=0");
    }

    // 5. Intel Core Ultra 8P+16E with HT ON and HT OFF -> OS on E-cores, TP+lane strictly on P-cores
    {
        auto t_ht = make_intel_hybrid(8, 16, true);
        auto m_ht = qfn_cpu_build_core_map_from_topo(t_ht, 4, 0);
        check(m_ht.hybrid_intel && m_ht.p_cores == 8 && m_ht.e_cores == 16, "intel 8P+16E HT counts");
        for (int c : m_ht.os_cores) check(c >= 16, "intel HT OS placed on E-cores");
        for (int c : m_ht.gpu_cores) check(c < 16, "intel HT TP strictly on P-cores");
        for (int c : m_ht.lane_cores) check(c < 16 && (c % 2 == 0), "intel HT lane strictly on P-core primaries");
        check(m_ht.tp_lane_shared && m_ht.default_spin_us == 0, "intel HT 8P tp_lane_shared -> spin=0");

        auto t_noht = make_intel_hybrid(8, 16, false);
        auto m_noht = qfn_cpu_build_core_map_from_topo(t_noht, 4, 0);
        check(m_noht.hybrid_intel && m_noht.compact_tp, "intel 8P+16E no-HT compact_tp");
        for (int c : m_noht.os_cores) check(c >= 8, "intel no-HT OS placed on E-cores");
        for (int c : m_noht.gpu_cores) check(c < 8, "intel no-HT TP strictly on P-cores (never E-cores)");
        for (int c : m_noht.lane_cores) check(c < 8, "intel no-HT lane strictly on P-cores");
        check(m_noht.tp_lane_shared && m_noht.default_spin_us == 0, "intel no-HT tp_lane_shared -> spin=0");

        // Opt-in allow_ecores adds E-cores to lane
        auto m_ec = qfn_cpu_build_core_map_from_topo(t_noht, 4, 0, -1, true, false);
        check(m_ec.lane_cores.size() > m_noht.lane_cores.size(), "intel allow_ecores expands lane");
    }

    // 6. Dual-socket 2P Xeon/EPYC (44C and 192C) -> auto_cap = 48, balanced across both sockets
    {
        auto t44 = make_amd_epyc(2, 2, 11, true);
        auto m44 = qfn_cpu_build_core_map_from_topo(t44, 4, 0);
        check(m44.sockets == 2 && m44.os_cores.size() == 4 && m44.gpu_cores.size() == 4 && m44.lane_cores.size() == 36, "2P 44C");

        auto t192 = make_amd_epyc(2, 12, 8, true);
        auto m192 = qfn_cpu_build_core_map_from_topo(t192, 8, 0);
        check(m192.sockets == 2 && m192.gpu_cores.size() == 8 && m192.lane_cores.size() == 48, "2P 192C cap=48, TP8");
        int s0 = 0, s1 = 0;
        for (int c : m192.lane_cores) (c < 96 ? s0 : s1)++;
        check(s0 == 24 && s1 == 24, "2P 192C balanced 24+24 across sockets");
    }

    // 7. High-TP 12 GPUs on 64C EPYC + allow_smt opt-in
    {
        auto t = make_amd_epyc(1, 8, 8, true);
        auto m12 = qfn_cpu_build_core_map_from_topo(t, 12, 0);
        check(m12.gpu_cores.size() == 12 && m12.lane_cores.size() == 32 && !m12.tp_lane_shared, "TP12 on 64C");
        auto m_smt = qfn_cpu_build_core_map_from_topo(t, 4, 80, -1, false, true);
        check(m_smt.lane_cores.size() == 80, "allow_smt unlocks SMT siblings when requested");
    }

    // 8. Non-contiguous Docker/cgroup cpuset mask (e.g. --cpuset-cpus=2,4,6,8,10,12,14,16 across 2 CCDs)
    {
        std::vector<CpuTopoEntry> t = {
            {2, 0, 2, 0, false},  {4, 0, 4, 0, false},  {6, 0, 6, 0, false},  {8, 0, 8, 0, false},
            {10, 0, 10, 1, false}, {12, 0, 12, 1, false}, {14, 0, 14, 1, false}, {16, 0, 16, 1, false},
        };
        auto m = qfn_cpu_build_core_map_from_topo(t, 2, 0);
        check(m.physical_cores == 8 && m.l3_domains == 2 && m.os_cores.size() == 1 && m.compact_tp, "cpuset non-contiguous");
        std::set<int> allowed = {2, 4, 6, 8, 10, 12, 14, 16};
        for (int c : m.os_cores) check(allowed.count(c) == 1, "cpuset OS in mask");
        for (int c : m.gpu_cores) check(allowed.count(c) == 1, "cpuset TP in mask");
        for (int c : m.lane_cores) check(allowed.count(c) == 1, "cpuset lane in mask");
        // Non-hybrid without SMT: compact_tp shares os_cores {2}, leaving lane_cores {4..16} physically disjoint -> spin=3000
        check(!m.tp_lane_shared && m.default_spin_us == 3000 && !has_overlap(m.gpu_cores, m.lane_cores),
              "cpuset non-SMT compact_tp shares OS core (disjoint from lane)");
        // With os_reserve=0, compact_tp shares P-cores with lane -> tp_lane_shared -> spin=0
        auto m0 = qfn_cpu_build_core_map_from_topo(t, 2, 0, 0);
        check(m0.tp_lane_shared && m0.default_spin_us == 0, "cpuset os=0 shared compact_tp -> spin=0");
    }
}

static void test_heterogeneous_gpu_balance() {
    constexpr double kGrpB = 998400.0;
    constexpr double kNTot = 48.0 * 512.0 * 5.0;  // 122,880 expert groups (~122.7 GB)
    constexpr double kFixed = 6.2e9;
    constexpr double kGiB = 1073741824.0;

    // A. Symmetric 4x 24 GiB + symmetric PCIe -> exact no-op {1, 1, 1, 1}
    {
        auto r = qfn_compute_balanced_weights({25.0, 25.0, 25.0, 25.0},
                                              {23.5 * kGiB, 23.5 * kGiB, 23.5 * kGiB, 23.5 * kGiB},
                                              kFixed, kGrpB, kNTot);
        check(!r.applied && !r.pcie_asym && !r.vram_asym, "symmetric 4x24 exact no-op");
        for (double w : r.weights) check(std::fabs(w - 1.0) < 1e-9, "symmetric weights == 1.0");
    }

    // B. Asymmetric PCIe 4x 24 GiB (26.1 / 14.5 / 26.0 / 14.5 GB/s, equal VRAM) -> calibrated Zipf alpha=0.25 split
    {
        auto r = qfn_compute_balanced_weights({26.1, 14.5, 26.0, 14.5},
                                              {23.5 * kGiB, 23.5 * kGiB, 23.5 * kGiB, 23.5 * kGiB},
                                              kFixed, kGrpB, kNTot);
        check(r.applied && r.pcie_asym && !r.vram_asym, "asym PCIe 4x24 applied");
        check(r.weights[0] > r.weights[1] && r.weights[2] > r.weights[3], "fast PCIe ranks get more groups");
        check(std::fabs(r.weights[0] - r.weights[2]) < 0.01 && std::fabs(r.weights[1] - r.weights[3]) < 0.01, "paired symmetry");
        double s = 0; for (double w : r.weights) s += w;
        check(std::fabs(s - 4.0) < 1e-9, "weights normalized to ngpu");
    }

    // C. Equal VRAM 100%-resident (4x 48 GiB) with asymmetric PCIe -> exact no-op (0 cold misses!)
    {
        auto r = qfn_compute_balanced_weights({26.0, 14.0, 26.0, 14.0},
                                              {47.0 * kGiB, 47.0 * kGiB, 47.0 * kGiB, 47.0 * kGiB},
                                              kFixed, kGrpB, kNTot);
        check(!r.applied, "4x48 all-resident equal-VRAM exact no-op");
    }

    // D. Mixed VRAM (48 + 24 + 24 + 24 GiB) symmetric PCIe -> larger card takes proportionally more groups
    {
        auto r = qfn_compute_balanced_weights({25.0, 25.0, 25.0, 25.0},
                                              {47.0 * kGiB, 23.5 * kGiB, 23.5 * kGiB, 23.5 * kGiB},
                                              kFixed, kGrpB, kNTot);
        check(r.applied && r.vram_asym && !r.pcie_asym, "mixed 48+3x24 VRAM-balanced");
        check(r.weights[0] > 1.5 && r.weights[1] < 0.9 && std::fabs(r.weights[1] - r.weights[2]) < 1e-6, "48G card takes >1.5x share");
        double s = 0; for (double w : r.weights) s += w;
        check(std::fabs(s - 4.0) < 1e-9, "mixed 48+3x24 normalized");
    }

    // E. Mixed VRAM (24 + 24 + 16 + 16 GiB) partial offload -> 24G cards take more groups than 16G cards
    {
        auto r = qfn_compute_balanced_weights({25.0, 25.0, 25.0, 25.0},
                                              {23.5 * kGiB, 23.5 * kGiB, 15.5 * kGiB, 15.5 * kGiB},
                                              kFixed, kGrpB, kNTot);
        check(r.applied && r.vram_asym, "mixed 2x24+2x16 applied");
        check(r.weights[0] > r.weights[2] + 0.25, "24G cards carry >0.25 more weight than 16G cards");
    }

    // F. 3x 24 GiB headless (equal) vs desktop GPU1 holding 3 GiB display VRAM
    {
        auto rh = qfn_compute_balanced_weights({25.0, 25.0, 25.0},
                                               {23.5 * kGiB, 23.5 * kGiB, 23.5 * kGiB},
                                               kFixed, kGrpB, kNTot);
        check(!rh.applied, "3x24 headless is equal no-op");
        auto rd = qfn_compute_balanced_weights({25.0, 25.0, 25.0},
                                               {23.5 * kGiB, 20.0 * kGiB, 23.5 * kGiB},
                                               kFixed, kGrpB, kNTot);
        check(rd.applied && rd.vram_asym && rd.weights[1] < rd.weights[0], "3x24 desktop GPU1 gets fewer groups automatically");
    }
    printf("qfn_w8_topo_unit: all 6 heterogeneous GPU balance scenarios ok\n");
}

static void test_lane_math_parity() {
    // Verify INT16 vpmaddwd vs FP32 AVX2 vs portable scalar parity on a synthetic repacked W8A16 group
    constexpr size_t kGrpBytes = 998400;
    std::vector<uint8_t> grp(kGrpBytes);
    uint32_t rng = 0x12345678u;
    auto next_u32 = [&]() { rng = rng * 1664525u + 1013904223u; return rng; };

    // Fill int8 weight sections with small deterministic signed values, BF16 scales with ~1/128
    constexpr size_t kOffGS = 2 * kCpuLaneGrp * kCpuLaneH;
    constexpr size_t kOffDQ = kOffGS + 2 * kCpuLaneGrp * (kCpuLaneH / 128) * 2;
    constexpr size_t kOffDS = kOffDQ + kCpuLaneH * kCpuLaneGrp;
    for (size_t i = 0; i < kOffGS; i++) grp[i] = (uint8_t)(int8_t)((int)(next_u32() % 121) - 60);
    for (size_t i = kOffDQ; i < kOffDS; i++) grp[i] = (uint8_t)(int8_t)((int)(next_u32() % 121) - 60);
    uint16_t* gs = reinterpret_cast<uint16_t*>(grp.data() + kOffGS);
    for (size_t i = 0; i < (kOffDQ - kOffGS) / 2; i++) gs[i] = f32_to_bf16(0.005f + 0.003f * (float)(next_u32() & 15u) / 15.f);
    uint16_t* ds = reinterpret_cast<uint16_t*>(grp.data() + kOffDS);
    for (size_t i = 0; i < (kGrpBytes - kOffDS) / 2; i++) ds[i] = f32_to_bf16(0.005f + 0.003f * (float)(next_u32() & 15u) / 15.f);

    const int m = 4;
    std::vector<uint16_t> x((size_t)m * kCpuLaneH);
    for (size_t i = 0; i < x.size(); i++) x[i] = f32_to_bf16(((float)(int)(next_u32() % 2001) - 1000.f) * 0.002f);

    const uint8_t rows[3] = {0, 2, 3};
    const float wts[3] = {0.4f, 0.35f, 0.25f};
    std::vector<float> y_i16((size_t)m * kCpuLaneH), y_f32((size_t)m * kCpuLaneH), y_sc((size_t)m * kCpuLaneH);
    qfn_cpu_eval_group_test(grp.data(), x.data(), m, rows, wts, 3, y_i16.data(), 0);
    qfn_cpu_eval_group_test(grp.data(), x.data(), m, rows, wts, 3, y_f32.data(), 1);
    qfn_cpu_eval_group_test(grp.data(), x.data(), m, rows, wts, 3, y_sc.data(), 2);

    auto rel_l2 = [](const std::vector<float>& a, const std::vector<float>& b) {
        double d2 = 0.0, r2 = 0.0;
        for (size_t i = 0; i < a.size(); i++) {
            double d = (double)a[i] - (double)b[i];
            d2 += d * d;
            r2 += (double)b[i] * (double)b[i];
        }
        return r2 > 1e-12 ? std::sqrt(d2 / r2) : std::sqrt(d2);
    };
    const double e_f32 = rel_l2(y_f32, y_sc);
    const double e_i16 = rel_l2(y_i16, y_sc);
    check(e_f32 < 1e-5, "AVX2 FP32 vs scalar parity");
    check(e_i16 < 5e-4, "AVX2 INT16 vpmaddwd vs scalar parity");
    printf("qfn_w8_topo_unit: all 7 topology scenarios + math parity ok (AVX2=%d, f32_err=%.2e, i16_err=%.2e)\n",
           qfn_cpu_has_avx2() ? 1 : 0, e_f32, e_i16);
}

int main() {
    test_topologies();
    test_heterogeneous_gpu_balance();
    test_lane_math_parity();
    return 0;
}
