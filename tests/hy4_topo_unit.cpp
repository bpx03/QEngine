// Synthetic CPU topology + Q8 CPU-lane parity unit test for Hy4-flash (no GPU required).
// Covers bare-metal EPYC, flattened-L3 VM (ESXi/KVM), 1-CCD & 2-CCD Ryzen X3D,
// Intel Hybrid P+E (with and without HT), 2P Xeon/EPYC (44C-192C), high-TP (8/12 GPUs),
// and INT16 vpmaddwd vs FP32 AVX2 slice parity via hy4_cpu_slice_ref_test().
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <vector>

#include "models/hy4/tier_lane.h"

using namespace hy4;

namespace {

int g_fail = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d] (%s): ", __FILE__, __LINE__, #cond); \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            g_fail++;                                                          \
        }                                                                      \
    } while (0)

std::vector<CpuTopoEntry> make_epyc(int sockets, int ccds_per_sock, int cores_per_ccd, bool smt, bool flat_l3 = false) {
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

std::vector<CpuTopoEntry> make_intel_hybrid(int p_cores, bool p_ht, int e_cores) {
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

void check_no_dups_and_valid(const char* name, const std::vector<CpuTopoEntry>& topo, const CpuCoreMap& m,
                             bool expect_disjoint_tp) {
    std::map<int, CpuTopoEntry> by_cpu;
    for (const auto& e : topo) by_cpu[e.cpu] = e;

    std::set<int> os_s(m.os_cpus.begin(), m.os_cpus.end());
    std::set<int> tp_s(m.tp_cpus.begin(), m.tp_cpus.end());
    std::set<int> ln_s(m.lane_cpus.begin(), m.lane_cpus.end());
    CHECK(os_s.size() == m.os_cpus.size(), "%s: duplicate os_cpus", name);
    CHECK(ln_s.size() == m.lane_cpus.size(), "%s: duplicate lane_cpus", name);

    for (int c : m.os_cpus) CHECK(by_cpu.count(c) == 1, "%s: invalid os cpu %d", name, c);
    for (int c : m.tp_cpus) CHECK(by_cpu.count(c) == 1, "%s: invalid tp cpu %d", name, c);
    for (int c : m.lane_cpus) CHECK(by_cpu.count(c) == 1, "%s: invalid lane cpu %d", name, c);

    // OS and lane must never overlap
    for (int c : m.lane_cpus) CHECK(!os_s.count(c), "%s: lane overlaps os on cpu %d", name, c);

    // No two lane workers may sit on the same physical core (when allow_smt=false)
    std::set<std::pair<int, int>> lane_phys;
    for (int c : m.lane_cpus) {
        auto key = std::make_pair(by_cpu[c].pkg, by_cpu[c].core);
        CHECK(lane_phys.insert(key).second, "%s: lane double-pinned physical core (%d,%d)", name, key.first, key.second);
    }

    if (expect_disjoint_tp) {
        CHECK(!m.compact_tp, "%s: expected non-compact TP", name);
        CHECK(!m.tp_lane_shared, "%s: expected disjoint TP/lane physical cores", name);
        CHECK(tp_s.size() == m.tp_cpus.size(), "%s: duplicate tp_cpus", name);
        for (int c : m.tp_cpus) {
            CHECK(!os_s.count(c), "%s: tp overlaps os on cpu %d", name, c);
            CHECK(!ln_s.count(c), "%s: tp overlaps lane on cpu %d", name, c);
        }
    }
}

void test_epyc_64c_baremetal() {
    auto topo = make_epyc(1, 8, 8, /*smt=*/true, /*flat_l3=*/false);
    auto m = build_cpu_core_map_from_topo(topo, /*ngpu=*/4, /*req_lane_threads=*/0);
    CHECK(m.phys_cores == 64, "EPYC64: phys=%d", m.phys_cores);
    CHECK(m.sockets == 1 && m.l3_domains == 8 && !m.hybrid_intel, "EPYC64: sock=%d l3=%d", m.sockets, m.l3_domains);
    CHECK(m.os_cpus.size() == 4, "EPYC64: os=%zu", m.os_cpus.size());
    CHECK(m.tp_cpus.size() == 4, "EPYC64: tp=%zu", m.tp_cpus.size());
    CHECK(m.lane_cpus.size() == 32, "EPYC64: 1P auto-cap expected 32, got %zu", m.lane_cpus.size());
    check_no_dups_and_valid("EPYC64", topo, m, /*expect_disjoint_tp=*/true);

    // Verify lane threads stripe across all 8 CCDs (4 threads per CCD)
    std::map<int, CpuTopoEntry> by_cpu;
    for (const auto& e : topo) by_cpu[e.cpu] = e;
    std::map<int, int> per_ccd;
    for (int c : m.lane_cpus) per_ccd[by_cpu[c].l3_grp]++;
    CHECK(per_ccd.size() == 8, "EPYC64: lane only spans %zu CCDs", per_ccd.size());
    for (auto& kv : per_ccd) CHECK(kv.second == 4, "EPYC64: CCD %d got %d lane threads", kv.first, kv.second);

    // Explicit --cpu-threads=48 overrides 1P auto-cap
    auto m48 = build_cpu_core_map_from_topo(topo, 4, 48);
    CHECK(m48.lane_cpus.size() == 48, "EPYC64 req=48: got %zu", m48.lane_cpus.size());
    check_no_dups_and_valid("EPYC64-48", topo, m48, true);
}

void test_vm_flattened_l3_16c() {
    // ESXi/KVM 16c/32t VM where sysfs exposes 1 flat L3 domain
    auto topo = make_epyc(1, 2, 8, /*smt=*/true, /*flat_l3=*/true);
    auto m = build_cpu_core_map_from_topo(topo, 4, 0);
    CHECK(m.phys_cores == 16 && m.l3_domains == 0, "VM16: phys=%d l3=%d", m.phys_cores, m.l3_domains);
    CHECK(m.os_cpus.size() == 2, "VM16: os=%zu", m.os_cpus.size());
    CHECK(m.tp_cpus.size() == 4, "VM16: tp=%zu", m.tp_cpus.size());
    CHECK(m.compact_tp, "VM16: expected compact_tp on 16C/4GPU (rem_p=14 < 16)");
    CHECK(m.lane_cpus.size() == 14, "VM16: expected 14 lane physical cores, got %zu", m.lane_cpus.size());
    check_no_dups_and_valid("VM16", topo, m, false);

    // 32c/64t flattened-L3 VM -> non-compact disjoint TP + stride-8 balanced lane
    auto topo32 = make_epyc(1, 4, 8, /*smt=*/true, /*flat_l3=*/true);
    auto m32 = build_cpu_core_map_from_topo(topo32, 4, 0);
    CHECK(m32.phys_cores == 32 && m32.l3_domains == 0 && !m32.compact_tp, "VM32: bad layout");
    CHECK(m32.os_cpus.size() == 4 && m32.tp_cpus.size() == 4 && m32.lane_cpus.size() == 24,
          "VM32: os=%zu tp=%zu lane=%zu", m32.os_cpus.size(), m32.tp_cpus.size(), m32.lane_cpus.size());
    check_no_dups_and_valid("VM32", topo32, m32, true);
}

void test_ryzen_x3d_1ccd_and_2ccd() {
    // 1-CCD Ryzen 7 9800X3D (8C/16T) on 4x3090 -> compact_tp preserves 7 physical lane cores
    auto t8 = make_epyc(1, 1, 8, /*smt=*/true, /*flat_l3=*/false);
    auto m8 = build_cpu_core_map_from_topo(t8, 4, 0);
    CHECK(m8.phys_cores == 8 && m8.l3_domains == 1 && m8.compact_tp && m8.tp_lane_shared,
          "9800X3D: compact_tp + tp_lane_shared expected");
    CHECK(m8.os_cpus.size() == 1 && m8.tp_cpus.size() == 4 && m8.lane_cpus.size() == 7,
          "9800X3D: os=%zu tp=%zu lane=%zu", m8.os_cpus.size(), m8.tp_cpus.size(), m8.lane_cpus.size());
    check_no_dups_and_valid("9800X3D", t8, m8, false);

    // 2-CCD Ryzen 9 9950X3D (16C/32T) on 4x3090 -> compact_tp preserves 14 physical lane cores across both CCDs
    auto t16 = make_epyc(1, 2, 8, /*smt=*/true, /*flat_l3=*/false);
    auto m16 = build_cpu_core_map_from_topo(t16, 4, 0);
    CHECK(m16.phys_cores == 16 && m16.l3_domains == 2 && m16.compact_tp, "9950X3D: layout");
    CHECK(m16.os_cpus.size() == 2 && m16.tp_cpus.size() == 4 && m16.lane_cpus.size() == 14,
          "9950X3D: os=%zu tp=%zu lane=%zu", m16.os_cpus.size(), m16.tp_cpus.size(), m16.lane_cpus.size());
    check_no_dups_and_valid("9950X3D", t16, m16, false);

    std::map<int, CpuTopoEntry> by_cpu;
    for (const auto& e : t16) by_cpu[e.cpu] = e;
    int ccd0 = 0, ccd1 = 0;
    for (int c : m16.lane_cpus) (by_cpu[c].l3_grp == 0 ? ccd0 : ccd1)++;
    CHECK(ccd0 == 7 && ccd1 == 7, "9950X3D: uneven CCD split %d/%d", ccd0, ccd1);
}

void test_intel_hybrid_ht_and_noht() {
    // Intel i9-14900K: 8P/16T + 16E = 32 logical, 24 physical
    auto t14 = make_intel_hybrid(8, /*p_ht=*/true, 16);
    std::map<int, CpuTopoEntry> by14;
    for (const auto& e : t14) by14[e.cpu] = e;

    auto m14 = build_cpu_core_map_from_topo(t14, 4, 0, -1, /*allow_ecores=*/false, /*allow_smt=*/false);
    CHECK(m14.hybrid_intel && m14.p_cores == 8 && m14.e_cores == 16 && m14.phys_cores == 24,
          "14900K: hybrid=%d p=%d e=%d", m14.hybrid_intel, m14.p_cores, m14.e_cores);
    CHECK(m14.os_cpus.size() == 2 && m14.tp_cpus.size() == 4 && m14.lane_cpus.size() == 8,
          "14900K: os=%zu tp=%zu lane=%zu", m14.os_cpus.size(), m14.tp_cpus.size(), m14.lane_cpus.size());
    for (int c : m14.os_cpus) CHECK(by14[c].is_atom, "14900K: OS cpu %d should be E-core", c);
    for (int c : m14.tp_cpus) CHECK(!by14[c].is_atom, "14900K: TP cpu %d must NEVER be E-core", c);
    for (int c : m14.lane_cpus) CHECK(!by14[c].is_atom, "14900K: lane cpu %d must not be E-core by default", c);
    check_no_dups_and_valid("14900K", t14, m14, false);

    // Opt-in HY4_CPU_ECORES=1 unlocks remaining 14 E-cores into lane (8P + 14E = 22)
    auto m14e = build_cpu_core_map_from_topo(t14, 4, 0, -1, /*allow_ecores=*/true, /*allow_smt=*/false);
    CHECK(m14e.lane_cpus.size() == 22, "14900K allow_ecores: expected 22, got %zu", m14e.lane_cpus.size());
    check_no_dups_and_valid("14900K-ecores", t14, m14e, false);

    // Intel Core Ultra 9 285K (Arrow Lake): 8P (no HT) + 16E = 24 logical
    auto t285 = make_intel_hybrid(8, /*p_ht=*/false, 16);
    std::map<int, CpuTopoEntry> by285;
    for (const auto& e : t285) by285[e.cpu] = e;
    auto m285 = build_cpu_core_map_from_topo(t285, 4, 0, -1, /*allow_ecores=*/false, /*allow_smt=*/false);
    CHECK(m285.hybrid_intel && m285.p_cores == 8 && m285.e_cores == 16 && m285.compact_tp && m285.tp_lane_shared,
          "285K/270K: expected compact_tp + tp_lane_shared (auto spin_us=0)");
    for (int c : m285.os_cpus) CHECK(by285[c].is_atom, "285K: OS cpu %d should be E-core", c);
    for (int c : m285.tp_cpus) CHECK(!by285[c].is_atom, "285K: TP cpu %d must NEVER be E-core", c);
    for (int c : m285.lane_cpus) CHECK(!by285[c].is_atom, "285K: lane cpu %d must be P-core", c);
    CHECK(m285.lane_cpus.size() == 8 && m285.tp_cpus.size() == 4, "285K: tp=%zu lane=%zu",
          m285.tp_cpus.size(), m285.lane_cpus.size());
    check_no_dups_and_valid("285K", t285, m285, false);
}

void test_2p_xeon_and_epyc_servers() {
    // 2P Xeon 44C/88T (2 sockets x 22C, 1 L3 per socket)
    auto tx = make_epyc(2, 1, 22, /*smt=*/true, /*flat_l3=*/false);
    auto mx = build_cpu_core_map_from_topo(tx, 4, 0);
    CHECK(mx.sockets == 2 && mx.phys_cores == 44 && mx.l3_domains == 2, "2P-Xeon44: topo");
    CHECK(mx.os_cpus.size() == 4 && mx.tp_cpus.size() == 4 && mx.lane_cpus.size() == 36,
          "2P-Xeon44: os=%zu tp=%zu lane=%zu", mx.os_cpus.size(), mx.tp_cpus.size(), mx.lane_cpus.size());
    check_no_dups_and_valid("2P-Xeon44", tx, mx, true);

    // 2P EPYC 192C/384T (2 sockets x 12 CCDs x 8C) -> 2P auto-cap = 48 across both sockets
    auto te = make_epyc(2, 12, 8, /*smt=*/true, /*flat_l3=*/false);
    auto me = build_cpu_core_map_from_topo(te, 8, 0);
    CHECK(me.sockets == 2 && me.phys_cores == 192 && me.l3_domains == 24, "2P-EPYC192: topo");
    CHECK(me.os_cpus.size() == 4 && me.tp_cpus.size() == 8 && me.lane_cpus.size() == 48,
          "2P-EPYC192: os=%zu tp=%zu lane=%zu", me.os_cpus.size(), me.tp_cpus.size(), me.lane_cpus.size());
    check_no_dups_and_valid("2P-EPYC192", te, me, true);

    std::map<int, CpuTopoEntry> by_e;
    for (const auto& e : te) by_e[e.cpu] = e;
    int s0 = 0, s1 = 0;
    for (int c : me.lane_cpus) (by_e[c].pkg == 0 ? s0 : s1)++;
    CHECK(s0 == 24 && s1 == 24, "2P-EPYC192: socket balance expected 24/24, got %d/%d", s0, s1);

    // High-TP (12 GPUs) + os_reserve=0 + allow_smt=true on 16C/32T
    auto t16 = make_epyc(1, 2, 8, /*smt=*/true, /*flat_l3=*/false);
    auto m12 = build_cpu_core_map_from_topo(t16, 12, 0, /*os_reserve=*/0, false, /*allow_smt=*/true);
    CHECK(m12.os_cpus.empty() && m12.tp_cpus.size() == 12 && !m12.lane_cpus.empty(),
          "12GPU: os=%zu tp=%zu lane=%zu", m12.os_cpus.size(), m12.tp_cpus.size(), m12.lane_cpus.size());
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}

void test_cpu_lane_i16_vs_fp32_parity() {
    // Deterministic PRNG for synthetic Q8 expert slice (ng=3 -> inter_r=384, matching TP=4 slice!)
    uint64_t rng = 0x517cc1b727220a95ULL;
    auto next_u32 = [&]() -> uint32_t {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return (uint32_t)(rng >> 32);
    };
    auto next_f = [&]() -> float { return ((int32_t)(next_u32() & 0xFFFF) - 32768) / 32768.0f; };

    const int ng = 3;
    const int inter_r = ng * CPU_GRP;
    const size_t sl_gu_s = (size_t)2 * inter_r * CPU_ELAT;
    const size_t sl_dn_q = sl_gu_s + (size_t)2 * inter_r * (CPU_ELAT / 128) * 2;
    const size_t sl_dn_s = sl_dn_q + (size_t)CPU_ELAT * inter_r;
    const size_t sl_bytes = sl_dn_s + (size_t)CPU_ELAT * (inter_r / 128) * 2;

    std::vector<char> slab(sl_bytes);
    // Fill Q8 weights (signed int8 in [-127, 127]) and small BF16 scales
    for (size_t i = 0; i < sl_gu_s; i++) slab[i] = (char)((int)(next_u32() % 255) - 127);
    for (size_t i = sl_dn_q; i < sl_dn_s; i++) slab[i] = (char)((int)(next_u32() % 255) - 127);
    for (size_t off = sl_gu_s; off < sl_dn_q; off += 2) {
        uint16_t s = f32_to_bf16(0.002f * (0.5f + std::fabs(next_f())));
        memcpy(&slab[off], &s, 2);
    }
    for (size_t off = sl_dn_s; off < sl_bytes; off += 2) {
        uint16_t s = f32_to_bf16(0.002f * (0.5f + std::fabs(next_f())));
        memcpy(&slab[off], &s, 2);
    }

    const int cnt = 2;
    std::vector<uint16_t> xl((size_t)cnt * CPU_ELAT);
    for (size_t i = 0; i < xl.size(); i++) xl[i] = f32_to_bf16(next_f());
    const float wts[2] = {0.37f, 0.21f};

    std::vector<float> out_i16((size_t)cnt * CPU_ELAT, 0.f);
    std::vector<float> out_f32((size_t)cnt * CPU_ELAT, 0.f);
    std::vector<float> out_i16_2((size_t)cnt * CPU_ELAT, 0.f);

    hy4_cpu_slice_ref_test(slab.data(), ng, sl_gu_s, sl_dn_q, sl_dn_s, xl.data(), wts, cnt, out_i16.data(), false);
    hy4_cpu_slice_ref_test(slab.data(), ng, sl_gu_s, sl_dn_q, sl_dn_s, xl.data(), wts, cnt, out_f32.data(), true);
    hy4_cpu_slice_ref_test(slab.data(), ng, sl_gu_s, sl_dn_q, sl_dn_s, xl.data(), wts, cnt, out_i16_2.data(), false);

    float max_abs = 0.f, max_mag = 0.f;
    for (size_t i = 0; i < out_i16.size(); i++) {
        CHECK(std::isfinite(out_i16[i]) && std::isfinite(out_f32[i]), "non-finite output at %zu", i);
        CHECK(out_i16[i] == out_i16_2[i], "non-deterministic INT16 output at %zu", i);
        max_abs = std::max(max_abs, std::fabs(out_i16[i] - out_f32[i]));
        max_mag = std::max(max_mag, std::fabs(out_f32[i]));
    }
    const float rel = max_mag > 1e-6f ? (max_abs / max_mag) : max_abs;
    CHECK(max_mag > 1e-5f, "unexpected near-zero reference output max_mag=%g", max_mag);
    CHECK(rel < 1e-2f, "INT16 vs FP32 parity too loose: max_abs=%g max_mag=%g rel=%g", max_abs, max_mag, rel);
    printf("hy4_topo_unit: CPU slice INT16 vs FP32 parity OK (avx2=%d, max_abs=%.3e, max_mag=%.3e, rel=%.3e)\n",
           cpu_has_avx2_fma_f16c() ? 1 : 0, max_abs, max_mag, rel);

    // Verify Hy4CpuLane::init honors default_spin_us=0 (auto-selected when tp_lane_shared=true)
    if (!getenv("HY4_CPU_SPIN_US")) {
        Hy4CpuLane lane;
        lane.init({0, 1}, 4, 384, /*default_spin_us=*/0);
        CHECK(lane.active() && lane.spin_us() == 0, "expected default_spin_us=0, got %d", lane.spin_us());
        lane.destroy();
    }
}

}  // namespace

int main() {
    test_epyc_64c_baremetal();
    test_vm_flattened_l3_16c();
    test_ryzen_x3d_1ccd_and_2ccd();
    test_intel_hybrid_ht_and_noht();
    test_2p_xeon_and_epyc_servers();
    test_cpu_lane_i16_vs_fp32_parity();
    if (g_fail) {
        fprintf(stderr, "hy4_topo_unit: FAILED (%d assertions)\n", g_fail);
        return 1;
    }
    printf("hy4_topo_unit: ALL PASSED\n");
    return 0;
}
