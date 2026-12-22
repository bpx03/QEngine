#pragma once
// N-GPU Tensor Parallel sharding plan for Hy4-flash (W8A16 + Engram + DFly2).
// Zero hardcoded GPU, CPU, RAM, or VRAM counts: supports any ngpu in [1 .. NGRP (=12)],
// both P2P and no-P2P topologies, and optional HY4_TP_GROUPS override for heterogeneous GPUs.
#include "engine.h"

#include <cstddef>

namespace hy4 {

constexpr int HY4_MAX_GPUS = 16;

struct Hy4RankPlan {
    int rank = 0;
    int dev = 0;

    // Attention heads: DSA (NH = 32) and SWA (SWA_NH = 64)
    int dsa_h0 = 0, dsa_h1 = 0, dsa_nh = 0;
    int swa_h0 = 0, swa_h1 = 0, swa_nh = 0;

    // Routed experts: shard of NGRP = 12 groups (GRP = 128 cols each, INTER = 1536)
    int e_g0 = 0, e_ng = 0, e_inter = 0;
    size_t sl_gu_s = 0;    // byte offset of gate_up scales inside this rank's Q8 slice slab
    size_t sl_dn_q = 0;    // byte offset of down codes
    size_t sl_dn_s = 0;    // byte offset of down scales
    size_t sl_bytes = 0;   // total bytes of one expert's slice on this rank (== e_ng * GRP_BYTES)

    // Shared expert intermediate shard (matches routed groups: multiple of 128)
    int sh_i0 = 0, sh_inter = 0;

    // Dense layer 0 MLP intermediate shard (DINTER = 13824 = 108 * 128)
    int d_i0 = 0, d_inter = 0;

    // DFly2 drafter MLP intermediate shard (9216 = 72 * 128) and hidden_correction shard (3072 = 24 * 128)
    int dfly_i0 = 0, dfly_inter = 0;
    int dfly_hc_i0 = 0, dfly_hc_inter = 0;

    // Vocab-parallel lm_head rows (V = 120832, aligned to 8 rows/block)
    int v0 = 0, v1 = 0, vr = 0;
};

struct Hy4Plan {
    int ngpu = 1;
    bool p2p = false;            // true iff full-mesh P2P access between every pair of GPUs is enabled
    int hw_threads = 1;          // detected logical CPUs (std::thread::hardware_concurrency)
    Hy4RankPlan r[HY4_MAX_GPUS];
    int idx_owner[NL] = {};      // DSA indexer owner rank (0..ngpu-1), or -1 on SWA layers
    int dsa_rank_count[HY4_MAX_GPUS] = {};
};

// Build a balanced (or HY4_TP_GROUPS-customized) TP plan for visible CUDA devices [0 .. ngpu-1].
// Probes and enables full-mesh P2P when available (unless HY4_NOP2P=1).
Hy4Plan build_tp_plan(int ngpu, const int* devs = nullptr);

// Log a concise summary of the TP plan to stderr.
void print_tp_plan(const Hy4Plan& p);

}  // namespace hy4
