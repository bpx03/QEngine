// Tencent Hy4-flash (HY-V4-Flash W8A16 + Engram + DFly2) N-GPU Tensor Parallel inference engine.
//
// Architecture:
//   - Arbitrary N-GPU Tensor Parallelism (1..12 GPUs, zero hardcoded GPU/CPU/RAM/VRAM counts).
//   - Supports both full-mesh P2P and no-P2P topologies (PCIe / virtualized / consumer multi-GPU).
//   - Routed W8A16 experts sharded across the 12 128-wide intermediate groups (e_inter = e_ng * 128);
//     every GPU holds an identical synchronized LFU VRAM pool (dpool) + its 1/N pinned mapped host arena
//     (or 100% VRAM residency with 0 GiB host expert RAM when all 512 experts fit in VRAM).
//   - Attention heads (DSA 32 heads, SWA 64 heads), dense L0 MLP (13824), shared experts (1536),
//     DFly2 drafter (5 layers), and lm_head vocab (120832) sharded across all N GPUs.
//   - Hybrid KV: 30 SWA layers use a 1.18 MB/layer VRAM ring + one shared 5.3 MB prefill scratch;
//     12 DSA layers use either per-card VRAM KV or ONE shared pinned mapped host-RAM KV table
//     with per-card hybrid VRAM staging (kv_stage + kv_cur, race-free).
//   - 12 DSA FlashCompressedIndexers distributed round-robin across ranks (1/N VRAM), broadcasting
//     only the compact 2048-entry top-k selection when context > 2048.
//   - Fused routed + shared expert output into 1 single AllReduce (D = 3072) per MoE layer.

#include <cuda.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include "../../common/json.h"
#include "../../common/load_safetensors.h"
#include "engine.h"
#include "exchange_comm.cuh"
#include "tier_lane.h"
#include "format_q8.h"
#include "kernels.cuh"
#include "engine_plan.h"
#include "sample.h"

#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif

namespace hy4 {

static_assert(CPU_ELAT == ELAT, "CPU_ELAT mismatch");
static_assert(CPU_GRP == 128, "CPU_GRP mismatch");
static_assert(CPU_TOPK == TOPK, "CPU_TOPK mismatch");
static_assert(CPU_NE == NE, "CPU_NE mismatch");
static_assert(CPU_MAXR == MAXR, "CPU_MAXR mismatch");
static_assert(CPU_MAX_GPUS == HY4_MAX_GPUS, "CPU_MAX_GPUS mismatch");
static_assert(CPU_CLAMP == CLAMP, "CPU_CLAMP mismatch");

using clk = std::chrono::steady_clock;
static double ms_since(clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); }
static inline unsigned cdiv(size_t a, size_t b) { return (unsigned)((a + b - 1) / b); }

static inline int dfly_target_slot(int l) {
    for (int i = 0; i < DFLY_NL; i++)
        if (DFLY_TARGETS[i] == l) return i;
    return -1;
}

static void logf_(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
static void logf_(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fflush(stderr);
}

static std::string rd_file(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    DCHECK(f.good(), "open %s", p.c_str());
    std::ostringstream s;
    s << f.rdbuf();
    return s.str();
}

static double mem_avail_gib() {
    FILE* f = fopen("/proc/meminfo", "r");
    if (!f) return -1.0;
    char k[64];
    long v = 0;
    double out = -1.0;
    while (fscanf(f, "%63s %ld kB\n", k, &v) == 2) {
        if (!strcmp(k, "MemAvailable:")) {
            out = (double)v / (1024.0 * 1024.0);
            break;
        }
    }
    fclose(f);
    return out;
}

// Role-named pieces (src/models/hy4/), included in exact original order inside namespace hy4.
#include "memory_vmm.cuh"
#include "step_launch.cuh"
#include "state.cuh"
#include "step_engram.cuh"
#include "load_util.cuh"
#include "load.cuh"
#include "attention.cuh"
#include "tier_slots.cuh"
#include "moe_prefill.cuh"
#include "moe_decode.cuh"
#include "step_layer.cuh"
#include "drafter.cuh"
#include "kv_snap.cuh"
#include "prefill.cuh"
#include "step.cuh"
#include "kv_seq.cuh"

}  // namespace hy4
