// DSV4 M1 engine: load, placement, prefill (layer-major over the chunk) and decode (c = 1). See engine.h.
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/ioctl.h>
#include <linux/fiemap.h>
#include <linux/fs.h>
#include <linux/io_uring.h>
#include <unistd.h>
#include <immintrin.h>
#include <cerrno>

#include <algorithm>
#include <cstdarg>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <condition_variable>
#include <functional>
#include <map>
#include <set>
#include <array>
#include <cublasLt.h>
#include <cuda.h>   // [dsv4-ctx-lazy] VMM types only (the entry points are resolved at run time, no -lcuda)
#include <tuple>
#include <type_traits>
#include <initializer_list>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>

#include "../../common/json.h"
#include "../../common/load_safetensors.h"
#include "engine.h"
#include "tier_lane.h"
#include "kernels.cuh"
#include "format_m23.h"
#include "kernels/format_gguf.cuh"   // R16 [dsv4-gguf-iq]
#include "kernels/format_gguf_fx.cuh"   // [dsv4-pf2-fx]
#include "kernels/format_gguf_fxl.cuh"  // [dsv4-pf10-fxl]
#include "kernels/format_gguf_gq8_pack.cuh"   // [d14-200-i2a-wire] (opt-in DSV4_GQ8)
#include "tier_seed.h"         // [d14-200-seedtier] (DSV4_SEEDTIER, default on)
#include "tier_seed_cuda.h"    // [d14-200-seedtier] the W13 stream order (shared with tests/test_seedtier_gpu.cu)
#include <deque>
#include <thread>
#include "kernels/tier_link.cuh"       // [d14-200-i1-link] link lane kernels + tier_link.h (opt-in DSV4_LINKLANE; tier_link_engine.h below)
#include "kernels/drafter_i8.cuh"  // R22 [dsv4-r22-dmoe8]
#include "sample.h"  // release prep [dsv4-rel-sample]
#include "format_gguf_iq.h"
#include "ds4_vision_store.h"   // [dsv4-vision] the Maya v1.2.22 ViT (namespace maya::ds4) + the QEngine store adapter (strata::ds4)
#include "load_gguf.h"
#include "format_gguf_xfmt.h"   // [d14-200-ud-types] gg_layer_fmt
#include "tier_sparse.h"   // [d14-200-s1t7-wire]
#include "memory_guard.h"  // [dsv4-vram-headroom]
#include <cuda_profiler_api.h>
#include <nvtx3/nvToolsExt.h>
#include "../../common/qe_ledger.h"   // [r3-ledger] QE_LEDGER=<path>: the DPROF points feed the shared step ledger

namespace dsv4 {

using clk = std::chrono::steady_clock;
static double ms_since(clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); }
static inline unsigned cdiv(size_t a, size_t b) { return (unsigned)((a + b - 1) / b); }
constexpr int GS = 1 << 16;   // R9: global slot id = card * GS + slot index on that card
static inline int gs_card(int g) { return g / GS; }
static inline int gs_idx(int g) { return g % GS; }
struct DevGuard {             // current device = d for the scope (launches / event records on another card's streams)
    int prev = -1;
    explicit DevGuard(int d) {
        DCK(cudaGetDevice(&prev));
        if (prev != d) DCK(cudaSetDevice(d));
        else prev = -1;
    }
    ~DevGuard() {
        if (prev >= 0) DCK(cudaSetDevice(prev));
    }
};
static void logf_(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
static void logf_(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fflush(stderr);
}

// Topic pieces (src/models/dsv4/, canonical role names), included here inside namespace dsv4 in their
// original order: the compiler sees the old token stream.
#include "state.cuh"
#include "step_launch.cuh"
#include "load_util.cuh"
#include "load.cuh"
#include "tier.cuh"
#include "kv.cuh"
#include "step_engram.cuh"
#include "attention.cuh"
#include "tier_plan.cuh"
#include "moe_prefill.cuh"
#include "tier_slots.cuh"
#include "moe_decode.cuh"
#include "step_layer.cuh"
#include "step_graph.cuh"
#include "head.cuh"
#include "memory_borrow.cuh"
#include "prefill.cuh"
#include "drafter.cuh"
#include "kv_seq.cuh"
#include "memory_guard.cuh"
#include "drafter_spec.cuh"
#include "step.cuh"
}  // namespace dsv4
