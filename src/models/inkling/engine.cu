// Inkling 2 Mini (thinkingmachines/Inkling-2-Mini) on ONE RTX 3090: text-only engine, official checkpoint precision.
// Experts read bit-exact from the shipped NVFP4 (layers 0-19) / MXFP8 (20-23) bytes; everything else BF16 weights with
// FP32 math, FP32 residual stream, BF16 K/V cache. Step log:.
//
// Model (from the HF reference modeling_inkling2_loop.py):
//   24 layers, loop layers 6-17 run 3 passes (48 layer applications per token); block attention residuals over
//   blocks of 6 layers; passes 2-3 restart from the pre-loop state and mix in 4 messages per loop layer from the
//   previous pass (message gates); local layers sliding 1024, full layers 5/11/17/23; K/V short convs (dynamic taps on
//   full layers); post-attention / post-MoE short convs; relative position bias from 16-dim per-head states; per-token
//   sink logit; sigmoid output gate; MoE 128 experts top-8 sigmoid router, softcapped SwiGLU.
#include "engine.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <array>
#include <functional>
#include <future>
#include <system_error>
#include <numeric>
#include <tuple>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "../../common/json.h"
#include "kernels/prefill.cuh"   // prefill kernels ([ink-pf-*])
#include "exchange_plan.h"   // [ink-tp-plan] TP-N planner + SPMD runtime
// [dyn-slots-r4] P2 (src/common/memory_vmm.h): reserved ranges whose chunks are mapped on demand (the lazy ring sets and the pool
// rows they trade with). Its CUDA_CHECK / CHECK land here: an exception as every Inkling CUDA error (the C API then ends
// the process with code 75 on a sticky error). Hidden: never bound by another engine's library in the same process.
#include "../../common/memory_vmm.h"
#include "../../common/kv_slots.h"
__attribute__((visibility("hidden"))) void qe_fatal_cuda(int err, const char* file, int line) {
    char b[512];
    snprintf(b, sizeof b, "inkling: CUDA error: %s (%s:%d)", cudaGetErrorString((cudaError_t)err), file, line);
    throw std::runtime_error(b);
}
__attribute__((visibility("hidden"))) void qe_fatal_check() { throw std::runtime_error("inkling: VMM range check failed"); }

namespace ink {
static std::chrono::steady_clock::time_point g_hts[8];   // [ink-n4-hosthop] INK_BSDBG host timestamps (rank 0)
static inline void hts(int i) { g_hts[i] = std::chrono::steady_clock::now(); }

[[noreturn]] void fail(const char* file, int line, const char* fmt, ...) {
    char b[1024];
    int n = snprintf(b, sizeof b, "inkling: ");
    va_list ap;
    va_start(ap, fmt);
    n += vsnprintf(b + n, sizeof b - n, fmt, ap);
    va_end(ap);
    if (n < (int)sizeof b) snprintf(b + n, sizeof b - n, " (%s:%d)", file, line);
    throw std::runtime_error(b);
}
#define ICHECK(c, ...)                                   \
    do {                                                 \
        if (!(c)) fail(__FILE__, __LINE__, __VA_ARGS__); \
    } while (0)
#define CU(x)                                                                                        \
    do {                                                                                             \
        cudaError_t e__ = (x);                                                                       \
        if (e__ != cudaSuccess) fail(__FILE__, __LINE__, "CUDA error: %s", cudaGetErrorString(e__)); \
    } while (0)
#define CB(x)                                                                                    \
    do {                                                                                         \
        cublasStatus_t s__ = (x);                                                                \
        if (s__ != CUBLAS_STATUS_SUCCESS) fail(__FILE__, __LINE__, "cuBLAS error %d", (int)s__); \
    } while (0)

typedef __nv_bfloat16 bf16;

// Role pieces (src/models/inkling/; kernels/ = device code, *.inc = members of Engine::Impl), included here in
// their original order: the compiler sees the old ink.cu token stream (old line -> new: tools/path_map.py line).
#include "load_tensors.cuh"
#include "format_g15_enc.cuh"
#include "kernels/step_util.cuh"
#include "kernels/exchange_push.cuh"   // [ink-tpf-ppush] TP producer push + the receive-only collective
#include "kernels/hc_bres.cuh"
#include "kernels/hc_gate.cuh"
#include "kernels/attention_prep.cuh"
#include "kernels/steer_write.cuh"
#include "kernels/attention.cuh"
#include "kernels/router.cuh"
#include "kernels/step_fold.cuh"
#include "kernels/step_gemv.cuh"
#include "kernels/format_g15.cuh"
#include "kernels/head_argmax.cuh"
#include "kernels/moe_gu.cuh"
#include "kernels/moe_dn.cuh"
#include "kernels/moe_tcx.cuh"   // [ink-tp-tcx]
#include "kernels/moe_dn8.cuh"
#include "kernels/head.cuh"
#include "kernels/step_rows.cuh"
#include "kernels/drafter.cuh"
#include "kernels/format_g15_tc.cuh"
#include "kernels/exchange_ar.cuh"   // [ink-tp-dec1] TP-N all-reduce
#include "kernels/sample_head.cuh"   // [ink-samp-dev] filtered sampling in the head
#include "kernels/attention_tb.cuh"
#include "kernels/attention_tc3.cuh"
#include "kernels/attention_tb3.cuh"

#include "state.cuh"
struct Engine::Impl {
    Opts o;
    File f;
    // [ink-tp-dec1] TP-N rank (tpc null: the one-card engine, unchanged)
    TpCtx* tpc = nullptr;
    TpShard sh;
    bool tps = false;          // this rank holds a part (not the whole model): the TP forms + collectives
    int dev = 0;
    float *WOP = nullptr, *MOP = nullptr;   // partial rows of the two collectives of an application [MROW][H]
    unsigned* tstep = nullptr;              // push: step counter (tags)
    uint4* trw = nullptr;                   // push: receive words [TP_SLOTS][N][MROW][TPW]
    // [ink-tp-r2-fmt] QE_TP_CHK=n: xor hashes of every collective's sum [256] (xor-accumulated over calls), compared
    // across the ranks every n calls; any mismatch is a fatal error (stress gate of the 16 B word format)
    unsigned* tchk = nullptr;
    long long tchk_every = getenv("QE_TP_CHK") ? atoll(getenv("QE_TP_CHK")) : 0, tchk_calls = 0, tchk_cmp = 0;
    unsigned tchk_h[256];
    cudaEvent_t tev[TP_SLOTS] = {};         // direct: partial ready, per slot
    int nkvA() const { return tps ? sh.nkv() : NKV; }
    bool pcP(int T, const Layer& y) const { return T <= pcq && tps && pfx && !vR && y.pcok; }   // [ink-pf3-qkv] the TP prefill rows' P is in the compact layout
    int kv0A() const { return tps ? sh.kv0 : 0; }
#include "exchange_tp.inc"
#include "kv_pool.inc"
#include "sample_filter.inc"
#include "step_views.inc"
#include "drafter_policy.inc"
#include "prefill_impl.inc"   // prefill path ([ink-pf-*])
#include "load_upload.inc"
#include "load_tp.inc"
#include "load.inc"
#include "memory.inc"
#include "drafter.inc"
#include "step_ops.inc"
#include "step_layer.inc"
#include "step_verify.inc"
#include "step.inc"
#include "kv_slots.inc"
#include "step_rows.inc"
};

#include "exchange_tp_engine.cuh"
#include "step_api.cuh"
}  // namespace ink
#include "capi_hooks.cuh"
