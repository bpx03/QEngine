// GLM-5.3-Flash engine: loader, per-card workers, forward (see engine.h)
#include "engine.h"
#include "tier_lane.h"

#include <immintrin.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <dlfcn.h>
#include <algorithm>

#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <mutex>

#include "../../common/env.h"
#include "../../common/json.h"
#include "../../common/load_safetensors.h"
#include "kernels.h"
#include "../../common/kernels/watchdog.cuh"

namespace glm {

static inline double glm_us_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count();
}
static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
// issue #44: a cuBLAS failure after a trapped kernel (watchdog timeout) is the context's sticky CUDA error: report it as
// one (qe_fatal_cuda prints the watchdog record and exits 75) instead of a bare cuBLAS status. cudaStreamQuery does not
// block; a healthy context returns success / not ready and the cuBLAS check fails as before.
#define CUBLAS_CHECK(x)                                                              \
    do {                                                                             \
        cublasStatus_t s__ = (x);                                                    \
        if (s__ != CUBLAS_STATUS_SUCCESS) {                                          \
            const cudaError_t e__ = cudaStreamQuery(0);                              \
            if (e__ != cudaSuccess && e__ != cudaErrorNotReady) { /* review L1: keep the cuBLAS status (a capture error is no trap) */ \
                fprintf(stderr, "cublas %d at %s:%d\n", (int)s__, __FILE__, __LINE__); qe_fatal_cuda(e__, __FILE__, __LINE__); } \
        }                                                                            \
        CHECK(s__ == CUBLAS_STATUS_SUCCESS, "cublas %d at %s:%d", (int)s__, __FILE__, __LINE__); \
    } while (0)

// Role pieces (src/models/glm/), included here inside namespace glm in their original order: the compiler sees
// the old glm.cu token stream (old line -> new: tools/path_map.py line).
#include "load_util.cuh"
#include "load_worker.cuh"
#include "memory_acts.cuh"
#include "step_ops.cuh"
#include "attention_kda.cuh"
#include "attention_mla.cuh"
#include "moe.cuh"
#include "exchange_ce.cuh"
#include "prefill_owner.cuh"
#include "load.cuh"
#include "prefill.cuh"
}  // namespace glm
