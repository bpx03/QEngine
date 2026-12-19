// gpt-oss-120b engine (M2): the single-TU umbrella of the role pieces. See engine.h, AGENTS.md and
//.
#include "engine.h"
#include "kernels.cuh"
#include "kernels/sample_head.cuh"   // [srv-gptoss-capi] sampled decode head
#include "kernels/drafter_dflash.cuh"   // [gptoss-r15-dflash] block drafter kernels

#include <cublas_v2.h>
#include <fcntl.h>
#include <fstream>
#include <iterator>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <array>   // [srv-gptoss-capi]
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>   // [srv-gptoss-capi]

namespace gptoss {

// Every failure is an exception (no abort): the C API turns it into NULL / -1 / 0, gptoss_run prints it.
[[noreturn]] static void fail(const char* file, int line, const char* fmt, ...) {
    char b[1024];
    int n = snprintf(b, sizeof b, "gptoss: ");
    va_list ap;
    va_start(ap, fmt);
    n += vsnprintf(b + n, sizeof b - n, fmt, ap);
    va_end(ap);
    if (n < (int)sizeof b) snprintf(b + n, sizeof b - n, " (%s:%d)", file, line);
    throw std::runtime_error(b);
}
#define GCHECK(cond, ...)                              \
    do {                                               \
        if (!(cond)) fail(__FILE__, __LINE__, __VA_ARGS__); \
    } while (0)
#define CU(x)                                                                             \
    do {                                                                                  \
        cudaError_t e__ = (x);                                                            \
        if (e__ != cudaSuccess) fail(__FILE__, __LINE__, "CUDA error: %s", cudaGetErrorString(e__)); \
    } while (0)
#define CB(x)                                                                         \
    do {                                                                              \
        cublasStatus_t s__ = (x);                                                     \
        if (s__ != CUBLAS_STATUS_SUCCESS) fail(__FILE__, __LINE__, "cuBLAS error %d", (int)s__); \
    } while (0)

static int test_env(const char* k) {   // [gptoss-rel1] test hooks (fault injection); 0 when unset
    const char* v = getenv(k);
    return v && *v ? atoi(v) : 0;
}
// [gptoss-rel3-pin] pinned host memory that may fail under host-RAM pressure: false (error cleared) instead of a throw.
// Test hook GPTOSS_TEST_PIN_FAIL (bit mask): 1 the no-P2P prefill lane staging, 8 that of the last card only (after the
// others were pinned), 2 the first try of the prefill chunk staging, 4 every try of the row / ring copy staging
static bool pin_try(void** p, size_t nb, unsigned flags, int test_bit) {
    *p = nullptr;
    if (test_env("GPTOSS_TEST_PIN_FAIL") & test_bit) return false;
    if (cudaHostAlloc(p, nb, flags) == cudaSuccess) return true;
    cudaGetLastError();
    *p = nullptr;
    return false;
}
using clk = std::chrono::steady_clock;
static double secs(clk::time_point a) { return std::chrono::duration<double>(clk::now() - a).count(); }
static inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#else
    std::this_thread::yield();
#endif
}

// Role pieces (src/models/gptoss/), included here inside namespace gptoss in their original order: the compiler
// sees the old token stream. Old line -> new: tools/path_map.py line.
#include "load_index.cuh"
#include "moe_prefill.cuh"
#include "state.cuh"
#include "load.cuh"
#include "step_launch.cuh"
#include "prefill.cuh"
#include "load_build.cuh"
#include "capi_hooks.cuh"
#include "drafter_dflash.cuh"      // [gptoss-r15-dflash] loader, passes, Engine::draft_*
#include "step.cuh"
}  // namespace gptoss
