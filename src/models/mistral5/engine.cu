// Mistral 5 Nano engine: the single device TU. Pieces are included in a fixed order inside namespace m5; they are not
// standalone headers. See AGENTS.md.
#include "engine.h"
#include "../../common/vram_free.h"
#include "step_plan.h"
#include "sample_rule.h"
#include "sample_pick.h"
#include "kv_split.h"
#include "kv_plan.h"
#include "moe_heat.h"
#include "moe_promote.h"
#include "moe_cold.h"
#include "moe_place.h"
#include "memory_one.h"
#include "moe_swap.h"
#include "moe_stage.h"
#include "moe_lane.h"
#include "moe_lane_step.h"
#include "moe_lane_words.h"
#include "moe_lane_pick.h"
#include "load_pins.h"
#include "load_own_plan.h"
#include "exchange_comm.h"
#if M5_NG == 4
#include "memory_start.h"
#endif

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <type_traits>

#include "../../common/load_safetensors.h"
#include "../../common/memory_budget.h"
#include "../../common/memory_host.h"
#include "../../common/memory_vmm.h"
#include "../../common/img_table.h"
#include "../../common/vram_reserve.h"

#include <sys/mman.h>
#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#endif

// The fatal paths of the common headers (memory_vmm.h, img_table.h: CUDA_CHECK, CHECK). This engine has no device watchdog (kernels/watchdog.cu):
// they throw like MCHECK, and the server library treats it as a stopped card (capi_srv.h)
[[noreturn]] void qe_fatal_cuda(int err, const char* file, int line) {
    char b[512];
    snprintf(b, sizeof b, "mistral5: CUDA: %s (%s:%d)", cudaGetErrorString((cudaError_t)err), file, line);
    throw std::runtime_error(b);
}
[[noreturn]] void qe_fatal_check() { throw std::runtime_error("mistral5: a check of a common header failed (the line before)"); }

namespace m5 {

[[noreturn]] static void fail(const char* file, int line, const char* fmt, ...) {
    char b[1024];
    int n = snprintf(b, sizeof b, "mistral5: ");
    va_list ap;
    va_start(ap, fmt);
    n += vsnprintf(b + n, sizeof b - n, fmt, ap);
    va_end(ap);
    if (n < (int)sizeof b) snprintf(b + n, sizeof b - n, " (%s:%d)", file, line);
    throw std::runtime_error(b);
}
#define MCHECK(cond, ...) do { if (!(cond)) fail(__FILE__, __LINE__, __VA_ARGS__); } while (0)
#define CU(x) do { const cudaError_t e__ = (x); if (e__ != cudaSuccess) fail(__FILE__, __LINE__, "CUDA: %s", cudaGetErrorString(e__)); } while (0)
static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
// f(0..n-1) on n threads; the first exception is rethrown
static void par(int n, const std::function<void(int)>& f) {
#ifdef M5_SERIAL                                          // for ncu, which does not survive the loader's threads
    for (int i = 0; i < n; i++) f(i);
    return;
#endif
    std::vector<std::thread> th;
    std::exception_ptr err;
    std::mutex mu;
    for (int i = 0; i < n; i++) th.emplace_back([&, i] { try { f(i); } catch (...) { std::lock_guard<std::mutex> l(mu); if (!err) err = std::current_exception(); } });
    for (auto& t : th) t.join();
    if (err) std::rethrow_exception(err);
}

#include "kernels.cuh"
#include "exchange_hop.cuh"
#include "step_rank.cuh"
#include "state.cuh"
#include "load.cuh"
#include "load_place.cuh"
#include "moe_placer.cuh"
#include "step_pool.cuh"
#include "load_own.cuh"
#include "step_split.cuh"
#include "step_launch.cuh"
#include "step_lane.cuh"
#include "step_sample.cuh"
#include "step_rows.cuh"
#include "step_mtp_stat.cuh"
#include "step_mtp.cuh"
#include "step_batch.cuh"
#include "prefill.cuh"
#include "moe_promote.cuh"
#include "prefill_stage.cuh"
#include "prefill_lane.cuh"
#include "step_uneven.cuh"
#include "step_steer.cuh"
#include "step_taps.cuh"
#include "step_vram.cuh"
#include "step.cuh"
#include "step_profile.cuh"
#include "step_check.cuh"
#include "prefill_check.cuh"
#include "step_fault.cuh"
#include "step_rows_check.cuh"
#include "step_batch_check.cuh"
#include "step_mtp_check.cuh"
#include "step_sample_check.cuh"
#include "step_steer_check.cuh"

}  // namespace m5
