// What the two kinds of device files share: engine.cu (the host code, and the kernels that do not depend on the number of cards) and engine_cards1.cu .. engine_cards4.cu (those that do, one file for each number of
// cards: engine_cards.cuh). Included once by each of them.
#pragma once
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
#include "memory_start.h"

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

// Puts every kernel of the device file that has the kernel `any` on the card now (engine.cu, and the engine_cardsN.cu of the start's number of cards: about 40 MB, 0.1 s). Else the driver loads each one at its first use and waits for the card then: behind a card that hangs the host would stand in
// that call, where nobody watches (await() and the decode loop do), until the server's hang monitor ends the process. Only our own: CUDA_MODULE_LOADING=EAGER would load all of PyTorch's, too
template <class K> static void preload_kernels(K* any) {
    cudaKernel_t k;
    CUlibrary lib;
    unsigned n = 0;
    int bad = cudaGetKernel(&k, any);
    auto ok = [&](CUresult x) { if (!bad) bad = x; return !bad; };
    if (!bad && ok(cuKernelGetLibrary(&lib, k)) && ok(cuLibraryGetKernelCount(&n, lib))) {
        std::vector<CUkernel> v(n);
        if (ok(cuLibraryEnumerateKernels(v.data(), n, lib))) for (CUkernel q : v) { CUfunction f; if (!ok(cuKernelGetFunction(&f, q))) break; }
    }
    if (!bad) return;                                      // only a help: without it the driver loads each one at its first use, as before
    cudaGetLastError();
    fprintf(stderr, "mistral5: WARNING not all GPU programs could be loaded at the start (driver error %d; 2: no GPU memory left, QE_RESERVE_GB keeps more free): they load at their first use\n", bad);
}

#include "kernels_base.cuh"
#include "step_rank.cuh"
#include "state.cuh"
#include "prefill_run.cuh"
std::unique_ptr<Engine::Impl> cards_new1(const Config& c), cards_new2(const Config& c), cards_new3(const Config& c), cards_new4(const Config& c);   // engine_cardsN.cu: the engine with the kernels for N cards
}  // namespace m5
