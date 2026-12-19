// Decode / verify step of the GLM engine (m <= MR rows: the last token + drafts), c = 1. Routing and the expert plan on
// the device; cold experts handed to the host through mapped memory. The host coordinator (one thread) decides per cold
// expert: admit (read-through: a GPU kernel on every card copies its contiguous slice from the pinned host copy into a
// cache slot, then computes it from the slot; the bytes cross DRAM once) or CPU lane (host cores, result added on rank
// 0). TinyLFU admission with hysteresis, capped admissions per step. Kernels wait on sequence words in mapped memory, so a
// step is one CUDA graph per card; KDA states of the verify rows are snapshots, committed after acceptance.
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <random>
#include <unordered_map>
#include <cuda_profiler_api.h>

#include "../../common/env.h"
#include "engine.h"
#include "tier_lane.h"
#include "kernels.h"

namespace glm {

#define CUBLAS_CHECK_(x)                                                                          \
    do {                                                                                          \
        cublasStatus_t s__ = (x);                                                                 \
        if (s__ != CUBLAS_STATUS_SUCCESS) { /* issue #44: a sticky CUDA error (trap) -> qe_fatal_cuda (glm.cu) */ \
            const cudaError_t e__ = cudaStreamQuery(0);                                           \
            if (e__ != cudaSuccess && e__ != cudaErrorNotReady) { /* review L1: keep the cuBLAS status (a capture error is no trap) */ \
                fprintf(stderr, "cublas %d at %s:%d\n", (int)s__, __FILE__, __LINE__); qe_fatal_cuda(e__, __FILE__, __LINE__); } \
        }                                                                                         \
        CHECK(s__ == CUBLAS_STATUS_SUCCESS, "cublas %d at %s:%d", (int)s__, __FILE__, __LINE__); \
    } while (0)

__device__ __forceinline__ unsigned ld_vol(const volatile unsigned* p) { return *p; }

__global__ void k_seq_inc(unsigned* seq) { *seq += 1; }
__global__ void k_stamp(unsigned long long* d) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    *(volatile unsigned long long*)d = t;
}
__global__ void k_pos_add(int* p, const int* a) { *p += *a; }
__global__ void k_count(const int* ids, int n, unsigned long long* cnt) {
    if ((int)threadIdx.x < n) atomicAdd(cnt + ids[threadIdx.x], 1ull);
}

__device__ void set_job(XJob& J, const char* slab, const SliceL& sl, int s) {
    const char* b = slab + (size_t)s * sl.bytes;
    J.x.gq = (const int*)(b + sl.gq); J.x.uq = (const int*)(b + sl.uq); J.x.dq = (const int*)(b + sl.dq);
    J.x.gs = (const __half*)(b + sl.gs); J.x.us = (const __half*)(b + sl.us); J.x.ds = (const __half*)(b + sl.ds);
    J.x.ld = sl.ni; J.x.c0 = 0; J.x.r0 = 0; J.x.host = false;
}

// Role pieces (kernels/ = device code), included here inside namespace glm in their original order: the compiler
// sees the old glm_step.cu token stream (old line -> new: tools/path_map.py line).
#include "kernels/tier_admit.cuh"
#include "kernels/steer_step.cuh"
#include "step_layer.cuh"
#include "drafter_chain.cuh"
#include "step_spec.cuh"
#include "step_release.cuh"
#include "sample.cuh"
#include "memory_lend.cuh"
#include "tier_coord.cuh"
}  // namespace glm
