#pragma once
#include "../../common/idle_probe.cuh"  // [q35-idle] QE_IDLE_PROBE_SITE (empty unless QE_IDLE_PROBE)
// Flash-Next specific kernels (first version: correctness first, decode rows m <= MAXM processed together
// where rows are independent and sequentially where they are not: conv / recurrent state / indexer tail).
#include <cuda_fp8.h>
#include <cassert>
#include "../../common/drafter_lookup.h"  // lkb:: of kernels/drafter_lookup.cuh; host headers of pieces go here, not in the namespace
#include "../../common/kernels/gemv_h16.cuh"
#ifndef QE_FLASH_DEV_TU
#define QE_FLASH_DEV_TU  // [q35-int6-rev L4] the device group size (engine.h)
#endif
#include "engine.h"
#include "../../common/kernels/watchdog.cuh"
#include "../../common/kernels/fzar.cuh"  // QE_WD_POLL in the exchange waits (a stranded rank traps instead of hanging)

#ifndef FLASH_HCU_H16
#define FLASH_HCU_H16 1  // prefill HC up: fp16-accumulate MMA per 64-k group (0: fp32 accumulate)
#endif
namespace flash {

__device__ __forceinline__ float silu(float x) { return x / (1.f + __expf(-x)); }
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ unsigned fkey(float f) {  // order-preserving float -> uint (larger float, larger key)
    const unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float kfloat(unsigned k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}


template <int NT>
__device__ __forceinline__ float block_sum(float v, float* sh) {  // NT threads, sh >= 32 floats
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float r = 0.f;
    for (int i = 0; i < NT / 32; i++) r += sh[i];
    return r;
}
template <int NT>
__device__ __forceinline__ float block_max(float v, float* sh) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float r = -INFINITY;
    for (int i = 0; i < NT / 32; i++) r = fmaxf(r, sh[i]);
    return r;
}

// Topic pieces (src/models/qfn/kernels/, canonical role names), included here inside namespace flash in their
// original order, so every translation unit sees the same code as before the R4 split.
#include "kernels/attention_rope.cuh"
#include "kernels/hc.cuh"
#include "kernels/hc_proj.cuh"
#include "kernels/attention_dn.cuh"
#include "kernels/attention_qsa.cuh"
#include "kernels/exchange.cuh"
#include "kernels/kv_stream.cuh"
#include "kernels/attention_indexer.cuh"
#include "kernels/attention_indexer_live.cuh"
#include "kernels/exchange_h16.cuh"
#include "kernels/attention_qsa_prefill.cuh"
#include "kernels/attention_qsa_dec.cuh"
#ifdef QE_Q35
#include "kernels/attention_qsa_cohort.cuh"
#include "kernels/attention_index_sm86.cuh"
#endif
#include "kernels/prefill_gemm.cuh"
#include "kernels/router.cuh"
#include "kernels/moe.cuh"
#include "kernels/drafter_verify.cuh"
#include "kernels/drafter_lookup.cuh"
#include "kernels/hc_prefill.cuh"
#include "kernels/moe_prefill.cuh"

}  // namespace flash
