#pragma once
// DSV4 M1 GPU kernels. Numerics follow tools/dsv4/dsv4_model.py (DeepSeek kernel.py semantics): every FP8 / FP4
// weight linear quantizes its input to FP8 e4m3 per 32 with a power-of-two scale; weights dequantize exactly; math
// fp32. Built WITHOUT --use_fast_math (exp / division / rsqrt as IEEE as the reference needs).
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "engine.h"
#include "format_kvpack.h"   // [dsv4-kvpack]

namespace dsv4 {

// Topic pieces (kernels/: canonical role names; arch/: DSV4-only), included here in their original order
// inside namespace dsv4, so every translation unit sees the same code as before the R5 split.
#include "kernels/format.cuh"
#include "kernels/format_gemv.cuh"
#include "kernels/format_deq.cuh"
#include "kernels/hc.cuh"
#include "kernels/attention.cuh"
#include "kernels/attention_prefill.cuh"
#include "kernels/attention_indexer.cuh"
#include "kernels/router.cuh"
#include "kernels/moe.cuh"
#include "arch/engram.cuh"
#include "kernels/head.cuh"
#include "kernels/steer_hc.cuh"
#include "kernels/drafter.cuh"
#include "kernels/attention_indexer_score.cuh"
}  // namespace dsv4

// Global namespace, as before the split: the multi-card exchange kernels.
#include "kernels/exchange.cuh"
