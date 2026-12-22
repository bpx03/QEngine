#pragma once
// HY4 M1 GPU kernels. Numerics follow tools/hy4/hy4_model.py (DeepSeek kernel.py semantics): every FP8 / FP4
// weight linear quantizes its input to FP8 e4m3 per 32 with a power-of-two scale; weights dequantize exactly; math
// fp32. Built WITHOUT --use_fast_math (exp / division / rsqrt as IEEE as the reference needs).
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "engine.h"

namespace hy4 {

// Kernel pieces (src/models/hy4/kernels/ + arch/engram.cuh), included in original order inside namespace hy4.
#include "kernels/format.cuh"
#include "kernels/hc.cuh"
#include "kernels/attention.cuh"
#include "kernels/attention_prefill.cuh"
#include "kernels/attention_indexer.cuh"
#include "kernels/router.cuh"
#include "kernels/moe.cuh"
#include "arch/engram.cuh"
#include "kernels/drafter.cuh"
#include "kernels/attention_indexer_hy4.cuh"
#include "kernels/drafter_dfly2.cuh"
#include "kernels/moe_tp.cuh"
#include "kernels/moe_prefill.cuh"

}  // namespace hy4

#include "kernels/exchange.cuh"
