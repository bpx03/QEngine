// One card, steps of 17 to 32 rows: products in the forms of kernels/step_round.cuh ([gl15-round-shares]). A translation unit of its own (step_round.cu), so that its kernels have
// their own assembler options. Same bits as the kernels of step.cuh (tools/glimmer/round_bench.cu).
#pragma once
#include <cuda_runtime.h>

namespace gl {
struct Mat;
struct Act;
// GLIMMER_ROUND: bits 1 the first product, 2 o, 4 down at 17 to 24 rows, 8, 16, 32 the same at 25 to 32 rows; default 63 (all); 0: the kernels of step.cuh. Launches the product and returns true, or returns false: then the caller launches
// its own kernel. Only whole matrices of the text model, 17 to 32 rows, cards of at least 64 SMs
bool round_product(cudaStream_t s, int dev, int sms, const Mat& m, const Act& x, int epi, void* y, int ldy, float* amax);
}  // namespace gl
