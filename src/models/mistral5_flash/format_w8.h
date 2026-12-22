// W8A16 trunk weights: INT8 [N][K] row-major with one BF16 scale per 128-element group along K: s = amax/127
// rounded up to BF16, q = round-to-nearest-even of w / s (|q| <= 127), quantized at load from the BF16 checkpoint.
#pragma once
#include "engine.h"
namespace m5 {
constexpr int W8G = 128;
void k_w8_quant(const bf16* w, int N, int K, int8_t* q, bf16* s, cudaStream_t st);
// y[m][n] = sum_g s[n][g] * sum_{k in g} q[n][k] * x[m][k]  (+ beta * y), M <= 8; exact int8 products, FP32 sums
void k_w8_gemv(const bf16* x, int ldx, const int8_t* q, const bf16* s, int N, int K, float* y, int ldy, int M, float beta, cudaStream_t st);
// BF16 hi/lo split of q*s for the prefill GEMMs: part 0 = bf16(q*s), part 1 = bf16(q*s - hi); hi + lo = q*s to ~2^-17
void k_w8_dequant(const int8_t* q, const bf16* s, int N, int K, int part, bf16* out, cudaStream_t st);
void k_w8_to_frag(const int8_t* src, int N, int K, int8_t* dst, cudaStream_t st);  // dst: ceil16(N) x K bytes
void k_w8_mma(const bf16* x, int ldx, const int8_t* qf, const bf16* s, int N, int K, float* y, int ldy, int M, float beta, cudaStream_t st);
void k_w8_set_v2(bool on);
void k_w8_set_split(int s);  // M5_W8_SPLIT: blocks per 16-row tile (split K) for GEMVs of <= 128 tiles  // M5_W8_MMA2 (default on): multi-warp tiles with the next group in flight
void k_w8_dequant_frag(const int8_t* qf, const bf16* s, int N, int K, int part, bf16* out, cudaStream_t st);
void k_bf_gemv(const bf16* x, int ldx, const bf16* wt, int N, int K, float* y, int ldy, int M, float beta, cudaStream_t st);
}  // namespace m5
