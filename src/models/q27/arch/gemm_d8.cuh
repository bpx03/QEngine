// [q27-rows] W4A8 decode GEMM for batched steps of 17..64 rows (gemm_d8.cu). Own header: gemv.cuh is part of the GEMM
// tuning-table key (QE_GEMM_SRC_HASH), so declarations there would retune the prefill GEMMs.
#pragma once

#include "../../../common/kernels/gemv.cuh"

// shape / rows supported
bool gemm_d8_ok(const W4& w, int t);
// [q27-r64] most rows of one call (QE_D8_MAX, default 64; QE_DEC_D8=0 switches d8 off)
int gemm_d8_max_rows();
// [review M1] blocks of the launch for a device grid of dev_grid blocks: clamped to the work units (tests/d8_unit.cpp)
int gemm_d8_launch_grid(int dev_grid, const W4& w);
// the device's workspaces (call outside a graph capture)
void gemm_d8_prepare();
// x bf16 [t][ldx] quantized into the device workspace, then the GEMM: y fp32 [t][ldy], GLU: the bf16 act [t][ldy]
void gemm_d8(const W4& w, const bf16* x, int ldx, float* y, int ldy, int t, cudaStream_t st);
// the two halves: packed int8 x [t][k] + records (sx, -M sx) [k / 64][64][2]
void gemm_d8_quant(const bf16* x, int ldx, int k, int t, int8_t* xq, float* xs, cudaStream_t st);
void gemm_d8_run(const W4& w, const int8_t* xq, const float* xs, int t, float* y, int ldy, cudaStream_t st,
                 int8_t* gq = nullptr, float* gs = nullptr);
// the GLU int8 hand-off is dropped (a non-d8 matmul ran in between)
void gemm_d8_drop();
// every NT runs on the same grid (head4: a row's screen values then depend only on the row)
bool gemm_d8_uniform();
// [review H1] true when x is the act buffer the last d8 GLU wrote (bf16 only, no XH copy); clears the mark
bool gemm_d8_take_glu(const void* x);
