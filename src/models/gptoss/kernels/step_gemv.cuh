// gpt-oss kernels: dense GEMV (decode). Lines 495-514 of src/gptoss/gptoss_kernels.cuh before the split.
// Holds: k_gemv.
// A piece of kernels.cuh, included there inside namespace gptoss after exchange_ar.cuh; not a standalone header.
// ---------------------------------------------------------------- dense GEMV (decode)
// out[row] = W[row] . x + bias[row]; W bf16 [N][K] row-major, x bf16 [K]; 8 rows per block, one warp per row
// RW rows per warp one after another: fewer blocks, so the input is staged into shared memory RW times less often
template <int RW>
// R input rows x[r] (stride ldx) -> out[r] (stride ldo): the weight row is walked once per input row (from L1 after
// the first), with the same arithmetic for every row.
__global__ void __launch_bounds__(256) k_gemv(const bf16* W, int N, int K, const bf16* x, const bf16* bias, float* out,
                                              int R, int ldx, int ldo) {
    const int row0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * RW, lane = threadIdx.x & 31;
#pragma unroll
    for (int i = 0; i < RW; i++) {
        const int row = row0 + i;
        if (row >= N) return;
        for (int rr = 0; rr < R; rr++) {
            const float acc = row_dot(W + (size_t)row * K, x + (size_t)rr * ldx, K, lane);
            if (lane == 0) out[(size_t)rr * ldo + row] = acc + (bias ? bf2f(bias[row]) : 0.f);
        }
    }
}

