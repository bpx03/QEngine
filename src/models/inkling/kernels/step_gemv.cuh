// Inkling engine: BF16 GEMV for decode (T = 1). Lines 2281-2359 of src/inkling/ink.cu before the split.
// Holds: GemvArgs, k_gemv.
// A piece of engine.cu, included there inside namespace ink after step_fold.cuh; not a standalone header.
// ---- BF16 GEMV for decode (T = 1): y[r] = W[r] . x, a warp owns R rows; each lane keeps its K/256 16-byte x chunks
// in registers and issues all R * K/256 weight loads at once. Rows [0, r1) read x0, [r1, r2) x1, [r2, N) x2 (one
// launch for every projection of an application). Epilogues: conv (post-attention conv + state + residual, out =
// add + conv(dot)); bmax (per-block max and its row, for the head argmax).
struct GemvArgs {
    const bf16* W;
    const bf16 *x0, *x1, *x2;
    int N, r1, r2;
    float* y;
    float* cst;          // conv state (epilogue conv) or null
    const float* cw;
    const float* add;
    float* bmax;         // [gridDim.x][2] (value, row as float bits) or null
};
template <int K, int R>
__global__ void __launch_bounds__(256) k_gemv(const __grid_constant__ GemvArgs a) {
    constexpr int NC = K / 256;   // 16 B chunks per lane
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int r0 = (blockIdx.x * 8 + w) * R;
    const bf16* xp = r0 < a.r1 ? a.x0 : r0 < a.r2 ? a.x1 : a.x2;   // R divides the segment sizes
    uint4 wv[R][NC];
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
        for (int c = 0; c < NC; c++)
            if (r0 + r < a.N) wv[r][c] = *(const uint4*)(a.W + (size_t)(r0 + r) * K + (c * 32 + lane) * 8);
    uint4 xv[NC];
#pragma unroll
    for (int c = 0; c < NC; c++) xv[c] = *(const uint4*)(xp + (c * 32 + lane) * 8);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
        float s = 0.f;
#pragma unroll
        for (int c = 0; c < NC; c++) {
            const uint32_t ww[4] = {wv[r][c].x, wv[r][c].y, wv[r][c].z, wv[r][c].w};
            const uint32_t xx[4] = {xv[c].x, xv[c].y, xv[c].z, xv[c].w};
#pragma unroll
            for (int k = 0; k < 4; k++)
                s += __uint_as_float(ww[k] << 16) * __uint_as_float(xx[k] << 16) +
                     __uint_as_float(ww[k] & 0xffff0000u) * __uint_as_float(xx[k] & 0xffff0000u);
        }
        acc[r] = warp_sum(s);
    }
    __shared__ float bm[8];
    __shared__ int bi[8];
    if (lane == 0) {
        float m = -INFINITY;
        int mi = 0;
#pragma unroll
        for (int r = 0; r < R; r++) {
            const int row = r0 + r;
            if (row >= a.N) continue;
            float v = acc[r];
            if (a.cst) v = conv1(v, row, a.cst, a.cw, a.add);
            a.y[row] = v;
            if (v > m) {
                m = v;
                mi = row;
            }
        }
        bm[w] = m;
        bi[w] = mi;
    }
    if (a.bmax) {
        __syncthreads();
        if (threadIdx.x == 0) {
            float m = bm[0];
            int mi = bi[0];
            for (int j = 1; j < 8; j++)
                if (bm[j] > m) {
                    m = bm[j];
                    mi = bi[j];
                }
            a.bmax[2 * blockIdx.x] = m;
            a.bmax[2 * blockIdx.x + 1] = __int_as_float(mi);
        }
    }
}
