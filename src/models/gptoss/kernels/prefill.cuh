// gpt-oss kernels: prefill (T rows), simple and correct. Lines 2385-2426 of src/gptoss/gptoss_kernels.cuh before the split.
// Holds: k_qkv_rows, k_ring_copy.
// A piece of kernels.cuh, included there inside namespace gptoss after head.cuh; not a standalone header.
// ================================================================ prefill (T rows), simple and correct
// rows of the GEMM output Y [T][nrows] (q | k | v): bias, RoPE at pos0 + t, q -> Qf fp32, k / v -> bf16 rows krow0 + t
__global__ void k_qkv_rows(const float* Y, const bf16* bias, int T, int nq, int kvn, int pos0, const float* invf,
                           float att, float* Qf, bf16* Kd, bf16* Vd, int krow0) {
    const int nh = nq + 2 * kvn;
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)T * nh * 32) return;
    const int t = (int)(i / (nh * 32)), pr = (int)(i % (nh * 32));
    const int head = pr >> 5, d = pr & 31;
    const int r0 = head * 64 + d, r1 = r0 + 32;
    const float* y = Y + (size_t)t * nh * 64;
    float a = y[r0] + bf2f(bias[r0]), b = y[r1] + bf2f(bias[r1]);
    if (head < nq + kvn) {
        const float fr = (float)(pos0 + t) * invf[d];
        const float c = cosf(fr) * att, s = sinf(fr) * att;
        const float x1 = a * c - b * s, x2 = b * c + a * s;
        a = x1;
        b = x2;
    }
    if (head < nq) {
        Qf[(size_t)t * nq * 64 + r0] = a;
        Qf[(size_t)t * nq * 64 + r1] = b;
        return;
    }
    const bool isk = head < nq + kvn;
    bf16* dst = (isk ? Kd : Vd) + ((size_t)(krow0 + t) * kvn + (head - nq - (isk ? 0 : kvn))) * 64;
    dst[d] = __float2bfloat16_rn(a);
    dst[d + 32] = __float2bfloat16_rn(b);
}
// copies n K/V rows [kvn][64] between a ring (row = pos & 255) and contiguous rows; dir 0: ring -> rows, 1: rows -> ring
__global__ void k_ring_copy(bf16* ring, bf16* rows, int kvn, int pos_first, int n, int dir) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;   // 16 B units
    const int per = kvn * 8;
    if (i >= (size_t)n * per) return;
    const int r = (int)(i / per), u = (int)(i % per);
    uint4* a = (uint4*)(ring + (size_t)((pos_first + r) & 255) * kvn * 64) + u;
    uint4* b = (uint4*)(rows + (size_t)r * kvn * 64) + u;
    if (dir)
        *a = *b;
    else
        *b = *a;
}
