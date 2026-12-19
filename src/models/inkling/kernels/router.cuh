// Inkling engine: router logits and top-8. Lines 1977-2040 of src/inkling/ink.cu before the split.
// Holds: k_rlog, k_topk.
// A piece of engine.cu, included there inside namespace ink after attention.cuh; not a standalone header.
// router logits: grid (NE/8, T), warp -> expert; sigmoid scores -> sc [T][NE]
__global__ void __launch_bounds__(256) k_rlog(const float* x, const bf16* W, float* sc) {
    const int t = blockIdx.y, lane = threadIdx.x & 31, e = blockIdx.x * 8 + (threadIdx.x >> 5);
    const bf16* row = W + (size_t)e * H;
    const float* xs = x + (size_t)t * H;
    float s = 0.f;
    for (int c = lane * 8; c < H; c += 256) {
        const uint4 wv = *(const uint4*)(row + c);
        const float4 a = *(const float4*)(xs + c), b = *(const float4*)(xs + c + 4);
        s += __uint_as_float(wv.x << 16) * a.x + __uint_as_float(wv.x & 0xffff0000u) * a.y +
             __uint_as_float(wv.y << 16) * a.z + __uint_as_float(wv.y & 0xffff0000u) * a.w +
             __uint_as_float(wv.z << 16) * b.x + __uint_as_float(wv.z & 0xffff0000u) * b.y +
             __uint_as_float(wv.w << 16) * b.z + __uint_as_float(wv.w & 0xffff0000u) * b.w;
    }
    s = warp_sum(s);
    if (lane == 0) sc[(size_t)t * NE + e] = 1.f / (1.f + expf(-s));
}
// top-8 of score + bias (ties: lower index), weights = score / sum * 8. one warp per token.
__global__ void __launch_bounds__(32) k_topk(const float* sc, const float* bias, int* ids, float* wts) {
    const int t = blockIdx.x, lane = threadIdx.x;
    float s[4], v[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        s[j] = sc[(size_t)t * NE + lane + 32 * j];
        v[j] = s[j] + bias[lane + 32 * j];
    }
    float sum = 0.f, mine = 0.f;
    int myid = 0;
    for (int k = 0; k < TOPK; k++) {
        float bv = -INFINITY;
        int bi = 1 << 30;
#pragma unroll
        for (int j = 0; j < 4; j++)
            if (v[j] > bv) {
                bv = v[j];
                bi = lane + 32 * j;
            }
        for (int o = 16; o; o >>= 1) {
            const float v2 = __shfl_xor_sync(0xffffffffu, bv, o);
            const int i2 = __shfl_xor_sync(0xffffffffu, bi, o);
            if (v2 > bv || (v2 == bv && i2 < bi)) {
                bv = v2;
                bi = i2;
            }
        }
        const int bj = (bi >> 5) & 3;
        const float sl = bj == 0 ? s[0] : bj == 1 ? s[1] : bj == 2 ? s[2] : s[3];
        const float sb = __shfl_sync(0xffffffffu, sl, bi & 31);
        sum += sb;
        if (lane == k) {
            mine = sb;
            myid = bi;
        }
#pragma unroll
        for (int j = 0; j < 4; j++)
            if (bi == lane + 32 * j) v[j] = -INFINITY;
    }
    if (lane < TOPK) {
        ids[t * TOPK + lane] = myid;
        wts[t * TOPK + lane] = mine / (sum + 1e-20f) * ROUTE_SCALE;
    }
}


