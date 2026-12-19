// gpt-oss kernels: router logits GEMV and the warp top-4 of the decode step. Lines 515-574 of src/gptoss/gptoss_kernels.cuh before the split.
// Holds: k_router, top4_warp.
// A piece of kernels.cuh, included there inside namespace gptoss after step_gemv.cuh; not a standalone header.
// Router logits: block = one of the 128 rows, each warp takes 360 of its 2880 weights (2 loads deep instead of 12)
__global__ void __launch_bounds__(256) k_router(const bf16* W, const bf16* x, const bf16* bias, float* out) {
    __shared__ float red[8];
    x += (size_t)blockIdx.y * 2880;   // row of the step
    out += (size_t)blockIdx.y * 128;
    const int row = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bf16* wr = W + (size_t)row * 2880 + warp * 360;
    const bf16* xr = x + warp * 360;
    float acc = 0.f;
    for (int u = lane; u < 45; u += 32) acc += dot8(*(const uint4*)(wr + u * 8), *(const uint4*)(xr + u * 8));
    acc = warp_sum(acc);
    if (lane == 0) red[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int k = 0; k < 8; k++) s += red[k];
        out[row] = s + bf2f(bias[row]);
    }
}

// top-4 of the 128 router logits inside one warp (lane l holds logits 4l .. 4l+3), same rule as k_top4: ties go to
// the lowest index, softmax over the 4. Every lane returns the same result. Used by the selector block of k_ar1 (computing it
// in every gate_up block was slower, registry [gptoss-m3-top4fuse]).
__device__ __forceinline__ void top4_warp(const float* lg, int lane, int* ids, float* w) {
    const float4 v4 = *(const float4*)(lg + 4 * lane);
    float v[4] = {v4.x, v4.y, v4.z, v4.w};
    float tv[4];
#pragma unroll
    for (int r = 0; r < 4; r++) {
        float val = v[0];
        int idx = 4 * lane;
#pragma unroll
        for (int j = 1; j < 4; j++)
            if (v[j] > val) {
                val = v[j];
                idx = 4 * lane + j;
            }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, val, o);
            const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
            if (ov > val || (ov == val && oi < idx)) {
                val = ov;
                idx = oi;
            }
        }
        tv[r] = val;
        ids[r] = idx;
        if ((idx >> 2) == lane) v[idx & 3] = NEG_INF;
    }
    float e[4], sum = 0.f;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        e[k] = expf(tv[k] - tv[0]);
        sum += e[k];
    }
#pragma unroll
    for (int k = 0; k < 4; k++) w[k] = e[k] / sum;
}

