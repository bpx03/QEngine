// GLM decode step: activation steering kernel of a sub-block write. Lines 385-424 of src/glm/glm_step.cu before the split.
// Holds: k_steer_w.
// A piece of step.cu, included there inside namespace glm after tier_admit.cuh; not a standalone header.
// [glm-steer] activation steering of one sub-block write y = a[row] (T rows, grid T, 256 threads, 4 float4 per thread),
// block blk of layer l, by the selection sel = (vec, mode, lo, hi, scale bits) of the rows' sequence (device memory:
// read at run time, so a step graph serves every selection): project (mode 1) y -= s (y . w) w (w = sqrt(alpha) d;
// the block sum in a fixed order: deterministic, the same on every card), add (mode 0, the MLP / MoE write only)
// y += s w (w = alpha v). Off (vec -1) or l outside lo..hi: nothing written.
__global__ void __launch_bounds__(256) k_steer_w(float* a, const float* __restrict__ stw, const int* __restrict__ sel, int l,
                                                 int blk) {
    const int vec = sel[0], mode = sel[1];
    if (vec < 0 || l < sel[2] || l > sel[3] || (mode == 0 && blk != 1)) return;
    const float sc = __int_as_float(sel[4]);
    constexpr int NK = H / 4 / 256;
    static_assert(H % 1024 == 0, "k_steer_w: whole float4 per thread");
    __shared__ float red[8];
    const int tid = threadIdx.x;
    float4* v4 = reinterpret_cast<float4*>(a + (size_t)blockIdx.x * H);
    const float4* w4 = reinterpret_cast<const float4*>(stw + (((size_t)vec * 2 + mode) * NL + l) * H);
    float4 x[NK], w[NK];
#pragma unroll
    for (int k = 0; k < NK; k++) { x[k] = v4[tid + 256 * k]; w[k] = w4[tid + 256 * k]; }
    float c = sc;
    if (mode == 1) {
        float d = 0.f;
#pragma unroll
        for (int k = 0; k < NK; k++) d += x[k].x * w[k].x + x[k].y * w[k].y + x[k].z * w[k].z + x[k].w * w[k].w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        if ((tid & 31) == 0) red[tid >> 5] = d;
        __syncthreads();
        float t = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) t += red[i];
        c = -sc * t;
    }
#pragma unroll
    for (int k = 0; k < NK; k++) {
        x[k].x += c * w[k].x; x[k].y += c * w[k].y; x[k].z += c * w[k].z; x[k].w += c * w[k].w;
        v4[tid + 256 * k] = x[k];
    }
}

