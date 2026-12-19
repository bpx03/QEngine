// GLM kernels: MLP / MoE: router (top-k, routing bias, router GEMV). Lines 2381-2466 of src/glm/glm_kernels.cu before the split.
// Holds: route_row, set_tau_all, k_route, route, k_rgemv, k_rsum, router_dec.
// A piece of kernels.cu, included there inside namespace glm after attention_indexer_tc.cuh; not a standalone header.
// ---------------------------------------------------------------- MLP / MoE

// sigmoid router: top-8 by score + bias, weights = normalised scores * 2.5 ; one warp per token
__device__ __forceinline__ void route_row(const float* lrow, const float* bias, int* ids, float* wts, int t, int ln);
// round 17 gate (GLM_TAU_ALL=1, off): a residency-independent skip, every pick with weight < tau * RSF gets weight 0
__device__ float g_tau_all = 0.f;
void set_tau_all(float v) { CUDA_CHECK(cudaMemcpyToSymbol(g_tau_all, &v, sizeof v)); }
__global__ void k_route(const float* logits, const float* bias, int* ids, float* wts, int T) {
    const int t = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), ln = threadIdx.x & 31;
    if (t >= T) return;
    route_row(logits + (size_t)t * NE, bias, ids, wts, t, ln);
}
__device__ __forceinline__ void route_row(const float* lrow, const float* bias, int* ids, float* wts, int t, int ln) {
    float s[9], c[9];
#pragma unroll
    for (int j = 0; j < 9; j++) {
        const int e = ln + 32 * j;
        s[j] = sigm(lrow[e]);
        c[j] = s[j] + bias[e];
    }
    float sw = 0.f, myw = 0.f;  // lane k keeps the k-th pick (no runtime-indexed local arrays: no stack frame)
    int myi = 0;
#pragma unroll
    for (int k = 0; k < TOPK; k++) {
        float bv = -FLT_MAX;
        int bi = 1 << 30, bj = -1;
#pragma unroll
        for (int j = 0; j < 9; j++)
            if (c[j] > bv) { bv = c[j]; bi = ln + 32 * j; bj = j; }
        float wv = bj >= 0 ? s[bj] : 0.f;
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            const float ow = __shfl_xor_sync(0xffffffffu, wv, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; wv = ow; }
        }
        if (ln == k) { myi = bi; myw = wv; }
        sw += wv;
#pragma unroll
        for (int j = 0; j < 9; j++)
            if (ln + 32 * j == bi) c[j] = -FLT_MAX;
    }
    if (ln < TOPK) {
        ids[t * TOPK + ln] = myi;
        const float w = myw / (sw + 1e-20f) * RSF;
        wts[t * TOPK + ln] = w < g_tau_all ? 0.f : w;
    }
}
void route(const float* logits, const float* bias, int* ids, float* wts, int T, cudaStream_t st) {
    k_route<<<(T + 7) / 8, 256, 0, st>>>(logits, bias, ids, wts, T);
}
// decode router (T <= 4 rows): fp32 GEMV, warp per (expert, K chunk of 512), all loads of a lane in one round;
// partials [RKS][T][288], summed in a fixed order by k_route_ks
constexpr int RKS = 8;
__global__ void __launch_bounds__(256) k_rgemv(const float* W, const float* x, int T, float* part) {
    const int e = blockIdx.x * 8 + (threadIdx.x >> 5), ln = threadIdx.x & 31, ks = blockIdx.y;
    const float4* w = reinterpret_cast<const float4*>(W + (size_t)e * H + ks * (H / RKS));
    float4 v[4];
#pragma unroll
    for (int u = 0; u < 4; u++) v[u] = __ldg(w + ln + 32 * u);
    for (int t = 0; t < T; t++) {
        const float4* xv = reinterpret_cast<const float4*>(x + (size_t)t * H + ks * (H / RKS));
        float a = 0.f;
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const float4 b = xv[ln + 32 * u];
            a += v[u].x * b.x + v[u].y * b.y + v[u].z * b.z + v[u].w * b.w;
        }
        for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (ln == 0) part[((size_t)ks * T + t) * NE + e] = a;
    }
}
__global__ void k_rsum(const float* part, int T, float* lg) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * NE) return;
    float s = 0.f;
#pragma unroll
    for (int q = 0; q < RKS; q++) s += part[(size_t)q * T * NE + i];
    lg[i] = s;
}
void router_dec(const float* W, const float* x, int T, float* part, float* lg, cudaStream_t st) {
    k_rgemv<<<dim3(NE / 8, RKS), 256, 0, st>>>(W, x, T, part);
    k_rsum<<<(T * NE + 255) / 256, 256, 0, st>>>(part, T, lg);
}

// gu [T][2 n] (gate | up) -> bf16 silu(min(g, 10)) * clamp(u, -10, 10) [T][n]
