// DSV4 kernels: activation steering on the hc streams ([dsv4-steer], src/common/steer.h).
// Holds: k_steer, k_steer_post.
// Piece of kernels.cuh (R5 split), included in namespace dsv4 after kernels/head.cuh; not standalone.
// ---------------------------------------------------------------- [dsv4-steer] activation steering (src/common/steer.h)
// v = h[row][stream] (h [rows][hc][D]; hc = 1: one vector per row, e.g. the attention output). project (mode 1):
// v -= sc (v . w) w (w = sqrt(alpha) unit direction; the block sum in a fixed order: deterministic); add (mode 0):
// v += sc w (w = alpha v). Grid (rows, hc), 256 threads, 5 float4 per thread (D = 5120). Launched only where the
// active sequence is steered: an unsteered pass runs the unchanged kernel sequence.
__global__ void __launch_bounds__(256) k_steer(float* h, int hc, const float* __restrict__ w, float sc, int mode) {
    __shared__ float red[8];
    constexpr int NK = D / 4 / 256;
    static_assert(D % 1024 == 0, "k_steer: 5 float4 per thread");
    const int tid = threadIdx.x;
    float4* v4 = (float4*)(h + ((size_t)blockIdx.x * hc + blockIdx.y) * D);
    const float4* w4 = (const float4*)w;
    float4 a[NK], b[NK];
#pragma unroll
    for (int m = 0; m < NK; m++) { a[m] = v4[tid + 256 * m]; b[m] = w4[tid + 256 * m]; }
    float c = sc;
    if (mode == 1) {
        float s = 0.f;
#pragma unroll
        for (int m = 0; m < NK; m++) s += a[m].x * b[m].x + a[m].y * b[m].y + a[m].z * b[m].z + a[m].w * b[m].w;
        s = warp_sum(s);
        if ((tid & 31) == 0) red[tid >> 5] = s;
        __syncthreads();
        float t = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) t += red[i];
        c = -sc * t;
    }
#pragma unroll
    for (int m = 0; m < NK; m++) {
        a[m].x += c * b[m].x; a[m].y += c * b[m].y; a[m].z += c * b[m].z; a[m].w += c * b[m].w;
        v4[tid + 256 * m] = a[m];
    }
}

// [dsv4-steer] the projection of a sub-block output that the post already added: h[row][k] -= post[row][k] sc (out . w) w
// (= h_k = post_k (out - sc (out . w) w) + comb^T h, the post of the projected output; out = the FFN output the post
// read, which the fused MoE combine also writes). Grid rows, 256 threads.
__global__ void __launch_bounds__(256) k_steer_post(float* h, const float* __restrict__ out, const float* __restrict__ post,
                                                    const float* __restrict__ w, float sc) {
    __shared__ float red[8];
    constexpr int NK = D / 4 / 256;
    const int tid = threadIdx.x, r = blockIdx.x;
    const float4* o4 = (const float4*)(out + (size_t)r * D);
    const float4* w4 = (const float4*)w;
    float4 b[NK];
    float s = 0.f;
#pragma unroll
    for (int m = 0; m < NK; m++) {
        const float4 a = o4[tid + 256 * m];
        b[m] = w4[tid + 256 * m];
        s += a.x * b[m].x + a.y * b[m].y + a.z * b[m].z + a.w * b[m].w;
    }
    s = warp_sum(s);
    if ((tid & 31) == 0) red[tid >> 5] = s;
    __syncthreads();
    float t = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) t += red[i];
    const float c = sc * t;
#pragma unroll
    for (int k = 0; k < HC; k++) {
        const float ck = post[r * HC + k] * c;
        float4* h4 = (float4*)(h + ((size_t)r * HC + k) * D);
#pragma unroll
        for (int m = 0; m < NK; m++) {
            float4 x = h4[tid + 256 * m];
            x.x -= ck * b[m].x; x.y -= ck * b[m].y; x.z -= ck * b[m].z; x.w -= ck * b[m].w;
            h4[tid + 256 * m] = x;
        }
    }
}

