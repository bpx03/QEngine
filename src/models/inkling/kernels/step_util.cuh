// Inkling engine: device helpers (phase barrier, shared buffers, block sums) and the embedding norm. Lines 289-404 of src/inkling/ink.cu before the split.
// Holds: bsync_n, xbuf_h, xbuf2_h, warp_sum, warp_max, block_sum, sumT_level, block_sumW, A_embnorm, b_embnorm, k_embnorm.
// A piece of engine.cu, included there inside namespace ink after format_g15_enc.cuh; not a standalone header.
// ---------------------------------------------------------------- device kernels
__constant__ float c_e2m1[16];
__constant__ float c_e4m3[256];

// barrier over the threads of one phase body: the whole block in a kernel of its own; in the persistent step a
// 128-thread body runs on the first 128 threads of a 256-thread block (named barrier 1)
__device__ __forceinline__ void bsync_n(int) {   // every body runs as its own kernel with its own block size
    __syncthreads();
}
// one H-float shared buffer for every body that needs one (a __shared__ in one function = one allocation per kernel:
// the persistent step's bodies run one at a time and share it)
__device__ __forceinline__ float* xbuf_h() {
    __shared__ __align__(16) float buf[H];
    return buf;
}
__device__ __forceinline__ float* xbuf2_h() {   // a second one (the pair gate / up kernels)
    __shared__ __align__(16) float buf[H];
    return buf;
}
#define BSYNC(nt) bsync_n(nt)
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// block-wide sum of N values per thread (blockDim multiple of 32, <= 1024; N <= 32); red: >= 32*N + N floats.
// Warp sums, then lane i of warp 0 adds value i over the warps; everyone reads the N totals.
template <int N>
__device__ void block_sum(float (&v)[N], float* red) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
#pragma unroll
    for (int i = 0; i < N; i++) v[i] = warp_sum(v[i]);
    if (lane == 0)
#pragma unroll
        for (int i = 0; i < N; i++) red[w * N + i] = v[i];
    __syncthreads();
    if (w == 0 && lane < N) {
        float s = 0.f;
        for (int j = 0; j < nw; j++) s += red[j * N + lane];
        red[32 * N + lane] = s;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < N; i++) v[i] = red[32 * N + i];
    __syncthreads();
}

// [ink-bres-gram] transposed shuffle level: values [0, 2 Hh) -> [0, Hh), exchange with lane ^ O
template <int Hh, int O>
__device__ __forceinline__ void sumT_level(float* u, int lane) {
    const bool up = lane & O;
#pragma unroll
    for (int i = 0; i < Hh; i++) {
        const float snd = up ? u[i] : u[i + Hh], kp = up ? u[i + Hh] : u[i];
        u[i] = kp + __shfl_xor_sync(0xffffffffu, snd, O);
    }
}
// transposed block sum of N <= 32 values (P - 1 shuffles for P = pow2 >= N instead of 5 N per warp), totals only in
// warp 0 (lane i < N: value i); NW = warps (compile time)
template <int N, int NW>
__device__ __forceinline__ float block_sumW(const float (&v)[N], float* red) {
    constexpr int P = N <= 1 ? 1 : N <= 2 ? 2 : N <= 4 ? 4 : N <= 8 ? 8 : N <= 16 ? 16 : 32;
    constexpr int L = P == 1 ? 0 : P == 2 ? 1 : P == 4 ? 2 : P == 8 ? 3 : P == 16 ? 4 : 5;
    static_assert(N <= 32, "block_sumW: N <= 32");
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    float u[P];
#pragma unroll
    for (int i = 0; i < P; i++) u[i] = i < N ? v[i] : 0.f;
    if constexpr (L >= 1) sumT_level<P / 2, 16>(u, lane);
    if constexpr (L >= 2) sumT_level<P / 4, 8>(u, lane);
    if constexpr (L >= 3) sumT_level<P / 8, 4>(u, lane);
    if constexpr (L >= 4) sumT_level<P / 16, 2>(u, lane);
    if constexpr (L >= 5) sumT_level<P / 32, 1>(u, lane);
#pragma unroll
    for (int o = 16 >> L; o; o >>= 1) u[0] += __shfl_xor_sync(0xffffffffu, u[0], o);
    if ((lane & ((32 >> L) - 1)) == 0) red[w * P + (lane >> (5 - L))] = u[0];
    __syncthreads();
    float t = 0.f;
    if (w == 0 && lane < N)
#pragma unroll
        for (int j = 0; j < NW; j++) t += red[j * P + lane];
    return t;
}

// embedding rows (bf16) -> RMSNorm(embed_norm) -> fp32
struct A_embnorm {
    const bf16* rows;
    const bf16* w;
    float* out;
};
__device__ __forceinline__ void b_embnorm(const A_embnorm& A_, const dim3 bid_, const dim3 gdim_) {
    const auto& rows = A_.rows;
    const auto& w = A_.w;
    const auto& out = A_.out;

    __shared__ float red[33];
    const int t = bid_.x;
    float x[9], ss[1] = {0.f};
#pragma unroll
    for (int i = 0; i < 9; i++) {
        x[i] = __bfloat162float(rows[(size_t)t * H + threadIdx.x + 256 * i]);
        ss[0] += x[i] * x[i];
    }
    block_sum<1>(ss, red);
    const float inv = rsqrtf(ss[0] / H + 1e-6f);
#pragma unroll
    for (int i = 0; i < 9; i++) {
        const int c = threadIdx.x + 256 * i;
        out[(size_t)t * H + c] = __bfloat162float(w[c]) * (x[i] * inv);
    }
}
__global__ void __launch_bounds__(256) k_embnorm(const __grid_constant__ A_embnorm A_) { b_embnorm(A_, blockIdx, gridDim); }

