// k_quant: bf16 rows -> int8 rows, one scale per token (the spec's formula), sums of 256 columns.
// arch: public (kernel benches in tools/glimmer)
#pragma once
#include "format.cuh"

namespace gl {
// ---- activations: one block per row, 16 columns per thread. PRE: the largest value is known (written by the producer)
template <bool PRE> __global__ void k_quant(const bf16* __restrict__ x, int K, int8_t* __restrict__ xq, float* __restrict__ xs, int ldt, float* __restrict__ amax, float* __restrict__ zero, int T = 1 << 30, const Warm warm = {} /* by the blocks from T on */) {
    __shared__ float mx[13];
    if (blockIdx.x >= T) { warm_up(warm, blockIdx.x - T, gridDim.x - T, reinterpret_cast<uint32_t*>(mx)); return; }
    const int tok = blockIdx.x, tid = threadIdx.x, lane = tid & 31;
    const uint4* r = reinterpret_cast<const uint4*>(x + (size_t)tok * K);
    uint32_t w[3][8];
    float m = 0.f;
#pragma unroll
    for (int i = 0; i < 3; i++) {
        const int j = tid + i * 416;
        uint4 a = make_uint4(0, 0, 0, 0), b = a;
        if (j < K / 16) a = r[2 * j], b = r[2 * j + 1];
        w[i][0] = a.x, w[i][1] = a.y, w[i][2] = a.z, w[i][3] = a.w, w[i][4] = b.x, w[i][5] = b.y, w[i][6] = b.z, w[i][7] = b.w;
        if (!PRE)
#pragma unroll
            for (int h = 0; h < 8; h++) { const float2 f = b2(w[i][h]); m = fmaxf(m, fmaxf(fabsf(f.x), fabsf(f.y))); }
    }
    if (PRE) m = amax[tok];
    else {
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (lane == 0) mx[tid >> 5] = m;
        __syncthreads();
        m = 0.f;
#pragma unroll
        for (int i = 0; i < 13; i++) m = fmaxf(m, mx[i]);
        if (tid == 0) amax[tok] = m;
        if (tid == 0 && zero) zero[tok] = 0.f;           // the next producer's largest values start at 0
    }
    const float inv = 1.f / a8_scale(m);
#pragma unroll
    for (int i = 0; i < 3; i++) {
        const int j = tid + i * 416;
        int sum = 0;
        uint32_t v[4];
#pragma unroll
        for (int t = 0; t < 4; t++) {
            const float2 p = b2(w[i][2 * t]), q = b2(w[i][2 * t + 1]);
            const int a = a8(p.x, inv), b = a8(p.y, inv), c = a8(q.x, inv), d = a8(q.y, inv);
            sum += (a + b) + (c + d), v[t] = bytes4(a, b, c, d);
        }
        if (j < K / 16) st_words(xq + (size_t)tok * K + (j >> 2) * 64, v);   // (all threads of a warp or none)
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        if ((tid & 15) == 0 && j < K / 16) xs[(size_t)(j >> 4) * ldt + tok] = (float)sum;
    }
}
__global__ void k_amax(const bf16* __restrict__ x, int K, float* __restrict__ amax) {   // bench only: stands for the producer of o's input
    const int tok = blockIdx.x, tid = threadIdx.x;
    float m = 0.f;
    for (int j = tid; j < K / 8; j += blockDim.x) {
        const uint4 v = reinterpret_cast<const uint4*>(x + (size_t)tok * K)[j];
        const float2 a = b2(v.x), b = b2(v.y), c = b2(v.z), d = b2(v.w);
        m = fmaxf(m, fmaxf(fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y))), fmaxf(fmaxf(fabsf(c.x), fabsf(c.y)), fmaxf(fabsf(d.x), fabsf(d.y)))));
    }
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((tid & 31) == 0) raise(amax + tok, m);
}
}  // namespace gl
