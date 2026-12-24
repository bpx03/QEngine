// The checkpoint's INT4 rows -> the tiles of ../format.h, on the card (the host version `pack` there is the reference).
#pragma once
#include "format.cuh"

namespace gl {

// Rows of the packed matrix come from up to 8 modules under each other (n rows each), or, glu, from two modules interleaved by 8 rows
struct PackSrc { const uint8_t* q[8]; const __half *s[8], *o[8]; int n[8]; bool glu; };
// one block per 16-row tile, 256 threads; tiles t0 .. of a matrix with K columns, whose rows t0 * 16 .. lie at the start of the sources
__global__ void __launch_bounds__(256) k_pack(const PackSrc p, int K, uint8_t* __restrict__ w, uint16_t* __restrict__ sc, float* __restrict__ grid) {
    __shared__ float top[16];
    const int tid = threadIdx.x, tile = blockIdx.x, G = K / GRP;
    auto at = [&](int r, int& m, int& row) {
        r += tile * 16;
        if (p.glu) { m = (r >> 3) & 1, row = (r >> 4) * 8 + (r & 7); return; }
        for (m = 0; r >= p.n[m]; m++) r -= p.n[m];
        row = r;
    };
    uint8_t* tw = w + (size_t)tile * (K / 64) * 512;
    for (int i = tid; i < K / 64 * 512; i += 256) {          // byte i: chunk c, lane 4 g + t, word wd, byte e
        const int c = i >> 9, g = (i >> 6) & 7, t = (i >> 4) & 3, wd = (i >> 2) & 3, e = i & 3, k = c * 64 + (wd & 3) * 16 + t * 4 + e;
        int m, r;
        at(g, m, r);
        const int lo = p.q[m][(size_t)r * (K / 2) + k / 2] >> (4 * (k & 1)) & 15;
        at(g + 8, m, r);
        const int hi = (p.q[m][(size_t)r * (K / 2) + k / 2] >> (4 * (k & 1)) & 15) ^ 8;
        tw[i] = (uint8_t)(lo | hi << 4);
    }
    // grids: the largest scale * 127 * sum |q + offset| of a row's groups. A warp takes groups warp, + 8, ..; every row in turn
    for (int r = 0; r < 16; r++) {
        int m, row;
        at(r, m, row);
        float a = 0.f;
        for (int gr = tid >> 5; gr < G; gr += 8) {
            const float o = __half2float(p.o[m][(size_t)row * G + gr]);
            float v = 0.f;
            for (int i = tid & 31; i < GRP / 2; i += 32) {
                const int b = p.q[m][(size_t)row * (K / 2) + gr * (GRP / 2) + i];
                v += fabsf((float)(b & 15) + o) + fabsf((float)(b >> 4) + o);
            }
#pragma unroll
            for (int x = 1; x < 32; x <<= 1) v += __shfl_xor_sync(0xffffffffu, v, x);
            a = fmaxf(a, v * 127.f * __half2float(p.s[m][(size_t)row * G + gr]));
        }
        if (tid == 0) top[r] = 0.f;
        __syncthreads();
        if ((tid & 31) == 0) atomicMax(reinterpret_cast<int*>(top + r), __float_as_int(a));
        __syncthreads();
    }
    if (tid < 16) {
        const float t = top[tid];
        int e;
        float g = 1.f;
        if (t > 0.f) { const float f = frexpf(t * 1.0001f, &e); g = ldexpf(1.f, (f == 0.5f ? e - 1 : e) - 22); }   // 2^(ceil(log2) - 22)
        top[tid] = g, grid[tile * 16 + tid] = g;
    }
    __syncthreads();
    for (int i = tid; i < G * 16; i += 256) {
        const int gr = i >> 4, r = i & 15;
        int m, row;
        at(r, m, row);
        uint16_t* d = sc + ((size_t)tile * G + gr) * 32 + (r & 7) * 4 + (r >> 3) * 2;
        const __half s = __float2half_rn(__half2float(p.s[m][(size_t)row * G + gr]) / top[r]), o = p.o[m][(size_t)row * G + gr];
        d[0] = *reinterpret_cast<const uint16_t*>(&s), d[1] = *reinterpret_cast<const uint16_t*>(&o);
    }
}

}  // namespace gl
