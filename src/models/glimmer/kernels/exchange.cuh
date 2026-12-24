// INT8 rows of a product's input whose columns were computed on several cards (exchange_link.cuh). One block per row. They stand where one card has `k_quant`
// and give its bits: the scale comes from the largest value of the whole row, the sums are exact.
//   k_quant_rows   the bf16 values travel (few columns: the attention's output)
//   k_quant8       the largest values travel first, then INT8 values: half the bytes for one hop more (the FFN's 19,968 columns)
//   k_quant_halves no exchange: the columns of the two K/V heads lie in two buffers of rows
//   k_gather_rows  whole bf16 rows, for a kernel that reads more than one row
//   k_clear        host memory only: a card's own words of rows that a later step does not write, back to EMPTY
//   k_stall        tests: a card is late
#pragma once
#include "exchange_link.cuh"
#include "step_norm.cuh"

namespace gl {

// 16 columns of thread j of a row as INT8, the sums of 256 columns
DI uint4 to8(const uint4& a, const uint4& b, float inv, int& sum) {
    const uint32_t v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    uint32_t q[4];
#pragma unroll
    for (int t = 0; t < 4; t++) {
        const float2 e = b2(v[2 * t]), f = b2(v[2 * t + 1]);
        const int c0 = a8(e.x, inv), c1 = a8(e.y, inv), c2 = a8(f.x, inv), c3 = a8(f.y, inv);
        sum += (c0 + c1) + (c2 + c3), q[t] = bytes4(c0, c1, c2, c3);
    }
    return make_uint4(q[0], q[1], q[2], q[3]);
}
DI void put8(const uint4& q, int sum, int j, int row, int K, int8_t* xq, float* xs, int lds) {
    const uint32_t v[4] = {q.x, q.y, q.z, q.w};
    st_words(xq + (size_t)row * K + (j >> 2) * 64, v);       // (j modulo 32 is the thread's lane)
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if ((j & 15) == 0) xs[(size_t)(j >> 4) * lds + row] = (float)sum;
}

template <int PART = 0> DI void quant_row(const uint4& a, const uint4& b, int row, int K, float* mx, int8_t* xq, float* xs, int lds, float* amax) {   // K / 16 threads, one barrier of the block
    const int j = threadIdx.x, nw = K >> 9;
    const uint32_t v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    float m = 0.f;
#pragma unroll
    for (int h = 0; h < 8; h++) { const float2 f = b2(v[h]); m = fmaxf(m, fmaxf(fabsf(f.x), fabsf(f.y))); }
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((j & 31) == 0) mx[j >> 5] = m;
    row_sync<PART>();
    m = 0.f;
    for (int i = 0; i < nw; i++) m = fmaxf(m, mx[i]);
    if (j == 0) amax[row] = m;
    int sum = 0;
    const uint4 q = to8(a, b, 1.f / a8_scale(m), sum);
    put8(q, sum, j, row, K, xq, xs, lds);
}
template <int PART = 0> DI void gather_row(const bf16* x, int K, const Link& l, int8_t* xq, float* xs, int lds, float* amax, int row, float* mx) {
    uint4 a, b;
    bf_unit(l, x, K, row, K / 16, threadIdx.x, a, b);
    quant_row<PART>(a, b, row, K, mx, xq, xs, lds, amax);
}
// x [row][K]: this card's columns are filled in. K / 16 threads
__global__ void k_quant_rows(const bf16* __restrict__ x, int K, const __grid_constant__ Link l, int8_t* __restrict__ xq, float* __restrict__ xs, int lds, float* __restrict__ amax, int T = 1 << 30, const __grid_constant__ Warm warm = {} /* by the blocks from T on */) {
    __shared__ float mx[32];
    if (blockIdx.x >= T) { warm_up(warm, blockIdx.x - T, gridDim.x - T, reinterpret_cast<uint32_t*>(mx)); return; }
    gather_row(x, K, l, xq, xs, lds, amax, blockIdx.x, mx);
}
// x0, x1 [row][ld]: columns 0 .. 2,047 and 2,048 .. 4,095. 256 threads
__global__ void k_quant_halves(const bf16* __restrict__ x0, const bf16* __restrict__ x1, int ld, int8_t* __restrict__ xq, float* __restrict__ xs, int lds, float* __restrict__ amax) {
    __shared__ float mx[32];
    const int j = threadIdx.x;
    const uint4* p = reinterpret_cast<const uint4*>((j < 128 ? x0 : x1) + (size_t)blockIdx.x * ld) + 2 * (j & 127);
    quant_row(p[0], p[1], blockIdx.x, 4096, mx, xq, xs, lds, amax);
}

// x [row][K], K = 48 x 416: this card's columns, amax [row]: their largest value (becomes the row's). m: the links of the largest values, a word per row
// and card; its instances take turns, so that a word is never sent before the one of the layer before was read
// The largest value of row `row` over all cards: own goes out, the others' come in. One thread
DI float top_of_all(const Link& m, int row, uint32_t own) {
    const size_t r = (size_t)row * NG_MAX * 4;
    if (m.host) st1v(m.out[m.rank] + r + m.rank * 4, own);
    else for (int g = 0; g < m.ng; g++) if (g != m.rank && m.out[g]) st1v(m.out[g] + r + m.rank * 4, own);
    float v = __uint_as_float(own);
    for (int g = 0; g < m.ng; g++) {
        if (g == m.rank) continue;
        char* p = m.in + r + g * 4;
        uint32_t w = ld1v(p);
        for (Patience wait; w == EMPTY16; w = ld1v(p)) wait();
        if (m.pass && g == m.from) st1v(m.pass + r + g * 4, w);
        if (!m.host) st1v(p, EMPTY16);
        v = fmaxf(v, __uint_as_float(w));
    }
    if (m.host) st1v(m.old + r + m.rank * 4, EMPTY16);
    return v;
}
DI void quant8_row(const bf16* x, int K, const Link& l, const Link& m, int8_t* xq, float* xs, int lds, float* amax, int row, float& s_m /* shared */) {   // 416 threads
    const int tid = threadIdx.x;
    if (tid == 0) {
        const uint32_t own = __float_as_uint(amax[row]);
        const size_t r = (size_t)row * NG_MAX * 4;
        if (m.host) st1v(m.out[m.rank] + r + m.rank * 4, own);
        else for (int g = 0; g < m.ng; g++) if (g != m.rank && m.out[g]) st1v(m.out[g] + r + m.rank * 4, own);
        float v = __uint_as_float(own);
        for (int g = 0; g < m.ng; g++) {
            if (g == m.rank) continue;
            char* p = m.in + r + g * 4;
            uint32_t w = ld1v(p);
            for (Patience wait; w == EMPTY16; w = ld1v(p)) wait();
            if (m.pass && g == m.from) st1v(m.pass + r + g * 4, w);
            if (!m.host) st1v(p, EMPTY16);
            v = fmaxf(v, __uint_as_float(w));
        }
        if (m.host) st1v(m.old + r + m.rank * 4, EMPTY16);    // behind the others' words: they have read what this card sent two uses ago
        amax[row] = v, s_m = v;
    }
    uint4 a[3], b[3];
#pragma unroll
    for (int i = 0; i < 3; i++) {
        const int j = tid + i * 416;
        a[i] = b[i] = make_uint4(0, 0, 0, 0);
        if (mine(l, j)) { const uint4* s = reinterpret_cast<const uint4*>(x + (size_t)row * K) + 2 * j; a[i] = s[0], b[i] = s[1]; }
    }
    __syncthreads();
    const float inv = 1.f / a8_scale(s_m);
    const size_t base = (size_t)row * K;
    uint4 q[3];
    int sum[3] = {0, 0, 0};
#pragma unroll
    for (int i = 0; i < 3; i++) {
        const int j = tid + i * 416;
        if (!mine(l, j)) continue;
        q[i] = to8(a[i], b[i], inv, sum[i]);
        send4(l, base + j * 16, q[i]), clear4(l, base + j * 16, EMPTY8);
    }
#pragma unroll
    for (int i = 0; i < 3; i++) {
        const int j = tid + i * 416;
        if (!mine(l, j)) {
            q[i] = ld4v(l.in + base + j * 16);
            for (Patience wait; !arrived(q[i], EMPTY8); q[i] = ld4v(l.in + base + j * 16)) wait();
            if (passed(l, j)) st4v(l.pass + base + j * 16, q[i]);
            if (!l.host) st4v(l.in + base + j * 16, make_uint4(EMPTY8, EMPTY8, EMPTY8, EMPTY8));
            const uint32_t w[4] = {q[i].x, q[i].y, q[i].z, q[i].w};
#pragma unroll
            for (int t = 0; t < 4; t++) sum[i] += (int)(int8_t)w[t] + (int)(int8_t)(w[t] >> 8) + (int)(int8_t)(w[t] >> 16) + ((int)w[t] >> 24);
        }
        put8(q[i], sum[i], j, row, K, xq, xs, lds);
    }
}
__global__ void __launch_bounds__(416) k_quant8(const bf16* __restrict__ x, int K, const __grid_constant__ Link l, const __grid_constant__ Link m, int8_t* __restrict__ xq, float* __restrict__ xs, int lds, float* __restrict__ amax, int T, const __grid_constant__ Warm warm) {
    __shared__ float s_m;
    if (blockIdx.x >= T) { warm_up(warm, blockIdx.x - T, gridDim.x - T, reinterpret_cast<uint32_t*>(&s_m)); return; }
    quant8_row(x, K, l, m, xq, xs, lds, amax, blockIdx.x, s_m);
}

// y [row][HID]: this card's columns are filled in, the others come
__global__ void __launch_bounds__(HID / 16) k_gather_rows(bf16* __restrict__ y, int T, const __grid_constant__ Link l) {
    for (int row = blockIdx.x; row < T; row += gridDim.x) {
        uint4 a, b;
        bf_unit(l, y, HID, row, HID / 16, threadIdx.x, a, b);
        if (mine(l, threadIdx.x)) continue;
        uint4* p = reinterpret_cast<uint4*>(y + (size_t)row * HID) + 2 * threadIdx.x;
        p[0] = a, p[1] = b;
    }
}

struct Clear {                                                // byte ranges of a row: base + row * stride, `bytes` long (a multiple of 16, or 4)
    static constexpr int MOST = 40;
    struct R { char* base; size_t stride; int bytes; uint32_t empty; } r[MOST];
    int n;
};
// rows [from, *to), or [from, last) if `to` is null
__global__ void __launch_bounds__(256) k_clear(const __grid_constant__ Clear c, int from, const int* __restrict__ to, int last) {
    const int end = to ? *to : last;
    for (int row = from + blockIdx.x; row < end; row += gridDim.x)
        for (int i = 0; i < c.n; i++) {
            char* p = c.r[i].base + row * c.r[i].stride;
            const uint32_t e = c.r[i].empty;
            if (c.r[i].bytes == 4) { if (threadIdx.x == 0) st1v(p, e); continue; }
            for (int b = threadIdx.x * 16; b < c.r[i].bytes; b += blockDim.x * 16) st4v(p + b, make_uint4(e, e, e, e));
        }
}

__global__ void k_stall(unsigned cycles) { const long long c0 = clock64(); while (clock64() - c0 < (long long)cycles) {} }
}  // namespace gl
