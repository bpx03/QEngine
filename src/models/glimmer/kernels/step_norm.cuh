// arch: public (kernel benches in tools/glimmer)
// The kernels between the products. One long-lived block takes rows blockIdx.x, + grid, ..; 416 threads x 16 columns.
//   k_embed    token ids (or image rows) -> residual h, and the INT8 input of layer 0
//   k_residual product y -> h += post-norm(y), steering, then the pre-norm of the next product as INT8 rows with their sums
// h is fp32. Sums over a row have one fixed order (16 columns of a lane, 32 lanes, 13 warps), the same for every number of rows.
#pragma once
#include "../config.h"
#include "../engine.h"
#include "format.cuh"
#include "exchange_link.cuh"

namespace gl {

constexpr int N_TH = HID / 16;
static_assert(N_TH % 32 == 0, "whole warps");

struct Int8Rows { int8_t* q; float *xs, *amax; int lds; };    // [row][HID], sums [HID / 256][lds], largest values

// The threads that work on a row are the whole block, or (PART) the first PART of it, whole warps, while the others do something else: a barrier of their own
template <int PART> DI void row_sync() { if (PART) asm volatile("bar.sync %0, %1;" ::"n"(PART == 416 ? 1 : 2), "n"(PART) : "memory"); else __syncthreads(); }   // (a number of threads has its own barrier)
template <int PART = 0> DI float row_sum(float v, float* sm) {   // sum over the row's threads
    const int w = threadIdx.x >> 5;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) sm[w] = v;
    row_sync<PART>();
    v = 0.f;
#pragma unroll
    for (int i = 0; i < N_TH / 32; i++) v += sm[i];
    return v;
}
template <int PART = 0> DI float row_max(float v, float* sm) {
    const int w = threadIdx.x >> 5;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if ((threadIdx.x & 31) == 0) sm[w] = v;
    row_sync<PART>();
    v = 0.f;
#pragma unroll
    for (int i = 0; i < N_TH / 32; i++) v = fmaxf(v, sm[i]);
    return v;
}
// 16 fp32 columns of a thread, four at a time (f32_at): single loads touch as many cache lines each and cost 2 us per row of 6,656
DI int f32_quad(int i) { return (threadIdx.x >> 5) * 128 + i * 32 + (threadIdx.x & 31); }
DI void ld16(const float* row, float (&x)[16]) {
    const float4* p = reinterpret_cast<const float4*>(row);
#pragma unroll
    for (int i = 0; i < 4; i++) { const float4 v = p[f32_quad(i)]; x[4 * i] = v.x, x[4 * i + 1] = v.y, x[4 * i + 2] = v.z, x[4 * i + 3] = v.w; }
}
DI void st16(float* row, const float (&x)[16]) {
    float4* p = reinterpret_cast<float4*>(row);
#pragma unroll
    for (int i = 0; i < 4; i++) p[f32_quad(i)] = make_float4(x[4 * i], x[4 * i + 1], x[4 * i + 2], x[4 * i + 3]);
}
DI bool not_finite(float x) { return (__float_as_uint(x) & 0x7f800000u) == 0x7f800000u; }   // by its bits: comparisons may be folded away
// x (16 columns of a thread) -> INT8 row `row` of o. sm: 26 floats. lost: the row holds NaN or infinity, which INT8 values cannot show: its
// largest value says so (NaN), for the sampler
template <int PART = 0> DI void int8_row(const float (&x)[16], const Int8Rows& o, int row, float* sm, bool lost = false) {
    const int tid = threadIdx.x;
    float m = 0.f;
#pragma unroll
    for (int i = 0; i < 16; i++) m = fmaxf(m, fabsf(x[i]));
    m = row_max<PART>(m, sm);
    if (tid == 0) o.amax[row] = lost ? __uint_as_float(0x7fc00000u) : m;
    const float inv = 1.f / a8_scale(m);
    int sum = 0;
    uint32_t w[4];
#pragma unroll
    for (int t = 0; t < 4; t++) {
        const int a = a8(x[4 * t], inv), b = a8(x[4 * t + 1], inv), c = a8(x[4 * t + 2], inv), d = a8(x[4 * t + 3], inv);
        sum += (a + b) + (c + d), w[t] = bytes4(a, b, c, d);
    }
    st_words(o.q + (size_t)row * HID + (tid >> 2) * 64, w);
#pragma unroll
    for (int i = 1; i < 16; i <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, i);
    if ((tid & 15) == 0) o.xs[(size_t)(tid >> 4) * o.lds + row] = (float)sum;
}

// Pinned host memory: the checkpoint's rows; image rows (bf16), by slabs of IMG_SLAB rows. Their table exists from the first image on, but graphs are recorded
// before: they hold the place where its address stands. norm: rows to rms 1
struct EmbedTable { const uint8_t* q; const __half *s, *o; const void* const* const* slabs; bool norm; };
__global__ void __launch_bounds__(N_TH) k_embed(const EmbedTable e, const int* __restrict__ ids, int T, const float* __restrict__ w /* 1 + input norm */, float* __restrict__ h, const Int8Rows o) {
    __shared__ float sm[N_TH / 32];
    const int tid = threadIdx.x;
    for (int row = blockIdx.x; row < T; row += gridDim.x) {
        const int id = ids[row];
        float x[16];
        if (id >= IMG_TOKEN) {                               // already normalized
            const int r = id - IMG_TOKEN;
            const uint4* p = reinterpret_cast<const uint4*>(static_cast<const bf16*>((*e.slabs)[r / IMG_SLAB]) + (size_t)(r % IMG_SLAB) * HID) + 2 * tid;
            const uint4 a = p[0], b = p[1];
            const uint32_t v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 8; i++) { const float2 f = b2(v[i]); x[2 * i] = f.x, x[2 * i + 1] = f.y; }
        } else {
            const uint2 c = reinterpret_cast<const uint2*>(e.q + (size_t)id * (HID / 2))[tid];
            const size_t g = (size_t)id * (HID / GRP) + (tid >> 4);
            const float s = __half2float(e.s[g]), z = __half2float(e.o[g]);
            float n = 0.f;
#pragma unroll
            for (int i = 0; i < 16; i++) {
                x[i] = __bfloat162float(__float2bfloat16(((float)((i < 8 ? c.x : c.y) >> (4 * (i & 7)) & 15) + z) * s));
                n += x[i] * x[i];
            }
            const float r = e.norm ? rsqrtf(row_sum(n, sm) * (1.f / HID) + 1e-5f) : 1.f;
#pragma unroll
            for (int i = 0; i < 16; i++) x[i] *= r;
        }
        __syncthreads();
        float n = 0.f, c[16];
        st16(h + (size_t)row * HID, x), ld16(w, c);
#pragma unroll
        for (int i = 0; i < 16; i++) n += x[i] * x[i];
        const float r = rsqrtf(row_sum(n, sm) * (1.f / HID) + 1e-5f);
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 16; i++) x[i] = x[i] * r * c[i];
        int8_row(x, o, row, sm);
        __syncthreads();
    }
}

// Steering (src/common/steer.h): dir [slot][mode][layer][HID], the folded w of steer_pack. Per row of a step a selection, -1: none
struct Steer { const SteerRow* row; const float* dir; int layers; };

// The pieces of a residual row, each by the 416 threads of a block. x += the norm of the product row in a, b (bf16).
// With abl_v != null: projects u away from unit direction abl_v (u <- u - abl_s * (u . abl_v) * abl_v) in fp32 before the post-norm.
template <int PART = 0> DI void add_row(float (&x)[16], const uint4& a, const uint4& b, const float (&post)[16], float* sm,
                                        const float* abl_v = nullptr, float abl_s = 0.f) {
    const uint32_t v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    float u[16], n = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) { const float2 f = b2(v[i]); u[2 * i] = f.x, u[2 * i + 1] = f.y; }
    if (abl_v) {
        float dv[16], dot = 0.f;
        ld16(abl_v, dv);
#pragma unroll
        for (int i = 0; i < 16; i++) dot += u[i] * dv[i];
        const float c = row_sum<PART>(dot, sm) * abl_s;
        row_sync<PART>();
#pragma unroll
        for (int i = 0; i < 16; i++) u[i] -= c * dv[i];
    }
#pragma unroll
    for (int i = 0; i < 16; i++) n += u[i] * u[i];
    const float r = rsqrtf(row_sum<PART>(n, sm) * (1.f / HID) + 1e-8f);
    row_sync<PART>();
#pragma unroll
    for (int i = 0; i < 16; i++) x[i] += u[i] * r * post[i];
}
template <int PART = 0> DI void steer_row(float (&x)[16], const Steer& st, int row, int layer, float* sm) {
    const SteerRow s = st.row[row];
    if (s.vec < 0 || layer < s.lo || layer > s.hi) return;
    const float* d = st.dir + (((size_t)s.vec * 2 + s.mode) * st.layers + layer) * HID + threadIdx.x * 16;
    if (s.mode == 0) {
#pragma unroll
        for (int i = 0; i < 16; i++) x[i] += s.scale * d[i];
        return;
    }
    float c = 0.f;
#pragma unroll
    for (int i = 0; i < 16; i++) c += x[i] * d[i];
    c = row_sum<PART>(c, sm) * s.scale;
    row_sync<PART>();
#pragma unroll
    for (int i = 0; i < 16; i++) x[i] -= c * d[i];
}
template <int PART = 0> DI void norm_row(float (&x)[16], const float (&pre)[16], const Int8Rows& o, int row, float* sm) {   // the next product's norm, INT8; x is lost
    float n = 0.f;
#pragma unroll
    for (int i = 0; i < 16; i++) n += x[i] * x[i];
    const float all = row_sum<PART>(n, sm), r = rsqrtf(all * (1.f / HID) + 1e-5f);
    row_sync<PART>();
#pragma unroll
    for (int i = 0; i < 16; i++) x[i] = x[i] * r * pre[i];
    int8_row<PART>(x, o, row, sm, not_finite(all));
}

// y: bf16 product rows, null: none (rows are only selected). sel: h row of output row i, null: i. wpost, wpre: 1 + norm weights
// STEER is set for the residual behind the FFN of a step in which a row has a vector; without one the kernel is the plain one
// CARDS: the columns of y were computed on several cards (exchange_link.cuh)
template <bool POST, bool STEER, bool CARDS = false> __global__ void __launch_bounds__(N_TH)
k_residual(const bf16* __restrict__ y, float* __restrict__ h, const int* __restrict__ sel, int T, const float* __restrict__ wpost, const float* __restrict__ wpre, const Int8Rows o, const Steer st, int layer, const __grid_constant__ Link lk,
           const Warm warm = {} /* by the blocks behind the rows' */, float* __restrict__ zero = nullptr /* [T] set to 0: largest values of the next product */,
           const float* __restrict__ abl_v = nullptr, float abl_s = 0.f) {
    __shared__ float sm[N_TH / 32];
    const int tid = threadIdx.x;
    if (blockIdx.x >= T) { warm_up(warm, blockIdx.x - T, gridDim.x - T, reinterpret_cast<uint32_t*>(sm)); return; }
    float post[16], pre[16];                                 // the weights, asked for before the first row
    if (POST) ld16(wpost, post);
    if (wpre) ld16(wpre, pre);
    for (int row = blockIdx.x; row < T; row += gridDim.x) {
        float* hr = h + (size_t)(sel ? sel[row] : row) * HID;
        float x[16];
        ld16(hr, x);
        if (POST) {
            const uint4* p = reinterpret_cast<const uint4*>(y + (size_t)row * HID) + 2 * tid;
            uint4 a, b;
            if (CARDS) bf_unit(lk, y, HID, row, N_TH, tid, a, b); else a = p[0], b = p[1];
            add_row(x, a, b, post, sm, abl_v, abl_s);
            if (STEER) steer_row(x, st, row, layer, sm);
            st16(hr, x);
            if (zero && tid == 0) zero[row] = 0.f;
        }
        if (wpre) norm_row(x, pre, o, row, sm);
        __syncthreads();
    }
}

// residual rows as bf16: o [row][TAPS][HID], place i
__global__ void __launch_bounds__(N_TH) k_tap(const float* __restrict__ h, int T, int i, bf16* __restrict__ o) {
    for (int row = blockIdx.x; row < T; row += gridDim.x) {
        const float4* p = reinterpret_cast<const float4*>(h + (size_t)row * HID);
        uint4* q = reinterpret_cast<uint4*>(o + ((size_t)row * TAPS + i) * HID) + 2 * threadIdx.x;
        auto two = [](float4 v) { const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w); return make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b)); };
        const uint2 a = two(p[f32_quad(0)]), b = two(p[f32_quad(1)]), c = two(p[f32_quad(2)]), d = two(p[f32_quad(3)]);
        q[0] = make_uint4(a.x, a.y, b.x, b.y), q[1] = make_uint4(c.x, c.y, d.x, d.y);
    }
}

}  // namespace gl
