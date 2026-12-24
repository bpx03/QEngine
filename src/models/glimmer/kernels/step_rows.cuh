// arch: public (kernel benches in tools/glimmer)
// The steps between the products, cut over the SMs of a card ([gl15-rows-split]). One block a row (step_norm.cuh, step_quant.cuh) is bound by its SM's port to L2:
// a residual row takes 93 KB in, 33 KB out. Here a row's columns lie on several SMs.
//   k_quant_cols     bf16 rows -> INT8 rows with the sums of 256 columns, the largest value known: a block has W warps x 512 columns of one row. No word crosses a block
//   k_residual_cols  k_residual<true, false> without a selection: a block has some of the row's 13 warps. A sum over the row has one fixed order: 16 columns of a lane,
//                    32 lanes, 13 warps. The first two happen inside a warp; the 13 warp sums are handed over as words and added in the same order by every block
// Words of a hand-over (RowWords): [row][sum 0, 1, 2][warp] = {bits of the value, 1}; 0 in the second half: not there yet. A launch clears the words of the launch
// before it (`clear`: the other of two instances, or the one before in a ring); its own were cleared by the launch before.
#pragma once
#include "step_norm.cuh"
#include "step_quant.cuh"

namespace gl {

constexpr int ROWS_COLS = 32;                                // rows of a step up to which k_quant_cols is used: engine -0.10 to -0.2 ms a step at 1 to 32 rows
constexpr int RW_SUM = 112, RW_B = 352;                     // bytes of a sum's 13 words (14 places), of a row
struct RowWords { char *at, *clear; int clear_rows; };

template <int W> __global__ void __launch_bounds__(W * 32) k_quant_cols(const bf16* __restrict__ x, int K, int8_t* __restrict__ xq, float* __restrict__ xs, int ldt, const float* __restrict__ amax, int T, const Warm warm = {}) {
    __shared__ uint32_t keep;
    const int parts = K / (W * 512), rows = T * parts;
    if ((int)blockIdx.x >= rows) { warm_up(warm, blockIdx.x - rows, gridDim.x - rows, &keep); return; }
    const int tok = blockIdx.x / parts, tid = threadIdx.x, j = blockIdx.x % parts * (W * 32) + tid;
    const uint4* r = reinterpret_cast<const uint4*>(x + (size_t)tok * K);
    const uint4 a = r[2 * j], b = r[2 * j + 1];
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    const float inv = 1.f / a8_scale(amax[tok]);
    int sum = 0;
    uint32_t v[4];
#pragma unroll
    for (int t = 0; t < 4; t++) {
        const float2 p = b2(w[2 * t]), q = b2(w[2 * t + 1]);
        const int a = a8(p.x, inv), b = a8(p.y, inv), c = a8(q.x, inv), d = a8(q.y, inv);
        sum += (a + b) + (c + d), v[t] = bytes4(a, b, c, d);
    }
    st_words(xq + (size_t)tok * K + (j >> 2) * 64, v);
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if ((tid & 15) == 0) xs[(size_t)(j >> 4) * ldt + tok] = (float)sum;
}

// The parts of a row by form: 13 blocks of 1 warp; 4 of 4, 3, 3, 3; 2 of 7, 6; 1 of 13
template <int FORM> constexpr int ROW_PARTS = FORM;
template <int FORM> constexpr int ROW_W = (13 + FORM - 1) / FORM;
GL_HD constexpr int row_cut(int form, int p) { return form == 4 ? (p ? 1 + 3 * p : 0) : form == 2 ? (p ? 6 + (p - 1) * 7 + 1 : 0) : form == 13 ? p : 13 * p; }
static_assert(row_cut(4, 4) == 13 && row_cut(2, 1) == 7 && row_cut(2, 2) >= 13 && row_cut(13, 13) == 13 && row_cut(1, 1) == 13, "cuts");

// The row's sum (MAX: largest value) from the warps' own: ws is this warp's, the same in all its lanes. sm: [14] of the block. All threads of the block come here
// POLL 0: 13 lanes ask for a word each; 1: 7 lanes for two
template <int W, bool MAX, int POLL> DI float row_hand(char* words, float ws, int w, int w0, int w1, float* sm) {
    const int lane = threadIdx.x & 31;
    const bool live = w < w1;
    if (live && lane == 0) { sm[w] = ws; if (w1 - w0 < 13) st2v(words + w * 8, make_uint2(__float_as_uint(ws), 1u)); }
    if (threadIdx.x < 32 && w1 - w0 < 13) {                  // the block's first warp: the others' words
        if (POLL == 0) {
            const bool need = lane < 13 && (lane < w0 || lane >= w1);
            uint2 v = make_uint2(0u, 1u);
            if (need) v = ld2v(words + lane * 8);
            for (Patience wait; __any_sync(0xffffffffu, v.y == 0u); wait()) if (v.y == 0u) v = ld2v(words + lane * 8);
            if (need) sm[lane] = __uint_as_float(v.x);
        } else {
            const int a = 2 * lane, b = a + 1;
            const bool na = a < 13 && (a < w0 || a >= w1), nb = b < 13 && (b < w0 || b >= w1), need = lane < 7 && (na || nb);
            uint4 v = make_uint4(0u, 1u, 0u, 1u);
            auto there = [&] { return (!na || v.y) && (!nb || v.w); };
            if (need) v = ld4v(words + lane * 16);
            for (Patience wait; __any_sync(0xffffffffu, need && !there()); wait()) if (need && !there()) v = ld4v(words + lane * 16);
            if (need && na) sm[a] = __uint_as_float(v.x);
            if (need && nb) sm[b] = __uint_as_float(v.z);
        }
    }
    if (W > 1) __syncthreads(); else __syncwarp();
    float v = 0.f;
#pragma unroll
    for (int i = 0; i < 13; i++) v = MAX ? fmaxf(v, sm[i]) : v + sm[i];
    if (W > 1) __syncthreads(); else __syncwarp();
    return v;
}

// PRESUM: the sum of y's squares comes with the row (ysum [row], in the fixed order: from the producer; the bench has a stand-in)
template <int FORM, bool PRESUM, int POLL> __global__ void __launch_bounds__(ROW_W<FORM> * 32)
k_residual_cols(const bf16* __restrict__ y, float* __restrict__ h, int T, const float* __restrict__ wpost, const float* __restrict__ wpre, const Int8Rows o, const RowWords rw, const float* __restrict__ ysum,
                const Warm warm = {}, float* __restrict__ zero = nullptr,
                const uint2* __restrict__ wb = nullptr /* the weights as bf16 without the 1: [post | pre][HID], in the order of the fp32 rows */,
                int cut = 0 /* bench, wrong on purpose: 1 no weights, 2 h not stored, 4 no sums over the row, 8 no INT8 rows */, int stride = 1 /* bench: only every stride-th block works */) {
    constexpr int P = ROW_PARTS<FORM>, W = ROW_W<FORM>;
    __shared__ float sm[16];
    const int rows = T * P;
    if (blockIdx.x % stride) return;
    const int bx = blockIdx.x / stride;
    if (bx >= rows) { warm_up(warm, bx - rows, gridDim.x - rows, reinterpret_cast<uint32_t*>(sm)); return; }
    const int row = bx / P, part = bx % P, w0 = row_cut(FORM, part), w1 = min(13, row_cut(FORM, part + 1));
    const int lane = threadIdx.x & 31, w = w0 + (threadIdx.x >> 5), vt = w * 32 + lane;   // vt: the thread of k_residual's block
    const bool live = w < w1;
    char* const words = rw.at + (size_t)row * RW_B;
    if (rw.clear && part == 0 && threadIdx.x < RW_B / 16 && row < rw.clear_rows) st4v(rw.clear + (size_t)row * RW_B + threadIdx.x * 16, make_uint4(0u, 0u, 0u, 0u));
    auto quad = [&](int i) { return w * 128 + i * 32 + lane; };
    float post[16] = {}, pre[16] = {}, x[16] = {}, u[16] = {};
    float4* const hr = reinterpret_cast<float4*>(h + (size_t)row * HID);
    float n = 0.f;
    if (live) {
        const float4 *a = reinterpret_cast<const float4*>(wpost), *b = reinterpret_cast<const float4*>(wpre);
        const uint4* p = reinterpret_cast<const uint4*>(y + (size_t)row * HID) + 2 * vt;
        const uint4 ya = p[0], yb = p[1];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float4 e = hr[quad(i)];
            float4 c = make_float4(1.f, 1.f, 1.f, 1.f), d = c;
            if (cut & 1) {
            } else if (wb) {
                const uint2 p = wb[quad(i)], q = wb[HID / 4 + quad(i)];
                const float2 p0 = b2(p.x), p1 = b2(p.y), q0 = b2(q.x), q1 = b2(q.y);
                c = make_float4(1.f + p0.x, 1.f + p0.y, 1.f + p1.x, 1.f + p1.y), d = make_float4(1.f + q0.x, 1.f + q0.y, 1.f + q1.x, 1.f + q1.y);
            } else c = a[quad(i)], d = b[quad(i)];
            post[4 * i] = c.x, post[4 * i + 1] = c.y, post[4 * i + 2] = c.z, post[4 * i + 3] = c.w;
            pre[4 * i] = d.x, pre[4 * i + 1] = d.y, pre[4 * i + 2] = d.z, pre[4 * i + 3] = d.w;
            x[4 * i] = e.x, x[4 * i + 1] = e.y, x[4 * i + 2] = e.z, x[4 * i + 3] = e.w;
        }
        const uint32_t v[8] = {ya.x, ya.y, ya.z, ya.w, yb.x, yb.y, yb.z, yb.w};
#pragma unroll
        for (int i = 0; i < 8; i++) { const float2 f = b2(v[i]); u[2 * i] = f.x, u[2 * i + 1] = f.y, n += f.x * f.x, n += f.y * f.y; }
    }
    float all;
    if (PRESUM) all = ysum[row];
    else if (cut & 4) all = 6656.f;
    else {
#pragma unroll
        for (int k = 1; k < 32; k <<= 1) n += __shfl_xor_sync(0xffffffffu, n, k);
        all = row_hand<W, false, POLL>(words, n, w, w0, w1, sm);
    }
    {
        const float r = rsqrtf(all * (1.f / HID) + 1e-8f);
#pragma unroll
        for (int i = 0; i < 16; i++) x[i] += u[i] * r * post[i];
    }
    if (live && !(cut & 2)) {
#pragma unroll
        for (int i = 0; i < 4; i++) hr[quad(i)] = make_float4(x[4 * i], x[4 * i + 1], x[4 * i + 2], x[4 * i + 3]);
        if (zero && vt == 0) zero[row] = 0.f;
    }
    n = 0.f;
#pragma unroll
    for (int i = 0; i < 16; i++) n += x[i] * x[i];
#pragma unroll
    for (int k = 1; k < 32; k <<= 1) n += __shfl_xor_sync(0xffffffffu, n, k);
    all = cut & 4 ? 6656.f : row_hand<W, false, POLL>(words + RW_SUM, n, w, w0, w1, sm);
    {
        const float r = rsqrtf(all * (1.f / HID) + 1e-5f);
#pragma unroll
        for (int i = 0; i < 16; i++) x[i] = x[i] * r * pre[i];
    }
    float m = 0.f;
#pragma unroll
    for (int i = 0; i < 16; i++) m = fmaxf(m, fabsf(x[i]));
#pragma unroll
    for (int k = 1; k < 32; k <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, k));
    m = cut & 4 ? 8.f : row_hand<W, true, POLL>(words + 2 * RW_SUM, m, w, w0, w1, sm);
    if (!live || (cut & 8)) return;
    if (vt == 0) o.amax[row] = not_finite(all) ? __uint_as_float(0x7fc00000u) : m;
    const float inv = 1.f / a8_scale(m);
    int sum = 0;
    uint32_t q[4];
#pragma unroll
    for (int t = 0; t < 4; t++) {
        const int a = a8(x[4 * t], inv), b = a8(x[4 * t + 1], inv), c = a8(x[4 * t + 2], inv), d = a8(x[4 * t + 3], inv);
        sum += (a + b) + (c + d), q[t] = bytes4(a, b, c, d);
    }
    st_words(o.q + (size_t)row * HID + (vt >> 2) * 64, q);
#pragma unroll
    for (int i = 1; i < 16; i <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, i);
    if ((lane & 15) == 0) o.xs[(size_t)(vt >> 4) * o.lds + row] = (float)sum;
}

// bench: the sum of the squares of a product row in the order of k_residual (stands for the producer's last blocks)
__global__ void __launch_bounds__(N_TH) k_ysum(const bf16* __restrict__ y, int T, float* __restrict__ ysum) {
    __shared__ float sm[N_TH / 32];
    for (int row = blockIdx.x; row < T; row += gridDim.x) {
        const uint4* p = reinterpret_cast<const uint4*>(y + (size_t)row * HID) + 2 * threadIdx.x;
        const uint4 a = p[0], b = p[1];
        const uint32_t v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        float n = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) { const float2 f = b2(v[i]); n += f.x * f.x, n += f.y * f.y; }
        n = row_sum(n, sm);
        if (threadIdx.x == 0) ysum[row] = n;
        __syncthreads();
    }
}

}  // namespace gl
