// The drafter (DFlash-2, config.h): the kernels between its products. It proposes 15 tokens from the residual rows of five target
// layers. Nothing here reaches the text: drafts only change how many tokens a step yields. Products and attention are the target's
// kernels (INT8 activations, one scale per token; the kernel projections of the convolutions are bf16 rounded to INT4, or INT8 = two matrices of 4 bits, E_SUM).
//   k_ctx_in     rows of the five taps -> INT8 rows of the feature projection, one scale per tap
//   k_ctx_norm   sum of its five products -> hidden norm -> INT8 rows: the input of every layer's K and V for the context. Several cards: k_ctx_sum
//                leaves the sums as bf16 rows, which every card gets; k_ctx_norm<1> goes on from there
//   k_sub_in     residual h += output convolution of the sublayer before; norm; rows as bf16 and INT8 (for the kernel projection)
//   k_conv_in    input convolution -> INT8 rows of the next product
//   k_top16      largest 16 logits of a row in a range of the vocabulary
//   k_choices    the selector: scores of 16 candidates per place, logit + <predecessor * hidden, successor>, behind every candidate of the place before
// A block is D_B = 16 rows: the last token and 15 mask tokens; several conversations: blocks under each other. From five conversations on blocks are
// shorter (B rows): the pass keeps to 64 rows, as the step that verifies the drafts does.
#pragma once
#include "../config.h"
#include "../engine.h"
#include "step_norm.cuh"

namespace gl {

constexpr int D_B = 16, D_LAYERS = 5, D_KV = 8, D_RANK = 256, D_KP = 4 * (HID / 16);   // kernel projection: [input, output convolution][tap 0, 1][416 groups]

struct bf16x16 { uint4 a, b; };                               // 16 columns of a thread
DI void ld16(const bf16* row, float (&x)[16]) {
    const uint4* p = reinterpret_cast<const uint4*>(row) + 2 * threadIdx.x;
    const uint4 a = p[0], b = p[1];
    const uint32_t v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int i = 0; i < 8; i++) { const float2 f = b2(v[i]); x[2 * i] = f.x, x[2 * i + 1] = f.y; }
}
DI void st16(bf16* row, const float (&x)[16]) {
#pragma unroll
    for (int i = 0; i < 8; i++) reinterpret_cast<__nv_bfloat162*>(row)[8 * threadIdx.x + i] = __floats2bfloat162_rn(x[2 * i], x[2 * i + 1]);
}

__global__ void __launch_bounds__(N_TH) k_ctx_in(const bf16* __restrict__ tap, const int* __restrict__ sel, int T, int i, const Int8Rows o) {
    __shared__ float sm[N_TH / 32];
    for (int row = blockIdx.x; row < T; row += gridDim.x) {
        float x[16];
        ld16(tap + ((size_t)(sel ? sel[row] : row) * TAPS + i) * HID, x);
        int8_row(x, o, row, sm);
        __syncthreads();
    }
}
// y: [TAPS][ldt rows][HID], this card's columns; o [row][HID]: all. CARDS: the columns are shared out (gathered step)
template <bool CARDS> __global__ void __launch_bounds__(N_TH) k_ctx_sum(const bf16* __restrict__ y, int ldt, int T, bf16* __restrict__ o, const __grid_constant__ Link l) {
    const int tid = threadIdx.x;
    for (int row = blockIdx.x; row < T; row += gridDim.x) {
        const size_t p = ((size_t)row * 2 * N_TH + tid) * 16, q = p + (size_t)N_TH * 16;
        uint4 a, b;
        if (!CARDS || mine(l, tid)) {
            float x[16], u[16];
#pragma unroll
            for (int i = 0; i < 16; i++) x[i] = 0.f;
#pragma unroll 1
            for (int k = 0; k < TAPS; k++) {
                ld16(y + ((size_t)k * ldt + row) * HID, u);
#pragma unroll
                for (int i = 0; i < 16; i++) x[i] += u[i];
            }
            uint32_t v[8];
#pragma unroll
            for (int i = 0; i < 8; i++) { const __nv_bfloat162 z = __floats2bfloat162_rn(x[2 * i], x[2 * i + 1]); v[i] = filled(*reinterpret_cast<const uint32_t*>(&z)); }
            a = make_uint4(v[0], v[1], v[2], v[3]), b = make_uint4(v[4], v[5], v[6], v[7]);
            if (CARDS) send4(l, p, a), send4(l, q, b);
        } else {
            take4x2(l, p, q, a, b, EMPTY16);
            if (passed(l, tid)) st4v(l.pass + p, a), st4v(l.pass + q, b);
        }
        uint4* r = reinterpret_cast<uint4*>(o + (size_t)row * HID) + 2 * tid;
        r[0] = a, r[1] = b;
    }
}
// y: [N][ldt rows][HID]
template <int N> __global__ void __launch_bounds__(N_TH) k_ctx_norm(const bf16* __restrict__ y, int ldt, int T, const float* __restrict__ w, const Int8Rows o) {
    __shared__ float sm[N_TH / 32];
    float c[16];
    ld16(w, c);
    for (int row = blockIdx.x; row < T; row += gridDim.x) {
        float x[16], u[16], n = 0.f;
#pragma unroll
        for (int i = 0; i < 16; i++) x[i] = 0.f;
#pragma unroll 1
        for (int k = 0; k < N; k++) {
            ld16(y + ((size_t)k * ldt + row) * HID, u);
#pragma unroll
            for (int i = 0; i < 16; i++) x[i] += u[i];
        }
        if (N > 1)                                           // as the sums travel between cards: then every number of cards has the same drafts
#pragma unroll
            for (int i = 0; i < 16; i++) x[i] = __bfloat162float(__float2bfloat16(x[i]));
#pragma unroll
        for (int i = 0; i < 16; i++) n += x[i] * x[i];
        const float r = rsqrtf(row_sum(n, sm) * (1.f / HID) + 1e-5f);
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 16; i++) x[i] *= r * c[i];
        int8_row(x, o, row, sm);
        __syncthreads();
    }
}

// y[t] = (base[0] + dyn[t][0]) x[t] + (base[1] + dyn[t][1]) x[t - 1] of thread's group: 16 columns, one dynamic value per tap
DI void conv16(const bf16* x, int row, int B, const bf16* dyn, int which, const bf16* base, float (&o)[16]) {
    const int g = threadIdx.x;
    const bf16* d = dyn + (size_t)row * D_KP + which * 2 * (HID / 16) + g;
    const float d0 = __bfloat162float(d[0]), d1 = __bfloat162float(d[HID / 16]);
    float a[16], b[16];
    ld16(x + (size_t)row * HID, a), ld16(base, b);
#pragma unroll
    for (int i = 0; i < 16; i++) o[i] = (b[i] + d0) * a[i];
    if (row % B) {
        ld16(x + (size_t)(row - 1) * HID, a), ld16(base + HID, b);
#pragma unroll
        for (int i = 0; i < 16; i++) o[i] += (b[i] + d1) * a[i];
    }
}
// y, dyn, base: the sublayer before (null: none). x, xo null: only the residual, as bf16 rows of `x` after the norm
__global__ void __launch_bounds__(N_TH) k_sub_in(const bf16* __restrict__ y, const bf16* __restrict__ dyn, const bf16* __restrict__ base, float* __restrict__ h, int T, int B, const float* __restrict__ w, bf16* __restrict__ x, const Int8Rows o) {
    __shared__ float sm[N_TH / 32];
    float c[16];
    ld16(w, c);
    for (int row = blockIdx.x; row < T; row += gridDim.x) {
        float v[16], u[16], n = 0.f;
        float* hr = h + (size_t)row * HID;
        ld16(hr, v);
        if (y) {
            conv16(y, row, B, dyn, 1, base, u);
#pragma unroll
            for (int i = 0; i < 16; i++) v[i] += u[i];
            st16(hr, v);
        }
#pragma unroll
        for (int i = 0; i < 16; i++) n += v[i] * v[i];
        const float r = rsqrtf(row_sum(n, sm) * (1.f / HID) + 1e-5f);
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 16; i++) v[i] *= r * c[i];
        st16(x + (size_t)row * HID, v);
        int8_row(v, o, row, sm);
        __syncthreads();
    }
}
__global__ void __launch_bounds__(N_TH) k_conv_in(const bf16* __restrict__ x, const bf16* __restrict__ dyn, const bf16* __restrict__ base, int T, int B, const Int8Rows o, float* __restrict__ zero /* [T] set to 0, or null */) {
    __shared__ float sm[N_TH / 32];
    for (int row = blockIdx.x; row < T; row += gridDim.x) {
        float v[16];
        if (zero && threadIdx.x == 0) zero[row] = 0.f;
        conv16(x, row, B, dyn, 0, base, v);
        int8_row(v, o, row, sm);
        __syncthreads();
    }
}

// One block per row 1 .. 15 of every drafter block and range, 512 threads. The 16 largest values lie in the 16 groups with the largest maxima: a group = 64 values
constexpr int D_GRP = 64, D_NG = VOCAB / D_GRP, D_PART = 4;   // ranges of the vocabulary
static_assert(VOCAB % D_GRP == 0, "whole groups");
DI void block_best(float v, int i, float* sv, int* si, float& bv, int& bi) {   // largest value of the block and its place (the smaller one on a tie)
    const int w = threadIdx.x >> 5;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const float u = __shfl_xor_sync(0xffffffffu, v, o);
        const int j = __shfl_xor_sync(0xffffffffu, i, o);
        if (u > v || (u == v && j < i)) v = u, i = j;
    }
    if ((threadIdx.x & 31) == 0) sv[w] = v, si[w] = i;
    __syncthreads();
    bv = -1e38f, bi = 1 << 30;
    for (int k = 0; k < 16; k++) if (sv[k] > bv || (sv[k] == bv && si[k] < bi)) bv = sv[k], bi = si[k];
    __syncthreads();
}
__global__ void __launch_bounds__(512) k_top16(const float* __restrict__ z, int B, float* __restrict__ val, int* __restrict__ id) {
    __shared__ float gm[D_NG / D_PART + 1], sv[16];
    __shared__ int si[16], grp[CANDS];
    const int tid = threadIdx.x, q = blockIdx.x / D_PART, part = blockIdx.x % D_PART, g0 = part * D_NG / D_PART, ng = (part + 1) * D_NG / D_PART - g0;
    const float* r = z + (size_t)(q / (B - 1) * B + 1 + q % (B - 1)) * VOCAB + g0 * D_GRP;   // row 0 of a block is the last token's
    for (int g = tid; g < ng; g += 512) {
        float m = -1e38f;
#pragma unroll
        for (int i = 0; i < D_GRP / 4; i++) { const float4 f = reinterpret_cast<const float4*>(r + (size_t)g * D_GRP)[i]; m = fmaxf(m, fmaxf(fmaxf(f.x, f.y), fmaxf(f.z, f.w))); }
        gm[g] = m;
    }
    __syncthreads();
    float bv;
    int bi;
#pragma unroll 1
    for (int k = 0; k < CANDS; k++) {
        float v = -1e38f;
        int at = 1 << 30;
        for (int g = tid; g < ng; g += 512) if (gm[g] > v) v = gm[g], at = g;
        block_best(v, at, sv, si, bv, bi);
        if (tid == 0) grp[k] = bi, gm[bi] = -2e38f;
        __syncthreads();
    }
    float v[2];
    int at[2];
#pragma unroll
    for (int i = 0; i < 2; i++) { const int e = tid + 512 * i; at[i] = grp[e >> 6] * D_GRP + (e & 63), v[i] = r[at[i]]; }
#pragma unroll 1
    for (int k = 0; k < CANDS; k++) {
        const int i = v[1] > v[0] || (v[1] == v[0] && at[1] < at[0]);
        block_best(v[i], at[i], sv, si, bv, bi);
        if (at[0] == bi) v[0] = -2e38f;
        if (at[1] == bi) v[1] = -2e38f;
        if (tid == 0) val[blockIdx.x * CANDS + k] = bv, id[blockIdx.x * CANDS + k] = g0 * D_GRP + bi;
    }
}

struct Codebooks { const bf16 *pred, *succ; };                // [VOCAB][D_RANK], pinned host memory
// block = place j of a conversation. val, cand: the best tokens of a place, `lists` lists of 16 (kernels/drafter_head.cuh); hp: hidden projection by row; ids: the rows' tokens (row 0: the last token)
__global__ void __launch_bounds__(D_RANK) k_choices(const Codebooks cb, int B, int lists, const float* __restrict__ val, const int* __restrict__ cand, const bf16* __restrict__ hp, const int* __restrict__ ids, Choices* __restrict__ out) {
    __shared__ __align__(16) bf16 pre[CANDS * D_RANK], suc[CANDS * D_RANK];   // codebook rows: of the candidates of the place before, of this place
    __shared__ float v[CANDS], h[D_RANK];
    __shared__ int id[2][CANDS];
    const int M = lists * CANDS, r = threadIdx.x, c = blockIdx.x / (B - 1), j = blockIdx.x % (B - 1);
    out += c;
    h[r] = __bfloat162float(hp[(size_t)(c * B + 1 + j) * D_RANK + r]);
    // the best 16 of all lists, by rank: this place's, and those of the place before
    if (r < 2 * M && (r < M || j)) {
        const int back = r / M, e = r % M;
        const float* a = val + (size_t)(blockIdx.x - back) * M;
        const int* b = cand + (size_t)(blockIdx.x - back) * M;
        int k = 0;
        for (int i = 0; i < M; i++) k += a[i] > a[e] || (a[i] == a[e] && b[i] < b[e]);
        if (k < CANDS) { id[back][k] = b[e]; if (!back) v[k] = a[e]; }
    }
    if (!j && r == 0) id[1][0] = ids[c * B];
    __syncthreads();
    // all codebook rows at once: one round trip to the host
    for (int i = r; i < CANDS * D_RANK / 8; i += D_RANK) {
        const int k = i / (D_RANK / 8), q = i % (D_RANK / 8);
        reinterpret_cast<uint4*>(suc)[i] = reinterpret_cast<const uint4*>(cb.succ + (size_t)id[0][k] * D_RANK)[q];
        if (j || !k) reinterpret_cast<uint4*>(pre)[i] = reinterpret_cast<const uint4*>(cb.pred + (size_t)id[1][k] * D_RANK)[q];
    }
    __syncthreads();
    const int a = r / CANDS, k = r % CANDS;                  // candidate k behind candidate a
    if (j || !a) {
        float s = v[k];
        for (int d = 0; d < D_RANK; d++) s += __bfloat162float(pre[a * D_RANK + d]) * h[d] * __bfloat162float(suc[k * D_RANK + d]);
        if (j) out->next[j - 1][a][k] = s; else out->first[k] = s;
    }
    if (!a) out->id[j][k] = id[0][k];
}

}  // namespace gl
