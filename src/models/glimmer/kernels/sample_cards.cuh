// The head's rows on several cards: every card computes the logits of its slice of the vocabulary, card 0 samples. A row's best tokens are among the best of
// each slice, so the others send only those (a few KB per row): `k_head_send`. Card 0 puts them into its own rows, all other foreign columns are far below:
// `k_head_fill`. Such a row gives the same token as the whole one if the rule takes the largest logit or a top_k of at most H_TOP and changes no logit
// (no bias, penalty, mask, ban), and the same H_TOP best tokens for the drafter. Other rows need the slices as a whole (Impl::whole_rows).
// The words lie at card 0, or in host memory without P2P; the reader sets them back to EMPTY (exchange_link.cuh).
#pragma once
#include "exchange_link.cuh"
#include "sample.cuh"

namespace gl {

constexpr int H_TOP = 64, H_WANT = 2 * H_TOP, H_MOST = 1023, H_BINS = 256;   // tokens that are certain to be sent, twice as many as needed; entries of a row; steps of the threshold
constexpr float H_NONE = -1e38f;
DI void st8v(uint2* p, uint32_t a, uint32_t b) { asm volatile("st.volatile.global.u64 [%0], %1;" ::"l"(p), "l"((unsigned long long)b << 32 | a) : "memory"); }
DI uint2 ld8v(const uint2* p) { unsigned long long v; asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return make_uint2((uint32_t)v, (uint32_t)(v >> 32)); }

// z [row][VOCAB]: this card's columns are c0 .. c0 + cn - 1 (whole groups of 64). out [row][H_MOST + 1]: {entries, 0}, then {logit, token}
// SERIAL: the walk over the bins as a loop (the form before; for the bench)
template <bool SERIAL> __global__ void __launch_bounds__(S_TH) k_head_send(const float* __restrict__ z, int c0, int cn, uint2* __restrict__ out) {
    __shared__ float gm[S_NG], sv[S_TH / 32], lv[H_MOST];
    __shared__ int within[H_BINS], si[S_TH / 32], sj[S_TH / 32], li[H_MOST], near[S_NG], ln, n;
    const int tid = threadIdx.x, ng = cn / S_GRP;
    const float* r = z + (size_t)blockIdx.x * VOCAB + c0;
    out += (size_t)blockIdx.x * (H_MOST + 1);
    float top = -1e38f, low = 1e38f;
    for (int g = tid; g < ng; g += S_TH) {
        float x = -1e38f;
#pragma unroll
        for (int i = 0; i < S_GRP / 4; i++) { const float4 f = reinterpret_cast<const float4*>(r + (size_t)g * S_GRP)[i]; x = fmaxf(x, fmaxf(fmaxf(f.x, f.y), fmaxf(f.z, f.w))); }
        gm[g] = x, top = fmaxf(top, x), low = fminf(low, x);
    }
    if (tid < H_BINS) within[tid] = 0;
    if (tid == 0) ln = n = 0;
    int at = 0;
    s_best(top, at, sv, si);
    low = -low, at = 0, s_best(low, at, sv, si), low = -low;
    if (!(top - low < 1e30f)) { if (tid == 0) st8v(out, 0, 0); return; }   // not finite: card 0 knows it from the row's largest value
    // a distance from the largest logit within which at least H_WANT groups have a token
    const float step = fmaxf((top - low) * (1.f / H_BINS), 1e-6f);
    for (int g = tid; g < ng; g += S_TH) atomicAdd(within + min(H_BINS - 1, (int)((top - gm[g]) / step)), 1);
    __syncthreads();
    int q = 0;
    if (SERIAL) for (int c = 0; q < H_BINS - 1 && (c += within[q]) < H_WANT; q++) {}
    else q = s_reach(within, H_BINS, H_WANT, H_BINS - 1, si, sj);
    const float D = (q + 1.01f) * step;
    for (int g = tid; g < ng; g += S_TH) if (top - gm[g] < D) near[atomicAdd(&ln, 1)] = g;
    __syncthreads();
    for (int e = tid; e < ln * S_GRP; e += S_TH) {
        const int i = near[e / S_GRP] * S_GRP + e % S_GRP;
        if (!(top - r[i] < D)) continue;
        const int k = atomicAdd(&n, 1);
        if (k < H_MOST) lv[k] = r[i], li[k] = i;
    }
    __syncthreads();
    int m = n;
    if (m > H_MOST) {                                        // nearly equal logits: exactly the H_WANT best ones, one after the other
        float v = 1e38f;
        int id = -1;
        m = H_WANT;
        for (int k = 0; k < H_WANT; k++) {
            float b = -1e38f;
            int bi = 1 << 30;
            for (int i = tid; i < cn; i += S_TH) {
                const float x = r[i];
                if ((x < v || (x == v && i > id)) && (x > b || (x == b && i < bi))) b = x, bi = i;
            }
            s_best(b, bi, sv, si);
            v = b, id = bi;
            if (tid == 0) lv[k] = b, li[k] = bi;
        }
        __syncthreads();
    }
    for (int k = tid; k < m; k += S_TH) st8v(out + 1 + k, __float_as_uint(lv[k]), (uint32_t)(c0 + li[k]));
    if (tid == 0) st8v(out, (uint32_t)m, 0);
}

// Card 0: its columns are 0 .. cn - 1; in[g]: the words of card g, 1 .. ng - 1
struct HeadWords { uint2* in[NG_MAX]; };
__global__ void __launch_bounds__(S_TH) k_head_fill(float* __restrict__ z, int cn, const HeadWords w, int ng) {
    __shared__ int m;
    const int tid = threadIdx.x;
    float* r = z + (size_t)blockIdx.x * VOCAB;
    for (int i = cn + tid * 4; i < VOCAB; i += S_TH * 4) *reinterpret_cast<float4*>(r + i) = make_float4(H_NONE, H_NONE, H_NONE, H_NONE);
    __syncthreads();
    auto take = [](uint2* p) {
        uint2 v = ld8v(p);
        for (Patience wait; v.y == EMPTY16; v = ld8v(p)) wait();
        st8v(p, EMPTY16, EMPTY16);
        return v;
    };
    for (int g = 1; g < ng; g++) {
        uint2* p = w.in[g] + (size_t)blockIdx.x * (H_MOST + 1);
        if (tid == 0) m = (int)take(p).x;
        __syncthreads();
        for (int k = tid; k < m; k += S_TH) { const uint2 v = take(p + 1 + k); r[v.y] = __uint_as_float(v.x); }
        __syncthreads();
    }
}
static_assert(VOCAB % 4 == 0 && S_GRP % 4 == 0, "whole float4");
}  // namespace gl
