// The attention without rounding to 8 bits (GLIMMER_KV=16): stage 1 of k_attention for one key tile. Q, K, V and the weights are fp16, products and sums fp32, the softmax fp32. K and V of the
// window layers are BF16 in the cache, those of the global layers the trained 4 bits with their published fp16 scale and offset: Meta's INT4 scheme to the letter; fp16 holds both without a loss.
// Everything around it (norms, key segments, folds, gates, fronts, trees) is attention.cuh's, so bits do not depend on the launch or on the number of cards here either.
// One slot of shared memory, filled and read in turn: plain, not tuned. Twice the tensor operations of the INT8 form (128 for 16 rows x 64 keys).
// To be compiled without -use_fast_math and with -fmad=false (../attention_wide.cu): no sum may be put in another order in one of the kernels and not in the others.
#pragma once
#include "attention.cuh"

namespace gl {

#ifndef GL_ON_HOST
DI void mma_h(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {   // c += a [16 rows][16] x b [16][8 columns]
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif
constexpr float UNSEEN = -1e6f;                              // log2 of the weight of a key that the row must not see

// slot: the tile as wide_load leaves it. q: the warp's 16 rows (wide_q_at). M, L: maximum (log2) and weight over 2^M of the sum so far, o: the sum over 2^M, as in the INT8 form
template <bool GLOB> DI void wide_tile(const char* slot, const char* q, const WideRows& r, float (&M)[2], float (&L)[2], float (&o)[16][4]) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const uint32_t *const qw = reinterpret_cast<const uint32_t*>(q) + lane, *const kw = reinterpret_cast<const uint32_t*>(slot) + lane, *const vw = reinterpret_cast<const uint32_t*>(slot + T16_B / 2) + lane;
    float s[8][4];                                           // [j]: keys 8 j + 2 t, + 1 of row g, then of row g + 8
    {
        uint32_t a[8][4];
#pragma unroll
        for (int i = 0; i < 8; i++)
#pragma unroll
            for (int p = 0; p < 4; p++) a[i][p] = qw[(i * 4 + p) * 32];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
            for (int i = 0; i < 8; i++) mma_h(s[j], a[i], kw[(j * 8 + i) * 64], kw[(j * 8 + i) * 64 + 32]);
        }
    }
    float mx[2] = {UNSEEN, UNSEEN}, l[2] = {0.f, 0.f}, al[2], be[2];
#pragma unroll
    for (int h = 0; h < 2; h++) {
        const int row = r.at + (g + 8 * h) / r.nh, k = r.tile * KT + 2 * t - row, ahead = r.last < 0 ? 0 : r.last - row;   // the lane's first key from the row on; how far ahead it may look
#pragma unroll
        for (int j = 0; j < 8; j++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const int x = k + 8 * j + e;
                float& y = s[j][2 * h + e];
                y = x <= ahead && (GLOB || x > -WINDOW) ? y * r.qscale : UNSEEN;
                mx[h] = fmaxf(mx[h], y);
            }
        mx[h] = shmax<4>(mx[h]);
    }
    uint32_t p[4][4];                                        // [16 keys][as a[i] above]
#pragma unroll
    for (int j = 0; j < 8; j++)
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const float x = s[j][2 * h], y = s[j][2 * h + 1], u = x > UNSEEN ? ex2(x - mx[h]) : 0.f, v = y > UNSEEN ? ex2(y - mx[h]) : 0.f;
            l[h] = l[h] + (u + v);
            p[j >> 1][(j & 1) * 2 + h] = hu(__floats2half2_rn(u, v));
        }
#pragma unroll
    for (int h = 0; h < 2; h++) {
        const float m = fmaxf(M[h], mx[h]);
        al[h] = ex2(M[h] - m), be[h] = ex2(mx[h] - m), L[h] = fmaf(L[h], al[h], l[h] * be[h]), M[h] = m;
    }
#pragma unroll
    for (int n = 0; n < 16; n++) {
        float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int i = 0; i < 4; i++) mma_h(c, p[i], vw[(n * 4 + i) * 64], vw[(n * 4 + i) * 64 + 32]);
#pragma unroll
        for (int e = 0; e < 4; e++) o[n][e] = fmaf(o[n][e], al[e >> 1], c[e] * be[e >> 1]);
    }
}

}  // namespace gl
