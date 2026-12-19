#pragma once
// [q35-fzar] decode all-reduce fused into its producer and consumer (TP, rows <= 8): the producer kernels (the o_proj /
// out_proj INT8 GEMV, the MoE down GEMV) push each finished 16-row tile of their partial, rounded to bf16 as the LL16
// all-reduce rounds it, straight into the peers' LL16 receive words (16-byte words: 7 bf16 + a 16-bit tag, 3 words per
// (row, tile)); the consumer (the next HC read's k_hcd_s) polls only the words of the tiles it reads and forms the
// all-reduced value itself, with the arithmetic of allreduce_ll16_kernel MODE 1 (fp32 sum of the bf16 partials in rank
// order, rounded to bf16, added to the residual accumulator y = 0): bit-identical, without the all-reduce kernel and its
// launch boundary. Words live in the receiver's memory (Comm::pll, the LL16 P2P region of the call's slot); the tag is
// the LL16 tag of (epoch, idx), k_hc_mid_dec clears them. No launch since dead-flags / R5.3 (FzAr: a kept kernel arg).
#include <cstdint>
#include <cstdio>
#include <cuda_bf16.h>
#include "../common.h"

struct FzAr {
    uint4* pll[4] = {nullptr, nullptr, nullptr, nullptr};  // receive words per card (Comm::pll)
    const unsigned* epoch = nullptr;                         // CommCounters::epoch
    int ngpu = 0, rank = 0, hwp = 0, idx = 0;                // hwp: words per row (pll_row_words(ll_hidden))
    int pull = 0;  // 1: the producer writes its words into its own memory, the consumer polls the peer's (P2P loads)
    // tail = 1 ([q35-arl]): no tile words; the producer's last block (cnt) runs the LL16 all-reduce of the whole partial
    // (part -> y, allreduce_ll16_kernel MODE 1 arithmetic and word format), so the all-reduce launch and its boundary go
    int tail = 0, h = 0, coal = 1, clear = 1;
    int sig = 0;  // [q35-ear] the producer's blocks only count themselves on cnt[0] (the AR was launched beside it)
    float* y = nullptr;
    const float* part = nullptr;
    unsigned* cnt = nullptr;
};
constexpr int kFzWords = 3;  // words per (row, 16-value tile)
#ifdef __CUDACC__

__device__ __forceinline__ uint32_t fz_tag(const FzAr& f, unsigned ep) { return ((ep * 1024u + (unsigned)f.idx) % 65535u + 1u) << 16; }
// words of `sender` for row t in `owner`'s memory, at the LL16 slot of (epoch, idx)
__device__ __forceinline__ uint4* fz_row(const FzAr& f, int owner, int sender, int t, unsigned ep) {
    const int slot = (int)(((ep & 1u) << 1) | ((unsigned)f.idx & 1u));
    return f.pll[owner] + (((size_t)slot * f.ngpu + sender) * kMaxBatchRows + t) * f.hwp;
}
__device__ __forceinline__ uint32_t fz_bits(float v) {
    const __nv_bfloat16 b = __float2bfloat16(v);
    return *reinterpret_cast<const uint16_t*>(&b);
}
__device__ __forceinline__ float fz_val(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ void fz_st(uint4* p, uint4 v) {
    asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint4 fz_ld(const uint4* p) {
    uint4 v;
    asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}
// producer: warp 0 of a tile's block holds the tile's partial in the m16n8 accumulator layout (lane g = lane / 4 rows g
// and g + 8, columns (rows of the batch) 2 (lane & 3) and + 1: a0 = (g, n0), a1 = (g, n1), a2 = (g + 8, n0), a3 = (g + 8,
// n1)); it pushes the tile's 3 words per batch row to every peer. Called by all 32 lanes of warp 0.
__device__ __forceinline__ void fz_push_tile(const FzAr& f, int tile, int m, float a0, float a1, float a2, float a3) {
    __shared__ float tl[16][9];
    const int lane = threadIdx.x & 31, g = lane >> 2, n0 = 2 * (lane & 3), n1 = n0 + 1;
    if (n0 < m) { tl[g][n0] = a0; tl[g + 8][n0] = a2; }
    if (n1 < m) { tl[g][n1] = a1; tl[g + 8][n1] = a3; }
    __syncwarp();
    if (lane < kFzWords * m) {
        const int t = lane / kFzWords, k = lane % kFzWords;
        const unsigned ep = *f.epoch;
        const uint32_t tag = fz_tag(f, ep);
        uint32_t b[7];
#pragma unroll
        for (int e = 0; e < 7; e++) {
            const int r = 7 * k + e;
            b[e] = r < 16 ? fz_bits(tl[r][t]) : 0u;
        }
        const uint4 wd = make_uint4(b[0] | (b[1] << 16), b[2] | (b[3] << 16), b[4] | (b[5] << 16), b[6] | tag);
        if (f.pull) fz_st(fz_row(f, f.rank, f.rank, t, ep) + tile * kFzWords + k, wd);  // local words, read by the peers
        else
            for (int g2 = 0; g2 < f.ngpu; g2++)
                if (g2 != f.rank) fz_st(fz_row(f, g2, f.rank, t, ep) + tile * kFzWords + k, wd);
    }
}
// value p (0..15) of a tile from its 3 words
__device__ __forceinline__ uint32_t fz_pick(const uint4& w, int e) {
    const uint32_t u = e < 2 ? w.x : e < 4 ? w.y : e < 6 ? w.z : w.w;
    return (e & 1) && e < 6 ? (u >> 16) : (u & 0xFFFFu);
}
// consumer: the all-reduced values of tile positions p0, p0 + 1, p0 + 8, p0 + 9 (p0 = 2 (lane & 3), the m16n8k16 B
// fragment of a 16-column chunk) of row t; own = this card's fp32 partial at the tile's column 0. Each peer's words
// are polled until the tag matches. Arithmetic of allreduce_ll16_kernel MODE 1: acc = 0 + bf16(partial_0) + bf16(
// partial_1) ... (rank order), rounded to bf16, r = 0 + acc (the residual accumulator y is 0 here).
__device__ __forceinline__ void fz_y4(const FzAr& f, const float* __restrict__ own, int t, int tile, int p0, unsigned ep,
                                      uint32_t tag, float& r0, float& r1, float& r8, float& r9) {
    const int ps[4] = {p0, p0 + 1, p0 + 8, p0 + 9};
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int g = 0; g < f.ngpu; g++) {
        if (g == f.rank) {
#pragma unroll
            for (int i = 0; i < 4; i++) acc[i] += fz_val(fz_bits(own[ps[i]]));
            continue;
        }
        const uint4* wp = fz_row(f, f.rank, g, t, ep) + tile * kFzWords;
        // the words this lane needs: p0 / p0 + 1 in word p0 / 7 (p0 + 1 may be in the next), p0 + 8 / + 9 likewise
        const int wa = p0 / 7, wb = (p0 + 9) / 7;
        uint4 w[kFzWords];
#pragma unroll
        for (int k = 0; k < kFzWords; k++) {
            if (k < wa || k > wb) continue;
            uint4 u = fz_ld(wp + k);
            for (unsigned it = 0; (u.w & 0xFFFF0000u) != tag; it++) {
                u = fz_ld(wp + k);
                if (it == (1u << 25)) {  // a peer that never sends: stop loudly instead of hanging the step
                    printf("[fzar] rank %d: no words from %d (row %d tile %d tag %08x, seen %08x)\n", f.rank, g, t, tile, tag, u.w);
                    __trap();
                }
            }
            w[k] = u;
        }
#pragma unroll
        for (int i = 0; i < 4; i++) acc[i] += fz_val(fz_pick(w[ps[i] / 7], ps[i] % 7));
    }
    r0 = 0.f + fz_val(fz_bits(acc[0]));
    r1 = 0.f + fz_val(fz_bits(acc[1]));
    r8 = 0.f + fz_val(fz_bits(acc[2]));
    r9 = 0.f + fz_val(fz_bits(acc[3]));
}
// [q35-arl] the all-reduce of allreduce_ll16_kernel MODE 1 (2+ ranks, all-to-all over P2P LL16 words, the bf16-rounded
// sum added to y) run by one block (all its threads) after the producer's other blocks: stores of every word first,
// then the polls; same word format, tag, slot, value mapping and per-value arithmetic (bit-identical)
__device__ __forceinline__ void fz_tail_ar(const FzAr& f, int m) {
    const unsigned ep = *f.epoch;
    const uint32_t tag = fz_tag(f, ep);
    const int h = f.h, hw = (h + 6) / 7;
    auto cidx = [&](int w, int e) { return f.coal ? w + hw * e : 7 * w + e; };
    const int n = m * hw;
    for (int it = threadIdx.x; it < n; it += blockDim.x) {
        const int row = it / hw, w = it % hw;
        const float* pr = f.part + (size_t)row * h;
        uint32_t b[7];
#pragma unroll
        for (int e = 0; e < 7; e++) b[e] = cidx(w, e) < h ? fz_bits(__ldcg(pr + cidx(w, e))) : 0u;
        const uint4 mine = make_uint4(b[0] | (b[1] << 16), b[2] | (b[3] << 16), b[4] | (b[5] << 16), b[6] | tag);
        for (int g = 0; g < f.ngpu; g++)
            if (g != f.rank) fz_st(fz_row(f, g, f.rank, row, ep) + w, mine);
    }
    for (int it = threadIdx.x; it < n; it += blockDim.x) {
        const int row = it / hw, w = it % hw;
        const float* pr = f.part + (size_t)row * h;
        float* rr = f.y + (size_t)row * h;
        float acc[7] = {};
        for (int g = 0; g < f.ngpu; g++) {
            uint4 u;
            if (g == f.rank) {
                uint32_t b[7];
#pragma unroll
                for (int e = 0; e < 7; e++) b[e] = cidx(w, e) < h ? fz_bits(__ldcg(pr + cidx(w, e))) : 0u;
                u = make_uint4(b[0] | (b[1] << 16), b[2] | (b[3] << 16), b[4] | (b[5] << 16), b[6] | tag);
            } else {
                const uint4* src = fz_row(f, f.rank, g, row, ep) + w;
                u = fz_ld(src);
                for (unsigned sp = 0; (u.w & 0xFFFF0000u) != tag; sp++) {
                    u = fz_ld(src);
                    if (sp == (1u << 25)) {
                        printf("[arl] rank %d: no words from %d (row %d word %d tag %08x, seen %08x)\n", f.rank, g, row, w, tag, u.w);
                        __trap();
                    }
                }
                if (f.clear) fz_st(const_cast<uint4*>(src), make_uint4(0u, 0u, 0u, 0u));
            }
            acc[0] += fz_val(u.x & 0xFFFFu); acc[1] += fz_val(u.x >> 16);
            acc[2] += fz_val(u.y & 0xFFFFu); acc[3] += fz_val(u.y >> 16);
            acc[4] += fz_val(u.z & 0xFFFFu); acc[5] += fz_val(u.z >> 16);
            acc[6] += fz_val(u.w & 0xFFFFu);
        }
#pragma unroll
        for (int e = 0; e < 7; e++) {
            const int i = cidx(w, e);
            if (i >= h) break;
            const float a = fz_val(fz_bits(acc[e]));
            rr[i] = rr[i] + a;
        }
    }
}
// [q35-ear] producer block done (all threads call it after their stores): count the block for the early AR
__device__ __forceinline__ void fz_signal(const FzAr& f) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        atomicAdd(f.cnt, 1u);
    }
}
// producer tail: every thread of every block calls it once its block's stores are done; the last block runs the AR
__device__ __forceinline__ void fz_tail(const FzAr& f, int m) {
    __shared__ unsigned s_last;
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        s_last = atomicAdd(f.cnt, 1u) == gridDim.x * gridDim.y * gridDim.z - 1;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    if (threadIdx.x == 0) *f.cnt = 0u;
    fz_tail_ar(f, m);
}
#endif  // __CUDACC__
