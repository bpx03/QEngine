// [q27-rows] W4A8 decode GEMM for batched steps of 17..64 rows (gemm_d8).
//
// The prefill W4A8 kernel (gemm_i8v) streams the weights straight into registers; at decode row counts (one 64-token
// tile) it is latency-bound (ncu, gate_up 64 rows: long-scoreboard stalls, tensor pipe 44 % busy, 3.6 warps per
// scheduler): 50-60 % of DRAM bandwidth for every tile choice, plus an x_to_i8 pre-pass and an sk_reduce pass.
// Here the weights AND the int8 activations go through a cp.async shared-memory pipeline (NST stages of one 128-k
// weight group of a 256-row block: bytes in flight without registers), 16 warps x one 16-row tile each (MT 1) or
// 8 warps x two tiles (MT 2, NT 7 / 8) x all NT n8 token tiles. [q27-r64] NT 8 also carries the unit's weight scales in
// the stage: at 252 registers their plain loads (issued before the stage wait) were exposed (ncu long-scoreboard 4x).
//
// Work split: a persistent grid of G = SMs x resident blocks takes equal ranges of the flattened (256-row block rb,
// 128-k group) space (stream-K). The segment of a row block holding c = 0 (its owner) adds the other segments'
// fp32 partials in k order (each from the one block that starts inside rb: slot = that block's index), so the sum
// order depends only on (N, K, G): deterministic for a given card. Partials are published with a release flag that
// the owner resets after use (self-cleaning: graph replays need no memset). A non-owner segment is always the first
// segment of its block (processed at once), an owner segment that waits is its block's last one: no long waits.
//
// Numerics (as gemm_i8v + x_to_i8_kernel<64>): x per (token, 64-k group) scale sc = (amax / 127) with 22 significant
// bits, q = rn(x / sc); weights exact: nibble u -> 16 (u - 8) as int8 (one LOP3; the 1/16 is folded into the weight
// scale); int32 accumulator over the 64-k chunk starting at the bit pattern of M = 1.5 * 2^23 (|sum| < 2^21), so
// float(acc) - M is the exact sum; per chunk f += (sum) * (sw[row] / 16 * sx[token]).
//
// Packed x layout (d8_quant writes it): per token and 64-k chunk 64 bytes, lane t's 16 bytes contiguous:
// byte t * 16 + j * 4 + e <- k = 16 j + 2 t + {0, 8, 1, 9}[e]: the A fragment slots of the W4 layout (repack_w4).
// Records xs[chunk][64 tokens][2] = (sx, -M sx) (M sx exact: sx has 22 significant bits).
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <algorithm>
#include <mutex>

#include "../../../common/env.h"
#include "gemm_d8.cuh"

namespace {

constexpr int kD8Rows = 256, kD8Threads = 512, kD8MaxT = 64;
constexpr float kD8Magic = 12582912.f;  // 1.5 * 2^23
constexpr uint32_t kD8MagicBits = 0x4B400000u;

__device__ __forceinline__ void d8_cp16(unsigned smem, const void* gmem, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(smem), "l"(gmem), "r"(bytes));
}
__device__ __forceinline__ void d8_commit() { asm volatile("cp.async.commit_group;"); }
template <int N> __device__ __forceinline__ void d8_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N)); }

__device__ __forceinline__ void d8_mma_init(uint32_t c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                            uint32_t b0, uint32_t b1) {
    asm(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%10,%10,%10,%10};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(kD8MagicBits));
}
__device__ __forceinline__ void d8_mma(uint32_t c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                       uint32_t b1) {
    asm(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// nibbles of rows g (low) / g + 8 (high) -> 16 (u - 8) as int8 (4 values each)
__device__ __forceinline__ uint32_t d8_lo(uint32_t q) { return ((q & 0x0F0F0F0Fu) << 4) ^ 0x80808080u; }
__device__ __forceinline__ uint32_t d8_hi(uint32_t q) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0x6A;" : "=r"(r) : "r"(q), "n"(0xF0F0F0F0u), "n"(0x80808080u));  // (q & m) ^ x
    return r;
}
// owner wait for a published partial (review M1: a wait that does not end, ~2^34 clocks ~10 s, traps instead of
// hanging); out of line so its registers stay out of the main loop
__device__ __noinline__ void d8_wait_flag(int* f) {
    unsigned v = 0;
    const long long t0 = clock64();
    do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(f) : "memory");
        if (!v && clock64() - t0 > (1ll << 34)) __trap();
    } while (v == 0);
}
__device__ __forceinline__ float d8_silu(float x) { return x / (1.f + __expf(-x)); }

// stage = one 128-k weight group (2 chunks of 64 k) of a 256-row block = 16 tiles of 16 rows; 512 / MT threads, warp w
// owns tiles w MT .. w MT + MT - 1 (MT = 2: each x fragment feeds 2 MMAs, half the shared-memory x reads per MMA)
template <int NT>
struct D8Smem {
    static constexpr int W = kD8Rows * 64;  // 256 rows x 128 k x 4 bit: [chunk][tile][lane][16 B]
    static constexpr int X = NT * 8 * 128;  // tokens x 128 int8: [token][chunk][64 B] (halves swapped for odd tokens)
    static constexpr int S = NT * 8 * 16;   // token records (sx, -M sx) [chunk][NT * 8][2]
    static constexpr bool SCL = NT >= 8;    // [q27-r64] weight scales of the unit in the stage: [tile][16 rows] bf16
    static constexpr int SC = SCL ? 16 * 32 : 0;
    static constexpr int STAGE = W + X + S + SC;
};

// y: fp32 [T][ldy] (glu = 0) or the bf16 activations act [T][ldy] (glu = 1: rows g / g + 8 of a 16-row tile are gate /
// up of column row0 / 2 + g). part / flags: per-block partial slots + release flags (zero at rest). gq / gs (GLU): the
// packed int8 copy of act + records for the next GEMM.
template <int NT, int NST, int MT>
__global__ void __launch_bounds__(512 / MT, 1)
    gemm_d8_kernel(const uint4* __restrict__ wq, const bf16* __restrict__ ws, int N, int K,
                   const int8_t* __restrict__ xq, const float* __restrict__ xs, int T, float* __restrict__ y, int ldy,
                   int glu, float4* __restrict__ part, int* __restrict__ flags, int8_t* __restrict__ gq,
                   float* __restrict__ gs) {
    using S = D8Smem<NT>;
    constexpr int TH = 512 / MT;
    __shared__ float s_amax[16][kD8MaxT];  // GLU quantization: per-tile amax per token
    extern __shared__ __align__(128) unsigned char d8_smem[];
    const unsigned sm0 = __cvta_generic_to_shared(d8_smem);
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int C = K >> 6, P = C >> 1;  // 64-k chunks, 128-k groups (= work units per row block)
    const int G = gridDim.x, b = blockIdx.x;
    const int total = (N / kD8Rows) * P;
    auto bstart = [&](int bb) { return (int)((long long)total * bb / G); };
    const int start = bstart(b), end = bstart(b + 1);
    const int n_u = end - start;

    // stage loader: the block's groups in order (lrb, lp), counters advanced per call
    int lrb = start / P, lp = start % P, li = 0;
    constexpr int XP = NT * 64;  // 16-B parts of the x tile
    const bool sld = tid < NT * 8;
    const int sch = tid / (NT * 4), st0 = (tid % (NT * 4)) * 2, snb = min(16, max(0, (T - st0) * 8));
    const float* ssrc = xs + ((size_t)sch * kD8MaxT + (snb ? st0 : 0)) * 2;
    auto load = [&](int s) {
        const unsigned base = sm0 + s * S::STAGE;
        if (li < n_u) {
#pragma unroll
            for (int mt = 0; mt < MT; mt++) {
                const int tl = w * MT + mt;
                const uint4* wsrc = wq + ((size_t)(lrb * 16 + tl) * C + 2 * lp) * 32 + lane;
                d8_cp16(base + tl * 512 + lane * 16, wsrc, 16);
                d8_cp16(base + (16 + tl) * 512 + lane * 16, wsrc + 32, 16);
            }
#pragma unroll
            for (int j = 0; j < (XP + TH - 1) / TH; j++) {
                const int idx = tid + j * TH;
                if (idx < XP) {
                    const int xtok = idx >> 3, xpt = idx & 7;
                    const bool ok = xtok < T;
                    d8_cp16(base + S::W + xtok * 128 + ((xpt * 16) ^ ((xtok & 1) * 64)),
                            xq + (size_t)(ok ? xtok : 0) * K + lp * 128 + xpt * 16, ok ? 16 : 0);
                }
            }
            if (sld) d8_cp16(base + S::W + S::X + tid * 16, ssrc + (size_t)(2 * lp) * kD8MaxT * 2, snb);
            if constexpr (S::SCL) {  // (the last warp: 16 tiles x 32 B)
                if (tid >= TH - 32) {
                    const int c = tid - (TH - 32);
                    d8_cp16(base + S::W + S::X + S::S + c * 16, ws + ((size_t)(lrb * 16 + (c >> 1)) * P + lp) * 16 + (c & 1) * 8, 16);
                }
            }
            li++;
            if (++lp == P) { lp = 0; lrb++; }
        }
        d8_commit();
    };

#pragma unroll
    for (int s = 0; s < NST - 1; s++) load(s);
    float f[MT][NT][4];
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int nt = 0; nt < NT; nt++) f[mt][nt][0] = f[mt][nt][1] = f[mt][nt][2] = f[mt][nt][3] = 0.f;
    int rb = start / P, p = start % P;  // group being computed
    bool owner = p == 0;                // the current segment holds k = 0 of its row block
    int slot = 0;
    for (int i = 0; i < n_u; i++) {
        // weight scales of rows g / g + 8 of each tile (1/16 folded in): issued before the wait
        float swr[MT][2];
        if constexpr (!S::SCL) {
#pragma unroll
            for (int mt = 0; mt < MT; mt++) {
                const bf16* wsp = ws + ((size_t)(rb * 16 + w * MT + mt) * P + p) * 16 + g;
                swr[mt][0] = __bfloat162float(wsp[0]);
                swr[mt][1] = __bfloat162float(wsp[8]);
            }
        }
        d8_wait<NST - 2>();
        __syncthreads();
        load(slot == 0 ? NST - 1 : slot - 1);
        const unsigned char* sb = d8_smem + slot * S::STAGE;
        if constexpr (S::SCL) {
            const bf16* scs = reinterpret_cast<const bf16*>(sb + S::W + S::X + S::S);
#pragma unroll
            for (int mt = 0; mt < MT; mt++) {
                swr[mt][0] = __bfloat162float(scs[(w * MT + mt) * 16 + g]);
                swr[mt][1] = __bfloat162float(scs[(w * MT + mt) * 16 + g + 8]);
            }
        }
        uint32_t a[MT][2][8];  // [tile][chunk][the two k32 steps' A fragments]
        float sw[MT][2];
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
#pragma unroll
            for (int ch = 0; ch < 2; ch++) {
                const uint4 q = *reinterpret_cast<const uint4*>(sb + (ch * 16 + w * MT + mt) * 512 + lane * 16);
                a[mt][ch][0] = d8_lo(q.x); a[mt][ch][1] = d8_hi(q.x); a[mt][ch][2] = d8_lo(q.y); a[mt][ch][3] = d8_hi(q.y);
                a[mt][ch][4] = d8_lo(q.z); a[mt][ch][5] = d8_hi(q.z); a[mt][ch][6] = d8_lo(q.w); a[mt][ch][7] = d8_hi(q.w);
            }
            sw[mt][0] = swr[mt][0] * 0.0625f;
            sw[mt][1] = swr[mt][1] * 0.0625f;
        }
        const float* ss = reinterpret_cast<const float*>(sb + S::W + S::X);
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            const unsigned char* xr = sb + S::W + (nt * 8 + g) * 128 + t * 16;
            const int sx = (g & 1) * 64;
            const uint4 x0 = *reinterpret_cast<const uint4*>(xr + sx);
            const uint4 x1 = *reinterpret_cast<const uint4*>(xr + (64 ^ sx));
            // (sx, -M sx) of tokens 2t, 2t + 1, chunks 0 / 1
            const float4 s0 = *reinterpret_cast<const float4*>(ss + (nt * 8 + 2 * t) * 2);
            const float4 s1 = *reinterpret_cast<const float4*>(ss + NT * 16 + (nt * 8 + 2 * t) * 2);
#pragma unroll
            for (int mt = 0; mt < MT; mt++) {
                uint32_t c0[4], c1[4];
                d8_mma_init(c0, a[mt][0][0], a[mt][0][1], a[mt][0][2], a[mt][0][3], x0.x, x0.y);
                d8_mma(c0, a[mt][0][4], a[mt][0][5], a[mt][0][6], a[mt][0][7], x0.z, x0.w);
                d8_mma_init(c1, a[mt][1][0], a[mt][1][1], a[mt][1][2], a[mt][1][3], x1.x, x1.y);
                d8_mma(c1, a[mt][1][4], a[mt][1][5], a[mt][1][6], a[mt][1][7], x1.z, x1.w);
                // (c - M) * sx exactly (sx has 22 significant bits: M sx is exact), per chunk; sw per group
                f[mt][nt][0] = fmaf(fmaf(__uint_as_float(c0[0]), s0.x, s0.y) + fmaf(__uint_as_float(c1[0]), s1.x, s1.y), sw[mt][0], f[mt][nt][0]);
                f[mt][nt][1] = fmaf(fmaf(__uint_as_float(c0[1]), s0.z, s0.w) + fmaf(__uint_as_float(c1[1]), s1.z, s1.w), sw[mt][0], f[mt][nt][1]);
                f[mt][nt][2] = fmaf(fmaf(__uint_as_float(c0[2]), s0.x, s0.y) + fmaf(__uint_as_float(c1[2]), s1.x, s1.y), sw[mt][1], f[mt][nt][2]);
                f[mt][nt][3] = fmaf(fmaf(__uint_as_float(c0[3]), s0.z, s0.w) + fmaf(__uint_as_float(c1[3]), s1.z, s1.w), sw[mt][1], f[mt][nt][3]);
            }
        }
        slot = slot + 1 == NST ? 0 : slot + 1;
        const bool last = p == P - 1 || i + 1 == n_u;
        if (!last) { p++; continue; }
        // segment of row block rb ends here
        if (!owner) {  // publish the partial (slot = this block), release
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int nt = 0; nt < NT; nt++)
                    part[(((size_t)b * MT + mt) * NT + nt) * TH + tid] = make_float4(f[mt][nt][0], f[mt][nt][1], f[mt][nt][2], f[mt][nt][3]);
            __threadfence();
            __syncthreads();
            if (tid == 0) asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(flags + b), "r"(1) : "memory");
        } else {
            // the rest of rb: blocks starting inside it, in k order
            const int rend = (rb + 1) * P;
            for (int bb = b + 1; bb < G && bstart(bb) < rend; bb++) {
                if (tid == 0) d8_wait_flag(flags + bb);
                __syncthreads();
#pragma unroll
                for (int mt = 0; mt < MT; mt++)
#pragma unroll
                    for (int nt = 0; nt < NT; nt++) {
                        const float4 pp = __ldcg(part + (((size_t)bb * MT + mt) * NT + nt) * TH + tid);
                        f[mt][nt][0] += pp.x; f[mt][nt][1] += pp.y; f[mt][nt][2] += pp.z; f[mt][nt][3] += pp.w;
                    }
                __syncthreads();
                if (tid == 0) flags[bb] = 0;
            }
            if (glu && gq) {
                // GLU + the packed int8 input of the next GEMM (down): this block owns act columns rb * 128 .. + 127 =
                // two whole 64-k chunks (tiles 0-7 / 8-15); per (token, chunk) amax over 8 lanes x 8 tiles. The values
                // quantized are the bf16 activations (as d8_quant reading act would see them)
                bf16* act = reinterpret_cast<bf16*>(y);
                float v[MT][NT][2];
#pragma unroll
                for (int mt = 0; mt < MT; mt++) {
                    const int tl = w * MT + mt, col = (rb * 16 + tl) * 8 + g;
#pragma unroll
                    for (int nt = 0; nt < NT; nt++) {
                        const int t0 = nt * 8 + 2 * t, t1 = t0 + 1;
                        const bf16 h0 = __float2bfloat16(d8_silu(f[mt][nt][0]) * f[mt][nt][2]);
                        const bf16 h1 = __float2bfloat16(d8_silu(f[mt][nt][1]) * f[mt][nt][3]);
                        if (t0 < T) act[(size_t)t0 * ldy + col] = h0;
                        if (t1 < T) act[(size_t)t1 * ldy + col] = h1;
                        v[mt][nt][0] = __bfloat162float(h0);
                        v[mt][nt][1] = __bfloat162float(h1);
                        float m0 = fabsf(v[mt][nt][0]), m1 = fabsf(v[mt][nt][1]);
#pragma unroll
                        for (int o = 4; o < 32; o <<= 1) {
                            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o));
                            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o));
                        }
                        if (g == 0) { s_amax[tl][t0] = m0; s_amax[tl][t1] = m1; }
                    }
                }
                __syncthreads();
#pragma unroll
                for (int mt = 0; mt < MT; mt++) {
                    const int tl = w * MT + mt, cc = (tl & 7) * 8 + g, ch = rb * 2 + (tl >> 3);
                    const int r16 = cc & 15, pos = ((r16 & 7) >> 1) * 16 + (cc >> 4) * 4 + ((r16 & 1) << 1 | (r16 >> 3));
#pragma unroll
                    for (int nt = 0; nt < NT; nt++)
#pragma unroll
                        for (int e = 0; e < 2; e++) {
                            const int tk = nt * 8 + 2 * t + e;
                            float mx = 0.f;
#pragma unroll
                            for (int ww = 0; ww < 8; ww++) mx = fmaxf(mx, s_amax[(tl & 8) + ww][tk]);
                            const float sc = mx > 1e-30f ? __uint_as_float(__float_as_uint(mx / 127.f) & ~3u) : 0.f;
                            const float inv = mx > 1e-30f ? __frcp_rn(sc) : 0.f;
                            if (tk < T) {
                                gq[(size_t)tk * (N / 2) + ch * 64 + pos] = (int8_t)__float2int_rn(v[mt][nt][e] * inv);
                                if ((tl & 7) == 0 && g == 0)
                                    *reinterpret_cast<float2*>(gs + ((size_t)ch * kD8MaxT + tk) * 2) = make_float2(sc, -kD8Magic * sc);
                            }
                        }
                }
                __syncthreads();  // (s_amax reused by the next segment)
            } else {
#pragma unroll
                for (int mt = 0; mt < MT; mt++) {
                    const int row0 = (rb * 16 + w * MT + mt) * 16;
#pragma unroll
                    for (int nt = 0; nt < NT; nt++) {
                        const int t0 = nt * 8 + 2 * t, t1 = t0 + 1;
                        if (glu) {
                            bf16* act = reinterpret_cast<bf16*>(y);
                            const int col = row0 / 2 + g;
                            if (t0 < T) act[(size_t)t0 * ldy + col] = __float2bfloat16(d8_silu(f[mt][nt][0]) * f[mt][nt][2]);
                            if (t1 < T) act[(size_t)t1 * ldy + col] = __float2bfloat16(d8_silu(f[mt][nt][1]) * f[mt][nt][3]);
                        } else {
                            if (t0 < T) { y[(size_t)t0 * ldy + row0 + g] = f[mt][nt][0]; y[(size_t)t0 * ldy + row0 + g + 8] = f[mt][nt][2]; }
                            if (t1 < T) { y[(size_t)t1 * ldy + row0 + g] = f[mt][nt][1]; y[(size_t)t1 * ldy + row0 + g + 8] = f[mt][nt][3]; }
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int mt = 0; mt < MT; mt++)
#pragma unroll
            for (int nt = 0; nt < NT; nt++) f[mt][nt][0] = f[mt][nt][1] = f[mt][nt][2] = f[mt][nt][3] = 0.f;
        rb++; p = 0; owner = true;
    }
    d8_wait<0>();
}

// bf16 x [T][ldx] -> packed int8 xq [T][K] + records xs [K/64][64][2]; one thread per (token, 16 k): the 4 threads of a
// 64-k chunk share the amax (shuffles), thread j writes the bytes of its 16 k (k = 16 j + 2 t + {0, 8, 1, 9}) into the
// 4 lane groups t of the packed chunk
__global__ void d8_quant_kernel(const bf16* __restrict__ x, int ldx, int K, int T, int8_t* __restrict__ xq,
                                float* __restrict__ xs) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, tok = blockIdx.y;  // (blockDim multiple of 4, K / 16 threads)
    const int c = i >> 2, j = i & 3;
    const bool ok = i < K / 16 && tok < T;
    float v[16];
    float mx = 0.f;
    if (ok) {
        const bf16* r = x + (size_t)tok * ldx + c * 64 + j * 16;
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const uint4 p = *reinterpret_cast<const uint4*>(r + 8 * h);
            const uint32_t ww[4] = {p.x, p.y, p.z, p.w};
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ww[e]));
                v[8 * h + 2 * e] = f.x;
                v[8 * h + 2 * e + 1] = f.y;
                mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
    }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    if (!ok) return;
    // (review nit: an amax below 1e-30 counts as 0: its scale would be subnormal, flushed under fast math)
    const float sc = mx > 1e-30f ? __uint_as_float(__float_as_uint(mx / 127.f) & ~3u) : 0.f;
    const float inv = mx > 1e-30f ? __frcp_rn(sc) : 0.f;
    int8_t* dst = xq + (size_t)tok * K + c * 64 + j * 4;
#pragma unroll
    for (int tt = 0; tt < 4; tt++) {
        const uint32_t wd = (uint32_t)(__float2int_rn(v[2 * tt] * inv) & 0xFF) |
                            (uint32_t)(__float2int_rn(v[2 * tt + 8] * inv) & 0xFF) << 8 |
                            (uint32_t)(__float2int_rn(v[2 * tt + 1] * inv) & 0xFF) << 16 |
                            (uint32_t)(__float2int_rn(v[2 * tt + 9] * inv) & 0xFF) << 24;
        *reinterpret_cast<uint32_t*>(dst + tt * 16) = wd;
    }
    if (j == 0) *reinterpret_cast<float2*>(xs + ((size_t)c * kD8MaxT + tok) * 2) = make_float2(sc, -kD8Magic * sc);
}

// [q27-rows review L2] per device (not per thread): one set of workspaces per card for the process, allocated once
// (gemm_d8_prepare at model load, before the KV pool is sized: review L1) and reused by later engines on that card.
// The pending hand-off fields are touched only by the thread that drives the card.
struct D8Ws {
    bool ready = false;
    int grid[9] = {}, sms = 0;  // [NT] 3..8
    bool uniform = true;  // every NT runs on the same grid (head4: a row's screen values independent of the row count)
    float4* part = nullptr;
    int* flags = nullptr;
    int8_t* xq = nullptr;
    float* xs = nullptr;
    int8_t* gq = nullptr;  // the GLU epilogue's int8 output (input of the next GEMM, down)
    float* gs = nullptr;
    const void* pend = nullptr;  // act buffer whose int8 copy is in gq / gs (rows pend_t, k pend_k)
    int pend_t = 0, pend_k = 0;
    const void* glu_y = nullptr;  // [review H1] the act buffer the last d8 GLU wrote (bf16 only: no XH copy)
};
constexpr int kD8Devs = 16;
D8Ws g_d8[kD8Devs];
std::mutex g_d8_mu;
D8Ws& d8_ws() {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CHECK(dev >= 0 && dev < kD8Devs, "gemm_d8: device %d", dev);
    return g_d8[dev];
}
// 4 stages where they fit beside the 4 KB static GLU buffer, else 3; MT = 2 (8 warps x 2 tiles) for NT 7 / 8.
// [q27-r64] NT 8 (57..64 rows): 1 card gate_up 64 rows 188 us with the scales as plain loads, 154 with them in the stage
// (gemm_i8v 162); 16 warps x 2 tiles x 4 n8 tiles (2-D warp tiles, 128 registers) 191 us
template <int NT> constexpr int d8_nst() { return 4 * D8Smem<NT>::STAGE + 4096 <= 101376 ? 4 : 3; }
template <int NT> constexpr int d8_mt() { return NT >= 7 ? 2 : 1; }
constexpr int kD8MaxRows = 64;
constexpr int kD8Nt8Rows = 57;  // first row count on the NT 8 instance (scales in the stage)
// [q27-r64 review N2] the per-block partial slot (8 x kD8Threads float4) holds MT x NT x threads of every instance
template <int NT> constexpr bool d8_part_fits() { return d8_mt<NT>() * NT * (512 / d8_mt<NT>()) <= 8 * kD8Threads; }
static_assert(d8_part_fits<3>() && d8_part_fits<4>() && d8_part_fits<5>() && d8_part_fits<6>() && d8_part_fits<7>() &&
              d8_part_fits<8>(), "gemm_d8: partial slot too small");
constexpr int kD8MaxK = 17408 * 2;
constexpr size_t kD8XqBytes = (size_t)kD8MaxT * kD8MaxK, kD8XsBytes = (size_t)(kD8MaxK / 64) * kD8MaxT * 2 * sizeof(float);

template <int NT>
int d8_grid(int sms) {
    constexpr size_t smem = (size_t)d8_nst<NT>() * D8Smem<NT>::STAGE;
    // (called once per device: the attribute is per device)
    CUDA_CHECK(cudaFuncSetAttribute(gemm_d8_kernel<NT, d8_nst<NT>(), d8_mt<NT>()>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    int nb = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, gemm_d8_kernel<NT, d8_nst<NT>(), d8_mt<NT>()>, 512 / d8_mt<NT>(), smem));
    return std::max(1, nb) * sms;
}

D8Ws& d8_init() {
    D8Ws& d = d8_ws();
    if (d.ready) return d;
    std::lock_guard<std::mutex> l(g_d8_mu);
    if (d.ready) return d;
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&d.sms, cudaDevAttrMultiProcessorCount, dev));
    d.grid[3] = d8_grid<3>(d.sms);
    d.grid[4] = d8_grid<4>(d.sms);
    d.grid[5] = d8_grid<5>(d.sms);
    d.grid[6] = d8_grid<6>(d.sms);
    d.grid[7] = d8_grid<7>(d.sms);
    d.grid[8] = d8_grid<8>(d.sms);
    int gmax = 0;
    for (int i = 3; i <= 8; i++) {
        gmax = std::max(gmax, d.grid[i]);
        d.uniform = d.uniform && d.grid[i] == d.grid[3];
    }
    // [q27-r64 review L4] the shared-grid decision (head4 runs its INT4 screen on d8 only when every NT shares the grid)
    fprintf(stderr, "[d8] card %d: grid %d blocks for 17..64 rows%s\n", dev, d.grid[3],
            d.uniform ? " (shared by every row count: head screen on d8)"
                      : " NOT shared by every row count: head screen stays on the GEMV");
    // (plain allocations: not taken from / returned to the gemm reservation pool, kept for the process)
    CUDA_CHECK(cudaMalloc((void**)&d.part, (size_t)gmax * 8 * kD8Threads * sizeof(float4)));
    CUDA_CHECK(cudaMalloc((void**)&d.flags, (size_t)gmax * sizeof(int)));
    CUDA_CHECK(cudaMemset(d.flags, 0, (size_t)gmax * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&d.xq, kD8XqBytes));
    CUDA_CHECK(cudaMalloc((void**)&d.xs, kD8XsBytes));
    CUDA_CHECK(cudaMalloc((void**)&d.gq, kD8XqBytes));
    CUDA_CHECK(cudaMalloc((void**)&d.gs, kD8XsBytes));
    CUDA_CHECK(cudaDeviceSynchronize());
    d.ready = true;
    return d;
}

}  // namespace

// [q27-r64] QE_D8_MAX: most rows of one d8 call (64; 56 = the q27-rows range: 57..64 rows on gemm_i8v), clamped to
// 17..64 with a log line (review L2). d8 itself is switched off by QE_DEC_D8=0, not by this value.
int gemm_d8_max_rows() {
    static const int v = [] {
        const int e = env_int("QE_D8_MAX", kD8MaxRows), c = std::max(17, std::min(kD8MaxRows, e));
        if (c != e)
            fprintf(stderr, "[d8] QE_D8_MAX=%d clamped to %d (range 17..64; QE_DEC_D8=0 switches d8 off)\n", e, c);
        return c;
    }();
    return v;
}

// [q27-r64 review L3] 57..64 rows: matrices where gemm_w4 (tuned prefill GEMM) beats the NT 8 instance (microbench,
// 2 passes, us gemm_w4 / d8 at 57 and 64 rows, mb_l3.txt): TP2 gate_up shard 17408 x 5120 76 / 82, 81 / 89; DeltaNet
// in 16384 x 5120 (1 card) 86 / 87, 85 / 87 and 8192 x 5120 (TP2) 50 / 53.5; N 5120 with K <= 3072 (o / DeltaNet out on
// 2 and 3 cards) 32 / 33 and 23 / 27. Every other 27B shape (1 / 2 / 3 cards, MTP = trunk shapes) is level or faster.
static bool d8_nt8_w4_faster(const W4& w) {
    return (w.k == 5120 && (w.n == 17408 || w.n == 16384 || w.n == 8192)) || (w.n == 5120 && w.k <= 3072);
}

bool gemm_d8_ok(const W4& w, int t) {
    // (review M1: the stream-K split needs total >= grid; every unit range non-empty. Review L3: the GLU int8 output
    // [t][n / 2] fits the hand-off buffers)
    // ([q27-r64] the NT 8 stage copies the scales in 16-B pieces: 16-B aligned scales needed above 56 rows only,
    // review L1)
    return w.bits == 4 && (t < kD8Nt8Rows || (((uintptr_t)w.s & 15) == 0 && !d8_nt8_w4_faster(w))) && t >= 17 && t <= gemm_d8_max_rows() && w.n % kD8Rows == 0 && w.k % 128 == 0 && w.k <= kD8MaxK &&
           (!w.glu || w.n / 2 <= kD8MaxK) && w.n / kD8Rows * (w.k / 128) >= 256;
}

int gemm_d8_launch_grid(int dev_grid, const W4& w) { return std::min(dev_grid, w.n / kD8Rows * (w.k / 128)); }

void gemm_d8_prepare() { d8_init(); }

bool gemm_d8_uniform() { return d8_init().uniform; }

// [review M1] forward progress: the owners spin on blocks of higher index, so every block of the grid must be resident
// at once. The grid is the occupancy limit of the card (1 block / SM on sm_86..120) and is clamped to the work units;
// gemm_d8 must not run concurrently with another gemm_d8 or a persistent kernel on the same device (the 27B batched
// step runs one at a time; the short gemv_w16h beside dn.in only delays it). A wait that does not end traps (~10 s).
void gemm_d8_run(const W4& w, const int8_t* xq, const float* xs, int t, float* y, int ldy, cudaStream_t st, int8_t* gq,
                 float* gs) {
    CHECK(gemm_d8_ok(w, t), "gemm_d8 n %d k %d rows %d", w.n, w.k, t);
    D8Ws& d = d8_init();
    const int nt = (t + 7) / 8;
    const int G = gemm_d8_launch_grid(d.grid[nt], w);
    const W4& W = w;
#define D8L(NT_)                                                                                                \
    gemm_d8_kernel<NT_, d8_nst<NT_>(), d8_mt<NT_>()><<<G, 512 / d8_mt<NT_>(), (size_t)d8_nst<NT_>() * D8Smem<NT_>::STAGE, st>>>(            \
        W.q, W.s, W.n, W.k, xq, xs, t, y, ldy, W.glu ? 1 : 0, d.part, d.flags, gq, gs)
    switch (nt) {
        case 3: D8L(3); break;
        case 4: D8L(4); break;
        case 5: D8L(5); break;
        case 6: D8L(6); break;
        case 7: D8L(7); break;
        default: D8L(8); break;
    }
#undef D8L
    CUDA_CHECK(cudaGetLastError());
}

void gemm_d8_quant(const bf16* x, int ldx, int k, int t, int8_t* xq, float* xs, cudaStream_t st) {
    d8_quant_kernel<<<dim3((k / 16 + 127) / 128, t), 128, 0, st>>>(x, ldx, k, t, xq, xs);
}

// x bf16 [t][ldx] -> y (fp32 [t][ldy], or the bf16 GLU activations [t][ldy]): pre-pass into the device's workspace + GEMM
// GLU (QE_D8_GLUQ, default on): the epilogue also writes the int8 copy of the activations; the next gemm_d8 call on
// that buffer (same rows, k, stride) takes it instead of its pre-pass (any other call drops it)
void gemm_d8(const W4& w, const bf16* x, int ldx, float* y, int ldy, int t, cudaStream_t st) {
    static const bool gluq = env_int("QE_D8_GLUQ", 1) != 0;
    D8Ws& d = d8_init();
    const bool pre = d.pend == x && d.pend_t == t && d.pend_k == w.k && ldx == w.k;
    d.pend = nullptr;
    d.glu_y = w.glu ? y : nullptr;
    if (!pre) gemm_d8_quant(x, ldx, w.k, t, d.xq, d.xs, st);
    const bool q = w.glu && gluq && ldy == w.n / 2;
    gemm_d8_run(w, pre ? d.gq : d.xq, pre ? d.gs : d.xs, t, y, ldy, st, q ? d.gq : nullptr, q ? d.gs : nullptr);
    if (q) {
        d.pend = y;
        d.pend_t = t;
        d.pend_k = w.n / 2;
    }
}

void gemm_d8_drop() { d8_ws().pend = nullptr; }

bool gemm_d8_take_glu(const void* x) {
    D8Ws& d = d8_ws();
    const bool r = d.glu_y && d.glu_y == x;
    d.glu_y = nullptr;
    return r;
}
