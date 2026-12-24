// Device code of the image tower (vision.cu). Layouts: vision_layout.h.
//   k_mul    [T][K] fp16 x packed weights (INT4 with a minimum, INT8, fp16) with everything that follows the product in its
//            epilogue. Long-lived blocks, one per SM, take units of 256 rows x 128 patches from a counter; a warp of its own loads
//   k_attn   queries of one head against one range of patches: scores, running maximum and value sums in one pass
//   k_norm, k_patch, k_place, k_out   LayerNorm, pixels -> patches, position table, last norm
// fp16 tensor cores with fp32 sums; the residual, norms and softmax are fp32.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "vision.h"
#include "vision_layout.h"

namespace glv {
#define DI __device__ __forceinline__
using bf16 = __nv_bfloat16;
using f16 = __half;

// what the epilogue of k_mul does with y = x W + bias
enum { E_ADD = 0,    // residual += y (fp32)
       E_GELU = 1,   // fp16
       E_ROPE = 2,   // rotary embedding, times `mul`, fp16; rows in the order pair_row, columns pair_col
       E_VAL = 3,    // fp16 in the order the attention reads values
       E_F32 = 4 };  // fp32

struct Mul {                                  // one product
    const char* w; const float* bias;         // rows in the order wide_col (E_VAL: plain); bias per column of y, or null
    int N, K;                                 // rows, columns
    const f16* x; int T;                      // [T][K]
    void* y; int ldy, row0;                   // rows go to columns row0.. of y
    const float2* rope; const uint32_t* pos;  // E_ROPE: [coordinate][24] cos, sin; per patch: row << 16 | column
    float mul;
    int first;                                // E_VAL: index of the first patch in the whole list
};
struct Plan { int grid, full, parts, total, rgrp; };   // units: `full` whole ones, the rest in `parts` pieces each
// The units that do not fill a round of all blocks may be cut into p pieces: ceil(rem p / grid) / p rounds instead of one. A piece costs
// about 0.3 us for its partial sums, a round 36 us per 1,536 columns (kbench/mul.cu, PARTS=1..8): pays for long rows, not for fc1
inline Plan plan_mul(int N, int K, int T, int rows, int tok, int grid, int pieces_max) {
    const int units = ((N + rows - 1) / rows) * ((T + tok - 1) / tok), rem = units % grid;
    Plan p{grid, units - rem, 1, 0, 1536 / rows < 1 ? 1 : 1536 / rows};
    double best = rem ? 1.0 : 0.0;
    for (int q = 2; rem && q <= K / 64 / 3 && rem * q <= pieces_max; q++) {
        const double c = (double)((rem * q + grid - 1) / grid) / q + 12.8 / K * rem * q;
        if (c < best) best = c, p.parts = q;
    }
    p.total = p.full + rem * p.parts;
    return p;
}
struct Range { int q0, nq, a, b; };           // queries q0.. (at most 128) see the patches a..b - 1; nq holds the head << 16

DI void cp16(unsigned s, const void* g, bool ok = true) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(s), "l"(g), "r"(ok ? 16 : 0) : "memory"); }
DI uint4 lds4(unsigned s) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(s) : "memory"); return v; }
DI uint2 lds2(unsigned s) { uint2 v; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(s) : "memory"); return v; }
DI uint32_t lds1(unsigned s) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(s) : "memory"); return v; }
DI unsigned sma(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
DI void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DI __half2 as_h2(uint32_t v) { return *reinterpret_cast<const __half2*>(&v); }
DI uint32_t bits(__half2 v) { return *reinterpret_cast<const uint32_t*>(&v); }
DI uint32_t pack2(float a, float b) { return bits(__floats2half2_rn(a, b)); }
DI float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DI float rcp(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DI float rsq(float x) { float y; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DI float gelu(float x) { return fminf(0.5f * x * (1.f + erff(x * 0.70710678f)), 65504.f); }   // the exact form, as the model; largest value seen 7,700

// ---- a ring of shared-memory stages: every loading thread's copies into a stage arrive at `full`, every warp that has read it at `empty`
struct Ring {
    unsigned b0; int S;
    DI void init(int threads, int warps) const {
        for (int i = 0; i < S; i++) {
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(b0 + i * 8), "r"(threads) : "memory");
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(b0 + (S + i) * 8), "r"(warps) : "memory");
        }
    }
    DI static void wait(unsigned bar, unsigned parity) {
        uint32_t ok;
        do { asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(bar), "r"(parity) : "memory"); } while (!ok);
    }
    DI void wait_empty(int i, int round) const { if (round) wait(b0 + (S + i) * 8, (round - 1) & 1); }
    DI void wait_full(int i, int round) const { wait(b0 + i * 8, round & 1); }
    DI void copied(int i) const { asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(b0 + i * 8) : "memory"); }
    DI void written(int i) const { [[maybe_unused]] unsigned long long z; asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(z) : "r"(b0 + i * 8) : "memory"); }   // plain stores before it
    DI void read(int i) const { [[maybe_unused]] unsigned long long z; asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(z) : "r"(b0 + (S + i) * 8) : "memory"); }
};

// ---- products. A block = RW x TW computing warps, each MR tiles of 16 rows x NT groups of 8 patches, and one warp that loads; PER blocks
// per SM. The loading warp alone draws units and copies them stage by stage (64 columns) into the ring; a header in the stage names the
// unit. So a computing warp only ever waits for data, never for another warp: they drift apart by up to the ring's length, endings and
// unpacking of some hide under the products of others. (Tried before: every warp loading its part, on barriers: 42 % slower, bench
// results/glimmer/kbench.) Registers belong to the four schedulers of an SM: 13 warps leave 128 each, 17 only 96 (spills, 5 x slower)
template <int MR_, int NT_, int RW_, int TW_, int PER_> struct Shape {
    static constexpr int MR = MR_, NT = NT_, RW = RW_, TW = TW_, PER = PER_, W = RW * TW, ROWS = RW * MR * 16, TOK = TW * NT * 8, TH = (W + 1) * 32, PART = W * 32 * MR * NT;   // PART: float4 of a piece
};
template <int WT> struct ShapeOf { using type = Shape<2, 8, 4, 2, 1>; };
template <int WT, class P> constexpr int m_stage() { return P::RW * P::MR * tile_bytes(WT) + P::TOK * 128; }
template <int WT, class P> constexpr int m_ring() { return (102400 / P::PER) / (m_stage<WT, P>() + 32) > 4 ? 4 : (102400 / P::PER) / (m_stage<WT, P>() + 32); }
template <int WT, class P> constexpr int m_smem() { return m_ring<WT, P>() * (m_stage<WT, P>() + 32); }

// the scales a lane needs of a tile's 64 columns: of rows g and g + 8, each twice in a register pair of halves
struct Scale { __half2 s0, s1, m0, m1; };
template <int WT> DI Scale scales(unsigned sc) {
    Scale r{};
    auto twice = [](uint32_t h) { return as_h2(h * 0x10001u); };
    if (WT == W_I4) { const uint2 z = lds2(sc); r.s0 = twice(z.x & 0xffffu), r.m0 = twice(z.x >> 16), r.s1 = twice(z.y & 0xffffu), r.m1 = twice(z.y >> 16); }
    if (WT == W_I8) { const uint32_t z = lds1(sc); r.s0 = twice(z & 0xffffu), r.s1 = twice(z >> 16); }
    return r;
}
// step s (16 columns) of a tile's 64: the A fragment (rows g and g + 8) in fp16
template <int WT> DI void weights(uint32_t (&a)[4], unsigned p, const Scale& z, int s) {
    if (WT == W_F16) {
        const uint4 u = lds4(p + s * 16);
        a[0] = u.x, a[1] = u.y, a[2] = u.z, a[3] = u.w;
    } else if (WT == W_I4) {                  // 16 + q is a half with q in its top mantissa bits
        const uint32_t q = lds1(p + s * 4);
        const __half2 off = as_h2(0x4C004C00u);
        a[0] = bits(__hfma2(__hsub2(as_h2(((q << 6) & 0x03C003C0u) | 0x4C004C00u), off), z.s0, z.m0));
        a[1] = bits(__hfma2(__hsub2(as_h2(((q << 2) & 0x03C003C0u) | 0x4C004C00u), off), z.s1, z.m1));
        a[2] = bits(__hfma2(__hsub2(as_h2(((q >> 2) & 0x03C003C0u) | 0x4C004C00u), off), z.s0, z.m0));
        a[3] = bits(__hfma2(__hsub2(as_h2(((q >> 6) & 0x03C003C0u) | 0x4C004C00u), off), z.s1, z.m1));
    } else {                                  // 256 + b, b = q + 128; word j: columns 8 j + ..; bytes 0, 2: row g, bytes 1, 3: row g + 8
        const uint2 q = lds2(p + s * 8);
        const __half2 off = as_h2(0x5E005E00u);   // 384
        a[0] = bits(__hmul2(__hsub2(as_h2(((q.x << 2) & 0x03FC03FCu) | 0x5C005C00u), off), z.s0));
        a[1] = bits(__hmul2(__hsub2(as_h2(((q.x >> 6) & 0x03FC03FCu) | 0x5C005C00u), off), z.s1));
        a[2] = bits(__hmul2(__hsub2(as_h2(((q.y << 2) & 0x03FC03FCu) | 0x5C005C00u), off), z.s0));
        a[3] = bits(__hmul2(__hsub2(as_h2(((q.y >> 6) & 0x03FC03FCu) | 0x5C005C00u), off), z.s1));
    }
}

template <int WT, int EPI, class P>
__global__ void __launch_bounds__(P::TH, P::PER) k_mul(const __grid_constant__ Mul m, const __grid_constant__ Plan pl, unsigned* __restrict__ ctr, float4* __restrict__ ws) {
    extern __shared__ __align__(128) char sm[];
    constexpr int S = m_ring<WT, P>(), ST = m_stage<WT, P>(), TB = tile_bytes(WT), MR = P::MR, RW = P::RW, TW = P::TW, NT = P::NT, XO = RW * MR * TB;
    static_assert(S >= 2 && P::ROWS == BLOCK_ROWS && (EPI != E_VAL || NT == 8), "two stages, rows as stored");
    const unsigned s0 = sma(sm), hd = s0 + S * ST;           // stages; headers {unit or -1, last stage}; barriers
    const Ring ring{hd + S * 16, S};
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, rw = warp / TW, tw = warp % TW;
    const int C = m.K / 64, nrb = (m.N + P::ROWS - 1) / P::ROWS, ntb = (m.T + P::TOK - 1) / P::TOK;
    struct Unit { int tile0, tok0, nt, k0, NK, j, piece; };  // j: number among the units in pieces, or -1
    auto unit_of = [&](int u) {
        const bool whole = u < pl.full;
        const int piece = whole ? 0 : (u - pl.full) % pl.parts, unit = whole ? u : pl.full + (u - pl.full) / pl.parts;
        // order: `rgrp` row blocks of one group of patches after another: the activations are then read from L2
        const int grp = unit / (pl.rgrp * ntb), gsz = min(pl.rgrp, nrb - grp * pl.rgrp), ix = unit - grp * pl.rgrp * ntb;
        Unit r;
        r.tile0 = (grp * pl.rgrp + ix % gsz) * RW * MR, r.tok0 = ix / gsz * P::TOK, r.nt = min(P::TOK, m.T - r.tok0);
        r.k0 = whole ? 0 : piece * C / pl.parts, r.NK = (whole ? C : (piece + 1) * C / pl.parts) - r.k0;
        r.j = whole || pl.parts == 1 ? -1 : unit - pl.full, r.piece = piece;
        return r;
    };
    if (tid == 0) ring.init(33, P::W);
    __syncthreads();
    if (warp == P::W) {                                      // ---- the loading warp
        int ii = 0, is = 0;
        auto stage = [&](int u, int last) {                  // header, end of the stage's copies
            const unsigned h = hd + ii * 16;
            if (lane == 0) { asm volatile("st.shared.v2.u32 [%0], {%1,%2};" ::"r"(h), "r"(u), "r"(last) : "memory"); ring.written(ii); }
            ring.copied(ii);
            if (++ii == S) ii = 0, is++;
        };
        for (;;) {
            int u = 0;
            if (lane == 0) u = (int)atomicInc(ctr, pl.total + pl.grid - 1);   // a launch takes total + grid tickets: back at 0 by itself
            u = __shfl_sync(0xffffffffu, u, 0);
            if (u >= pl.total) { ring.wait_empty(ii, is); stage(-1, 1); return; }
            const Unit n = unit_of(u);
            const char* wg = m.w + tile_at(TB, C, n.tile0, n.k0) + lane * 16;
            const char* xg = reinterpret_cast<const char*>(m.x + (size_t)(n.tok0 + (lane >> 3)) * m.K + n.k0 * 64) + (lane & 7) * 16;   // four patches per instruction
            const int row4 = m.K * 8, mine = lane >> 3;       // bytes from one group of four to the next
#pragma unroll 1
            for (int k = 0; k < n.NK; k++) {
                ring.wait_empty(ii, is);
                const unsigned d = s0 + ii * ST + lane * 16;
#pragma unroll
                for (int i = 0; i < XO / 512; i++) cp16(d + i * 512, wg + i * 512);
                const char* xp = xg;
#pragma unroll 8
                for (int i = 0; i < P::TOK / 4; i++) {       // rows past the end are zeros, not what the last kernel left here: E_VAL stores whole strips
                    const bool real = i * 4 + mine < n.nt;
                    cp16(d + XO + i * 512, real ? xp : xg, real);
                    xp += row4;
                }
                wg += XO, xg += 128;
                stage(u, k == n.NK - 1);
            }
        }
    }
    const unsigned wl = s0 + rw * MR * TB + lane * code_lane(WT), scl = s0 + rw * MR * TB + code_bytes(WT) + (g * 2 + (t >> 1)) * scale_lane(WT);
    const unsigned xl = s0 + XO + (tw * NT * 8 + g) * 128 + t * 32;
    int ci = 0, cs = 0;
    for (;;) {                                               // ---- computing warps
        float c[MR][NT][4];
#pragma unroll
        for (int r = 0; r < MR; r++)
#pragma unroll
            for (int n = 0; n < NT; n++)
#pragma unroll
                for (int e = 0; e < 4; e++) c[r][n][e] = 0.f;
        uint2 head;
        do {
            ring.wait_full(ci, cs);
            head = lds2(hd + ci * 16);
            if ((int)head.x < 0) return;
            const unsigned so = ci * ST;
            Scale z[MR];
#pragma unroll
            for (int r = 0; r < MR; r++) z[r] = scales<WT>(scl + so + r * TB);
#pragma unroll
            for (int h = 0; h < 4; h++) {
                uint32_t a[MR][4];
#pragma unroll
                for (int r = 0; r < MR; r++) weights<WT>(a[r], wl + so + r * TB, z[r], h);
#pragma unroll
                for (int n = 0; n < NT; n++) {
                    const uint2 v = lds2(xl + so + n * 1024 + h * 8);
#pragma unroll
                    for (int r = 0; r < MR; r++) mma(c[r][n], a[r], v.x, v.y);
                }
            }
            if (lane == 0) ring.read(ci);
            if (++ci == S) ci = 0, cs++;
        } while (!head.y);
        const Unit old = unit_of((int)head.x);
        bool emit = true;
        if (old.j >= 0) {                                    // a piece: leave the sums; the last one to arrive adds all in column order
            float4* p = ws + ((size_t)old.j * pl.parts + old.piece) * P::PART + tid * MR * NT;
#pragma unroll
            for (int r = 0; r < MR; r++)
#pragma unroll
                for (int n = 0; n < NT; n++) p[r * NT + n] = make_float4(c[r][n][0], c[r][n][1], c[r][n][2], c[r][n][3]);
            __threadfence();
            __syncwarp();
            int seen = 0;
            if (lane == 0) seen = (int)atomicInc(ctr + 1 + old.j * P::W + warp, pl.parts - 1);
            emit = __shfl_sync(0xffffffffu, seen, 0) == pl.parts - 1;
            __threadfence();
            if (emit)
#pragma unroll 1
                for (int q = 0; q < pl.parts; q++)
#pragma unroll
                    for (int r = 0; r < MR; r++) {
                        float4 v[NT];
#pragma unroll
                        for (int n = 0; n < NT; n++) v[n] = __ldcg(ws + ((size_t)old.j * pl.parts + q) * P::PART + tid * MR * NT + r * NT + n);
#pragma unroll
                        for (int n = 0; n < NT; n++) {
                            const float o[4] = {v[n].x, v[n].y, v[n].z, v[n].w};
#pragma unroll
                            for (int e = 0; e < 4; e++) { const float z = q ? c[r][n][e] + o[e] : o[e]; c[r][n][e] = z; }
                        }
                    }
        }
        if (emit) {
            const int tk = old.tok0 + tw * NT * 8 + 2 * t;   // this thread: patches tk + 8 n and the one after it
            const int row = (old.tile0 + rw * MR) * 16;      // of the warp
            if (EPI == E_VAL) {                              // a thread's patches of a dimension are 8 NT halves side by side (vision_layout.h)
                float b[MR][2];
#pragma unroll
                for (int r = 0; r < MR; r++) b[r][0] = m.bias[row + r * 16 + g], b[r][1] = m.bias[row + r * 16 + g + 8];
#pragma unroll
                for (int r = 0; r < MR; r++)
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        uint4* y = reinterpret_cast<uint4*>(static_cast<f16*>(m.y) + val_pos(m.first + tk, row + r * 16 + g + 8 * h));
                        auto two = [&](int n) { return pack2(c[r][n][2 * h] + b[r][h], c[r][n][2 * h + 1] + b[r][h]); };
                        if (old.tok0 + tw * NT * 8 < m.T)    // whole strips, by all their threads: the attention multiplies every value of a strip, with a weight of 0 behind the end
#pragma unroll
                            for (int n = 0; n < NT; n += 4) y[n / 4] = make_uint4(two(n), two(n + 1), two(n + 2), two(n + 3));
                    }
            } else if (EPI == E_ROPE) {
                float b[MR][2];
                int j[MR];
#pragma unroll
                for (int r = 0; r < MR; r++) { const float2 v = *reinterpret_cast<const float2*>(m.bias + row + r * 16 + 2 * g); b[r][0] = v.x, b[r][1] = v.y, j[r] = (row / 16 + r) % 6 * 8 + g; }
                uint32_t xy[NT], xz[NT];                     // coordinates of the thread's patches (T is a multiple of 4: both or none)
#pragma unroll
                for (int n = 0; n < NT; n++) { const int p = tk + 8 * n < m.T ? tk + 8 * n : old.tok0; const uint2 v = *reinterpret_cast<const uint2*>(m.pos + p); xy[n] = v.x, xz[n] = v.y; }
#pragma unroll
                for (int n = 0; n < NT; n++) {
                    const int p = tk + 8 * n;
                    if (p >= m.T) continue;
                    float2 u[MR][2];
#pragma unroll
                    for (int r = 0; r < MR; r++)
#pragma unroll
                        for (int e = 0; e < 2; e++) { const uint32_t w = e ? xz[n] : xy[n]; u[r][e] = m.rope[(j[r] < 24 ? w & 0xffffu : w >> 16) * 24 + j[r] % 24]; }
#pragma unroll
                    for (int e = 0; e < 2; e++) {
                        uint32_t* y = reinterpret_cast<uint32_t*>(static_cast<f16*>(m.y) + (size_t)(p + e) * m.ldy + row + 2 * g);
#pragma unroll
                        for (int r = 0; r < MR; r++) {
                            const float v = c[r][n][e] + b[r][0], w = c[r][n][2 + e] + b[r][1];
                            y[r * 8] = pack2((v * u[r][e].x - w * u[r][e].y) * m.mul, (w * u[r][e].x + v * u[r][e].y) * m.mul);
                        }
                    }
                }
            } else {                                         // 2 MR columns side by side per thread and patch (wide_col)
                constexpr int Q = MR / 2, G = 8 / MR;        // vectors of four columns; groups of patches loaded together
                const int col = wide_col(row + g);
                float4 b[Q];
#pragma unroll
                for (int i = 0; i < Q; i++) b[i] = m.bias ? reinterpret_cast<const float4*>(m.bias + col)[i] : make_float4(0.f, 0.f, 0.f, 0.f);
                auto val = [&](int n, int e, int i) { return make_float4(c[2 * i][n][e] + b[i].x, c[2 * i][n][2 + e] + b[i].y, c[2 * i + 1][n][e] + b[i].z, c[2 * i + 1][n][2 + e] + b[i].w); };
#pragma unroll
                for (int n0 = 0; n0 < NT; n0 += G) {
                    float4 o[G][2][Q];
                    if (EPI == E_ADD)
#pragma unroll
                        for (int n = 0; n < G; n++)
#pragma unroll
                            for (int e = 0; e < 2; e++)
#pragma unroll
                                for (int i = 0; i < Q; i++) {
                                    const int p = tk + 8 * (n0 + n) + e;
                                    o[n][e][i] = reinterpret_cast<const float4*>(static_cast<const float*>(m.y) + (size_t)(p < m.T ? p : old.tok0) * m.ldy + m.row0 + col)[i];
                                }
#pragma unroll
                    for (int n = n0; n < n0 + G; n++)
#pragma unroll
                        for (int e = 0; e < 2; e++) {
                            const int p = tk + 8 * n + e;
                            if (p >= m.T) continue;
                            const size_t at = (size_t)p * m.ldy + m.row0 + col;
#pragma unroll
                            for (int i = 0; i < Q; i++) {
                                const float4 v = val(n, e, i);
                                if (EPI == E_ADD) { const float4 z = o[n - n0][e][i]; reinterpret_cast<float4*>(static_cast<float*>(m.y) + at)[i] = make_float4(z.x + v.x, z.y + v.y, z.z + v.z, z.w + v.w); }
                                else if (EPI == E_F32) reinterpret_cast<float4*>(static_cast<float*>(m.y) + at)[i] = v;
                                else reinterpret_cast<uint2*>(static_cast<f16*>(m.y) + at)[i] = make_uint2(pack2(gelu(v.x), gelu(v.y)), pack2(gelu(v.z), gelu(v.w)));
                            }
                        }
                }
            }
        }
    }
}

// ---- attention: a unit = up to 128 queries of a head, 16 per warp, against the patches [a, b), read in strips of 64.
// Queries come multiplied by log2(e) / sqrt(96): the weight of a score s is 2^s
constexpr int A_TH = 256, A_ST = 24576, A_S = 4, A_SMEM = A_S * A_ST + A_S * 16;
__global__ void __launch_bounds__(A_TH, 1) k_attn(const f16* __restrict__ q, const f16* __restrict__ k, const f16* __restrict__ v, f16* __restrict__ out, int first, const Range* __restrict__ units, int total, int grid, unsigned* __restrict__ ctr) {
    extern __shared__ __align__(128) char sm[];
    __shared__ int s_u;
    const unsigned s0 = sma(sm);
    const Ring ring{s0 + A_S * A_ST, A_S};
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    if (tid == 0) ring.init(A_TH, A_TH / 32);
    int ii = 0, is = 0, ci = 0, cs = 0;
    for (;;) {
        if (tid == 0) s_u = (int)atomicInc(ctr, total + grid - 1);
        __syncthreads();
        if (s_u >= total) break;
        const Range un = units[s_u];
        const int head = un.nq >> 16, nq = un.nq & 0xffff, p0 = un.a >> 6, NS = ((un.b + 63) >> 6) - p0;
        const char* kg = reinterpret_cast<const char*>(k) + (size_t)p0 * 64 * 3072 + head * 192;
        const char* vg = reinterpret_cast<const char*>(v) + ((size_t)p0 * 16 + head) * 12288 + tid * 16;
        int si = 0;
        auto issue = [&]() {
            ring.wait_empty(ii, is);
            const unsigned d = s0 + ii * A_ST + tid * 16;
#pragma unroll
            for (int i = 0; i < 3; i++) {
                const int p = tid + i * A_TH;
                cp16(d + i * A_TH * 16, kg + (size_t)(si * 64 + p / 12) * 3072 + p % 12 * 16);
                cp16(d + 12288 + i * A_TH * 16, vg + (size_t)si * 16 * 12288 + i * A_TH * 16);
            }
            ring.copied(ii);
            si++;
            if (++ii == A_S) ii = 0, is++;
        };
#pragma unroll 1
        for (int i = 0; i < A_S - 1 && i < NS; i++) issue();
        uint32_t a[6][4];                                    // queries warp * 16 + g and + 8
        const int q0 = warp * 16 + g, q1 = q0 + 8;
        {
            const uint4* r0 = reinterpret_cast<const uint4*>(q + (size_t)(un.q0 - first + (q0 < nq ? q0 : 0)) * 1536 + head * 96 + t * 24);
            const uint4* r1 = reinterpret_cast<const uint4*>(q + (size_t)(un.q0 - first + (q1 < nq ? q1 : 0)) * 1536 + head * 96 + t * 24);
#pragma unroll
            for (int i = 0; i < 3; i++) {
                const uint4 x = r0[i], y = r1[i];
                a[2 * i][0] = x.x, a[2 * i][2] = x.y, a[2 * i + 1][0] = x.z, a[2 * i + 1][2] = x.w;
                a[2 * i][1] = y.x, a[2 * i][3] = y.y, a[2 * i + 1][1] = y.z, a[2 * i + 1][3] = y.w;
            }
        }
        float o[12][4], mx0 = -1e30f, mx1 = -1e30f, l0 = 0.f, l1 = 0.f;
#pragma unroll
        for (int d = 0; d < 12; d++)
#pragma unroll
            for (int e = 0; e < 4; e++) o[d][e] = 0.f;
        const bool idle = warp * 16 >= nq;                   // no query in this warp: it only keeps the ring going
#pragma unroll 1
        for (int st = 0; st < NS; st++) {
            ring.wait_full(ci, cs);
            if (!idle) {
                const unsigned kl = s0 + ci * A_ST + g * 192 + t * 48, vl = s0 + ci * A_ST + 12288 + lane * 32;
                float s[8][4];
#pragma unroll
                for (int j = 0; j < 8; j++) {
#pragma unroll
                    for (int e = 0; e < 4; e++) s[j][e] = 0.f;
#pragma unroll
                    for (int i = 0; i < 3; i++) {
                        const uint4 x = lds4(kl + j * 1536 + i * 16);
                        mma(s[j], a[2 * i], x.x, x.y), mma(s[j], a[2 * i + 1], x.z, x.w);
                    }
                }
                const int key = (p0 + st) * 64;
                if (key < un.a || key + 64 > un.b)           // the first or last strip: patches of another range in it
#pragma unroll
                    for (int j = 0; j < 8; j++)
#pragma unroll
                        for (int e = 0; e < 2; e++) {
                            const int p = key + j * 8 + 2 * t + e;
                            if (p < un.a || p >= un.b) s[j][e] = s[j][2 + e] = -1e30f;
                        }
                float n0 = mx0, n1 = mx1;
#pragma unroll
                for (int j = 0; j < 8; j++) n0 = fmaxf(n0, fmaxf(s[j][0], s[j][1])), n1 = fmaxf(n1, fmaxf(s[j][2], s[j][3]));
#pragma unroll
                for (int x = 1; x < 4; x <<= 1) n0 = fmaxf(n0, __shfl_xor_sync(0xffffffffu, n0, x)), n1 = fmaxf(n1, __shfl_xor_sync(0xffffffffu, n1, x));
                const float f0 = ex2(mx0 - n0), f1 = ex2(mx1 - n1);
                mx0 = n0, mx1 = n1, l0 *= f0, l1 *= f1;
#pragma unroll
                for (int d = 0; d < 12; d++) o[d][0] *= f0, o[d][1] *= f0, o[d][2] *= f1, o[d][3] *= f1;
                uint32_t p[4][4];
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const float w0 = ex2(s[j][0] - n0), w1 = ex2(s[j][1] - n0), w2 = ex2(s[j][2] - n1), w3 = ex2(s[j][3] - n1);
                    l0 += w0 + w1, l1 += w2 + w3;
                    p[j >> 1][(j & 1) * 2] = pack2(w0, w1), p[j >> 1][(j & 1) * 2 + 1] = pack2(w2, w3);
                }
#pragma unroll
                for (int d = 0; d < 12; d++) {
                    const uint4 x = lds4(vl + d * 1024), y = lds4(vl + d * 1024 + 16);
                    mma(o[d], p[0], x.x, x.y), mma(o[d], p[1], x.z, x.w), mma(o[d], p[2], y.x, y.y), mma(o[d], p[3], y.z, y.w);
                }
            }
            if (lane == 0) ring.read(ci);
            if (++ci == A_S) ci = 0, cs++;
            if (st + A_S - 1 < NS) issue();
        }
        if (idle) continue;
#pragma unroll
        for (int x = 1; x < 4; x <<= 1) l0 += __shfl_xor_sync(0xffffffffu, l0, x), l1 += __shfl_xor_sync(0xffffffffu, l1, x);
        const float r0 = rcp(l0), r1 = rcp(l1);
        uint32_t* w0 = reinterpret_cast<uint32_t*>(out + (size_t)(un.q0 - first + q0) * 1536 + head * 96 + 2 * t);
        uint32_t* w1 = reinterpret_cast<uint32_t*>(out + (size_t)(un.q0 - first + q1) * 1536 + head * 96 + 2 * t);
#pragma unroll
        for (int d = 0; d < 12; d++) {
            if (q0 < nq) w0[4 * d] = pack2(o[d][0] * r0, o[d][1] * r0);
            if (q1 < nq) w1[4 * d] = pack2(o[d][2] * r1, o[d][3] * r1);
        }
    }
}

// ---- LayerNorm of the residual, one block of 128 threads per patch, 12 values a thread. OUT 0: fp16 [n][1536]; 1: fp16, four
// patches side by side (element 4 d + patch & 3); 2: fp32 in place
template <int OUT> __global__ void k_norm(float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b, f16* __restrict__ y) {
    __shared__ float2 red[4];
    const int p = blockIdx.x, tid = threadIdx.x;
    const float4* r = reinterpret_cast<const float4*>(x + (size_t)p * 1536) + tid;
    float v[3][4], m = 0.f, s = 0.f;
#pragma unroll
    for (int i = 0; i < 3; i++) { const float4 a = r[i * 128]; v[i][0] = a.x, v[i][1] = a.y, v[i][2] = a.z, v[i][3] = a.w; m += (a.x + a.y) + (a.z + a.w); }
    auto all = [&](float z) {
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) z += __shfl_xor_sync(0xffffffffu, z, o);
        if ((tid & 31) == 0) red[tid >> 5].x = z;
        __syncthreads();
        z = (red[0].x + red[1].x) + (red[2].x + red[3].x);
        __syncthreads();
        return z;
    };
    m = all(m) * (1.f / 1536);
#pragma unroll
    for (int i = 0; i < 3; i++)
#pragma unroll
        for (int e = 0; e < 4; e++) { v[i][e] -= m; s += v[i][e] * v[i][e]; }
    s = rsq(all(s) * (1.f / 1536) + 1e-5f);
#pragma unroll
    for (int i = 0; i < 3; i++) {
        const int d = (tid + i * 128) * 4;
        const float4 a = *reinterpret_cast<const float4*>(w + d), c = *reinterpret_cast<const float4*>(b + d);
        const float o0 = v[i][0] * s * a.x + c.x, o1 = v[i][1] * s * a.y + c.y, o2 = v[i][2] * s * a.z + c.z, o3 = v[i][3] * s * a.w + c.w;
        if (OUT == 0) *reinterpret_cast<uint2*>(y + (size_t)p * 1536 + d) = make_uint2(pack2(o0, o1), pack2(o2, o3));
        else if (OUT == 1) { f16* z = y + (size_t)(p >> 2) * 6144 + 4 * d + (p & 3); z[0] = __float2half_rn(o0), z[4] = __float2half_rn(o1), z[8] = __float2half_rn(o2), z[12] = __float2half_rn(o3); }
        else *reinterpret_cast<float4*>(x + (size_t)p * 1536 + d) = make_float4(o0, o1, o2, o3);
    }
}

// ---- start: patch p of the list -> its 588 values (plane by plane, 640 columns, the rest zero) and its row of the position table
struct Pic { const uint8_t* px; int ph, pw; };               // resized pixels [14 ph][14 pw][3]
__global__ void k_patch(const Pic* __restrict__ pics, const uint32_t* __restrict__ pos, const uint16_t* __restrict__ pic, f16* __restrict__ x) {
    const int p = blockIdx.x;
    const Pic c = pics[pic[p]];
    const int py = (pos[p] >> 16) - 1, px = (pos[p] & 0xffffu) - 1;   // positions count from 1
    for (int i = threadIdx.x; i < 640; i += blockDim.x) {
        const int pl = i / 196, y = i % 196 / 14, z = i % 14;
        x[(size_t)p * 640 + i] = i < 588 ? __float2half_rn(c.px[((size_t)(py * 14 + y) * (c.pw * 14) + px * 14 + z) * 3 + pl] * (2.f / 255.f) - 1.f) : __float2half_rn(0.f);
    }
}
__global__ void k_place(const Pic* __restrict__ pics, const uint32_t* __restrict__ pos, const uint16_t* __restrict__ pic, const bf16* __restrict__ tab, float* __restrict__ x) {
    const int p = blockIdx.x;
    const Pic c = pics[pic[p]];
    const float gy = ((pos[p] >> 16) - 0.5f) * (32.f / c.ph) - 0.5f, gx = ((pos[p] & 0xffffu) - 0.5f) * (32.f / c.pw) - 0.5f;
    const float fy = floorf(gy), fx = floorf(gx);
    const int y0 = (int)fy, x0 = (int)fx;
    const float w[4] = {(1 - (gy - fy)) * (1 - (gx - fx)), (1 - (gy - fy)) * (gx - fx), (gy - fy) * (1 - (gx - fx)), (gy - fy) * (gx - fx)};
    for (int d = threadIdx.x; d < 1536; d += blockDim.x) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int y = y0 + (i >> 1), z = x0 + (i & 1);
            if (y >= 0 && y < 32 && z >= 0 && z < 32) s += w[i] * __bfloat162float(tab[(y * 32 + z) * 1536 + d]);
        }
        x[(size_t)p * 1536 + d] = s;
    }
}
// ---- end: a row divided by its rms, bf16, to its place in the cache (host memory)
__global__ void k_out(const float* __restrict__ x, bf16* const* __restrict__ dst) {
    __shared__ float red[8];
    const int p = blockIdx.x, tid = threadIdx.x;
    const float2* r = reinterpret_cast<const float2*>(x + (size_t)p * HID) + tid;
    float2 v[13];
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 13; i++) { v[i] = r[i * 256]; s += v[i].x * v[i].x + v[i].y * v[i].y; }
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((tid & 31) == 0) red[tid >> 5] = s;
    __syncthreads();
    s = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) s += red[i];
    s = rsq(s * (1.f / HID) + 1e-5f);
    __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(dst[p]) + tid;
#pragma unroll
    for (int i = 0; i < 13; i++) o[i * 256] = __floats2bfloat162_rn(v[i].x * s, v[i].y * s);
}
#undef DI
}  // namespace glv
