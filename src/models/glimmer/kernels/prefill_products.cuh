// INT4 products of a prompt chunk: long-lived blocks take units from a counter; 64 columns per stage through shared memory on
// barriers per stage (warps drift apart by up to a stage). Bound by the tensor cores.
// arch: public (kernel benches in tools/glimmer)
#pragma once
#include <algorithm>
#include "format.cuh"

namespace gl {
// ---- prefill. Block = RW x TW warps, a warp has MR tiles of 16 rows and NT groups of 8 tokens.
template <int MR, int NT, int RW, int TW> struct PfShape {
    static constexpr int ROWS = RW * MR * 16, TOK = TW * NT * 8, TH = RW * TW * 32, W = RW * TW;
    static constexpr int WB = ROWS * 32, ST = WB + TOK * 64;                     // a stage: 64 columns
    static constexpr int RB = ROWS * 4 + TOK * 4;                                // a group's scales and sums; ring of 4
    static constexpr int TAIL = 4 * RB + 16 + 16 * 8 + 16;               // + quad of the start value, barriers, unit
    static constexpr int S = (101376 - TAIL) / ST > 7 ? 7 : (101376 - TAIL) / ST;
    static constexpr int SMEM = S * ST + TAIL;
    static constexpr int PART = TH * MR * NT;                                    // uint4 of a partial unit
    static_assert(S >= 4, "at least four stages");
};
struct PfPlan { int grid, full, parts, total, rgrp; };                           // units: `full` whole ones, then the rest in `parts` pieces each
template <int MR, int NT, int RW, int TW, int EPI>
__global__ void __launch_bounds__(RW * TW * 32, 1) k_prefill(const __grid_constant__ Mat m, const __grid_constant__ Act x, void* __restrict__ y, int ldy, const __grid_constant__ PfPlan pl, unsigned* __restrict__ ctr, uint4* __restrict__ ws, float* __restrict__ amax_out) {
    using P = PfShape<MR, NT, RW, TW>;
    extern __shared__ __align__(128) char sm[];
    __shared__ float am[RW][P::TOK];
    __shared__ int s_u, s_last;
    constexpr int S = P::S, TH = P::TH, NX = (P::TOK * 4 + TH - 1) / TH, NW = (RW * MR * 32 + TH - 1) / TH, NRW = RW * MR * 4, NRX = P::TOK / 4;
    const unsigned s0 = sma(sm), r0 = s0 + S * P::ST, q0 = r0 + 4 * P::RB, b0 = q0 + 16;   // b0: barriers full[S], empty[S]
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, rw = warp / TW, tw = warp % TW;
    const int G = m.K / GRP, nrb = (m.N + P::ROWS - 1) / P::ROWS, ntb = (x.T + P::TOK - 1) / P::TOK;
    if (tid == 0) {
        *reinterpret_cast<uint4*>(sm + S * P::ST + 4 * P::RB) = make_uint4(MAGIC_BITS, MAGIC_BITS, MAGIC_BITS, MAGIC_BITS);
        for (int i = 0; i < S; i++) {
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(b0 + i * 8), "r"(TH) : "memory");
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(b0 + (S + i) * 8), "r"(P::W) : "memory");
        }
    }
    auto wait = [&](unsigned bar, unsigned parity) {
        uint32_t ok;
        do { asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(bar), "r"(parity) : "memory"); } while (!ok);
    };
    // lane parts of the shared-memory addresses, fixed for the whole kernel
    const unsigned wl = s0 + (rw * MR * 32 + lane) * 16, xl = s0 + P::WB + ((tw * NT * 8 + g) * 4 + t) * 16;
    const unsigned scl = r0 + (rw * MR * 8 + g) * 8, xsl = r0 + P::ROWS * 4 + (tw * NT * 8 + 2 * t) * 4;
    int ii = 0, is = 0, ci = 0, cs = 0;                      // stages issued / consumed: slot and round
    for (;;) {
        if (tid == 0) s_u = (int)atomicInc(ctr, pl.total + pl.grid - 1);   // a launch takes total + grid tickets: back at 0 by itself
        __syncthreads();
        const int u = s_u;
        if (u >= pl.total) break;
        const bool whole = u < pl.full;
        const int piece = whole ? 0 : (u - pl.full) % pl.parts, unit = whole ? u : pl.full + (u - pl.full) / pl.parts;
        const int gb = whole ? 0 : piece * G / pl.parts, ge = whole ? G : (piece + 1) * G / pl.parts;
        // order: all token tiles of `rgrp` row blocks together: their weights are then read from L2
        const int grp = unit / (pl.rgrp * ntb), gsz = min(pl.rgrp, nrb - grp * pl.rgrp), ix = unit - grp * pl.rgrp * ntb;
        const int tile0 = (grp * pl.rgrp + ix % gsz) * RW * MR, tok0 = ix / gsz * P::TOK, nt = min(P::TOK, x.T - tok0), ntile = min(RW * MR, m.N / 16 - tile0);
        // ---- loader: running sources of this thread
        const int NK = (ge - gb) * 4;
        const uint4* wg[NW];
        const int8_t* xg[NX];
        bool wok[NW], xok[NX];
#pragma unroll
        for (int i = 0; i < NW; i++) { const int p = tid + i * TH; wok[i] = (p >> 5) < ntile; wg[i] = m.w + ((size_t)(tile0 + (wok[i] ? p >> 5 : 0)) * G + gb) * 128 + (p & 31); }
#pragma unroll
        for (int i = 0; i < NX; i++) { const int p = tid + i * TH; xok[i] = (p >> 2) < nt; xg[i] = x.q + (size_t)(tok0 + (xok[i] ? p >> 2 : 0)) * m.K + gb * GRP + (p & 3) * 16; }
        auto records = [&](int gr) {                         // scales and sums of group gr
            const unsigned d = r0 + (gr & 3) * P::RB;
            if (tid < NRW) cp16(d + tid * 16, reinterpret_cast<const char*>(m.sc + ((size_t)(tile0 + ((tid >> 2) < ntile ? tid >> 2 : 0)) * G + gr) * 8) + (tid & 3) * 16);
            else if (tid - NRW < NRX) { const int p = (tid - NRW) * 4; cp16(d + P::ROWS * 4 + p * 4, x.xs + (size_t)gr * x.ldt + tok0 + (p < nt ? p : 0)); }
        };
        auto issue = [&](int k) {
            if (is) wait(b0 + (S + ii) * 8, (is - 1) & 1);   // every warp has read what this slot held
            const unsigned d = s0 + ii * P::ST;
#pragma unroll
            for (int i = 0; i < NW; i++) { if (NW * TH == RW * MR * 32 || tid + i * TH < RW * MR * 32) cp16(d + (tid + i * TH) * 16, wg[i], wok[i]); wg[i] += 32; }   // a copy that is not ok clears its place
#pragma unroll
            for (int i = 0; i < NX; i++) { if (NX * TH == P::TOK * 4 || tid + i * TH < P::TOK * 4) cp16(d + P::WB + (tid + i * TH) * 16, xg[i], xok[i]); xg[i] += 64; }
            if (k == 0) records(gb);
            if ((k & 3) == 3 && k + 1 < NK) records(gb + (k >> 2) + 1);
            asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(b0 + ii * 8) : "memory");
            if (++ii == S) ii = 0, is++;
        };
#pragma unroll 1
        for (int k = 0; k < S - 1 && k < NK; k++) issue(k);
        // ---- products
        uint32_t f[MR][NT][4], c[MR][NT][4];
#pragma unroll
        for (int r = 0; r < MR; r++)
#pragma unroll
            for (int n = 0; n < NT; n++)
#pragma unroll
                for (int e = 0; e < 4; e++) { f[r][n][e] = sum_start(ge - gb); c[r][n][e] = 0u; }
        const uint4 mq = lds4(q0);
#pragma unroll 1
        for (int gr = gb; gr < ge; gr++) {
#pragma unroll
            for (int h = 0; h < 4; h++) {
                const int k = (gr - gb) * 4 + h;
                wait(b0 + ci * 8, cs & 1);
                const unsigned so = ci * P::ST;
                uint32_t a[MR][2][4];
#pragma unroll
                for (int r = 0; r < MR; r++) { const uint4 w = lds4(wl + so + r * 512); frag(a[r][0], w.x, w.y), frag(a[r][1], w.z, w.w); }
#pragma unroll
                for (int n = 0; n < NT; n++) {
                    const uint4 v = lds4(xl + so + n * 512);
#pragma unroll
                    for (int r = 0; r < MR; r++) {
                        if (h == 0) mma0(c[r][n], a[r][0], v.x, v.y, mq); else mma(c[r][n], a[r][0], v.x, v.y);
                        mma(c[r][n], a[r][1], v.z, v.w);
                    }
                }
                if (lane == 0) { unsigned long long z; asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(z) : "r"(b0 + (S + ci) * 8) : "memory"); }
                if (++ci == S) ci = 0, cs++;
                if (k + S - 1 < NK) issue(k + S - 1);
            }
            const unsigned ro = (gr & 3) * P::RB;
#pragma unroll
            for (int r = 0; r < MR; r++) {
                const uint2 z = lds2(scl + ro + r * 64);
                const Sc a = sc_lo(z.x), b = sc_hi(z.y);
#pragma unroll
                for (int n = 0; n < NT; n++) {
                    const uint2 q = lds2(xsl + ro + n * 32);
                    const float u0 = __uint_as_float(q.x), u1 = __uint_as_float(q.y);
                    f[r][n][0] += term(c[r][n][0], u0, a), f[r][n][1] += term(c[r][n][1], u1, a), f[r][n][2] += term(c[r][n][2], u0, b), f[r][n][3] += term(c[r][n][3], u1, b);
                }
            }
        }
        // ---- a piece of a unit: leave the sums; the last piece to arrive adds all of them
        bool emit = true;
        if (!whole && pl.parts > 1) {
            const int j = unit - pl.full;
            uint4* p = ws + ((size_t)j * pl.parts + piece) * P::PART + tid * MR * NT;
#pragma unroll
            for (int r = 0; r < MR; r++)
#pragma unroll
                for (int n = 0; n < NT; n++) p[r * NT + n] = make_uint4(f[r][n][0], f[r][n][1], f[r][n][2], f[r][n][3]);
            __threadfence();
            __syncthreads();
            if (tid == 0) { s_last = (int)atomicInc(ctr + 1 + j, pl.parts - 1); __threadfence(); }
            __syncthreads();
            emit = s_last == pl.parts - 1;
            if (emit)
#pragma unroll 1
                for (int q = 0; q < pl.parts; q++)
#pragma unroll
                    for (int r = 0; r < MR; r++)
#pragma unroll
                        for (int n = 0; n < NT; n++) {
                            const uint4 v = __ldcg(ws + ((size_t)j * pl.parts + q) * P::PART + tid * MR * NT + r * NT + n);
                            if (q == piece) continue;        // its own sums are still here
                            f[r][n][0] += v.x, f[r][n][1] += v.y, f[r][n][2] += v.z, f[r][n][3] += v.w;
                        }
        }
        if (emit) {
            float gr[MR][2];                                 // the ending's reads of global memory, all at once
#pragma unroll
            for (int r = 0; r < MR; r++) { const float* q = m.grid + (tile0 + min(rw * MR + r, ntile - 1)) * 16 + g; gr[r][0] = q[0], gr[r][1] = q[8]; }
#pragma unroll
            for (int n = 0; n < NT; n++)
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const int tk = (tw * NT + n) * 8 + 2 * t + e;
                    float mv = 0.f;
                    if (tk < nt) {
                        const float z = a8_scale(x.amax[tok0 + tk]);
                        const size_t row = (size_t)(tok0 + tk) * ldy;
#pragma unroll
                        for (int r = 0; r < MR; r++) {
                            const int tl = rw * MR + r;
                            if (tl >= ntile) continue;
                            const float p = sum_out(f[r][n][e], gr[r][0], z), q = sum_out(f[r][n][2 + e], gr[r][1], z);
                            if (EPI == E_GLU) { const bf16 v = __float2bfloat16(silu(p) * q); reinterpret_cast<bf16*>(y)[row + (tile0 + tl) * 8 + g] = v; mv = fmaxf(mv, fabsf(__bfloat162float(v))); }
                            else if (EPI == E_SUM) reinterpret_cast<bf16*>(y)[row + (tile0 + tl) * 8 + g] = __float2bfloat16(p + q);
                            else if (EPI == E_BF) { bf16* o = reinterpret_cast<bf16*>(y) + row + (tile0 + tl) * 16 + g; o[0] = __float2bfloat16(p), o[8] = __float2bfloat16(q); }
                            else { float* o = reinterpret_cast<float*>(y) + row + (tile0 + tl) * 16 + g; o[0] = p, o[8] = q; }
                        }
                    }
                    if (EPI == E_GLU) {
#pragma unroll
                        for (int o = 4; o < 32; o <<= 1) mv = fmaxf(mv, __shfl_xor_sync(0xffffffffu, mv, o));
                        if (g == 0) am[rw][tk] = mv;
                    }
                }
            if (EPI == E_GLU) {
                __syncthreads();
                if (tid < P::TOK && tid < nt) {
                    float v = 0.f;
#pragma unroll
                    for (int q = 0; q < RW; q++) v = fmaxf(v, am[q][tid]);
                    raise(amax_out + tok0 + tid, v);
                }
            }
        }
    }
}
constexpr size_t PF_WS = 24u << 20;                           // bytes of sums that wait for the other pieces of their unit
template <int MR, int NT, int RW, int TW> PfPlan pf_plan(int N, int K, int T, int grid, int rgrp) {
    using P = PfShape<MR, NT, RW, TW>;
    const int units = ((N + P::ROWS - 1) / P::ROWS) * ((T + P::TOK - 1) / P::TOK), rem = units % grid;
    PfPlan p{grid, units - rem, 1, 0, rgrp};
    if (rem) {   // the last round: units in as many pieces as end first. Beside its columns a piece costs as much as 12 groups of them (measured: starting,
                 // sums that meet), so a second round for a few pieces costs more than longer pieces
        double best = 1e30;
        for (int q = 1; q == 1 || (q <= std::min(24, K / GRP / 2) && (size_t)rem * q * P::PART * 16 <= PF_WS); q++) {
            const double t = (rem * q + grid - 1) / grid * ((double)K / GRP / q + 12.);
            if (t < 0.99 * best) best = t, p.parts = q;
        }
    }
    p.total = p.full + rem * p.parts;
    return p;
}
}  // namespace gl
