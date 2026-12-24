// INT4 products of a decode step, up to 64 rows (NT x 8); bound by DRAM.
//   k_verify   one long-lived block per SM, equal shares of the (256 rows, 64 columns) stream; weights and activations
//              through shared memory, 7 stages in flight
//   k_verify_t one small block per 16-row tile, weights straight into registers
// arch: public (kernel benches in tools/glimmer)
#pragma once
#include "format.cuh"
#include "step_clocks.cuh"

namespace gl {
// ---- decode, long-lived blocks. The stream of (row block, chunk) pairs is cut into gridDim equal shares. The share that holds
// chunk 0 of a row block owns it and adds the partial sums of the shares behind it. Shares are cut between groups of columns: the
// sums are exact. A share that is not the owner is its block's first one, so an owner never waits long. flags: 0 at rest.
constexpr int VR = 256, VTH = 512;
template <int NT> GL_HD constexpr int v_slots() { return NT > 6 ? 7 : 8; }   // stages in flight + 1, as many as shared memory holds
template <int NT> GL_HD constexpr int v_stage() { return VR * 32 + NT * 8 * 64; }
template <int NT> GL_HD constexpr int v_smem() { return v_slots<NT>() * (v_stage<NT>() + NT * 8 * 4); }
template <int NT, int EPI, int IN>
__global__ void __launch_bounds__(VTH, 1) k_verify(const __grid_constant__ Mat m, const __grid_constant__ Act x, void* __restrict__ y, int ldy, uint4* __restrict__ part, int* __restrict__ flags, float* __restrict__ amax_out) {
    extern __shared__ __align__(128) char sm[];
    __shared__ float am[16][NT * 8];
    constexpr int VS = v_slots<NT>(), ST = v_stage<NT>(), XO = VR * 32;
    const unsigned s0 = sma(sm), xs0 = s0 + VS * ST;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int C = m.K / 64, G = gridDim.x, b = blockIdx.x, nrb = (m.N + VR - 1) / VR, ntile = m.N / 16, total = nrb * C;
    auto bstart = [&](int q) { return (int)((long long)(total / 4) * q / G) * 4; };
    const int start = bstart(b), end = bstart(b + 1);
    if (start == end) return;                                // a small matrix has fewer groups than the grid has blocks
    // ---- loader
    int lrb = start / C, lch = start % C, li = start, lsum = 0;
    const int xtok = IN == IN_BF ? tid >> 4 : tid >> 2;
    const bool xthr = xtok < NT * 8;
    const int xrow = xthr && xtok < x.T ? xtok : 0;          // rows past T: any valid row, never stored
    const float linv = IN == IN_BF ? 1.f / a8_scale(x.amax[xrow]) : 0.f;
    uint2 pend = make_uint2(0, 0);
    int pstage = -1;
    bool pend_sum = false;
    auto settle = [&]() {                                    // bf16: the values asked for one stage ago, rounded to int8
        if (IN != IN_BF || !xthr || pstage < 0) return;
        const float2 p = b2(pend.x), q = b2(pend.y);
        const int a = a8(p.x, linv), c = a8(p.y, linv), d = a8(q.x, linv), e = a8(q.y, linv);
        *reinterpret_cast<uint32_t*>(sm + pstage * ST + XO + xtok * 64 + (tid & 3) * 16 + ((tid >> 2) & 3) * 4) = bytes4(a, c, d, e);
        lsum += (a + c) + (d + e);
        if (pend_sum) {
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, o);
            if ((tid & 15) == 0) reinterpret_cast<float*>(sm + VS * ST)[pstage * NT * 8 + xtok] = (float)lsum;
            lsum = 0;
        }
        pstage = -1;
    };
    auto load = [&]() {
        settle();
        if (li < end) {
            const int st = (li - start) % VS;
            const unsigned d = s0 + st * ST;
            const int tl = lrb * 16 + warp;
            if (tl < ntile) cp16(d + tid * 16, m.w + ((size_t)tl * C + lch) * 32 + lane);
            if (xthr) {
                if (IN == IN_I8) cp16(d + XO + tid * 16, x.q + (size_t)xrow * m.K + lch * 64 + (tid & 3) * 16);
                else pend = *reinterpret_cast<const uint2*>(x.x + (size_t)xrow * m.K + lch * 64 + (tid & 15) * 4), pstage = st, pend_sum = (lch & 3) == 3 || li == end - 1;
            }
            li++;
            if (++lch == C) lch = 0, lrb++;
        }
        cp_commit();
    };
#pragma unroll 1
    for (int i = 0; i < VS - 1; i++) load();
    // ---- products
    int rb = start / C, ch = start % C;
    bool owner = ch == 0;
    const uint2* scp = m.sc + ((size_t)(rb * 16 + warp) * (C / 4) + ch / 4) * 8 + g;
    uint2 sn = make_uint2(0, 0);
    if (rb * 16 + warp < ntile) sn = *scp;
    uint32_t f[NT][4], c[NT][4];
    int groups = 0;                                          // terms added so far
#pragma unroll
    for (int n = 0; n < NT; n++)
#pragma unroll
        for (int e = 0; e < 4; e++) f[n][e] = 0u, c[n][e] = MAGIC_BITS;
    int st = 0;
#pragma unroll 1
    for (int i = start; i < end; i++) {
        cp_wait<VS - 2>();                                   // stage i has landed (stages up to i + VS - 2 are issued)
        __syncthreads();                                     // ... for every thread, and every warp is done with stage i - 1:
        load();                                              // its slot takes stage i + VS - 1
        const unsigned d = s0 + st * ST;
        const uint4 w = lds4(d + tid * 16);
        uint32_t a0[4], a1[4];
        frag(a0, w.x, w.y), frag(a1, w.z, w.w);
#pragma unroll
        for (int n = 0; n < NT; n++) {
            const uint4 v = lds4(d + XO + (n * 8 + g) * 64 + t * 16);
            mma(c[n], a0, v.x, v.y), mma(c[n], a1, v.z, v.w);
        }
        const bool gend = (ch & 3) == 3, send = ch == C - 1 || i == end - 1;
        if (gend) {
            groups++;
            const Sc a = sc_lo(sn.x), h = sc_hi(sn.y);
#pragma unroll
            for (int n = 0; n < NT; n++) {
                float2 u = make_float2(0.f, 0.f);
                if (IN == IN_BF) { const uint2 z = lds2(xs0 + (st * NT * 8 + n * 8 + 2 * t) * 4); u = make_float2(__uint_as_float(z.x), __uint_as_float(z.y)); }
                else u = *reinterpret_cast<const float2*>(x.xs + (size_t)(ch >> 2) * x.ldt + n * 8 + 2 * t);
                f[n][0] += term(c[n][0], u.x, a), f[n][1] += term(c[n][1], u.y, a), f[n][2] += term(c[n][2], u.x, h), f[n][3] += term(c[n][3], u.y, h);
                c[n][0] = c[n][1] = c[n][2] = c[n][3] = MAGIC_BITS;
            }
            // the next group's scales (in order also across row blocks of a tile column)
            scp = m.sc + ((size_t)((ch == C - 1 ? rb + 1 : rb) * 16 + warp) * (C / 4) + (ch == C - 1 ? 0 : (ch + 1) / 4)) * 8 + g;
            if (i + 1 < end && (ch == C - 1 ? rb + 1 : rb) * 16 + warp < ntile) sn = *scp;
        }
        st = st + 1 == VS ? 0 : st + 1;
        if (!send) { ch++; continue; }
        // ---- end of this share of row block rb
        const int tile = rb * 16 + warp;
#pragma unroll
        for (int n = 0; n < NT; n++)
#pragma unroll
            for (int e = 0; e < 4; e++) f[n][e] += sum_start(groups);
        if (!owner) {
#pragma unroll
            for (int n = 0; n < NT; n++) part[((size_t)b * NT + n) * VTH + tid] = make_uint4(f[n][0], f[n][1], f[n][2], f[n][3]);
            __threadfence();
            __syncthreads();
            if (tid == 0) asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(flags + b), "r"(1) : "memory");
        } else {
            const int rend = (rb + 1) * C;
#pragma unroll 1
            for (int q = b + 1; q < G && bstart(q) < rend; q++) {
                if (bstart(q) == bstart(q + 1)) continue;    // nothing comes from there
                if (tid == 0) {
                    unsigned v;
                    const long long c0 = clock64();
                    do {                                     // about 10 s: a fault, not a wait
                        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(flags + q) : "memory");
                        if (!v && clock64() - c0 > (1ll << 34)) __trap();
                    } while (!v);
                }
                __syncthreads();
#pragma unroll
                for (int n = 0; n < NT; n++) { const uint4 p = __ldcg(part + ((size_t)q * NT + n) * VTH + tid); f[n][0] += p.x, f[n][1] += p.y, f[n][2] += p.z, f[n][3] += p.w; }
                __syncthreads();
                if (tid == 0) flags[q] = 0;
            }
#pragma unroll
            for (int n = 0; n < NT; n++) {
                const float g0 = tile < ntile ? m.grid[tile * 16 + g] : 0.f, g1 = tile < ntile ? m.grid[tile * 16 + g + 8] : 0.f;
                float am2[2] = {0.f, 0.f};
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const int tok = 8 * n + 2 * t + e;
                    if (tok >= x.T || tile >= ntile) continue;
                    const float z = a8_scale(x.amax[tok]), p = sum_out(f[n][e], g0, z), q = sum_out(f[n][2 + e], g1, z);
                    if (EPI == E_GLU) { const bf16 v = __float2bfloat16(silu(p) * q); reinterpret_cast<bf16*>(y)[(size_t)tok * ldy + tile * 8 + g] = v; am2[e] = fabsf(__bfloat162float(v)); }
                    else if (EPI == E_SUM) reinterpret_cast<bf16*>(y)[(size_t)tok * ldy + tile * 8 + g] = __float2bfloat16(p + q);
                    else if (EPI == E_BF) { bf16* o = reinterpret_cast<bf16*>(y) + (size_t)tok * ldy + tile * 16 + g; o[0] = __float2bfloat16(p), o[8] = __float2bfloat16(q); }
                    else { float* o = reinterpret_cast<float*>(y) + (size_t)tok * ldy + tile * 16 + g; o[0] = p, o[8] = q; }
                }
                if (EPI == E_GLU) {
#pragma unroll
                    for (int o = 4; o < 32; o <<= 1) am2[0] = fmaxf(am2[0], __shfl_xor_sync(0xffffffffu, am2[0], o)), am2[1] = fmaxf(am2[1], __shfl_xor_sync(0xffffffffu, am2[1], o));
                    if (g == 0) am[warp][n * 8 + 2 * t] = am2[0], am[warp][n * 8 + 2 * t + 1] = am2[1];
                }
            }
            if (EPI == E_GLU) {
                __syncthreads();
                if (tid < NT * 8 && tid < x.T) {
                    float v = 0.f;
#pragma unroll
                    for (int q = 0; q < 16; q++) v = fmaxf(v, am[q][tid]);
                    raise(amax_out + tid, v);
                }
                __syncthreads();
            }
        }
#pragma unroll
        for (int n = 0; n < NT; n++) f[n][0] = f[n][1] = f[n][2] = f[n][3] = 0u;
        rb++, ch = 0, owner = true, groups = 0;
    }
    cp_wait<0>();
}

// ---- decode, one small block per tile, the columns split over its warps (int8 activations only)
template <int NT, int EPI> __global__ void __launch_bounds__(256) k_verify_t(const __grid_constant__ Mat m, const __grid_constant__ Act x, void* __restrict__ y, int ldy, float* __restrict__ amax_out) {
    clock_start();
    __shared__ uint4 part[8][NT][32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5, tile = blockIdx.x;
    const int g = lane >> 2, t = lane & 3, G = m.K / GRP;
    const int gb = warp * G / nw, ge = (warp + 1) * G / nw;
    const uint4* wp = m.w + ((size_t)tile * G + gb) * 128 + lane;    // 4 chunks x 32 lanes per group
    const uint2* sp = m.sc + ((size_t)tile * G + gb) * 8 + g;
    const uint4* xr[NT];
#pragma unroll
    for (int n = 0; n < NT; n++) xr[n] = reinterpret_cast<const uint4*>(x.q + (size_t)(8 * n + g < x.T ? 8 * n + g : 0) * m.K) + gb * 16 + t;
    const float* xs = x.xs + (size_t)gb * x.ldt + 2 * t;
    uint32_t f[NT][4];
#pragma unroll
    for (int n = 0; n < NT; n++) f[n][0] = f[n][1] = f[n][2] = f[n][3] = sum_start(ge - gb);
    uint4 w[4], nx[4];                                               // this group, the next one in flight
    uint2 s, ns = make_uint2(0, 0);
#pragma unroll
    for (int c = 0; c < 4; c++) nx[c] = gb < ge ? ld_stream(wp + c * 32) : make_uint4(0, 0, 0, 0);
    if (gb < ge) ns = *sp;
    const uint4 mq = make_uint4(MAGIC_BITS, MAGIC_BITS, MAGIC_BITS, MAGIC_BITS);
    for (int i = gb; i < ge; i++) {
#pragma unroll
        for (int c = 0; c < 4; c++) w[c] = nx[c];
        s = ns;
        wp += 128, sp += 8;
        if (i + 1 < ge) {
#pragma unroll
            for (int c = 0; c < 4; c++) nx[c] = ld_stream(wp + c * 32);
            ns = *sp;
        }
        uint32_t c4[NT][4];
#pragma unroll
        for (int c = 0; c < 4; c++) {
            uint32_t a[4], b[4];
            frag(a, w[c].x, w[c].y), frag(b, w[c].z, w[c].w);
#pragma unroll
            for (int n = 0; n < NT; n++) {
                const uint4 v = xr[n][c * 4];
                if (c == 0) mma0(c4[n], a, v.x, v.y, mq); else mma(c4[n], a, v.x, v.y);
                mma(c4[n], b, v.z, v.w);
            }
        }
        const Sc a = sc_lo(s.x), h = sc_hi(s.y);
#pragma unroll
        for (int n = 0; n < NT; n++) {
            const float2 u = *reinterpret_cast<const float2*>(xs + n * 8);
            f[n][0] += term(c4[n][0], u.x, a), f[n][1] += term(c4[n][1], u.y, a), f[n][2] += term(c4[n][2], u.x, h), f[n][3] += term(c4[n][3], u.y, h);
            xr[n] += 16;
        }
        xs += x.ldt;
    }
    if (nw > 1) {
        if (warp)
#pragma unroll
            for (int n = 0; n < NT; n++) part[warp][n][lane] = make_uint4(f[n][0], f[n][1], f[n][2], f[n][3]);
        __syncthreads();
        if (warp) return;
        for (int q = 1; q < nw; q++)
#pragma unroll
            for (int n = 0; n < NT; n++) { const uint4 p = part[q][n][lane]; f[n][0] += p.x, f[n][1] += p.y, f[n][2] += p.z, f[n][3] += p.w; }
    }
    const float g0 = m.grid[tile * 16 + g], g1 = m.grid[tile * 16 + g + 8];
#pragma unroll
    for (int n = 0; n < NT; n++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const int tok = 8 * n + 2 * t + e;
            float mv = 0.f;
            if (tok < x.T) {
                const float z = a8_scale(x.amax[tok]), p = sum_out(f[n][e], g0, z), q = sum_out(f[n][2 + e], g1, z);
                if (EPI == E_GLU) { const bf16 v = __float2bfloat16(silu(p) * q); reinterpret_cast<bf16*>(y)[(size_t)tok * ldy + tile * 8 + g] = v; mv = fabsf(__bfloat162float(v)); }
                else if (EPI == E_SUM) reinterpret_cast<bf16*>(y)[(size_t)tok * ldy + tile * 8 + g] = __float2bfloat16(p + q);
                    else if (EPI == E_BF) { bf16* o = reinterpret_cast<bf16*>(y) + (size_t)tok * ldy + tile * 16 + g; o[0] = __float2bfloat16(p), o[8] = __float2bfloat16(q); }
                else { float* o = reinterpret_cast<float*>(y) + (size_t)tok * ldy + tile * 16 + g; o[0] = p, o[8] = q; }
            }
            if (EPI == E_GLU) {
#pragma unroll
                for (int o = 4; o < 32; o <<= 1) mv = fmaxf(mv, __shfl_xor_sync(0xffffffffu, mv, o));
                if (g == 0 && tok < x.T) raise(amax_out + tok, mv);
            }
        }
    if (threadIdx.x == 0) clock_event(0, x.T);
}
}  // namespace gl
