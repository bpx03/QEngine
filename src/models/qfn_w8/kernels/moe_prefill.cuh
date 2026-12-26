// Flash-Next / Qwen4 kernels: MoE prefill (jobs, expert GEMMs, slot sums). Lines 8552-9116 of flash_kernels.cuh before the R4 split.
// Holds: k_jobs_pf, k_moe_gu_pf2, k_dbg_hash, k_moe_dn_pf, k_slot_cuts, k_moe_dn_slot, SlotBuf, k_moe_sum*, k_spin, k_possub.
// A piece of kernels.cuh, included there inside namespace flash after kernels/hc_prefill.cuh; not a standalone header.
// MoE prefill jobs: per expert the rows routed to it (token list + weight), jobs = local groups of hit experts
// (+ the shared expert: all rows). One block of 512 threads.
__global__ void __launch_bounds__(NE) k_jobs_pf(int C, const int* __restrict__ gmap, const char* __restrict__ groups,
                                                 ColdTab ct, int ndev, const int* __restrict__ gsel,
                                                 const float* __restrict__ gw, const float* __restrict__ gsh,
                                                 PfJob* __restrict__ jobs, int* __restrict__ tl, float* __restrict__ wl,
                                                 int* __restrict__ njobs, int* __restrict__ inv = nullptr) { QE_IDLE_PROBE_SITE;
    __shared__ int cnt[NE + 1], off[NE + 1], fill[NE + 1], jbase[NE + 1], abase[NE + 1], nloc[NE];
    __shared__ int wtot[NWE], wtot2[NWE], wtot3[NWE];
    const int e = threadIdx.x, warp = e >> 5, lane = e & 31;
    cnt[e] = 0;
    fill[e] = 0;
    if (e == 0) { cnt[NE] = C; fill[NE] = 0; }
    __syncthreads();
    for (int i = e; i < C * TOPK; i += NE) atomicAdd(&cnt[gsel[i]], 1);
    __syncthreads();
    int ng = 0;
    int gm[NGRP];
#pragma unroll
    for (int g = 0; g < NGRP; g++) { gm[g] = gmap[e * NGRP + g]; ng += (gm[g] >= 0 && cnt[e] > 0); }
    nloc[e] = ng;
    // exclusive scans: token-list offsets (count) and job indices (local groups)
    const int ar = ng * cnt[e];  // activation rows of the expert's local groups
    const int nq = (cnt[e] + PF_SHJ - 1) / PF_SHJ;  // row chunks of the expert (jobs = chunks x local groups)
    int a = cnt[e], b = ng * nq, c3 = ar;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int na = __shfl_up_sync(0xffffffffu, a, o), nb = __shfl_up_sync(0xffffffffu, b, o), nc = __shfl_up_sync(0xffffffffu, c3, o);
        if (lane >= o) { a += na; b += nb; c3 += nc; }
    }
    if (lane == 31) { wtot[warp] = a; wtot2[warp] = b; wtot3[warp] = c3; }
    __syncthreads();
    int ba = 0, bb = 0, bc = 0, ta = 0, tb = 0, tc = 0;
    for (int w2 = 0; w2 < NWE; w2++) {
        if (w2 < warp) { ba += wtot[w2]; bb += wtot2[w2]; bc += wtot3[w2]; }
        ta += wtot[w2]; tb += wtot2[w2]; tc += wtot3[w2];
    }
    off[e] = ba + a - cnt[e];
    jbase[e] = bb + b - ng * nq;
    abase[e] = bc + c3 - ar;
    if (e == 0) { off[NE] = ta; jbase[NE] = tb; abase[NE] = tc; }
    __syncthreads();
    for (int i = e; i < C * TOPK; i += NE) {
        const int ex = gsel[i];
        const int slot = off[ex] + atomicAdd(&fill[ex], 1);
        tl[slot] = i / TOPK;
        wl[slot] = gw[i];
        // slot of (row, k) for the slot-buffer down's sums (k_moe_sum); -1: the expert has no group on this card (no
        // job writes the slot, it holds another expert's output from an earlier batch)
        if (inv) inv[i] = nloc[ex] > 0 ? slot : -1;
    }
    for (int i = e; i < C; i += NE) { tl[ta + i] = i; wl[ta + i] = gsh[i]; }
    __syncthreads();
    auto mk = [&](int li, int shg = -1) { return grp_job(groups, li, ndev, ct, nullptr, gmap, shg); };
    if (cnt[e] > 0) {
        int j = jbase[e];
        for (int q = 0; q < nq; q++) {
            int k = 0;
            for (int g = 0; g < NGRP; g++)
                if (gm[g] >= 0) {
                    PfJob pj; pj.w = mk(gm[g]); pj.off = off[e] + q * PF_SHJ; pj.n = min(PF_SHJ, cnt[e] - q * PF_SHJ);
                    pj.aoff = abase[e] + k * cnt[e] + q * PF_SHJ; pj.ng = k == 0 ? ng : 0;
                    jobs[j++] = pj; k++;
                }
        }
    }
    if (e == 0) {
        // shared expert: every row; jobs of PF_SHJ rows (many blocks instead of a few long ones at the end of the grid),
        // the local groups of one row chunk consecutive (k_moe_dn_pf merges them: ng on the chunk's first job)
        int nl = 0, lis[NGRP], lgs[NGRP];
        for (int g = 0; g < NGRP; g++) {
            const int li = gmap[NE * NGRP + g];
            if (li >= 0) { lgs[nl] = g; lis[nl++] = li; }
        }
        int j = tb;
        for (int q = 0; q * PF_SHJ < C; q++)
            for (int k = 0; k < nl; k++) {
                PfJob pj; pj.w = mk(lis[k], lgs[k]); pj.off = ta + q * PF_SHJ; pj.n = min(PF_SHJ, C - q * PF_SHJ);
                pj.aoff = tc + k * C + q * PF_SHJ; pj.ng = k == 0 ? nl : 0; jobs[j++] = pj;
            }
        *njobs = j;
    }
}
// fp16 gate_up of a prefill job (the engine runs W4A8 k_moe_gu_q; kept as the fp16 reference of tools/mb/mb_moe.cu):
// act[off + i][128] = silu(g) * u * w. One block per job covers all 256 gate_up rows (8 warps x 2 16-row tiles) for
// 32-token tiles; the tokens' x K-slices (64 columns) are staged once per block in shared memory by cp.async (double
// buffer). Per element: 64-column fp16 chunks flushed with the group scale, the K order sequential.
__global__ void __launch_bounds__(256) k_moe_gu_pf2(const PfJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                    const int* __restrict__ tl, const float* __restrict__ wl,
                                                    const __half* __restrict__ x, __half* __restrict__ act) { QE_IDLE_PROBE_SITE;
    constexpr int NT = 4, TT = 8 * NT, XP = 72;  // tokens per tile, padded halves per staged row (64 + 8)
    constexpr int groups = H >> 7, chunks = H >> 6;
    __shared__ __align__(16) __half xs[2][TT][XP];
    const int nj = *njobs;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t4 = lane & 3;
    for (int job = blockIdx.x; job < nj; job += gridDim.x) {
        const PfJob pj = jobs[job];
        const uint4* qp0 = pj.w.gq + (size_t)(2 * warp) * chunks * 32 + lane;
        const uint4* qp1 = pj.w.gq + (size_t)(2 * warp + 1) * chunks * 32 + lane;
        const __half* sp0 = pj.w.gs + (size_t)(2 * warp) * groups * 16;
        const __half* sp1 = pj.w.gs + (size_t)(2 * warp + 1) * groups * 16;
        for (int t0 = 0; t0 < pj.n; t0 += TT) {
            const int m = min(TT, pj.n - t0), nt = (m + 7) >> 3;
            // staging: thread i -> token row i / 8, 16-byte piece i % 8 of the 64-column slice
            const int st_r = threadIdx.x >> 3, st_p = threadIdx.x & 7;
            const __half* xrow = x + (size_t)tl[pj.off + t0 + (st_r < m ? st_r : 0)] * H + st_p * 8;
            auto stage = [&](int ch, int b) {
                const unsigned dst = (unsigned)__cvta_generic_to_shared(&xs[b][st_r][st_p * 8]);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(xrow + (size_t)ch * 64));
                asm volatile("cp.async.commit_group;");
            };
            float acc[2][NT][4];
#pragma unroll
            for (int a = 0; a < 2; a++)
#pragma unroll
                for (int j = 0; j < NT; j++) acc[a][j][0] = acc[a][j][1] = acc[a][j][2] = acc[a][j][3] = 0.f;
            stage(0, 0);
            uint4 wn0 = __ldg(qp0), wn1 = __ldg(qp1);
            for (int ch = 0; ch < chunks; ch++) {
                const int b = ch & 1;
                const uint4 w0 = wn0, w1 = wn1;
                if (ch + 1 < chunks) {
                    stage(ch + 1, b ^ 1);
                    wn0 = __ldg(qp0 + (size_t)(ch + 1) * 32);
                    wn1 = __ldg(qp1 + (size_t)(ch + 1) * 32);
                    asm volatile("cp.async.wait_group 1;");
                } else {
                    asm volatile("cp.async.wait_group 0;");
                }
                __syncthreads();
                const int gi = ch >> 1;
                const float s00 = __half2float(sp0[gi * 16 + g]) * kXhScale, s08 = __half2float(sp0[gi * 16 + g + 8]) * kXhScale;
                const float s10 = __half2float(sp1[gi * 16 + g]) * kXhScale, s18 = __half2float(sp1[gi * 16 + g + 8]) * kXhScale;
                uint4 b0[NT], b1[NT];
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    if (j < nt) {
                        b0[j] = *reinterpret_cast<const uint4*>(&xs[b][8 * j + g][t4 * 16]);
                        b1[j] = *reinterpret_cast<const uint4*>(&xs[b][8 * j + g][t4 * 16 + 8]);
                    }
                }
                uint32_t h0[NT][2], h1[NT][2];
#pragma unroll
                for (int j = 0; j < NT; j++) h0[j][0] = h0[j][1] = h1[j][0] = h1[j][1] = 0u;
                const uint32_t wa[4] = {w0.x, w0.y, w0.z, w0.w}, wb[4] = {w1.x, w1.y, w1.z, w1.w};
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    uint32_t a0[4], a1[4];
                    xh_dequant(wa[q], a0);
                    xh_dequant(wb[q], a1);
#pragma unroll
                    for (int j = 0; j < NT; j++) {
                        if (j < nt) {
                            const uint4& bb = (q >> 1) ? b1[j] : b0[j];
                            const uint32_t x0 = (q & 1) ? bb.z : bb.x, x1 = (q & 1) ? bb.w : bb.y;
                            xh_mma(h0[j], a0, x0, x1);
                            xh_mma(h1[j], a1, x0, x1);
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    if (j < nt) {
                        xh_flush(acc[0][j], h0[j], s00, s08);
                        xh_flush(acc[1][j], h1[j], s10, s18);
                    }
                }
                __syncthreads();  // buffer b is restaged two chunks later
            }
#pragma unroll
            for (int a = 0; a < 2; a++) {
                const int col = (2 * warp + a) * 8 + g;
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    const int n0 = 8 * j + 2 * t4, n1 = n0 + 1;
                    if (n0 < m) store_xh(act + (size_t)(pj.aoff + t0 + n0) * GRP, col, silu(acc[a][j][0]) * acc[a][j][2] * wl[pj.off + t0 + n0]);
                    if (n1 < m) store_xh(act + (size_t)(pj.aoff + t0 + n1) * GRP, col, silu(acc[a][j][1]) * acc[a][j][3] * wl[pj.off + t0 + n1]);
                }
            }
        }
    }
}
// down of a prefill job: part[tok] += W_down(job) . act rows (atomics; 32-row groups). Block = 4 warps, warp = TT
// 16-row output tiles (TT * 16 output dims): the act fragments of a token group are loaded once for its TT tiles.
// debug (FLASH_DBGHASH=1): order-independent 64-bit hash of n 32-bit words added into *out
__global__ void k_dbg_hash(const unsigned* __restrict__ p, size_t n, unsigned long long* __restrict__ out) { QE_IDLE_PROBE_SITE;
    unsigned long long h = 0ull;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        h += (unsigned long long)(p[i] + 0x9e3779b9u) * (2654435761ull * (i + 1) | 1ull);
    for (int o = 16; o > 0; o >>= 1) h += __shfl_xor_sync(0xffffffffu, h, o);
    if ((threadIdx.x & 31) == 0) atomicAdd(out, h);
}
template <int TT, int WF = 0>
__global__ void __launch_bounds__(128) k_moe_dn_pf(const PfJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                   const int* __restrict__ tl, const __half* __restrict__ act,
                                                   float* __restrict__ part, unsigned long long* __restrict__ ipart = nullptr) { QE_IDLE_PROBE_SITE;
    // jobs of one expert are consecutive and share the token list: the first one (ng > 0) runs all its local groups
    // and adds the sum once per output (atomics / ng)
    constexpr int NT = 4;
    const int job = blockIdx.y;
    if (job >= *njobs) return;
    const int ngj = jobs[job].ng;
    if (ngj == 0) return;
    const int pn = jobs[job].n, poff = jobs[job].off;
    const int rb = (blockIdx.x * 4 + (threadIdx.x >> 5)) * TT;  // first 16-row output tile of this warp
    const int lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    for (int t0 = 0; t0 < pn; t0 += 8 * NT) {
        const int m = min(8 * NT, pn - t0);
        float acc[TT][NT][4];
#pragma unroll
        for (int tt = 0; tt < TT; tt++)
#pragma unroll
            for (int j = 0; j < NT; j++) acc[tt][j][0] = acc[tt][j][1] = acc[tt][j][2] = acc[tt][j][3] = 0.f;
        for (int k = 0; k < ngj; k++) {
            const PfJob pj = jobs[job + k];
            uint4 b0[2][NT], b1[2][NT];
#pragma unroll
            for (int c = 0; c < 2; c++)
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    const int li = 8 * j + g < m ? 8 * j + g : 0;
                    const uint4* xr = reinterpret_cast<const uint4*>(act + (size_t)(pj.aoff + t0 + li) * GRP + t4 * 16);
                    b0[c][j] = xr[c * 8];
                    b1[c][j] = xr[c * 8 + 1];
                }
#pragma unroll
            for (int tt = 0; tt < TT; tt++) {
                const int r = rb + tt;
                if (job_s8<WF>(pj.w.gq)) {  // [q35-nf4] INT8 shared-expert record: W8 down tile r, bf16 scales x 16
                    const uint4* q8p = pj.w.dq + (size_t)r * 4 * 32 + lane;
                    const bf16* s8p = reinterpret_cast<const bf16*>(pj.w.ds);
                    const float tg = __bfloat162float(s8p[r * 16 + g]) * (16.f * kXhScale), tg8 = __bfloat162float(s8p[r * 16 + g + 8]) * (16.f * kXhScale);
#pragma unroll
                    for (int c = 0; c < 2; c++) {
                        const uint4 wa = __ldg(q8p + (size_t)(2 * c) * 32), wb = __ldg(q8p + (size_t)(2 * c + 1) * 32);
                        uint32_t hacc[NT][2];
#pragma unroll
                        for (int j = 0; j < NT; j++) hacc[j][0] = hacc[j][1] = 0u;
                        const uint32_t w8[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
                        for (int q = 0; q < 4; q++) {
                            uint32_t a[4];
                            xh_dequant_w8(w8[2 * q], w8[2 * q + 1], a);
#pragma unroll
                            for (int j = 0; j < NT; j++) {
                                if (8 * j >= m) break;
                                const uint4& bb = (q >> 1) ? b1[c][j] : b0[c][j];
                                xh_mma(hacc[j], a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                            }
                        }
#pragma unroll
                        for (int j = 0; j < NT; j++) xh_flush(acc[tt][j], hacc[j], tg, tg8);
                    }
                    continue;
                }
                const uint4* qp = pj.w.dq + (size_t)r * 2 * 32 + lane;
                const uint4 w0 = __ldg(qp), w1 = __ldg(qp + 32);
                uint2 h0 = make_uint2(0u, 0u), h1 = h0;  // [q35-int6] WF 4: high-bit words
                if constexpr (WF == 4) {
                    const uint2* hp = reinterpret_cast<const uint2*>(reinterpret_cast<const char*>(pj.w.dq) + I6_DH_OFF) + (size_t)r * 2 * 32 + lane;
                    h0 = __ldg(hp); h1 = __ldg(hp + 32);
                }
                const float sg = __half2float(pj.w.ds[r * 16 + g]) * (kXhScale * wf_scale<WF>()), sg8 = __half2float(pj.w.ds[r * 16 + g + 8]) * (kXhScale * wf_scale<WF>());
#pragma unroll
                for (int c = 0; c < 2; c++) {
                    const uint4 wc = c ? w1 : w0;
                    const uint2 hc = c ? h1 : h0;
                    uint32_t hacc[NT][2];
#pragma unroll
                    for (int j = 0; j < NT; j++) hacc[j][0] = hacc[j][1] = 0u;
                    const uint32_t words[4] = {wc.x, wc.y, wc.z, wc.w};
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        uint32_t a[4];
                        xh_dequant_wh<WF>(words[q], hc, a, nullptr, q);
#pragma unroll
                        for (int j = 0; j < NT; j++) {
                            if (8 * j >= m) break;
                            const uint4& bb = (q >> 1) ? b1[c][j] : b0[c][j];
                            xh_mma(hacc[j], a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NT; j++) xh_flush(acc[tt][j], hacc[j], sg, sg8);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NT; j++) {
            const int n0 = 8 * j + 2 * t4;
            const int tk0 = n0 < m ? tl[poff + t0 + n0] : -1, tk1 = n0 + 1 < m ? tl[poff + t0 + n0 + 1] : -1;
#pragma unroll
            for (int tt = 0; tt < TT; tt++) {
                const int row0 = (rb + tt) * 16;
#ifdef FLASH_DN_NOATOM  // bench only: atomics cost
                if (acc[tt][j][0] == 123.f) part[0] = acc[tt][j][1] + acc[tt][j][2] + acc[tt][j][3];
                continue;
#endif
                if (ipart) {  // deterministic mode: exact fixed-point sums (order independent), k_fx_to_f after
                    if (tk0 >= 0) {
                        atomicAdd(ipart + (size_t)tk0 * H + row0 + g, fx_of(acc[tt][j][0]));
                        atomicAdd(ipart + (size_t)tk0 * H + row0 + g + 8, fx_of(acc[tt][j][2]));
                    }
                    if (tk1 >= 0) {
                        atomicAdd(ipart + (size_t)tk1 * H + row0 + g, fx_of(acc[tt][j][1]));
                        atomicAdd(ipart + (size_t)tk1 * H + row0 + g + 8, fx_of(acc[tt][j][3]));
                    }
                    continue;
                }
                if (tk0 >= 0) {
                    atomicAdd(part + (size_t)tk0 * H + row0 + g, acc[tt][j][0]);
                    atomicAdd(part + (size_t)tk0 * H + row0 + g + 8, acc[tt][j][2]);
                }
                if (tk1 >= 0) {
                    atomicAdd(part + (size_t)tk1 * H + row0 + g, acc[tt][j][1]);
                    atomicAdd(part + (size_t)tk1 * H + row0 + g + 8, acc[tt][j][3]);
                }
            }
        }
    }
}
template <int Bits, int TT>
__global__ void __launch_bounds__(128) k_moe_dn_pf_w8(const PfJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                   const int* __restrict__ tl, const __half* __restrict__ act,
                                                   float* __restrict__ part, unsigned long long* __restrict__ ipart = nullptr) { QE_IDLE_PROBE_SITE;
    constexpr int NT = 4, NW = Bits / 2;
    const int job = blockIdx.y;
    if (job >= *njobs) return;
    const int ngj = jobs[job].ng;
    if (ngj == 0) return;
    const int pn = jobs[job].n, poff = jobs[job].off;
    const int rb = (blockIdx.x * 4 + (threadIdx.x >> 5)) * TT;
    const int lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    for (int t0 = 0; t0 < pn; t0 += 8 * NT) {
        const int m = min(8 * NT, pn - t0);
        float acc[TT][NT][4];
#pragma unroll
        for (int tt = 0; tt < TT; tt++)
#pragma unroll
            for (int j = 0; j < NT; j++) acc[tt][j][0] = acc[tt][j][1] = acc[tt][j][2] = acc[tt][j][3] = 0.f;
        for (int k = 0; k < ngj; k++) {
            const PfJob pj = jobs[job + k];
            uint4 b0[2][NT], b1[2][NT];
#pragma unroll
            for (int c = 0; c < 2; c++)
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    const int li = 8 * j + g < m ? 8 * j + g : 0;
                    const uint4* xr = reinterpret_cast<const uint4*>(act + (size_t)(pj.aoff + t0 + li) * GRP + t4 * 16);
                    b0[c][j] = xr[c * 8];
                    b1[c][j] = xr[c * 8 + 1];
                }
#pragma unroll
            for (int tt = 0; tt < TT; tt++) {
                const int r = rb + tt;
                const uint4* qp = pj.w.dq + (size_t)r * NW * 32 + lane;
                uint4 w[NW];
#pragma unroll
                for (int q = 0; q < NW; q++) w[q] = __ldg(qp + (size_t)q * 32);
                const float sg = moe_scale<Bits>(pj.w.ds, (size_t)r * 16 + g) * kXhScale,
                            sg8 = moe_scale<Bits>(pj.w.ds, (size_t)r * 16 + g + 8) * kXhScale;
                if constexpr (Bits == 4) {
#pragma unroll
                    for (int c = 0; c < 2; c++) {
                        const uint4 wc = w[c];
                        uint32_t hacc[NT][2];
#pragma unroll
                        for (int j = 0; j < NT; j++) hacc[j][0] = hacc[j][1] = 0u;
                        const uint32_t words[4] = {wc.x, wc.y, wc.z, wc.w};
#pragma unroll
                        for (int q = 0; q < 4; q++) {
                            uint32_t a[4];
                            xh_dequant(words[q], a);
#pragma unroll
                            for (int j = 0; j < NT; j++) {
                                if (8 * j >= m) break;
                                const uint4& bb = (q >> 1) ? b1[c][j] : b0[c][j];
                                xh_mma(hacc[j], a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                            }
                        }
#pragma unroll
                        for (int j = 0; j < NT; j++) xh_flush(acc[tt][j], hacc[j], sg, sg8);
                    }
                } else {
                    w8_group_acc<NT>(min(NT, (m + 7) >> 3), w, &b0[0][0], &b1[0][0], &acc[tt][0][0], sg, sg8);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NT; j++) {
            const int n0 = 8 * j + 2 * t4;
            const int tk0 = n0 < m ? tl[poff + t0 + n0] : -1, tk1 = n0 + 1 < m ? tl[poff + t0 + n0 + 1] : -1;
#pragma unroll
            for (int tt = 0; tt < TT; tt++) {
                const int row0 = (rb + tt) * 16;
                if (ipart) {
                    if (tk0 >= 0) {
                        atomicAdd(ipart + (size_t)tk0 * H + row0 + g, fx_of(acc[tt][j][0]));
                        atomicAdd(ipart + (size_t)tk0 * H + row0 + g + 8, fx_of(acc[tt][j][2]));
                    }
                    if (tk1 >= 0) {
                        atomicAdd(ipart + (size_t)tk1 * H + row0 + g, fx_of(acc[tt][j][1]));
                        atomicAdd(ipart + (size_t)tk1 * H + row0 + g + 8, fx_of(acc[tt][j][3]));
                    }
                    continue;
                }
                if (tk0 >= 0) {
                    atomicAdd(part + (size_t)tk0 * H + row0 + g, acc[tt][j][0]);
                    atomicAdd(part + (size_t)tk0 * H + row0 + g + 8, acc[tt][j][2]);
                }
                if (tk1 >= 0) {
                    atomicAdd(part + (size_t)tk1 * H + row0 + g, acc[tt][j][1]);
                    atomicAdd(part + (size_t)tk1 * H + row0 + g + 8, acc[tt][j][3]);
                }
            }
        }
    }
}
// down of a prefill job into the slot buffer (fp16 act; the engine runs W4A8 k_moe_dn_q, this stays the reference of
// tools/mb/mb_moe.cu): the expert output of every (row, expert) slot of the
// token lists is stored (fp16, x 1/16) instead of added to the row's partial by fp32 atomics (the atomics bound the
// kernel: ~28K per row); k_moe_sum adds a row's 11 slots in a fixed order. Same tiles and arithmetic as k_moe_dn_pf.
constexpr float kSlotScale = 16.f;
struct SlotBuf {  // slot rows [0, n1) in a, the rest in b (the big-batch extension)
    __half* a; int n1; __half* b;
    // slot windows ([qfn-boot-det]): a batch whose m x 11 slots do not fit runs the down + sum once per window
    // [cut[p], cut[p + 1]) of the slot index space (cut at expert boundaries by k_slot_cuts); lo = cut[p] maps a
    // window's slots onto the buffer's rows. cut == nullptr: one window over everything
    int lo = 0; const int* cut = nullptr; int p = 0;
    __device__ __forceinline__ __half* row(int s) const { s -= lo; return s < n1 ? a + (size_t)s * H : b + (size_t)(s - n1) * H; }
};
// cut[0..np] of the slot windows for C rows (S buffer rows each): the routed slots of expert e are [off[e], off[e] +
// cnt[e]) in expert order (as k_jobs_pf lays them out), the shared expert's C slots follow; a window ends before the
// expert that would overflow it, so every job (one expert, one row chunk) lies in one window and a slot's window
// depends only on the routing counts (not on k_jobs_pf's atomic order inside an expert). Unused windows are empty.
__global__ void __launch_bounds__(NE) k_slot_cuts(int C, const int* __restrict__ gsel, int S, int np, int* __restrict__ cut) { QE_IDLE_PROBE_SITE;
    __shared__ int cnt[NE + 1], off[NE + 2], wt[NWE], lo;
    const int e = threadIdx.x, warp = e >> 5, lane = e & 31;
    cnt[e] = 0;
    if (e == 0) cnt[NE] = C;
    __syncthreads();
    for (int i = e; i < C * TOPK; i += NE) atomicAdd(&cnt[gsel[i]], 1);
    __syncthreads();
    int a = cnt[e];  // inclusive scan over experts 0..511 (the shared expert NE follows them)
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, a, o); if (lane >= o) a += v; }
    if (lane == 31) wt[warp] = a;
    __syncthreads();
    for (int w = 0; w < warp; w++) a += wt[w];
    off[e] = a - cnt[e];
    if (e == NE - 1) { off[NE] = a; off[NE + 1] = a + C; }
    if (e == 0) { lo = 0; cut[0] = 0; }
    __syncthreads();
    // greedy window ends: window p ends before the first expert x with off[x] + cnt[x] - lo > S (one x matches: the
    // offsets increase); same cuts as a serial greedy
    for (int p = 1; p <= np; p++) {
        const int l = lo;
        __syncthreads();
        if (off[NE + 1] - l <= S) { if (e == 0) for (int q = p; q <= np; q++) cut[q] = off[NE + 1]; return; }
        for (int x = e; x <= NE; x += NE)
            if (off[x + 1] - l > S && off[x] - l <= S) {
                if (p == np || off[x] == l) __trap();  // too few windows / an expert larger than a window: abort, never drop work
                cut[p] = off[x];
                lo = off[x];
            }
        __syncthreads();
    }
}
template <int TT>
__global__ void __launch_bounds__(128) k_moe_dn_slot(const PfJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                     const __half* __restrict__ act, SlotBuf slots) { QE_IDLE_PROBE_SITE;
    constexpr int NT = 4;
    const int job = blockIdx.y;
    if (job >= *njobs) return;
    const int ngj = jobs[job].ng;
    if (ngj == 0) return;
    const int pn = jobs[job].n, poff = jobs[job].off;
    const int rb = (blockIdx.x * 4 + (threadIdx.x >> 5)) * TT;
    const int lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    for (int t0 = 0; t0 < pn; t0 += 8 * NT) {
        const int m = min(8 * NT, pn - t0);
        float acc[TT][NT][4];
#pragma unroll
        for (int tt = 0; tt < TT; tt++)
#pragma unroll
            for (int j = 0; j < NT; j++) acc[tt][j][0] = acc[tt][j][1] = acc[tt][j][2] = acc[tt][j][3] = 0.f;
        for (int k = 0; k < ngj; k++) {
            const PfJob pj = jobs[job + k];
            uint4 b0[2][NT], b1[2][NT];
#pragma unroll
            for (int c = 0; c < 2; c++)
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    const int li = 8 * j + g < m ? 8 * j + g : 0;
                    const uint4* xr = reinterpret_cast<const uint4*>(act + (size_t)(pj.aoff + t0 + li) * GRP + t4 * 16);
                    b0[c][j] = xr[c * 8];
                    b1[c][j] = xr[c * 8 + 1];
                }
#pragma unroll
            for (int tt = 0; tt < TT; tt++) {
                const int r = rb + tt;
                const uint4* qp = pj.w.dq + (size_t)r * 2 * 32 + lane;
                const uint4 w0 = __ldg(qp), w1 = __ldg(qp + 32);
                const float sg = __half2float(pj.w.ds[r * 16 + g]) * kXhScale, sg8 = __half2float(pj.w.ds[r * 16 + g + 8]) * kXhScale;
#pragma unroll
                for (int c = 0; c < 2; c++) {
                    const uint4 wc = c ? w1 : w0;
                    uint32_t hacc[NT][2];
#pragma unroll
                    for (int j = 0; j < NT; j++) hacc[j][0] = hacc[j][1] = 0u;
                    const uint32_t words[4] = {wc.x, wc.y, wc.z, wc.w};
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        uint32_t a[4];
                        xh_dequant(words[q], a);
#pragma unroll
                        for (int j = 0; j < NT; j++) {
                            if (8 * j >= m) break;
                            const uint4& bb = (q >> 1) ? b1[c][j] : b0[c][j];
                            xh_mma(hacc[j], a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NT; j++) xh_flush(acc[tt][j], hacc[j], sg, sg8);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NT; j++) {
            const int n0 = 8 * j + 2 * t4;
#pragma unroll
            for (int tt = 0; tt < TT; tt++) {
                const int row0 = (rb + tt) * 16;
                if (n0 < m) {
                    __half* o = slots.row(poff + t0 + n0) + row0 + g;
                    o[0] = __float2half_rn(acc[tt][j][0] * (1.f / kSlotScale));
                    o[8] = __float2half_rn(acc[tt][j][2] * (1.f / kSlotScale));
                }
                if (n0 + 1 < m) {
                    __half* o = slots.row(poff + t0 + n0 + 1) + row0 + g;
                    o[0] = __float2half_rn(acc[tt][j][1] * (1.f / kSlotScale));
                    o[8] = __float2half_rn(acc[tt][j][3] * (1.f / kSlotScale));
                }
            }
        }
    }
}
// part[t] = shared slot + the row's TOPK routed slots (k order): every element written, no memset
// slot windows (slots.cut): only this window's slots, window 0 stores, later windows add (fixed order: windows, then
// shared + k order inside a window)
__global__ void __launch_bounds__(H / 8) k_moe_sum(SlotBuf slots, const int* __restrict__ inv, int shoff,
                                                 const int* __restrict__ gmap, float* __restrict__ part) { QE_IDLE_PROBE_SITE;
    const int t = blockIdx.x, i = threadIdx.x;  // 8 columns per thread (H = 2560 = 320 x 8)
    __shared__ int sl[TOPK + 1];
    int lo = 0, hi = 0x7fffffff;
    if (slots.cut) {
        lo = slots.cut[slots.p]; hi = slots.cut[slots.p + 1]; slots.lo = lo;
        if (lo == hi) return;  // empty window (the host's bound is loose)
    }
    if (i < TOPK) { const int v = inv[t * TOPK + i]; sl[i] = v >= lo && v < hi ? v : -1; }  // -1: no group of that expert on this card
    if (i == TOPK) {  // the shared expert's slot, if this card holds a group of it
        bool any = false;
        for (int g = 0; g < NGRP; g++) any |= gmap[NE * NGRP + g] >= 0;
        sl[TOPK] = any && shoff + t >= lo && shoff + t < hi ? shoff + t : -1;
    }
    __syncthreads();
    float a[8];
#pragma unroll
    for (int q = 0; q < 8; q++) a[q] = 0.f;
    if (sl[TOPK] >= 0) {
        const uint4 v = reinterpret_cast<const uint4*>(slots.row(sl[TOPK]))[i];
        const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
        for (int q = 0; q < 4; q++) { const float2 f = __half22float2(h[q]); a[2 * q] = f.x; a[2 * q + 1] = f.y; }
    }
#pragma unroll
    for (int k = 0; k < TOPK; k++) {
        if (sl[k] < 0) continue;
        const uint4 v = reinterpret_cast<const uint4*>(slots.row(sl[k]))[i];
        const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
        for (int q = 0; q < 4; q++) { const float2 f = __half22float2(h[q]); a[2 * q] += f.x; a[2 * q + 1] += f.y; }
    }
    float4* o = reinterpret_cast<float4*>(part + (size_t)t * H) + 2 * i;
    if (slots.cut && slots.p > 0) {
        bool any = false;  // a later window with none of this row's slots leaves the row as it is
#pragma unroll
        for (int k = 0; k <= TOPK; k++) any |= sl[k] >= 0;
        if (!any) return;
        const float4 o0 = o[0], o1 = o[1];
        o[0] = make_float4(o0.x + a[0] * kSlotScale, o0.y + a[1] * kSlotScale, o0.z + a[2] * kSlotScale, o0.w + a[3] * kSlotScale);
        o[1] = make_float4(o1.x + a[4] * kSlotScale, o1.y + a[5] * kSlotScale, o1.z + a[6] * kSlotScale, o1.w + a[7] * kSlotScale);
        return;
    }
    o[0] = make_float4(a[0] * kSlotScale, a[1] * kSlotScale, a[2] * kSlotScale, a[3] * kSlotScale);
    o[1] = make_float4(a[4] * kSlotScale, a[5] * kSlotScale, a[6] * kSlotScale, a[7] * kSlotScale);
}
// [q4pf-moe1w] k_moe_sum over all nwin slot windows in one launch (slots at their absolute rows, cut == nullptr in
// slots): window p's slots summed in k_moe_sum's order (shared expert first, then k), window 0 stored, later windows
// with any slot of the row added onto it: the same float operations in the same order as nwin k_moe_sum launches.
__global__ void __launch_bounds__(H / 8) k_moe_sum_w(SlotBuf slots, const int* __restrict__ cut, int nwin, const int* __restrict__ inv,
                                                   int shoff, const int* __restrict__ gmap, float* __restrict__ part) { QE_IDLE_PROBE_SITE;
    const int t = blockIdx.x, i = threadIdx.x;
    __shared__ int sv[TOPK + 1];
    if (i < TOPK) sv[i] = inv[t * TOPK + i];
    if (i == TOPK) {
        bool any = false;
        for (int g = 0; g < NGRP; g++) any |= gmap[NE * NGRP + g] >= 0;
        sv[TOPK] = any ? shoff + t : -1;
    }
    __syncthreads();
    // window 0 is stored, later ones added onto it: an empty window 0 would add them onto zero instead of onto part
    // (k_slot_cuts never makes one; review L11)
    if (t == 0 && i == 0 && nwin > 1 && cut[0] == cut[1]) __trap();
    float4 o0 = make_float4(0.f, 0.f, 0.f, 0.f), o1 = o0;
    for (int p = 0; p < nwin; p++) {
        const int lo = cut[p], hi = cut[p + 1];
        if (lo == hi) continue;  // empty window (k_moe_sum returns)
        float a[8];
#pragma unroll
        for (int q = 0; q < 8; q++) a[q] = 0.f;
        bool any = false;
        if (sv[TOPK] >= lo && sv[TOPK] < hi) {
            any = true;
            const uint4 v = reinterpret_cast<const uint4*>(slots.row(sv[TOPK]))[i];
            const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
            for (int q = 0; q < 4; q++) { const float2 f = __half22float2(h[q]); a[2 * q] = f.x; a[2 * q + 1] = f.y; }
        }
#pragma unroll
        for (int k = 0; k < TOPK; k++) {
            const int v0 = sv[k];
            if (!(v0 >= lo && v0 < hi)) continue;
            any = true;
            const uint4 v = reinterpret_cast<const uint4*>(slots.row(v0))[i];
            const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
            for (int q = 0; q < 4; q++) { const float2 f = __half22float2(h[q]); a[2 * q] += f.x; a[2 * q + 1] += f.y; }
        }
        if (p > 0) {
            if (!any) continue;
            o0 = make_float4(o0.x + a[0] * kSlotScale, o0.y + a[1] * kSlotScale, o0.z + a[2] * kSlotScale, o0.w + a[3] * kSlotScale);
            o1 = make_float4(o1.x + a[4] * kSlotScale, o1.y + a[5] * kSlotScale, o1.z + a[6] * kSlotScale, o1.w + a[7] * kSlotScale);
        } else {
            o0 = make_float4(a[0] * kSlotScale, a[1] * kSlotScale, a[2] * kSlotScale, a[3] * kSlotScale);
            o1 = make_float4(a[4] * kSlotScale, a[5] * kSlotScale, a[6] * kSlotScale, a[7] * kSlotScale);
        }
    }
    float4* o = reinterpret_cast<float4*>(part + (size_t)t * H) + 2 * i;
    o[0] = o0;
    o[1] = o1;
}
__global__ void k_spin(unsigned ns) { QE_IDLE_PROBE_SITE;  // debug: delay a stream (race stress tests)
    const unsigned long long t0 = clock64();
    while (clock64() - t0 < (unsigned long long)ns * 2ull) {}
}
__global__ void k_possub(int* __restrict__ out, const int* __restrict__ pos, int n) { QE_IDLE_PROBE_SITE;
    // strided: n = PFM / 32 = 64 entries at PFM 2048 (one 32-thread block wrote only 0..31: rows 1024-2047 of a chunk
    // ran the indexer / attention at positions 0..1023 of the chunk; review H2)
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = *pos + i * DECM;  // ([scale-m64] DECM-row sub-chunks)
}
