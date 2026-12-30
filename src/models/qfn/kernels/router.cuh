// Flash-Next / Qwen4 kernels: MoE router and job lists. Lines 5588-6428 of flash_kernels.cuh before the R4 split.
// Holds: k_route, k_route2, k_route3, k_topk_rows, k_jobs, k_jobs_p, k_route_f.
// A piece of kernels.cuh, included there inside namespace flash after kernels/prefill_gemm.cuh; not a standalone header.
// ------------------------------------------------------------------ MoE
// Router: softmax over 512, top-10 (value desc, index asc), renormalized (norm_topk_prob); shared gate sigmoid.
// Jobs = local 128-wide intermediate groups of every expert hit by any row (+ the shared expert's local groups),
// in (expert, group) order; jw[job][t] = routing weight of row t (0 if not routed). One block of 512 threads.
// (not launched; no cold groups and no [q35-nf4] INT8 shared-expert records: re-enabling it needs engine.h grp_job)
__global__ void k_route(const float* __restrict__ lg, int m, const int* __restrict__ gmap, const char* __restrict__ groups,
                        MoeJob* __restrict__ jobs, float* __restrict__ jw, int* __restrict__ njobs) { QE_IDLE_PROBE_SITE;
    __shared__ float red[32];
    __shared__ float wsel[DECM][TOPK];
    __shared__ int isel[DECM][TOPK];
    __shared__ float bv[16];
    __shared__ int bi[16];
    __shared__ int cnt[NE + 1];
    const int e = threadIdx.x;
    bool hit = false;
    for (int t = 0; t < m; t++) {
        const float x = lg[t * RROWS + e];
        const float mx = block_max<512>(x, red);
        const float ex = __expf(x - mx);
        const float den = block_sum<512>(ex, red);
        const float pr = ex / den;
        bool taken = false;
        float tot = 0.f;
        for (int k = 0; k < TOPK; k++) {
            float v = taken ? -1.f : pr;
            int idx = e;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
                const int i2 = __shfl_xor_sync(0xffffffffu, idx, o);
                if (v2 > v || (v2 == v && i2 < idx)) { v = v2; idx = i2; }
            }
            __syncthreads();
            if ((e & 31) == 0) { bv[e >> 5] = v; bi[e >> 5] = idx; }
            __syncthreads();
            if (e == 0) {
                float V = bv[0]; int I = bi[0];
                for (int w = 1; w < 16; w++) if (bv[w] > V || (bv[w] == V && bi[w] < I)) { V = bv[w]; I = bi[w]; }
                wsel[t][k] = V; isel[t][k] = I;
            }
            __syncthreads();
            if (isel[t][k] == e) taken = true;
            tot += wsel[t][k];
        }
        hit |= taken;
        __syncthreads();
        if (e < TOPK) wsel[t][e] /= tot;
        __syncthreads();
    }
    // local groups per expert (gmap[e * 5 + g] = local index or -1); expert NE = shared (always)
    auto ngr = [&](int ex) { int c = 0; for (int g = 0; g < 5; g++) c += gmap[ex * 5 + g] >= 0; return c; };
    cnt[e] = hit ? ngr(e) : 0;
    if (e == 0) cnt[NE] = ngr(NE);
    __syncthreads();
    // exclusive prefix over 513 entries (thread e owns e; thread 0 also NE): simple serial-chunk scan
    __shared__ int pre[NE + 1];
    if (e == 0) {
        int a = 0;
        for (int i = 0; i <= NE; i++) { pre[i] = a; a += cnt[i]; }
        *njobs = a;
    }
    __syncthreads();
    auto emit = [&](int ex, bool shared) {
        int j = pre[ex];
        for (int g = 0; g < 5; g++) {
            const int li = gmap[ex * 5 + g];
            if (li < 0) continue;
            const char* b = groups + (size_t)li * GRP_BYTES;
            MoeJob jb;
            jb.gq = reinterpret_cast<const uint4*>(b);
            jb.gs = reinterpret_cast<const __half*>(b + GG_Q);
            jb.dq = reinterpret_cast<const uint4*>(b + GG_Q + GG_S);
            jb.ds = reinterpret_cast<const __half*>(b + GG_Q + GG_S + GD_Q);
            jobs[j] = jb;
            for (int t = 0; t < m; t++) {
                float w = 0.f;
                if (shared) w = sigm(lg[t * RROWS + NE]);
                else for (int k = 0; k < TOPK; k++) if (isel[t][k] == ex) w = wsel[t][k];
                jw[j * MAXM + t] = w;
            }
            j++;
        }
    };
    if (cnt[e]) emit(e, false);
    if (e == 0) emit(NE, true);
}
// Faster router: top-10 on the logits (softmax is monotonic; with norm_topk_prob the full denominator cancels:
// w_i = exp(l_i - l_max) / sum_sel exp(l_j - l_max)). Per warp a local top-10 by warp argmax, warp 0 merges the
// 16 x 10 candidates. Ties: value desc, index asc. Jobs as k_route. 512 threads.
__device__ __forceinline__ void warp_argmax(float& v, int& i) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
        const int i2 = __shfl_xor_sync(0xffffffffu, i, o);
        if (v2 > v || (v2 == v && i2 < i)) { v = v2; i = i2; }
    }
}
// lg: nsplit K-slices of the router logits [nsplit][MAXM][528] (summed here)
#ifdef ROUTE_PROF
__device__ long long g_rprof[16];
#define RP(k) do { __syncthreads(); if (threadIdx.x == 0) g_rprof[k] = clock64(); } while (0)
#else
#define RP(k) __syncthreads()  // the phase barriers are needed either way
#endif
__global__ void __launch_bounds__(NE) k_route2(const float* __restrict__ lg, int m, const int* __restrict__ gmap,
                                                const char* __restrict__ groups, MoeJob* __restrict__ jobs,
                                                float* __restrict__ jw, int* __restrict__ njobs, int nsplit,
                                                int* __restrict__ stats = nullptr, ColdTab ct = nullptr,
                                                int ndev = 1 << 30, unsigned* __restrict__ coldcnt = nullptr) { QE_IDLE_PROBE_SITE;
    __shared__ float cv[NWE][TOPK];
    __shared__ int ci[NWE][TOPK];
    __shared__ float wsel[DECM][TOPK];
    __shared__ int isel[DECM][TOPK];
    __shared__ int hitm[NE];
    __shared__ int wtot[NWE];
    const int e = threadIdx.x, warp = e >> 5, lane = e & 31;
    int gm[NGRP];
#pragma unroll
    for (int g = 0; g < NGRP; g++) gm[g] = gmap[e * NGRP + g];
    float xs[DECM];
#pragma unroll
    for (int t = 0; t < DECM; t++) {
        xs[t] = 0.f;
        if (t < m)
            for (int sp = 0; sp < nsplit; sp++) xs[t] += lg[((size_t)sp * MAXM + t) * RROWS + e];
    }
    __shared__ float shw[DECM];
    __shared__ int shg[NGRP];
    if (e < m) {  // shared expert gate of row e
        float x = 0.f;
        for (int sp = 0; sp < nsplit; sp++) x += lg[((size_t)sp * MAXM + e) * RROWS + NE];
        shw[e] = sigm(x);
    }
    if (e >= 32 && e < 32 + NGRP) shg[e - 32] = gmap[NE * NGRP + e - 32];
    hitm[e] = 0;
    RP(0);
    for (int t = 0; t < m; t++) {
        float x = 0.f;
#pragma unroll
        for (int tt = 0; tt < DECM; tt++) if (tt == t) x = xs[tt];
        // per warp: top-10 by redux.sync max on order-preserving keys; ties -> lowest lane (= lowest index)
        unsigned key = fkey(x);
        for (int k = 0; k < TOPK; k++) {
            const unsigned M = __reduce_max_sync(0xffffffffu, key);
            const unsigned b = __ballot_sync(0xffffffffu, key == M);
            const int l = __ffs(b) - 1;
            if (lane == l) key = 0u;
            if (lane == 0) { cv[warp][k] = __uint_as_float(M); ci[warp][k] = warp * 32 + l; }
        }
        RP(1);
        if (warp == 0) {  // merge 16 x 10 candidates (keys), ties by expert index
            unsigned lk[RL2];
            int li[RL2];
#pragma unroll
            for (int j = 0; j < RL2; j++) { const int c = lane * RL2 + j; lk[j] = __float_as_uint(cv[c / TOPK][c % TOPK]); li[j] = ci[c / TOPK][c % TOPK]; }
            float mx = 0.f, tot = 0.f;
            for (int k = 0; k < TOPK; k++) {
                unsigned bk = 0u;
                int bi = 0x7fffffff;
#pragma unroll
                for (int j = 0; j < RL2; j++)
                    if (lk[j] > bk || (lk[j] == bk && li[j] < bi)) { bk = lk[j]; bi = li[j]; }
                const unsigned M = __reduce_max_sync(0xffffffffu, bk);
                const int I = (int)__reduce_min_sync(0xffffffffu, bk == M ? (unsigned)bi : 0xffffffffu);
#pragma unroll
                for (int j = 0; j < RL2; j++) if (lk[j] == M && li[j] == I) lk[j] = 0u;
                const float v = kfloat(M);
                if (k == 0) mx = v;
                const float w = __expf(v - mx);
                tot += w;
                if (lane == 0) { wsel[t][k] = w; isel[t][k] = I; }
            }
            __syncwarp();
            if (lane < TOPK) {
                wsel[t][lane] /= tot;
                hitm[isel[t][lane]] = 1;
                if (stats) atomicAdd(stats + isel[t][lane], 1);
            }
        }
        __syncthreads();
    }
    RP(2);
    // jobs: count local groups of hit experts, block exclusive scan, emit
    int c = 0;
    if (hitm[e])
#pragma unroll
        for (int g = 0; g < NGRP; g++) c += gm[g] >= 0;
    int inc = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += n;
    }
    if (lane == 31) wtot[warp] = inc;
    __syncthreads();
    int base = 0;
    for (int w = 0; w < warp; w++) base += wtot[w];
    int total = 0;
    for (int w = 0; w < NWE; w++) total += wtot[w];
    auto emit = [&](int ex, int j, bool shared) {
        for (int g = 0; g < NGRP; g++) {
            const int li = shared ? shg[g] : gm[g];
            if (li < 0) continue;
            MoeJob jb = grp_job(groups, li, ndev, ct, coldcnt, gmap, shared ? g : -1);
            jobs[j] = jb;
            for (int t = 0; t < m; t++) {
                float w = 0.f;
                if (shared) w = shw[t];
                else for (int k = 0; k < TOPK; k++) if (isel[t][k] == ex) w = wsel[t][k];
                jw[j * MAXM + t] = w;
            }
            j++;
        }
    };
    RP(3);
    if (c) emit(e, base + inc - c, false);
    RP(4);
    if (e == 0) {
        int ns = 0;
        for (int g = 0; g < NGRP; g++) ns += shg[g] >= 0;
        // (KEEP: the shared expert's groups go last; k_moe_dn WF 1 / 5 finds its INT8 records as the list tail; FLASH_JOBCHK checks it)
        emit(NE, total, true);
        *njobs = total + ns;
    }
}
// (k_route3: not launched; like k_route it builds jobs without engine.h grp_job: no cold groups, no INT8 shared records)
// Router v3: one block per row computes the row's top-10 (per-warp redux.sync top-10, then the 160 candidates are
// ranked in parallel: rank = #candidates with a larger key or an equal key and a lower index); the last block to
// finish builds the jobs of all rows (as k_route2). sel: global scratch [DECM][TOPK] (idx, weight), cnt: arrival.
__global__ void __launch_bounds__(512) k_route3(const float* __restrict__ lg, int m, const int* __restrict__ gmap,
                                                const char* __restrict__ groups, MoeJob* __restrict__ jobs,
                                                float* __restrict__ jw, int* __restrict__ njobs, int nsplit,
                                                int* __restrict__ gsel, float* __restrict__ gw, unsigned* __restrict__ cnt) { QE_IDLE_PROBE_SITE;
    __shared__ unsigned ck[16 * TOPK];
    __shared__ int ci2[16 * TOPK];
    __shared__ float wv[TOPK];
    __shared__ int wi[TOPK];
    __shared__ unsigned s_last;
    const int e = threadIdx.x, warp = e >> 5, lane = e & 31, t = blockIdx.x;
    float x = 0.f;
    for (int sp = 0; sp < nsplit; sp++) x += lg[((size_t)sp * MAXM + t) * RROWS + e];
    unsigned key = fkey(x);
    for (int k = 0; k < TOPK; k++) {
        const unsigned M = __reduce_max_sync(0xffffffffu, key);
        const unsigned b = __ballot_sync(0xffffffffu, key == M);
        const int l = __ffs(b) - 1;
        if (lane == l) key = 0u;
        if (lane == 0) { ck[warp * TOPK + k] = M; ci2[warp * TOPK + k] = warp * 32 + l; }
    }
    __syncthreads();
    if (e < 16 * TOPK) {
        const unsigned mk = ck[e];
        const int mi = ci2[e];
        int rank = 0;
        for (int j = 0; j < 16 * TOPK; j++) {
            const unsigned kj = ck[j];
            rank += kj > mk || (kj == mk && ci2[j] < mi);
        }
        if (rank < TOPK) { wv[rank] = kfloat(mk); wi[rank] = mi; }
    }
    __syncthreads();
    if (e < 32) {
        const float v = e < TOPK ? __expf(wv[e] - wv[0]) : 0.f;
        float tot = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
        if (e < TOPK) { gsel[t * TOPK + e] = wi[e]; gw[t * TOPK + e] = v / tot; }
    }
    // last row block builds the jobs
    __syncthreads();
    if (e == 0) {
        __threadfence();
        s_last = atomicAdd(cnt, 1u) == (unsigned)m - 1;
    }
    __syncthreads();
    if (!s_last) return;
    __shared__ int isel[DECM][TOPK];
    __shared__ float wsel[DECM][TOPK];
    __shared__ int hitm[NE];
    __shared__ float shw[DECM];
    __shared__ int shg[NGRP];
    __shared__ int wtot[16];
    hitm[e] = 0;
    if (e < m) {
        float xx = 0.f;
        for (int sp = 0; sp < nsplit; sp++) xx += lg[((size_t)sp * MAXM + e) * RROWS + NE];
        shw[e] = sigm(xx);
    }
    if (e >= 32 && e < 32 + NGRP) shg[e - 32] = gmap[NE * NGRP + e - 32];
    int gm[NGRP];
#pragma unroll
    for (int g = 0; g < NGRP; g++) gm[g] = gmap[e * NGRP + g];
    __syncthreads();
    if (e < m * TOPK) {
        const int tt = e / TOPK, k = e % TOPK;
        const int id = __ldcg(gsel + tt * TOPK + k);
        isel[tt][k] = id;
        wsel[tt][k] = __ldcg(gw + tt * TOPK + k);
        hitm[id] = 1;
    }
    __syncthreads();
    int c = 0;
    if (hitm[e])
#pragma unroll
        for (int g = 0; g < NGRP; g++) c += gm[g] >= 0;
    int inc = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += n;
    }
    if (lane == 31) wtot[warp] = inc;
    __syncthreads();
    int base = 0, total = 0;
    for (int w = 0; w < 16; w++) { if (w < warp) base += wtot[w]; total += wtot[w]; }
    auto emit = [&](int ex, int j, bool shared) {
        for (int g = 0; g < NGRP; g++) {
            const int li = shared ? shg[g] : gm[g];
            if (li < 0) continue;
            const char* b = groups + (size_t)li * GRP_BYTES;
            MoeJob jb;
            jb.gq = reinterpret_cast<const uint4*>(b);
            jb.gs = reinterpret_cast<const __half*>(b + GG_Q);
            jb.dq = reinterpret_cast<const uint4*>(b + GG_Q + GG_S);
            jb.ds = reinterpret_cast<const __half*>(b + GG_Q + GG_S + GD_Q);
            jobs[j] = jb;
            for (int tt = 0; tt < m; tt++) {
                float w = 0.f;
                if (shared) w = shw[tt];
                else for (int k = 0; k < TOPK; k++) if (isel[tt][k] == ex) w = wsel[tt][k];
                jw[j * MAXM + tt] = w;
            }
            j++;
        }
    };
    if (c) emit(e, base + inc - c, false);
    if (e == 0) {
        int ns = 0;
        for (int g = 0; g < NGRP; g++) ns += shg[g] >= 0;
        emit(NE, total, true);
        *njobs = total + ns;
        *cnt = 0u;
    }
}
// Router v4: (a) k_topk_rows: one block per row, top-10 by per-warp redux.sync + parallel ranking of the 160
// candidates (ties by index), renormalized weights -> gsel/gw [MAXM][10] and the shared gate -> gsh[MAXM];
// (b) k_jobs: one block builds the jobs of all rows (hit experts' local groups in (expert, group) order + shared).
__global__ void __launch_bounds__(NE) k_topk_rows(const float* __restrict__ lg, int nsplit, int* __restrict__ gsel,
                                                   float* __restrict__ gw, float* __restrict__ gsh, int* __restrict__ stats,
                                                   int split_rows = MAXM) { QE_IDLE_PROBE_SITE;
    __shared__ unsigned ck[NWE * TOPK];
    __shared__ int ci2[NWE * TOPK];
    __shared__ float wv[TOPK];
    __shared__ int wi[TOPK];
    const int e = threadIdx.x, warp = e >> 5, lane = e & 31, t = blockIdx.x;
    float x = 0.f;
    for (int sp = 0; sp < nsplit; sp++) x += lg[((size_t)sp * split_rows + t) * RROWS + e];
    if (e == 0) {
        float xs = 0.f;
        for (int sp = 0; sp < nsplit; sp++) xs += lg[((size_t)sp * split_rows + t) * RROWS + NE];
        gsh[t] = sigm(xs);
    }
    // 10 rounds of a block-wide argmax: per warp redux.sync max + lowest lane, the 16 warp winners (double-buffered
    // smem) compared by every thread (ties: lower index) - one barrier per round
    unsigned key = fkey(x);
    for (int k = 0; k < TOPK; k++) {
        const unsigned M = __reduce_max_sync(0xffffffffu, key);
        const int l = __ffs(__ballot_sync(0xffffffffu, key == M)) - 1;
        if (lane == 0) { ck[(k & 1) * NWE + warp] = M; ci2[(k & 1) * NWE + warp] = warp * 32 + l; }
        __syncthreads();
        unsigned bk = ck[(k & 1) * NWE];
        int bi = ci2[(k & 1) * NWE];
#pragma unroll
        for (int w2 = 1; w2 < NWE; w2++) {
            const unsigned k2 = ck[(k & 1) * NWE + w2];
            if (k2 > bk) { bk = k2; bi = ci2[(k & 1) * NWE + w2]; }  // same key: the lower warp (lower index) wins
        }
        if (bi == e) key = 0u;
        if (e == 0) { wv[k] = kfloat(bk); wi[k] = bi; }
    }
    __syncthreads();
    if (e < 32) {
        const float v = e < TOPK ? __expf(wv[e] - wv[0]) : 0.f;
        float tot = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
        if (e < TOPK) {
            gsel[t * TOPK + e] = wi[e];
            gw[t * TOPK + e] = v / tot;
            if (stats) atomicAdd(stats + wi[e], 1);
        }
    }
}
__device__ unsigned long long g_jobstat[MAXM + 1][2];  // debug FLASH_JOBSTAT: per row count {jobs, calls} of k_jobs
__global__ void __launch_bounds__(NE) k_jobs(int m, const int* __restrict__ gmap, const char* __restrict__ groups,
                                              ColdTab ct, int ndev, const int* __restrict__ gsel,
                                              const float* __restrict__ gw, const float* __restrict__ gsh,
                                              MoeJob* __restrict__ jobs, float* __restrict__ jw, int* __restrict__ njobs,
                                              unsigned* __restrict__ coldcnt, int* __restrict__ jrow = nullptr) { QE_IDLE_PROBE_SITE;
    __shared__ int isel[DECM][TOPK];
    __shared__ float wsel[DECM][TOPK];
    __shared__ int hitm[NE];
    __shared__ float shw[DECM];
    __shared__ int shg[NGRP];
    __shared__ int wtot[NWE];
    constexpr int KSL = DECM + 4;  // padded: thread e reads row e (9-word stride, conflict-free)
    __shared__ __align__(4) signed char ksel[NE][KSL];  // ksel[expert][row] = its top-k slot or -1
    const int e = threadIdx.x, warp = e >> 5, lane = e & 31;
    int gm[NGRP];
#pragma unroll
    for (int g = 0; g < NGRP; g++) gm[g] = gmap[e * NGRP + g];
    hitm[e] = 0;
    for (int i = 0; i < KSL / 4; i++) reinterpret_cast<int*>(ksel[e])[i] = -1;
    if (e < m) shw[e] = gsh[e];
    if (e >= 32 && e < 32 + NGRP) shg[e - 32] = gmap[NE * NGRP + e - 32];
    __syncthreads();
    if (e < m * TOPK) {
        const int tt = e / TOPK, k = e % TOPK;
        const int id = gsel[tt * TOPK + k];
        isel[tt][k] = id;
        wsel[tt][k] = gw[tt * TOPK + k];
        hitm[id] = 1;
        ksel[id][tt] = (signed char)k;
    }
    __syncthreads();
    int c = 0;
    if (hitm[e])
#pragma unroll
        for (int g = 0; g < NGRP; g++) c += gm[g] >= 0;
    int inc = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += n;
    }
    if (lane == 31) wtot[warp] = inc;
    __syncthreads();
    int base = 0, total = 0;
    for (int w = 0; w < NWE; w++) { if (w < warp) base += wtot[w]; total += wtot[w]; }
    auto emit = [&](int ex, int j, bool shared) {
        for (int g = 0; g < NGRP; g++) {
            const int li = shared ? shg[g] : gm[g];
            if (li < 0) continue;
            MoeJob jb = grp_job(groups, li, ndev, ct, coldcnt, gmap, shared ? g : -1);
            jobs[j] = jb;
            int nr = 0;  // grouped MoE (jrow): the rows that picked the expert, in row order, weights compacted
            for (int tt = 0; tt < m; tt++) {
                float w = 0.f;
                bool hit = shared;
                if (shared) w = shw[tt];
                else {
                    const int k = ksel[ex][tt];
                    if (k >= 0) { w = wsel[tt][k]; hit = true; }
                }
                if (!jrow) jw[j * MAXM + tt] = w;
                else if (hit) { jrow[j * (MAXM + 1) + 1 + nr] = tt; jw[j * MAXM + nr] = w; nr++; }
            }
            if (jrow) jrow[j * (MAXM + 1)] = nr;
            j++;
        }
    };
    if (!jrow) {  // dense row weights per job (m <= 8 path): one thread per expert
    if (c) emit(e, base + inc - c, false);
        if (e == 0) {
            int ns = 0;
            for (int g = 0; g < NGRP; g++) ns += shg[g] >= 0;
            // (KEEP: the shared expert's groups go last; k_moe_dn WF 1 / 5 finds its INT8 records as the list tail; FLASH_JOBCHK checks it)
            emit(NE, total, true);
            *njobs = total + ns;
            atomicAdd(&g_jobstat[m][0], (unsigned long long)(total + ns));
            atomicAdd(&g_jobstat[m][1], 1ull);
        }
        return;
    }
    static_assert(DECM <= 32, "k_jobs: the row lists use one warp lane per row");
    // grouped rows: the job records per expert (thread e), then the compacted row lists by one warp per expert
    // (ballot over the m <= 32 rows keeps the row order; the same lists and weights as emit())
    __shared__ int jst[NE + 1], jct[NE + 1], hl[NE + 1], nhit;
    if (e == 0) nhit = 0;
    __syncthreads();
    auto rec = [&](int j, int li, int shg_g = -1) {
        jobs[j] = grp_job(groups, li, ndev, ct, coldcnt, gmap, shg_g);
    };
    if (c) {
        int j = base + inc - c;
        jst[e] = j; jct[e] = c;
#pragma unroll
        for (int g = 0; g < NGRP; g++) if (gm[g] >= 0) rec(j++, gm[g]);
        hl[atomicAdd(&nhit, 1)] = e;  // (order of the list does not matter: each expert writes its own jobs)
    }
    if (e == 0) {
        int ns = 0, j = total;
        // (KEEP: the shared expert's groups go last; k_moe_dn WF 1 / 5 finds its INT8 records as the list tail; FLASH_JOBCHK checks it)
        for (int g = 0; g < NGRP; g++) if (shg[g] >= 0) { rec(j++, shg[g], g); ns++; }
        jst[NE] = total; jct[NE] = ns;
        if (ns) hl[atomicAdd(&nhit, 1)] = NE;
        *njobs = total + ns;
        atomicAdd(&g_jobstat[m][0], (unsigned long long)(total + ns));
        atomicAdd(&g_jobstat[m][1], 1ull);
    }
    __syncthreads();
    for (int h = warp; h < nhit; h += NWE) {
        const int ex = hl[h];
        const bool shared = ex == NE;
        const int tt = lane;
        float w = 0.f;
        bool hit = false;
        if (tt < m) {
            if (shared) { w = shw[tt]; hit = true; }
            else { const int k = ksel[ex][tt]; if (k >= 0) { w = wsel[tt][k]; hit = true; } }
        }
        const unsigned msk = __ballot_sync(0xffffffffu, hit);
        const int nr = __popc(msk), pos = __popc(msk & ((1u << lane) - 1u));
        for (int q = 0; q < jct[ex]; q++) {
            const int j = jst[ex] + q;
            if (hit) { jrow[j * (MAXM + 1) + 1 + pos] = tt; jw[j * MAXM + pos] = w; }
            if (lane == 0) jrow[j * (MAXM + 1)] = nr;
        }
    }
}

// [qfn-bdec4-jobs] k_jobs (grouped rows) on gridDim.x blocks: every block derives the same hit set and job offsets
// (one thread per expert, the same scan), then writes the job records and row lists of its slice of the experts only
// (block b: experts [b * NE / nb, (b + 1) * NE / nb); the shared expert: the last block). Outputs identical to k_jobs
// with jrow (bit-identical job list, rows and weights).
__global__ void __launch_bounds__(NE) k_jobs_p(int m, const int* __restrict__ gmap, const char* __restrict__ groups,
                                                ColdTab ct, int ndev, const int* __restrict__ gsel,
                                                const float* __restrict__ gw, const float* __restrict__ gsh,
                                                MoeJob* __restrict__ jobs, float* __restrict__ jw, int* __restrict__ njobs,
                                                unsigned* __restrict__ coldcnt, int* __restrict__ jrow) { QE_IDLE_PROBE_SITE;
    __shared__ float wsel[DECM][TOPK];
    __shared__ int hitm[NE];
    __shared__ float shw[DECM];
    __shared__ int shg[NGRP];
    __shared__ int wtot[NWE];
    constexpr int KSL = DECM + 4;
    __shared__ __align__(4) signed char ksel[NE][KSL];
    __shared__ int jst[NE + 1], jct[NE + 1], hl[NE + 1], nhit;
    const int e = threadIdx.x, warp = e >> 5, lane = e & 31, nb = gridDim.x, b = blockIdx.x;
    const int e0 = b * NE / nb, e1 = (b + 1) * NE / nb;
    int gm[NGRP];
#pragma unroll
    for (int g = 0; g < NGRP; g++) gm[g] = gmap[e * NGRP + g];
    hitm[e] = 0;
    for (int i = 0; i < KSL / 4; i++) reinterpret_cast<int*>(ksel[e])[i] = -1;
    if (e < m) shw[e] = gsh[e];
    if (e >= 32 && e < 32 + NGRP) shg[e - 32] = gmap[NE * NGRP + e - 32];
    if (e == 0) nhit = 0;
    __syncthreads();
    if (e < m * TOPK) {
        const int tt = e / TOPK, k = e % TOPK;
        const int id = gsel[tt * TOPK + k];
        wsel[tt][k] = gw[tt * TOPK + k];
        hitm[id] = 1;
        ksel[id][tt] = (signed char)k;
    }
    __syncthreads();
    int c = 0;
    if (hitm[e])
#pragma unroll
        for (int g = 0; g < NGRP; g++) c += gm[g] >= 0;
    int inc = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += n;
    }
    if (lane == 31) wtot[warp] = inc;
    __syncthreads();
    int base = 0, total = 0;
    for (int w = 0; w < NWE; w++) { if (w < warp) base += wtot[w]; total += wtot[w]; }
    auto rec = [&](int j, int li, int shg_g = -1) {
        jobs[j] = grp_job(groups, li, ndev, ct, coldcnt, gmap, shg_g);
    };
    if (c && e >= e0 && e < e1) {
        int j = base + inc - c;
        jst[e] = j; jct[e] = c;
#pragma unroll
        for (int g = 0; g < NGRP; g++) if (gm[g] >= 0) rec(j++, gm[g]);
        hl[atomicAdd(&nhit, 1)] = e;
    }
    if (e == 0 && b == nb - 1) {
        int ns = 0, j = total;
        // (KEEP: the shared expert's groups go last; k_moe_dn WF 1 / 5 finds its INT8 records as the list tail; FLASH_JOBCHK checks it)
        for (int g = 0; g < NGRP; g++) if (shg[g] >= 0) { rec(j++, shg[g], g); ns++; }
        jst[NE] = total; jct[NE] = ns;
        if (ns) hl[atomicAdd(&nhit, 1)] = NE;
        *njobs = total + ns;
        atomicAdd(&g_jobstat[m][0], (unsigned long long)(total + ns));
        atomicAdd(&g_jobstat[m][1], 1ull);
    }
    __syncthreads();
    for (int h = warp; h < nhit; h += NWE) {
        const int ex = hl[h];
        const bool shared = ex == NE;
        const int tt = lane;
        float w = 0.f;
        bool hit = false;
        if (tt < m) {
            if (shared) { w = shw[tt]; hit = true; }
            else { const int k = ksel[ex][tt]; if (k >= 0) { w = wsel[tt][k]; hit = true; } }
        }
        const unsigned msk = __ballot_sync(0xffffffffu, hit);
        const int nr = __popc(msk), pos = __popc(msk & ((1u << lane) - 1u));
        for (int q = 0; q < jct[ex]; q++) {
            const int j = jst[ex] + q;
            if (hit) { jrow[j * (MAXM + 1) + 1 + pos] = tt; jw[j * MAXM + pos] = w; }
            if (lane == 0) jrow[j * (MAXM + 1)] = nr;
        }
    }
}

// Router v5 (decode, m <= 8, INT8 router): router GEMV + top-10 + job list in one kernel (was 3 launches:
// gemv_w8 8.0 + k_topk_rows 5.5 + k_jobs 4.8 us per layer at m = 4). GEMV: grid (9 tile quads, 5 K splits) x 16
// warps, warp = (16-row tile, 128-k group); the 4 groups of a split are summed by one warp in gemv_w8_kernel's
// order (its 5 warps x 4 groups, acc += c * sg, then warps 1..4 added in order): logits bit-identical to gemv_w8.
// The last block to finish adds the 5 splits, takes the top-10 of each row with one warp per row (lowest index on
// ties, as k_topk_rows) and builds the jobs (k_jobs).
constexpr int RF_TILES = RROWS / 16, RF_SPLIT = H / 128 / 4;  // QFN 33 / 5, Qwen4-35B 17 / 4
static_assert(RROWS % 16 == 0 && (H / 128) % 4 == 0 && NE <= 512, "k_route_f: tiles / K splits / one thread per expert");
template<bool Merged = false, bool Packed = false>
__global__ void __launch_bounds__(512) k_route_f(const uint4* __restrict__ q, const bf16* __restrict__ s,
                                                 const bf16* __restrict__ x, int m, float* __restrict__ part,
                                                 unsigned* __restrict__ cnt, float* __restrict__ lg,
                                                 int* __restrict__ gsel, float* __restrict__ gw, float* __restrict__ gsh,
                                                 int* __restrict__ stats, const int* __restrict__ gmap,
                                                 const char* __restrict__ groups, ColdTab ct, int ndev,
                                                 MoeJob* __restrict__ jobs, float* __restrict__ jw,
                                                 int* __restrict__ njobs, unsigned* __restrict__ coldcnt,
                                                 const uint4* __restrict__ packed) { QE_IDLE_PROBE_SITE;
    static_assert(!Merged || (H == 2048 && NE == 256 && TOPK == 8 && NGRP == 4));
    static_assert(!Packed || Merged);
    if constexpr (Merged) m = 1;
    constexpr int K = H, groupsK = K >> 7;
    __shared__ float cs[16][32][4];
    __shared__ float sgs[16][32][2];
    __shared__ unsigned s_last;
    const int e = threadIdx.x, warp = e >> 5, lane = e & 31;
    const int g = lane >> 2, t = lane & 3;
    {
        const int tile = Merged ? blockIdx.x : blockIdx.x * 4 + (warp >> 2);
        const int gi = Merged ? warp : blockIdx.y * 4 + (warp & 3);
        if (tile < RF_TILES) {
            const uint4* qp = q + (size_t)tile * (K >> 5) * 32 + lane;
            const bf16* sp = s + (size_t)tile * groupsK * 16;
            const bool act = g < m;
            const bf16* xr = x + (size_t)(act ? g : 0) * H + 2 * t;
            uint4 w[4];
#pragma unroll
            for (int i = 0; i < 4; i++) w[i] = __ldg(qp + (size_t)(gi * 4 + i) * 32);
            uint4 pb[4];
            if constexpr (Packed) {
#pragma unroll
                for (int i = 0; i < 4; i++) pb[i] = __ldg(packed + (gi * 4 + i) * 32 + t);
            }
            float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const uint32_t ws[4] = {w[i].x, w[i].y, w[i].z, w[i].w};
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int k0 = gi * 128 + (i * 2 + h) * 16;
                    uint32_t a[4];
                    a_from_w8(ws[h * 2], ws[h * 2 + 1], a);
                    // [q35-rfx] x loaded unconditionally (xr is clamped to row 0), the value selected after: the loads
                    // no longer sit behind a branch per k-step (same values)
                    if constexpr (Packed) {
                        const uint4 b = pb[i];
                        mma16(c, a, h ? b.z : b.x, h ? b.w : b.y);
                    } else {
                        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xr + k0));
                        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xr + k0 + 8));
                        const uint32_t b0 = act ? f2h2(f0.x, f0.y) : 0u, b1 = act ? f2h2(f1.x, f1.y) : 0u;
                        mma16(c, a, b0, b1);
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < 4; i++) cs[warp][lane][i] = c[i];
            sgs[warp][lane][0] = __bfloat162float(sp[gi * 16 + g]);
            sgs[warp][lane][1] = __bfloat162float(sp[gi * 16 + g + 8]);
        }
        __syncthreads();
        if (tile < RF_TILES && (warp & 3) == 0) {
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float sg = sgs[warp + j][lane][0], sg8 = sgs[warp + j][lane][1];
                acc[0] += cs[warp + j][lane][0] * sg;
                acc[1] += cs[warp + j][lane][1] * sg;
                acc[2] += cs[warp + j][lane][2] * sg8;
                acc[3] += cs[warp + j][lane][3] * sg8;
            }
            if constexpr (Merged) {
#pragma unroll
                for (int i = 0; i < 4; ++i) cs[warp][lane][i] = acc[i];
            } else {
                *reinterpret_cast<float4*>(part + (((size_t)blockIdx.y * RF_TILES + tile) * 32 + lane) * 4) =
                    make_float4(acc[0], acc[1], acc[2], acc[3]);
            }
        }
    }
    __syncthreads();
    if constexpr (Merged) {
        if (warp == 0) {
            float4 v = make_float4(cs[0][lane][0], cs[0][lane][1], cs[0][lane][2], cs[0][lane][3]);
#pragma unroll
            for (int sp = 1; sp < RF_SPLIT; ++sp) {
                const float4 a = make_float4(cs[sp * 4][lane][0], cs[sp * 4][lane][1], cs[sp * 4][lane][2], cs[sp * 4][lane][3]);
                v.x += a.x; v.y += a.y; v.z += a.z; v.w += a.w;
            }
            const int row = blockIdx.x * 16 + g, n0 = 2 * t, n1 = n0 + 1;
            if (n0 < m) { lg[(size_t)n0 * RROWS + row] = v.x; lg[(size_t)n0 * RROWS + row + 8] = v.z; }
            if (n1 < m) { lg[(size_t)n1 * RROWS + row] = v.y; lg[(size_t)n1 * RROWS + row + 8] = v.w; }
        }
        __syncthreads();
        if (e == 0) {
            // Each tile publishes its logits. Only the last tile consumes the other tiles' writes.
            const unsigned n = __nv_atomic_fetch_add(cnt, 1u, __NV_ATOMIC_ACQ_REL, __NV_THREAD_SCOPE_DEVICE);
            s_last = n == gridDim.x - 1;
        }
    } else if (e == 0) {
        __threadfence();
        s_last = atomicAdd(cnt, 1u) == gridDim.x * gridDim.y - 1;
    }
    __syncthreads();
    if (!s_last) return;
    // ---- last block: logits, top-10 per row, jobs
    __shared__ float lgs[8][RROWS];
    __shared__ float wsel[8][TOPK];
    __shared__ int hitm[NE];
    __shared__ float shw[8];
    __shared__ int shg[NGRP];
    __shared__ int wtot[16];
    __shared__ __align__(8) signed char ksel[NE][8];
    constexpr bool RF_ALL = NE == 512;  // [qwen4-35b] one thread per expert (QFN); fewer experts: threads e >= NE hold none
    const bool eh = RF_ALL || e < NE;
    int gm[NGRP];
#pragma unroll
    for (int gg = 0; gg < NGRP; gg++) gm[gg] = eh ? gmap[e * NGRP + gg] : -1;
    if (eh) {
        hitm[e] = 0;
        *reinterpret_cast<unsigned long long*>(ksel[e]) = ~0ull;
    }
    if (e >= 32 && e < 32 + NGRP) shg[e - 32] = gmap[NE * NGRP + e - 32];
    if constexpr (Merged) {
        for (int row = 0; row < m; ++row)
            for (int col = e; col < RROWS; col += 512)
                lgs[row][col] = __ldcg(lg + (size_t)row * RROWS + col);
    } else {
        constexpr int RF_IT = (RF_TILES * 32 + 511) / 512;
        float4 pv[RF_IT][RF_SPLIT];  // all partial loads in flight at once
    #pragma unroll
        for (int u = 0; u < RF_IT; u++) {
            const int it = e + u * 512;
            if (it < RF_TILES * 32)
    #pragma unroll
                for (int ks = 0; ks < RF_SPLIT; ks++)
                    pv[u][ks] = __ldcg(reinterpret_cast<const float4*>(part + ((size_t)ks * RF_TILES * 32 + it) * 4));
        }
    #pragma unroll
        for (int u = 0; u < RF_IT; u++) {
            const int it = e + u * 512;
            if (it >= RF_TILES * 32) continue;
            const int tile = it >> 5, ln = it & 31;
            float4 a = pv[u][0];
    #pragma unroll
            for (int ks = 1; ks < RF_SPLIT; ks++) {
                const float4 b = pv[u][ks];
                a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
            }
            const int gg = ln >> 2, tt = ln & 3, n0 = 2 * tt, n1 = 2 * tt + 1, r0 = tile * 16 + gg;
            if (n0 < m) { lgs[n0][r0] = a.x; lgs[n0][r0 + 8] = a.z; lg[(size_t)n0 * RROWS + r0] = a.x; lg[(size_t)n0 * RROWS + r0 + 8] = a.z; }
            if (n1 < m) { lgs[n1][r0] = a.y; lgs[n1][r0 + 8] = a.w; lg[(size_t)n1 * RROWS + r0] = a.y; lg[(size_t)n1 * RROWS + r0 + 8] = a.w; }
        }
    }
    __syncthreads();
    if (warp < m) {  // top-10 of row `warp`: lane holds experts lane + 32 i; 10 rounds of warp max + lowest index
        const int tr = warp;
        unsigned key[NWE];
#pragma unroll
        for (int i = 0; i < NWE; i++) key[i] = fkey(lgs[tr][lane + 32 * i]);
        float myv = 0.f, top = 0.f;
        int myi = 0;
        bool exact = false;
        if constexpr (Packed) {
            // Removing ties together picks eight distinct keys. A tie in that set
            // puts more than eight experts at or above the final threshold.
            unsigned ids0 = 0, ids1 = 0, selected = 0, peak = 0, threshold = 0;
            unsigned orig[NWE];
#pragma unroll
            for (int i = 0; i < NWE; ++i) orig[i] = key[i];
#pragma unroll
            for (int k = 0; k < TOPK; ++k) {
                unsigned u = key[0];
#pragma unroll
                for (int i = 1; i < NWE; ++i) u = max(u, key[i]);
                const unsigned mx = __reduce_max_sync(0xffffffffu, u);
                unsigned ix = 0;
#pragma unroll
                for (int i = 0; i < NWE; ++i) {
                    const bool hit = key[i] == mx;
                    if (hit) ix = lane + 32 * i;
                    if (hit) key[i] = 0u;
                }
                threshold = mx;
                if (!k) peak = mx;
                if (lane == k) selected = mx;
                if (k < 4) ids0 |= ix << (8 * k);
                else ids1 |= ix << (8 * (k - 4));
            }
            const unsigned lo = __reduce_or_sync(0xffffffffu, ids0);
            const unsigned hi = __reduce_or_sync(0xffffffffu, ids1);
            unsigned count = 0;
#pragma unroll
            for (int i = 0; i < NWE; ++i) count += orig[i] >= threshold;
            exact = threshold && __reduce_add_sync(0xffffffffu, count) == TOPK;
            if (exact) {
                myi = ((lane < 4 ? lo : hi) >> (8 * (lane & 3))) & 255;
                myv = kfloat(selected);
                top = kfloat(peak);
            } else {
#pragma unroll
                for (int i = 0; i < NWE; ++i) key[i] = orig[i];
            }
        }
        if (!exact) {
            unsigned lm = key[0];
            int li = 0;
#pragma unroll
            for (int i = 1; i < NWE; i++) if (key[i] > lm) { lm = key[i]; li = i; }
            for (int k = 0; k < TOPK; k++) {
                const unsigned M = __reduce_max_sync(0xffffffffu, lm);
                const unsigned I = __reduce_min_sync(0xffffffffu, lm == M ? (unsigned)(lane + 32 * li) : 0xffffffffu);
                if (k == 0) top = kfloat(M);
                if (lane == k) { myv = kfloat(M); myi = (int)I; }
                if (lane == (int)(I & 31)) {
#pragma unroll
                    for (int i = 0; i < NWE; i++) if (i == li) key[i] = 0u;
                    lm = key[0]; li = 0;
#pragma unroll
                    for (int i = 1; i < NWE; i++) if (key[i] > lm) { lm = key[i]; li = i; }
                }
            }
        }
        const float v = lane < TOPK ? __expf(myv - top) : 0.f;
        float tot = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
        if (lane < TOPK) {
            const float wgt = v / tot;
            gsel[tr * TOPK + lane] = myi;
            gw[tr * TOPK + lane] = wgt;
            wsel[tr][lane] = wgt;
            hitm[myi] = 1;
            ksel[myi][tr] = (signed char)lane;
            if (stats) atomicAdd(stats + myi, 1);
        }
        if (lane == 0) {
            const float sh = sigm(0.f + lgs[tr][NE]);
            gsh[tr] = sh;
            shw[tr] = sh;
        }
    }
    __syncthreads();
    int c = 0;
    if (eh && hitm[e])
#pragma unroll
        for (int gg = 0; gg < NGRP; gg++) c += gm[gg] >= 0;
    int inc = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += n;
    }
    if (lane == 31) wtot[warp] = inc;
    __syncthreads();
    int base = 0, total = 0;
    for (int w2 = 0; w2 < 16; w2++) { if (w2 < warp) base += wtot[w2]; total += wtot[w2]; }
    auto emit = [&](int ex, int j, bool shared) {
        for (int gg = 0; gg < NGRP; gg++) {
            const int li = shared ? shg[gg] : gm[gg];
            if (li < 0) continue;
            MoeJob jb = grp_job(groups, li, ndev, ct, coldcnt, gmap, shared ? gg : -1);
            jobs[j] = jb;
            for (int tt = 0; tt < m; tt++) {
                float w = 0.f;
                if (shared) w = shw[tt];
                else if (ksel[ex][tt] >= 0) w = wsel[tt][ksel[ex][tt]];
                jw[j * MAXM + tt] = w;
            }
            j++;
        }
    };
    if (c) emit(e, base + inc - c, false);
    if (e == 0) {
        int ns = 0;
        for (int gg = 0; gg < NGRP; gg++) ns += shg[gg] >= 0;
        // (KEEP: the shared expert's groups go last; k_moe_dn WF 1 / 5 finds its INT8 records as the list tail; FLASH_JOBCHK checks it)
        emit(NE, total, true);
        *njobs = total + ns;
        *cnt = 0u;
    }
}

