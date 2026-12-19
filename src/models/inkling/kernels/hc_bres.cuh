// Inkling engine: block attention residual (+ folded norms and router) of plain and row steps. Lines 406-1095 of src/inkling/ink.cu before the split.
// Holds: block_topk, block_topk_rank, BresArgs, A_bres, b_bres, k_bres, k_bres256, k_bres256z, k_bresZ, k_bresR, k_bresZ4, k_bresR4, k_topkR and more (each top-level name is in the piece).
// A piece of engine.cu, included there inside namespace ink after step_util.cuh; not a standalone header.


// Block attention residual (and the loop messages): per token, stacked = unweighted-RMSNorm(states[j]) for j < ns,
// out[q] = sum_j softmax_j(query[q] . stacked_j / sqrt(H)) stacked_j. ns <= 5, nq <= 4. 256 threads, 9 elements each.
// Folded extras (all optional):
//   ident: out[0] = s[0] (no attention; used to put the norm / router fold behind a message gate)
//   nw[q]: RMSNorm(weight nw[q]) of out[q] -> outb[q] (bf16); normf: out[q] holds the normed fp32 instead of raw
//   Wr / sc: router logits of the normed out[0]: grid.y = NE / RPB blocks, block y -> experts RPB y .., sigmoid -> sc
//   qls / ols: grid.y = layers; block y uses queries q[k] + y * qls and writes out[k] + y * ols (all loop messages)
__device__ __forceinline__ void block_topk(const float* sc, const float* bias, int t, int slot, int* ids, float* wts,
                                           bool publish, int* e_sh);
__device__ __forceinline__ void block_topk_rank(const float* sc, const float* bias, int* ids, float* wts, int* e_sh);
struct BresArgs {
    const float* s[5];
    const float* q[4];
    float* out[4];
    const bf16* nw[4];
    bf16* outb[4];

    int ns, nq, ident, normf;
    int alg;   // [ink-bres-gram] 1: one transposed reduction of dots + Gram, output norm from the Gram
    const bf16* Wr;
    float* sc;
    int qls;
    size_t ols;
    // router top-8 in the last router block (T = 1): ids / weights for the expert kernels; counter reset in-graph
    int* rids;
    float* rwts;
    const float* rbias;
    int* rcnt;
    // zg > 0 (T = 1, 256-thread form): the message-gate z rows folded in; grid.y = 8 zg, block y -> gate y / 8,
    // z rows 8 (y % 8) + warp; each warp's down-row weights are loaded before the residual math (in flight under it)
    int zg;
    unsigned* chk;       // alg precision check: [0] max rel. error (float bits), [1] min |o|^2 / sum c^2 |x|^2, [2..65] -log2 bins
    float* mno;          // alg, loop messages: squared norms [layer][T][4]
    int rpw;             // [ink-bres-rpw] router experts per warp (0 / 1: one; 2: grid.y = NE / (2 RPB))
    const float* mni;    // alg, zg: squared norms of this layer's messages [T][4] (gate g -> mni[t * 4 + mgi[g]])
    int mgi[3];
    const float* mm[3];
    const bf16* gdn[3];
    float* z;
    float* zx;           // [ink-b-bres2] phase A of row steps (grid T x 1, zg > 0): the normed [h, m] inputs of every gate
                         // -> zx[g][T][2 H] (the values the z dot reads), no z dot here (k_bresZ does it)
    int qone;            // [ink-audit-nq3split] NQ 3, alg: block y forms only output q = y (zg: q = y / 8, written by
                         // block 8 q); the dots / coefficients / fallback choice stay those of all queries (same bits)
};
#ifdef BRES_PROF
__device__ unsigned long long bp_acc[8][8], bp_n[8][8];
#endif
constexpr int BT = 768, EP = H / BT, RPB = 8;   // RPB <= 8: the persistent step runs k_bres with 8 warps   // k_bres: threads, elements per thread, router experts per block
struct A_bres {
    BresArgs a;
};
// ZL: [ink-vp-brzl] z form of row steps with the z row loaded at the dot (not before the residual math) and no router
// path: fewer live registers, so the (T, 24) grid runs 2 blocks / SM (one wave at 4-6 rows); the same loads and products
template <int NQ, int BTT = BT, bool PF = false, bool ZL = false>   // queries (a.nq == NQ; ident uses NQ 1), threads; PF: prefill form (no z / router paths: [ink-pf-bresp])
__device__ __forceinline__ void b_bres(const A_bres& A_, const dim3 bid_, const dim3 gdim_) {
    const auto& a = A_.a;
#ifdef BRES_PROF
    const long long t0_ = clock64();
    const int kind_ = (a.zg ? 4 : 0) + (a.Wr ? 2 : 0) + (a.qls ? 1 : 0);
#define BP(ph) if (threadIdx.x == 0 && gdim_.x == 1 && (bid_.y == 0 || (ph) == 4)) { atomicAdd(&bp_acc[kind_][ph], (unsigned long long)(clock64() - t0_)); if ((ph) == 0 || (ph) == 4) atomicAdd(&bp_n[kind_][ph], 1ull); }
#else
#define BP(ph)
#endif

    __shared__ float red[33 * 25];
    float* xs = xbuf_h();
    const int t = bid_.x, by = bid_.y;
    const size_t qo = a.qls ? (size_t)by * a.qls : 0, oo = a.qls ? by * a.ols : 0;
    const bool writer = PF || (a.Wr == nullptr && a.zg == 0) || (a.qone ? (by & 7) == 0 : by == 0);
    const int qs = a.qone ? (a.zg ? by >> 3 : by) : -1;   // [ink-audit-nq3split] the one output of this block (-1: all)
    uint4 wz[2 * H / 256];   // zg: this warp's z row (2 H bf16), 18 x 16 B per lane
    if constexpr (BTT == 256 && !PF && !ZL) if (a.zg && !a.zx) {   // only the 256-thread form carries the z path (review M1: spills)
        const int lane = threadIdx.x & 31, g = by >> 3, r = (by & 7) * 8 + (threadIdx.x >> 5);
        const bf16* row = a.gdn[g] + (size_t)r * 2 * H;
#pragma unroll
        for (int k = 0; k < 2 * H / 256; k++)
            asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(wz[k].x), "=r"(wz[k].y), "=r"(wz[k].z), "=r"(wz[k].w)
                         : "l"(row + (k * 32 + lane) * 8));
    }
    // router rows loaded first (weights-first: in flight under the residual math); the router dot below is unchanged
    uint4 wr[H / 256];
    const bool wrf = !PF && !ZL && NQ != 4 && (BTT == BT || a.alg) && a.Wr && (threadIdx.x >> 5) < RPB;
    if (wrf) {
        const bf16* row = a.Wr + (size_t)(by * RPB * (a.rpw == 2 ? 2 : 1) + (threadIdx.x >> 5)) * H + (threadIdx.x & 31) * 8;
#pragma unroll
        for (int k = 0; k < H / 256; k++)
            asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(wr[k].x), "=r"(wr[k].y), "=r"(wr[k].z), "=r"(wr[k].w) : "l"(row + k * 256));
    }
    float o[NQ][(H / BTT)];
    float gss[NQ];   // alg: squared norms of the outputs from the Gram matrix
    float nwv[NQ][H / BTT];   // alg: norm weights loaded with the states
    bool gram = false;
    if (a.alg && !a.ident) {
        // dots q . x_j and the Gram matrix x_j . x_k (j <= k) in one transposed reduction; |o_q|^2 = c_q^T G c_q
        constexpr int NG = NQ == 4 ? 6 : 15, ND = 5 * NQ + NG;
        constexpr int NSX = NQ == 4 ? 2 : 5;   // review M3: NQ 4 (loop messages) has 2 states, pair (0, 1) only (host check in bres_go)
        float x[5][(H / BTT)];
        float d[ND];
#pragma unroll
        for (int k = 0; k < ND; k++) d[k] = 0.f;
#pragma unroll
        for (int j = 0; j < 5; j++)
            if (j < NSX && j < a.ns)
#pragma unroll
                for (int i = 0; i < (H / BTT); i++) x[j][i] = a.s[j][(size_t)t * H + threadIdx.x + BTT * i];
        if (NG == 15 && a.nw[0])
#pragma unroll
            for (int q = 0; q < NQ; q++)
                if (qs < 0 || q == qs)
#pragma unroll
                for (int i = 0; i < (H / BTT); i++) nwv[q][i] = __bfloat162float(a.nw[q][threadIdx.x + BTT * i]);
#pragma unroll
        for (int q = 0; q < NQ; q++)
#pragma unroll
            for (int i = 0; i < (H / BTT); i++) {
                const float qv = a.q[q][qo + threadIdx.x + BTT * i];
#pragma unroll
                for (int j = 0; j < 5; j++)
                    if (j < NSX && j < a.ns) d[q * 5 + j] += qv * x[j][i];
            }
        // Gram entries: diagonal first (k = 5 NQ + j), then the pairs j < k
#pragma unroll
        for (int j = 0; j < 5; j++)
            if (j < NSX && j < a.ns)
#pragma unroll
                for (int i = 0; i < (H / BTT); i++) d[5 * NQ + j] += x[j][i] * x[j][i];
        {
            int e = 5 * NQ + 5;
#pragma unroll
            for (int j = 0; j < 5; j++)
#pragma unroll
                for (int k = j + 1; k < 5; k++, e++)
                    if (e < ND && k < NSX && k < a.ns)
#pragma unroll
                        for (int i = 0; i < (H / BTT); i++) d[e] += x[j][i] * x[k][i];
        }
        BP(5)
        // totals in warp 0; its lanes q < NQ compute the mixing coefficients c_qj = softmax_j * inv_j and |o_q|^2 =
        // c_q^T G c_q once (not in every thread); one barrier hands them to the block
        __shared__ float cf[NQ * 5 + NQ];
        __shared__ float x2tot[5];
        __shared__ int gfb;
        const float tot = block_sumW<ND, BTT / 32>(d, red);
        BP(1)
        if (threadIdx.x < 32) {   // lane = 8 q + j: one (query, state) pair per lane, group reductions by shuffles
            const int lane = threadIdx.x, q = lane >> 3, j = lane & 7;
            const bool on = q < NQ && j < a.ns;
            const int qq = q < NQ ? q : 0, jj = j < 5 ? j : 0;
            const float dq = __shfl_sync(0xffffffffu, tot, qq * 5 + jj);
            const float gjj = __shfl_sync(0xffffffffu, tot, 5 * NQ + jj);
            const float inv = on ? rsqrtf(gjj / H + 1e-6f) : 0.f;
            const float lg = on ? dq * inv * (1.f / sqrtf((float)H)) : -INFINITY;
            float m = lg;
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            float p = on ? expf(lg - m) : 0.f, l = p;
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
            const float c = on ? p / l * inv : 0.f;
            float g = 0.f;
            {   // (G c)_j over the group, then c . (G c)
                float acc = c * gjj;
#pragma unroll
                for (int k = 0; k < 5; k++) {
                    const int lo = jj < k ? jj : k, hi2 = jj < k ? k : jj;
                    const int e = lo * 5 - lo * (lo + 1) / 2 + (hi2 - lo - 1);   // pair index of (lo, hi), lo < hi
                    const float gjk = __shfl_sync(0xffffffffu, tot, 5 * NQ + 5 + (k == jj || e >= NG - 5 ? 0 : e));
                    const float ck = __shfl_sync(0xffffffffu, c, (lane & ~7) + k);
                    if (k != jj && k < a.ns && e < NG - 5) acc += gjk * ck;
                }
                g = c * acc;
                float sp = c * c * gjj;   // sum_j c_j^2 |x_j|^2: the scale of the rounding error of g
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) {
                    g += __shfl_xor_sync(0xffffffffu, g, o);
                    sp += __shfl_xor_sync(0xffffffffu, sp, o);
                }
                // review M1: strong cancellation (or a negative / NaN g) -> the direct sum below, block-uniform
                const bool bad = q < NQ && j == 0 && !(g >= 1e-3f * sp);
                const unsigned anyb = __any_sync(0xffffffffu, bad);
                if (lane == 0) gfb = anyb != 0;
            }
            if (q < NQ && j < 5) cf[q * 5 + j] = c;
            if (a.chk && q == 0 && j < 5) x2tot[j] = gjj;
            if (q < NQ && j == 0) {
                cf[NQ * 5 + q] = g;
                if (a.mno) a.mno[((size_t)by * gdim_.x + t) * 4 + q] = g;   // loop messages: |m|^2 for the gates
            }
        }
#ifndef BRES_PROF2
        BP(6)
#endif
        __syncthreads();
#ifndef BRES_PROF2
        BP(7)
#endif
#pragma unroll
        for (int q = 0; q < NQ; q++) {
            gss[q] = cf[NQ * 5 + q];
            if (qs >= 0 && q != qs) continue;   // [ink-audit-nq3split]
            float p[5];
#pragma unroll
            for (int j = 0; j < 5; j++) p[j] = cf[q * 5 + j];
#pragma unroll
            for (int i = 0; i < (H / BTT); i++) {
                float v = 0.f;
#pragma unroll
                for (int j = 0; j < 5; j++)
                    if (j < NSX && j < a.ns) v += p[j] * x[j][i];
                o[q][i] = v;
            }
        }
        if (gfb) {   // review M1 fallback: |o|^2 by the direct fp32 sum (rare; the loop-message norms too)
            float dss[NQ];
#pragma unroll
            for (int q = 0; q < NQ; q++) {
                dss[q] = 0.f;
                if (qs >= 0 && q != qs) continue;   // [ink-audit-nq3split] (a value's block sum does not depend on the others)
#pragma unroll
                for (int i = 0; i < (H / BTT); i++) dss[q] += o[q][i] * o[q][i];
            }
            block_sum<NQ>(dss, red);
#pragma unroll
            for (int q = 0; q < NQ; q++) gss[q] = dss[q];
            if (a.mno && threadIdx.x == 0)
                for (int q = 0; q < NQ; q++) a.mno[((size_t)by * gdim_.x + t) * 4 + q] = dss[q];
            if (a.chk && threadIdx.x == 0 && by == 0) atomicAdd(a.chk + 66, 1u);
        }
        if (a.chk) {   // [ink-bres-gram] precision check: Gram |o|^2 vs the direct fp32 sum (INK_BRES_CHK=1)
            float dss[NQ];
#pragma unroll
            for (int q = 0; q < NQ; q++) {
                dss[q] = 0.f;
#pragma unroll
                for (int i = 0; i < (H / BTT); i++) dss[q] += o[q][i] * o[q][i];
            }
            block_sum<NQ>(dss, red);
            if (threadIdx.x == 0 && by == 0)
                for (int q = 0; q < NQ; q++) {
                    float sp = 0.f;   // sum of c_j^2 |x_j|^2: cancellation ratio = |o|^2 / sp
                    for (int j = 0; j < a.ns; j++) sp += cf[q * 5 + j] * cf[q * 5 + j] * x2tot[j];
                    const float e = fabsf(gss[q] - dss[q]) / fmaxf(dss[q], 1e-30f), r = dss[q] / fmaxf(sp, 1e-30f);
                    atomicMax(a.chk, __float_as_uint(e));
                    atomicMin(a.chk + 1, __float_as_uint(r));
                    const int b = e > 0.f ? min(63, max(0, (int)floorf(-log2f(e)))) : 63;
                    atomicAdd(a.chk + 2 + b, 1u);
                }
        }
        gram = true;
    } else if (a.ident) {
#pragma unroll
        for (int i = 0; i < (H / BTT); i++) o[0][i] = a.s[0][(size_t)t * H + threadIdx.x + BTT * i];
    } else {
        // one reduction for the squared norms and the raw dots: q . (x_j inv_j) = (q . x_j) inv_j
        constexpr int ND = 5 * NQ + 5;
        float x[5][(H / BTT)];
        float d[ND];
#pragma unroll
        for (int k = 0; k < ND; k++) d[k] = 0.f;
#pragma unroll
        for (int j = 0; j < 5; j++)
            if (j < a.ns)
#pragma unroll
                for (int i = 0; i < (H / BTT); i++) {
                    x[j][i] = a.s[j][(size_t)t * H + threadIdx.x + BTT * i];
                    d[5 * NQ + j] += x[j][i] * x[j][i];
                }
#pragma unroll
        for (int q = 0; q < NQ; q++)
#pragma unroll
            for (int i = 0; i < (H / BTT); i++) {
                const float qv = a.q[q][qo + threadIdx.x + BTT * i];
#pragma unroll
                for (int j = 0; j < 5; j++)
                    if (j < a.ns) d[q * 5 + j] += qv * x[j][i];
            }
        BP(5)
        block_sum<ND>(d, red);
        BP(1)
        float inv[5];
#pragma unroll
        for (int j = 0; j < 5; j++) inv[j] = j < a.ns ? rsqrtf(d[5 * NQ + j] / H + 1e-6f) : 0.f;
        const float sc = 1.f / sqrtf((float)H);
#pragma unroll
        for (int q = 0; q < NQ; q++) {
            float m = -INFINITY;
#pragma unroll
            for (int j = 0; j < 5; j++)
                if (j < a.ns) m = fmaxf(m, d[q * 5 + j] * inv[j] * sc);
            float p[5], l = 0.f;
#pragma unroll
            for (int j = 0; j < 5; j++) {
                p[j] = j < a.ns ? expf(d[q * 5 + j] * inv[j] * sc - m) : 0.f;
                l += p[j];
            }
#pragma unroll
            for (int j = 0; j < 5; j++) p[j] = p[j] / l * inv[j];
#pragma unroll
            for (int i = 0; i < (H / BTT); i++) {
                float v = 0.f;
#pragma unroll
                for (int j = 0; j < 5; j++)
                    if (j < a.ns) v += p[j] * x[j][i];
                o[q][i] = v;
            }
        }
    }
    if (a.nw[0]) {
        float ss[NQ];
#pragma unroll
        for (int q = 0; q < NQ; q++) ss[q] = 0.f;
        if (gram) {
#pragma unroll
            for (int q = 0; q < NQ; q++) ss[q] = gss[q];
        } else {
#pragma unroll
            for (int q = 0; q < NQ; q++)
#pragma unroll
                for (int i = 0; i < (H / BTT); i++) ss[q] += o[q][i] * o[q][i];
            block_sum<NQ>(ss, red);
        }
        BP(2)
#pragma unroll
        for (int q = 0; q < NQ; q++) {
            if (qs >= 0 && q != qs) continue;   // [ink-audit-nq3split]
            const float inv = rsqrtf(ss[q] / H + 1e-6f);
#pragma unroll
            for (int i = 0; i < (H / BTT); i++) {
                const int c = threadIdx.x + BTT * i;
                const float v = (gram ? nwv[q][i] : __bfloat162float(a.nw[q][c])) * (o[q][i] * inv);
                if (writer) {
                    if (a.outb[q]) a.outb[q][(size_t)t * H + c] = __float2bfloat16(v);
                    if (a.out[q]) a.out[q][(size_t)t * H + c] = a.normf ? v : o[q][i];
                }
                if (q == 0 && !PF && a.Wr) xs[c] = v;
            }
        }
    } else if (writer) {
#pragma unroll
        for (int q = 0; q < NQ; q++)
            if (qs < 0 || q == qs)
#pragma unroll
                for (int i = 0; i < (H / BTT); i++) a.out[q][oo + (size_t)t * H + threadIdx.x + BTT * i] = o[q][i];
    }
    if constexpr (BTT == 256 && !PF) if (a.zg && a.zx) {   // [ink-b-bres2] phase A: the z inputs of every gate, same values
        const bool gz = gram && a.mni;
        for (int g = 0; g < a.zg; g++) {
            float hv[H / BTT], ss[2] = {0.f, 0.f}, mv[H / BTT];
#pragma unroll
            for (int i = 0; i < H / BTT; i++) {
                hv[i] = o[0][i];
#pragma unroll
                for (int q = 1; q < NQ; q++)
                    if (q == g) hv[i] = o[q][i];
                mv[i] = a.mm[g][(size_t)t * H + threadIdx.x + BTT * i];
                ss[0] += hv[i] * hv[i];
                ss[1] += mv[i] * mv[i];
            }
            if (gz) {
                float gq = gss[0];
#pragma unroll
                for (int q = 1; q < NQ; q++)
                    if (q == g) gq = gss[q];
                ss[0] = gq;
                ss[1] = a.mni[(size_t)t * 4 + a.mgi[g]];
            } else
                block_sum<2>(ss, red);
            const float ih = rsqrtf(ss[0] / H + 1e-6f), im = rsqrtf(ss[1] / H + 1e-6f);
            float* zr = a.zx + ((size_t)g * gdim_.x + t) * 2 * H;
#pragma unroll
            for (int i = 0; i < H / BTT; i++) {
                zr[threadIdx.x + BTT * i] = hv[i] * ih;
                zr[H + threadIdx.x + BTT * i] = mv[i] * im;
            }
        }
        BP(0)
        return;
    }
    if constexpr (BTT == 256 && !PF) if (a.zg) {
        const int g = by >> 3, lane = threadIdx.x & 31, r = (by & 7) * 8 + (threadIdx.x >> 5);
        __shared__ __align__(16) float xm2[H];
        float hv[H / BTT], ss[2] = {0.f, 0.f};
        const bool gz = gram && a.mni;   // both norms known: no reduction here
#pragma unroll
        for (int i = 0; i < H / BTT; i++) {
            hv[i] = o[0][i];
#pragma unroll
            for (int q = 1; q < NQ; q++)
                if (q == g) hv[i] = o[q][i];
            const float mv = a.mm[g][(size_t)t * H + threadIdx.x + BTT * i];
            xm2[threadIdx.x + BTT * i] = mv;
            ss[0] += hv[i] * hv[i];
            ss[1] += mv * mv;
        }
        if (gz) {
            float gq = gss[0];
#pragma unroll
            for (int q = 1; q < NQ; q++)
                if (q == g) gq = gss[q];
            ss[0] = gq;
            ss[1] = a.mni[(size_t)t * 4 + a.mgi[g]];
        } else
            block_sum<2>(ss, red);
        const float ih = rsqrtf(ss[0] / H + 1e-6f), im = rsqrtf(ss[1] / H + 1e-6f);
#pragma unroll
        for (int i = 0; i < H / BTT; i++) {
            xs[threadIdx.x + BTT * i] = hv[i] * ih;
            xm2[threadIdx.x + BTT * i] *= im;
        }
        if constexpr (ZL) {   // [ink-vp-brzl] this warp's z row now (the early-load form's addresses and values)
            const bf16* row = a.gdn[g] + (size_t)r * 2 * H;
#pragma unroll
            for (int k = 0; k < 2 * H / 256; k++)
                asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
                             : "=r"(wz[k].x), "=r"(wz[k].y), "=r"(wz[k].z), "=r"(wz[k].w)
                             : "l"(row + (k * 32 + lane) * 8));
        }
        BSYNC(BTT);
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < 2 * H / 256; k++) {
            const int c = (k * 32 + lane) * 8;
            const float* xv = c < H ? xs + c : xm2 + (c - H);
            const uint32_t ww[4] = {wz[k].x, wz[k].y, wz[k].z, wz[k].w};
#pragma unroll
            for (int j = 0; j < 4; j++)
                s += __uint_as_float(ww[j] << 16) * xv[2 * j] + __uint_as_float(ww[j] & 0xffff0000u) * xv[2 * j + 1];
        }
        s = warp_sum(s);
        if (lane == 0) a.z[((size_t)g * gdim_.x + t) * GR + r] = s;
        BP(3)
        BP(0)
        return;
    }
    if (!PF && !ZL && a.Wr) {
        BSYNC(BTT);
#ifdef BRES_PROF2
        BP(6)
#endif
        const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, rpw = a.rpw == 2 ? 2 : 1;
        if (w < RPB)
            for (int k = 0; k < rpw; k++) {   // [ink-bres-rpw] the second expert of a warp: the same dot (row loaded here)
                const int e = by * RPB * rpw + k * RPB + w;
                const bf16* row = a.Wr + (size_t)e * H;
                float s = 0.f;
#pragma unroll
                for (int c = lane * 8; c < H; c += 256) {
                    const uint4 wv = (wrf && k == 0) ? wr[c / 256] : *(const uint4*)(row + c);
                    const float* xv = xs + c;
                    s += __uint_as_float(wv.x << 16) * xv[0] + __uint_as_float(wv.x & 0xffff0000u) * xv[1] +
                         __uint_as_float(wv.y << 16) * xv[2] + __uint_as_float(wv.y & 0xffff0000u) * xv[3] +
                         __uint_as_float(wv.z << 16) * xv[4] + __uint_as_float(wv.z & 0xffff0000u) * xv[5] +
                         __uint_as_float(wv.w << 16) * xv[6] + __uint_as_float(wv.w & 0xffff0000u) * xv[7];
                }
                s = warp_sum(s);
                if (lane == 0) a.sc[(size_t)t * NE + e] = 1.f / (1.f + expf(-s));
            }
        if (a.rids) {   // the last router block selects the experts
            __shared__ int lastr;
            __shared__ float scs[NE];
            __shared__ int esr[2];
#ifdef BRES_PROF2
            BP(7)
#endif
            __threadfence();
            BSYNC(BTT);
            if (threadIdx.x == 0) lastr = atomicAdd(a.rcnt + t, 1) == (int)gdim_.y - 1;
            BSYNC(BTT);
            BP(3)
            if (!lastr) { BP(0) return; }
            __threadfence();
            if (threadIdx.x < NE) scs[threadIdx.x] = __ldcg(a.sc + (size_t)t * NE + threadIdx.x);
            BSYNC(BTT);
            block_topk_rank(scs, a.rbias, a.rids + t * TOPK, a.rwts + t * TOPK, esr);
            if (threadIdx.x == 0) a.rcnt[t] = 0;
            BP(4)
        }
    }
    BP(0)
#undef BP
}
template <int NQ>
__global__ void __launch_bounds__(BT) k_bres(const __grid_constant__ A_bres A_) { b_bres<NQ>(A_, blockIdx, gridDim); }
template <int NQ>
#ifndef BRES_MB
#define BRES_MB 1
#endif
__global__ void __launch_bounds__(256, BRES_MB) k_bres256(const __grid_constant__ A_bres A_) { b_bres<NQ, 256>(A_, blockIdx, gridDim); }
template <int NQ>   // [ink-vp-brzl]
__global__ void __launch_bounds__(256, 2) k_bres256z(const __grid_constant__ A_bres A_) { b_bres<NQ, 256, false, true>(A_, blockIdx, gridDim); }

// [ink-b-bres2] phase B of row steps: the weight-row dots of k_bres256 over a tile of tokens, each warp's row held in
// registers for the whole tile (k_bres256 re-reads it and redoes the token's residual mixing in every block). The
// per-token arithmetic is the k_bres256 code: the same loads, the same products in the same order, warp_sum.
// k_bresZ: grid (T tiles, 8 zg), block y -> gate y / 8, z rows 8 (y % 8) + warp; inputs zx[g][T][2 H] from phase A.
#ifndef BRZ_MB
#define BRZ_MB 1
#endif
__global__ void __launch_bounds__(256, BRZ_MB) k_bresZ(const __grid_constant__ A_bres A_, int T, int TT) {
    const auto& a = A_.a;
    const int lane = threadIdx.x & 31, g = blockIdx.y >> 3, r = (blockIdx.y & 7) * 8 + (threadIdx.x >> 5);
    uint4 wz[2 * H / 256];
    const bf16* row = a.gdn[g] + (size_t)r * 2 * H;
#pragma unroll
    for (int k = 0; k < 2 * H / 256; k++)
        asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(wz[k].x), "=r"(wz[k].y), "=r"(wz[k].z), "=r"(wz[k].w)
                     : "l"(row + (k * 32 + lane) * 8));
    const int t0 = blockIdx.x * TT, t1 = min(T, t0 + TT);
    __shared__ __align__(16) float xz[2][2 * H];   // the token's inputs, staged once per block (double buffer)
    auto stage = [&](int t, float* d) {
        const float4* src = (const float4*)(a.zx + ((size_t)g * T + t) * 2 * H);
        for (int i = threadIdx.x; i < 2 * H / 4; i += 256) ((float4*)d)[i] = __ldcg(src + i);
    };
    if (t0 < t1) stage(t0, xz[0]);
    for (int t = t0; t < t1; t++) {
        __syncthreads();
        const float* zr = xz[(t - t0) & 1];
        if (t + 1 < t1) stage(t + 1, xz[(t + 1 - t0) & 1]);
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < 2 * H / 256; k++) {
            const int c = (k * 32 + lane) * 8;
            const float* xv = zr + c;
            const uint32_t ww[4] = {wz[k].x, wz[k].y, wz[k].z, wz[k].w};
#pragma unroll
            for (int j = 0; j < 4; j++)
                s += __uint_as_float(ww[j] << 16) * xv[2 * j] + __uint_as_float(ww[j] & 0xffff0000u) * xv[2 * j + 1];
        }
        s = warp_sum(s);
        if (lane == 0) a.z[((size_t)g * T + t) * GR + r] = s;
    }
}
// k_bresR: router of row steps from the normed fp32 input xr[T][H] (phase A = k_bres256 without Wr, out = XMF):
// grid (T tiles, NE / 8), warp -> expert 8 y + warp; the last block of a token tile selects the experts of its tokens.
__global__ void __launch_bounds__(256) k_bresR(const __grid_constant__ A_bres A_, const float* xr, int T, int TT) {
    const auto& a = A_.a;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, e = blockIdx.y * 8 + w;
    uint4 wr[H / 256];
    {
        const bf16* row = a.Wr + (size_t)e * H + lane * 8;
#pragma unroll
        for (int k = 0; k < H / 256; k++)
            asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(wr[k].x), "=r"(wr[k].y), "=r"(wr[k].z), "=r"(wr[k].w) : "l"(row + k * 256));
    }
    const int t0 = blockIdx.x * TT, t1 = min(T, t0 + TT);
    __shared__ __align__(16) float xq[2][H];   // the token's normed input, staged once per block (double buffer)
    auto stage = [&](int t, float* d) {
        const float4* src = (const float4*)(xr + (size_t)t * H);
        for (int i = threadIdx.x; i < H / 4; i += 256) ((float4*)d)[i] = __ldcg(src + i);
    };
    if (t0 < t1) stage(t0, xq[0]);
    for (int t = t0; t < t1; t++) {
        __syncthreads();
        const float* xt = xq[(t - t0) & 1];
        if (t + 1 < t1) stage(t + 1, xq[(t + 1 - t0) & 1]);
        float s = 0.f;
#pragma unroll
        for (int c = lane * 8; c < H; c += 256) {
            const uint4 wv = wr[c / 256];
            const float* xv = xt + c;
            s += __uint_as_float(wv.x << 16) * xv[0] + __uint_as_float(wv.x & 0xffff0000u) * xv[1] +
                 __uint_as_float(wv.y << 16) * xv[2] + __uint_as_float(wv.y & 0xffff0000u) * xv[3] +
                 __uint_as_float(wv.z << 16) * xv[4] + __uint_as_float(wv.z & 0xffff0000u) * xv[5] +
                 __uint_as_float(wv.w << 16) * xv[6] + __uint_as_float(wv.w & 0xffff0000u) * xv[7];
        }
        s = warp_sum(s);
        if (lane == 0) a.sc[(size_t)t * NE + e] = 1.f / (1.f + expf(-s));
    }
    if (!a.rids) return;
    __shared__ int lastr;
    __shared__ float scs[NE];
    __shared__ int esr[2];
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) lastr = atomicAdd(a.rcnt + blockIdx.x, 1) == (int)gridDim.y - 1;
    __syncthreads();
    if (!lastr) return;
    __threadfence();
    for (int t = t0; t < t1; t++) {
        if (threadIdx.x < NE) scs[threadIdx.x] = __ldcg(a.sc + (size_t)t * NE + threadIdx.x);
        __syncthreads();
        block_topk_rank(scs, a.rbias, a.rids + t * TOPK, a.rwts + t * TOPK, esr);
    }
    if (threadIdx.x == 0) a.rcnt[blockIdx.x] = 0;
}
// k_bresZ4 / k_bresR4: the same dots with the TT tokens of a tile staged together (dynamic smem TT x 2 H / H floats)
// and their per-token sums interleaved (independent chains: ILP), one barrier per tile; per-token order unchanged
template <int TT>
__global__ void __launch_bounds__(256, 1) k_bresZ4(const __grid_constant__ A_bres A_, int T) {
    const auto& a = A_.a;
    extern __shared__ __align__(16) float xz4[];   // [TT][2 H]
    const int lane = threadIdx.x & 31, g = blockIdx.y >> 3, r = (blockIdx.y & 7) * 8 + (threadIdx.x >> 5);
    uint4 wz[2 * H / 256];
    const bf16* row = a.gdn[g] + (size_t)r * 2 * H;
#pragma unroll
    for (int k = 0; k < 2 * H / 256; k++)
        asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(wz[k].x), "=r"(wz[k].y), "=r"(wz[k].z), "=r"(wz[k].w)
                     : "l"(row + (k * 32 + lane) * 8));
    const int t0 = blockIdx.x * TT, nt = min(T - t0, TT);
    {
        const float4* src = (const float4*)(a.zx + ((size_t)g * T + t0) * 2 * H);
        for (int i = threadIdx.x; i < nt * 2 * H / 4; i += 256) {   // halves of each 8-float chunk in two planes
            const int u = i / (2 * H / 4), j = i % (2 * H / 4);
            ((float4*)xz4)[u * (2 * H / 4) + (j & 1) * (H / 4) + (j >> 1)] = __ldcg(src + i);
        }
    }
    __syncthreads();
    float s[TT];
#pragma unroll
    for (int u = 0; u < TT; u++) s[u] = 0.f;
#pragma unroll
    for (int k = 0; k < 2 * H / 256; k++) {
        const int c = (k * 32 + lane) * 8;
        const uint32_t ww[4] = {wz[k].x, wz[k].y, wz[k].z, wz[k].w};
#pragma unroll
        for (int u = 0; u < TT; u++) {
            const float4 xa = *(const float4*)(xz4 + u * 2 * H + c / 2), xb = *(const float4*)(xz4 + u * 2 * H + H + c / 2);
            const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
            for (int j = 0; j < 4; j++)
                s[u] += __uint_as_float(ww[j] << 16) * xv[2 * j] + __uint_as_float(ww[j] & 0xffff0000u) * xv[2 * j + 1];
        }
    }
#pragma unroll
    for (int u = 0; u < TT; u++) {
        const float v = warp_sum(s[u]);
        if (lane == 0 && u < nt) a.z[((size_t)g * T + t0 + u) * GR + r] = v;
    }
}
template <int TT>
__global__ void __launch_bounds__(256) k_bresR4(const __grid_constant__ A_bres A_, const float* xr, int T) {
    const auto& a = A_.a;
    extern __shared__ __align__(16) float xq4[];   // [TT][H]
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, e = blockIdx.y * 8 + w;
    uint4 wr[H / 256];
    {
        const bf16* row = a.Wr + (size_t)e * H + lane * 8;
#pragma unroll
        for (int k = 0; k < H / 256; k++)
            asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(wr[k].x), "=r"(wr[k].y), "=r"(wr[k].z), "=r"(wr[k].w) : "l"(row + k * 256));
    }
    const int t0 = blockIdx.x * TT, nt = min(T - t0, TT);
    {
        const float4* src = (const float4*)(xr + (size_t)t0 * H);
        for (int i = threadIdx.x; i < nt * H / 4; i += 256) {   // halves of each 8-float chunk in two planes
            const int u = i / (H / 4), j = i % (H / 4);
            ((float4*)xq4)[u * (H / 4) + (j & 1) * (H / 8) + (j >> 1)] = __ldcg(src + i);
        }
    }
    __syncthreads();
    float s[TT];
#pragma unroll
    for (int u = 0; u < TT; u++) s[u] = 0.f;
#pragma unroll
    for (int c = lane * 8; c < H; c += 256) {
        const uint4 wv = wr[c / 256];
#pragma unroll
        for (int u = 0; u < TT; u++) {
            const float4 xa = *(const float4*)(xq4 + u * H + c / 2), xb = *(const float4*)(xq4 + u * H + H / 2 + c / 2);
            const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            s[u] += __uint_as_float(wv.x << 16) * xv[0] + __uint_as_float(wv.x & 0xffff0000u) * xv[1] +
                    __uint_as_float(wv.y << 16) * xv[2] + __uint_as_float(wv.y & 0xffff0000u) * xv[3] +
                    __uint_as_float(wv.z << 16) * xv[4] + __uint_as_float(wv.z & 0xffff0000u) * xv[5] +
                    __uint_as_float(wv.w << 16) * xv[6] + __uint_as_float(wv.w & 0xffff0000u) * xv[7];
        }
    }
#pragma unroll
    for (int u = 0; u < TT; u++) {
        const float v = warp_sum(s[u]);
        if (lane == 0 && u < nt) a.sc[(size_t)(t0 + u) * NE + e] = 1.f / (1.f + expf(-v));
    }
}
// top-8 of row-step tokens as its own launch (one block per token, the k_bresR tail's code)
__global__ void __launch_bounds__(256) k_topkR(const float* sc, const float* rbias, int* rids, float* rwts) {
    __shared__ float scs[NE];
    __shared__ int esr[2];
    const int t = blockIdx.x;
    if (threadIdx.x < NE) scs[threadIdx.x] = __ldcg(sc + (size_t)t * NE + threadIdx.x);
    __syncthreads();
    block_topk_rank(scs, rbias, rids + t * TOPK, rwts + t * TOPK, esr);
}
template <int NQ>
__global__ void __launch_bounds__(256) k_bres256p(const __grid_constant__ A_bres A_) { b_bres<NQ, 256, true>(A_, blockIdx, gridDim); }


