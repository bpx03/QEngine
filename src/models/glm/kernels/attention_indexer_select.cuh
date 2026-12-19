// GLM kernels: indexer token selection. Lines 1298-1612 of src/glm/glm_kernels.cu before the split.
// Holds: fkey, k_select, sx_bound, k_select2, kernel_env_init, sel2_init, select_tokens, k_sel_expand, sel_expand.
// A piece of kernels.cu, included there inside namespace glm after attention_indexer.cuh; not a standalone header.
// float -> order-preserving uint
__device__ __forceinline__ unsigned fkey(float f) {
    const unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
// top-TOPB pools of each query (radix select on the score bits) + its tail -> token list; dense (vis <= TOPB): nsel = -1
__global__ void k_select(const float* sc, int ld, int n0, int* sel, int* nsel, const int* dp, int* psel) {
    __shared__ unsigned hist[256];
    __shared__ unsigned pref, need, cnt_gt, cnt_eq;
    if (dp) n0 += *dp;
    const int t = blockIdx.x;
    const int pos = n0 + t, vis = (pos + 1) / POOL;
    if (vis <= TOPB) { if (threadIdx.x == 0) nsel[t] = -1; return; }
    const float* s = sc + (size_t)t * ld;
    if (threadIdx.x == 0) { pref = 0; need = TOPB; }
    // 4 passes of 8 bits from the top: find the key K of the TOPB-th largest
    for (int sh = 24; sh >= 0; sh -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        const unsigned mask = sh == 24 ? 0u : (0xffffffffu << (sh + 8));
        for (int p = threadIdx.x; p < vis; p += blockDim.x) {
            const unsigned kk = fkey(s[p]);
            if ((kk & mask) == pref) atomicAdd(&hist[(kk >> sh) & 255], 1u);
        }
        __syncthreads();
        {   // boundary bin: the highest b with (count of bins >= b) >= need; parallel suffix scan (bin 255 - tid)
            __shared__ unsigned wsum[8], nb_, nacc_, inc1_;
            const int tid = threadIdx.x;
            unsigned v = 0, incl = 0;
            if (tid < 256) {
                v = hist[255 - tid];
                incl = v;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const unsigned y = __shfl_up_sync(0xffffffffu, incl, o);
                    if ((tid & 31) >= o) incl += y;
                }
                if ((tid & 31) == 31) wsum[tid >> 5] = incl;
            }
            if (tid == 0) { nb_ = 0; nacc_ = 0xffffffffu; }
            __syncthreads();
            if (tid < 256) {
                for (int i = 0; i < (tid >> 5); i++) incl += wsum[i];
                const unsigned excl = incl - v;
                const int b = 255 - tid;
                if (b > 0 && excl < need && incl >= need) { nb_ = b; nacc_ = excl; }
                if (b == 1) inc1_ = incl;  // used only if no bin > 0 qualified
            }
            __syncthreads();
            if (tid == 0) {
                const unsigned acc = nacc_ != 0xffffffffu ? nacc_ : inc1_;
                need -= acc;
                pref |= (unsigned)nb_ << sh;
            }
            __syncthreads();
        }
    }
    // pref = key of the boundary; take all > pref in pool order, then the first `need` of == pref (lowest pool index
    // first): block-wide ordered compaction (ballot + warp prefix), deterministic, O(vis / blockDim) steps
    __shared__ unsigned wc[32], run;
    int* out = sel + (size_t)t * MAXSEL;
    const int w = threadIdx.x >> 5, ln = threadIdx.x & 31, nw = blockDim.x >> 5;
    for (int pass = 0; pass < 2; pass++) {
        if (threadIdx.x == 0 && pass == 0) run = 0;
        __syncthreads();
        const unsigned lim = pass == 0 ? TOPB : run + need;  // pass 1: ties up to TOPB in total
        for (int p0 = 0; p0 < vis; p0 += blockDim.x) {
            if (run >= lim) break;  // uniform: run is read after a barrier
            const int p = p0 + threadIdx.x;
            bool f = false;
            if (p < vis) {
                const unsigned kk = fkey(s[p]);
                f = pass == 0 ? kk > pref : kk == pref;
            }
            const unsigned b = __ballot_sync(0xffffffffu, f);
            if (ln == 0) wc[w] = __popc(b);
            __syncthreads();
            unsigned pre = 0, tot = 0;
            for (int i = 0; i < nw; i++) { if (i < w) pre += wc[i]; tot += wc[i]; }
            const unsigned j = run + pre + __popc(b & ((1u << ln) - 1u));
            if (f && j < lim) {
                if (psel) psel[(size_t)t * TOPB + j] = p;
                else for (int q = 0; q < POOL; q++) out[j * POOL + q] = p * POOL + q;
            }
            __syncthreads();
            if (threadIdx.x == 0) run = min(lim, run + tot);
            __syncthreads();
        }
    }
    if (threadIdx.x == 0) {
        if (psel) { nsel[t] = TOPB; return; }  // pools only (expanded after the cards exchanged their rows)
        int n = TOPB * POOL;
        for (int q = vis * POOL; q <= pos; q++) out[n++] = q;  // incomplete tail
        nsel[t] = n;
    }
}
// round 27 (exact, decode): the same selection as k_select (top TOPB keys, ties lowest pool first, written in pool order)
// in 3 latency-friendly walks over the scores instead of 6 walks with a barrier per 512 pools: (1) a 12-bit histogram,
// (2) the boundary bin's pools gathered into shared memory (the last 20 bits are resolved there in two 10-bit passes)
// plus per-warp counts of the pools above it, (3) one ordered write: every warp owns a contiguous run of pools and
// knows its output offsets from the counts, so it writes with ballot prefixes and no block barrier. If the boundary
// bin holds more than SXCAP pools, passes 2-3 read the scores again (same result).
int g_sel2 = -1;  // GLM_SEL2 (1 default, 0: k_select)
constexpr int SXT = 1024, SXW = SXT / 32, SXCAP = 8192, SXU = 4;
constexpr size_t SXSM = (4096 + 2 * (size_t)SXCAP) * 4;
// highest bin b of h[0..nb) with (count of bins >= b) >= need; writes b and the count of bins > b (all threads call it)
__device__ __forceinline__ void sx_bound(const unsigned* h, int nb, unsigned need, unsigned* wsum, unsigned* ob,
                                         unsigned* oab) {
    const int tid = threadIdx.x, R = nb / SXT, top = nb - 1 - tid * R;  // thread tid: bins top .. top - R + 1
    unsigned v = 0;
    for (int r = 0; r < R; r++) v += h[top - r];
    unsigned incl = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned y = __shfl_up_sync(0xffffffffu, incl, o);
        if ((tid & 31) >= o) incl += y;
    }
    if ((tid & 31) == 31) wsum[tid >> 5] = incl;
    __syncthreads();
    for (int i = 0; i < (tid >> 5); i++) incl += wsum[i];
    unsigned acc = incl - v;
    if (acc < need && incl >= need)
        for (int r = 0; r < R; r++) {
            const unsigned c = h[top - r];
            if (acc + c >= need) { *ob = top - r; *oab = acc; break; }
            acc += c;
        }
    __syncthreads();
}
__global__ void __launch_bounds__(SXT) k_select2(const float* sc, int ld, int* sel, int* nsel, const int* dp) {
    extern __shared__ __align__(16) unsigned sxm[];
    unsigned* hist = sxm;             // [4096]
    unsigned* ck = sxm + 4096;        // [SXCAP] keys of the boundary bin
    int* cp = (int*)(ck + SXCAP);     // [SXCAP] their pools
    __shared__ unsigned wsum[SXW], wgt[SXW], weq[SXW], ogt[SXW], oeq[SXW], b_, ab_, nc_;
    const int t = blockIdx.x, pos = *dp + t, vis = (pos + 1) / POOL;
    if (vis <= TOPB) { if (threadIdx.x == 0) nsel[t] = -1; return; }
    const float* s = sc + (size_t)t * ld;
    const int tid = threadIdx.x, w = tid >> 5, ln = tid & 31;
    const int S = (((vis + SXW - 1) / SXW) + 31) & ~31, e0 = w * S, e1 = min(vis, e0 + S);  // warp w: pools [e0, e1)
    for (int i = tid; i < 4096; i += SXT) hist[i] = 0;
    if (tid < SXW) { wgt[tid] = 0; weq[tid] = 0; }
    if (tid == 0) nc_ = 0;
    __syncthreads();
    // walk 1: histogram of the top 12 key bits (a warp whose pools share one bin adds once)
    for (int b = e0; b < e1; b += 32 * SXU) {
        unsigned k[SXU];
#pragma unroll
        for (int u = 0; u < SXU; u++) { const int p = b + u * 32 + ln; k[u] = p < e1 ? fkey(s[p]) : 0u; }
#pragma unroll
        for (int u = 0; u < SXU; u++) {
            const int p = b + u * 32 + ln;
            const bool v = p < e1;
            const unsigned d = k[u] >> 20, d0 = __shfl_sync(0xffffffffu, d, 0);
            if (__all_sync(0xffffffffu, !v || d == d0)) {
                const unsigned n = __popc(__ballot_sync(0xffffffffu, v));
                if (ln == 0 && n) atomicAdd(&hist[d0], n);
            } else if (v) atomicAdd(&hist[d], 1u);
        }
    }
    __syncthreads();
    sx_bound(hist, 4096, TOPB, wsum, &b_, &ab_);
    const unsigned b1 = b_, C1 = hist[b1];
    unsigned need = TOPB - ab_;
    const bool fit = C1 <= (unsigned)SXCAP;
    // walk 2: pools above the boundary bin per warp; the boundary bin's keys and pools into shared memory (review
    // r27-L5: skipped when the bin overflows: the count below then replaces walk 2's counts and nothing is collected)
    if (fit) {
        unsigned above = 0;
        for (int b = e0; b < e1; b += 32 * SXU) {
            unsigned k[SXU];
#pragma unroll
            for (int u = 0; u < SXU; u++) { const int p = b + u * 32 + ln; k[u] = p < e1 ? fkey(s[p]) : 0u; }
#pragma unroll
            for (int u = 0; u < SXU; u++) {
                const int p = b + u * 32 + ln;
                const bool v = p < e1;
                above += v && (k[u] >> 20) > b1;
                if (fit) {
                    const bool c = v && (k[u] >> 20) == b1;
                    const unsigned m = __ballot_sync(0xffffffffu, c);
                    if (m) {
                        unsigned base = 0;
                        if (ln == 0) base = atomicAdd(&nc_, __popc(m));
                        base = __shfl_sync(0xffffffffu, base, 0) + __popc(m & ((1u << ln) - 1u));
                        if (c) { ck[base] = k[u]; cp[base] = p; }
                    }
                }
            }
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) above += __shfl_xor_sync(0xffffffffu, above, o);
        if (ln == 0) wgt[w] = above;
    }
    __syncthreads();
    // passes 2 and 3: bits 19..10 and 9..0 among the boundary bin (shared memory, or the scores again if it overflowed)
    unsigned pref = b1;  // key bits resolved so far, right-aligned
    for (int sh = 10; sh >= 0; sh -= 10) {
        for (int i = tid; i < 1024; i += SXT) hist[i] = 0;
        __syncthreads();
        if (fit) {
            for (int i = tid; i < (int)C1; i += SXT) {
                const unsigned kk = ck[i];
                if ((kk >> (sh + 10)) == pref) atomicAdd(&hist[(kk >> sh) & 1023], 1u);
            }
        } else {
            for (int p = tid; p < vis; p += SXT) {
                const unsigned kk = fkey(s[p]);
                if ((kk >> (sh + 10)) == pref) atomicAdd(&hist[(kk >> sh) & 1023], 1u);
            }
        }
        __syncthreads();
        sx_bound(hist, 1024, need, wsum, &b_, &ab_);
        need -= ab_;
        pref = (pref << 10) | b_;
    }
    const unsigned K = pref;  // the key of the TOPB-th largest score; take every key > K and the first `need` == K
    // per-warp counts of > K and == K
    if (fit) {
        for (int i = tid; i < (int)C1; i += SXT) {
            const unsigned kk = ck[i];
            if (kk > K) atomicAdd(&wgt[cp[i] / S], 1u);
            else if (kk == K) atomicAdd(&weq[cp[i] / S], 1u);
        }
    } else {
        unsigned g = 0, q = 0;
        for (int b = e0; b < e1; b += 32) {
            const int p = b + ln;
            const unsigned kk = p < e1 ? fkey(s[p]) : 0u;
            g += p < e1 && kk > K;
            q += p < e1 && kk == K;
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) { g += __shfl_xor_sync(0xffffffffu, g, o); q += __shfl_xor_sync(0xffffffffu, q, o); }
        if (ln == 0) { wgt[w] = g; weq[w] = q; }  // (walk 2's counts are replaced: they cover the bins above b1 only)
    }
    __syncthreads();
    if (w == 0) {  // exclusive offsets in warp (= pool) order
        const unsigned g = wgt[ln], q = weq[ln];
        unsigned ig = g, iq = q;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned yg = __shfl_up_sync(0xffffffffu, ig, o), yq = __shfl_up_sync(0xffffffffu, iq, o);
            if (ln >= o) { ig += yg; iq += yq; }
        }
        ogt[ln] = ig - g;
        oeq[ln] = iq - q;
        if (ln == 31) ab_ = ig;  // pools > K in total (= TOPB - need)
    }
    __syncthreads();
    // walk 3: ordered write, pools > K at their rank, then the first `need` pools == K after them
    int* out = sel + (size_t)t * MAXSEL;
    const unsigned G = ab_;
    if (wgt[w] || (weq[w] && oeq[w] < need)) {
        unsigned jg = ogt[w], je = oeq[w];
        const unsigned gend = ogt[w] + wgt[w], eend = min(need, oeq[w] + weq[w]);
        // review r27-L5: jg / je are warp-uniform; the warp stops once its pools > K and its taken pools == K are written
        for (int b = e0; b < e1 && (jg < gend || je < eend); b += 32 * SXU) {
            unsigned k[SXU];
#pragma unroll
            for (int u = 0; u < SXU; u++) { const int p = b + u * 32 + ln; k[u] = p < e1 ? fkey(s[p]) : 0u; }
#pragma unroll
            for (int u = 0; u < SXU; u++) {
                const int p = b + u * 32 + ln;
                const bool v = p < e1, fg = v && k[u] > K, fe = v && k[u] == K;
                const unsigned mg = __ballot_sync(0xffffffffu, fg), me = __ballot_sync(0xffffffffu, fe);
                const unsigned lt = (1u << ln) - 1u;
                int j = -1;
                if (fg) j = jg + __popc(mg & lt);
                else if (fe && je + __popc(me & lt) < need) j = G + je + __popc(me & lt);
                if (j >= 0)
#pragma unroll
                    for (int q = 0; q < POOL; q++) out[j * POOL + q] = p * POOL + q;
                jg += __popc(mg);
                je += __popc(me);
            }
        }
    }
    if (tid == 0) {
        int n = TOPB * POOL;
        for (int q = vis * POOL; q <= pos; q++) out[n++] = q;  // incomplete tail
        nsel[t] = n;
    }
}
void kernel_env_init() {  // review r27 L4: the kernels' switches read once on the host before the per-card inits
    if (g_sel2 < 0) { const char* e = getenv("GLM_SEL2"); g_sel2 = e ? atoi(e) : 1; }
    if (g_idx_dec < 0) { const char* e = getenv("GLM_IDX_DEC"); g_idx_dec = e ? atoi(e) : 1; }
}
void sel2_init() {  // round 27: GLM_SEL2 and the shared-memory attribute of k_select2 (per card at load)
    if (g_sel2 < 0) { const char* e = getenv("GLM_SEL2"); g_sel2 = e ? atoi(e) : 1; }
    CUDA_CHECK(cudaFuncSetAttribute(k_select2, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SXSM));
}
void select_tokens(const float* sc, int ld, int n0, int* sel, int* nsel, int T, cudaStream_t st, const int* dp,
                   int* psel) {
    if (g_sel2 < 0) { const char* e = getenv("GLM_SEL2"); g_sel2 = e ? atoi(e) : 1; }
    if (g_sel2 && dp && !psel && n0 == 0) { k_select2<<<T, SXT, SXSM, st>>>(sc, ld, sel, nsel, dp); return; }
    k_select<<<T, 512, 0, st>>>(sc, ld, n0, sel, nsel, dp, psel);
}
// pools of each query (psel, pnsel = TOPB or -1 dense) -> token lists as k_select writes them (pools in list order,
// then the incomplete tail)
__global__ void k_sel_expand(const int* psel, const int* pnsel, int n0, int* sel, int* nsel) {
    const int t = blockIdx.x, pos = n0 + t, vis = (pos + 1) / POOL;
    if (pnsel[t] < 0) { if (threadIdx.x == 0) nsel[t] = -1; return; }
    int* out = sel + (size_t)t * MAXSEL;
    for (int i = threadIdx.x; i < TOPB * POOL; i += blockDim.x) out[i] = psel[(size_t)t * TOPB + i / POOL] * POOL + i % POOL;
    if (threadIdx.x == 0) {
        int n = TOPB * POOL;
        for (int q = vis * POOL; q <= pos; q++) out[n++] = q;
        nsel[t] = n;
    }
}
void sel_expand(const int* psel, const int* pnsel, int n0, int* sel, int* nsel, int T, cudaStream_t st) {
    k_sel_expand<<<T, 256, 0, st>>>(psel, pnsel, n0, sel, nsel);
}

