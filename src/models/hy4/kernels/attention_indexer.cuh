// ---------------------------------------------------------------- compressor (ratio 2: pool groups of 2 tokens)

// kv, sc [m][512] (m even, rows 2g, 2g+1 = group g) -> lat [m/2][512] = sum_r softmax_r(sc) kv
__global__ void k_comp_pool2(const float* kv, const float* sc, int g, float* lat) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)g * HD) return;
    int gi = (int)(t / HD), d = (int)(t % HD);
    float s0 = sc[(size_t)(2 * gi) * HD + d], s1 = sc[(size_t)(2 * gi + 1) * HD + d];
    float mx = fmaxf(s0, s1);
    float e0 = expf(s0 - mx), e1 = expf(s1 - mx);
    float den = e0 + e1;
    lat[t] = kv[(size_t)(2 * gi) * HD + d] * (e0 / den) + kv[(size_t)(2 * gi + 1) * HD + d] * (e1 / den);
}

// ---------------------------------------------------------------- indexer

// S [nb][32][T] (q.k), w [nb][32] -> score [nb][T] = sum_h relu(S) w_h, -inf where t >= vis(i) = (p + 1) / r
// [hy4-rel2-p1b] j0: the first key of this tile of T keys (S [nb * IH][T], score columns j0 .. via the pointer)
__global__ void k_idx_reduce(const float* S, const float* w, int nb, int T, int pos0, int r, float* score, int lds,
                             int j0 = 0) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)nb * T) return;
    int i = (int)(t / T), j = (int)(t % T);
    int vis = (pos0 + i + 1) / r;
    if (j0 + j >= vis) {   // [hy4-pf5-idx] masked: S not read (the hoisted score GEMM stops at the block's visible count)
        score[(size_t)i * lds + j] = -INFINITY;
        return;
    }
    float s = 0.f;
    const float* Si = S + (size_t)i * IH * T + j;
    for (int h = 0; h < IH; h++) s += fmaxf(Si[(size_t)h * T], 0.f) * (w[i * IH + h] * 0.015625f);   // 128^-.5 32^-.5
    score[(size_t)i * lds + j] = s;
}
// candidate source (layer 20): block scores (max over 8), newest visible block pinned +inf -> bscore [nb][nbk]
__global__ void k_cand_blocks(const float* score, int lds, int nb, int T, int pos0, int r, float* bs, int nbk) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)nb * nbk) return;
    int i = (int)(t / nbk), b = (int)(t % nbk);
    float m = -INFINITY;
    for (int j = b * CAND_BS; j < min(T, b * CAND_BS + CAND_BS); j++) m = fmaxf(m, score[(size_t)i * lds + j]);
    int vis = (pos0 + i + 1) / r;
    int last = max((vis - 1) / CAND_BS, 0);
    bs[t] = b == last ? INFINITY : m;
}
// mask positions outside the selected candidate blocks: cand [nb][nbk] (1 = selected)
__global__ void k_cand_mask(float* score, int lds, int nb, int T, const uint8_t* cand, int nbk) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)nb * T) return;
    int i = (int)(t / T), j = (int)(t % T);
    int b = j / CAND_BS;
    if (b >= nbk || !cand[(size_t)i * nbk + b]) score[(size_t)i * lds + j] = -INFINITY;
}

// R20 [hy4-r20-idxskip]: the selection when every visible compressed row is taken (T <= ITOPK): row i of the pass
// selects 0 .. vis - 1 in index order (= k_topk's order for kk == total), -1 up to k; at the candidate source the
// block mask k_topk would write (a block is taken iff it holds a visible row)
__global__ void k_idx_all(int nb, int pos0, int r, int k, int* sel, int ldsel, uint8_t* cand, int ldc, int nbk) {
    const int i = blockIdx.x;
    const int vis = (pos0 + i + 1) / r;
    for (int j = threadIdx.x; j < k; j += blockDim.x) sel[(size_t)i * ldsel + j] = j < vis ? j : -1;
    if (cand)
        for (int b = threadIdx.x; b < nbk; b += blockDim.x) cand[(size_t)i * ldc + b] = b * CAND_BS < vis ? 1 : 0;
}
// top-k per row (deterministic): one block of 1024 threads per row; keys = order-preserving uint of the float;
// radix select of the k-th largest (4 passes x 8 bits), then a stable compaction (index order) of all > threshold
// plus the first equal ones. -inf entries are never taken (out = -1 for the rest). mode 1: out = selection mask
// (uint8 [T]) instead of indices.
#ifndef HY4_TOPK_OLD_DEF
#define HY4_TOPK_OLD_DEF
__device__ bool g_topk_old = true;   // R20: the R19 order by default (review r20 L1); HY4_IDXSKIP=1 writes false
#endif
__device__ __forceinline__ uint32_t fkey(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
// [hy4-ctx1-cand] bmap (out mode): entry j of row i stands for key bmap[i][j / CAND_BS] * CAND_BS + j % CAND_BS (compact
// candidates; row stride T / CAND_BS)
__global__ void __launch_bounds__(1024) k_topk(const float* sc, int lds, int T, int k, int* out, int ldo,
                                               uint8_t* mask, int ldm, const int* bmap = nullptr) {
    // 11-bit radix (2048 bins = 8 KB smem): fuses nfin count into Pass 0, reaches 22-bit precision in 2 passes,
    // and exits early whenever a bucket boundary lands on exact `need` (99%+ of queries skip Pass 2 -> 4 passes vs 7).
    __shared__ unsigned hist[2048];
    __shared__ uint32_t pref_s, need_s, early_s;
    __shared__ int cnt_s[1024];
    const float* s = sc + (size_t)blockIdx.x * lds;
    const int t = threadIdx.x;
    const uint32_t NEG = fkey(-INFINITY);

    // Pass 0 (bits 31..21, 11 bits): fused finite count + coarse histogram in 1 global read pass!
    hist[t] = 0;
    hist[t + 1024] = 0;
    __syncthreads();
    for (int j = t; j < T; j += 1024) {
        const uint32_t u = fkey(s[j]);
        if (u > NEG) atomicAdd(&hist[u >> 21], 1u);
    }
    __syncthreads();

    // Parallel descending inclusive scan of hist[2047..0] -> computes BOTH `total` and Pass-0 threshold in O(10)!
    {
        const int v0 = (int)hist[2047 - 2 * t];
        const int v1 = (int)hist[2046 - 2 * t];
        cnt_s[t] = v0 + v1;
        __syncthreads();
        for (int o = 1; o < 1024; o <<= 1) {
            const int val = t >= o ? cnt_s[t - o] : 0;
            __syncthreads();
            cnt_s[t] += val;
            __syncthreads();
        }
        const int total = cnt_s[1023];
        const int kk0 = min(k, total);
        if (kk0 > 0 && !(kk0 == total && !g_topk_old)) {
            const int prev = t > 0 ? cnt_s[t - 1] : 0;
            const int cur = cnt_s[t];
            if (prev < kk0 && cur >= kk0) {
                const int b = (prev + v0 >= kk0) ? (2047 - 2 * t) : (2046 - 2 * t);
                const uint32_t acc = (prev + v0 >= kk0) ? (uint32_t)prev : (uint32_t)(prev + v0);
                const uint32_t p0 = (uint32_t)b << 21;
                const uint32_t rem = (uint32_t)kk0 - acc;
                if (hist[b] == rem && p0 > 0) {
                    pref_s = p0 - 1u;
                    need_s = 0;
                    early_s = 1;
                } else {
                    pref_s = p0;
                    need_s = rem;
                    early_s = 0;
                }
            }
        }
    }
    const int total = cnt_s[1023];
    __syncthreads();

    const int kk = min(k, total);
    uint32_t thr = 0;
    int need_eq = 0;
    if (kk > 0 && kk == total && !g_topk_old) {
        thr = NEG;
    } else if (kk > 0) {
        // Pass 1 (bits 20..10, 11 bits) and optional Pass 2 (bits 9..0, 10 bits)
        constexpr int SHIFTS[2] = {10, 0};
        constexpr int NBUCK[2]  = {2048, 1024};
        constexpr uint32_t BMASK[2] = {2047u, 1023u};
        constexpr uint32_t PMASK[2] = {0xFFE00000u, 0xFFFFFC00u};
        for (int pass = 0; pass < 2 && !early_s; pass++) {
            const int nb = NBUCK[pass];
            const int sh = SHIFTS[pass];
            const uint32_t bmask = BMASK[pass];
            const uint32_t pmask = PMASK[pass];
            const uint32_t pref = pref_s;
            hist[t] = 0;
            if (nb > 1024) hist[t + 1024] = 0;
            __syncthreads();
            for (int j = t; j < T; j += 1024) {
                const uint32_t u = fkey(s[j]);
                if (u > NEG && (u & pmask) == pref) atomicAdd(&hist[(u >> sh) & bmask], 1u);
            }
            __syncthreads();
            // Parallel descending inclusive scan across 1024 threads (no 2048-iter serial thread-0 loop!)
            const int v0 = (nb == 2048) ? (int)hist[2047 - 2 * t] : (int)hist[1023 - t];
            const int v1 = (nb == 2048) ? (int)hist[2046 - 2 * t] : 0;
            cnt_s[t] = v0 + v1;
            __syncthreads();
            for (int o = 1; o < 1024; o <<= 1) {
                const int val = t >= o ? cnt_s[t - o] : 0;
                __syncthreads();
                cnt_s[t] += val;
                __syncthreads();
            }
            const int need_i = (int)need_s;
            const int prev = t > 0 ? cnt_s[t - 1] : 0;
            const int cur = cnt_s[t];
            if (prev < need_i && cur >= need_i) {
                int b;
                uint32_t acc;
                if (nb == 2048) {
                    if (prev + v0 >= need_i) { b = 2047 - 2 * t; acc = (uint32_t)prev; }
                    else { b = 2046 - 2 * t; acc = (uint32_t)(prev + v0); }
                } else {
                    b = 1023 - t;
                    acc = (uint32_t)prev;
                }
                const uint32_t pn = pref | ((uint32_t)b << sh);
                const uint32_t rem = (uint32_t)need_i - acc;
                if (pass == 0 && hist[b] == rem && pn > 0) {
                    pref_s = pn - 1u;
                    need_s = 0;
                    early_s = 1;
                } else {
                    pref_s = pn;
                    need_s = rem;
                }
            }
            __syncthreads();
        }
        thr = pref_s;
        need_eq = (int)need_s;
    }
    // stable compaction: thread t owns the contiguous range [t * per, (t + 1) * per)
    int per = (T + 1023) / 1024;
    int j0 = t * per, j1 = min(T, j0 + per);
    int ngt = 0, neq = 0;
    if (kk > 0)
        for (int j = j0; j < j1; j++) {
            uint32_t u = fkey(s[j]);
            ngt += u > thr;
            neq += u == thr;
        }
    // exclusive scans of ngt and neq (two passes through cnt_s)
    __shared__ int base_gt[1024], base_eq[1024];
    cnt_s[t] = ngt;
    __syncthreads();
    for (int o = 1; o < 1024; o <<= 1) {
        int v = t >= o ? cnt_s[t - o] : 0;
        __syncthreads();
        cnt_s[t] += v;
        __syncthreads();
    }
    base_gt[t] = cnt_s[t] - ngt;
    int ngt_all = cnt_s[1023];
    __syncthreads();
    cnt_s[t] = neq;
    __syncthreads();
    for (int o = 1; o < 1024; o <<= 1) {
        int v = t >= o ? cnt_s[t - o] : 0;
        __syncthreads();
        cnt_s[t] += v;
        __syncthreads();
    }
    base_eq[t] = cnt_s[t] - neq;
    __syncthreads();
    if (mask) {
        uint8_t* mk = mask + (size_t)blockIdx.x * ldm;
        int e = base_eq[t];
        for (int j = j0; j < j1; j++) {
            uint32_t u = kk > 0 ? fkey(s[j]) : 0;
            uint8_t v = 0;
            if (kk > 0 && u > thr) v = 1;
            else if (kk > 0 && u == thr) v = e++ < need_eq;
            mk[j] = v;
        }
        return;
    }
    int* oi = out + (size_t)blockIdx.x * ldo;
    // order in the output: all "> thr" in index order, then the taken "== thr" in index order
    int g = base_gt[t], e = base_eq[t];
    for (int j = j0; j < j1 && kk > 0; j++) {
        uint32_t u = fkey(s[j]);
        const int jo = bmap ? bmap[(size_t)blockIdx.x * (T / CAND_BS) + j / CAND_BS] * CAND_BS + j % CAND_BS : j;
        if (u > thr) oi[g++] = jo;
        else if (u == thr) {
            if (e < need_eq) oi[ngt_all + e] = jo;
            e++;
        }
    }
    for (int j = kk + t; j < k; j += 1024) oi[j] = -1;
}

