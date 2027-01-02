// Flash-Next / Qwen4 kernels: QSA block selection (indexer) over the live length, one rank.
// Holds: k_idx_score_l, k_idx_sel_h (decode rows), k_idx_sel1c (prompt rows).
// A piece of kernels.cuh, included there inside namespace flash after kernels/attention_indexer.cuh; not a standalone header.
//
// [q4-idx-exact] the same scores, the same threshold and the same ascending lists as k_idx_score(_t), k_idx_local_seg1 +
// k_idx_select_seg and k_idx_sel1(s), bit for bit; what differs is how the work lies on the card:
// - the blocks split the LIVE length (from the row's position on the device), not the context's capacity, so one graph
//   serves every length and no block finds its range empty;
// - the selection asks for "every key >= the IDX_TOPB-th largest": a histogram summed over the row's blocks finds the
//   threshold's bin, the keys of that bin alone are ranked exactly.

// Scores: a thread holds JB key blocks and all R rows of its tile (R x 4 heads x JB sums), so a key's 128 values are read
// once from L2 and feed every row; the next 128-byte line of a key loads while the one before is summed.
// Per score the chain of k_idx_score: k ascending, one fused multiply-add per value, heads summed in order.
// grid (G, tiles of R rows), 256 threads. One sequence: rows t = R * blockIdx.y + r < m (kvb0: its region). Batched steps:
// tile y = sequence y, rows srow[y] .. srow[y + 1] - 1 (at most R), positions rpos[t], region rbase[t]
// K8 (FLASH_IDX_BITS=8): INT8 keys, each value widened and scaled as it is read: the chain of k_idx_score<1>, bit for bit
template <int R, int JB, int K8 = 0>
__global__ void __launch_bounds__(256) k_idx_score_l(const bf16* __restrict__ ikb, const float* __restrict__ iq,
                                                     const int* __restrict__ pos0, Plan p, int lbmax, int m,
                                                     float* __restrict__ scores, const int* __restrict__ kvb0 = nullptr,
                                                     const int* __restrict__ rpos = nullptr, const int* __restrict__ rbase = nullptr,
                                                     const int* __restrict__ srow = nullptr) { QE_IDLE_PROBE_SITE;
    __shared__ __align__(16) float qs[R * IDX_NH * IDX_HD];
    const int r0 = srow ? srow[blockIdx.y] : (int)blockIdx.y * R, tid = threadIdx.x;
    const int re = srow ? min(srow[blockIdx.y + 1], r0 + R) : min(m, r0 + R);  // the tile's rows: r0 .. re - 1
    if (r0 >= re) return;
    constexpr int KS = K8 ? IDX_K8S : IDX_HD;  // key stride (bf16 units)
    if (rbase) ikb += (size_t)(rbase[r0] / IDX_R) * KS;
    else if (kvb0) ikb += (size_t)(*kvb0 / IDX_R) * KS;
    const int p0 = rpos ? rpos[r0] : *pos0 + r0;                  // (a sequence's rows follow each other)
    const int nbgl = (p0 + re - r0) / IDX_R;                      // the tile's last row sees the most blocks
    const int nl = nbgl > IDX_TOPB ? min(lbmax, owned_upto(p, IDX_R * nbgl - 1) / IDX_R) : 0;
    const int lo = (int)((long long)nl * blockIdx.x / gridDim.x), hi = (int)((long long)nl * (blockIdx.x + 1) / gridDim.x);
    if (lo >= hi) return;
    for (int i = tid; i < R * IDX_NH * IDX_HD; i += 256) {
        const int r = i / (IDX_NH * IDX_HD);
        qs[i] = r0 + r < re ? iq[(size_t)r0 * IDX_NH * IDX_HD + i] : 0.f;
    }
    __syncthreads();
    int nlb[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
        const int nbg = (p0 + r + 1) / IDX_R;
        nlb[r] = r0 + r < re && nbg > IDX_TOPB ? owned_upto(p, IDX_R * nbg - 1) / IDX_R : 0;
    }
    if constexpr (K8 != 0) {
        uint4 nx[JB][9];  // a key: 128 values, then its scale (attention_key8.h)
        for (int b = lo + tid - 256 * JB; b < hi; b += 256 * JB) {  // (the first round only loads)
            const bool run = b >= lo;
            uint4 v[JB][9];
#pragma unroll
            for (int j = 0; j < JB; j++) {
                const int bn = b + 256 * (JB + j);  // (past the range: any key of it, its sums are dropped)
                const uint4* np = reinterpret_cast<const uint4*>(ikb + (size_t)(bn < hi ? bn : lo) * KS);
#pragma unroll
                for (int c = 0; c < 9; c++) { v[j][c] = nx[j][c]; nx[j][c] = __ldg(np + c); }
            }
            if (!run) continue;
            float acc[R][IDX_NH][JB];
#pragma unroll
            for (int r = 0; r < R; r++)
#pragma unroll
                for (int h = 0; h < IDX_NH; h++)
#pragma unroll
                    for (int j = 0; j < JB; j++) acc[r][h][j] = 0.f;
#pragma unroll
            for (int c = 0; c < IDX_HD / 16; c++)
#pragma unroll
            for (int f = 0; f < 4; f++) {
                float kk[JB][4];
#pragma unroll
                for (int j = 0; j < JB; j++) {
                    const float ksc = __uint_as_float(v[j][8].x);
                    const unsigned w = f == 0 ? v[j][c].x : f == 1 ? v[j][c].y : f == 2 ? v[j][c].z : v[j][c].w;
#pragma unroll
                    for (int e = 0; e < 4; e++) kk[j][e] = (float)((int)(w << (24 - 8 * e)) >> 24) * ksc;
                }
#pragma unroll
                for (int r = 0; r < R; r++)
#pragma unroll
                    for (int h = 0; h < IDX_NH; h++) {
                        const float4 q = *reinterpret_cast<const float4*>(qs + (r * IDX_NH + h) * IDX_HD + c * 16 + f * 4);
#pragma unroll
                        for (int j = 0; j < JB; j++) {
                            float s = acc[r][h][j];
                            s += q.x * kk[j][0];
                            s += q.y * kk[j][1];
                            s += q.z * kk[j][2];
                            s += q.w * kk[j][3];
                            acc[r][h][j] = s;
                        }
                    }
            }
#pragma unroll
            for (int r = 0; r < R; r++)
#pragma unroll
                for (int j = 0; j < JB; j++) {
                    const int lb = b + 256 * j;
                    if (lb >= hi || lb >= nlb[r]) continue;
                    float sc = 0.f;
#pragma unroll
                    for (int h = 0; h < IDX_NH; h++) sc += fmaxf(acc[r][h][j], 0.f);
                    scores[(size_t)(r0 + r) * lbmax + lb] = sc * rsqrtf((float)IDX_HD);
                }
        }
        return;
    } else {
    uint4 nx[JB][8];
#pragma unroll
    for (int j = 0; j < JB; j++) {
        const int bj = lo + tid + 256 * j;
        const uint4* np = reinterpret_cast<const uint4*>(ikb + (size_t)(bj < hi ? bj : lo) * IDX_HD);
#pragma unroll
        for (int c = 0; c < 8; c++) nx[j][c] = __ldg(np + c);
    }
    for (int b = lo + tid; b < hi; b += 256 * JB) {
        float acc[R][IDX_NH][JB];
#pragma unroll
        for (int r = 0; r < R; r++)
#pragma unroll
            for (int h = 0; h < IDX_NH; h++)
#pragma unroll
                for (int j = 0; j < JB; j++) acc[r][h][j] = 0.f;
        // a key is two 128-byte lines; the next line (of this key, then of the next round's) is on its way into registers while
        // the sums of the one before run
        uint4 v[JB][8];
#pragma unroll 1
        for (int ln = 0; ln < 2; ln++) {
#pragma unroll
            for (int j = 0; j < JB; j++) {
                const int bj = b + 256 * j, bn = bj + 256 * JB;  // (past the range: the thread's first block again, its sums are dropped)
                const uint4* np = reinterpret_cast<const uint4*>(ikb + (size_t)(ln == 0 ? (bj < hi ? bj : b) : (bn < hi ? bn : b)) * IDX_HD) + (ln == 0 ? 8 : 0);
#pragma unroll
                for (int c = 0; c < 8; c++) { v[j][c] = nx[j][c]; nx[j][c] = __ldg(np + c); }
            }
#pragma unroll
            for (int c = 0; c < 8; c++)
#pragma unroll
            for (int f = 0; f < 2; f++) {
                float kk[JB][4];
#pragma unroll
                for (int j = 0; j < JB; j++) {
                    const unsigned a = f ? v[j][c].z : v[j][c].x, d = f ? v[j][c].w : v[j][c].y;
                    kk[j][0] = __uint_as_float(a << 16); kk[j][1] = __uint_as_float(a & 0xffff0000u);
                    kk[j][2] = __uint_as_float(d << 16); kk[j][3] = __uint_as_float(d & 0xffff0000u);
                }
#pragma unroll
                for (int r = 0; r < R; r++)
#pragma unroll
                    for (int h = 0; h < IDX_NH; h++) {
                        const float4 q = *reinterpret_cast<const float4*>(qs + (r * IDX_NH + h) * IDX_HD + (ln * 8 + c) * 8 + f * 4);
#pragma unroll
                        for (int j = 0; j < JB; j++) {
                            float s = acc[r][h][j];
                            s += q.x * kk[j][0];
                            s += q.y * kk[j][1];
                            s += q.z * kk[j][2];
                            s += q.w * kk[j][3];
                            acc[r][h][j] = s;
                        }
                    }
            }
        }
#pragma unroll
        for (int r = 0; r < R; r++)
#pragma unroll
            for (int j = 0; j < JB; j++) {
                const int lb = b + 256 * j;
                if (lb >= hi || lb >= nlb[r]) continue;
                float sc = 0.f;
#pragma unroll
                for (int h = 0; h < IDX_NH; h++) sc += fmaxf(acc[r][h][j], 0.f);
                scores[(size_t)(r0 + r) * lbmax + lb] = sc * rsqrtf((float)IDX_HD);
            }
    }
    }
}

// bin of a score key: 32 bins per octave from 2^-12 to 2^20, the ends open (monotone in the key; negative scores: bin 0)
constexpr int IH_BINS = 1024, IH_LIST = 1024;
__device__ __forceinline__ int ih_bin(unsigned key) {
    return min(max((int)(key >> 18) - (0x2000 + (127 - 12) * 32), 0), IH_BINS - 1);
}
#ifdef IH_STAMP  // (tools/mb/mb_idxlive.cu only: when each stage of a block ends)
__device__ unsigned long long* g_ih_stamp;
#define IH_T(i) do { if (threadIdx.x == 0) { unsigned long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); g_ih_stamp[((blockIdx.y * gridDim.x + blockIdx.x) * 16) + (i)] = t_; } } while (0)
#else
#define IH_T(i) do { } while (0)
#endif
__device__ __forceinline__ unsigned ih_ld(const unsigned* q) {  // a word another block writes: read every time
    unsigned v;
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(q) : "memory");
    return v;
}
// device state of k_idx_sel_h per row: all zero between launches
struct IdxHist {
    unsigned hist[IH_BINS];
    unsigned arr, fill, full, done, thr, pad[3];  // blocks whose histogram is in; bin keys claimed / written; blocks through; (fallback threshold | valid in pad[0])
    unsigned list[IH_LIST];                       // keys of the threshold's bin
};
// the exact IDX_TOPB-th largest of n scores in global memory by the calling block alone (4 radix passes; the way out for
// rows whose threshold bin holds more than IH_LIST keys: ties)
__device__ unsigned ih_kth_scores(const float* sr, int n, unsigned* hist) {
    unsigned prefix = 0u, mask = 0u, k = IDX_TOPB;
    __shared__ unsigned s_digit, s_rem;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0u;
        __syncthreads();
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const unsigned kk = fkey(sr[i]);
            if ((kk & mask) == prefix) atomicAdd(&hist[(kk >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (threadIdx.x < 32) radix_digit_w(hist, k, &s_digit, &s_rem);
        __syncthreads();
        prefix |= s_digit << shift;
        mask |= 255u << shift;
        k = s_rem;
        __syncthreads();
    }
    return prefix;
}
// the r-th largest (1-based) of the n keys list[0..n) (n <= IH_LIST) whose bits above hi_bit are equal: bit by bit from the
// top, the barrier counts the keys that share the answer's bits so far and have this one. sh: n words of shared memory
__device__ __forceinline__ unsigned ih_kth_list(const unsigned* list, int n, int r, int hi_bit, unsigned* sh) {
    for (int i = threadIdx.x; i < n; i += 256) sh[i] = __ldcg(list + i);
    __syncthreads();
    const unsigned k0 = threadIdx.x < (unsigned)n ? sh[threadIdx.x] : 0u;
    const bool ok = threadIdx.x < (unsigned)n;
    unsigned thr = hi_bit >= 31 ? 0u : sh[0] >> (hi_bit + 1) << (hi_bit + 1);
    for (int b = hi_bit; b >= 0; b--) {
        const unsigned want = (thr >> b) | 1u;  // the prefix so far, then a one
        int c = __syncthreads_count(ok && (k0 >> b) == want);
        for (int i = 256; i < n; i += 256) {
            const int j = i + threadIdx.x;
            c += __syncthreads_count(j < n && (sh[j] >> b) == want);
        }
        if (c >= r) thr |= 1u << b; else r -= c;
    }
    __syncthreads();
    return thr;
}
// Selection of decode rows: grid (G, rows), 256 threads, dynamic shared memory: the block's keys, ih_smem(lbmax, G).
// Every block of a row waits for the others (three meetings), so the grid must fit the card's resident blocks (the caller
// checks). st[rows]: IdxHist, zero before the first launch, left zero. cnt[rows][G]: counts, zero before and after.
constexpr size_t ih_smem(int lbmax, int g) { return ((size_t)(lbmax + g - 1) / g + 8) * 4; }
__global__ void __launch_bounds__(256) k_idx_sel_h(const float* __restrict__ scores, const int* __restrict__ pos0, Plan p, int lbmax,
                                                   const __grid_constant__ Xchg xc, int* __restrict__ sel, int* __restrict__ nsel,
                                                   IdxHist* __restrict__ st, unsigned* __restrict__ cnt,
                                                   const int* __restrict__ rpos = nullptr) { QE_IDLE_PROBE_SITE;
    extern __shared__ unsigned keys[];
    __shared__ __align__(16) unsigned hist[IH_BINS];
    __shared__ unsigned ws[8];
    __shared__ int s_a, s_b, s_c;
    const int x = blockIdx.x, G = gridDim.x, t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    IH_T(0);
    const int pos = rpos ? rpos[t] : *pos0 + t, nbg = (pos + 1) / IDX_R;
    if (nbg > IDX_TOPB) {
        const float* sr = scores + (size_t)t * lbmax;
        IdxHist& H_ = st[t];
        unsigned* ct = cnt + (size_t)t * G;
        const int nlb = min(lbmax, owned_upto(p, IDX_R * nbg - 1) / IDX_R);
        const int lo = (int)((long long)nlb * x / G), n = (int)((long long)nlb * (x + 1) / G) - lo;
        unsigned thr = 0u;  // (<= IDX_TOPB blocks: every block passes)
#pragma unroll
        for (int i = 0; i < IH_BINS / 1024; i++) reinterpret_cast<uint4*>(hist)[tid + 256 * i] = make_uint4(0u, 0u, 0u, 0u);
        for (int i = tid; i < n; i += 256) keys[i] = fkey(sr[lo + i]);
        __syncthreads();
        IH_T(1);
        if (nlb > IDX_TOPB) {
            for (int i = tid; i < n; i += 256) atomicAdd(&hist[ih_bin(keys[i])], 1u);
            __syncthreads();
            IH_T(2);
            for (int i = tid; i < IH_BINS; i += 256) if (hist[i]) atomicAdd(&H_.hist[i], hist[i]);
            __threadfence();
            __syncthreads();
            IH_T(3);
            if (tid == 0) {
                __threadfence();  // (every thread's sums, seen at the barrier, before the arrival)
                atomicAdd(&H_.arr, 1u);
                while (ih_ld(&H_.arr) != (unsigned)G) qe_wsleep(20);
                __threadfence();
            }
            __syncthreads();
            IH_T(4);
            // the row's histogram: the bin where the count from the top reaches IDX_TOPB
            const uint4 hv = __ldcg(reinterpret_cast<const uint4*>(H_.hist) + (255 - tid));  // (thread 0: the top four bins)
            const unsigned c4 = hv.x + hv.y + hv.z + hv.w;
            unsigned inc = c4;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) { const unsigned v = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += v; }
            if (lane == 31) ws[wid] = inc;
            __syncthreads();
            unsigned before = 0u;
            for (int w = 0; w < wid; w++) before += ws[w];
            const unsigned hi_ = before + inc, lo_ = hi_ - c4;
            if (lo_ < (unsigned)IDX_TOPB && hi_ >= (unsigned)IDX_TOPB) {
                const unsigned hb[4] = {hv.w, hv.z, hv.y, hv.x};
                unsigned a = lo_;
                int b = 0;
                while (a + hb[b] < (unsigned)IDX_TOPB) a += hb[b++];
                s_a = (255 - tid) * 4 + 3 - b;  // the bin
                s_b = IDX_TOPB - (int)a;        // rank inside it
                s_c = (int)hb[b];               // its keys
            }
            __syncthreads();
            const int bin = s_a, r = s_b, nb = s_c;
            __syncthreads();
            IH_T(5);
            if (nb <= IH_LIST) {
                // the bin's keys of every block into one list
                int mine = 0;
                for (int i = tid; i < n; i += 256) mine += ih_bin(keys[i]) == bin;
                if (mine) {
                    int at = (int)atomicAdd(&H_.fill, (unsigned)mine);
                    for (int i = tid; i < n; i += 256) if (ih_bin(keys[i]) == bin) H_.list[at++] = keys[i];
                    __threadfence();
                    atomicAdd(&H_.full, (unsigned)mine);
                }
                if (tid == 0) {
                    while (ih_ld(&H_.full) != (unsigned)nb) qe_wsleep(20);
                    __threadfence();
                }
                __syncthreads();
                IH_T(6);
                thr = ih_kth_list(H_.list, nb, r, bin == 0 || bin == IH_BINS - 1 ? 31 : 17, hist);
            } else {  // ties: block 0 ranks the whole row, the others wait
                if (x == 0) {
                    const unsigned v = ih_kth_scores(sr, nlb, hist);
                    if (tid == 0) { H_.thr = v; __threadfence(); atomicExch(&H_.pad[0], 1u); }
                    __syncthreads();
                    thr = v;
                } else {
                    if (tid == 0) {
                        while (ih_ld(&H_.pad[0]) == 0u) qe_wsleep(32);
                        __threadfence();
                        s_a = (int)__ldcg(&H_.thr);
                    }
                    __syncthreads();
                    thr = (unsigned)s_a;
                }
            }
        }
        IH_T(7);
        // this block's selected keys, its place behind the lower blocks', the ascending list
        int c = 0;
        for (int i = tid; i < n; i += 256) c += keys[i] >= thr;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
        __syncthreads();
        if (lane == 0) ws[wid] = (unsigned)c;
        __syncthreads();
        unsigned tot = 0u;
#pragma unroll
        for (int w = 0; w < 8; w++) tot += ws[w];
        if (tid == 0) atomicExch(ct + x, tot + 1u);
        unsigned bs = 0u;
        for (int q = tid; q < x; q += 256) {
            unsigned v;
            while ((v = ih_ld(ct + q)) == 0u) qe_wsleep(20);
            bs += v - 1u;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) bs += __shfl_xor_sync(0xffffffffu, bs, o);
        __syncthreads();
        if (lane == 0) ws[wid] = bs;
        __syncthreads();
        IH_T(8);
        unsigned run = 0u;
#pragma unroll
        for (int w = 0; w < 8; w++) run += ws[w];
        const unsigned base0 = run;
        for (int b0 = 0; b0 < n && run - base0 < tot; b0 += 256) {
            const int i = b0 + tid;
            const bool f = i < n && keys[i] >= thr;
            const unsigned bal = __ballot_sync(0xffffffffu, f);
            __syncthreads();
            if (lane == 0) ws[wid] = (unsigned)__popc(bal);
            __syncthreads();
            unsigned b = run, all = 0u;
#pragma unroll
            for (int w = 0; w < 8; w++) { if (w < wid) b += ws[w]; all += ws[w]; }
            if (f) {
                const unsigned j = b + __popc(bal & ((1u << lane) - 1u));
                if (j < (unsigned)lbmax) sel[(size_t)t * lbmax + j] = lo + i;
            }
            run += all;
        }
        IH_T(9);
        if (x == G - 1 && tid == 0) nsel[t] = min((int)(base0 + tot), lbmax);
        // the row's last block leaves the state as it found it
        __threadfence();
        __syncthreads();
        if (tid == 0) s_a = atomicAdd(&H_.done, 1u) == (unsigned)(G - 1);
        __syncthreads();
        if (s_a) {
            reinterpret_cast<uint4*>(H_.hist)[tid] = make_uint4(0u, 0u, 0u, 0u);
            if (tid == 0) { H_.arr = H_.fill = H_.full = H_.done = 0u; H_.pad[0] = 0u; }
            for (int q = tid; q < G; q += 256) ct[q] = 0u;
        }
    } else if (x == 0 && tid == 0) {
        nsel[t] = -1;  // no selection: every visible key
    }
    __syncthreads();
    IH_T(10);
    if (tid == 0) {  // the exchange counter as k_idx_select (seq + 1 once per launch)
        const unsigned s0 = *xc.seq + 1;
        __threadfence();
        if (atomicAdd(xc.done, 1u) == gridDim.x * gridDim.y - 1) {
            *xc.done = 0;
            *xc.seq = s0;
            __threadfence();
        }
    }
}

// Prompt rows (one block per row): the scores read once. Keys >= T go into an ordered shared-memory list (key, block); when
// it is full, T rises to the IDX_TOPB-th largest of the list (that many keys are >= T, so the row's threshold is, too) and
// the list shrinks to the keys >= T. At the end the list's IDX_TOPB-th largest is the row's. A list that ties keep full:
// the four passes of k_idx_sel1 (ih_kth_scores). Same threshold and list as k_idx_sel1(s). 1024 threads, IC_CAP entries
constexpr int IC_CAP = 10240, IC_RND = 4096;  // entries of the list; blocks read per round
constexpr size_t IC_SMEM = (size_t)IC_CAP * 8;
__global__ void __launch_bounds__(1024) k_idx_sel1c(const float* __restrict__ scores, const int* __restrict__ pos0, Plan p, int lbmax,
                                                    const __grid_constant__ Xchg xc, int* __restrict__ sel, int* __restrict__ nsel) { QE_IDLE_PROBE_SITE;
    extern __shared__ unsigned lk[];  // [IC_CAP] keys, then [IC_CAP] blocks
    __shared__ unsigned hist[256];
    __shared__ int wc[33];
    unsigned* const li = lk + IC_CAP;
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int pos = *pos0 + t, nbg = (pos + 1) / IDX_R;
    if (nbg > IDX_TOPB) {
        const float* sr = scores + (size_t)t * lbmax;
        const int nlb = min(lbmax, owned_upto(p, IDX_R * nbg - 1) / IDX_R);
        // places of this thread's c entries behind those of the lower threads; returns the first, total in wc[32]
        auto place = [&](int c) {
            int s = c;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, s, o); if (lane >= o) s += v; }
            __syncthreads();
            if (lane == 31) wc[wid] = s;
            __syncthreads();
            // warps' totals -> their starts, by warp 0
            if (wid == 0) {
                const int own = wc[lane];
                int a = own;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, a, o); if (lane >= o) a += v; }
                if (lane == 31) wc[32] = a;
                wc[lane] = a - own;
            }
            __syncthreads();
            return wc[wid] + s - c;
        };
        int n = 0;          // entries in the list
        unsigned T = 0u;    // every key of the row's selection is >= T
        bool over = false;  // ties: the list cannot shrink
        uint4 nx = make_uint4(0u, 0u, 0u, 0u);
        // thread tid reads blocks 4 tid .. 4 tid + 3 of a round; the next round's load is in flight while this one is placed
        auto ld = [&](int b0) {
            const int i = b0 + 4 * tid;
            return i < nlb ? __ldcg(reinterpret_cast<const uint4*>(sr + i)) : make_uint4(0u, 0u, 0u, 0u);
        };
        nx = ld(0);
        for (int b0 = 0; b0 < nlb && !over; b0 += IC_RND) {
            const uint4 v = nx;
            nx = ld(b0 + IC_RND);
            const float fv[4] = {__uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z), __uint_as_float(v.w)};
            unsigned k[4];
            bool f[4];
            int c = 0;
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int i = b0 + 4 * tid + e;
                k[e] = fkey(fv[e]);
                f[e] = i < nlb && k[e] >= T;
                c += f[e];
            }
            int at = n + place(c);
            const int add = wc[32];
            __syncthreads();
#pragma unroll
            for (int e = 0; e < 4; e++)
                if (f[e]) { lk[at] = k[e]; li[at] = b0 + 4 * tid + e; at++; }
            n += add;
            if (n > IC_CAP - IC_RND && b0 + IC_RND < nlb) {  // the next round may not fit: raise T, keep the keys >= T
                __syncthreads();
                T = radix_kth(lk, n, IDX_TOPB, hist);
                int kept = 0;
                for (int c0 = 0; c0 < n; c0 += 1024) {
                    const int i = c0 + tid;
                    const unsigned kk = i < n ? lk[i] : 0u, bb = i < n ? li[i] : 0u;
                    const bool g = i < n && kk >= T;
                    const int q = kept + place(g);  // (q <= i, and every entry of this round was read)
                    const int a = wc[32];
                    __syncthreads();
                    if (g) { lk[q] = kk; li[q] = bb; }
                    kept += a;
                    __syncthreads();
                }
                n = kept;
                over = n > IC_CAP - IC_RND;
            }
        }
        __syncthreads();
        int tot = 0;
        if (!over) {
            const unsigned thr = nlb > IDX_TOPB ? radix_kth(lk, n, IDX_TOPB, hist) : 0u;
            for (int c0 = 0; c0 < n; c0 += 1024) {
                const int i = c0 + tid;
                const bool g = i < n && lk[i] >= thr;
                const int q = tot + place(g);
                const int a = wc[32];
                __syncthreads();
                if (g && q < lbmax) sel[(size_t)t * lbmax + q] = (int)li[i];
                tot += a;
            }
        } else {
            const unsigned thr = ih_kth_scores(sr, nlb, hist);
            for (int c0 = 0; c0 < nlb; c0 += 1024) {
                const int i = c0 + tid;
                const bool g = i < nlb && fkey(sr[i]) >= thr;
                const int q = tot + place(g);
                const int a = wc[32];
                __syncthreads();
                if (g && q < lbmax) sel[(size_t)t * lbmax + q] = i;
                tot += a;
            }
        }
        if (tid == 0) nsel[t] = min(tot, lbmax);
    } else if (tid == 0) {
        nsel[t] = -1;
    }
    if (tid == 0) {  // the exchange counter as k_idx_select (seq + 1 once per launch)
        const unsigned s = *xc.seq + 1;
        __threadfence();
        if (atomicAdd(xc.done, 1u) == gridDim.x - 1) {
            *xc.done = 0;
            *xc.seq = s;
            __threadfence();
        }
    }
}
