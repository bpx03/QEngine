// DSV4 kernels: MoE router.
// Holds: k_route, warp_max64, topk_keys, k_route_pub, g_rpq_off, route_pub_grid.
// Piece of kernels.cuh (R5 split), included in namespace dsv4 after kernels/attention_indexer.cuh; not standalone.
// ---------------------------------------------------------------- router

// logits [n][384] -> ids [n][6] (top-6 of sqrt(softplus) + bias, descending), w [n][6] = s / sum * 1.5;
// warp per row
// slot / margin (R7 cache-aware routing, decode): a chosen expert without a VRAM slot (slot[e] < 0) is replaced by the
// best resident expert not chosen yet if its choice score (score + bias) is within `margin` of the chosen one's
__global__ void k_route(const float* logits, const float* bias, int n, int* ids, float* w, const int* slot = nullptr,
                        float margin = -1.f, const int* dslot = nullptr, float dropw = 0.f, const uint8_t* img = nullptr, const float* bias_img = nullptr) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (i >= n) return;
    if (img && img[i]) bias = bias_img;   // [dsv4-images] positions of an image choose their experts with a bias of their own (the vendor's bias_vl)
    float sv[NE / 32], cv[NE / 32];
    for (int j = 0; j < NE / 32; j++) {
        int e = j * 32 + lane;
        sv[j] = sqrtf(softplusf_(logits[(size_t)i * NE + e]));
        cv[j] = sv[j] + bias[e];
    }
    int sel[TOPK];
    float ss[TOPK], cs[TOPK], sum = 0.f;
    for (int k = 0; k < TOPK; k++) {
        float best = -INFINITY;
        int be = 1 << 30;
        for (int j = 0; j < NE / 32; j++) {
            int e = j * 32 + lane;
            if (cv[j] > best || (cv[j] == best && e < be)) {
                best = cv[j];
                be = e;
            }
        }
        for (int o = 16; o; o >>= 1) {
            float ob = __shfl_xor_sync(0xffffffffu, best, o);
            int oe = __shfl_xor_sync(0xffffffffu, be, o);
            if (ob > best || (ob == best && oe < be)) {
                best = ob;
                be = oe;
            }
        }
        if (be >= NE) {   // review r8 L1: NaN / -inf logits row: a valid id (k), weight from sv (no out-of-bounds reads)
            be = k;
            best = -INFINITY;
        }
        sel[k] = be;
        cs[k] = best;
        int jj = be / 32;
        float sc = __shfl_sync(0xffffffffu, sv[jj], be & 31);
        ss[k] = sc;
        if ((be & 31) == lane) cv[jj] = -INFINITY;
    }
    if (slot && margin >= 0.f) {
        margin = fminf(margin, 1e30f);   // review r7 L9: +inf would let an already chosen (-inf) expert through
        bool res[NE / 32];   // resident: an FP4 slot, or a cb3 pool slot (review r7 L7)
        for (int j = 0; j < NE / 32; j++) res[j] = slot[j * 32 + lane] >= 0 || (dslot && dslot[j * 32 + lane] >= 0);
        for (int k = 0; k < TOPK; k++) {
            if (sel[k] >= NE) continue;   // review r7 L9: degenerate (all NaN / -inf) row
            if (slot[sel[k]] >= 0 || (dslot && dslot[sel[k]] >= 0)) continue;
            float best = -INFINITY;
            int be = 1 << 30;
            for (int j = 0; j < NE / 32; j++) {
                int e = j * 32 + lane;
                if (res[j] && (cv[j] > best || (cv[j] == best && e < be))) {
                    best = cv[j];
                    be = e;
                }
            }
            for (int o = 16; o; o >>= 1) {
                float ob = __shfl_xor_sync(0xffffffffu, best, o);
                int oe = __shfl_xor_sync(0xffffffffu, be, o);
                if (ob > best || (ob == best && oe < be)) {
                    best = ob;
                    be = oe;
                }
            }
            if (be >= NE || best < cs[k] - margin) continue;
            sel[k] = be;
            int jj = be / 32;
            ss[k] = __shfl_sync(0xffffffffu, sv[jj], be & 31);
            if ((be & 31) == lane) cv[jj] = -INFINITY;
        }
    }
    for (int k = 0; k < TOPK; k++) sum += ss[k];
    if (lane == 0) {
        float wk[TOPK];
        for (int k = 0; k < TOPK; k++) wk[k] = ss[k] / (sum + 1e-20f) * RSF;
        if (dropw > 0.f && wk[5] < dropw) {   // R8 adaptive top-k: the 6th (then the 5th) choice left out (weight 0)
            wk[5] = 0.f;
            if (wk[4] < dropw) wk[4] = 0.f;
        }
        for (int k = 0; k < TOPK; k++) {
            ids[i * TOPK + k] = sel[k];
            w[i * TOPK + k] = wk[k];
        }
    }
}

// R10: the decode routing tail in one launch (rows n <= MAXR) instead of k_route + q_fp8 + a D2H copy + k_flag.
// Blocks 0 .. n-1: routing of row i with 384 threads: the rank of every expert under the total order (choice score
// desc, id asc) is counted directly, which selects exactly what k_route's six argmax rounds select (same values, same
// tie rule); cache-aware swaps take the residents in the same order; weights summed in the same order (bit-identical).
// Blocks n ..: q_fp8 of x (as k_q_fp8). Each output goes to the device pointer and, when given, the host-mapped one
// (the CPU lane reads it there: no copy). The last block to finish raises flag = seq after a system fence.
__device__ __forceinline__ unsigned long long warp_max64(unsigned long long v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        unsigned long long w = __shfl_xor_sync(0xffffffffu, v, o);
        v = w > v ? w : v;
    }
    return v;
}
// top TOPK keys of a block's 384 keys (one per thread, 0 = none) -> out[0..TOPK) in order (0 = none); keys unique
__device__ __forceinline__ void topk_keys(unsigned long long key, unsigned long long* s_w, unsigned long long* out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    unsigned long long kk = key;
    for (int r = 0; r < TOPK; r++) {   // warp-local top 6
        const unsigned long long m = warp_max64(kk);
        if (lane == 0) s_w[warp * TOPK + r] = m;
        if (kk == m) kk = 0;
    }
    __syncthreads();
    if (warp == 0) {   // the global top 6 is among the 12 x 6 local ones
        unsigned long long a = s_w[lane], b = s_w[lane + 32], c = lane + 64 < 12 * TOPK ? s_w[lane + 64] : 0ull;
        for (int r = 0; r < TOPK; r++) {
            unsigned long long l = a > b ? a : b;
            l = l > c ? l : c;
            const unsigned long long m = warp_max64(l);
            if (lane == 0) out[r] = m;
            if (a == m) a = 0;
            if (b == m) b = 0;
            if (c == m) c = 0;
        }
    }
    __syncthreads();
}
__global__ void __launch_bounds__(384) k_route_pub(const float* logits, const float* bias, int n, const float* x,
                                                   int* ids_d, float* w_d, float* xq_d, int* ids_h, float* w_h,
                                                   float* xq_h, int* counter, volatile int* flag, int seq,
                                                   const int* slot, float margin, const int* dslot, float dropw,
                                                   int x16 = 0, const int* early = nullptr, int* edls = nullptr,
                                                   volatile int* edec = nullptr) {
    __shared__ float s_cv[NE], s_sv[NE];
    __shared__ unsigned long long s_w[12 * TOPK], s_top[TOPK], s_res[TOPK];
    if ((int)blockIdx.x < n) {
        const int i = blockIdx.x, e = threadIdx.x;
        const float sv = sqrtf(softplusf_(logits[(size_t)i * NE + e]));
        const float cv = sv + bias[e];
        s_cv[e] = cv;
        s_sv[e] = sv;
        // order key (score desc, id asc; -0 as +0, NaN last): orderable float bits, then NE - id (keys >= 1, unique)
        const float c0 = cv + 0.f;
        unsigned u = __float_as_uint(c0);
        u = c0 != c0 ? 0u : (u & 0x80000000u) ? ~u : (u | 0x80000000u);
        const unsigned long long key = ((unsigned long long)u << 32) | (unsigned)(NE - e);
        topk_keys(key, s_w, s_top);   // (syncs: s_cv / s_sv visible after it)
        const bool car = slot && margin >= 0.f;
        if (car) {   // the best residents outside the initial choice, in the same order
            bool chosen = false;
            for (int k = 0; k < TOPK; k++) chosen |= s_top[k] == key;
            const bool cand = !chosen && (slot[e] >= 0 || (dslot && dslot[e] >= 0));
            topk_keys(cand ? key : 0ull, s_w, s_res);
        }
        if (e == 0) {
            int sel[TOPK];
            float ss[TOPK], cs[TOPK], sum = 0.f;
            for (int k = 0; k < TOPK; k++) {
                sel[k] = NE - (int)(s_top[k] & 0xFFFFu);
                cs[k] = s_cv[sel[k]];
                ss[k] = s_sv[sel[k]];
            }
            if (car) {
                const float mg = fminf(margin, 1e30f);
                int pnext = 0;
                for (int k = 0; k < TOPK; k++) {
                    if (slot[sel[k]] >= 0 || (dslot && dslot[sel[k]] >= 0)) continue;
                    if (pnext >= TOPK || s_res[pnext] == 0ull) continue;
                    const int be = NE - (int)(s_res[pnext] & 0xFFFFu);
                    if (s_cv[be] < cs[k] - mg) continue;
                    sel[k] = be;
                    ss[k] = s_sv[be];
                    pnext++;
                }
            }
            for (int k = 0; k < TOPK; k++) sum += ss[k];
            float wk[TOPK];
            for (int k = 0; k < TOPK; k++) wk[k] = ss[k] / (sum + 1e-20f) * RSF;
            if (dropw > 0.f && wk[5] < dropw) {
                wk[5] = 0.f;
                if (wk[4] < dropw) wk[4] = 0.f;
            }
            for (int k = 0; k < TOPK; k++) {
                if (ids_d) ids_d[i * TOPK + k] = sel[k];
                if (w_d) w_d[i * TOPK + k] = wk[k];
                if (ids_h) ((volatile int*)ids_h)[i * TOPK + k] = sel[k];
                if (w_h) ((volatile float*)w_h)[i * TOPK + k] = wk[k];
            }
        }
    } else {
        // [dsv4-dec2-rpq] the q_fp8 blocks loop over the 32-value groups (grid-stride over the q blocks): fewer blocks,
        // so fewer system fences below (86 of them cost 10 us quiet, ~54 us while the CPU streams DRAM)
        const int lane = threadIdx.x & 31, nqb = (int)gridDim.x - n;
        for (int gw = ((int)blockIdx.x - n) * (384 / 32) + (threadIdx.x >> 5); gw < n * (D / 32); gw += nqb * (384 / 32)) {
            const int r = gw / (D / 32), b = gw % (D / 32);
            float v = x[(size_t)r * D + b * 32 + lane];
            float am = fmaxf(warp_max(fabsf(v)), 1e-4f);
            float sc = pow2ceil_f(am * (1.f / 448.f));
            float y = e4m3_rne(fminf(fmaxf(v / sc, -448.f), 448.f)) * sc;
            xq_d[(size_t)r * D + b * 32 + lane] = y;
            if (xq_h) {   // R20 [dsv4-r20-xh16]: x16 = bf16 to the host (exact for e4m3 x 2^k), half the mapped bytes
                if (x16) ((volatile unsigned short*)xq_h)[(size_t)r * D + b * 32 + lane] = (unsigned short)(__float_as_uint(y) >> 16);
                else ((volatile float*)xq_h)[(size_t)r * D + b * 32 + lane] = y;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        if (atomicAdd(counter, 1) == (int)gridDim.x - 1) {
            *counter = 0;
            if (edec) {   // dsv4-fut [dsv4-fut-early]: the early copy landed for this pass -> the expert is resident (owner
                // table, read by the MoE kernels after this one in stream order); the decision goes to the host with the flag
                const volatile int* ev = early;
                int took = 0;
                if (ev[2] == seq) {
                    __threadfence();
                    edls[ev[0]] = ev[1];
                    took = 1;
                }
                edec[1] = took;
                edec[0] = seq;
            }
            __threadfence_system();
            *flag = seq;
            __threadfence_system();
        }
    }
}
// grid of k_route_pub for n rows (with the q_fp8 blocks when x is given)
// [dsv4-dec2-rpq]: at most RPQ_B q_fp8 blocks (DSV4_NORPQ=1: one per 12 groups, as before; same values either way)
constexpr int RPQ_B = 6;
static const bool g_rpq_off = getenv("DSV4_NORPQ") != nullptr;
inline unsigned route_pub_grid(int n, bool xq) {
    const int qb = (n * (D / 32) + 11) / 12;
    return (unsigned)(n + (xq ? (g_rpq_off ? qb : std::min(qb, RPQ_B)) : 0));
}

