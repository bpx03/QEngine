// Inkling engine: exact two-stage head (screen, rescore). Lines 3613-3970 of src/inkling/ink.cu before the split.
// Holds: HeadArgs, row_filt, f2ord, ord2f, head_cap, gumbel, row_samp, scr_pair, k_head_screen, head_rowdot12, b_head_rescore, k_head_rescore and more (each top-level name is in the piece).
// A piece of engine.cu, included there inside namespace ink after moe_dn8.cuh; not a standalone header.
// ---- exact two-stage head ([ink-head2], user decision 2026-11-22; kernels from branch inkling-exp12,
// tools/inkling_exp12/exp12_kernels.cuh): an 8-bit screen plane bounds every logit, the rows that can reach the
// maximum are rescored with the exact G15 rows (bit-identical logit), so the token equals the full head's argmax.
constexpr int HEAD_K = 2304;
struct HeadArgs {
    const uint8_t* scr;    // [N][2304] screen plane
    const uint8_t* seb;    // [N] eb per row
    const bf16* x;         // head input (the port's FINB row)
    int N;
    float* hi;             // [N] upper ends (score scale)
    unsigned* thr;         // ordered largest lower end (0 = none)
    // exact rows: G15 planes of the head
    const uint4* sm;
    const uint32_t* idx;
    const uint4* meta;
    const bf16* fb;
    unsigned long long* best;   // (ordered score << 32) | ~row
    unsigned* done;
    unsigned* ncand;            // candidates of the current step (reset by the last block)
    int* arg;                   // token out
    int* ncand_out;             // candidate count out (statistics)
    // sampling
    float invT;
    uint32_t seed;
    const int* step;
    // [ink-srv-samp] per-row sampling (row steps, the plain step: row 0): rT[j] = 1 / temperature (0: greedy), rS[j] the
    // row's seed, rP[j] its position (the Gumbel noise of a row = g(seed, position, vocab row): batch == alone and
    // verify == plain for the same seed); null: every row greedy
    const float* rT = nullptr;
    const unsigned* rS = nullptr;
    const int* rP = nullptr;
    int r0 = 0;                          // [ink-tp-dec1] vocab row of local row 0 (a rank's rows [r0, r0 + N))
    unsigned long long* bkey = nullptr;  // [ink-tp-dec1] the rank's best key (global row) for the argmax over ranks
    // [ink-samp-dev] filtered rows (rK[j] & 0xff = list size K > 0, with rT[j] > 0): top_k / top_p / min_p of row j
    // (rK[j] & FK_CERT: no user top_k, the min_p set must fit in the K-list). Screens give raw bounds and write the
    // lower ends (lo + j N); fc + 16 j = the row's counters; flist + j FCAP the rescored candidates (key = ordered
    // exact logit << 32 | ~global row)
    const int* rK = nullptr;
    const float* rTP = nullptr;
    const float* rMP = nullptr;
    float* lo = nullptr;
    unsigned* fc = nullptr;
    unsigned* fhist = nullptr;
    unsigned long long* flist = nullptr;
    double* ftail = nullptr;   // [ink-samp-dev] FK_ZT rows: sum over the non-candidates of exp((cap(hi) - cap(thr)) / T)
    int fmode = 0;   // [ink-samp-dev] rescore of filtered rows: 0 = rows with hi >= fc[1] (final list), 1 = round A: rows
                     // with lo >= fc[1] (>= K rows; their K-th exact logit is the tighter threshold of round B)
};
// [ink-samp-dev] filtered sampling limits: list size, candidate list cap per row, histogram bins of the threshold passes
constexpr int FK_MAX = 64, FK_CERT = 0x100, FK_ZT = 0x200, FCAP = 65536, FHB = 2048;
constexpr int FLOC_W = FK_MAX + 2;   // local list words per row: header, K keys, tail bound (double bits)
// fc counters per row: 0 candidates, 1 candidate threshold (ordered lower edge), 2 blocks done, 3 pass-1 bin,
// 4 rows above that bin, 5 list size after the select (statistics), 6 fallbacks (statistics)
__device__ __forceinline__ int row_filt(const HeadArgs& h, int j) {
    if (!h.rK || !h.rT || !(h.rT[j] > 0.f)) return 0;
    return h.rK[j] & 0xff;
}
__device__ __forceinline__ unsigned f2ord(float f) {
    const unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float ord2f(unsigned o) { return __uint_as_float((o & 0x80000000u) ? (o & 0x7fffffffu) : ~o); }
__device__ __forceinline__ float head_cap(float z) { return 30.f * tanhf(z * (1.f / 30.f)); }
__device__ __forceinline__ float gumbel(uint32_t seed, int step, int row);
// [ink-srv-samp] row j of a step samples: its 1 / T, seed and position
__device__ __forceinline__ bool row_samp(const HeadArgs& h, int j, float& iT, uint32_t& sd, int& st) {
    if (!h.rT) return false;
    if (h.rK && (h.rK[j] & 0xff)) return false;   // [ink-samp-dev] a filtered row: raw bounds (its own path)
    iT = h.rT[j];
    if (!(iT > 0.f)) return false;
    sd = h.rS[j];
    st = h.rP[j];
    return true;
}
__device__ __forceinline__ float gumbel(uint32_t seed, int step, int row) {
    uint32_t h = seed ^ (uint32_t)step * 0x9E3779B9u ^ (uint32_t)row * 0x85EBCA6Bu;
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
    const float u = ((h >> 9) + 0.5f) * (1.f / 8388608.f);   // 23 bits: (0, 1) exactly, never 1.0
    return -logf(-logf(u));
}
// one screen pair (bytes 2k, 2k+1 of a word) -> bf16 pair word
template <int k>
__device__ __forceinline__ uint32_t scr_pair(uint32_t w, uint32_t EB) {
    const uint32_t x2 = __byte_perm(w, 0u, k ? 0x4342 : 0x4140);
    return ((x2 << 4) & 0x07f007f0u) + ((x2 << 8) & 0x80008000u) + EB;
}
template <bool SAMP>
__global__ void __launch_bounds__(256) k_head_screen(const __grid_constant__ HeadArgs h) {
    constexpr int NCH = 2 * HEAD_K / 512;   // 9 chunks of 16 B per lane per 2 rows
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int g = blockIdx.x * 8 + w;
    const bool live = 2 * g < h.N;
    uint4 wv[NCH], xa[NCH], xb[NCH];
    uint32_t ebw = 0;
    if (live) {
        const uint8_t* base = h.scr + (size_t)g * 2 * HEAD_K;
#pragma unroll
        for (int c = 0; c < NCH; c++) wv[c] = *(const uint4*)(base + (c * 32 + lane) * 16);
        ebw = *(const uint16_t*)(h.seb + 2 * g);
    }
#pragma unroll
    for (int c = 0; c < NCH; c++) {
        const int j = c * 32 + lane;
        const int xi = (j < 144 ? j : j - 144) * 16;
        xa[c] = *(const uint4*)(h.x + xi);
        xb[c] = *(const uint4*)(h.x + xi + 8);
    }
    const uint32_t e0 = ebw & 0xff, e1 = ebw >> 8;
    const uint32_t EB0 = (e0 << 7) | (e0 << 23), EB1 = (e1 << 7) | (e1 << 23);
    float s0 = 0.f, a0 = 0.f, s1 = 0.f, a1 = 0.f, x1 = 0.f;
#pragma unroll
    for (int c = 0; c < NCH; c++) {
        const bool r1 = c * 32 + lane >= 144;   // c < 4: row 0, c > 4: row 1, c == 4: lanes 16-31 row 1
        const uint32_t EB = r1 ? EB1 : EB0;
        const uint32_t ww[4] = {wv[c].x, wv[c].y, wv[c].z, wv[c].w};
        const uint32_t xx[8] = {xa[c].x, xa[c].y, xa[c].z, xa[c].w, xb[c].x, xb[c].y, xb[c].z, xb[c].w};
        float s = 0.f, a = 0.f, xs = 0.f;
#pragma unroll
        for (int q = 0; q < 4; q++) {
#pragma unroll
            for (int k = 0; k < 2; k++) {
                const uint32_t p = k ? scr_pair<1>(ww[q], EB) : scr_pair<0>(ww[q], EB);
                const uint32_t xw = xx[2 * q + k];
                const float wl = __uint_as_float(p << 16), wh = __uint_as_float(p & 0xffff0000u);
                const float xl = __uint_as_float(xw << 16), xh = __uint_as_float(xw & 0xffff0000u);
                s = fmaf(wl, xl, s);
                s = fmaf(wh, xh, s);
                a = fmaf(fabsf(wl), fabsf(xl), a);
                a = fmaf(fabsf(wh), fabsf(xh), a);
                xs += fabsf(xl) + fabsf(xh);
            }
        }
        if (r1) { s1 += s; a1 += a; }
        else { s0 += s; a0 += a; x1 += xs; }
    }
    s0 = warp_sum(s0); a0 = warp_sum(a0); s1 = warp_sum(s1); a1 = warp_sum(a1); x1 = warp_sum(x1);
    constexpr float EPS = 1.f / 16 + 1.f / 1024, XM = 1.f + 1.f / 1024;
    const float B0 = a0 * EPS + __uint_as_float(e0 << 23) * x1 * XM;
    const float B1 = a1 * EPS + __uint_as_float(e1 << 23) * x1 * XM;
    float lo0 = s0 - B0, hi0 = s0 + B0, lo1 = s1 - B1, hi1 = s1 + B1;
    float iT_ = 0.f;
    uint32_t sd_ = 0;
    int st_ = 0;
    if (SAMP) {
        iT_ = h.invT;
        sd_ = h.seed;
        st_ = *h.step;
    }
    if (SAMP || row_samp(h, 0, iT_, sd_, st_)) {
        const float g0 = gumbel(sd_, st_, h.r0 + 2 * g), g1 = gumbel(sd_, st_, h.r0 + 2 * g + 1);
        auto tr = [&](float z, float gg, float sgn) {
            const float v = head_cap(z) * iT_ + gg;
            return v + sgn * (1e-5f * (30.f * iT_ + fabsf(gg)) + 1e-6f);
        };
        lo0 = tr(lo0, g0, -1.f); hi0 = tr(hi0, g0, 1.f); lo1 = tr(lo1, g1, -1.f); hi1 = tr(hi1, g1, 1.f);
    }
    __shared__ unsigned bl[8];
    if (lane == 0) {
        unsigned m = 0;
        if (live) {
            const bool fl = !SAMP && h.lo && row_filt(h, 0);   // [ink-samp-dev] the raw lower ends of a filtered row
            h.hi[2 * g] = hi0;
            if (fl) h.lo[2 * g] = lo0;
            m = f2ord(lo0);
            if (2 * g + 1 < h.N) {
                h.hi[2 * g + 1] = hi1;
                if (fl) h.lo[2 * g + 1] = lo1;
                m = max(m, f2ord(lo1));
            }
        }
        bl[w] = m;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned m = bl[0];
        for (int j = 1; j < 8; j++) m = max(m, bl[j]);
        atomicMax(h.thr, m);
    }
}
// exact logit of one head row from the G15 planes, the port's k_gemv order (warp-uniform r)
__device__ __forceinline__ float head_rowdot12(const HeadArgs& h, int r, const uint4* xv, int lane) {
    constexpr int NC = HEAD_K / 256, WD = 2 * NC, NF = WD / 4;
    const int g = r >> 1, rr = r & 1;
    const uint4 m = h.meta[g];
    const uint32_t* ip = h.idx + (size_t)g * 32 * WD;
    uint2 smw[NC];
    uint32_t I[NC];
#pragma unroll
    for (int c = 0; c < NC; c++) {
        const int t = rr * NC + c;
        smw[c] = ((const uint2*)(h.sm + ((size_t)g * NC + (t >> 1)) * 32 + lane))[t & 1];
        I[c] = t < NF * 4 ? ip[((t >> 2) * 32 + lane) * 4 + (t & 3)] : ip[NF * 128 + lane * 2 + (t - NF * 4)];
    }
    const uint32_t n = (m.x >> 16) & 0xff;
    float s = 0.f;
    if (n == 255) {
        const bf16* W = h.fb + (size_t)m.y * 2 * HEAD_K + (size_t)rr * HEAD_K;
#pragma unroll
        for (int c = 0; c < NC; c++) {
            const uint4 wq = *(const uint4*)(W + (c * 32 + lane) * 8);
            const uint32_t ww[4] = {wq.x, wq.y, wq.z, wq.w};
            const uint32_t xx[4] = {xv[c].x, xv[c].y, xv[c].z, xv[c].w};
#pragma unroll
            for (int k = 0; k < 4; k++)
                s += __uint_as_float(ww[k] << 16) * __uint_as_float(xx[k] << 16) +
                     __uint_as_float(ww[k] & 0xffff0000u) * __uint_as_float(xx[k] & 0xffff0000u);
        }
    } else {
        const uint32_t b = rr ? (m.x >> 8) & 0xff : m.x & 0xff;
        const uint32_t Bv = (b << 7) | (b << 23);
        uint32_t ESC = 0u;
        const uint32_t ent[6] = {m.y & 0xffff, m.y >> 16, m.z & 0xffff, m.z >> 16, m.w & 0xffff, m.w >> 16};
#pragma unroll
        for (int j = 0; j < 6; j++) {
            const uint32_t e = ent[j], ex = e >> 6;
            const bool mine = j < (int)n && (e & 31) == (uint32_t)lane && ((e >> 5) & 1) == (uint32_t)rr;
            ESC = mine ? ((ex << 7) | (ex << 23)) : ESC;
        }
#pragma unroll
        for (int c = 0; c < NC; c++) {
            const uint32_t ww[4] = {dec_pair<0>(smw[c].x, I[c], Bv, ESC), dec_pair<1>(smw[c].x, I[c], Bv, ESC),
                                    dec_pair<2>(smw[c].y, I[c], Bv, ESC), dec_pair<3>(smw[c].y, I[c], Bv, ESC)};
            const uint32_t xx[4] = {xv[c].x, xv[c].y, xv[c].z, xv[c].w};
#pragma unroll
            for (int k = 0; k < 4; k++)
                s += __uint_as_float(ww[k] << 16) * __uint_as_float(xx[k] << 16) +
                     __uint_as_float(ww[k] & 0xffff0000u) * __uint_as_float(xx[k] & 0xffff0000u);
        }
    }
    return warp_sum(s);
}
template <bool SAMP>
__device__ __forceinline__ void b_head_rescore(const HeadArgs& h) {
    constexpr int NC = HEAD_K / 256;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int nw = gridDim.x * 8, wid = blockIdx.x * 8 + w;
    uint4 xv[NC];
#pragma unroll
    for (int c = 0; c < NC; c++) xv[c] = *(const uint4*)(h.x + (c * 32 + lane) * 8);
    // [ink-samp-dev] a filtered row: candidates = rows that can reach its top K (upper end >= the threshold of k_fthr),
    // every candidate's exact logit goes into the row's list (k_fsel picks the top K)
    const bool filt = !SAMP && h.fc && row_filt(h, 0);
    if (h.fmode && !filt) return;   // round A: filtered rows only (the others' counters stay untouched)
    const float thr = filt ? ord2f(((volatile unsigned*)h.fc)[1]) : ord2f(*(volatile unsigned*)h.thr);
    const float* hv = h.fmode ? h.lo : h.hi;
    // [ink-samp-dev] FK_ZT (top_p alone), final pass: exp((cap(hi) - cap(thr)) / T) <= 1 summed over the non-candidates
    const bool ztail = filt && !h.fmode && h.ftail && (h.rK[0] & FK_ZT);
    const float iTz = ztail ? h.rT[0] : 0.f, cthr = ztail ? head_cap(thr) : 0.f;
    float zt = 0.f;
    float best = -INFINITY;
    int bi = 0x7fffffff;
    unsigned cnt = 0;
    float iT = SAMP ? h.invT : 0.f;
    uint32_t sd = SAMP ? h.seed : 0u;
    int st = SAMP ? *h.step : 0;
    const bool samp = SAMP || row_samp(h, 0, iT, sd, st);   // [ink-srv-samp] row 0 of these pointers
    for (int b = wid * 32; b < h.N; b += nw * 32) {   // 32-row blocks dealt round-robin: clustered candidates spread
        const int r = b + lane;
        const bool c = r < h.N && hv[r] >= thr;
        unsigned msk = __ballot_sync(0xffffffffu, c);
        cnt += __popc(msk);
        if (filt) {
            if (ztail) {   // [ink-samp-dev] top_p alone: the tail bound of the rows that stay out of the list
                float e = 0.f;
                if (r < h.N && !c) e = expf((head_cap(hv[r]) - cthr) * iTz);
                zt += e;
            }
            unsigned base = 0;
            if (lane == 0 && msk) base = atomicAdd(h.fc, (unsigned)__popc(msk));
            base = __shfl_sync(0xffffffffu, base, 0);
            for (unsigned q = 0; msk; q++) {
                const int rr = b + __ffs(msk) - 1;
                msk &= msk - 1;
                const float v = head_rowdot12(h, rr, xv, lane);
                if (lane == 0 && base + q < (unsigned)FCAP)
                    h.flist[base + q] = ((unsigned long long)f2ord(v) << 32) | (0xffffffffu - (unsigned)(h.r0 + rr));
            }
            continue;
        }
        while (msk) {
            const int rr = b + __ffs(msk) - 1;
            msk &= msk - 1;
            float v = head_rowdot12(h, rr, xv, lane);
            if (samp) v = head_cap(v) * iT + gumbel(sd, st, h.r0 + rr);
            if (v > best) {   // rows ascend: ties keep the lower row
                best = v;
                bi = rr;
            }
        }
    }
    if (ztail) {
        zt = warp_sum(zt);
        if (lane == 0 && !(zt <= 0.f)) atomicAdd(h.ftail, (double)zt * (1.0 + 1e-4 + 4e-6 * iTz));   // (slack over expf / sum rounding, review2 L2; a NaN forces the host pick, L3)
    }
    __shared__ unsigned long long kb[8];
    __shared__ unsigned cb[8];
    __shared__ bool last;
    if (lane == 0) {
        kb[w] = bi == 0x7fffffff ? 0ull : ((unsigned long long)f2ord(best) << 32) | (0xffffffffu - (unsigned)(h.r0 + bi));
        cb[w] = cnt;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long k = kb[0];
        unsigned cn = cb[0];
        for (int j = 1; j < 8; j++) {
            k = max(k, kb[j]);
            cn += cb[j];
        }
        if (k) atomicMax(h.best, k);
        atomicAdd(h.ncand, cn);
        __threadfence();
        last = atomicAdd(h.done, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (last && threadIdx.x == 0) {
        __threadfence();
        const unsigned long long k = *(volatile unsigned long long*)h.best;
        *h.arg = (int)(0xffffffffu - (unsigned)(k & 0xffffffffu));
        if (h.bkey) *h.bkey = k;
        if (h.ncand_out) *h.ncand_out = (int)*(volatile unsigned*)h.ncand;
        *h.best = 0ull;
        *h.thr = 0u;
        *h.ncand = 0u;
        *h.done = 0u;
    }
}
template <bool SAMP>
__global__ void __launch_bounds__(256) k_head_rescore(const __grid_constant__ HeadArgs h) { b_head_rescore<SAMP>(h); }
// [ink-b-small] the rescore of all rows of a row step in one launch: blockIdx.y = row j (the per-row launch's pointers)
__global__ void __launch_bounds__(256) k_head_rescoreR(const __grid_constant__ HeadArgs h0, unsigned* hc, int* arg) {
    HeadArgs r = h0;
    const int j = blockIdx.y;
    r.x = h0.x + (size_t)j * H;
    r.hi = h0.hi + (size_t)j * h0.N;   // the screens' row stride (V; a TP rank's vocab rows)
    r.thr = hc + j * 16;
    r.done = r.thr + 1;
    r.ncand = r.thr + 2;
    r.best = (unsigned long long*)(r.thr + 4);
    r.arg = arg + j;
    if (h0.bkey) r.bkey = h0.bkey + j;   // [ink-tp-dec1]
    if (h0.rT) {   // [ink-srv-samp] row j's sampling as row 0
        r.rT = h0.rT + j;
        r.rS = h0.rS + j;
        r.rP = h0.rP + j;
    }
    if (h0.rK) {   // [ink-samp-dev] row j's filter as row 0
        r.rK = h0.rK + j;
        r.rTP = h0.rTP + j;
        r.rMP = h0.rMP + j;
        r.fc = h0.fc + j * 16;
        r.flist = h0.flist + (size_t)j * FCAP;
        if (h0.ftail) r.ftail = h0.ftail + j;
        if (h0.lo) r.lo = h0.lo + (size_t)j * h0.N;
    }
    b_head_rescore<false>(r);
}

