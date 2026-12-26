// Flash-Next / Qwen4 kernels: lookup drafts (device side, in the step graph). Lines 7370-7490 of flash_kernels.cuh before the R4 split.
// Holds: k_hist_add, k_lk_scan*, k_lk_emit, k_nonfinite (lm_head input guard), k_lk_cond, k_vtok_lk.
// A piece of kernels.cuh, included there inside namespace flash after kernels/drafter_verify.cuh; not a standalone header.
// ------------------------------------------------------------------ lookup drafts (device side, in the step graph)
// hd: token history (prompt + every emitted token); the emitted tokens of the step (em) are appended, then the
// longest earlier match of the history's suffix (<= 32 tokens) gives the drafts: the tokens that followed it
// region of the text so far (lookup policy): rg[0] inside <tool_call> .. </tool_call>, rg[1] odd number of ``` fences
constexpr int TOK_TOOL_OPEN = 248058, TOK_TOOL_CLOSE = 248059, TOK_FENCE = 71093, TOK_FENCE_SP = 52451;
__host__ __device__ inline void lk_region_tok(int t, int* rg) {
    if (t == TOK_TOOL_OPEN) rg[0] = 1;
    else if (t == TOK_TOOL_CLOSE) rg[0] = 0;
    else if (t == TOK_FENCE || t == TOK_FENCE_SP) rg[1] ^= 1;
}
__global__ void k_hist_add(int* __restrict__ hd, int* __restrict__ hn, const int* __restrict__ em, int* __restrict__ rg) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x != 0) return;
    const int n = *hn, c = em[0];
    for (int i = 0; i < c; i++) { hd[n + i] = em[1 + i]; lk_region_tok(em[1 + i], rg); }
    *hn = n + c;
}
// candidate end position j < n - 1: match length of hd[.. j] with the suffix hd[.. n - 1] -> max (len, j)
// Grid-stride over [0, n - 1) so 2M-context step graphs launch <= 512 blocks instead of 8,192 empty blocks.
__global__ void k_lk_scan(const int* __restrict__ hd, const int* __restrict__ hn, unsigned long long* __restrict__ best) { QE_IDLE_PROBE_SITE;
    const int n = *hn;
    if (n < 2 || (int)(blockIdx.x * blockDim.x) >= n - 1) return;
    const int last = hd[n - 1];
    unsigned long long key = 0ull;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n - 1; j += gridDim.x * blockDim.x) {
        if (hd[j] == last) {
            int s = 1;
            while (s < 32 && j - s >= 0 && hd[j - s] == hd[n - 1 - s]) s++;
            const unsigned long long k2 = ((unsigned long long)s << 32) | (unsigned)j;
            if (k2 > key) key = k2;
        }
    }
    // block max, one atomic per block
    for (int o = 16; o > 0; o >>= 1) { const unsigned long long t = __shfl_xor_sync(0xffffffffu, key, o); key = t > key ? t : key; }
    __shared__ unsigned long long wmax[8];
    if ((threadIdx.x & 31) == 0) wmax[threadIdx.x >> 5] = key;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long b = 0ull;
        for (int w = 0; w < (int)(blockDim.x >> 5); w++) b = wmax[w] > b ? wmax[w] : b;
        if (b) atomicMax(best, b);
    }
}
// global answer corpus (SuffixDecoding style, qe_lookup_corpus): earlier answers separated by -1; candidate end j of
// the corpus: match length with the history's suffix (<= 32, never across a separator) -> max (len, j). Grid-stride
// over the filled part (cn), so the cost follows the corpus size
__global__ void k_lk_scan_c(const int* __restrict__ cd, const int* __restrict__ cn, const int* __restrict__ hd,
                            const int* __restrict__ hn, unsigned long long* __restrict__ best) { QE_IDLE_PROBE_SITE;
    const int n = *hn, nc = cn[1] > 0 ? cn[1] : cn[0];
    if (n < 1) return;
    const int last = hd[n - 1];
    unsigned long long key = 0ull;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < nc - 1; j += gridDim.x * blockDim.x)
        if (cd[j] == last && cd[j + 1] >= 0) {
            int s = 1;
            while (s < 32 && j - s >= 0 && n - 1 - s >= 0 && cd[j - s] == hd[n - 1 - s]) s++;
            const unsigned long long k2 = ((unsigned long long)s << 32) | (unsigned)j;
            key = k2 > key ? k2 : key;
        }
    for (int o = 16; o > 0; o >>= 1) { const unsigned long long t = __shfl_xor_sync(0xffffffffu, key, o); key = t > key ? t : key; }
    __shared__ unsigned long long wmax[8];
    if ((threadIdx.x & 31) == 0) wmax[threadIdx.x >> 5] = key;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long b = 0ull;
        for (int w = 0; w < (int)(blockDim.x >> 5); w++) b = wmax[w] > b ? wmax[w] : b;
        if (b) atomicMax(best, b);
    }
}
// drafts: L tokens after the match: lmax when the match has >= hi tokens, llo when >= mmin, else 0 (an MTP step);
// out (host-mapped): [L, drafts...]; lk (device): the same for the next step's verify rows. best is reset.
// cd (corpus, may be null): its match (bestc) is taken when strictly longer than the history's and >= cmin tokens
// (another request's text: a short match there rarely continues); the drafts stop at the answer's end
__global__ void k_lk_emit(const int* __restrict__ hd, const int* __restrict__ hn, unsigned long long* __restrict__ best,
                          int mmin, int llo, int hi, int lmax, int* __restrict__ lk, int* __restrict__ out,
                          const int* __restrict__ rg, const int* __restrict__ rp, const int* __restrict__ cd = nullptr,
                          unsigned long long* __restrict__ bestc = nullptr, int cmin = 12, int lfloor = 0,
                          const int* __restrict__ gate = nullptr, int hi_long = 0, int hctx = 0) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x != 0) return;
    const unsigned long long b = *best;
    *best = 0ull;
    int s = (int)(b >> 32), j = (int)(b & 0xffffffffu), n = *hn;
    if (cd) {
        const unsigned long long bc = *bestc;
        *bestc = 0ull;
        const int sc = (int)(bc >> 32);
        if (sc > s && sc >= cmin) {  // drafts from the corpus: point hd at it, n - 1 - j = the tokens before the separator
            const int jc = (int)(bc & 0xffffffffu);
            int run = 0;
            while (run < 32 && cd[jc + 1 + run] >= 0) run++;
            hd = cd;
            s = sc;
            j = jc;
            n = jc + 1 + run;
        }
    }
    if (hctx > 0) {  // [q4-lk-dfl-adapt] past hctx history tokens only matches of >= hi_long draft (chance matches grow with the history)
        const int h2 = lkb::dfl_hi(*hn, hi, hi_long, hctx);
        if (h2 > hi) { hi = h2; mmin = max(mmin, h2); }
    }
    int L = 0;
    if (rp) {  // region policy rp = {code: nmin, beta x4, lmin, lmax; text: nmin, beta x4, lmin, lmax}
        const int* q = rp + ((rg[0] || rg[1]) ? 0 : 4);
        if (s >= q[0]) L = min(min(max(s * q[1] / 4, q[2]), q[3]), n - 1 - j);
    } else if (s >= mmin) L = min(s >= hi ? lmax : llo, n - 1 - j);
    if (gate && *gate) L = 0;  // [q4-lk-dfl-adapt] the conversation is backing off after a failed lookup step (host-mapped)
    if (L < lfloor) L = 0;  // [q4-lk-dfl] (review M2) beside the drafter: fewer copied drafts (a periodic or short source) lose to its block
    lk[0] = L;
    out[0] = L;
    out[31] = s;  // raw match length (statistics / policy tuning)
    for (int i = 0; i < L; i++) { lk[1 + i] = hd[j + 1 + i]; out[1 + i] = hd[j + 1 + i]; }
}
// guard: count non-finite values of the lm_head input (m rows of h values) into a host-mapped counter (blocks that saw
// one) and flag the rows (host-mapped, row index clamped to rows - 1): which sequence of a batch to fail
__global__ void k_nonfinite(const bf16* __restrict__ x, int m, int h, unsigned* __restrict__ cnt, unsigned* __restrict__ rows,
                            int nrows) { QE_IDLE_PROBE_SITE;
    int bad = 0;
    const int n = m * h;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        if (!isfinite(__bfloat162float(x[i]))) {
            bad = 1;
            if (rows) rows[min(i / h, nrows - 1)] = 1u;
        }
    if (__syncthreads_or(bad) && threadIdx.x == 0) atomicAdd(cnt, 1u);
}
// MTP draft chain after a lookup step only when the next step is an MTP step (no lookup drafts)
__global__ void k_lk_cond(cudaGraphConditionalHandle h, const int* __restrict__ lk) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x == 0) cudaGraphSetConditional(h, lk[0] == 0 ? 1u : 0u);
}
// next verify rows = [last emitted token, the L lookup drafts]
__global__ void k_vtok_lk(int* __restrict__ vtok, const int* __restrict__ lk, int L) { QE_IDLE_PROBE_SITE;
    const int i = threadIdx.x;
    if (i < L) vtok[1 + i] = lk[1 + i];
}
