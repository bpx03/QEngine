#include <cstdio>
#include "../../common/idle_probe.cuh"  // [q35-idle] QE_IDLE_PROBE_SITE (empty unless QE_IDLE_PROBE)
#include "../../common/kernels/spec.cuh"
#include "../../common/kernels/ops.cuh"
// bounds checks of the lookup kernels (build with -DQE_LKB_ASSERT: printf + trap; off by default)
#ifdef QE_LKB_ASSERT
#define LKB_ASSERT(c) do { if (!(c)) { printf("LKB_ASSERT %s:%d %s\n", __FILE__, __LINE__, #c); __trap(); } } while (0)
#else
#define LKB_ASSERT(c) do { } while (0)
#endif

namespace {

__device__ float block_sum512(float v) {
    __shared__ float sh[32];
    __shared__ float total;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        float x = threadIdx.x < (blockDim.x >> 5) ? sh[threadIdx.x] : 0.f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
        if (threadIdx.x == 0) total = x;
    }
    __syncthreads();
    return total;
}

// grid (m, 2): y = 0 embedding half, y = 1 hidden half
// One block per (row, half): the source row (embedding from host memory over PCIe, or h) is read
// once with 16-byte loads into registers (hidden <= 8 * 8 * 128), then RMS-normalized.
constexpr int kPrepThreads = 128, kPrepVec = 8;  // 8 x uint4 = 64 bf16 per thread
__device__ const bf16* g_img_table_spec = nullptr;  // see set_image_table

__global__ void __launch_bounds__(kPrepThreads) mtp_prep_kernel(
    const bf16* __restrict__ table, const int* __restrict__ tok, const bf16* __restrict__ h,
    const int* __restrict__ hrow, const bf16* __restrict__ we, const bf16* __restrict__ wh,
    float eps, int hidden, bf16* __restrict__ out) { QE_IDLE_PROBE_SITE;
    const int mi = blockIdx.x, half = blockIdx.y;
    const int tk = half == 0 ? tok[mi] : 0;
    const bf16* src = half == 0 ? (tk >= kImgToken ? g_img_table_spec + (size_t)(tk - kImgToken) * hidden
                                                   : table + (size_t)tk * hidden)
                                : h + (size_t)((hrow ? *hrow : 0) + mi) * hidden;
    const bf16* w = half == 0 ? we : wh;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    const int n4 = hidden / 8;
    uint4 v[kPrepVec];
#pragma unroll
    for (int j = 0; j < kPrepVec; j++) {
        const int i = threadIdx.x + j * kPrepThreads;
        if (i < n4) v[j] = s4[i];
    }
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kPrepVec; j++) {
        const int i = threadIdx.x + j * kPrepThreads;
        if (i >= n4) continue;
        const bf16* e = reinterpret_cast<const bf16*>(&v[j]);
#pragma unroll
        for (int q = 0; q < 8; q++) {
            const float x = __bfloat162float(e[q]);
            ss += x * x;
        }
    }
    __shared__ float red[kPrepThreads / 32];
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < kPrepThreads / 32; i++) tot += red[i];
    const float r = rsqrtf(tot / hidden + eps);
    uint4* o4 = reinterpret_cast<uint4*>(out + (size_t)mi * 2 * hidden + half * hidden);
    const uint4* w4 = reinterpret_cast<const uint4*>(w);
#pragma unroll
    for (int j = 0; j < kPrepVec; j++) {
        const int i = threadIdx.x + j * kPrepThreads;
        if (i >= n4) continue;
        const uint4 wv = w4[i];
        const bf16* e = reinterpret_cast<const bf16*>(&v[j]);
        const bf16* ww = reinterpret_cast<const bf16*>(&wv);
        uint4 res;
        bf16* rr = reinterpret_cast<bf16*>(&res);
#pragma unroll
        for (int q = 0; q < 8; q++)
            rr[q] = __float2bfloat16(__bfloat162float(e[q]) * r * (1.f + __bfloat162float(ww[q])));
        o4[i] = res;
    }
}

__global__ void accept_kernel(SpecState s, int k) { QE_IDLE_PROBE_SITE;
    const int n = *s.pos;
    int a = 0;
    while (a < k && s.tokens[a + 1] == s.out[a] && s.out[a] != s.eos0 && s.out[a] != s.eos1) a++;
    s.emit[0] = a + 1;
    for (int j = 0; j <= a; j++) s.emit[1 + j] = s.out[j];
    for (int j = 0; j <= k; j++) s.mtp_tok[j] = s.out[j];
    *s.acc = a;
    *s.mtp_pos = n;
    *s.hrow = 0;
}

__global__ void select_kernel(SpecState s) { QE_IDLE_PROBE_SITE;
    const int a = *s.acc;
    s.drafts[0] = s.mtp_out[a];
    s.mtp_tok[0] = s.mtp_out[a];
    *s.hrow = a;
    *s.mtp_pos = *s.pos + a + 1;
}

__global__ void append_kernel(SpecState s, int r) { QE_IDLE_PROBE_SITE;
    s.drafts[r] = s.mtp_out[0];
    s.mtp_tok[0] = s.mtp_out[0];
    *s.hrow = 0;
    *s.mtp_pos += 1;
}

__global__ void finish_kernel(SpecState s, int k) { QE_IDLE_PROBE_SITE;
    const int a = *s.acc;
    s.tokens[0] = s.out[a];
    for (int j = 0; j < k; j++) s.tokens[1 + j] = s.drafts[j];
    *s.pos += a + 1;
}

__global__ void select_batch_kernel(SpecBatch b) { QE_IDLE_PROBE_SITE;
    const int z = threadIdx.x;
    if (z >= b.n) return;
    const SpecState& s = b.s[z];
    const int a = *s.acc;
    s.drafts[0] = s.mtp_out[a];
    s.mtp_tok[0] = s.mtp_out[a];
    *s.hrow = a;
    *s.mtp_pos = *s.pos + a + 1;
}

__global__ void finish_batch_kernel(SpecBatch b, int k) { QE_IDLE_PROBE_SITE;
    const int z = threadIdx.x;
    if (z >= b.n) return;
    const SpecState& s = b.s[z];
    const int a = *s.acc;
    s.tokens[0] = s.out[a];
    for (int j = 0; j < k; j++) s.tokens[1 + j] = s.drafts[j];
    *s.pos += a + 1;
}

__global__ void prefill_select_kernel(SpecState s, int m, int n) { QE_IDLE_PROBE_SITE;
    s.drafts[0] = s.mtp_out[m - 1];
    s.mtp_tok[0] = s.mtp_out[m - 1];
    s.tokens[0] = s.out[m - 1];
    *s.hrow = m - 1;
    *s.mtp_pos = n;
}

__global__ void copy_last_kernel(SpecState s, int m) { QE_IDLE_PROBE_SITE; s.mtp_tok[m - 1] = s.out[m - 1]; }

__global__ void finish_prefill_kernel(SpecState s, int k) { QE_IDLE_PROBE_SITE;
    for (int j = 0; j < k; j++) s.tokens[1 + j] = s.drafts[j];
}

}  // namespace

void set_image_table_spec(const bf16* table) {
    CUDA_CHECK(cudaMemcpyToSymbol(g_img_table_spec, &table, sizeof(table)));
}

void mtp_prep(const bf16* table, const int* tok, const bf16* h, const int* hrow, const bf16* we,
              const bf16* wh, float eps, int m, int hidden, bf16* out, cudaStream_t st) {
    CHECK(hidden % 8 == 0 && hidden <= 8 * kPrepVec * kPrepThreads, "mtp_prep hidden %d", hidden);
    mtp_prep_kernel<<<dim3(m, 2), kPrepThreads, 0, st>>>(table, tok, h, hrow, we, wh, eps, hidden, out);
}
void spec_accept(const SpecState& s, int k, cudaStream_t st) { accept_kernel<<<1, 1, 0, st>>>(s, k); }

// [q27-sib] greedy acceptance of a tree step (sib[0] = 1, k = 7): the chain is rows 0..4 (4 drafts); at the first reject
// a (< 3) the leaf at position a (row 5 + a, the selector's runner-up) is accepted when it is the target's token out[a];
// its row's output out[5 + a] then follows as the bonus (moved to out[a + 1]; sib_fix moves the row's buffers).
// sib[1] = the hit leaf or -1. Not a tree step: as accept_kernel.
__global__ void accept_tree_kernel(SpecState s, int k, int* sib) { QE_IDLE_PROBE_SITE;
    const int n = *s.pos;
    int a = 0;
    if (!sib[0]) {
        while (a < k && s.tokens[a + 1] == s.out[a] && s.out[a] != s.eos0 && s.out[a] != s.eos1) a++;
    } else {
        while (a < 4 && s.tokens[a + 1] == s.out[a] && s.out[a] != s.eos0 && s.out[a] != s.eos1) a++;
        if (a < 3 && s.tokens[5 + a] == s.out[a] && s.out[a] != s.eos0 && s.out[a] != s.eos1) {
            sib[1] = a;
            s.out[a + 1] = s.out[5 + a];
            a++;
        }
    }
    s.emit[0] = a + 1;
    for (int j = 0; j <= a; j++) s.emit[1 + j] = s.out[j];
    for (int j = 0; j <= k; j++) s.mtp_tok[j] = s.out[j];
    *s.acc = a;
    *s.mtp_pos = n;
    *s.hrow = 0;
}
void spec_accept_tree(const SpecState& s, int k, int* sib, cudaStream_t st) { accept_tree_kernel<<<1, 1, 0, st>>>(s, k, sib); }
void spec_select(const SpecState& s, cudaStream_t st) { select_kernel<<<1, 1, 0, st>>>(s); }
void spec_select_batch(const SpecBatch& b, cudaStream_t st) { if (b.n) select_batch_kernel<<<1, 32, 0, st>>>(b); }
void spec_finish_batch(const SpecBatch& b, int k, cudaStream_t st) { if (b.n) finish_batch_kernel<<<1, 32, 0, st>>>(b, k); }
void spec_append(const SpecState& s, int r, cudaStream_t st) {
    append_kernel<<<1, 1, 0, st>>>(s, r);
}
void spec_finish(const SpecState& s, int k, cudaStream_t st) { finish_kernel<<<1, 1, 0, st>>>(s, k); }
void spec_prefill_select(const SpecState& s, int m, int n, cudaStream_t st) {
    prefill_select_kernel<<<1, 1, 0, st>>>(s, m, n);
}
void spec_copy_last(const SpecState& s, int m, cudaStream_t st) {
    copy_last_kernel<<<1, 1, 0, st>>>(s, m);
}
void spec_finish_prefill(const SpecState& s, int k, cudaStream_t st) {
    finish_prefill_kernel<<<1, 1, 0, st>>>(s, k);
}

// ---- lookup drafts on the GPU
namespace {
__global__ void lk_append_kernel(LookupDev d, const int* __restrict__ emit) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x != 0) return;
    const int n = *d.hn, c = emit[0];
    for (int i = 0; i < c && n + i < d.cap; i++) d.hd[n + i] = emit[1 + i];
    *d.hn = min(n + c, d.cap);
}
__device__ void lk_scan_dev(const LookupDev& d, int b0, int nb) {  // grid-stride over the history (a few waves at 256K)
    const int n = *d.hn;
    unsigned long long key = 0ull;
    const int last = n > 0 ? d.hd[n - 1] : -1;
    for (int j = b0 * blockDim.x + threadIdx.x; j < n - 1; j += nb * blockDim.x)
        if (d.hd[j] == last) {
            int s = 1;
            while (s < 32 && j - s >= 0 && d.hd[j - s] == d.hd[n - 1 - s]) s++;
            const unsigned long long k = ((unsigned long long)s << 32) | (unsigned)j;
            key = k > key ? k : key;
        }
    for (int o = 16; o > 0; o >>= 1) {
        const unsigned long long t = __shfl_xor_sync(0xffffffffu, key, o);
        key = t > key ? t : key;
    }
    __shared__ unsigned long long wmax[8];
    if ((threadIdx.x & 31) == 0) wmax[threadIdx.x >> 5] = key;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long b = 0ull;
        for (int w = 0; w < (int)(blockDim.x >> 5); w++) b = wmax[w] > b ? wmax[w] : b;
        if (b) atomicMax(d.best, b);
    }
}
__global__ void lk_scan_kernel(LookupDev d) { QE_IDLE_PROBE_SITE; lk_scan_dev(d, blockIdx.x, gridDim.x); }
__device__ void lk_emit_dev(const LookupDev& d, int* __restrict__ out) {
    const unsigned long long b = *d.best;
    *d.best = 0ull;
    const int s = (int)(b >> 32), j = (int)(b & 0xffffffffu), n = *d.hn;
    LKB_ASSERT(n >= 0 && n <= d.cap && (b == 0ull || (j >= 0 && j < n - 1 && s >= 1 && s <= 32)));
    int L = 0;
    if (s >= d.mmin) L = min(d.lmax, n - 1 - j);
    d.lk[0] = L;
    d.lk[31] = s;
    if (out) *out = L;  // beside the step's emitted tokens (one read-back)
    for (int i = 0; i < L; i++) {
        LKB_ASSERT(d.hd[j + 1 + i] >= 0 && d.hd[j + 1 + i] < kImgToken);  // debug builds: no image / host id reaches a draft (q27_pool_race review L2)
        d.lk[1 + i] = d.hd[j + 1 + i];
    }
}
__global__ void lk_emit_kernel(LookupDev d, int* __restrict__ out) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x == 0) lk_emit_dev(d, out);
}
__global__ void lk_tokens_kernel(LookupDev d, int* __restrict__ tokens, int L) { QE_IDLE_PROBE_SITE;
    const int i = threadIdx.x;
    if (i < L) tokens[1 + i] = d.lk[1 + i];
}
__global__ void lk_cond_kernel(LookupDev d, cudaGraphConditionalHandle h) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x == 0) cudaGraphSetConditional(h, d.lk[0] == 0 ? 1u : 0u);
}
}  // namespace
void lookup_append(const LookupDev& d, const int* emit, cudaStream_t st) { lk_append_kernel<<<1, 32, 0, st>>>(d, emit); }
void lookup_scan_emit(const LookupDev& d, cudaStream_t st, int* out) {
    lk_scan_kernel<<<82, 256, 0, st>>>(d);
    lk_emit_kernel<<<1, 32, 0, st>>>(d, out);
}
void lookup_to_tokens(const LookupDev& d, int* tokens, int L, cudaStream_t st) { lk_tokens_kernel<<<1, 32, 0, st>>>(d, tokens, L); }
void lookup_cond(const LookupDev& d, cudaGraphConditionalHandle h, cudaStream_t st) { lk_cond_kernel<<<1, 32, 0, st>>>(d, h); }
namespace {
__global__ void add_pos_kernel(int* dst, const int* src, int d) { QE_IDLE_PROBE_SITE; *dst = *src + d; }
}
void spec_add_pos(int* dst, const int* src, int d, cudaStream_t st) { add_pos_kernel<<<1, 1, 0, st>>>(dst, src, d); }

// ---- lookup drafts in batched steps (one history per slot)
namespace {
__global__ void lkb_fill_kernel(LkBatch b) { QE_IDLE_PROBE_SITE;
    const int z = blockIdx.x;
    if (threadIdx.x != 0 || b.rows[z] <= 0) return;
    const LookupDev& d = b.d[z];
    int* t = b.tokens[z];
    const int R = b.rows[z], L = d.lk[0];
    LKB_ASSERT(R <= kMaxLookupK && L >= 0 && L <= kMaxLookupK && b.kav[z] >= 0 && b.kav[z] <= kMaxSpecK);  // debug builds
    if (L > 0) {
        for (int i = 0; i < R; i++) t[1 + i] = d.lk[1 + min(i, L - 1)];
        if (b.used) b.used[z] = 1;
    } else {  // no lookup drafts: the slot's MTP drafts, padded (rows past them are rejected or happen to match)
        const int ka = min(b.kav[z], R);
        for (int i = ka; i < R; i++) t[1 + i] = t[ka];
        if (b.used) b.used[z] = 0;
    }
    if (b.pos8[z]) *b.pos8[z] = *b.pos[z] + 8;
}
__global__ void lkb_append_kernel(LkBatch b) { QE_IDLE_PROBE_SITE;
    const int z = blockIdx.x;
    if (threadIdx.x != 0) return;
    const LookupDev& d = b.d[z];
    const int* emit = b.emit[z];
    const int n = *d.hn, c = emit[0];
    LKB_ASSERT(n >= 0 && n <= d.cap && c >= 0 && c <= kMaxLookupK + 1);
    for (int i = 0; i < c && n + i < d.cap; i++) d.hd[n + i] = emit[1 + i];
    *d.hn = min(n + c, d.cap);
}
__global__ void lkb_scan_kernel(LkBatch b) { QE_IDLE_PROBE_SITE; lk_scan_dev(b.d[blockIdx.y], blockIdx.x, gridDim.x); }
__global__ void lkb_emit_kernel(LkBatch b) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x == 0) lk_emit_dev(b.d[blockIdx.x], b.emit[blockIdx.x] ? b.emit[blockIdx.x] + 31 : nullptr);
}
__global__ void lkb_pos8_kernel(LkBatch b) { QE_IDLE_PROBE_SITE;
    const int z = blockIdx.x;
    LKB_ASSERT(b.n <= 32);
    if (threadIdx.x == 0 && b.pos8[z]) *b.pos8[z] = *b.pos[z] + 8;
}
__global__ void lk_setlen_kernel(LookupDev d, int n) { QE_IDLE_PROBE_SITE;
    *d.hn = n;
    *d.best = 0ull;
}
}  // namespace
void lookup_fill_batch(const LkBatch& b, cudaStream_t st) { if (b.n) lkb_fill_kernel<<<b.n, 32, 0, st>>>(b); }
void lookup_pos8_batch(const LkBatch& b, cudaStream_t st) { if (b.n) lkb_pos8_kernel<<<b.n, 32, 0, st>>>(b); }
void lookup_step_batch(const LkBatch& b, cudaStream_t st) {
    if (!b.n) return;
    lkb_append_kernel<<<b.n, 32, 0, st>>>(b);
    lkb_scan_kernel<<<dim3(16, b.n), 256, 0, st>>>(b);
    lkb_emit_kernel<<<b.n, 32, 0, st>>>(b);
}
void lookup_set_len_scan(const LookupDev& d, int n, cudaStream_t st) {
    lk_setlen_kernel<<<1, 1, 0, st>>>(d, n);
    lk_scan_kernel<<<16, 256, 0, st>>>(d);
    lk_emit_kernel<<<1, 32, 0, st>>>(d, nullptr);
}

// [q27-mtpkv-defer] the MTP KV fill of DFlash2 block steps, deferred: the step's rows 0..kv (hidden row j of the verify
// pass, target token out[j] = mtp_tok[j], position *mtp_pos + j) are appended at the ring's end; the rows that stay are
// the accepted ones (0..acc), so the ring grows by acc + 1 and the next step's rows follow at the next position
__global__ void mkv_append_kernel(bf16* __restrict__ rh, int* __restrict__ rt, int* ctr, const bf16* __restrict__ xn,
                                  const int* __restrict__ mtp_tok, const int* __restrict__ mtp_pos, const int* __restrict__ acc,
                                  int m, int hidden, int cap) { QE_IDLE_PROBE_SITE;
    const int head = ctr[0];
    // guards (review L1): never past the ring, rows must continue the positions of the ring (else flag, drop the rows)
    if (head + m > cap || (head > 0 && *mtp_pos != ctr[1] + head)) {
        if (blockIdx.x == 0 && threadIdx.x == 0) ctr[3] = head + m > cap ? 1 : 2;
        return;
    }
    for (int j = blockIdx.x; j < m; j += gridDim.x) {
        const uint4* s = reinterpret_cast<const uint4*>(xn + (size_t)j * hidden);
        uint4* d = reinterpret_cast<uint4*>(rh + (size_t)(head + j) * hidden);
        for (int i = threadIdx.x; i < hidden / 8; i += blockDim.x) d[i] = s[i];
        if (threadIdx.x == 0) rt[head + j] = mtp_tok[j];
    }
    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        if (head == 0) ctr[1] = *mtp_pos;
        __threadfence();
    }
}
__global__ void mkv_advance_kernel(int* ctr, const int* __restrict__ acc) { QE_IDLE_PROBE_SITE;
    if (!ctr[3]) ctr[0] += *acc + 1;  // (after a dropped append the count stays: catch-up reports and empties)
}
// after a fill of the oldest m rows: the rest moves to the front (at most kMkvCap - m rows), positions follow
__global__ void mkv_compact_kernel(bf16* __restrict__ rh, int* __restrict__ rt, int* ctr, int m, int hidden) { QE_IDLE_PROBE_SITE;
    const int rest = max(0, ctr[0] - m);
    for (int j = 0; j < rest; j++) {  // in order: row j + m -> j (one block; the rows overlap only forwards)
        const uint4* s = reinterpret_cast<const uint4*>(rh + (size_t)(j + m) * hidden);
        uint4* d = reinterpret_cast<uint4*>(rh + (size_t)j * hidden);
        uint4 v[4];
        const int n8 = hidden / 8;
        for (int i0 = 0; i0 < n8; i0 += 4 * blockDim.x) {
#pragma unroll
            for (int u = 0; u < 4; u++) {
                const int i = i0 + u * blockDim.x + threadIdx.x;
                if (i < n8) v[u] = s[i];
            }
#pragma unroll
            for (int u = 0; u < 4; u++) {
                const int i = i0 + u * blockDim.x + threadIdx.x;
                if (i < n8) d[i] = v[u];
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) rt[j] = rt[j + m];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        ctr[0] = rest;
        ctr[1] += m;
    }
}
void mkv_append(bf16* rh, int* rt, int* ctr, const bf16* xn, const int* mtp_tok, const int* mtp_pos, const int* acc, int m,
                int hidden, int cap, cudaStream_t st) {
    mkv_append_kernel<<<m, 128, 0, st>>>(rh, rt, ctr, xn, mtp_tok, mtp_pos, acc, m, hidden, cap);
    mkv_advance_kernel<<<1, 1, 0, st>>>(ctr, acc);
}
void mkv_compact(bf16* rh, int* rt, int* ctr, int m, int hidden, cudaStream_t st) {
    mkv_compact_kernel<<<1, 256, 0, st>>>(rh, rt, ctr, m, hidden);
}
