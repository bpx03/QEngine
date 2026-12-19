// DSV4 kernels: multi-card decode exchanges (R8 attention split, R9 expert split), global namespace.
// Holds: XSeg, xseg_at, gtimer, ll_wait / _gate / _store, k_xpush, k_xpull*, argmax_slice, k_argmax_put / _comb, YW, k_ypush / _pull.
// Piece of kernels.cuh (R5 split), included after the namespace dsv4 close; not standalone.
// ---------------------------------------------------------------- R8: decode exchanges between the cards (attention
// split). LL12 words (as the GLM engine's all-reduce): 16-byte stores of 3 payload u32 + a tag,
// written straight into the receiver's memory over P2P and polled there; a word is valid when its tag matches, so no
// flags / fences. Payload of a row = up to 3 segments of u32 (base, row stride, width, ring mask): rows r0 + r.
struct XSeg {
    uint32_t* p[5];
    int ld[5], w[5], r0[5], rmask[5], nr[5];   // R11: nr = rows of the segment (rows >= nr: zeros sent, nothing stored)
    int nseg, wpr, tot;   // words per row = ceil(sum w / 3)
};
__device__ __forceinline__ uint32_t* xseg_at(const XSeg& g, int r, int k) {   // k-th u32 of row r (k < sum w)
    int s = 0;
    while (s < g.nseg - 1 && k >= g.w[s]) k -= g.w[s++];
    if (r >= g.nr[s]) return nullptr;
    return g.p[s] + (size_t)((g.r0[s] + r) & g.rmask[s]) * g.ld[s] + k;
}
// poll one LL12 word until its tag arrives; a peer that never arrives traps after ~20 s of %globaltimer (review r8
// M3: the old bound of 2^34 polls was hours)
__device__ __forceinline__ uint64_t gtimer() {
    uint64_t t;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
    return t;
}
__device__ __forceinline__ uint4 ll_wait(const uint4* p, unsigned tag) {
    uint4 x;
    uint64_t t0 = 0;
    for (unsigned it = 0;; it++) {
        asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w) : "l"(p) : "memory");
        if (x.w == tag) return x;
        if ((it & 1023) == 1023) {
            uint64_t t = gtimer();
            if (!t0) t0 = t;
            else if (t - t0 > 20000000000ull) __trap();
        }
    }
}
// [dsv4-rel-pollbo]: with the words in host memory (no P2P) one thread per block waits for the block's first word, the
// others start polling after it: the long wait (during the CPU lane) costs one PCIe poller per block instead of every
// thread's (microbench: CPU read 141 -> 99 GB/s with every thread polling, 137 with one per block). Each word is still
// taken only with its own tag (exact)
__constant__ int c_llgate = 0;
__device__ __forceinline__ void ll_gate(const uint4* first, bool have, unsigned tag) {
    if (!c_llgate) return;
    if (threadIdx.x == 0 && have) (void)ll_wait(first, tag);
    __syncthreads();
}
__device__ __forceinline__ void ll_store(uint4* p, uint32_t a, uint32_t b, uint32_t c, unsigned tag) {
    asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(p), "r"(a), "r"(b), "r"(c), "r"(tag) : "memory");
}
__global__ void k_xpush(const __grid_constant__ XSeg g, int R, uint4* d0, uint4* d1, unsigned tag) {
    const int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= R * g.wpr) return;
    const int r = w / g.wpr, k0 = (w % g.wpr) * 3;
    const int tot = g.tot;
    uint32_t v[3];
#pragma unroll
    for (int j = 0; j < 3; j++) {
        const uint32_t* q = k0 + j < tot ? xseg_at(g, r, k0 + j) : nullptr;
        v[j] = q ? *q : 0u;
    }
    asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(d0 + w), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(tag) : "memory");
    if (d1) asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(d1 + w), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(tag) : "memory");
}
__global__ void k_xpull(const __grid_constant__ XSeg g, int R, const uint4* src, unsigned tag) {
    const int w = blockIdx.x * blockDim.x + threadIdx.x;
    const int w0 = blockIdx.x * blockDim.x;
    ll_gate(src + w0, w0 < R * g.wpr, tag);
    if (w >= R * g.wpr) return;
    const int r = w / g.wpr, k0 = (w % g.wpr) * 3;
    const int tot = g.tot;
    const uint4 x = ll_wait(src + w, tag);
    const uint32_t v[3] = {x.x, x.y, x.z};
#pragma unroll
    for (int j = 0; j < 3; j++)
        if (k0 + j < tot)
            if (uint32_t* q = xseg_at(g, r, k0 + j)) *q = v[j];
}

// R10: two pulls (one per peer) in one launch: blocks [0, nb1) pull g1 from src1, the rest g2 from src2
__global__ void k_xpull2(const __grid_constant__ XSeg g1, const uint4* src1, const __grid_constant__ XSeg g2,
                         const uint4* src2, int R, int nb1, unsigned tag) {
    const bool two = (int)blockIdx.x >= nb1;
    const XSeg& g = two ? g2 : g1;
    const uint4* src = two ? src2 : src1;
    const int w = ((int)blockIdx.x - (two ? nb1 : 0)) * blockDim.x + threadIdx.x;
    const int w0 = ((int)blockIdx.x - (two ? nb1 : 0)) * blockDim.x;
    ll_gate(src + w0, w0 < R * g.wpr, tag);
    if (w >= R * g.wpr) return;
    const int r = w / g.wpr, k0 = (w % g.wpr) * 3;
    const int tot = g.tot;
    const uint4 x = ll_wait(src + w, tag);
    const uint32_t v[3] = {x.x, x.y, x.z};
#pragma unroll
    for (int j = 0; j < 3; j++)
        if (k0 + j < tot)
            if (uint32_t* q = xseg_at(g, r, k0 + j)) *q = v[j];
}

// R10 per-card head split: the argmax of a vocab slice [n0, n1) of one row (k_argmax's rule: max, then the lowest
// index; NaN never wins), published as one LL12 word {value bits, index, 0, tag} to dst (another card), or combined
// on the last card with the two peers' words (src0 / src1) into out
__device__ __forceinline__ void argmax_slice(const float* r, int n0, int n1, float* bv, int* bi, float& best, int& b) {
    best = -INFINITY;
    b = 1 << 30;
    for (int j = n0 + threadIdx.x; j < n1; j += 1024)
        if (r[j] > best || (r[j] == best && j < b)) {
            best = r[j];
            b = j;
        }
    bv[threadIdx.x] = best;
    bi[threadIdx.x] = b;
    __syncthreads();
    for (int o = 512; o; o >>= 1) {
        if (threadIdx.x < o) {
            float ov = bv[threadIdx.x + o];
            int oi = bi[threadIdx.x + o];
            if (ov > bv[threadIdx.x] || (ov == bv[threadIdx.x] && oi < bi[threadIdx.x])) {
                bv[threadIdx.x] = ov;
                bi[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    best = bv[0];
    b = bi[0];
}
__global__ void __launch_bounds__(1024) k_argmax_put(const float* r, int n0, int n1, uint4* dst, unsigned tag) {
    __shared__ float bv[1024];
    __shared__ int bi[1024];
    float best;
    int b;
    argmax_slice(r, n0, n1, bv, bi, best, b);
    if (threadIdx.x == 0) ll_store(dst, __float_as_uint(best), (uint32_t)b, 0u, tag);
}
__global__ void __launch_bounds__(1024) k_argmax_comb(const float* r, int n0, int n1, const uint4* src0, const uint4* src1,
                                                      unsigned tag, int* out) {
    __shared__ float bv[1024];
    __shared__ int bi[1024];
    float best;
    int b;
    argmax_slice(r, n0, n1, bv, bi, best, b);
    if (threadIdx.x == 0) {
        for (const uint4* sp : {src0, src1}) {
            if (!sp) continue;
            const uint4 w = ll_wait(sp, tag);
            const float v = __uint_as_float(w.x);
            const int i = (int)w.y;
            if (v > best || (v == best && i < b)) {
                best = v;
                b = i;
            }
        }
        out[0] = b >= (1 << 30) ? 0 : b;   // all -inf / NaN: k_argmax's 0
    }
}
// ---------------------------------------------------------------- R9: hot experts of a layer split over the cards.
// A card's rows of the layer's routed choices go to the owner as LL12 words: hdr[rk] = {present, 0, 0, tag}, row rk =
// YW words of y[rk][0..5119]; the owner overwrites its (zero) rows of the remote choices, so the combine sums the same
// values in the same order as unsplit (bit-identical).
constexpr int YW = (dsv4::D + 2) / 3;   // 1707
__global__ void k_ypush(const int* ids, const int* slot, const float* y, uint4* rows, uint4* hdr, unsigned tag) {
    const int rk = blockIdx.x;
    const int e = ids[rk];
    const bool have = e >= 0 && e < dsv4::NE && slot[e] >= 0;
    if (threadIdx.x == 0) ll_store(hdr + rk, have ? 1u : 0u, 0u, 0u, tag);
    if (!have) return;
    const float* yr = y + (size_t)rk * dsv4::D;
    for (int w = threadIdx.x; w < YW; w += blockDim.x) {
        const int k0 = 3 * w;
        uint32_t v[3];
#pragma unroll
        for (int j = 0; j < 3; j++) v[j] = k0 + j < dsv4::D ? __float_as_uint(yr[k0 + j]) : 0u;
        ll_store(rows + (size_t)rk * YW + w, v[0], v[1], v[2], tag);
    }
}
// owner: for every choice rk, the senders' headers (rx areas of senders s0, s1; -1 = none), then the present row
__global__ void k_ypull(const uint4* rows, const uint4* hdr, int stride, int s0, int s1, unsigned tag, float* y) {
    const int rk = blockIdx.x;
    __shared__ int src;
    if (threadIdx.x == 0) {
        src = -1;
        if (s0 >= 0 && ll_wait(hdr + (size_t)s0 * stride + rk, tag).x) src = s0;
        if (s1 >= 0 && ll_wait(hdr + (size_t)s1 * stride + rk, tag).x) src = s1;
    }
    __syncthreads();
    if (src < 0) return;
    const uint4* rr = rows + ((size_t)src * stride + rk) * YW;
    float* yr = y + (size_t)rk * dsv4::D;
    for (int w = threadIdx.x; w < YW; w += blockDim.x) {
        const uint4 x = ll_wait(rr + w, tag);
        const int k0 = 3 * w;
        const uint32_t v[3] = {x.x, x.y, x.z};
#pragma unroll
        for (int j = 0; j < 3; j++)
            if (k0 + j < dsv4::D) yr[k0 + j] = __uint_as_float(v[j]);
    }
}

// ---------------------------------------------------------------- more than two peers (4 and more cards). Same words, tags
// and values as the kernels above; those stay as they are, so 3 cards run the same device code as before.
constexpr int XPEERS = dsv4::MAXCARDS - 1;
struct XDst {
    uint4* p[XPEERS];
    int n;
};
struct XSrc {           // one peer's message: where it goes, its words, the first block that pulls it
    XSeg g;
    const uint4* src;
    int b0;
};
struct XSrcs {
    XSrc m[XPEERS];
    int n;
};
static_assert(sizeof(XSrcs) <= 4000, "kernel parameters: 4 KB");
__global__ void k_xpush_n(const __grid_constant__ XSeg g, int R, const __grid_constant__ XDst d, unsigned tag) {   // k_xpush
    const int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= R * g.wpr) return;
    const int r = w / g.wpr, k0 = (w % g.wpr) * 3;
    const int tot = g.tot;
    uint32_t v[3];
#pragma unroll
    for (int j = 0; j < 3; j++) {
        const uint32_t* q = k0 + j < tot ? xseg_at(g, r, k0 + j) : nullptr;
        v[j] = q ? *q : 0u;
    }
    for (int i = 0; i < d.n; i++) ll_store(d.p[i] + w, v[0], v[1], v[2], tag);
}
__global__ void k_xpull_n(const __grid_constant__ XSrcs s, int R, unsigned tag) {   // k_xpull2
    int i = s.n - 1;
    while (i > 0 && (int)blockIdx.x < s.m[i].b0) i--;
    const XSeg& g = s.m[i].g;
    const uint4* src = s.m[i].src;
    const int w0 = ((int)blockIdx.x - s.m[i].b0) * blockDim.x, w = w0 + threadIdx.x;
    ll_gate(src + w0, w0 < R * g.wpr, tag);
    if (w >= R * g.wpr) return;
    const int r = w / g.wpr, k0 = (w % g.wpr) * 3;
    const int tot = g.tot;
    const uint4 x = ll_wait(src + w, tag);
    const uint32_t v[3] = {x.x, x.y, x.z};
#pragma unroll
    for (int j = 0; j < 3; j++)
        if (k0 + j < tot)
            if (uint32_t* q = xseg_at(g, r, k0 + j)) *q = v[j];
}
// the start-up exchange test: dst = ~src, src in another card's memory (the prefill sums read peer memory like this)
__global__ void k_xread_inv(uint32_t* dst, const uint32_t* src, size_t n) {
    const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n) dst[t] = ~src[t];
}
// k_argmax_comb with the peers' words at src[0 .. np)
__global__ void __launch_bounds__(1024) k_argmax_comb_n(const float* r, int n0, int n1, const uint4* src, int np, unsigned tag,
                                                        int* out) {
    __shared__ float bv[1024];
    __shared__ int bi[1024];
    float best;
    int b;
    argmax_slice(r, n0, n1, bv, bi, best, b);
    if (threadIdx.x == 0) {
        for (int p = 0; p < np; p++) {
            const uint4 w = ll_wait(src + p, tag);
            const float v = __uint_as_float(w.x);
            const int i = (int)w.y;
            if (v > best || (v == best && i < b)) {
                best = v;
                b = i;
            }
        }
        out[0] = b >= (1 << 30) ? 0 : b;
    }
}
// k_ypull from every sender 0 .. nc - 1 but `own`
__global__ void k_ypull_n(const uint4* rows, const uint4* hdr, int stride, int nc, int own, unsigned tag, float* y) {
    const int rk = blockIdx.x;
    __shared__ int src;
    if (threadIdx.x == 0) {
        src = -1;
        for (int s = 0; s < nc; s++)
            if (s != own && ll_wait(hdr + (size_t)s * stride + rk, tag).x) src = s;
    }
    __syncthreads();
    if (src < 0) return;
    const uint4* rr = rows + ((size_t)src * stride + rk) * YW;
    float* yr = y + (size_t)rk * dsv4::D;
    for (int w = threadIdx.x; w < YW; w += blockDim.x) {
        const uint4 x = ll_wait(rr + w, tag);
        const int k0 = 3 * w;
        const uint32_t v[3] = {x.x, x.y, x.z};
#pragma unroll
        for (int j = 0; j < 3; j++)
            if (k0 + j < dsv4::D) yr[k0 + j] = __uint_as_float(v[j]);
    }
}
