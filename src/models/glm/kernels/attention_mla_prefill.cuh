// GLM kernels: MLA prefill on tensor cores (query blocks). Lines 887-1061 of src/glm/glm_kernels.cu before the split.
// Holds: k_umark, k_uscan, k_umark_b, k_uscan_b, k_ukeys, mla_union_all, mla_ukeys, k_ugather, k_umask, k_usoftmax, k_qscale, mla_union and more (each top-level name is in the piece).
// A piece of kernels.cu, included there inside namespace glm after attention_kda.cuh; not a standalone header.
// ---------------------------------------------------------------- MLA prefill on tensor cores (query blocks)
// union of the selected tokens of a query block: bitmap over the context, then a sorted key list; per-query masks

__global__ void k_umark(const int* sel, const int* nsel, int t0, int nb, int n0, unsigned* bits) {
    const int q = blockIdx.x, t = t0 + q, pos = n0 + t;
    const int ns = nsel[t];
    if (ns < 0) {
        for (int w = threadIdx.x; w <= pos / 32; w += blockDim.x) {
            const int lo = w * 32, hi = min(pos, lo + 31);
            const unsigned m = hi - lo == 31 ? 0xffffffffu : ((1u << (hi - lo + 1)) - 1u);
            atomicOr(&bits[w], m);
        }
    } else {
        const int* s = sel + (size_t)t * MAXSEL;
        for (int j = threadIdx.x; j < ns; j += blockDim.x) atomicOr(&bits[s[j] >> 5], 1u << (s[j] & 31));
    }
}
// one block: exclusive prefix popcount of the words (pre[w]) and the key list; *U = total
__global__ void k_uscan(const unsigned* bits, int nw, int* pre, int* keys, int* U) {
    __shared__ int part[1024];
    __shared__ int carry;
    if (threadIdx.x == 0) carry = 0;
    __syncthreads();
    for (int b0 = 0; b0 < nw; b0 += 1024) {
        const int w = b0 + threadIdx.x;
        const unsigned v = w < nw ? bits[w] : 0u;
        part[threadIdx.x] = __popc(v);
        __syncthreads();
        for (int o = 1; o < 1024; o <<= 1) {  // inclusive scan
            const int x = threadIdx.x >= o ? part[threadIdx.x - o] : 0;
            __syncthreads();
            part[threadIdx.x] += x;
            __syncthreads();
        }
        const int ex = carry + part[threadIdx.x] - __popc(v);
        if (w < nw) {
            pre[w] = ex;
            unsigned m = v;
            int j = ex;
            while (m) { const int b = __ffs(m) - 1; keys[j++] = w * 32 + b; m &= m - 1; }
        }
        __syncthreads();
        if (threadIdx.x == 1023) carry += part[1023];
        __syncthreads();
    }
    if (threadIdx.x == 0) *U = carry;
}
// r12 (prefill review F1 fix A): the unions of all query blocks of one MLA call at once: block b's bitmap / prefix
// counts at b * uw words, its size in U[b]; the key list of a block is written later (k_ukeys), only for the blocks
// that take the union path. Same bitmaps, prefix counts and key order as k_umark + k_uscan per block
__global__ void k_umark_b(const int* sel, const int* nsel, int T, int qb, int n0, unsigned* bits, int uw) {
    const int b = blockIdx.y, t = b * qb + blockIdx.x;
    if (t >= T) return;
    unsigned* bb = bits + (size_t)b * uw;
    const int pos = n0 + t, ns = nsel[t];
    if (ns < 0) {
        for (int w = threadIdx.x; w <= pos / 32; w += blockDim.x) {
            const int lo = w * 32, hi = min(pos, lo + 31);
            const unsigned m = hi - lo == 31 ? 0xffffffffu : ((1u << (hi - lo + 1)) - 1u);
            atomicOr(&bb[w], m);
        }
    } else {
        const int* s = sel + (size_t)t * MAXSEL;
        for (int j = threadIdx.x; j < ns; j += blockDim.x) atomicOr(&bb[s[j] >> 5], 1u << (s[j] & 31));
    }
}
__global__ void k_uscan_b(const unsigned* bits, int nw, int uw, int* pre, int* U) {
    __shared__ int part[1024];
    __shared__ int carry;
    const unsigned* bb = bits + (size_t)blockIdx.x * uw;
    int* pb = pre + (size_t)blockIdx.x * uw;
    if (threadIdx.x == 0) carry = 0;
    __syncthreads();
    for (int b0 = 0; b0 < nw; b0 += 1024) {
        const int w = b0 + threadIdx.x;
        const unsigned v = w < nw ? bb[w] : 0u;
        part[threadIdx.x] = __popc(v);
        __syncthreads();
        for (int o = 1; o < 1024; o <<= 1) {
            const int x = threadIdx.x >= o ? part[threadIdx.x - o] : 0;
            __syncthreads();
            part[threadIdx.x] += x;
            __syncthreads();
        }
        if (w < nw) pb[w] = carry + part[threadIdx.x] - __popc(v);
        __syncthreads();
        if (threadIdx.x == 1023) carry += part[1023];
        __syncthreads();
    }
    if (threadIdx.x == 0) U[blockIdx.x] = carry;
}
__global__ void k_ukeys(const unsigned* bits, const int* pre, int nw, int* keys) {
    const int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= nw) return;
    unsigned m = bits[w];
    int j = pre[w];
    while (m) { const int b = __ffs(m) - 1; keys[j++] = w * 32 + b; m &= m - 1; }
}
void mla_union_all(const int* sel, const int* nsel, int T, int qb, int n0, int nw, int uw, unsigned* bits, int* pre,
                   int* dU, cudaStream_t st) {
    const int nblk = (T + qb - 1) / qb;
    CUDA_CHECK(cudaMemsetAsync(bits, 0, (size_t)nblk * uw * 4, st));
    k_umark_b<<<dim3(qb, nblk), 256, 0, st>>>(sel, nsel, T, qb, n0, bits, uw);
    k_uscan_b<<<nblk, 1024, 0, st>>>(bits, nw, uw, pre, dU);
}
void mla_ukeys(const unsigned* bits, const int* pre, int nw, int* keys, cudaStream_t st) {
    k_ukeys<<<(nw + 255) / 256, 256, 0, st>>>(bits, pre, nw, keys);
}
template <class F>
__global__ void k_ugather(const typename F::lat_t* kc, const int* keys, int U, bf16* kb) {
    const int j = blockIdx.x;
    if (j >= U) return;
    if constexpr (F::ID_ != KV_BF16) {   // [glm-kv-bits] a row is unpacked once here for the 64 queries of the block
        if (threadIdx.x >= KVLR / 16) return;
        typename F::Raw r;
        uint4 o[2];
        F::load16(kc + (size_t)keys[j] * c_kst, threadIdx.x, r);
        F::bf16x16(r, o);
        uint4* d = reinterpret_cast<uint4*>(kb + (size_t)j * KVLR) + threadIdx.x * 2;
        d[0] = o[0];
        d[1] = o[1];
        return;
    }
    const uint4* s = reinterpret_cast<const uint4*>(kc + (size_t)keys[j] * c_kst);
    uint4* d = reinterpret_cast<uint4*>(kb + (size_t)j * KVLR);
    for (int i = threadIdx.x; i < KVLR / 8; i += blockDim.x) d[i] = s[i];
}
// mask[q][j] = key j visible to query q
__global__ void k_umask(const int* sel, const int* nsel, const unsigned* bits, const int* pre, const int* keys, int U,
                        int ldm, int t0, int n0, unsigned char* mask) {
    const int q = blockIdx.x, t = t0 + q, pos = n0 + t, ns = nsel[t];
    unsigned char* m = mask + (size_t)q * ldm;
    if (ns < 0) {
        for (int j = threadIdx.x; j < U; j += blockDim.x) m[j] = keys[j] <= pos;
        return;
    }
    for (int j = threadIdx.x; j < U; j += blockDim.x) m[j] = 0;
    __syncthreads();
    const int* s = sel + (size_t)t * MAXSEL;
    for (int j = threadIdx.x; j < ns; j += blockDim.x) {
        const int tok = s[j], w = tok >> 5;
        m[pre[w] + __popc(bits[w] & ((1u << (tok & 31)) - 1u))] = 1;
    }
}
// rows (q, h): masked softmax of S[row][0..U) -> P bf16
__global__ void k_usoftmax(const float* S, const unsigned char* mask, int U, int nh, bf16* P) {
    __shared__ float sh[32];
    const int row = blockIdx.x, q = row / nh;
    const float* s = S + (size_t)row * U;
    const unsigned char* m = mask + (size_t)q * U;
    float mx = -FLT_MAX;
    for (int j = threadIdx.x; j < U; j += blockDim.x) if (m[j]) mx = fmaxf(mx, s[j]);
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = mx;
    __syncthreads();
    mx = -FLT_MAX;
    for (int w = 0; w < (int)(blockDim.x >> 5); w++) mx = fmaxf(mx, sh[w]);
    __syncthreads();
    float sum = 0.f;
    for (int j = threadIdx.x; j < U; j += blockDim.x) sum += m[j] ? __expf(s[j] - mx) : 0.f;
    sum = block_sum(sum, sh);
    const float inv = 1.f / sum;
    for (int j = threadIdx.x; j < U; j += blockDim.x)
        P[(size_t)row * U + j] = __float2bfloat16(m[j] ? __expf(s[j] - mx) * inv : 0.f);
}
__global__ void k_qscale(const float* q, bf16* qb, size_t n, float scale) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        qb[i] = __float2bfloat16(q[i] * scale);
}
void mla_union(const int* sel, const int* nsel, int t0, int nb, int n0, int ctxmax, unsigned* bits, int* pre, int* keys,
               int* dU, cudaStream_t st) {
    const int nw = (n0 + t0 + nb + 31) / 32 + 1;
    CUDA_CHECK(cudaMemsetAsync(bits, 0, (size_t)nw * 4, st));
    k_umark<<<nb, 256, 0, st>>>(sel, nsel, t0, nb, n0, bits);
    k_uscan<<<1, 1024, 0, st>>>(bits, nw, pre, keys, dU);
    (void)ctxmax;
}
void mla_gather(const bf16* kc, const int* keys, int U, bf16* kb, cudaStream_t st) {
    kv_launch([&](auto x) {
        using F = decltype(x);
        k_ugather<F><<<U, 64, 0, st>>>((const typename F::lat_t*)kc, keys, U, kb);
    });
}
void mla_union_rest(const bf16* kc, const int* sel, const int* nsel, const unsigned* bits, const int* pre, const int* keys,
                    int U, int t0, int nb, int n0, bf16* kb, unsigned char* mask, cudaStream_t st) {
    mla_gather(kc, keys, U, kb, st);
    k_umask<<<nb, 256, 0, st>>>(sel, nsel, bits, pre, keys, U, (U + 7) & ~7, t0, n0, mask);
}
void usoftmax(const float* S, const unsigned char* mask, int U, int nh, int rows, bf16* P, cudaStream_t st) {
    k_usoftmax<<<rows, 256, 0, st>>>(S, mask, U, nh, P);
}
void qscale(const float* q, bf16* qb, size_t n, float scale, cudaStream_t st) { k_qscale<<<256, 256, 0, st>>>(q, qb, n, scale); }

