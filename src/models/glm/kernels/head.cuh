// GLM kernels: misc: argmax, row sums, top-k, dtype copies. Lines 3421-3557 of src/glm/glm_kernels.cu before the split.
// Holds: k_argmax, argmax_rows, k_rowse, row_se, k_topk, topk_rows, kernels_init, k_f2b, f2b, k_f2b_rows, f2b_rows, k_b2f, b2f, k_cols, copy_cols.
// A piece of kernels.cu, included there inside namespace glm after drafter_mtp.cuh; not a standalone header.
// ---------------------------------------------------------------- misc

// per row: max and its index -> out[2 r] (float bits), out[2 r + 1]
__global__ void k_argmax(const float* x, int n, int* out) {
    __shared__ float sv[32];
    __shared__ int si[32];
    const int r = blockIdx.x;
    const float* p = x + (size_t)r * n;
    float bv = -FLT_MAX;
    int bi = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        if (p[i] > bv) { bv = p[i]; bi = i; }
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = bv; si[threadIdx.x >> 5] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < (int)(blockDim.x >> 5); w++)
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) { bv = sv[w]; bi = si[w]; }
        out[2 * r] = __float_as_int(bv);
        out[2 * r + 1] = bi;
    }
}
void argmax_rows(const float* x, int n, int rows, int* out, cudaStream_t st) { k_argmax<<<rows, 1024, 0, st>>>(x, n, out); }
// per row: sum exp(x - max) with the max from k_argmax (out[2 r]) -> se[r] (softmax normaliser of the slice)
__global__ void k_rowse(const float* x, int n, const int* am, float* se) {
    __shared__ float sh[32];
    const int r = blockIdx.x;
    const float mx = __int_as_float(am[2 * r]);
    const float* p = x + (size_t)r * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += __expf(p[i] - mx);
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.f;
        for (int w = 0; w < (int)(blockDim.x >> 5); w++) t += sh[w];
        se[r] = t;
    }
}
void row_se(const float* x, int n, int rows, const int* am, float* se, cudaStream_t st) {
    k_rowse<<<rows, 1024, 0, st>>>(x, n, am, se);
}

// sampling candidates of a row slice: top-TKC (value desc, index asc) in TKC rounds (each round: the best element
// after the previous pick), plus max and sum exp((x - max) * invT) of the whole slice (global normaliser on the host)
__global__ void k_topk(const float* x, int n, const float* invT, TopK* out) {
    __shared__ float sv[32];
    __shared__ int si[32];
    __shared__ float bcv;
    __shared__ int bci;
    const int r = blockIdx.x;
    const float* p = x + (size_t)r * n;
    TopK& o = out[r];
    float pv = FLT_MAX;
    int pi = -1;
    for (int k = 0; k < TKC; k++) {
        float bv = -FLT_MAX;
        int bi = 0x7fffffff;
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const float v = p[i];
            const bool after = v < pv || (v == pv && i > pi);
            if (after && (v > bv || (v == bv && i < bi))) { bv = v; bi = i; }
        }
        for (int s = 16; s; s >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, s);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, s);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = bv; si[threadIdx.x >> 5] = bi; }
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int w = 1; w < (int)(blockDim.x >> 5); w++)
                if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) { bv = sv[w]; bi = si[w]; }
            bcv = bv; bci = bi;
            o.v[k] = bv; o.i[k] = bi;
        }
        __syncthreads();
        pv = bcv; pi = bci;
        __syncthreads();
    }
    const float mx = o.v[0], it = *invT;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += __expf((p[i] - mx) * it);
    for (int k = 16; k; k >>= 1) s += __shfl_xor_sync(0xffffffffu, s, k);
    if ((threadIdx.x & 31) == 0) sv[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.f;
        for (int w = 0; w < (int)(blockDim.x >> 5); w++) t += sv[w];
        o.mx = mx; o.se = t;
    }
}
void topk_rows(const float* x, int n, int rows, const float* invT, TopK* out, cudaStream_t st) {
    k_topk<<<rows, 1024, 0, st>>>(x, n, invT, out);
}

void kernels_init() {}

__global__ void k_f2b(const float* x, bf16* y, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        y[i] = __float2bfloat16(x[i]);
}
void f2b(const float* x, bf16* y, size_t n, cudaStream_t st) { k_f2b<<<512, 256, 0, st>>>(x, y, n); }
// y[t][0..n) = bf16(x[t * ldx + 0..n)), n % 4 == 0, ldx % 4 == 0
__global__ void k_f2b_rows(const float* x, int ldx, bf16* y, int n, int T) {
    const int n4 = n / 4;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < (size_t)T * n4; i += (size_t)gridDim.x * blockDim.x) {
        const size_t t = i / n4, c = i % n4;
        const float4 v = *reinterpret_cast<const float4*>(x + t * ldx + 4 * c);
        bf162* o = reinterpret_cast<bf162*>(y + t * n + 4 * c);
        o[0] = __floats2bfloat162_rn(v.x, v.y);
        o[1] = __floats2bfloat162_rn(v.z, v.w);
    }
}
void f2b_rows(const float* x, int ldx, bf16* y, int n, int T, cudaStream_t st) {
    k_f2b_rows<<<1024, 256, 0, st>>>(x, ldx, y, n, T);
}
__global__ void k_b2f(const bf16* x, float* y, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        y[i] = __bfloat162float(x[i]);
}
void b2f(const bf16* x, float* y, size_t n, cudaStream_t st) { k_b2f<<<512, 256, 0, st>>>(x, y, n); }

// strided copy of the q (own heads) part: [T][ld] cols [0, n) -> dense [T][n]
__global__ void k_cols(const float* x, int ld, float* y, int n) {
    const int t = blockIdx.y;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) y[(size_t)t * n + i] = x[(size_t)t * ld + i];
}
void copy_cols(const float* x, int ld, float* y, int n, int T, cudaStream_t st) {
    k_cols<<<dim3(16, T), 256, 0, st>>>(x, ld, y, n);
}

