// DSV4 kernels: head: argmax and NLL of the logits.
// Holds: k_argmax, k_nll; also k_embed (embedding rows into the hc streams, kept here by the order).
// Piece of kernels.cuh (R5 split), included in namespace dsv4 after arch/engram.cuh; not standalone.
// ---------------------------------------------------------------- misc

// embedding rows (bf16 host-pinned table rows copied to dev) -> h [n][4][5120] = row (all 4 streams), pre = e0
__global__ void k_embed(const bf16* rows, int n, float* h, float* pre) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)n * D) return;
    int i = (int)(t / D), d = (int)(t % D);
    float v = __bfloat162float(rows[t]);
    for (int s = 0; s < HC; s++) h[((size_t)i * HC + s) * D + d] = v;
    if (d < HC) pre[i * HC + d] = d == 0 ? 1.f : 0.f;
}
// argmax over V (first max), block of 1024 per row
__global__ void k_argmax(const float* x, int V_, int* out) {
    __shared__ float bv[1024];
    __shared__ int bi[1024];
    const float* r = x + (size_t)blockIdx.x * V_;
    float best = -INFINITY;
    int b = 0;
    for (int j = threadIdx.x; j < V_; j += 1024)
        if (r[j] > best) {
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
    if (threadIdx.x == 0) out[blockIdx.x] = bi[0];
}
// log-softmax NLL of the target per row (ppl check): block per row
__global__ void k_nll(const float* x, int V_, const int* tgt, float* nll) {
    __shared__ float red[32];
    __shared__ float mx_s;
    const float* r = x + (size_t)blockIdx.x * V_;
    float m = -INFINITY;
    for (int j = threadIdx.x; j < V_; j += blockDim.x) m = fmaxf(m, r[j]);
    m = warp_max(m);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : -INFINITY;
        t = warp_max(t);
        if (threadIdx.x == 0) mx_s = t;
    }
    __syncthreads();
    float M_ = mx_s, s = 0.f;
    for (int j = threadIdx.x; j < V_; j += blockDim.x) s += expf(r[j] - M_);
    s = warp_sum(s);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.f;
        for (int w = 0; w < (int)(blockDim.x >> 5); w++) t += red[w];
        nll[blockIdx.x] = logf(t) + M_ - r[tgt[blockIdx.x]];
    }
}

