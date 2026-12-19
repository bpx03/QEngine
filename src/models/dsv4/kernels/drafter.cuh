// DSV4 kernels: DSpark draft head and verify helpers.
// Holds: k_hc_mean, k_route_d, k_markov, k_conf; also k_spin (by the order).
// Piece of kernels.cuh (R5 split), included in namespace dsv4 after kernels/steer_hc.cuh; not standalone.
// ---------------------------------------------------------------- DSpark (draft head) and verify helpers

// mean over the hc streams of rows [row0, row0 + n) of h -> out [n][ldo] (DSpark main hidden of a target layer)
__global__ void k_hc_mean(const float* h, int row0, int n, float* out, int ldo) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)n * D) return;
    int i = (int)(t / D), d = (int)(t % D);
    const float* r = h + (size_t)(row0 + i) * HC * D + d;
    out[(size_t)i * ldo + d] = (r[0] + r[D] + r[2 * D] + r[3 * D]) * 0.25f;
}
// DSpark router: logits [n][128] -> top-3 of sqrt(softplus) + bias in the TOPK-wide id layout; ids 3..5 = 128
// (a table entry that is always -1: the expert kernels write zeros for it); warp per row
__global__ void k_route_d(const float* logits, const float* bias, int n, int* ids, float* w) {
    constexpr int NEd = 128, Kd = 3;
    int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (i >= n) return;
    float sv[NEd / 32], cv[NEd / 32];
    for (int j = 0; j < NEd / 32; j++) {
        int e = j * 32 + lane;
        sv[j] = sqrtf(softplusf_(logits[(size_t)i * NEd + e]));
        cv[j] = sv[j] + bias[e];
    }
    int sel[Kd];
    float ss[Kd], sum = 0.f;
    for (int k = 0; k < Kd; k++) {
        float best = -INFINITY;
        int be = 1 << 30;
        for (int j = 0; j < NEd / 32; j++) {
            int e = j * 32 + lane;
            if (cv[j] > best || (cv[j] == best && e < be)) { best = cv[j]; be = e; }
        }
        for (int o = 16; o; o >>= 1) {
            float ob = __shfl_xor_sync(0xffffffffu, best, o);
            int oe = __shfl_xor_sync(0xffffffffu, be, o);
            if (ob > best || (ob == best && oe < be)) { best = ob; be = oe; }
        }
        if (be >= NEd) be = k;   // review r8 L1
        sel[k] = be;
        int jj = be / 32;
        ss[k] = __shfl_sync(0xffffffffu, sv[jj], be & 31);
        if ((be & 31) == lane) cv[jj] = -INFINITY;
    }
    for (int k = 0; k < Kd; k++) sum += ss[k];
    if (lane == 0)
        for (int k = 0; k < TOPK; k++) {
            ids[i * TOPK + k] = k < Kd ? sel[k] : NEd;
            w[i * TOPK + k] = k < Kd ? ss[k] / (sum + 1e-20f) * RSF : 0.f;
        }
}
// Markov bias of the draft head, one row: logits[v] += Wm[v] . emb[tok]; also emb[tok] -> embf [256] (fp32);
// warp per vocabulary row (256 bf16 = 32 lanes x 8)
__global__ void k_markov(const bf16* __restrict__ Wm, const bf16* __restrict__ emb, const int* tok, float* logits,
                         float* embf) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int tk = *tok;
    uint4 ev = *(const uint4*)(emb + (size_t)tk * 256 + lane * 8);
    const bf16* eb = (const bf16*)&ev;
    if (blockIdx.x == 0 && threadIdx.x < 32)
        for (int j = 0; j < 8; j++) embf[lane * 8 + j] = __bfloat162float(eb[j]);
    if (row >= V) return;
    uint4 wv = *(const uint4*)(Wm + (size_t)row * 256 + lane * 8);
    const bf16* wb = (const bf16*)&wv;
    float a = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) a += __bfloat162float(wb[j]) * __bfloat162float(eb[j]);
    a = warp_sum(a);
    if (lane == 0) logits[row] += a;
}
// confidence of each draft row: proj [5120 + 256] . cat(x [5120], embf [256]); block per row
// R20 diagnostic: spin for ns nanoseconds (one thread): a known delay on a stream (DSV4_SPIN_US)
__global__ void k_spin(long long ns) {
    const long long t0 = clock64();
    const long long cyc = ns * 17 / 10;   // ~1.7 GHz
    while (clock64() - t0 < cyc) {}
}
__global__ void k_conf(const float* x, const float* embf, const float* proj, float* conf) {
    __shared__ float red[32];
    const int i = blockIdx.x;
    float a = 0.f;
    for (int j = threadIdx.x; j < D + 256; j += blockDim.x)
        a += proj[j] * (j < D ? x[(size_t)i * D + j] : embf[i * 256 + j - D]);
    a = warp_sum(a);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = a;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.f;
        for (int w = 0; w < (int)(blockDim.x >> 5); w++) t += red[w];
        conf[i] = t;
    }
}
