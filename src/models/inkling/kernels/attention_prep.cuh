// Inkling engine: RMSNorm, q post, K / V short conv + clip / norm, conv state, static conv. Lines 1298-1419 of src/inkling/ink.cu before the split.
// Holds: A_rmsnorm, b_rmsnorm, k_rmsnorm, log_tau, k_qpost, k_kv, k_cstate, k_conv, k_add.
// A piece of engine.cu, included there inside namespace ink after hc_gate.cuh; not a standalone header.
// RMSNorm with weight: fp32 in -> bf16 out (+ optional fp32 out)
struct A_rmsnorm {
    const float* x;
    const bf16* w;
    bf16* ob;
    float* of;
};
__device__ __forceinline__ void b_rmsnorm(const A_rmsnorm& A_, const dim3 bid_, const dim3 gdim_) {
    const auto& x = A_.x;
    const auto& w = A_.w;
    const auto& ob = A_.ob;
    const auto& of = A_.of;

    __shared__ float red[33];
    const int t = bid_.x;
    float v[9], ss[1] = {0.f};
#pragma unroll
    for (int i = 0; i < 9; i++) {
        v[i] = x[(size_t)t * H + threadIdx.x + 256 * i];
        ss[0] += v[i] * v[i];
    }
    block_sum<1>(ss, red);
    const float inv = rsqrtf(ss[0] / H + 1e-6f);
#pragma unroll
    for (int i = 0; i < 9; i++) {
        const int c = threadIdx.x + 256 * i;
        const float o = __bfloat162float(w[c]) * (v[i] * inv);
        if (ob) ob[(size_t)t * H + c] = __float2bfloat16(o);
        if (of) of[(size_t)t * H + c] = o;
    }
}
__global__ void __launch_bounds__(256) k_rmsnorm(const __grid_constant__ A_rmsnorm A_) { b_rmsnorm(A_, blockIdx, gridDim); }


__device__ __forceinline__ float log_tau(int pos) {
    return 1.f + 0.1f * logf(fmaxf((float)(pos + 1) / 8192.f, 1.f));
}

// q / rel post: grid (T, NQ), 128 threads. q = clip_L2(scale * q, 22.63) [* tau]; r = clip_L2(rscale * r, 8) [* tau].
template <bool ROT>   // ROT: q in the rotated basis of the packed K / V forms (kv_form.h)
__device__ __forceinline__ void b_qpost(const float* P, int ldp, const float* qs, const float* rs, int full,
                                               const int* posp, float* Q, float* R, float* S, int h0, int dq,
                                               int dr, int ds) {   // [ink-pf3-qkv] dX: compact-layout shifts
    __shared__ float red[8];
    const int t = blockIdx.x, h = h0 + blockIdx.y, i = threadIdx.x;   // [ink-tp-pf] h0: a TP rank's first q head
    const float* p = P + (size_t)t * ldp;
    const float tau = full ? log_tau(*posp + t) : 1.f;
    float q = p[OFF_Q - dq + h * HD + i] * qs[h * HD + i];
    float s = warp_sum(q * q);
    if ((i & 31) == 0) red[i >> 5] = s;
    __syncthreads();
    const float nrm = sqrtf(red[0] + red[1] + red[2] + red[3]);
    q = q * fminf(QK_CLIP / (nrm + 1e-6f), 1.f);
    if constexpr (ROT) {
        __shared__ float xs[1][HD];
        Q[((size_t)t * NQ + h) * HD + i] = kv_rotate(q * tau, i, xs);
    } else
        Q[((size_t)t * NQ + h) * HD + i] = q * tau;
    if (i < 32) {
        float r = i < DREL ? p[OFF_R - dr + h * DREL + i] * rs[h * DREL + i] : 0.f;
        float rn = sqrtf(warp_sum(r * r));
        r = r * fminf(REL_CLIP / (rn + 1e-6f), 1.f);
        if (i < DREL) R[((size_t)t * NQ + h) * DREL + i] = r * tau;
        if (i == 0) S[(size_t)t * NQ + h] = p[OFF_S - ds + h];
    }
}
__global__ void __launch_bounds__(128) k_qpost(const float* P, int ldp, const float* qs, const float* rs, int full,
                                               const int* posp, float* Q, float* R, float* S, int h0 = 0, int dq = 0,
                                               int dr = 0, int ds = 0) {
    b_qpost<false>(P, ldp, qs, rs, full, posp, Q, R, S, h0, dq, dr, ds);
}
__global__ void __launch_bounds__(128) k_qpost_rot(const float* P, int ldp, const float* qs, const float* rs, int full,
                                               const int* posp, float* Q, float* R, float* S, int h0 = 0, int dq = 0,
                                               int dr = 0, int ds = 0) {
    b_qpost<true>(P, ldp, qs, rs, full, posp, Q, R, S, h0, dq, dr, ds);
}

// K or V: short conv over the linear output (static 4 taps on local layers, static + per-token dynamic taps per KV head
// on full layers), residual, then K: L2 clip 22.63 / V: unweighted RMSNorm, per head -> bf16 cache. grid (T, NKV), 128.
// Y = P + offY (row stride ldp); dyn = P + offDyn ([NKV][4] per token) or -1; st [3][KVD] (oldest first);
// w: local [KVD][4] (conv1d, w[3] = current token), full [4][KVD] (static_w, lag-major, lag 0 = current token).
template <class F>   // the form of the rows (kv_form.h), Sc: its scale plane
__device__ __forceinline__ void b_kv(const float* P, int ldp, int offY, int offDyn, const float* st,
                                            const float* w, int isK, bf16* cache, int cap, int ring, const int* posp, int h0, uint8_t* Sc) {
    __shared__ float red[4];
    const int t = blockIdx.x, h = h0 + blockIdx.y, c = h * HD + threadIdx.x;   // [ink-tp-pf] h0: a TP rank's first KV head
    float x[4];   // x[j] = input j tokens back
#pragma unroll
    for (int j = 0; j < 4; j++) x[j] = (t - j >= 0) ? P[(size_t)(t - j) * ldp + offY + c] : st[(3 + t - j) * KVD + c];
    float o;
    if (offDyn < 0) {
        o = w[c * 4 + 3] * x[0] + w[c * 4 + 2] * x[1] + w[c * 4 + 1] * x[2] + w[c * 4 + 0] * x[3];
        o = (o + x[0]) * (1.f / sqrtf(5.f));
    } else {
        const float* dy = P + (size_t)t * ldp + offDyn + h * 4;
        o = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) o += (w[j * KVD + c] + dy[j]) * x[j];
        o = (o + x[0]) * (1.f / 3.f);
    }
    float s = warp_sum(o * o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    const float ssum = red[0] + red[1] + red[2] + red[3];
    if (isK) o = o * fminf(QK_CLIP / (sqrtf(ssum) + 1e-6f), 1.f);
    else o = o * rsqrtf(ssum / HD + 1e-6f);
    const int pos = *posp + t;
    const int slot = ring ? pos % cap : pos;
    if constexpr (F::PACKED) {
        __shared__ float xs[1][HD];
        kv_put<F>(o, threadIdx.x, cache, Sc, (size_t)h * cap + slot, !isK, xs);
    } else
        cache[((size_t)h * cap + slot) * HD + threadIdx.x] = __float2bfloat16(o);
}
__global__ void __launch_bounds__(128) k_kv(const float* P, int ldp, int offY, int offDyn, const float* st,
                                            const float* w, int isK, bf16* cache, int cap, int ring, const int* posp, int h0 = 0) {
    b_kv<KvBf16>(P, ldp, offY, offDyn, st, w, isK, cache, cap, ring, posp, h0, nullptr);
}
template <class F>
__global__ void __launch_bounds__(128) k_kv_f(const float* P, int ldp, int offY, int offDyn, const float* st,
                                            const float* w, int isK, bf16* cache, int cap, int ring, const int* posp, int h0, uint8_t* Sc) {
    b_kv<F>(P, ldp, offY, offDyn, st, w, isK, cache, cap, ring, posp, h0, Sc);
}

// conv state update: new state = last 3 of [state, X rows]. one thread per channel.
__global__ void k_cstate(const float* X, int ldx, int T, int C, float* st, int lds = 0) {   // lds: state row stride (0: C)
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int L = lds ? lds : C;
    float old[3] = {st[c], st[L + c], st[2 * L + c]};
    for (int j = 0; j < 3; j++) st[j * L + c] = (T + j < 3) ? old[T + j] : X[(size_t)(T + j - 3) * ldx + c];
}

// static depthwise conv over hidden (attn_sconv / mlp_sconv): out = add + (conv(x) + x) / sqrt(5). (T*C threads)
__global__ void k_conv(const float* X, int T, int C, const float* st, const float* w, const float* add, float* out) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)T * C) return;
    const int t = idx / C, c = idx % C;
    float x[4];
#pragma unroll
    for (int j = 0; j < 4; j++) x[j] = (t - j >= 0) ? X[(size_t)(t - j) * C + c] : st[(3 + t - j) * C + c];
    float o = w[c * 4 + 3] * x[0] + w[c * 4 + 2] * x[1] + w[c * 4 + 1] * x[2] + w[c * 4 + 0] * x[3];
    o = (o + x[0]) * (1.f / sqrtf(5.f));
    out[idx] = (add ? add[idx] : 0.f) + o;
}

__global__ void k_add(const float* a, const float* b, float* o, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = a[i] + b[i];
}

