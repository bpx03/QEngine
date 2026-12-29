// Inkling engine: T = 1 folds (decode): q / K / V in one launch, conv, three norms, block top-8. Lines 2041-2280 of src/inkling/ink.cu before the split.
// Holds: A_qkv1, b_qkv1, k_qkv1, conv1, k_conv1, Norm3, A_rmsnorm3, b_rmsnorm3, k_rmsnorm3, block_topk, block_topk_rank.
// A piece of engine.cu, included there inside namespace ink after router.cuh; not a standalone header.
// ---- T = 1 folds (decode)
// q post (24 blocks), K and V conv + clip / norm + cache write + conv-state shift (8 + 8 blocks): one launch.
struct A_qkv1 {
    const float* P;
    int ldp;
    int offK;
    int offV;
    int full;
    const float* qs;
    const float* rs;
    const float* kw;
    const float* vw;
    float* kst;
    float* vst;
    bf16* Kc;
    bf16* Vc;
    int cap;
    int ring;
    const int* posp;
    float* Q;
    float* R;
    float* S;
    int q0 = 0, nq = NQ, kv0 = 0, nkv = NKV;   // [ink-tp-dec1] the rank's q heads [q0, q0 + nq), K / V heads [kv0, kv0 + nkv)
};
// F: the form of the K / V rows (kv_form.h; packed: full-attention layers only, q in the rotated basis), Sc: the scale plane
template <class F>
__device__ __forceinline__ void b_qkv1(const A_qkv1& A_, const dim3 bid_, const dim3 gdim_, uint8_t* Sc) {
    const auto& P = A_.P;
    const auto& ldp = A_.ldp;
    const auto& offK = A_.offK;
    const auto& offV = A_.offV;
    const auto& full = A_.full;
    const auto& qs = A_.qs;
    const auto& rs = A_.rs;
    const auto& kw = A_.kw;
    const auto& vw = A_.vw;
    const auto& kst = A_.kst;
    const auto& vst = A_.vst;
    const auto& Kc = A_.Kc;
    const auto& Vc = A_.Vc;
    const auto& cap = A_.cap;
    const auto& ring = A_.ring;
    const auto& posp = A_.posp;
    const auto& Q = A_.Q;
    const auto& R = A_.R;
    const auto& S = A_.S;

    __shared__ float red[8];
    const int b = bid_.x, i = threadIdx.x;
    const int pos = *posp;
    if (b < A_.nq) {
        const int h = A_.q0 + b;
        const float tau = full ? log_tau(pos) : 1.f;
        float q = P[OFF_Q + h * HD + i] * qs[h * HD + i];
        float s = warp_sum(q * q);
        if ((i & 31) == 0) red[i >> 5] = s;
        BSYNC(128);
        const float nrm = sqrtf(red[0] + red[1] + red[2] + red[3]);
        q = q * fminf(QK_CLIP / (nrm + 1e-6f), 1.f);
        if constexpr (F::PACKED) {
            __shared__ float xq[1][HD];
            Q[h * HD + i] = kv_rotate(q * tau, i, xq);
        } else
            Q[h * HD + i] = q * tau;
        if (i < 32) {
            float r = i < DREL ? P[OFF_R + h * DREL + i] * rs[h * DREL + i] : 0.f;
            const float rn = sqrtf(warp_sum(r * r));
            r = r * fminf(REL_CLIP / (rn + 1e-6f), 1.f);
            if (i < DREL) R[h * DREL + i] = r * tau;
            if (i == 0) S[h] = P[OFF_S + h];
        }
        return;
    }
    const int isK = b < A_.nq + A_.nkv, h = A_.kv0 + (isK ? b - A_.nq : b - A_.nq - A_.nkv), c = h * HD + i;
    const int off = isK ? offK : offV;
    float* st = isK ? kst : vst;
    const float* w = isK ? kw : vw;
    float x[4] = {P[off + c], st[2 * KVD + c], st[KVD + c], st[c]};
    float o;
    if (!full) {
        o = w[c * 4 + 3] * x[0] + w[c * 4 + 2] * x[1] + w[c * 4 + 1] * x[2] + w[c * 4 + 0] * x[3];
        o = (o + x[0]) * (1.f / sqrtf(5.f));
    } else {
        const float* dy = P + off + KVD + h * 4;
        o = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) o += (w[j * KVD + c] + dy[j]) * x[j];
        o = (o + x[0]) * (1.f / 3.f);
    }
    st[c] = x[2];
    st[KVD + c] = x[1];
    st[2 * KVD + c] = x[0];
    float s = warp_sum(o * o);
    if ((i & 31) == 0) red[i >> 5] = s;
    BSYNC(128);
    const float ssum = red[0] + red[1] + red[2] + red[3];
    if (isK) o = o * fminf(QK_CLIP / (sqrtf(ssum) + 1e-6f), 1.f);
    else o = o * rsqrtf(ssum / HD + 1e-6f);
    const int slot = ring ? pos % cap : pos;
    if constexpr (F::PACKED) {
        __shared__ float xs[1][HD];
        kv_put<F>(o, i, isK ? Kc : Vc, Sc, (size_t)h * cap + slot, !isK, xs);
    } else
        (isK ? Kc : Vc)[((size_t)h * cap + slot) * HD + i] = __float2bfloat16(o);
}
__global__ void __launch_bounds__(128) k_qkv1(const __grid_constant__ A_qkv1 A_) { b_qkv1<KvBf16>(A_, blockIdx, gridDim, nullptr); }
template <class F>
__global__ void __launch_bounds__(128) k_qkv1_f(const __grid_constant__ A_qkv1 A_, uint8_t* Sc) { b_qkv1<F>(A_, blockIdx, gridDim, Sc); }

// static conv over hidden for one token, state shift and residual: out = add + (conv(x) + x) / sqrt(5)
__device__ __forceinline__ float conv1(float x0, int c, float* st, const float* w, const float* add) {
    // [ink-1c8] review L3: the FMA chain spelled out (the contraction nvcc gave the plain expression), so k_q8w's MODE 1
    // epilogue (same chain) is bitwise this one by construction, not by the compiler's choice
    const float x1 = st[2 * H + c], x2 = st[H + c], x3 = st[c];
    const float o = __fmaf_rn(w[c * 4 + 0], x3, __fmaf_rn(w[c * 4 + 1], x2, __fmaf_rn(w[c * 4 + 3], x0, __fmul_rn(w[c * 4 + 2], x1))));
    st[c] = x2;
    st[H + c] = x1;
    st[2 * H + c] = x0;
    return __fmaf_rn(__fadd_rn(o, x0), 1.f / sqrtf(5.f), add ? add[c] : 0.f);
}
__global__ void k_conv1(const float* X, float* st, const float* w, const float* add, float* out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < H) out[c] = conv1(X[c], c, st, w, add);
}
// three RMSNorms at once (grid (T, n)): the message-gated q / k / v inputs
struct Norm3 {
    const float* x[3];
    const bf16* w[3];
    bf16* o[3];
};
struct A_rmsnorm3 {
    Norm3 a;
};
__device__ __forceinline__ void b_rmsnorm3(const A_rmsnorm3& A_, const dim3 bid_, const dim3 gdim_) {
    const auto& a = A_.a;

    __shared__ float red[33];
    const int t = bid_.x, g = bid_.y;
    float v[9], ss[1] = {0.f};
#pragma unroll
    for (int i = 0; i < 9; i++) {
        v[i] = a.x[g][(size_t)t * H + threadIdx.x + 256 * i];
        ss[0] += v[i] * v[i];
    }
    block_sum<1>(ss, red);
    const float inv = rsqrtf(ss[0] / H + 1e-6f);
#pragma unroll
    for (int i = 0; i < 9; i++) {
        const int c = threadIdx.x + 256 * i;
        a.o[g][(size_t)t * H + c] = __float2bfloat16(__bfloat162float(a.w[g][c]) * (v[i] * inv));
    }
}
__global__ void __launch_bounds__(256) k_rmsnorm3(const __grid_constant__ A_rmsnorm3 A_) { b_rmsnorm3(A_, blockIdx, gridDim); }

// top-8 inside an expert kernel: warp 0 of every block selects (the same result in every block); block (0, 0)
// publishes ids / weights for the down kernel. Leaves the expert of this block's slot in *e_out.
__device__ __forceinline__ void block_topk(const float* sc, const float* bias, int t, int slot, int* ids, float* wts,
                                           bool publish, int* e_sh) {
    if (threadIdx.x < 32) {
        const int lane = threadIdx.x;
        float s[4], v[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            s[j] = sc[(size_t)t * NE + lane + 32 * j];
            v[j] = s[j] + bias[lane + 32 * j];
        }
        float sum = 0.f, mine = 0.f;
        int myid = 0;
        for (int k = 0; k < TOPK; k++) {
            float bv = -INFINITY;
            int bi = 1 << 30;
#pragma unroll
            for (int j = 0; j < 4; j++)
                if (v[j] > bv) {
                    bv = v[j];
                    bi = lane + 32 * j;
                }
            for (int o = 16; o; o >>= 1) {
                const float v2 = __shfl_xor_sync(0xffffffffu, bv, o);
                const int i2 = __shfl_xor_sync(0xffffffffu, bi, o);
                if (v2 > bv || (v2 == bv && i2 < bi)) {
                    bv = v2;
                    bi = i2;
                }
            }
            if (bi >= NE) bi = k;   // NaN scores (review L1): a valid, distinct expert instead of an out-of-range id
            const int bj = (bi >> 5) & 3;
        const float sl = bj == 0 ? s[0] : bj == 1 ? s[1] : bj == 2 ? s[2] : s[3];
        const float sb = __shfl_sync(0xffffffffu, sl, bi & 31);
            sum += sb;
            if (lane == k) {
                mine = sb;
                myid = bi;
            }
    #pragma unroll
        for (int j = 0; j < 4; j++)
            if (bi == lane + 32 * j) v[j] = -INFINITY;
        }
        const float w = mine / (sum + 1e-20f) * ROUTE_SCALE;
        if (lane == slot) {
            e_sh[0] = myid;
            e_sh[1] = __float_as_int(w);
        }
        if (publish && lane < TOPK) {
            ids[t * TOPK + lane] = myid;
            wts[t * TOPK + lane] = w;
        }
    }
    __syncthreads();
}

// top-8 by rank (same result and the same weight arithmetic as block_topk): thread i < NE counts the values above its
// own (ties: lower index first); ranks 0..7 are the selection in block_topk's order; the sum of the selected scores in
// that order. Non-finite scores: block_topk (its NaN guard).
__device__ __forceinline__ void block_topk_rank(const float* sc, const float* bias, int* ids, float* wts, int* e_sh) {
    __shared__ float vv[NE];
    __shared__ int sid[TOPK];
    __shared__ float ssc[TOPK];
    const int i = threadIdx.x;
    float v = 0.f;
    if (i < NE) {
        v = sc[i] + bias[i];
        vv[i] = v;
    }
    const int bad = __syncthreads_or(i < NE && !isfinite(v));
    if (bad) {
        block_topk(sc, bias, 0, 0, ids, wts, true, e_sh);
        return;
    }
    if (i < NE) {
        int r = 0;
#pragma unroll 8
        for (int j = 0; j < NE; j++) {
            const float u = vv[j];
            r += (u > v) || (u == v && j < i);
        }
        if (r < TOPK) {
            sid[r] = i;
            ssc[r] = sc[i];
        }
    }
    __syncthreads();
    if (i < TOPK) {
        float sum = 0.f;
#pragma unroll
        for (int k = 0; k < TOPK; k++) sum += ssc[k];
        ids[i] = sid[i];
        wts[i] = ssc[i] / (sum + 1e-20f) * ROUTE_SCALE;
    }
    __syncthreads();
}

