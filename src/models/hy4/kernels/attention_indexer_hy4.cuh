// ---------------------------------------------------------------- [hy4-p3a] Hy4-flash FlashCompressedIndexer
// Gated 4-to-1 group key compression + 16-head ReLU MQA group scoring + top-511 group expansion + current group tail.
// Matches vLLM FlashCompressedIndexer (hy_v4_flash/nvidia/compressed_indexer.py + indexpool_ops.py + indexpool_prepare.py).
constexpr int XTAIL_RING = 16;                           // >= ICR + MAXR (power of two): safe across speculative rollback
constexpr float HY4_IDX_SCALE = 0.022097086912119606f;   // 16^-0.5 * 128^-0.5 = IH^-0.5 * IDIM^-0.5
static_assert((XTAIL_RING & (XTAIL_RING - 1)) == 0 && XTAIL_RING >= ICR + MAXR, "XTAIL_RING");
static_assert(IH == 16 && IDIM == 128 && ICR == 4 && IGTOPK == 512 && ITOPK == 2048, "Hy4 compressed_indexer geometry");

// Gather newly completed groups [g0, g0 + ng) of ICR=4 token keys each -> raw [ng * ICR][IDIM] fp32.
// Positions < s come from the retained tail ring x_tail; positions >= s come from ktok (rounded via bf16 to match
// FlashCompressedIndexer's keys.bfloat16() boundary). Block = 1 group, 128 threads = IDIM channels.
__global__ void __launch_bounds__(128) k_hy4_idx_gather(const float* __restrict__ ktok, const bf16* __restrict__ x_tail,
                                                        int s, int g0, float* __restrict__ raw) {
    const int gi = blockIdx.x, d = threadIdx.x;
    const int first = (g0 + gi) * ICR;
#pragma unroll
    for (int r = 0; r < ICR; r++) {
        const int pos = first + r;
        float v;
        if (pos < s)
            v = __bfloat162float(x_tail[(size_t)(pos & (XTAIL_RING - 1)) * IDIM + d]);
        else
            v = __bfloat162float(__float2bfloat16_rn(ktok[(size_t)(pos - s) * IDIM + d]));
        raw[((size_t)gi * ICR + r) * IDIM + d] = v;
    }
}

// Retain the last min(n, XTAIL_RING) token keys of [s, s + n) into x_tail[pos & (XTAIL_RING - 1)] as bf16.
// Runs AFTER k_hy4_idx_gather so pre-call carry tokens < s are read before overwrite.
__global__ void __launch_bounds__(128) k_hy4_idx_write_tail(const float* __restrict__ ktok, int s, int n,
                                                            bf16* __restrict__ x_tail) {
    const int nt = min(n, XTAIL_RING);
    const int idx = n - nt + blockIdx.x;
    const int pos = s + idx;
    const int d = threadIdx.x;
    x_tail[(size_t)(pos & (XTAIL_RING - 1)) * IDIM + d] = __float2bfloat16_rn(ktok[(size_t)idx * IDIM + d]);
}

// Gated pool + RMSNorm + BF16 boundary + interleaved DSA RoPE at position g * ICR -> x_ik[g][IDIM] bf16.
// Block = 1 group (g = g0 + blockIdx.x), 128 threads = IDIM channels.
__global__ void __launch_bounds__(128) k_hy4_idx_pool(const float* __restrict__ vals, const float* __restrict__ gates,
                                                      const float* __restrict__ ape, const float* __restrict__ knorm,
                                                      const float* __restrict__ cosv, const float* __restrict__ sinv,
                                                      int g0, bf16* __restrict__ x_ik) {
    __shared__ float red[4];
    __shared__ float sh[IDIM];
    const int gi = blockIdx.x, g = g0 + gi, d = threadIdx.x;
    float vl[ICR], lg[ICR];
    float mx = -INFINITY;
#pragma unroll
    for (int r = 0; r < ICR; r++) {
        const size_t off = ((size_t)gi * ICR + r) * IDIM + d;
        vl[r] = vals[off];
        lg[r] = gates[off] + ape[(size_t)r * IDIM + d];
        mx = fmaxf(mx, lg[r]);
    }
    float e[ICR], esum = 0.f;
#pragma unroll
    for (int r = 0; r < ICR; r++) {
        e[r] = expf(lg[r] - mx);
        esum += e[r];
    }
    float pooled = 0.f;
    const float inv_e = 1.f / esum;
#pragma unroll
    for (int r = 0; r < ICR; r++) pooled += vl[r] * (e[r] * inv_e);

    float ss = warp_sum(pooled * pooled);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    if (d < 32) {
        float tot = d < 4 ? red[d] : 0.f;
        tot = warp_sum(tot);
        if (d == 0) red[0] = rsqrtf(tot / (float)IDIM + RMS_EPS);
    }
    __syncthreads();
    float y = __bfloat162float(__float2bfloat16_rn(pooled * red[0] * knorm[d]));
    sh[d] = y;
    __syncthreads();
    if (d >= IDIM - RD) {
        const int jj = (d - (IDIM - RD)) >> 1;
        const int d0 = d & ~1;
        const size_t pos = (size_t)g * ICR;
        const float c = cosv[pos * 32 + jj], sn = sinv[pos * 32 + jj];
        const float a = sh[d0], b = sh[d0 + 1];
        y = (d & 1) ? (a * sn + b * c) : (a * c - b * sn);
    }
    x_ik[(size_t)g * IDIM + d] = __float2bfloat16_rn(y);
}

// Decode / small-batch (nb <= MAXR) Hy4 group scoring: score[i][g] = sum_{h=0..15} relu(q_{i,h} . k_g) * (w_{i,h} * HY4_IDX_SCALE),
// masked to -inf for g >= (pos0 + i) / ICR (strictly completed history groups; current group tail is always appended).
// Deterministic fixed butterfly reduction order (exact parity between n=1 decode and multi-row verify passes).
__global__ void __launch_bounds__(IDXSR_NT) k_hy4_idx_sr(const bf16* __restrict__ qb, const float* __restrict__ w, int nb,
                                                         const bf16* __restrict__ ik, int T, int pos0,
                                                         float* __restrict__ score, int lds) {
    __shared__ __align__(16) float qs[IH * IDIM];
    __shared__ float ws[IH];
    const int g = blockIdx.x * IDXSR_NT + threadIdx.x;
    float kf[IDIM];
    if (g < T) {
        const uint4* kp = (const uint4*)(ik + (size_t)g * IDIM);
#pragma unroll
        for (int v = 0; v < IDIM / 8; v++) {
            uint4 u = kp[v];
            const bf16* kb = (const bf16*)&u;
#pragma unroll
            for (int e = 0; e < 8; e++) kf[v * 8 + e] = __bfloat162float(kb[e]);
        }
    }
    for (int i = 0; i < nb; i++) {
        __syncthreads();
        for (int j = threadIdx.x; j < IH * IDIM; j += IDXSR_NT)
            qs[j] = __bfloat162float(qb[(size_t)i * IH * IDIM + j]);
        if (threadIdx.x < IH) ws[threadIdx.x] = w[(size_t)i * IH + threadIdx.x] * HY4_IDX_SCALE;
        __syncthreads();
        if (g >= T) continue;
        const int upper = (pos0 + i) / ICR;
        if (g >= upper) {
            score[(size_t)i * lds + g] = -INFINITY;
            continue;
        }
        float s = 0.f;
        for (int h = 0; h < IH; h++) {
            const float4* q4 = (const float4*)(qs + h * IDIM);
            float p[32];
#pragma unroll
            for (int L = 0; L < 32; L++) {
                const float4 q = q4[L];
                p[L] = q.x * kf[4 * L] + q.y * kf[4 * L + 1] + q.z * kf[4 * L + 2] + q.w * kf[4 * L + 3];
            }
#pragma unroll
            for (int L = 0; L < 16; L++) p[L] += p[L + 16];
#pragma unroll
            for (int L = 0; L < 8; L++) p[L] += p[L + 8];
#pragma unroll
            for (int L = 0; L < 4; L++) p[L] += p[L + 4];
            p[0] += p[2];
            p[1] += p[3];
            p[0] += p[1];
            s += fmaxf(p[0], 0.f) * ws[h];
        }
        score[(size_t)i * lds + g] = s;
    }
}

// Prefill Hy4 group scoring on sm_86 BF16 Tensor Cores (single m16 tile = all IH=16 heads, 8 rows/block, 64 keys/tile).
// 1 warp per query row loops over both 32-key halves -> 2x fewer ik HBM re-reads, zero extra smem/regs, bit-identical!
constexpr int HY4_IPF_R = 8;
__global__ void __launch_bounds__(256, 2) k_hy4_idx_pf(const bf16* __restrict__ qb, const float* __restrict__ w, int nb,
                                                       const bf16* __restrict__ ik, int T, int pos0,
                                                       float* __restrict__ score, int lds) {
    __shared__ __align__(16) bf16 ks[2][IPF_TK * IPF_LD];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    const int rb = blockIdx.x * HY4_IPF_R, i = rb + warp;
    const int last = min(nb, rb + HY4_IPF_R) - 1;
    const int kend = min(T, (pos0 + last) / ICR);
    const int ntile = (kend + IPF_TK - 1) / IPF_TK;
    const int ns = (int)gridDim.y;
    const int sy = (int)blockIdx.y;
    const int tpb = (ntile + ns - 1) / ns;
    const int t_begin = sy * tpb;
    const int t_end = min(ntile, t_begin + tpb);
    uint32_t a[8][4];
    if (i < nb && t_begin < t_end) {
        const bf16* q = qb + (size_t)i * IH * IDIM;
#pragma unroll
        for (int k = 0; k < 8; k++) {
            const int d = 16 * k + 2 * t4;
            a[k][0] = *(const uint32_t*)(q + (size_t)g * IDIM + d);
            a[k][1] = *(const uint32_t*)(q + (size_t)(g + 8) * IDIM + d);
            a[k][2] = *(const uint32_t*)(q + (size_t)g * IDIM + d + 8);
            a[k][3] = *(const uint32_t*)(q + (size_t)(g + 8) * IDIM + d + 8);
        }
    } else {
#pragma unroll
        for (int k = 0; k < 8; k++) a[k][0] = a[k][1] = a[k][2] = a[k][3] = 0u;
    }
    float wv0 = 0.f, wv1 = 0.f;
    if (i < nb && t_begin < t_end) {
        wv0 = w[(size_t)i * IH + g] * HY4_IDX_SCALE;
        wv1 = w[(size_t)i * IH + g + 8] * HY4_IDX_SCALE;
    }
    const int upper = i < nb ? (pos0 + i) / ICR : 0;
    auto load = [&](int tile, int buf) {
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const int ch = tid + 256 * u, kr = ch >> 4, c16 = ch & 15, key = tile * IPF_TK + kr;
            bf16* dst = &ks[buf][kr * IPF_LD + c16 * 8];
            if (key < T) {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned)__cvta_generic_to_shared(dst)),
                             "l"(ik + (size_t)key * IDIM + c16 * 8));
            } else {
                *(uint4*)dst = make_uint4(0, 0, 0, 0);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    if (t_begin < t_end) load(t_begin, 0);
    for (int tile = t_begin; tile < t_end; tile++) {
        const int buf = (tile - t_begin) & 1;
        if (tile + 1 < t_end) {
            load(tile + 1, buf ^ 1);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
        const bf16* kb = &ks[buf][0];
#pragma unroll
        for (int kh = 0; kh < 2; kh++) {
            float acc[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; nt++) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int k2 = 0; k2 < 4; k2++) {
                    uint32_t b[4];
                    ipf_ldsm_x4(b, kb + (32 * kh + 8 * nt + (lane & 7)) * IPF_LD + 32 * k2 + 8 * (lane >> 3));
                    mma16816_bf(acc[nt], a[2 * k2], b);
                    mma16816_bf(acc[nt], a[2 * k2 + 1], b + 2);
                }
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    float p = fmaxf(acc[nt][e], 0.f) * wv0 + fmaxf(acc[nt][2 + e], 0.f) * wv1;
                    p += __shfl_xor_sync(0xffffffffu, p, 4);
                    p += __shfl_xor_sync(0xffffffffu, p, 8);
                    p += __shfl_xor_sync(0xffffffffu, p, 16);
                    const int j = tile * IPF_TK + 32 * kh + 8 * nt + 2 * t4 + e;
                    if (g == 0 && i < nb && j < T) score[(size_t)i * lds + j] = j < upper ? p : -INFINITY;
                }
        }
        __syncthreads();
    }
    if (sy == ns - 1) {
        for (int rr = 0; rr < HY4_IPF_R && rb + rr < nb; rr++)
            for (int j = ntile * IPF_TK + tid; j < T; j += 256) score[(size_t)(rb + rr) * lds + j] = -INFINITY;
    }
}

// Expand top-(IGTOPK - 1) = 511 group IDs into 2044 token positions + current group causal tail (1..4 tokens)
// -> sel[i][0..ITOPK-1] (-1 padded). For p < ITOPK, selects all [0..p] verbatim.
__global__ void __launch_bounds__(256) k_hy4_idx_expand(const int* __restrict__ grp_ids, int pos0, int* __restrict__ sel) {
    const int i = blockIdx.x;
    const int p = pos0 + i;
    const int upper = p / ICR;
    int* dst = sel + (size_t)i * ITOPK;
    if (p < ITOPK) {
        for (int j = threadIdx.x; j < ITOPK; j += blockDim.x) dst[j] = j <= p ? j : -1;
        return;
    }
    const int* gi = grp_ids + (size_t)i * IGTOPK;
    constexpr int NHIST = (IGTOPK - 1) * ICR;   // 511 * 4 = 2044
    for (int j = threadIdx.x; j < ITOPK; j += blockDim.x) {
        if (j < NHIST) {
            const int g = gi[j / ICR];
            dst[j] = (g >= 0 && g < upper) ? g * ICR + (j % ICR) : -1;
        } else {
            const int tok = upper * ICR + (j - NHIST);
            dst[j] = tok <= p ? tok : -1;
        }
    }
}

