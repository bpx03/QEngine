// ---------------------------------------------------------------- [hy4-tp] N-GPU Tensor Parallel Kernels

// On-the-fly exact RoPE (bit-identical to precomputed rope_tables using fp32 angle -> fp64 sincos,
// saving 537 MB/GPU at 1M context and 1.07 GB/GPU at 2M context).
// When rope3 != nullptr ([n][3] int32), applies Hy4 interleaved 3D M-RoPE with mrope_section=[12, 10, 10]:
// pairs 0..29 cycle axes (T, H, W) = j % 3, and pairs 30..31 use T (axis 0).
__global__ void k_rope_otf(float* x, int ldx, int n, int nh, int hd, const float* __restrict__ inv_freq,
                           int pos0, int pstride, int inverse, const int* __restrict__ rope3 = nullptr) {
    const int i = blockIdx.x;
    const int* r3 = rope3 ? (rope3 + (size_t)i * 3) : nullptr;
    const float pf0 = (float)(pos0 + i * pstride);
    for (int t = threadIdx.x; t < nh * 32; t += blockDim.x) {
        const int h = t >> 5, j = t & 31;
        const float pf = r3 ? (float)r3[j < 30 ? (j % 3) : 0] : pf0;
        float* q = x + (size_t)i * ldx + (size_t)h * hd + (hd - RD) + 2 * j;
        double sd, cd;
        sincos((double)(pf * inv_freq[j]), &sd, &cd);
        const float c = (float)cd;
        const float s = inverse ? -(float)sd : (float)sd;
        const float a = q[0], b = q[1];
        q[0] = a * c - b * s;
        q[1] = a * s + b * c;
    }
}

// On-the-fly RoPE variant of k_hy4_idx_pool (bit-identical to k_hy4_idx_pool without 537 MB tables).
__global__ void __launch_bounds__(128) k_hy4_idx_pool_otf(
    const float* __restrict__ vals, const float* __restrict__ gates,
    const float* __restrict__ ape, const float* __restrict__ knorm,
    const float* __restrict__ inv_freq, int g0, bf16* __restrict__ x_ik,
    int rope_delta = 0, const int* __restrict__ rope3 = nullptr, int r3_base = 0, int r3_n = 0) {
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
        const int gpos = g * ICR;
        const int r3i = gpos - r3_base;
        const float pf = (rope3 && r3i >= 0 && r3i < r3_n)
                             ? (float)rope3[(size_t)r3i * 3 + (jj < 30 ? (jj % 3) : 0)]
                             : (float)(gpos + rope_delta);
        double sd, cd;
        sincos((double)(pf * inv_freq[jj]), &sd, &cd);
        const float c = (float)cd, sn = (float)sd;
        const float a = sh[d0], b = sh[d0 + 1];
        y = (d & 1) ? (a * sn + b * c) : (a * c - b * sn);
    }
    x_ik[(size_t)g * IDIM + d] = __float2bfloat16_rn(y);
}

// Copy `prev` (<= WIN) history rows from an SWA ring buffer [ARING][KVW] into contiguous scratch dst[0..prev).
__global__ void k_swa_ring_in(const bf16* __restrict__ ring, int s, int prev, int kmask, bf16* __restrict__ dst) {
    const int r = blockIdx.x;
    if (r >= prev) return;
    const int src_row = (s - prev + r) & kmask;
    const uint4* sp = reinterpret_cast<const uint4*>(ring + (size_t)src_row * KVW);
    uint4* dp = reinterpret_cast<uint4*>(dst + (size_t)r * KVW);
    for (int i = threadIdx.x; i < KVW / 8; i += blockDim.x) dp[i] = sp[i];
}

// Race-free TP gather of unique KV rows into VRAM kv_stage:
//   - rows in [cur_s, cur_s + cur_n) are read from this rank's local VRAM `kv_cur`
//   - older rows < cur_s are read from shared pinned mapped host `src_kvw` (already committed in earlier steps)
__global__ void k_kv_gather_uniq_tp(
    const bf16* __restrict__ src_kvw, const bf16* __restrict__ kv_cur, int cur_s, int cur_n,
    const int* __restrict__ uniq, const int* __restrict__ stat, bf16* __restrict__ dst_stage,
    int max_rows = KV_STAGE_ROWS) {
    const int j = blockIdx.x;
    if (j >= stat[0] || j >= max_rows) return;
    const int row = uniq[j];
    const bf16* sbase = (row >= cur_s && row < cur_s + cur_n)
                            ? (kv_cur + (size_t)(row - cur_s) * KVW)
                            : (src_kvw + (size_t)row * KVW);
    const uint4* sp = reinterpret_cast<const uint4*>(sbase);
    uint4* dp = reinterpret_cast<uint4*>(dst_stage + (size_t)j * KVW);
    const int t = threadIdx.x;
    if (t < KVW / 8) dp[t] = sp[t];
}

// SM-based coalesced 16-byte copy from mapped host KV to VRAM kv_stage for short-context decode
// (bypasses the single H2D copy engine so decode attention never head-of-line blocks behind c.cp admissions).
__global__ void k_kv_copy_bf16(const bf16* __restrict__ src, bf16* __restrict__ dst, size_t n_u4) {
    const uint4* sp = reinterpret_cast<const uint4*>(src);
    uint4* dp = reinterpret_cast<uint4*>(dst);
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n_u4;
         i += (size_t)gridDim.x * blockDim.x) {
        dp[i] = sp[i];
    }
}

// Split-K BF16 GEMV using 16-byte uint4 loads (bf16x8 + dot8): 2x wider loads than k_gemv_f32k for BF16 weights.
template <int R, int KS>
__global__ void __launch_bounds__(256) k_gemv_bf16k(const bf16* __restrict__ W, int N, int K,
                                                    const float* __restrict__ x, int ldx, float* y, int ldy) {
    __shared__ float red[8][R];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * (8 / KS) + w / KS, ks = w % KS;
    const int K8 = K >> 3, seg = (K8 + KS - 1) / KS, c0 = ks * seg, c1 = min(K8, c0 + seg);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; r++) acc[r] = 0.f;
    if (row < N) {
        const uint4* wr = reinterpret_cast<const uint4*>(W + (size_t)row * K);
        int c = c0 + lane;
        for (; c + 32 < c1; c += 64) {
            const uint4 v0 = wr[c], v1 = wr[c + 32];
            float w0[8], w1[8];
            bf16x8(v0, w0);
            bf16x8(v1, w1);
#pragma unroll
            for (int r = 0; r < R; r++) {
                const float4* xp0 = reinterpret_cast<const float4*>(x + (size_t)r * ldx + (size_t)c * 8);
                const float4* xp1 = reinterpret_cast<const float4*>(x + (size_t)r * ldx + (size_t)(c + 32) * 8);
                acc[r] += dot8(w0, xp0[0], xp0[1]) + dot8(w1, xp1[0], xp1[1]);
            }
        }
        for (; c < c1; c += 32) {
            const uint4 v0 = wr[c];
            float w0[8];
            bf16x8(v0, w0);
#pragma unroll
            for (int r = 0; r < R; r++) {
                const float4* xp0 = reinterpret_cast<const float4*>(x + (size_t)r * ldx + (size_t)c * 8);
                acc[r] += dot8(w0, xp0[0], xp0[1]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        const float t = warp_sum(acc[r]);
        if (lane == 0) red[w][r] = t;
    }
    __syncthreads();
    if (row < N && ks == 0 && lane == 0) {
#pragma unroll
        for (int r = 0; r < R; r++) {
            float s = red[w][r];
#pragma unroll
            for (int u = 1; u < KS; u++) s += red[w + u][r];
            y[(size_t)r * ldy + row] = s;
        }
    }
}

// Fused per-head V projection GEMV for decode / verify (R = 1..MAXR):
//   v[r][h][j] = sum_{k=0..HD-1} a_wv[h][j][k] * o[r][h][k]
// Replaces k_to_bf16s + cublasGemmStridedBatchedEx on decode with 16-byte uint4 loads (zero round-trip).
template <int R>
__global__ void __launch_bounds__(256) k_wv_gemv_bf16(const bf16* __restrict__ W_wv, int anh,
                                                      const float* __restrict__ o, float* __restrict__ v) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= anh * VD) return;
    const int h = row / VD;
    const uint4* wr = reinterpret_cast<const uint4*>(W_wv + (size_t)row * HD);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; r++) acc[r] = 0.f;
    // HD = 512 -> HD / 8 = 64 uint4s -> exactly 2 iterations per warp!
#pragma unroll
    for (int c = lane; c < HD / 8; c += 32) {
        const uint4 wv = wr[c];
        float wf[8];
        bf16x8(wv, wf);
#pragma unroll
        for (int r = 0; r < R; r++) {
            const float4* xp = reinterpret_cast<const float4*>(o + ((size_t)r * anh + h) * HD + c * 8);
            acc[r] += dot8(wf, xp[0], xp[1]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        const float t = warp_sum(acc[r]);
        if (lane == 0) v[(size_t)r * anh * VD + row] = t;
    }
}

// [hy4-w4b] Deterministic R=1 cold-expert assignment matching Hy4CpuLane::run_layer.
__device__ __forceinline__ bool hy4_r1_on_cpu(
    int choice, int slot, const int* __restrict__ rids, const float* __restrict__ rw,
    const int* __restrict__ d_dslot, int cpu_pct) {
    if (slot >= 0 || cpu_pct <= 0) return false;
    if (cpu_pct >= 100) return true;
    int n_elig = 0, my_idx = 0;
    const int base = (choice / TOPK) * TOPK;
    for (int c = 0; c < TOPK; c++) {
        if (rw[base + c] == 0.f) continue;
        const int e = rids[base + c];
        if (e < 0 || e >= NE) continue;
        if (!d_dslot || d_dslot[e] < 0) {
            if (base + c == choice) my_idx = n_elig;
            n_elig++;
        }
    }
    const int quota = (n_elig * cpu_pct + 50) / 100;
    return my_idx < quota;
}

// TP-sliced W8A16 Gate+Up + clamped SwiGLU + router weight for decode (R = 1..MAXR unbatched).
// Grid: dim3(2 * inter_r / 16, R * TOPK), Block: 128 (4 warps).
__global__ void __launch_bounds__(128, 4) k_hy4_moe_gu_q8_tp(
    const int* __restrict__ rids, const float* __restrict__ rw, const int* __restrict__ d_dslot,
    const char* __restrict__ pool_base, const char* __restrict__ d_host_arena,
    int inter_r, size_t sl_bytes, size_t gu_s_off,
    const bf16* __restrict__ xl, bf16* __restrict__ act, int cpu_pct = 0,
    const int* __restrict__ d_cold_idx = nullptr) {
    constexpr int K = ELAT;
    constexpr int GROUPS = K >> 7;
    constexpr int NWARPS = 4;
    constexpr int GW = GROUPS / NWARPS;
    static_assert(GROUPS % NWARPS == 0, "ELAT groups must divide by 4 warps");

    const int r = blockIdx.x;
    const int choice = blockIdx.y;
    const int row = choice / TOPK;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;

    const float wgt = rw[choice];
    if (wgt == 0.f) {
        if (warp == 0 && t == 0) act[(size_t)choice * inter_r + r * 8 + g] = __float2bfloat16(0.f);
        return;
    }

    const int e = rids[choice];
    const int slot = d_dslot ? d_dslot[e] : -1;
    if (hy4_r1_on_cpu(choice, slot, rids, rw, d_dslot, cpu_pct)) {
        if (warp == 0 && t == 0) act[(size_t)choice * inter_r + r * 8 + g] = __float2bfloat16(0.f);
        return;
    }
    const int cidx = (slot < 0 && d_cold_idx) ? d_cold_idx[e] : e;
    const char* slab = (slot >= 0) ? (pool_base + (size_t)slot * sl_bytes)
                                   : (d_host_arena + (size_t)cidx * sl_bytes);
    const uint4* qp = reinterpret_cast<const uint4*>(slab) + (size_t)r * (K >> 5) * 32 + lane;
    const bf16* sp = reinterpret_cast<const bf16*>(slab + gu_s_off) + (size_t)r * GROUPS * 16;
    const int gb = warp * GW;

    uint4 wv[GW][4];
    float sgv[GW][2];
#pragma unroll
    for (int a2 = 0; a2 < GW; a2++) {
        const int gi = gb + a2;
#pragma unroll
        for (int i = 0; i < 4; i++) wv[a2][i] = hy4_ldg_stream(qp + (size_t)(gi * 4 + i) * 32);
        sgv[a2][0] = __bfloat162float(sp[gi * 16 + g]);
        sgv[a2][1] = __bfloat162float(sp[gi * 16 + g + 8]);
    }

    const bool ok = (g == 0);
    const bf16* xr = xl + (size_t)row * K + 2 * t;
    float acc0 = 0.f, acc2 = 0.f;
#pragma unroll
    for (int a2 = 0; a2 < GW; a2++) {
        const int gi = gb + a2;
        float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
            for (int st = 0; st < 2; st++) {
                const int k0 = gi * 128 + (2 * i + st) * 16;
                const uint32_t wa = (st ? wv[a2][i].z : wv[a2][i].x) ^ 0x80808080u;
                const uint32_t wb = (st ? wv[a2][i].w : wv[a2][i].y) ^ 0x80808080u;
                const uint32_t a[4] = {hy4_q8_i2(wa, HY4_Q8_SEL_LO), hy4_q8_i2(wb, HY4_Q8_SEL_LO),
                                       hy4_q8_i2(wa, HY4_Q8_SEL_HI), hy4_q8_i2(wb, HY4_Q8_SEL_HI)};
                hy4_mma_f16(c, a, hy4_load_x2_f16(xr + k0, ok), hy4_load_x2_f16(xr + k0 + 8, ok));
            }
        acc0 += c[0] * sgv[a2][0];
        acc2 += c[2] * sgv[a2][1];
    }

    __shared__ float red[NWARPS][8][2];
    if (t == 0) {
        red[warp][g][0] = acc0;
        red[warp][g][1] = acc2;
    }
    __syncthreads();
    if (warp == 0 && t == 0) {
        float gv = red[0][g][0] + red[1][g][0] + red[2][g][0] + red[3][g][0];
        float uv = red[0][g][1] + red[1][g][1] + red[2][g][1] + red[3][g][1];
        gv = fminf(gv, CLAMP);
        uv = fminf(fmaxf(uv, -CLAMP), CLAMP);
        act[(size_t)choice * inter_r + r * 8 + g] = __float2bfloat16(wgt * (siluf_(gv) * uv));
    }
}

// TP-sliced expert-batched W8A16 Gate+Up + SwiGLU for multi-row verify (2 <= R <= MAXR).
// Grid: dim3(2 * inter_r / 16, R * TOPK), Block: 128 (4 warps).
__global__ void __launch_bounds__(128, 4) k_hy4_moe_gu_q8_b_tp(
    const int* __restrict__ nuniq, const int* __restrict__ uexp, const int* __restrict__ ucnt,
    const int* __restrict__ uchoice, const float* __restrict__ rw, const int* __restrict__ d_dslot,
    const char* __restrict__ pool_base, const char* __restrict__ d_host_arena,
    int inter_r, size_t sl_bytes, size_t gu_s_off,
    const bf16* __restrict__ xl, bf16* __restrict__ act, const uint8_t* __restrict__ u_cpu = nullptr,
    const int* __restrict__ d_cold_idx = nullptr) {
    constexpr int K = ELAT;
    constexpr int GROUPS = K >> 7;
    constexpr int NWARPS = 4;
    constexpr int GW = GROUPS / NWARPS;

    const int u = blockIdx.y;
    if (u >= *nuniq) return;
    if (u_cpu && u_cpu[u]) return;

    const int r = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;

    const int e = uexp[u];
    const int cnt = ucnt[u];
    const int* uch = uchoice + u * MAXR;

    const int slot = d_dslot ? d_dslot[e] : -1;
    const int cidx = (slot < 0 && d_cold_idx) ? d_cold_idx[e] : e;
    const char* slab = (slot >= 0) ? (pool_base + (size_t)slot * sl_bytes)
                                   : (d_host_arena + (size_t)cidx * sl_bytes);
    const uint4* qp = reinterpret_cast<const uint4*>(slab) + (size_t)r * (K >> 5) * 32 + lane;
    const bf16* sp = reinterpret_cast<const bf16*>(slab + gu_s_off) + (size_t)r * GROUPS * 16;
    const int gb = warp * GW;

    uint4 wv[GW][4];
    float sgv[GW][2];
#pragma unroll
    for (int a2 = 0; a2 < GW; a2++) {
        const int gi = gb + a2;
#pragma unroll
        for (int i = 0; i < 4; i++) wv[a2][i] = hy4_ldg_stream(qp + (size_t)(gi * 4 + i) * 32);
        sgv[a2][0] = __bfloat162float(sp[gi * 16 + g]);
        sgv[a2][1] = __bfloat162float(sp[gi * 16 + g + 8]);
    }

    const bool ok = (g < cnt);
    const int my_row = ok ? (uch[g] / TOPK) : 0;
    const bf16* xr = xl + (size_t)my_row * K + 2 * t;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
#pragma unroll
    for (int a2 = 0; a2 < GW; a2++) {
        const int gi = gb + a2;
        float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
            for (int st = 0; st < 2; st++) {
                const int k0 = gi * 128 + (2 * i + st) * 16;
                const uint32_t wa = (st ? wv[a2][i].z : wv[a2][i].x) ^ 0x80808080u;
                const uint32_t wb = (st ? wv[a2][i].w : wv[a2][i].y) ^ 0x80808080u;
                const uint32_t a[4] = {hy4_q8_i2(wa, HY4_Q8_SEL_LO), hy4_q8_i2(wb, HY4_Q8_SEL_LO),
                                       hy4_q8_i2(wa, HY4_Q8_SEL_HI), hy4_q8_i2(wb, HY4_Q8_SEL_HI)};
                hy4_mma_f16(c, a, hy4_load_x2_f16(xr + k0, ok), hy4_load_x2_f16(xr + k0 + 8, ok));
            }
        acc0 += c[0] * sgv[a2][0];
        acc1 += c[1] * sgv[a2][0];
        acc2 += c[2] * sgv[a2][1];
        acc3 += c[3] * sgv[a2][1];
    }

    __shared__ float red[NWARPS][MAXR][8][2];
    const int col0 = 2 * t, col1 = 2 * t + 1;
    if (col0 < cnt) {
        red[warp][col0][g][0] = acc0;
        red[warp][col0][g][1] = acc2;
    }
    if (col1 < cnt) {
        red[warp][col1][g][0] = acc1;
        red[warp][col1][g][1] = acc3;
    }
    __syncthreads();
    if (warp == 0) {
        if (col0 < cnt) {
            const int ch = uch[col0];
            float gv = red[0][col0][g][0] + red[1][col0][g][0] + red[2][col0][g][0] + red[3][col0][g][0];
            float uv = red[0][col0][g][1] + red[1][col0][g][1] + red[2][col0][g][1] + red[3][col0][g][1];
            gv = fminf(gv, CLAMP);
            uv = fminf(fmaxf(uv, -CLAMP), CLAMP);
            act[(size_t)ch * inter_r + r * 8 + g] = __float2bfloat16(rw[ch] * (siluf_(gv) * uv));
        }
        if (col1 < cnt) {
            const int ch = uch[col1];
            float gv = red[0][col1][g][0] + red[1][col1][g][0] + red[2][col1][g][0] + red[3][col1][g][0];
            float uv = red[0][col1][g][1] + red[1][col1][g][1] + red[2][col1][g][1] + red[3][col1][g][1];
            gv = fminf(gv, CLAMP);
            uv = fminf(fmaxf(uv, -CLAMP), CLAMP);
            act[(size_t)ch * inter_r + r * 8 + g] = __float2bfloat16(rw[ch] * (siluf_(gv) * uv));
        }
    }
}

// TP-sliced W8A16 Down projection for decode (R = 1..MAXR unbatched).
// Supports arbitrary `ng` in [1..12]; specialized compile-time paths for common divisors (1,2,3,4,6,12)
// and a general dynamic loop when NG_R == 0.
template <int NG_R, int NWARPS>
__global__ void __launch_bounds__(NWARPS * 32, 4) k_hy4_moe_dn_q8_tp(
    const int* __restrict__ rids, const float* __restrict__ rw, const int* __restrict__ d_dslot,
    const char* __restrict__ pool_base, const char* __restrict__ d_host_arena,
    int ng_rt, size_t sl_bytes, size_t dn_q_off, size_t dn_s_off,
    const bf16* __restrict__ act, float* __restrict__ ychoice, int cpu_pct = 0,
    const int* __restrict__ d_cold_idx = nullptr) {
    const int ng = NG_R > 0 ? NG_R : ng_rt;
    const int K = ng * 128;
    const int r = blockIdx.x;
    const int choice = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;

    if (rw[choice] == 0.f) {
        if (warp == 0 && t == 0) {
            ychoice[(size_t)choice * ELAT + r * 16 + g] = 0.f;
            ychoice[(size_t)choice * ELAT + r * 16 + g + 8] = 0.f;
        }
        return;
    }

    const int e = rids[choice];
    const int slot = d_dslot ? d_dslot[e] : -1;
    if (hy4_r1_on_cpu(choice, slot, rids, rw, d_dslot, cpu_pct)) {
        if (warp == 0 && t == 0) {
            ychoice[(size_t)choice * ELAT + r * 16 + g] = 0.f;
            ychoice[(size_t)choice * ELAT + r * 16 + g + 8] = 0.f;
        }
        return;
    }
    const int cidx = (slot < 0 && d_cold_idx) ? d_cold_idx[e] : e;
    const char* slab = (slot >= 0) ? (pool_base + (size_t)slot * sl_bytes)
                                   : (d_host_arena + (size_t)cidx * sl_bytes);
    const uint4* qp = reinterpret_cast<const uint4*>(slab + dn_q_off) + (size_t)r * (K >> 5) * 32 + lane;
    const bf16* sp = reinterpret_cast<const bf16*>(slab + dn_s_off) + (size_t)r * ng * 16;

    const bool ok = (g == 0);
    const bf16* xr = act + (size_t)choice * K + 2 * t;
    float acc0 = 0.f, acc2 = 0.f;

    if constexpr (NG_R > 0) {
        constexpr int GW = NG_R / NWARPS;
        const int gb = warp * GW;
        uint4 wv[GW][4];
        float sgv[GW][2];
#pragma unroll
        for (int a2 = 0; a2 < GW; a2++) {
            const int gi = gb + a2;
#pragma unroll
            for (int i = 0; i < 4; i++) wv[a2][i] = hy4_ldg_stream(qp + (size_t)(gi * 4 + i) * 32);
            sgv[a2][0] = __bfloat162float(sp[gi * 16 + g]);
            sgv[a2][1] = __bfloat162float(sp[gi * 16 + g + 8]);
        }
#pragma unroll
        for (int a2 = 0; a2 < GW; a2++) {
            const int gi = gb + a2;
            float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int st = 0; st < 2; st++) {
                    const int k0 = gi * 128 + (2 * i + st) * 16;
                    const uint32_t wa = (st ? wv[a2][i].z : wv[a2][i].x) ^ 0x80808080u;
                    const uint32_t wb = (st ? wv[a2][i].w : wv[a2][i].y) ^ 0x80808080u;
                    const uint32_t a[4] = {hy4_q8_i2(wa, HY4_Q8_SEL_LO), hy4_q8_i2(wb, HY4_Q8_SEL_LO),
                                           hy4_q8_i2(wa, HY4_Q8_SEL_HI), hy4_q8_i2(wb, HY4_Q8_SEL_HI)};
                    hy4_mma_f16(c, a, hy4_load_x2_f16(xr + k0, ok), hy4_load_x2_f16(xr + k0 + 8, ok));
                }
            acc0 += c[0] * sgv[a2][0];
            acc2 += c[2] * sgv[a2][1];
        }
    } else {
        for (int gi = warp; gi < ng; gi += NWARPS) {
            uint4 wv[4];
#pragma unroll
            for (int i = 0; i < 4; i++) wv[i] = hy4_ldg_stream(qp + (size_t)(gi * 4 + i) * 32);
            const float s0 = __bfloat162float(sp[gi * 16 + g]);
            const float s1 = __bfloat162float(sp[gi * 16 + g + 8]);
            float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int st = 0; st < 2; st++) {
                    const int k0 = gi * 128 + (2 * i + st) * 16;
                    const uint32_t wa = (st ? wv[i].z : wv[i].x) ^ 0x80808080u;
                    const uint32_t wb = (st ? wv[i].w : wv[i].y) ^ 0x80808080u;
                    const uint32_t a[4] = {hy4_q8_i2(wa, HY4_Q8_SEL_LO), hy4_q8_i2(wb, HY4_Q8_SEL_LO),
                                           hy4_q8_i2(wa, HY4_Q8_SEL_HI), hy4_q8_i2(wb, HY4_Q8_SEL_HI)};
                    hy4_mma_f16(c, a, hy4_load_x2_f16(xr + k0, ok), hy4_load_x2_f16(xr + k0 + 8, ok));
                }
            acc0 += c[0] * s0;
            acc2 += c[2] * s1;
        }
    }

    if constexpr (NWARPS == 1) {
        if (t == 0) {
            ychoice[(size_t)choice * ELAT + r * 16 + g] = acc0;
            ychoice[(size_t)choice * ELAT + r * 16 + g + 8] = acc2;
        }
    } else {
        __shared__ float red[NWARPS][8][2];
        if (t == 0) {
            red[warp][g][0] = acc0;
            red[warp][g][1] = acc2;
        }
        __syncthreads();
        if (warp == 0 && t == 0) {
            float s0 = 0.f, s1 = 0.f;
#pragma unroll
            for (int w = 0; w < NWARPS; w++) {
                s0 += red[w][g][0];
                s1 += red[w][g][1];
            }
            ychoice[(size_t)choice * ELAT + r * 16 + g] = s0;
            ychoice[(size_t)choice * ELAT + r * 16 + g + 8] = s1;
        }
    }
}

// TP-sliced expert-batched W8A16 Down projection for multi-row verify (2 <= R <= MAXR).
template <int NG_R, int NWARPS>
__global__ void __launch_bounds__(NWARPS * 32, 4) k_hy4_moe_dn_q8_b_tp(
    const int* __restrict__ nuniq, const int* __restrict__ uexp, const int* __restrict__ ucnt,
    const int* __restrict__ uchoice, const int* __restrict__ d_dslot,
    const char* __restrict__ pool_base, const char* __restrict__ d_host_arena,
    int ng_rt, size_t sl_bytes, size_t dn_q_off, size_t dn_s_off,
    const bf16* __restrict__ act, float* __restrict__ ychoice,
    const uint8_t* __restrict__ u_cpu = nullptr, const int* __restrict__ d_cold_idx = nullptr) {
    const int u = blockIdx.y;
    if (u >= *nuniq) return;

    const int ng = NG_R > 0 ? NG_R : ng_rt;
    const int K = ng * 128;
    const int r = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;

    const int e = uexp[u];
    const int cnt = ucnt[u];
    const int* uch = uchoice + u * MAXR;

    if (u_cpu && u_cpu[u]) {
        if (warp == 0) {
            const int col0 = 2 * t, col1 = 2 * t + 1;
            if (col0 < cnt) {
                const int ch = uch[col0];
                ychoice[(size_t)ch * ELAT + r * 16 + g] = 0.f;
                ychoice[(size_t)ch * ELAT + r * 16 + g + 8] = 0.f;
            }
            if (col1 < cnt) {
                const int ch = uch[col1];
                ychoice[(size_t)ch * ELAT + r * 16 + g] = 0.f;
                ychoice[(size_t)ch * ELAT + r * 16 + g + 8] = 0.f;
            }
        }
        return;
    }

    const int slot = d_dslot ? d_dslot[e] : -1;
    const int cidx = (slot < 0 && d_cold_idx) ? d_cold_idx[e] : e;
    const char* slab = (slot >= 0) ? (pool_base + (size_t)slot * sl_bytes)
                                   : (d_host_arena + (size_t)cidx * sl_bytes);
    const uint4* qp = reinterpret_cast<const uint4*>(slab + dn_q_off) + (size_t)r * (K >> 5) * 32 + lane;
    const bf16* sp = reinterpret_cast<const bf16*>(slab + dn_s_off) + (size_t)r * ng * 16;

    const bool ok = (g < cnt);
    const int my_ch = ok ? uch[g] : 0;
    const bf16* xr = act + (size_t)my_ch * K + 2 * t;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;

    if constexpr (NG_R > 0) {
        constexpr int GW = NG_R / NWARPS;
        const int gb = warp * GW;
        uint4 wv[GW][4];
        float sgv[GW][2];
#pragma unroll
        for (int a2 = 0; a2 < GW; a2++) {
            const int gi = gb + a2;
#pragma unroll
            for (int i = 0; i < 4; i++) wv[a2][i] = hy4_ldg_stream(qp + (size_t)(gi * 4 + i) * 32);
            sgv[a2][0] = __bfloat162float(sp[gi * 16 + g]);
            sgv[a2][1] = __bfloat162float(sp[gi * 16 + g + 8]);
        }
#pragma unroll
        for (int a2 = 0; a2 < GW; a2++) {
            const int gi = gb + a2;
            float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int st = 0; st < 2; st++) {
                    const int k0 = gi * 128 + (2 * i + st) * 16;
                    const uint32_t wa = (st ? wv[a2][i].z : wv[a2][i].x) ^ 0x80808080u;
                    const uint32_t wb = (st ? wv[a2][i].w : wv[a2][i].y) ^ 0x80808080u;
                    const uint32_t a[4] = {hy4_q8_i2(wa, HY4_Q8_SEL_LO), hy4_q8_i2(wb, HY4_Q8_SEL_LO),
                                           hy4_q8_i2(wa, HY4_Q8_SEL_HI), hy4_q8_i2(wb, HY4_Q8_SEL_HI)};
                    hy4_mma_f16(c, a, hy4_load_x2_f16(xr + k0, ok), hy4_load_x2_f16(xr + k0 + 8, ok));
                }
            acc0 += c[0] * sgv[a2][0];
            acc1 += c[1] * sgv[a2][0];
            acc2 += c[2] * sgv[a2][1];
            acc3 += c[3] * sgv[a2][1];
        }
    } else {
        for (int gi = warp; gi < ng; gi += NWARPS) {
            uint4 wv[4];
#pragma unroll
            for (int i = 0; i < 4; i++) wv[i] = hy4_ldg_stream(qp + (size_t)(gi * 4 + i) * 32);
            const float s0 = __bfloat162float(sp[gi * 16 + g]);
            const float s1 = __bfloat162float(sp[gi * 16 + g + 8]);
            float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int st = 0; st < 2; st++) {
                    const int k0 = gi * 128 + (2 * i + st) * 16;
                    const uint32_t wa = (st ? wv[i].z : wv[i].x) ^ 0x80808080u;
                    const uint32_t wb = (st ? wv[i].w : wv[i].y) ^ 0x80808080u;
                    const uint32_t a[4] = {hy4_q8_i2(wa, HY4_Q8_SEL_LO), hy4_q8_i2(wb, HY4_Q8_SEL_LO),
                                           hy4_q8_i2(wa, HY4_Q8_SEL_HI), hy4_q8_i2(wb, HY4_Q8_SEL_HI)};
                    hy4_mma_f16(c, a, hy4_load_x2_f16(xr + k0, ok), hy4_load_x2_f16(xr + k0 + 8, ok));
                }
            acc0 += c[0] * s0;
            acc1 += c[1] * s0;
            acc2 += c[2] * s1;
            acc3 += c[3] * s1;
        }
    }

    const int col0 = 2 * t, col1 = 2 * t + 1;
    if constexpr (NWARPS == 1) {
        if (col0 < cnt) {
            const int ch = uch[col0];
            ychoice[(size_t)ch * ELAT + r * 16 + g] = acc0;
            ychoice[(size_t)ch * ELAT + r * 16 + g + 8] = acc2;
        }
        if (col1 < cnt) {
            const int ch = uch[col1];
            ychoice[(size_t)ch * ELAT + r * 16 + g] = acc1;
            ychoice[(size_t)ch * ELAT + r * 16 + g + 8] = acc3;
        }
    } else {
        __shared__ float red[NWARPS][MAXR][8][2];
        if (col0 < cnt) {
            red[warp][col0][g][0] = acc0;
            red[warp][col0][g][1] = acc2;
        }
        if (col1 < cnt) {
            red[warp][col1][g][0] = acc1;
            red[warp][col1][g][1] = acc3;
        }
        __syncthreads();
        if (warp == 0) {
            if (col0 < cnt) {
                const int ch = uch[col0];
                float s0 = 0.f, s1 = 0.f;
#pragma unroll
                for (int w = 0; w < NWARPS; w++) { s0 += red[w][col0][g][0]; s1 += red[w][col0][g][1]; }
                ychoice[(size_t)ch * ELAT + r * 16 + g] = s0;
                ychoice[(size_t)ch * ELAT + r * 16 + g + 8] = s1;
            }
            if (col1 < cnt) {
                const int ch = uch[col1];
                float s0 = 0.f, s1 = 0.f;
#pragma unroll
                for (int w = 0; w < NWARPS; w++) { s0 += red[w][col1][g][0]; s1 += red[w][col1][g][1]; }
                ychoice[(size_t)ch * ELAT + r * 16 + g] = s0;
                ychoice[(size_t)ch * ELAT + r * 16 + g + 8] = s1;
            }
        }
    }
}

inline void launch_hy4_moe_dn_q8_tp(
    int ng, int R, const int* rids, const float* rw, const int* d_dslot,
    const char* pool_base, const char* d_host_arena, size_t sl_bytes, size_t dn_q_off, size_t dn_s_off,
    const bf16* act, float* ychoice, cudaStream_t st, int cpu_pct = 0, const int* d_cold_idx = nullptr) {
    const dim3 grid(ELAT / 16, R * TOPK);
    switch (ng) {
        case 1:  k_hy4_moe_dn_q8_tp<1, 1><<<grid, 32, 0, st>>>(rids, rw, d_dslot, pool_base, d_host_arena, ng, sl_bytes, dn_q_off, dn_s_off, act, ychoice, cpu_pct, d_cold_idx); break;
        case 2:  k_hy4_moe_dn_q8_tp<2, 2><<<grid, 64, 0, st>>>(rids, rw, d_dslot, pool_base, d_host_arena, ng, sl_bytes, dn_q_off, dn_s_off, act, ychoice, cpu_pct, d_cold_idx); break;
        case 3:  k_hy4_moe_dn_q8_tp<3, 3><<<grid, 96, 0, st>>>(rids, rw, d_dslot, pool_base, d_host_arena, ng, sl_bytes, dn_q_off, dn_s_off, act, ychoice, cpu_pct, d_cold_idx); break;
        case 4:  k_hy4_moe_dn_q8_tp<4, 4><<<grid, 128, 0, st>>>(rids, rw, d_dslot, pool_base, d_host_arena, ng, sl_bytes, dn_q_off, dn_s_off, act, ychoice, cpu_pct, d_cold_idx); break;
        case 6:  k_hy4_moe_dn_q8_tp<6, 3><<<grid, 96, 0, st>>>(rids, rw, d_dslot, pool_base, d_host_arena, ng, sl_bytes, dn_q_off, dn_s_off, act, ychoice, cpu_pct, d_cold_idx); break;
        case 12: k_hy4_moe_dn_q8_tp<12, 4><<<grid, 128, 0, st>>>(rids, rw, d_dslot, pool_base, d_host_arena, ng, sl_bytes, dn_q_off, dn_s_off, act, ychoice, cpu_pct, d_cold_idx); break;
        default: k_hy4_moe_dn_q8_tp<0, 4><<<grid, 128, 0, st>>>(rids, rw, d_dslot, pool_base, d_host_arena, ng, sl_bytes, dn_q_off, dn_s_off, act, ychoice, cpu_pct, d_cold_idx); break;
    }
}

inline void launch_hy4_moe_dn_q8_b_tp(
    int ng, int R, const int* nuniq, const int* uexp, const int* ucnt, const int* uchoice,
    const int* d_dslot, const char* pool_base, const char* d_host_arena,
    size_t sl_bytes, size_t dn_q_off, size_t dn_s_off,
    const bf16* act, float* ychoice, cudaStream_t st, const uint8_t* u_cpu = nullptr,
    const int* d_cold_idx = nullptr) {
    const dim3 grid(ELAT / 16, R * TOPK);
    switch (ng) {
        case 1:  k_hy4_moe_dn_q8_b_tp<1, 1><<<grid, 32, 0, st>>>(nuniq, uexp, ucnt, uchoice, d_dslot, pool_base, d_host_arena, ng, sl_bytes, dn_q_off, dn_s_off, act, ychoice, u_cpu, d_cold_idx); break;
        case 2:  k_hy4_moe_dn_q8_b_tp<2, 2><<<grid, 64, 0, st>>>(nuniq, uexp, ucnt, uchoice, d_dslot, pool_base, d_host_arena, ng, sl_bytes, dn_q_off, dn_s_off, act, ychoice, u_cpu, d_cold_idx); break;
        case 3:  k_hy4_moe_dn_q8_b_tp<3, 3><<<grid, 96, 0, st>>>(nuniq, uexp, ucnt, uchoice, d_dslot, pool_base, d_host_arena, ng, sl_bytes, dn_q_off, dn_s_off, act, ychoice, u_cpu, d_cold_idx); break;
        case 4:  k_hy4_moe_dn_q8_b_tp<4, 4><<<grid, 128, 0, st>>>(nuniq, uexp, ucnt, uchoice, d_dslot, pool_base, d_host_arena, ng, sl_bytes, dn_q_off, dn_s_off, act, ychoice, u_cpu, d_cold_idx); break;
        case 6:  k_hy4_moe_dn_q8_b_tp<6, 3><<<grid, 96, 0, st>>>(nuniq, uexp, ucnt, uchoice, d_dslot, pool_base, d_host_arena, ng, sl_bytes, dn_q_off, dn_s_off, act, ychoice, u_cpu, d_cold_idx); break;
        case 12: k_hy4_moe_dn_q8_b_tp<12, 4><<<grid, 128, 0, st>>>(nuniq, uexp, ucnt, uchoice, d_dslot, pool_base, d_host_arena, ng, sl_bytes, dn_q_off, dn_s_off, act, ychoice, u_cpu, d_cold_idx); break;
        default: k_hy4_moe_dn_q8_b_tp<0, 4><<<grid, 128, 0, st>>>(nuniq, uexp, ucnt, uchoice, d_dslot, pool_base, d_host_arena, ng, sl_bytes, dn_q_off, dn_s_off, act, ychoice, u_cpu, d_cold_idx); break;
    }
}

