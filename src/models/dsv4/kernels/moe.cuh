// DSV4 kernels: MoE decode experts from VRAM slots, combine, prefill helpers; also k_kv_tail (by the order).
// Holds: k_moe_*, k_pub_ids, k_hwait, k_flag, k_bhash, k_gather_bf16, k_glu_rows, k_scatter_add, k_cmp_bits, k_add*.
// Piece of kernels.cuh (R5 split), included in namespace dsv4 after kernels/router.cuh; not standalone.
// ---------------------------------------------------------------- MoE (decode: hot FP4 experts from VRAM slots)

// gate/up GEMV of the resident experts among the row's 6: x [5120] FP8-rounded fp32 (row r of a step of R rows),
// out gu [R][6][4608] (gate 0..2303, up 2304..4607). grid (4608 / 8, 6 * R), warp per output row.
__global__ void k_moe_gu(const float* x, const int* ids, const int* slot, const uint8_t* slots, size_t xbytes,
                         float* gu) {
    __shared__ float lut[16];
    if (threadIdx.x < 16) lut[threadIdx.x] = c_fp4[threadIdx.x];
    __syncthreads();
    int k = blockIdx.y % TOPK, r = blockIdx.y / TOPK;
    int sl = slot[ids[r * TOPK + k]];
    if (sl < 0) return;
    int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const uint8_t* base = slots + (size_t)sl * xbytes;
    MatView mv[3];
    expert_views(XF_FP4, base, mv);
    int which = row < INTER ? 0 : 1, rr = row % INTER;
    const uint8_t* q = mv[which].q + (size_t)rr * (D / 2);
    const uint8_t* s = (const uint8_t*)mv[which].s + (size_t)rr * (D / 32);
    const float* xr = x + (size_t)r * D;
    float acc = 0.f;
    for (int c = lane; c < D / 32; c += 32) {   // 16 B = 32 values = one scale group
        uint4 v = *(const uint4*)(q + c * 16);
        const uint8_t* b8 = (const uint8_t*)&v;
        const float4* xp = (const float4*)(xr + c * 32);
        float d = 0.f;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float4 xv = xp[j];
            uint8_t b0 = b8[2 * j], b1 = b8[2 * j + 1];
            d += lut[b0 & 15] * xv.x + lut[b0 >> 4] * xv.y + lut[b1 & 15] * xv.z + lut[b1 >> 4] * xv.w;
        }
        acc += d * e8m0f(s[c]);
    }
    acc = warp_sum(acc);
    if (lane == 0) gu[((size_t)r * TOPK + k) * 2 * INTER + row] = acc;
}
// h = w * silu(min(g, 10)) * clamp(u, +-10) for resident experts (or all when slot == nullptr), h [R][6][2304]
__global__ void k_moe_glu(const float* gu, const float* w, const int* ids, const int* slot, int R, float* h,
                          const int* dslot = nullptr) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)R * TOPK * INTER) return;
    int rk = (int)(t / INTER), c = (int)(t % INTER);
    if (slot && slot[ids[rk]] < 0 && !(dslot && dslot[ids[rk]] >= 0)) {
        h[t] = 0.f;
        return;
    }
    float g = fminf(gu[(size_t)rk * 2 * INTER + c], CLAMP);
    float u = fminf(fmaxf(gu[(size_t)rk * 2 * INTER + INTER + c], -CLAMP), CLAMP);
    h[t] = w[rk] * (siluf_(g) * u);
}
// R10: k_moe_glu + q_fp8 of h in one launch (a warp = 32 consecutive c of one choice: k_q_fp8's blocks; a choice
// without a slot is all zero, which q_fp8 keeps zero)
__global__ void k_moe_glu_q(const float* gu, const float* w, const int* ids, const int* slot, int R, float* h,
                            const int* dslot = nullptr) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)R * TOPK * INTER) return;
    int rk = (int)(t / INTER), c = (int)(t % INTER);
    if (slot && slot[ids[rk]] < 0 && !(dslot && dslot[ids[rk]] >= 0)) {
        h[t] = 0.f;
        return;
    }
    float g = fminf(gu[(size_t)rk * 2 * INTER + c], CLAMP);
    float u = fminf(fmaxf(gu[(size_t)rk * 2 * INTER + INTER + c], -CLAMP), CLAMP);
    float v = w[rk] * (siluf_(g) * u);
    float am = fmaxf(warp_max(fabsf(v)), 1e-4f);
    float s8 = pow2ceil_f(am * (1.f / 448.f));
    h[t] = e4m3_rne(fminf(fmaxf(v / s8, -448.f), 448.f)) * s8;
}
// R10: decode window KV tail in one launch: rms(kv) * w, rope of the last 64 dims at p = pos0 + i, q_fp8 -> bf16 row
// of the window cache (k_rms with 256 threads, k_rope, k_q_fp8: the same expressions and orders). Block per row.
__global__ void __launch_bounds__(256) k_kv_tail(const float* kv, int ldkv, const float* w, const float* cosv,
                                                 const float* sinv, int pos0, bf16* out, int n = 0,
                                                 const float* qa = nullptr, const float* qw = nullptr, float* qr = nullptr,
                                                 bf16* qrb = nullptr, int orow = 0, int omask = -1) {
    // [dsv4-rel2-p1] the window row of block i goes to out row (orow + i) & omask (a ring; defaults: row i)
    __shared__ float red[32];
    __shared__ float y[HD];
    const int t = threadIdx.x;
    if (qa && (int)blockIdx.x >= n) {   // R10: blocks n .. 2n - 1: q low-rank norm, k_rms (256 threads) of row i
        const int i = blockIdx.x - n;
        const float* xr = qa + (size_t)i * ldkv;
        float s = 0.f;
        for (int k = t; k < QLR; k += 256) s += xr[k] * xr[k];
        s = warp_sum(s);
        if ((t & 31) == 0) red[t >> 5] = s;
        __syncthreads();
        if (t < 32) {
            float tt = t < 8 ? red[t] : 0.f;
            tt = warp_sum(tt);
            if (t == 0) red[0] = rsqrtf(tt / (float)QLR + EPS);
        }
        __syncthreads();
        const float r = red[0];
        for (int k = t; k < QLR; k += 256) {   // (a warp holds 32 consecutive k: one FP8 block)
            const float v = xr[k] * r * qw[k];
            qr[(size_t)i * QLR + k] = v;
            if (qrb) {   // R15: k_q_fp8's expressions on the same value (exact bf16 of the FP8-rounded qr)
                const float am = fmaxf(warp_max(fabsf(v)), 1e-4f);
                const float s8 = pow2ceil_f(am * (1.f / 448.f));
                qrb[(size_t)i * QLR + k] = __float2bfloat16(e4m3_rne(fminf(fmaxf(v / s8, -448.f), 448.f)) * s8);
            }
        }
        return;
    }
    const int i = blockIdx.x;
    const float* xr = kv + (size_t)i * ldkv;
    float s = 0.f;
    for (int k = t; k < HD; k += 256) s += xr[k] * xr[k];
    s = warp_sum(s);
    if ((t & 31) == 0) red[t >> 5] = s;
    __syncthreads();
    if (t < 32) {
        float tt = t < 8 ? red[t] : 0.f;
        tt = warp_sum(tt);
        if (t == 0) red[0] = rsqrtf(tt / (float)HD + EPS);
    }
    __syncthreads();
    const float r = red[0];
    for (int k = t; k < HD; k += 256) y[k] = xr[k] * r * w[k];
    __syncthreads();
    if (t < 32) {
        const int p = pos0 + i;
        float* q = y + (HD - RD) + 2 * t;
        float c = cosv[(size_t)p * 32 + t], sn = sinv[(size_t)p * 32 + t];
        float a = q[0], b = q[1];
        q[0] = a * c - b * sn;
        q[1] = a * sn + b * c;
    }
    __syncthreads();
    for (int k = t; k < HD; k += 256) {
        float v = y[k];
        float am = fmaxf(warp_max(fabsf(v)), 1e-4f);
        float s8 = pow2ceil_f(am * (1.f / 448.f));
        out[(size_t)((orow + i) & omask) * HD + k] = __float2bfloat16(e4m3_rne(fminf(fmaxf(v / s8, -448.f), 448.f)) * s8);
    }
}
// down GEMV: hq [R][6][2304] FP8-rounded -> y [R][6][5120]; grid (5120 / 8, 6 R)
__global__ void k_moe_down(const float* hq, const int* ids, const int* slot, const uint8_t* slots, size_t xbytes,
                           float* y) {
    __shared__ float lut[16];
    if (threadIdx.x < 16) lut[threadIdx.x] = c_fp4[threadIdx.x];
    __syncthreads();
    int k = blockIdx.y % TOPK, r = blockIdx.y / TOPK;
    int sl = slot[ids[r * TOPK + k]];
    int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (sl < 0) {
        if (lane == 0) y[((size_t)r * TOPK + k) * D + row] = 0.f;
        return;
    }
    const uint8_t* base = slots + (size_t)sl * xbytes;
    MatView mv[3];
    expert_views(XF_FP4, base, mv);
    const uint8_t* q = mv[2].q + (size_t)row * (INTER / 2);
    const uint8_t* s = (const uint8_t*)mv[2].s + (size_t)row * (INTER / 32);
    const float* xr = hq + ((size_t)r * TOPK + k) * INTER;
    float acc = 0.f;
    for (int c = lane; c < INTER / 32; c += 32) {
        uint4 v = *(const uint4*)(q + c * 16);
        const uint8_t* b8 = (const uint8_t*)&v;
        const float4* xp = (const float4*)(xr + c * 32);
        float d = 0.f;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float4 xv = xp[j];
            uint8_t b0 = b8[2 * j], b1 = b8[2 * j + 1];
            d += lut[b0 & 15] * xv.x + lut[b0 >> 4] * xv.y + lut[b1 & 15] * xv.z + lut[b1 >> 4] * xv.w;
        }
        acc += d * e8m0f(s[c]);
    }
    acc = warp_sum(acc);
    if (lane == 0) y[((size_t)r * TOPK + k) * D + row] = acc;
}

// hot-expert GEMV, round 5: e2m1 -> fp16 bits by shifts on pairs of nibbles (exact; value / 2^14, the 2^14 folded
// into the scale) instead of a shared-memory LUT per element; same layout / grid / semantics as k_moe_gemv2
__device__ __forceinline__ float2 fp4pair(uint32_t t) {   // t: two nibbles in bits 0-3 and 16-19
    uint32_t h = ((t & 0x00070007u) << 9) | ((t & 0x00080008u) << 12);
    return __half22float2(*(const __half2*)&h);
}
template <int LPR, int NLD>
__global__ void __launch_bounds__(256) k_moe_gemv4(const float* x, int which, const int* ids, const int* slot,
                                                   const uint8_t* slots, size_t xbytes, float* out) {
    const int k = blockIdx.y % TOPK, r = blockIdx.y / TOPK;
    const int sl = slot[ids[r * TOPK + k]];
    constexpr int RPB = 8 * (32 / LPR);
    const int row = blockIdx.x * RPB + threadIdx.x / LPR, sub = threadIdx.x % LPR;
    const int K = which ? INTER : D;
    const int NR = which ? D : 2 * INTER;
    if (row >= NR) return;
    float* o = which ? out + ((size_t)r * TOPK + k) * D + row : out + ((size_t)r * TOPK + k) * 2 * INTER + row;
    if (sl < 0) {
        if (which && sub == 0) *o = 0.f;
        return;
    }
    MatView mv[3];
    expert_views(XF_FP4, slots + (size_t)sl * xbytes, mv);
    const int m = which ? 2 : (row < INTER ? 0 : 1), rr = which ? row : row % INTER;
    const uint8_t* q = mv[m].q + (size_t)rr * (K / 2);
    const uint8_t* s = (const uint8_t*)mv[m].s + (size_t)rr * (K / 32);
    const float* xr = which ? x + ((size_t)r * TOPK + k) * INTER : x + (size_t)r * D;
    const int nch = K / 32;
    uint4 v[NLD];
    uint8_t sc8[NLD];
#pragma unroll
    for (int u = 0; u < NLD; u++) {
        int c = sub + LPR * u;
        v[u] = c < nch ? *(const uint4*)(q + c * 16) : make_uint4(0, 0, 0, 0);
        sc8[u] = c < nch ? s[c] : 0;
    }
    float acc = 0.f;
#pragma unroll
    for (int u = 0; u < NLD; u++) {
        int c = sub + LPR * u;
        if (c >= nch) break;
        const uint32_t* w32 = (const uint32_t*)&v[u];
        const float4* xp = (const float4*)(xr + c * 32);
        float d = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) {   // word j = bytes 4j..4j+3 = elements 8j..8j+7 (low nibble = even element)
            uint32_t w = w32[j];
            float2 e04 = fp4pair(w), e26 = fp4pair(w >> 8), e15 = fp4pair(w >> 4), e37 = fp4pair(w >> 12);
            float4 xa = xp[2 * j], xb = xp[2 * j + 1];   // elements 8j..8j+3, 8j+4..8j+7
            d += e04.x * xa.x + e15.x * xa.y + e26.x * xa.z + e37.x * xa.w;
            d += e04.y * xb.x + e15.y * xb.y + e26.y * xb.z + e37.y * xb.w;
        }
        acc += d * (e8m0f(sc8[u]) * 16384.f);
    }
    for (int off = LPR / 2; off; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (sub == 0) *o = acc;
}

// hot-expert GEMV, round 5b: coalesced. A warp walks one row at a time, each lane 8 B (16 elements) per step, so a
// warp load is 256 contiguous bytes; x (FP8-rounded, exact in bf16) staged once per block in shared memory, read
// 32 B per lane (conflict-light). RW rows per warp, 8 warps per block. Same outputs as k_moe_gemv2 / 4 (sum order
// differs). which = 0: gate/up (2 x 2304 rows, K 5120), 1: down (5120 rows, K 2304)
template <int RW>
__global__ void __launch_bounds__(256) k_moe_gemv5(const float* x, int which, const int* ids, const int* slot,
                                                   const uint8_t* slots, size_t xbytes, float* out) {
    __shared__ __align__(16) bf16 xs[D];
    const int k = blockIdx.y % TOPK, r = blockIdx.y / TOPK;
    const int sl = slot[ids[r * TOPK + k]];
    const int K = which ? INTER : D;
    const int NR = which ? D : 2 * INTER;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * RW;
    if (sl < 0) {
        if (which && lane < RW)
            for (int i = lane; i < RW; i += 32)
                if (row0 + i < NR) out[((size_t)r * TOPK + k) * D + row0 + i] = 0.f;
        return;
    }
    const float* xr = which ? x + ((size_t)r * TOPK + k) * INTER : x + (size_t)r * D;
    for (int t = threadIdx.x * 4; t < K; t += 256 * 4) {
        float4 v = *(const float4*)(xr + t);
        *(bf162*)(xs + t) = __floats2bfloat162_rn(v.x, v.y);
        *(bf162*)(xs + t + 2) = __floats2bfloat162_rn(v.z, v.w);
    }
    __syncthreads();
    MatView mv[3];
    expert_views(XF_FP4, slots + (size_t)sl * xbytes, mv);
    const int nst = (K + 511) / 512;   // steps of 32 lanes x 16 elements (down: K = 2304, the last step half full)
    for (int i = 0; i < RW; i++) {
        const int row = row0 + i;
        if (row >= NR) break;
        const int m = which ? 2 : (row < INTER ? 0 : 1), rr = which ? row : row % INTER;
        const uint8_t* q = mv[m].q + (size_t)rr * (K / 2);
        const uint8_t* s = (const uint8_t*)mv[m].s + (size_t)rr * (K / 32);
        float acc = 0.f;
#pragma unroll 5
        for (int st = 0; st < nst; st++) {
            const int e0 = st * 512 + lane * 16;           // first element of this lane
            if (e0 >= K) break;
            uint2 w = *(const uint2*)(q + e0 / 2);
            float sc = e8m0f(s[e0 >> 5]) * 16384.f;
            const uint4* xp = (const uint4*)(xs + e0);
            uint4 xa = xp[0], xb = xp[1];
            const bf162* pa = (const bf162*)&xa;
            const bf162* pb = (const bf162*)&xb;
            float d = 0.f;
            uint32_t ww[2] = {w.x, w.y};
#pragma unroll
            for (int j = 0; j < 2; j++) {   // word j: elements 8j..8j+7
                float2 e04 = fp4pair(ww[j]), e26 = fp4pair(ww[j] >> 8), e15 = fp4pair(ww[j] >> 4), e37 = fp4pair(ww[j] >> 12);
                const bf162* px = j ? pb : pa;
                float2 x01 = __bfloat1622float2(px[0]), x23 = __bfloat1622float2(px[1]);
                float2 x45 = __bfloat1622float2(px[2]), x67 = __bfloat1622float2(px[3]);
                d += e04.x * x01.x + e15.x * x01.y + e26.x * x23.x + e37.x * x23.y;
                d += e04.y * x45.x + e15.y * x45.y + e26.y * x67.x + e37.y * x67.y;
            }
            acc += d * sc;
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            float* o = which ? out + ((size_t)r * TOPK + k) * D + row : out + ((size_t)r * TOPK + k) * 2 * INTER + row;
            *o = acc;
        }
    }
}

// faster decode hot-expert GEMV (round 2): LPR lanes per output row, all of a lane's 16 B loads issued before use.
// which = 0: gate/up (rows 0..4607 of [w1; w3], K = 5120, out gu), 1: down (rows 0..5119, K = 2304, out y)
template <int LPR, int NLD>
__global__ void __launch_bounds__(256) k_moe_gemv2(const float* x, int which, const int* ids, const int* slot,
                                                   const uint8_t* slots, size_t xbytes, float* out) {
    __shared__ float lut[16];
    if (threadIdx.x < 16) lut[threadIdx.x] = c_fp4[threadIdx.x];
    __syncthreads();
    const int k = blockIdx.y % TOPK, r = blockIdx.y / TOPK;
    const int sl = slot[ids[r * TOPK + k]];
    constexpr int RPB = 8 * (32 / LPR);
    const int row = blockIdx.x * RPB + threadIdx.x / LPR, sub = threadIdx.x % LPR;
    const int K = which ? INTER : D;
    const int NR = which ? D : 2 * INTER;
    if (row >= NR) return;
    float* o = which ? out + ((size_t)r * TOPK + k) * D + row : out + ((size_t)r * TOPK + k) * 2 * INTER + row;
    if (sl < 0) {
        if (which && sub == 0) *o = 0.f;
        return;
    }
    MatView mv[3];
    expert_views(XF_FP4, slots + (size_t)sl * xbytes, mv);
    const int m = which ? 2 : (row < INTER ? 0 : 1), rr = which ? row : row % INTER;
    const uint8_t* q = mv[m].q + (size_t)rr * (K / 2);
    const uint8_t* s = (const uint8_t*)mv[m].s + (size_t)rr * (K / 32);
    const float* xr = which ? x + ((size_t)r * TOPK + k) * INTER : x + (size_t)r * D;
    const int nch = K / 32;   // 16 B = 32 values = one scale group
    uint4 v[NLD];
#pragma unroll
    for (int u = 0; u < NLD; u++) {
        int c = sub + LPR * u;
        v[u] = c < nch ? *(const uint4*)(q + c * 16) : make_uint4(0, 0, 0, 0);
    }
    float acc = 0.f;
#pragma unroll
    for (int u = 0; u < NLD; u++) {
        int c = sub + LPR * u;
        if (c >= nch) break;
        const uint8_t* b8 = (const uint8_t*)&v[u];
        const float4* xp = (const float4*)(xr + c * 32);
        float d = 0.f;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float4 xv = xp[j];
            uint8_t b0 = b8[2 * j], b1 = b8[2 * j + 1];
            d += lut[b0 & 15] * xv.x + lut[b0 >> 4] * xv.y + lut[b1 & 15] * xv.z + lut[b1 >> 4] * xv.w;
        }
        acc += d * e8m0f(s[c]);
    }
    for (int off = LPR / 2; off; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (sub == 0) *o = acc;
}


// dynamic-tier decode GEMV on cb3g128 slots (host copies admitted at run time): LPR lanes per output row, each lane
// one 128-group at a time (48 B codes + fp16 scale); which = 0: gate/up rows of [w1; w3] (K = 5120), 1: down (K = 2304)
template <int LPR>
__global__ void __launch_bounds__(256) k_moe_cb3(const float* x, int which, const int* ids, const int* dslot,
                                                 const uint8_t* pool, size_t xbytes, const float* cb, float* out) {
    __shared__ float c[8];
    if (threadIdx.x < 8) c[threadIdx.x] = cb[threadIdx.x];
    __syncthreads();
    const int k = blockIdx.y % TOPK, r = blockIdx.y / TOPK;
    const int sl = dslot[ids[r * TOPK + k]];
    if (sl < 0) return;
    constexpr int RPB = 8 * (32 / LPR);
    const int row = blockIdx.x * RPB + threadIdx.x / LPR, sub = threadIdx.x % LPR;
    const int K = which ? INTER : D;
    const int NR = which ? D : 2 * INTER;
    if (row >= NR) return;
    MatView mv[3];
    expert_views(XF_CB3, pool + (size_t)sl * xbytes, mv);
    const int m = which ? 2 : (row < INTER ? 0 : 1), rr = which ? row : row % INTER;
    const int G = K / 128;
    const uint8_t* q = mv[m].q + (size_t)rr * G * 48;
    const __half* sc = (const __half*)mv[m].s + (size_t)rr * G;
    const float* xr = which ? x + ((size_t)r * TOPK + k) * INTER : x + (size_t)r * D;
    float acc = 0.f;
    // next group's 48 B issued before the current one is decoded (memory-level parallelism)
    uint4 f0 = make_uint4(0, 0, 0, 0), f1 = f0, hb = f0;
    if (sub < G) {
        const uint4* p4 = (const uint4*)(q + (size_t)sub * 48);
        f0 = p4[0], f1 = p4[1], hb = p4[2];
    }
    for (int g = sub; g < G; g += LPR) {
        uint4 c0 = f0, c1 = f1, ch = hb;
        if (g + LPR < G) {
            const uint4* p4 = (const uint4*)(q + (size_t)(g + LPR) * 48);
            f0 = p4[0], f1 = p4[1], hb = p4[2];
        }
        const uint32_t* fw0 = (const uint32_t*)&c0;
        const uint32_t* fw1 = (const uint32_t*)&c1;
        const uint32_t* h32 = (const uint32_t*)&ch;
        const float4* xg = (const float4*)(xr + g * 128);
        float d = 0.f;
#pragma unroll
        for (int f = 0; f < 4; f++) {
            uint32_t hw = h32[f];
#pragma unroll
            for (int j4 = 0; j4 < 8; j4++) {   // elements 32 f + 4 j4 .. + 3: field bytes 4 j4 .. 4 j4 + 3
                uint32_t fw = j4 < 4 ? fw0[j4] : fw1[j4 - 4];
                float4 xv = xg[8 * f + j4];
                int b0 = 4 * j4;
                d += c[((fw >> (2 * f)) & 3) | (((hw >> b0) & 1) << 2)] * xv.x +
                     c[((fw >> (8 + 2 * f)) & 3) | (((hw >> (b0 + 1)) & 1) << 2)] * xv.y +
                     c[((fw >> (16 + 2 * f)) & 3) | (((hw >> (b0 + 2)) & 1) << 2)] * xv.z +
                     c[((fw >> (24 + 2 * f)) & 3) | (((hw >> (b0 + 3)) & 1) << 2)] * xv.w;
            }
        }
        acc += d * __half2float(sc[g]);
    }
    for (int off = LPR / 2; off; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (sub == 0) {
        float* o = which ? out + ((size_t)r * TOPK + k) * D + row : out + ((size_t)r * TOPK + k) * 2 * INTER + row;
        *o = acc;
    }
}

// R19 [dsv4-r19-dmoe] v2: k_moe_cb3 with the block's x row staged in shared memory as bf16 (x is FP8-rounded by q_fp8,
// so bf16 holds it exactly): the fp32 x was read from L1 / L2 once per output row (512 B per 48 B of codes), the
// kernel's real cost. Same values, same expression order: bit-identical to k_moe_cb3
template <int LPR>
__global__ void __launch_bounds__(256) k_moe_cb3s(const float* x, int which, const int* ids, const int* dslot,
                                                  const uint8_t* pool, size_t xbytes, const float* cb, float* out) {
    __shared__ float c[8];
    __shared__ __align__(16) bf16 xs[D];
    const int k = blockIdx.y % TOPK, r = blockIdx.y / TOPK;
    const int sl = dslot[ids[r * TOPK + k]];
    if (sl < 0) return;
    if (threadIdx.x < 8) c[threadIdx.x] = cb[threadIdx.x];
    const int K = which ? INTER : D;
    const float* xr = which ? x + ((size_t)r * TOPK + k) * INTER : x + (size_t)r * D;
    for (int t = threadIdx.x; t < K; t += blockDim.x) xs[t] = __float2bfloat16(xr[t]);
    __syncthreads();
    constexpr int RPB = 8 * (32 / LPR);
    const int row = blockIdx.x * RPB + threadIdx.x / LPR, sub = threadIdx.x % LPR;
    const int NR = which ? D : 2 * INTER;
    if (row >= NR) return;
    MatView mv[3];
    expert_views(XF_CB3, pool + (size_t)sl * xbytes, mv);
    const int m = which ? 2 : (row < INTER ? 0 : 1), rr = which ? row : row % INTER;
    const int G = K / 128;
    const uint8_t* q = mv[m].q + (size_t)rr * G * 48;
    const __half* sc = (const __half*)mv[m].s + (size_t)rr * G;
    float acc = 0.f;
    uint4 f0 = make_uint4(0, 0, 0, 0), f1 = f0, hb = f0;
    if (sub < G) {
        const uint4* p4 = (const uint4*)(q + (size_t)sub * 48);
        f0 = p4[0], f1 = p4[1], hb = p4[2];
    }
    for (int g = sub; g < G; g += LPR) {
        uint4 c0 = f0, c1 = f1, ch = hb;
        if (g + LPR < G) {
            const uint4* p4 = (const uint4*)(q + (size_t)(g + LPR) * 48);
            f0 = p4[0], f1 = p4[1], hb = p4[2];
        }
        const uint32_t* fw0 = (const uint32_t*)&c0;
        const uint32_t* fw1 = (const uint32_t*)&c1;
        const uint32_t* h32 = (const uint32_t*)&ch;
        const uint2* xg = (const uint2*)(xs + g * 128);   // 4 bf16 per uint2
        float d = 0.f;
#pragma unroll
        for (int f = 0; f < 4; f++) {
            uint32_t hw = h32[f];
#pragma unroll
            for (int j4 = 0; j4 < 8; j4++) {
                uint32_t fw = j4 < 4 ? fw0[j4] : fw1[j4 - 4];
                const uint2 xb2 = xg[8 * f + j4];
                const float2 xa = __bfloat1622float2(*(const bf162*)&xb2.x), xc = __bfloat1622float2(*(const bf162*)&xb2.y);
                float4 xv = make_float4(xa.x, xa.y, xc.x, xc.y);
                int b0 = 4 * j4;
                d += c[((fw >> (2 * f)) & 3) | (((hw >> b0) & 1) << 2)] * xv.x +
                     c[((fw >> (8 + 2 * f)) & 3) | (((hw >> (b0 + 1)) & 1) << 2)] * xv.y +
                     c[((fw >> (16 + 2 * f)) & 3) | (((hw >> (b0 + 2)) & 1) << 2)] * xv.z +
                     c[((fw >> (24 + 2 * f)) & 3) | (((hw >> (b0 + 3)) & 1) << 2)] * xv.w;
            }
        }
        acc += d * __half2float(sc[g]);
    }
    for (int off = LPR / 2; off; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (sub == 0) {
        float* o = which ? out + ((size_t)r * TOPK + k) * D + row : out + ((size_t)r * TOPK + k) * 2 * INTER + row;
        *o = acc;
    }
}

// R16: the same GEMV on M23 pool slots (Maya's byte budget): gate / up rows cb2g128 (32 B per 128, no high bits),
// down rows cb3g128 (as k_moe_cb3). cb = the card's codebooks (cb3 at 0, cb2 at 16)
template <int LPR, int BITS>
__global__ void __launch_bounds__(256) k_moe_m23(const float* x, int which, const int* ids, const int* dslot,
                                                 const uint8_t* pool, size_t xbytes, const float* cb, float* out) {
    __shared__ float c[8];
    if (threadIdx.x < 8) c[threadIdx.x] = cb[(BITS == 3 ? 0 : 16) + (threadIdx.x < (1 << BITS) ? threadIdx.x : 0)];
    __syncthreads();
    const int k = blockIdx.y % TOPK, r = blockIdx.y / TOPK;
    const int sl = dslot[ids[r * TOPK + k]];
    if (sl < 0) return;
    constexpr int RPB = 8 * (32 / LPR);
    constexpr int GB = BITS == 3 ? 48 : 32;
    const int row = blockIdx.x * RPB + threadIdx.x / LPR, sub = threadIdx.x % LPR;
    const int K = which ? INTER : D;
    const int NR = which ? D : 2 * INTER;
    if (row >= NR) return;
    MatView mv[3];
    expert_views(XF_M23, pool + (size_t)sl * xbytes, mv);
    const int m = which ? 2 : (row < INTER ? 0 : 1), rr = which ? row : row % INTER;
    const int G = K / 128;
    const uint8_t* q = mv[m].q + (size_t)rr * G * GB;
    const __half* sc = (const __half*)mv[m].s + (size_t)rr * G;
    const float* xr = which ? x + ((size_t)r * TOPK + k) * INTER : x + (size_t)r * D;
    float acc = 0.f;
    uint4 f0 = make_uint4(0, 0, 0, 0), f1 = f0, hb = f0;
    if (sub < G) {
        const uint4* p4 = (const uint4*)(q + (size_t)sub * GB);
        f0 = p4[0], f1 = p4[1];
        if (BITS == 3) hb = p4[2];
    }
    for (int g = sub; g < G; g += LPR) {
        uint4 c0 = f0, c1 = f1, ch = hb;
        if (g + LPR < G) {
            const uint4* p4 = (const uint4*)(q + (size_t)(g + LPR) * GB);
            f0 = p4[0], f1 = p4[1];
            if (BITS == 3) hb = p4[2];
        }
        const uint32_t* fw0 = (const uint32_t*)&c0;
        const uint32_t* fw1 = (const uint32_t*)&c1;
        const uint32_t* h32 = (const uint32_t*)&ch;
        const float4* xg = (const float4*)(xr + g * 128);
        float d = 0.f;
#pragma unroll
        for (int f = 0; f < 4; f++) {
            uint32_t hw = BITS == 3 ? h32[f] : 0u;
#pragma unroll
            for (int j4 = 0; j4 < 8; j4++) {
                uint32_t fw = j4 < 4 ? fw0[j4] : fw1[j4 - 4];
                float4 xv = xg[8 * f + j4];
                int b0 = 4 * j4;
                d += c[((fw >> (2 * f)) & 3) | (((hw >> b0) & 1) << 2)] * xv.x +
                     c[((fw >> (8 + 2 * f)) & 3) | (((hw >> (b0 + 1)) & 1) << 2)] * xv.y +
                     c[((fw >> (16 + 2 * f)) & 3) | (((hw >> (b0 + 2)) & 1) << 2)] * xv.z +
                     c[((fw >> (24 + 2 * f)) & 3) | (((hw >> (b0 + 3)) & 1) << 2)] * xv.w;
            }
        }
        acc += d * __half2float(sc[g]);
    }
    for (int off = LPR / 2; off; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (sub == 0) {
        float* o = which ? out + ((size_t)r * TOPK + k) * D + row : out + ((size_t)r * TOPK + k) * 2 * INTER + row;
        *o = acc;
    }
}

// R16 v2: M23 pool GEMV, warps over output rows, the block's input row staged once in shared memory. A lane reads 4
// code bytes (one 32-bit word) of a 128-group's 32 field bytes per step (8 lanes = one group, a warp = 4 groups = 128 B
// coalesced), i.e. elements b + 32 f (b = its 4 bytes, f = 0..3); cb3 rows also take the group's high-bit words. A warp
// works on RPW rows at once (RPW independent loads in flight per step) and the block covers M23_RPB rows, so the input
// row is read from L2 once per M23_RPB rows. which = 0: gate / up rows (cb2, K = 5120), 1: down rows (cb3, K = 2304).
// grid (rows / M23_RPB, TOPK * R), 256 threads.
constexpr int M23_RPW = 4, M23_RPB = 8 * M23_RPW * 2;   // 64 rows per block
template <int BITS>
__global__ void __launch_bounds__(256) k_moe_m23w(const float* x, int which, const int* ids, const int* dslot,
                                                  const uint8_t* pool, size_t xbytes, const float* cb, float* out) {
    __shared__ __align__(16) float xs[D];
    __shared__ float c[8];   // codebook (broadcast reads; a register array would be indexed dynamically)
    const int k = blockIdx.y % TOPK, r = blockIdx.y / TOPK;
    const int sl = dslot[ids[r * TOPK + k]];
    if (sl < 0) return;
    const int K = which ? INTER : D;
    const float* xr = which ? x + ((size_t)r * TOPK + k) * INTER : x + (size_t)r * D;
    for (int i = threadIdx.x; i < K / 4; i += blockDim.x) ((float4*)xs)[i] = ((const float4*)xr)[i];
    if (threadIdx.x < 8) c[threadIdx.x] = cb[(BITS == 3 ? 0 : 16) + (threadIdx.x < (1 << BITS) ? threadIdx.x : 0)];
    __syncthreads();
    const int NR = which ? D : 2 * INTER;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    MatView mv[3];
    expert_views(XF_M23, pool + (size_t)sl * xbytes, mv);
    constexpr int GB = BITS == 3 ? 48 : 32;
    const int G = K / 128;
    const int gl = lane >> 3, wb = (lane & 7) * 4;   // group within the step, first field byte
    const int sh = (wb >> 3) * 8 + (wb & 7);
    for (int ch = 0; ch < M23_RPB / (8 * M23_RPW); ch++) {
        const int row0 = blockIdx.x * M23_RPB + (ch * 8 + warp) * M23_RPW;
        if (row0 >= NR) break;
        const uint8_t* q[M23_RPW];
        const __half* sc[M23_RPW];
#pragma unroll
        for (int j = 0; j < M23_RPW; j++) {
            const int row = row0 + j;
            const int m = which ? 2 : (row < INTER ? 0 : 1), rr = which ? row : row % INTER;
            q[j] = mv[m].q + (size_t)rr * G * GB;
            sc[j] = (const __half*)mv[m].s + (size_t)rr * G;
        }
        float acc[M23_RPW] = {};
        for (int g0 = 0; g0 < G; g0 += 4) {
            const int g = g0 + gl;
            if (g >= G) break;
            uint32_t fw[M23_RPW], hw[M23_RPW];
            float s[M23_RPW];
#pragma unroll
            for (int j = 0; j < M23_RPW; j++) {
                const uint8_t* p = q[j] + (size_t)g * GB;
                fw[j] = *(const uint32_t*)(p + wb);
                hw[j] = 0;
                if (BITS == 3) {   // high bits of elements wb + i + 32 f: byte 32 + (wb >> 3) + 4 f, bit (wb & 7) + i
                    const uint4 h = *(const uint4*)(p + 32);
                    hw[j] = ((h.x >> sh) & 15) | (((h.y >> sh) & 15) << 4) | (((h.z >> sh) & 15) << 8) |
                            (((h.w >> sh) & 15) << 12);
                }
                s[j] = __half2float(sc[j][g]);
            }
            const float* xg = xs + g * 128 + wb;
#pragma unroll
            for (int f = 0; f < 4; f++) {
                const float4 xv = *(const float4*)(xg + 32 * f);
#pragma unroll
                for (int j = 0; j < M23_RPW; j++) {
                    float d = 0.f;
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        int code = (fw[j] >> (8 * i + 2 * f)) & 3;
                        if (BITS == 3) code |= ((hw[j] >> (4 * f + i)) & 1) << 2;
                        const float xe = i == 0 ? xv.x : i == 1 ? xv.y : i == 2 ? xv.z : xv.w;
                        d += c[code] * xe;
                    }
                    acc[j] += d * s[j];
                }
            }
        }
#pragma unroll
        for (int j = 0; j < M23_RPW; j++) {
            const float a = warp_sum(acc[j]);
            const int row = row0 + j;
            if (lane == 0 && row < NR) {
                float* o = which ? out + ((size_t)r * TOPK + k) * D + row : out + ((size_t)r * TOPK + k) * 2 * INTER + row;
                *o = a;
            }
        }
    }
}

// out[r] = sum over the 6 (in routing order; cold ones are zero here) + ycold[r] + shared[r]
__global__ void k_set_int(int* p, int v) { *p = v; }   // device table entry (no H2D copy: review r4 M4)
__global__ void k_moe_comb(const float* y, const float* ycold, const float* shared, int R, float* out) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)R * D) return;
    int r = (int)(t / D), d = (int)(t % D);
    float s = 0.f;
    for (int k = 0; k < TOPK; k++) s += y[((size_t)r * TOPK + k) * D + d];
    out[t] = s + ycold[t] + shared[t];
}


// run-ahead decode handshake (round 3): the GPU raises a host-mapped flag when a layer's routing pack has reached
// the host, and the combine kernel waits on a host-mapped flag for the CPU lane's result (read over PCIe)
// publish the predicted expert ids of a decode layer to host-mapped memory, then raise its flag (L3 prefetch)
__global__ void k_pub_ids(const int* ids, int n, volatile int* hids, volatile int* f, int seq) {
    for (int k = 0; k < n * TOPK; k++) hids[k] = ids[k];
    __threadfence_system();
    *f = seq;
    __threadfence_system();
}
// R10 step graph: wait (one thread) for a host-mapped flag set by the decode thread (Engram rows staged), ~60 s bound
__global__ void k_hwait(const volatile int* f, int seq) {
    uint64_t t0, t;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t0));
    for (unsigned it = 0; *f != seq; it++) {
        __nanosleep(100);
        if ((it & 4095) == 4095) {
            asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
            if (t - t0 > 30000000000ull) __trap();
        }
    }
    __threadfence_system();
}
__global__ void k_flag(volatile int* f, int seq) {
    __threadfence_system();
    *f = seq;
    __threadfence_system();
}
__global__ void k_moe_comb_wait(const float* y, const volatile float* ycold, const volatile int* yflag, int seq,
                                const float* shared, int R, float* out) {
    if (threadIdx.x == 0) {   // review r9 M4: a lane that never answers traps after ~60 s of %globaltimer
        uint64_t t0, t;
        asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t0));
        for (unsigned it = 0; *yflag != seq; it++) {
            __nanosleep(200);
            if ((it & 4095) == 4095) {
                asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
                if (t - t0 > 60000000000ull) __trap();
            }
        }
    }
    __syncthreads();
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)R * D) return;
    int r = (int)(t / D), d = (int)(t % D);
    float s = 0.f;
    for (int k = 0; k < TOPK; k++) s += y[((size_t)r * TOPK + k) * D + d];
    out[t] = s + ycold[t] + shared[t];
}

// R10: k_moe_comb_wait + k_hc_post in one launch (elementwise, the same arithmetic): out = experts + lane + shared,
// then h = post * out + comb^T h for the row
__global__ void k_moe_comb_post(const float* y, const volatile float* ycold, const volatile int* yflag, int seq,
                                const float* shared, int R, float* out, float* h, const float* post, const float* comb) {
    if (threadIdx.x == 0) {
        uint64_t t0, t;
        asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t0));
        for (unsigned it = 0; *yflag != seq; it++) {
            __nanosleep(200);
            if ((it & 4095) == 4095) {
                asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
                if (t - t0 > 60000000000ull) __trap();
            }
        }
    }
    __syncthreads();
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)R * D) return;
    int r = (int)(t / D), d = (int)(t % D);
    float s = 0.f;
    for (int k = 0; k < TOPK; k++) s += y[((size_t)r * TOPK + k) * D + d];
    const float o = s + ycold[t] + shared[t];
    out[t] = o;
    float* hi = h + (size_t)r * HC * D + d;
    float rr[4] = {hi[0], hi[D], hi[2 * D], hi[3 * D]};
    const float* c = comb + (size_t)r * 16;
    for (int k = 0; k < 4; k++)
        hi[(size_t)k * D] = post[r * HC + k] * o + (c[0 * 4 + k] * rr[0] + c[1 * 4 + k] * rr[1] + c[2 * 4 + k] * rr[2] +
                                                    c[3 * 4 + k] * rr[3]);
}

// [dsv4-dec7-combh] k_moe_comb_post with C columns per thread (the engine uses C = 4): the lane's rows (host-mapped) as
// C / 4 16-byte volatile loads per thread and C x fewer blocks polling the lane flag over PCIe (the old kernel's
// post-flag time grew ~10 us per row); the per-element expression is the old one (bit-identical)
template <int C>
__global__ void k_moe_comb_post_v(const float* y, const volatile float* ycold, const volatile int* yflag, int seq,
                                  const float* shared, int R, float* out, float* h, const float* post, const float* comb) {
    if (threadIdx.x == 0) {
        uint64_t t0, t;
        asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t0));
        for (unsigned it = 0; *yflag != seq; it++) {
            __nanosleep(200);
            if ((it & 4095) == 4095) {
                asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
                if (t - t0 > 60000000000ull) __trap();
            }
        }
    }
    static_assert(C % 4 == 0 && D % C == 0, "a thread's C columns: whole 16-byte loads inside one row");
    __syncthreads();
    const size_t t0 = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * C;   // D % C == 0: a thread stays in one row
    if (t0 >= (size_t)R * D) return;
    float yc[C];
#pragma unroll
    for (int u = 0; u < C / 4; u++)
        asm volatile("ld.volatile.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(yc[4 * u]), "=f"(yc[4 * u + 1]), "=f"(yc[4 * u + 2]), "=f"(yc[4 * u + 3])
                     : "l"((const float*)ycold + t0 + 4 * u) : "memory");
    const int r = (int)(t0 / D);
    const float* c = comb + (size_t)r * 16;
#pragma unroll
    for (int q = 0; q < C; q++) {
        const size_t t = t0 + q;
        const int d = (int)(t % D);
        float s = 0.f;
        for (int k = 0; k < TOPK; k++) s += y[((size_t)r * TOPK + k) * D + d];
        const float o = s + yc[q] + shared[t];
        out[t] = o;
        float* hi = h + (size_t)r * HC * D + d;
        float rr[4] = {hi[0], hi[D], hi[2 * D], hi[3 * D]};
        for (int k = 0; k < 4; k++)
            hi[(size_t)k * D] = post[r * HC + k] * o + (c[0 * 4 + k] * rr[0] + c[1 * 4 + k] * rr[1] + c[2 * 4 + k] * rr[2] +
                                                        c[3 * 4 + k] * rr[3]);
    }
}

// [dsv4-200-cp1] k_moe_comb_post_v with ONE host poller (combh's retry condition "one poller + a device flag"): block 0
// thread 0 spins on the host-mapped lane flag without __nanosleep (>= 1.02 us per sleep on sm_86), then stores seq to a
// device flag (dflag, this card's, per layer) with a fence; the other blocks' thread 0 spin on dflag (device memory,
// no PCIe). All blocks of the launch are co-resident in practice (R x 5 blocks of 256 threads); the 60 s trap stays.
// Per element: k_moe_comb_post_v's expression (bit-identical).
template <int C>
__global__ void k_moe_comb_post_v1(const float* y, const volatile float* ycold, const volatile int* yflag, int seq,
                                   const float* shared, int R, float* out, float* h, const float* post, const float* comb,
                                   volatile int* dflag) {
    if (threadIdx.x == 0) {
        uint64_t t0, t;
        asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t0));
        const volatile int* f = blockIdx.x == 0 ? yflag : dflag;
        for (unsigned it = 0; *f != seq; it++) {
            if ((it & 4095) == 4095) {
                asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
                if (t - t0 > 60000000000ull) __trap();
            }
        }
        if (blockIdx.x == 0) {
            __threadfence_system();   // review dsv4_defaults L5: the host's lane rows ordered before the device flag
            *dflag = seq;
        } else {
            __threadfence();   // (acquire side of dflag before this block reads ycold)
        }
    }
    static_assert(C % 4 == 0 && D % C == 0, "a thread's C columns: whole 16-byte loads inside one row");
    __syncthreads();
    const size_t t0 = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * C;
    if (t0 >= (size_t)R * D) return;
    float yc[C];
#pragma unroll
    for (int u = 0; u < C / 4; u++)
        asm volatile("ld.volatile.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(yc[4 * u]), "=f"(yc[4 * u + 1]), "=f"(yc[4 * u + 2]), "=f"(yc[4 * u + 3])
                     : "l"((const float*)ycold + t0 + 4 * u) : "memory");
    const int r = (int)(t0 / D);
    const float* c = comb + (size_t)r * 16;
#pragma unroll
    for (int q = 0; q < C; q++) {
        const size_t t = t0 + q;
        const int d = (int)(t % D);
        float s = 0.f;
        for (int k = 0; k < TOPK; k++) s += y[((size_t)r * TOPK + k) * D + d];
        const float o = s + yc[q] + shared[t];
        out[t] = o;
        float* hi = h + (size_t)r * HC * D + d;
        float rr[4] = {hi[0], hi[D], hi[2 * D], hi[3 * D]};
        for (int k = 0; k < 4; k++)
            hi[(size_t)k * D] = post[r * HC + k] * o + (c[0 * 4 + k] * rr[0] + c[1 * 4 + k] * rr[1] + c[2 * 4 + k] * rr[2] +
                                                        c[3 * 4 + k] * rr[3]);
    }
}

// R10 diagnostics: order-independent bit hash of n u32 words (sum of mixed words) into *out
__global__ void k_bhash(const uint32_t* p, int n, unsigned long long* out) {
    __shared__ unsigned long long red[32];
    unsigned long long h = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        unsigned long long v = (unsigned long long)p[i] * 0x9E3779B97F4A7C15ull + (unsigned long long)i;
        h += v ^ (v >> 29);
    }
    for (int o = 16; o; o >>= 1) h += __shfl_xor_sync(0xffffffffu, h, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = h;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long t = 0;
        for (int w = 0; w < (int)(blockDim.x >> 5); w++) t += red[w];
        *out = t;
    }
}
// ---------------------------------------------------------------- MoE prefill helpers

// gather rows of a bf16 matrix: dst[i] = src[rows[i]] (K columns)
__global__ void k_gather_bf16(const bf16* src, int K, const int* rows, int m, bf16* dst) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)m * K / 8) return;
    int i = (int)(t / (K / 8)), c = (int)(t % (K / 8));
    ((uint4*)(dst + (size_t)i * K))[c] = ((const uint4*)(src + (size_t)rows[i] * K))[c];
}
// prefill GLU: H [m][4608] fp32 -> h [m][2304] fp32 (weighted), then q_fp8 separately
__global__ void k_glu_rows(const float* H, const float* wt, int m, float* h) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)m * INTER) return;
    int i = (int)(t / INTER), c = (int)(t % INTER);
    float g = fminf(H[(size_t)i * 2 * INTER + c], CLAMP);
    float u = fminf(fmaxf(H[(size_t)i * 2 * INTER + INTER + c], -CLAMP), CLAMP);
    h[t] = wt[i] * (siluf_(g) * u);
}
// out[rows[i]] += Y[i] (one expert at a time in stream order: no two rows of an expert share a token)
__global__ void k_scatter_add(const float* Y, const int* rows, int m, float* out) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)m * D) return;
    int i = (int)(t / D), d = (int)(t % D);
    out[(size_t)rows[i] * D + d] += Y[t];
}
__global__ void k_cmp_bits(const float* a, const float* b, size_t n, unsigned* cnt) {   // R11 check
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n && __float_as_uint(a[t]) != __float_as_uint(b[t])) atomicAdd(cnt, 1u);
}
__global__ void k_add4(float4* a, const float4* b, size_t n) {   // [dsv4-pf9-hsum] a += b, 16 B per thread
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    float4 x = a[t];
    const float4 y = b[t];
    x.x += y.x; x.y += y.y; x.z += y.z; x.w += y.w;
    a[t] = x;
}
__global__ void k_add(float* a, const float* b, size_t n) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n) a[t] += b[t];
}

