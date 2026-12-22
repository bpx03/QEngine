// ---------------------------------------------------------------- scalar helpers

__device__ __forceinline__ float pow2ceil_f(float v) {   // 2^ceil(log2 v), v > 0 (torch.frexp semantics)
    int e;
    float m = frexpf(v, &e);
    if (m == 0.5f) e -= 1;
    return ldexpf(1.f, e);
}
__device__ __forceinline__ float e4m3_rne(float v) {     // v within +-448
    __nv_fp8_storage_t q = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    __half_raw h = __nv_cvt_fp8_to_halfraw(q, __NV_E4M3);
    return __half2float(__half(h));
}
__device__ __forceinline__ float e8m0f(uint8_t e) { return e ? __int_as_float((int)e << 23) : ldexpf(1.f, -127); }
__device__ __forceinline__ float rne_fp4_mag(float m) {  // |x| in [0, 6] to the e2m1 grid, ties to even
    return m < 2.f ? rintf(m * 2.f) * 0.5f : m < 4.f ? rintf(m) : rintf(m * 0.5f) * 2.f;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float sigmoidf_(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float siluf_(float x) { return x / (1.f + expf(-x)); }
__device__ __forceinline__ float softplusf_(float x) { return x > 20.f ? x : log1pf(expf(x)); }

// ---------------------------------------------------------------- activation quantizers (one warp per 32 values)

// q_fp8: x [n][K] (row stride ldx) -> FP8-rounded values; fp32 out (ldo) and/or bf16 out (ldb), in place allowed
// [hy4-rel2-p1] ob row of input row r = (brow + r) & bmask (a ring of window rows; defaults: row r)
__global__ void k_q_fp8(const float* x, int ldx, int n, int K, float* o, int ldo, bf16* ob, int ldb, int brow = 0,
                        int bmask = -1) {
    int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    int nb = K / 32;
    if (gw >= n * nb) return;
    int r = gw / nb, b = gw % nb;
    float v = x[(size_t)r * ldx + b * 32 + lane];
    float am = fmaxf(warp_max(fabsf(v)), 1e-4f);
    float s = pow2ceil_f(am * (1.f / 448.f));
    float y = e4m3_rne(fminf(fmaxf(v / s, -448.f), 448.f)) * s;
    if (o) o[(size_t)r * ldo + b * 32 + lane] = y;
    if (ob) ob[(size_t)((brow + r) & bmask) * ldb + b * 32 + lane] = __float2bfloat16(y);   // exact (3-bit mantissa)
}
// [hy4-pf8-xqh] k_q_fp8 (bf16 out, the same expressions) + the packed form of the same values: pc [n][K] E4M3 codes,
// pe [n][K / 32] the power-of-2 block scale's exponent (s = 2^pe). k_fp8_unpk rebuilds the bf16 rows bit-exactly.
__global__ void k_q_fp8_pk(const float* x, int ldx, int n, int K, bf16* ob, int ldb, uint8_t* pc, int8_t* pe) {
    int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    int nb = K / 32;
    if (gw >= n * nb) return;
    int r = gw / nb, b = gw % nb;
    float v = x[(size_t)r * ldx + b * 32 + lane];
    float am = fmaxf(warp_max(fabsf(v)), 1e-4f);
    float s = pow2ceil_f(am * (1.f / 448.f));
    __nv_fp8_storage_t q = __nv_cvt_float_to_fp8(fminf(fmaxf(v / s, -448.f), 448.f), __NV_SATFINITE, __NV_E4M3);
    __half_raw h = __nv_cvt_fp8_to_halfraw(q, __NV_E4M3);
    float y = __half2float(__half(h)) * s;   // = e4m3_rne(..) * s
    ob[(size_t)r * ldb + b * 32 + lane] = __float2bfloat16(y);
    pc[(size_t)r * K + b * 32 + lane] = (uint8_t)q;
    if (lane == 0) {
        int e;
        frexpf(s, &e);   // s = 2^(e - 1) exactly
        pe[(size_t)r * nb + b] = (int8_t)(e - 1);
    }
}
// [hy4-pf8-xqh] packed (pc, pe) -> bf16 [n][K] (8 values per thread; the k_q_fp8_pk value expression)
__global__ void k_fp8_unpk(const uint8_t* pc, const int8_t* pe, int n, int K, bf16* ob) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t * 8 >= (size_t)n * K) return;
    const size_t i0 = t * 8;
    const size_t r = i0 / K, col = i0 % K;
    const float s = ldexpf(1.f, (int)pe[r * (K / 32) + col / 32]);
    const uint2 c8 = *(const uint2*)(pc + i0);
    const uint8_t* cb = (const uint8_t*)&c8;
    __align__(16) bf16 o[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        __half_raw h = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)cb[j], __NV_E4M3);
        o[j] = __float2bfloat16(__half2float(__half(h)) * s);
    }
    *(uint4*)(ob + i0) = *(const uint4*)o;
}
// q_fp4 per blk (16 or 32) along K, UE8M0 scale (e4m3s = 0) or E4M3 scale (compressed KV); in place on x;
// optional bf16 copy
__global__ void k_q_fp4(float* x, int ldx, int n, int K, int blk, int e4m3s, bf16* ob, int ldb) {
    int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    int nb = K / 32;
    if (gw >= n * nb) return;
    int r = gw / nb, b = gw % nb;
    float* p = x + (size_t)r * ldx + b * 32;
    float v = p[lane];
    float am = fabsf(v);
    for (int o = blk / 2; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));   // within blk lanes
    float s;
    if (e4m3s) {
        am = fmaxf(am, 6.f * 0.001953125f);   // 6 * 2^-9
        s = e4m3_rne(am / 6.0f);
    } else {
        am = fmaxf(am, 6.f * 1.1754943508222875e-38f);
        s = pow2ceil_f(am * (1.f / 6.f));
    }
    float q = fminf(fmaxf(v / s, -6.f), 6.f);
    float y = (q > 0.f ? 1.f : q < 0.f ? -1.f : 0.f) * rne_fp4_mag(fabsf(q)) * s;
    p[lane] = y;
    if (ob) ob[(size_t)r * ldb + b * 32 + lane] = __float2bfloat16(y);
}

// ---------------------------------------------------------------- norms / rope / elementwise

// y = x * rsqrt(mean(x^2) + eps) * w, rows of length K (block per row)
__global__ void k_rms(const float* x, int ldx, const float* w, float* y, int ldy, int K) {
    __shared__ float red[32];
    const float* xr = x + (size_t)blockIdx.x * ldx;
    float s = 0.f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) s += xr[k] * xr[k];
    s = warp_sum(s);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
        t = warp_sum(t);
        if (threadIdx.x == 0) red[0] = rsqrtf(t / (float)K + RMS_EPS);
    }
    __syncthreads();
    float r = red[0];
    float* yr = y + (size_t)blockIdx.x * ldy;
    for (int k = threadIdx.x; k < K; k += blockDim.x) yr[k] = xr[k] * r * w[k];
}
// rope on the last 64 dims of each head: x [n][nh][hd] (row stride ldx per token), positions pos0 + i or pos[i]
// (pos != nullptr); tables cos/sin [maxpos][32]; inverse = conjugate
__global__ void k_rope(float* x, int ldx, int n, int nh, int hd, const float* cosv, const float* sinv, int pos0,
                       int pstride, int inverse) {
    int i = blockIdx.x;
    int p = pos0 + i * pstride;
    for (int t = threadIdx.x; t < nh * 32; t += blockDim.x) {
        int h = t >> 5, j = t & 31;
        float* q = x + (size_t)i * ldx + (size_t)h * hd + (hd - RD) + 2 * j;
        float c = cosv[(size_t)p * 32 + j], s = sinv[(size_t)p * 32 + j];
        if (inverse) s = -s;
        float a = q[0], b = q[1];
        q[0] = a * c - b * s;
        q[1] = a * s + b * c;
    }
}

// ---------------------------------------------------------------- GEMV (rows <= MAXR), warp per output row

// FP8 weight [N][K] (e8m0 per 32x32), x fp32 [n][ldx] (already FP8-rounded), y [n][ldy] (+= when acc).
// grp: rows per input group (wo_a: 1024 rows read x columns [g*K, g*K + K) of group g); 0 = none
// FP8 GEMV: a group of LPR lanes per output row (LPR = 32 / 16 / 8 by K, so every lane streams >= ~8 x 16 B),
// 8 warps per block; x staged as bf16 in shared memory when R * Kx fits (exact: x is FP8-rounded)
// R17: x staged in shared memory up to 96 KB (opt-in dynamic shared memory, set per instantiation by f8_smem_init):
// the verify passes' 5-8 rows of K = 5120 / 8192 inputs used the fp32 global path (same products and order, slower)
#ifndef F8_SMEM_MAX
#define F8_SMEM_MAX (96 * 1024)
#endif
template <int R, int LPR = 32>
__global__ void __launch_bounds__(256) k_gemv_f8(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, int N,
                                                 int K, const float* __restrict__ x, int ldx, float* y, int ldy, int grp,
                                                 int qx = 0) {
    extern __shared__ __align__(16) bf16 xs[];
    constexpr int RPB = 8 * (32 / LPR);                 // rows per block
    const int sub = threadIdx.x % LPR;
    const int row0 = blockIdx.x * RPB;
    const int xo_blk = grp ? (row0 / grp) * K : 0;      // all rows of a block in one group (grp % RPB == 0)
    const bool sm = R * K * 2 <= F8_SMEM_MAX;
    if (sm) {
        // qx: the reference's input quantization (FP8 e4m3 per 32, power-of-two scale) done here, one warp per 32
        if (qx == 2) {   // x already FP8-rounded bf16 (one q_fp8 for all blocks): 16 B copies
            const bf16* xb = (const bf16*)x;
            for (int t = threadIdx.x * 8; t < R * K; t += blockDim.x * 8) {
                int r = t / K, k = t % K;
                *(uint4*)(xs + t) = *(const uint4*)(xb + (size_t)r * ldx + xo_blk + k);
            }
        } else
        for (int t = threadIdx.x; t < R * K; t += blockDim.x) {
            int r = t / K, k = t % K;
            float v = x[(size_t)r * ldx + xo_blk + k];
            if (qx) {   // t advances by 256 = 8 x 32: every warp holds whole 32-blocks
                float am = fmaxf(warp_max(fabsf(v)), 1e-4f);
                float s8 = pow2ceil_f(am * (1.f / 448.f));
                v = e4m3_rne(fminf(fmaxf(v / s8, -448.f), 448.f)) * s8;
            }
            xs[t] = __float2bfloat16(v);
        }
        __syncthreads();
    }
    const int row = row0 + threadIdx.x / LPR;
    if (row >= N) return;
    const uint8_t* wr = W + (size_t)row * K;
    const uint8_t* sr = S + (size_t)(row / 32) * (K / 32);
    const int xo = grp ? (row / grp) * K : 0;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; r++) acc[r] = 0.f;
    const int nch = K / 16;
    for (int c0 = sub; c0 < nch; c0 += 4 * LPR) {
        uint4 v[4];
#pragma unroll
        for (int u = 0; u < 4; u++)
            v[u] = c0 + LPR * u < nch ? *(const uint4*)(wr + (c0 + LPR * u) * 16) : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int u = 0; u < 4; u++) {
            int c = c0 + LPR * u;
            if (c >= nch) break;
            // e4m3 -> fp16 bits by shifts (value / 256; the 2^8 is folded into the scale): exact incl. subnormals
            const uint32_t* w32 = (const uint32_t*)&v[u];
            float w[16];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                uint32_t q = w32[j];
                uint32_t lo = ((q & 0x007F007Fu) << 7) | ((q & 0x00800080u) << 8);   // bytes 0, 2
                uint32_t hi = ((q & 0x7F007F00u) >> 1) | (q & 0x80008000u);          // bytes 1, 3
                float2 f0 = __half22float2(*(const __half2*)&lo), f1 = __half22float2(*(const __half2*)&hi);
                w[4 * j] = f0.x;
                w[4 * j + 1] = f1.x;
                w[4 * j + 2] = f0.y;
                w[4 * j + 3] = f1.y;
            }
            float sc = e8m0f(sr[c >> 1]) * 256.f;
#pragma unroll
            for (int r = 0; r < R; r++) {
                float d = 0.f;
                if (sm) {
                    const uint4* xp = (const uint4*)(xs + (size_t)r * K + c * 16);
                    uint4 xa = xp[0], xb = xp[1];
                    const bf162* p0 = (const bf162*)&xa;
                    const bf162* p1 = (const bf162*)&xb;
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        float2 f0 = __bfloat1622float2(p0[j]), f1 = __bfloat1622float2(p1[j]);
                        d += w[2 * j] * f0.x + w[2 * j + 1] * f0.y + w[8 + 2 * j] * f1.x + w[9 + 2 * j] * f1.y;
                    }
                } else {
                    // same products and summation order as the shared-memory path (a pass of several rows must
                    // give each row exactly what a one-row step gives)
                    const float4* xp = (const float4*)(x + (size_t)r * ldx + xo + c * 16);
                    float xv[16];
#pragma unroll
                    for (int j = 0; j < 4; j++) *(float4*)&xv[4 * j] = xp[j];
#pragma unroll
                    for (int j = 0; j < 4; j++)
                        d += w[2 * j] * xv[2 * j] + w[2 * j + 1] * xv[2 * j + 1] + w[8 + 2 * j] * xv[8 + 2 * j] +
                             w[9 + 2 * j] * xv[9 + 2 * j];
                }
                acc[r] += d * sc;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        float t = acc[r];
        for (int o = LPR / 2; o; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
        if (sub == 0) y[(size_t)r * ldy + row] = t;
    }
}
// R18: k_gemv_f8 with x staged per K tile (64 * LPR columns = one c0 step of every lane) instead of whole rows: 2-8
// rows at K 4096-8192 needed up to 96 KB per block (1 block / SM, latency bound). Same chunks per lane in the same
// order, same products and sums: each row's result = the 1-row k_gemv_f8 bitwise (tests/gemv_rows_bench.cu).
template <int R, int LPR = 32>
__global__ void __launch_bounds__(256) k_gemv_f8t(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, int N,
                                                  int K, const float* __restrict__ x, int ldx, float* y, int ldy, int grp,
                                                  int qx = 0) {
    extern __shared__ __align__(16) bf16 xs[];          // [R][TW]
    constexpr int RPB = 8 * (32 / LPR), TW = 64 * LPR;
    const int sub = threadIdx.x % LPR;
    const int row0 = blockIdx.x * RPB;
    const int xo_blk = grp ? (row0 / grp) * K : 0;
    const int row = row0 + threadIdx.x / LPR;
    const bool live = row < N;
    const uint8_t* wr = W + (size_t)(live ? row : 0) * K;
    const uint8_t* sr = S + (size_t)((live ? row : 0) / 32) * (K / 32);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; r++) acc[r] = 0.f;
    const int nch = K / 16;
    for (int t0 = 0; t0 < K; t0 += TW) {
        const int tw = min(TW, K - t0);
        __syncthreads();
        if (qx == 2) {
            const bf16* xb = (const bf16*)x;
            for (int t = threadIdx.x * 8; t < R * tw; t += blockDim.x * 8) {
                int r = t / tw, k = t % tw;
                *(uint4*)(xs + r * TW + k) = *(const uint4*)(xb + (size_t)r * ldx + xo_blk + t0 + k);
            }
        } else
        for (int t = threadIdx.x; t < R * tw; t += blockDim.x) {
            int r = t / tw, k = t % tw;
            float v = x[(size_t)r * ldx + xo_blk + t0 + k];
            if (qx) {   // whole 32-blocks per warp (tw and K are multiples of 32)
                float am = fmaxf(warp_max(fabsf(v)), 1e-4f);
                float s8 = pow2ceil_f(am * (1.f / 448.f));
                v = e4m3_rne(fminf(fmaxf(v / s8, -448.f), 448.f)) * s8;
            }
            xs[r * TW + k] = __float2bfloat16(v);
        }
        __syncthreads();
        if (!live) continue;
        const int c0 = t0 / 16 + sub;
        uint4 v[4];
#pragma unroll
        for (int u = 0; u < 4; u++)
            v[u] = c0 + LPR * u < nch ? *(const uint4*)(wr + (c0 + LPR * u) * 16) : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int u = 0; u < 4; u++) {
            int c = c0 + LPR * u;
            if (c >= nch) break;
            const uint32_t* w32 = (const uint32_t*)&v[u];
            float w[16];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                uint32_t q = w32[j];
                uint32_t lo = ((q & 0x007F007Fu) << 7) | ((q & 0x00800080u) << 8);
                uint32_t hi = ((q & 0x7F007F00u) >> 1) | (q & 0x80008000u);
                float2 f0 = __half22float2(*(const __half2*)&lo), f1 = __half22float2(*(const __half2*)&hi);
                w[4 * j] = f0.x;
                w[4 * j + 1] = f1.x;
                w[4 * j + 2] = f0.y;
                w[4 * j + 3] = f1.y;
            }
            float sc = e8m0f(sr[c >> 1]) * 256.f;
#pragma unroll
            for (int r = 0; r < R; r++) {
                float d = 0.f;
                const uint4* xp = (const uint4*)(xs + (size_t)r * TW + (c * 16 - t0));
                uint4 xa = xp[0], xb = xp[1];
                const bf162* p0 = (const bf162*)&xa;
                const bf162* p1 = (const bf162*)&xb;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    float2 f0 = __bfloat1622float2(p0[j]), f1 = __bfloat1622float2(p1[j]);
                    d += w[2 * j] * f0.x + w[2 * j + 1] * f0.y + w[8 + 2 * j] * f1.x + w[9 + 2 * j] * f1.y;
                }
                acc[r] += d * sc;
            }
        }
    }
    if (!live) return;
#pragma unroll
    for (int r = 0; r < R; r++) {
        float t = acc[r];
        for (int o = LPR / 2; o; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
        if (sub == 0) y[(size_t)r * ldy + row] = t;
    }
}
template <int R>
inline void f8_smem_init_r() {
    cudaFuncSetAttribute(k_gemv_f8<R, 32>, cudaFuncAttributeMaxDynamicSharedMemorySize, F8_SMEM_MAX);
    cudaFuncSetAttribute(k_gemv_f8<R, 16>, cudaFuncAttributeMaxDynamicSharedMemorySize, F8_SMEM_MAX);
    cudaFuncSetAttribute(k_gemv_f8<R, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, F8_SMEM_MAX);
}
inline void f8_smem_init() {   // per device (call with each card current)
    f8_smem_init_r<1>(); f8_smem_init_r<2>(); f8_smem_init_r<3>(); f8_smem_init_r<4>();
    f8_smem_init_r<5>(); f8_smem_init_r<6>(); f8_smem_init_r<7>(); f8_smem_init_r<8>();
}
inline int gemv_lpr(int K) { return K >= 4096 ? 32 : K >= 2048 ? 16 : 8; }

// R10: 4 weights at float4 index c of a row as fp32: fp32 weights, or BF16 weights (the checkpoint's router /
// compressor / indexer projections) widened exactly (same products: bit-identical to an fp32 copy, half the bytes)
__device__ __forceinline__ float4 ldw4(const float* wr, int c) { return ((const float4*)wr)[c]; }
__device__ __forceinline__ float4 ldw4(const bf16* wr, int c) {
    const uint2 u = ((const uint2*)wr)[c];
    return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xFFFF0000u), __uint_as_float(u.y << 16),
                       __uint_as_float(u.y & 0xFFFF0000u));
}
// fp32 (or BF16) weight [N][K] (K % 4 == 0)
template <int R, typename WT = float>
__global__ void k_gemv_f32(const WT* __restrict__ W, int N, int K, const float* __restrict__ x, int ldx, float* y,
                           int ldy) {
    int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= N) return;
    const WT* wr = W + (size_t)row * K;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; r++) acc[r] = 0.f;
    for (int c = lane; c < K / 4; c += 32) {
        float4 w = ldw4(wr, c);
#pragma unroll
        for (int r = 0; r < R; r++) {
            float4 xv = ((const float4*)(x + (size_t)r * ldx))[c];
            acc[r] += w.x * xv.x + w.y * xv.y + w.z * xv.z + w.w * xv.w;
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        float t = warp_sum(acc[r]);
        if (lane == 0) y[(size_t)r * ldy + row] = t;
    }
}
// fp32 weight [N][K], small N (router, compressor, indexer): KS warps split K per row (8 / KS rows per block), 4 loads
// in flight per lane; the one-warp-per-row kernel above left most SMs idle at N = 384 (48 blocks)
template <int R, int KS, typename WT = float>
__global__ void __launch_bounds__(256) k_gemv_f32k(const WT* __restrict__ W, int N, int K, const float* __restrict__ x,
                                                   int ldx, float* y, int ldy) {
    __shared__ float red[8][R];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * (8 / KS) + w / KS, ks = w % KS;
    const int K4 = K / 4, seg = (K4 + KS - 1) / KS, c0 = ks * seg, c1 = min(K4, c0 + seg);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; r++) acc[r] = 0.f;
    if (row < N) {
        const WT* wr = W + (size_t)row * K;
        int c = c0 + lane;
        for (; c + 96 < c1; c += 128) {
            float4 wv[4];
#pragma unroll
            for (int u = 0; u < 4; u++) wv[u] = ldw4(wr, c + 32 * u);
#pragma unroll
            for (int u = 0; u < 4; u++)
#pragma unroll
                for (int r = 0; r < R; r++) {
                    float4 xv = ((const float4*)(x + (size_t)r * ldx))[c + 32 * u];
                    acc[r] += wv[u].x * xv.x + wv[u].y * xv.y + wv[u].z * xv.z + wv[u].w * xv.w;
                }
        }
        for (; c < c1; c += 32) {
            float4 wv = ldw4(wr, c);
#pragma unroll
            for (int r = 0; r < R; r++) {
                float4 xv = ((const float4*)(x + (size_t)r * ldx))[c];
                acc[r] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        float t = warp_sum(acc[r]);
        if (lane == 0) red[w][r] = t;
    }
    __syncthreads();
    if (ks == 0 && lane < R && row < N) {
        float t = 0.f;
        for (int j = 0; j < KS; j++) t += red[w + j][lane];   // fixed order: deterministic
        y[(size_t)lane * ldy + row] = t;
    }
}
// bf16 -> fp32 (prefill: the BF16 projections widened for the fp32 GEMM)
__global__ void k_bf16_f32(const bf16* a, size_t n, float* o) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n) o[t] = __bfloat162float(a[t]);
}
// R23 (review r23 L3): the head GEMVs' 8-term dot (k_gemv_bf16 / k_gemv_bf16s / k_gemv_bf16t): one expression, so
// every head kernel's row is bitwise the one-row head's by construction
__device__ __forceinline__ void bf16x8(const uint4& v, float w[8]) {
    const bf16* b = (const bf16*)&v;
#pragma unroll
    for (int j = 0; j < 8; j++) w[j] = __bfloat162float(b[j]);
}
__device__ __forceinline__ float dot8(const float w[8], const float4 a, const float4 b) {
    return w[0] * a.x + w[1] * a.y + w[2] * a.z + w[3] * a.w + w[4] * b.x + w[5] * b.y + w[6] * b.z + w[7] * b.w;
}
// bf16 weight [N][K] (head), K % 8 == 0
template <int R>
__global__ void k_gemv_bf16(const bf16* __restrict__ W, int N, int K, const float* __restrict__ x, int ldx, float* y,
                            int ldy) {
    int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= N) return;
    const uint4* wr = (const uint4*)(W + (size_t)row * K);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; r++) acc[r] = 0.f;
    for (int c = lane; c < K / 8; c += 32) {
        const uint4 v = wr[c];
        float w[8];
        bf16x8(v, w);
#pragma unroll
        for (int r = 0; r < R; r++) {
            const float4* xp = (const float4*)(x + (size_t)r * ldx + c * 8);
            const float4 a = xp[0], bq = xp[1];
            acc[r] += dot8(w, a, bq);
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        float t = warp_sum(acc[r]);
        if (lane == 0) y[(size_t)r * ldy + row] = t;
    }
}

// R23 [hy4-r23-hstore]: k_gemv_bf16 for a y in another card's memory (the head split's slices go straight into the
// last card's logits over PCIe): the block's 8 rows are staged in shared memory and stored as R runs of 8 consecutive
// floats (32 B writes) instead of one 4 B remote store per (row, x row) from lane 0 of each warp, which capped the
// shard at ~2.3 ns per store (cards 0 / 1 at R 3-6: 1.25-1.5x card 2). Loads, lane order and expression are the
// ones of k_gemv_bf16: every row bitwise equal to it (and so to the one-row head).
// RPW rows per warp (x loads shared by the warp's rows; each row's own loads, lane order and expression unchanged):
// 8 RPW rows per block, stored as R runs of 8 RPW floats
template <int R, int RPW = 1>
__global__ void __launch_bounds__(256) k_gemv_bf16s(const bf16* __restrict__ W, int N, int K, const float* __restrict__ x,
                                                    int ldx, float* y, int ldy) {
    constexpr int RB = 8 * RPW;
    __shared__ float ys[R][RB];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, row0 = blockIdx.x * RB + w * RPW;
    if (row0 < N) {
        const uint4* wr[RPW];
#pragma unroll
        for (int q = 0; q < RPW; q++) wr[q] = (const uint4*)(W + (size_t)min(row0 + q, N - 1) * K);
        float acc[RPW][R];
#pragma unroll
        for (int q = 0; q < RPW; q++)
#pragma unroll
            for (int r = 0; r < R; r++) acc[q][r] = 0.f;
        for (int c = lane; c < K / 8; c += 32) {
            uint4 v[RPW];
#pragma unroll
            for (int q = 0; q < RPW; q++) v[q] = wr[q][c];
#pragma unroll
            for (int r = 0; r < R; r++) {
                const float4* xp = (const float4*)(x + (size_t)r * ldx + c * 8);
                const float4 a = xp[0], bq = xp[1];
#pragma unroll
                for (int q = 0; q < RPW; q++) {
                    float wf[8];
                    bf16x8(v[q], wf);
                    acc[q][r] += dot8(wf, a, bq);
                }
            }
        }
#pragma unroll
        for (int q = 0; q < RPW; q++)
#pragma unroll
            for (int r = 0; r < R; r++) {
                float t = warp_sum(acc[q][r]);
                if (lane == 0) ys[r][w * RPW + q] = t;
            }
    }
    __syncthreads();
    for (int t = threadIdx.x; t < R * RB; t += blockDim.x) {
        const int r = t / RB, j = t % RB, rr = blockIdx.x * RB + j;
        if (rr < N) y[(size_t)r * ldy + rr] = ys[r][j];
    }
}

// R20 [hy4-r20-headt]: k_gemv_bf16 with x staged in shared memory per K tile (TW = 1024 columns = 4 chunks of 8 per
// lane) and the 4 weight loads of a tile issued together. Each lane takes the same chunks c = lane + 32 i in the same
// order with the same expression: every row = k_gemv_bf16 bitwise. For R >= 2 (the drafter's 5 rows, verify heads):
// k_gemv_bf16 re-read 2 float4 of x per row per 16-byte weight load from L1.
template <int R>
__global__ void __launch_bounds__(256) k_gemv_bf16t(const bf16* __restrict__ W, int N, int K, const float* __restrict__ x,
                                                    int ldx, float* y, int ldy) {
    constexpr int TW = 1024;
    __shared__ __align__(16) float xs[R][TW];
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const bool live = row < N;
    const uint4* wr = (const uint4*)(W + (size_t)(live ? row : 0) * K);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; r++) acc[r] = 0.f;
    for (int t0 = 0; t0 < K; t0 += TW) {
        const int tw = min(TW, K - t0);
        __syncthreads();
        for (int t = threadIdx.x * 4; t < R * tw; t += blockDim.x * 4) {
            const int r = t / tw, k = t % tw;
            *(float4*)&xs[r][k] = *(const float4*)(x + (size_t)r * ldx + t0 + k);
        }
        __syncthreads();
        if (!live) continue;
        const int c0 = t0 / 8 + lane, nc = (t0 + tw) / 8;
        uint4 v[4];
#pragma unroll
        for (int u = 0; u < 4; u++) v[u] = c0 + 32 * u < nc ? wr[c0 + 32 * u] : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const int c = c0 + 32 * u;
            if (c >= nc) break;
            float w[8];
            bf16x8(v[u], w);
#pragma unroll
            for (int r = 0; r < R; r++) {
                const float4* xp = (const float4*)&xs[r][c * 8 - t0];
                acc[r] += dot8(w, xp[0], xp[1]);
            }
        }
    }
    if (!live) return;
#pragma unroll
    for (int r = 0; r < R; r++) {
        float t = warp_sum(acc[r]);
        if (lane == 0) y[(size_t)r * ldy + row] = t;
    }
}

// ---------------------------------------------------------------- dequant to bf16 (prefill GEMM path)

// FP8 [N][K] rows [r0, r0 + nr) -> bf16 [nr][K]
__global__ void k_deq_f8(const uint8_t* W, const uint8_t* S, int K, int r0, int nr, bf16* out) {
    size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i >= (size_t)nr * K) return;
    int r = (int)(i / K) + r0, k = (int)(i % K);
    __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(*(const __nv_fp8x2_storage_t*)(W + (size_t)r * K + k), __NV_E4M3);
    float2 f = __half22float2(__half2(h2));
    float sc = e8m0f(S[(size_t)(r / 32) * (K / 32) + k / 32]);
    out[i] = __float2bfloat16(f.x * sc);
    out[i + 1] = __float2bfloat16(f.y * sc);
}
// release prep [hy4-rel-q8]: Q8_0 matrix (int8 [N][K] + fp16 scale per row and 32 columns, split from the GGUF
// blocks at load) rows [r0, r0 + nr) -> bf16 for the prefill GEMM (int8 x fp16 rounded once to bf16, relative 2^-9)
__global__ void k_deq_q8(const int8_t* W, const __half* S, int K, int r0, int nr, bf16* out) {
    size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i >= (size_t)nr * K) return;
    const int r = (int)(i / K) + r0, k = (int)(i % K);
    const float sc = __half2float(S[(size_t)r * (K / 32) + k / 32]);
    const char2 w = *(const char2*)(W + (size_t)r * K + k);
    out[i] = __float2bfloat16(sc * (float)w.x);
    out[i + 1] = __float2bfloat16(sc * (float)w.y);
}
// [hy4-rel-q8]: x [n] rows at stride ldx -> bf16 [n][K] at stride ldy
__global__ void k_to_bf16s(const float* x, int ldx, int n, int K, bf16* y, int ldy) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)n * K) return;
    int i = (int)(t / K), k = (int)(t % K);
    y[(size_t)i * ldy + k] = __float2bfloat16(x[(size_t)i * ldx + k]);
}
// release prep [hy4-rel-q6k]: Engram rows in Q6_K (the GGUF's tables: one 210 B super-block of 256 values per row:
// ql[128] | qh[64] | scales int8[16] | d fp16), each row in its 264 B staging slot -> fp32 [nrows][256]; the value
// order and the fp32 arithmetic of ggml / gguf-py dequantize ((d * scale) * q): bitwise equal
__global__ void k_eg_decode_q6k(const uint8_t* rows, int nrows, float* emb) {
    const int r = blockIdx.x, t = threadIdx.x;   // 256 threads: one output value each
    const uint8_t* p = rows + (size_t)r * 264;
    const int half = t >> 7, j = t & 127, quad = j >> 5, l = j & 31;   // y[half * 128 + quad * 32 + l]
    const uint8_t* ql = p + half * 64;
    const uint8_t* qh = p + 128 + half * 32;
    const int8_t* sc = (const int8_t*)(p + 192) + half * 8;
    const float d = __half2float(*(const __half*)(p + 208));
    const int lo = quad & 1 ? ql[l + 32] : ql[l];
    const int q = ((quad >> 1 ? lo >> 4 : lo & 15) | (((qh[l] >> (2 * quad)) & 3) << 4)) - 32;
    emb[(size_t)r * EG_HD + t] = (d * (float)sc[l / 16 + 2 * quad]) * (float)q;
}
// [hy4-dec5-egz] the same decode with the rows read in place from mapped pinned host memory (decode batches: no H2D
// copy, which queued behind the tier's admission copies on the copy engine): each block stages its 264 B slot in
// shared memory with 4 B loads first; values and arithmetic = k_eg_decode_q6k (bitwise)
__global__ void k_eg_decode_q6k_h(const uint8_t* rows, int nrows, float* emb) {
    __shared__ uint32_t sm[66];
    const int r = blockIdx.x, t = threadIdx.x;
    if (t < 66) sm[t] = ((const volatile uint32_t*)(rows + (size_t)r * 264))[t];
    __syncthreads();
    const uint8_t* p = (const uint8_t*)sm;
    const int half = t >> 7, j = t & 127, quad = j >> 5, l = j & 31;
    const uint8_t* ql = p + half * 64;
    const uint8_t* qh = p + 128 + half * 32;
    const int8_t* sc = (const int8_t*)(p + 192) + half * 8;
    const float d = __half2float(*(const __half*)(p + 208));
    const int lo = quad & 1 ? ql[l + 32] : ql[l];
    const int q = ((quad >> 1 ? lo >> 4 : lo & 15) | (((qh[l] >> (2 * quad)) & 3) << 4)) - 32;
    emb[(size_t)r * EG_HD + t] = (d * (float)sc[l / 16 + 2 * quad]) * (float)q;
}
__constant__ float c_fp4[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
// FP4 matrix [N][K] (bytes K/2 per row, lo nibble = even element; e8m0 per 32) -> bf16 [N][K]; one thread per byte
__global__ void k_deq_fp4(const uint8_t* q, const uint8_t* s, int N, int K, bf16* out) {
    __shared__ float lut[16];
    if (threadIdx.x < 16) lut[threadIdx.x] = c_fp4[threadIdx.x];
    __syncthreads();
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)N * K / 2) return;
    int r = (int)(i / (K / 2)), j = (int)(i % (K / 2));
    uint8_t b = q[i];
    float sc = e8m0f(s[(size_t)r * (K / 32) + (2 * j) / 32]);
    out[(size_t)r * K + 2 * j] = __float2bfloat16(lut[b & 15] * sc);
    out[(size_t)r * K + 2 * j + 1] = __float2bfloat16(lut[b >> 4] * sc);
}
// codebook matrix (cb3g128: 48 B per 128 group = 32 B of 2-bit fields + 16 B high bits; cb2g128: 32 B), fp16 scale
// per 128 -> bf16. Element k of a group: field byte k & 31, bits 2 (k >> 5); high bit = bit k of bytes 32..47.
// codebook values in cb[] (float, as hy4_quant.py)
__global__ void k_deq_cb(const uint8_t* q, const __half* s, int N, int K, int bits, const float* cb, bf16* out) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)N * K) return;
    int r = (int)(i / K), k = (int)(i % K);
    int g = k >> 7, kk = k & 127;
    int gb = bits == 3 ? 48 : 32;
    const uint8_t* p = q + ((size_t)r * (K / 128) + g) * gb;
    int code = (p[kk & 31] >> (2 * (kk >> 5))) & 3;
    if (bits == 3) code |= ((p[32 + (kk >> 3)] >> (kk & 7)) & 1) << 2;
    float sc = __half2float(s[(size_t)r * (K / 128) + g]);
    out[i] = __float2bfloat16(cb[code] * sc);
}


// vectorized prefill dequant: one thread per 8 consecutive elements of a row (one 16 B bf16 store)
__global__ void k_deq_cb8(const uint8_t* q, const __half* s, int N, int K, int bits, const float* cb, bf16* out) {
    __shared__ float c[8];
    if (threadIdx.x < 8) c[threadIdx.x] = cb[threadIdx.x < (1 << bits) ? threadIdx.x : 0];
    __syncthreads();
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)N * K / 8) return;
    size_t e0 = t * 8;
    int r = (int)(e0 / K), k = (int)(e0 % K);
    int g = k >> 7, kk = k & 127;
    int gb = bits == 3 ? 48 : 32;
    const uint8_t* p = q + ((size_t)r * (K / 128) + g) * gb;
    uint2 f = *(const uint2*)(p + (kk & 31));          // 8 field bytes (kk & 31 is a multiple of 8)
    const uint8_t* fb = (const uint8_t*)&f;
    int sh = 2 * (kk >> 5);
    uint32_t hb = bits == 3 ? p[32 + (kk >> 3)] : 0;
    float sc = __half2float(s[(size_t)r * (K / 128) + g]);
    __align__(16) bf16 o[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        int code = ((fb[j] >> sh) & 3) | (((hb >> j) & 1) << 2);
        o[j] = __float2bfloat16(c[code] * sc);
    }
    *(uint4*)(out + e0) = *(const uint4*)o;
}
// FP4: one thread per 8 bytes (16 elements, two 16 B stores)
__global__ void k_deq_fp4v(const uint8_t* q, const uint8_t* s, int N, int K, bf16* out) {
    __shared__ float lut[16];
    if (threadIdx.x < 16) lut[threadIdx.x] = c_fp4[threadIdx.x];
    __syncthreads();
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)N * K / 16) return;
    size_t e0 = t * 16;
    int r = (int)(e0 / K), k = (int)(e0 % K);
    uint2 b = *(const uint2*)(q + e0 / 2);
    const uint8_t* bb = (const uint8_t*)&b;
    float sc = e8m0f(s[(size_t)r * (K / 32) + k / 32]);
    __align__(16) bf16 o[16];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        o[2 * j] = __float2bfloat16(lut[bb[j] & 15] * sc);
        o[2 * j + 1] = __float2bfloat16(lut[bb[j] >> 4] * sc);
    }
    *(uint4*)(out + e0) = *(const uint4*)o;
    *(uint4*)(out + e0 + 8) = *(const uint4*)(o + 8);
}

