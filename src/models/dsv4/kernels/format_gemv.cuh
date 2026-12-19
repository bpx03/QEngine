// DSV4 kernels: GEMVs of the weight formats (rows <= MAXR, warp per output row).
// Holds: k_gemv_f8 / _f8t, f8_smem_init, gemv_lpr, k_gemv_f32 / _f32k, k_bf16_f32, k_gemv_bf16 / _bf16s / _bf16t.
// Piece of kernels.cuh (R5 split), included in namespace dsv4 after kernels/format.cuh; not standalone.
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
// order, same products and sums: each row's result = the 1-row k_gemv_f8 bitwise (tests/test_gemv_rows_bench.cu).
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

// R23 [dsv4-r23-hstore]: k_gemv_bf16 for a y in another card's memory (the head split's slices go straight into the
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

// R20 [dsv4-r20-headt]: k_gemv_bf16 with x staged in shared memory per K tile (TW = 1024 columns = 4 chunks of 8 per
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

