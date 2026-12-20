#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <climits>
#include <cstdint>

#include "kernels.cuh"

namespace glimmer {

// Muse Glimmer 1.5 DFlash-2 Assistant constants (meta-models/Muse-Glimmer-1.5-30B-INT4-assistant)
constexpr int kDflH = 6656;
constexpr int kDflI = 19968;
constexpr int kDflLayers = 5;
constexpr int kDflNq = 32;
constexpr int kDflNkv = 8;
constexpr int kDflHd = 128;
constexpr int kDflQpk = kDflNq / kDflNkv;  // 4
constexpr int kDflQkv = (kDflNq + 2 * kDflNkv) * kDflHd;  // 6144
constexpr int kDflKv = 2 * kDflNkv * kDflHd;              // 2048
constexpr int kDflTaps = 5;
constexpr int kDflWin = 2048;
constexpr int kDflRing = 2080;    // 2048 + 32 rollback headroom (65 * 32)
constexpr int kDflSplits = 32;    // 65 rows/split (<= 65 fits easily in smem)
constexpr int kDflRingPer = (kDflRing + kDflSplits - 1) / kDflSplits;  // 65
constexpr int kDflMaxBlock = 16;
constexpr int kDflGs = 16;
constexpr int kDflG = kDflH / kDflGs;       // 416
constexpr int kDflKp = 4 * kDflG;           // 1664 = 2 sides * 2 taps * 416 groups
constexpr int kDflRank = 256;
constexpr int kDflTopK = 16;

struct DflRing {
    bf16* k[kDflLayers];  // [kDflRing][kDflNkv][kDflHd]
    bf16* v[kDflLayers];  // [kDflRing][kDflNkv][kDflHd]
    int* tag;             // [kDflRing], -1 = empty
};

// ---------------------------------------------------------------------------
// 1. Raw FQ4 embed gather (NO scaleless RMSNorm, matching dflash.cpp!) -> fp32 [B][H]
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_dfl_embed_fq4(
    const uint32_t* __restrict__ q, const __half2* __restrict__ meta,
    const int* __restrict__ tokens, int m, int H, float* __restrict__ out) {
    const int mi = blockIdx.x;
    if (mi >= m) return;
    const int tok = tokens[mi];
    const int ng = H >> 8;
    const int n_u32 = H >> 3;
    const uint32_t* qrow = q + (size_t)tok * n_u32;
    const __half2* mrow = meta + (size_t)tok * ng;
    float* dst = out + (size_t)mi * H;

    for (int u = threadIdx.x; u < n_u32; u += 256) {
        const float2 so = __half22float2(mrow[u >> 5]);
        const uint32_t p = qrow[u];
        float vals[8];
#pragma unroll
        for (int b = 0; b < 4; b++) {
            uint32_t byte = (p >> (8 * b)) & 0xFFu;
            float v0 = ((float)(byte & 0xFu) + so.y) * so.x;
            float v1 = ((float)(byte >> 4) + so.y) * so.x;
            vals[2 * b] = __bfloat162float(__float2bfloat16(v0));
            vals[2 * b + 1] = __bfloat162float(__float2bfloat16(v1));
        }
        float4* o4 = reinterpret_cast<float4*>(dst + u * 8);
        o4[0] = make_float4(vals[0], vals[1], vals[2], vals[3]);
        o4[1] = make_float4(vals[4], vals[5], vals[6], vals[7]);
    }
}

inline void dfl_embed_fq4(const FQ4& emb, const int* tokens, int m, float* out, cudaStream_t st) {
    k_dfl_embed_fq4<<<m, 256, 0, st>>>(emb.q, emb.meta, tokens, m, emb.k, out);
}

// ---------------------------------------------------------------------------
// 2. Tap target residual stream -> bf16 tap[(row0 + r) * 5 + j][H]
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_dfl_tap(
    const float* __restrict__ resid, int j, bf16* __restrict__ tap, int row0, int H) {
    const int r = blockIdx.x;
    const float4* src = reinterpret_cast<const float4*>(resid + (size_t)r * H);
    uint2* dst = reinterpret_cast<uint2*>(tap + ((size_t)(row0 + r) * kDflTaps + j) * H);
    const int n4 = H >> 2;
    for (int i = threadIdx.x; i < n4; i += 256) {
        float4 v = src[i];
        bf162 o[2];
        o[0] = __floats2bfloat162_rn(v.x, v.y);
        o[1] = __floats2bfloat162_rn(v.z, v.w);
        dst[i] = *reinterpret_cast<const uint2*>(o);
    }
}

inline void dfl_tap(const float* resid, int m, int j, bf16* tap, int row0, int H, cudaStream_t st) {
    if (m > 0) k_dfl_tap<<<m, 256, 0, st>>>(resid, j, tap, row0, H);
}

// ---------------------------------------------------------------------------
// 3. Standard Qwen3 RMSNorm (x * r * w, NO +1.0!) — 512 threads, unrolled, 0 stack
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(512) k_dfl_rms(
    const float* __restrict__ x, int ldx, const bf16* __restrict__ w,
    int H, float eps, bf16* __restrict__ out) {
    const int mi = blockIdx.x;
    const int n4 = H >> 2;
    const float4* xr = reinterpret_cast<const float4*>(x + (size_t)mi * ldx);
    const uint2* wr = reinterpret_cast<const uint2*>(w);
    uint2* yr = reinterpret_cast<uint2*>(out + (size_t)mi * H);

    constexpr int kMaxV4 = 4;  // 512 * 4 * 4 = 8192 >= 6656
    float4 reg[kMaxV4];
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < kMaxV4; k++) {
        const int i = threadIdx.x + k * 512;
        if (i < n4) {
            float4 v = xr[i];
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            reg[k] = v;
        }
    }
    const float r = rsqrtf(block_sum_f(ss) / (float)H + eps);
#pragma unroll
    for (int k = 0; k < kMaxV4; k++) {
        const int i = threadIdx.x + k * 512;
        if (i < n4) {
            float4 v = reg[k];
            uint2 wu = wr[i];
            const bf162* wp = reinterpret_cast<const bf162*>(&wu);
            float2 w01 = __bfloat1622float2(wp[0]);
            float2 w23 = __bfloat1622float2(wp[1]);
            bf162 o[2];
            o[0] = __floats2bfloat162_rn(v.x * r * w01.x, v.y * r * w01.y);
            o[1] = __floats2bfloat162_rn(v.z * r * w23.x, v.w * r * w23.y);
            yr[i] = *reinterpret_cast<const uint2*>(o);
        }
    }
}

inline void dfl_rms(const float* x, int ldx, const bf16* w, int m, int H, float eps, bf16* out, cudaStream_t st) {
    if (m > 0) k_dfl_rms<<<m, 512, 0, st>>>(x, ldx, w, H, eps, out);
}

// ---------------------------------------------------------------------------
// 4. DFlash-2 2-tap group-16 dynamic convolution (exact match to dflash2.cpp & q27)
//    side = 0: out[t, ch] = bf16(sum_{o=0..1, t-o>=0} (base[0, o, ch] + dyn[t, 0, o, ch/16]) * xb[t-o, ch])
//    side = 1: add[t, ch] +=     sum_{o=0..1, t-o>=0} (base[1, o, ch] + dyn[t, 1, o, ch/16]) * xf[t-o, ch]
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_dfl_conv(
    const float* __restrict__ xf, const bf16* __restrict__ xb,
    const float* __restrict__ dyn, int side,
    const bf16* __restrict__ base,
    bf16* __restrict__ out, float* __restrict__ add) {
    const int t = blockIdx.x;
    const int ch = blockIdx.y * 256 + threadIdx.x;
    if (ch >= kDflH) return;
    const int g = ch / kDflGs;
    const float* d = dyn + (size_t)t * kDflKp + side * 2 * kDflG;
    const bf16* bside = base + (size_t)side * 2 * kDflH;

    float acc = 0.f;
#pragma unroll
    for (int o = 0; o < 2; o++) {
        if (t - o < 0) continue;
        const size_t ix = (size_t)(t - o) * kDflH + ch;
        const float v = xf ? __bfloat162float(__float2bfloat16(xf[ix])) : __bfloat162float(xb[ix]);
        const float w = __bfloat162float(bside[o * kDflH + ch]) + __bfloat162float(__float2bfloat16(d[o * kDflG + g]));
        acc = fmaf(w, v, acc);
    }
    if (add) {
        add[(size_t)t * kDflH + ch] += __bfloat162float(__float2bfloat16(acc));
    } else {
        out[(size_t)t * kDflH + ch] = __float2bfloat16(acc);
    }
}

inline void dfl_conv(const float* xf, const bf16* xb, const float* dyn, int side,
                     const bf16* base, int B, bf16* out, float* add, cudaStream_t st) {
    dim3 grid(B, (kDflH + 255) / 256);
    k_dfl_conv<<<grid, 256, 0, st>>>(xf, xb, dyn, side, base, out, add);
}

// ---------------------------------------------------------------------------
// 5. BF16 skinny GEMM via MMA m16n8k16 (for conv kernel_projection [1664, 6656] & selh [256, 6656])
//    Y[m, N] = X[m, K] @ W[N, K]^T (m <= 16, K % 64 == 0)
// ---------------------------------------------------------------------------
template <int NT, bool SPLIT_K>
__global__ void __launch_bounds__(128) k_bf16_mma_64r_sk(
    const bf16* __restrict__ w, int N, int K,
    const bf16* __restrict__ x, int ldx, float* __restrict__ y, int ldy, int m) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * 64 + warp * 16;
    if (blockIdx.x * 64 >= N) return;

    const int ntiles = K >> 6;  // K / 64
    const int sk = SPLIT_K ? gridDim.y : 1;
    const int sp = SPLIT_K ? blockIdx.y : 0;
    const int per = (ntiles + sk - 1) / sk;
    const int t0 = sp * per;
    const int t1 = min(ntiles, t0 + per);
    if (t0 >= t1) return;

    __shared__ __align__(16) bf16 sx[NT * 8][72];

    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; nt++)
        acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;

    const int g_lane = lane >> 2;
    const int tq = lane & 3;
    const int r0 = row0 + g_lane;
    const int r1 = row0 + g_lane + 8;

    for (int kt = t0; kt < t1; kt++) {
        const int kbase = kt << 6;
        // Load X[0..NT*8-1, kbase..kbase+63]: each row = 8 uint4s
        for (int idx = threadIdx.x; idx < NT * 8 * 8; idx += 128) {
            const int tok = idx >> 3;
            const int c = (idx & 7) << 3;
            uint4 xv = (tok < m) ? *reinterpret_cast<const uint4*>(x + (size_t)tok * ldx + kbase + c) : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sx[tok][c]) = xv;
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < 4; kk++) {
            const int col = kk * 16 + tq * 2;
            const int gcol = kbase + col;
            uint32_t a[4] = {0, 0, 0, 0};
            if (r0 < N) {
                const bf16* wp0 = w + (size_t)r0 * K + gcol;
                a[0] = __ldg(reinterpret_cast<const uint32_t*>(wp0));
                a[2] = __ldg(reinterpret_cast<const uint32_t*>(wp0 + 8));
            }
            if (r1 < N) {
                const bf16* wp1 = w + (size_t)r1 * K + gcol;
                a[1] = __ldg(reinterpret_cast<const uint32_t*>(wp1));
                a[3] = __ldg(reinterpret_cast<const uint32_t*>(wp1 + 8));
            }
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                const int tok = nt * 8 + g_lane;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sx[tok][col]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sx[tok][col + 8]);
                mma_m16n8k16_bf16(acc[nt], a, b0, b1);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
        const int tok0 = nt * 8 + tq * 2;
        const int tok1 = tok0 + 1;
        if constexpr (!SPLIT_K) {
            if (r0 < N) {
                if (tok0 < m) y[(size_t)tok0 * ldy + r0] = acc[nt][0];
                if (tok1 < m) y[(size_t)tok1 * ldy + r0] = acc[nt][1];
            }
            if (r1 < N) {
                if (tok0 < m) y[(size_t)tok0 * ldy + r1] = acc[nt][2];
                if (tok1 < m) y[(size_t)tok1 * ldy + r1] = acc[nt][3];
            }
        } else {
            if (r0 < N) {
                if (tok0 < m) atomicAdd(&y[(size_t)tok0 * ldy + r0], acc[nt][0]);
                if (tok1 < m) atomicAdd(&y[(size_t)tok1 * ldy + r0], acc[nt][1]);
            }
            if (r1 < N) {
                if (tok0 < m) atomicAdd(&y[(size_t)tok0 * ldy + r1], acc[nt][2]);
                if (tok1 < m) atomicAdd(&y[(size_t)tok1 * ldy + r1], acc[nt][3]);
            }
        }
    }
}

inline void bf16_gemm_skinny(const bf16* w, int N, int K, const bf16* x, int ldx,
                             float* y, int ldy, int m, cudaStream_t st) {
    const int bx = (N + 63) / 64;
    const int sk = (bx < 64 && (K >> 6) >= 8) ? 8 : 1;
    if (sk > 1) {
        CUDA_CHECK(cudaMemsetAsync(y, 0, (size_t)m * ldy * sizeof(float), st));
        if (m <= 8) k_bf16_mma_64r_sk<1, true><<<dim3(bx, sk), 128, 0, st>>>(w, N, K, x, ldx, y, ldy, m);
        else        k_bf16_mma_64r_sk<2, true><<<dim3(bx, sk), 128, 0, st>>>(w, N, K, x, ldx, y, ldy, m);
    } else {
        if (m <= 8) k_bf16_mma_64r_sk<1, false><<<bx, 128, 0, st>>>(w, N, K, x, ldx, y, ldy, m);
        else        k_bf16_mma_64r_sk<2, false><<<bx, 128, 0, st>>>(w, N, K, x, ldx, y, ldy, m);
    }
}

// ---------------------------------------------------------------------------
// 6. Qwen3 QK-norm + NEOX RoPE for DFlash-2 block Q/K/V and context K/V ring
// ---------------------------------------------------------------------------
__device__ __forceinline__ float dfl_head_norm_rope(
    float val, const bf16* w, const double* inv_freq, int pos, float eps, float* sh) {
    const int d = threadIdx.x;
    float ss = val * val;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((d & 31) == 0) sh[d >> 5] = ss;
    __syncthreads();
    const float r = rsqrtf((sh[0] + sh[1] + sh[2] + sh[3]) / 128.f + eps);
    float y = val * r * __bfloat162float(w[d]);
    __syncthreads();
    sh[4 + d] = y;
    __syncthreads();
    const int pair = d & 63;
    double ang = (double)pos * inv_freq[pair];
    float c = (float)cos(ang);
    float s = (float)sin(ang);
    return (d < 64) ? (sh[4 + pair] * c - sh[4 + pair + 64] * s)
                    : (sh[4 + pair + 64] * c + sh[4 + pair] * s);
}

__global__ void __launch_bounds__(128) k_dfl_qkv_block(
    const float* __restrict__ proj, const bf16* __restrict__ qn, const bf16* __restrict__ kn,
    const double* __restrict__ inv_freq, const int* __restrict__ d_pos, float eps,
    bf16* __restrict__ q, bf16* __restrict__ kb, bf16* __restrict__ vb) {
    __shared__ float sh[4 + 128];
    const int t = blockIdx.x;
    const int hh = blockIdx.y;
    const int d = threadIdx.x;
    const int pos = *d_pos + t;
    const float* pr = proj + (size_t)t * kDflQkv;

    if (hh < kDflNq) {
        float y = dfl_head_norm_rope(pr[hh * 128 + d], qn, inv_freq, pos, eps, sh);
        q[((size_t)t * kDflNq + hh) * 128 + d] = __float2bfloat16(y);
    } else if (hh < kDflNq + kDflNkv) {
        const int h = hh - kDflNq;
        float y = dfl_head_norm_rope(pr[(kDflNq + h) * 128 + d], kn, inv_freq, pos, eps, sh);
        kb[((size_t)t * kDflNkv + h) * 128 + d] = __float2bfloat16(y);
    } else {
        const int h = hh - kDflNq - kDflNkv;
        vb[((size_t)t * kDflNkv + h) * 128 + d] = __float2bfloat16(pr[(kDflNq + kDflNkv + h) * 128 + d]);
    }
}

inline void dfl_qkv_block(const float* proj, const bf16* qn, const bf16* kn,
                          const double* inv_freq, const int* d_pos, int B, float eps,
                          bf16* q, bf16* kb, bf16* vb, cudaStream_t st) {
    k_dfl_qkv_block<<<dim3(B, kDflNq + 2 * kDflNkv), 128, 0, st>>>(proj, qn, kn, inv_freq, d_pos, eps, q, kb, vb);
}

__global__ void __launch_bounds__(128) k_dfl_kv_ctx(
    const float* __restrict__ kvp, const bf16* __restrict__ kn,
    const double* __restrict__ inv_freq, int pos0, const int* __restrict__ d_pos, int row0,
    float eps, bf16* __restrict__ k_ring, bf16* __restrict__ v_ring, int* __restrict__ tag, bool write_tag) {
    __shared__ float sh[4 + 128];
    const int t = blockIdx.x;
    const int hh = blockIdx.y;
    const int d = threadIdx.x;
    const int p = (d_pos ? *d_pos : pos0) + row0 + t;
    const int slot = p % kDflRing;
    const float* pr = kvp + (size_t)t * kDflKv;
    if (hh < kDflNkv) {
        float y = dfl_head_norm_rope(pr[hh * 128 + d], kn, inv_freq, p, eps, sh);
        k_ring[((size_t)slot * kDflNkv + hh) * 128 + d] = __float2bfloat16(y);
    } else {
        const int h = hh - kDflNkv;
        v_ring[((size_t)slot * kDflNkv + h) * 128 + d] = __float2bfloat16(pr[(kDflNkv + h) * 128 + d]);
    }
    if (write_tag && hh == 0 && d == 0) tag[slot] = p;
}

inline void dfl_kv_ctx(const float* kvp, const bf16* kn, const double* inv_freq,
                       int pos0, const int* d_pos, int row0, int m, float eps,
                       bf16* k_ring, bf16* v_ring, int* tag, bool write_tag, cudaStream_t st) {
    if (m > 0) k_dfl_kv_ctx<<<dim3(m, 2 * kDflNkv), 128, 0, st>>>(
        kvp, kn, inv_freq, pos0, d_pos, row0, eps, k_ring, v_ring, tag, write_tag);
}

__global__ void k_dfl_ring_inval(int* __restrict__ tag, int from_pos) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < kDflRing && tag[r] >= from_pos) tag[r] = -1;
}

inline void dfl_ring_inval(int* tag, int from_pos, cudaStream_t st) {
    k_dfl_ring_inval<<<(kDflRing + 255) / 256, 256, 0, st>>>(tag, from_pos);
}

// ---------------------------------------------------------------------------
// 7. DFlash-2 Non-Causal Block Attention (context ring SWA-2048 + full B block)
//    Split-K across 32 ring splits (65 rows each) + 1 block split (B rows).
//    Supports any B <= 16! 8 warps/block (256 threads): each warp processes t = warp, warp+8.
// ---------------------------------------------------------------------------
constexpr int kDflAttnPart = kDflHd + 2;  // 130 floats: o[128], m, l

__global__ void __launch_bounds__(256) k_dfl_attn_split(
    const bf16* __restrict__ q,
    const bf16* __restrict__ kb, const bf16* __restrict__ vb,
    const bf16* __restrict__ k_ring, const bf16* __restrict__ v_ring,
    const int* __restrict__ tag, const int* __restrict__ d_pos, int B,
    float* __restrict__ work) {  // [kDflSplits + 1][kDflNq][B][kDflAttnPart]
    __shared__ __align__(16) bf16 Ks[kDflRingPer][kDflHd];
    __shared__ __align__(16) bf16 Vs[kDflRingPer][kDflHd];
    __shared__ int Ps[kDflRingPer];
    __shared__ int nrow;
    __shared__ int wcnt[8];

    const int kvh = blockIdx.x;
    const int s = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int apos = *d_pos;

    int n = 0;
    if (s < kDflSplits) {
        const int r0 = s * kDflRingPer;
        const int r1 = min(r0 + kDflRingPer, kDflRing);
        const int r = r0 + tid;
        const int p = (r < r1) ? tag[r] : -1;
        // Visible to at least row 0 (apos): 0 <= p < apos and apos - p < kDflWin
        const bool vis = (p >= 0 && p < apos && (apos - p) < kDflWin);
        const unsigned bal = __ballot_sync(0xffffffffu, vis);
        if (lane == 0) wcnt[warp] = __popc(bal);
        __syncthreads();
        int off = 0;
        for (int w = 0; w < warp; w++) off += wcnt[w];
        if (vis) Ps[off + __popc(bal & ((1u << lane) - 1))] = r;
        if (tid == 0) {
            int tot = 0;
            for (int w = 0; w < 8; w++) tot += wcnt[w];
            nrow = tot;
        }
        __syncthreads();
        n = nrow;
        for (int idx = tid; idx < n * 16; idx += 256) {
            const int j = idx >> 4;
            const int c = (idx & 15) << 3;
            const size_t o = ((size_t)Ps[j] * kDflNkv + kvh) * kDflHd + c;
            *reinterpret_cast<uint4*>(&Ks[j][c]) = *reinterpret_cast<const uint4*>(k_ring + o);
            *reinterpret_cast<uint4*>(&Vs[j][c]) = *reinterpret_cast<const uint4*>(v_ring + o);
        }
        __syncthreads();
        for (int j = tid; j < n; j += 256) Ps[j] = tag[Ps[j]];
        __syncthreads();
    } else {
        n = B;
        for (int idx = tid; idx < n * 16; idx += 256) {
            const int j = idx >> 4;
            const int c = (idx & 15) << 3;
            const size_t o = ((size_t)j * kDflNkv + kvh) * kDflHd + c;
            *reinterpret_cast<uint4*>(&Ks[j][c]) = *reinterpret_cast<const uint4*>(kb + o);
            *reinterpret_cast<uint4*>(&Vs[j][c]) = *reinterpret_cast<const uint4*>(vb + o);
        }
        if (tid < B) Ps[tid] = -1;  // block keys always visible to all block queries!
        __syncthreads();
    }

    constexpr float kScale = 0.08838834764831845f;
    for (int t = warp; t < B; t += 8) {
        const int qpos = apos + t;
        float qv[kDflQpk][4];
#pragma unroll
        for (int hq = 0; hq < kDflQpk; hq++) {
            const uint2 qr = *reinterpret_cast<const uint2*>(
                q + ((size_t)t * kDflNq + kvh * kDflQpk + hq) * kDflHd + lane * 4);
            const bf162* qp = reinterpret_cast<const bf162*>(&qr);
            float2 a = __bfloat1622float2(qp[0]), b = __bfloat1622float2(qp[1]);
            qv[hq][0] = a.x; qv[hq][1] = a.y; qv[hq][2] = b.x; qv[hq][3] = b.y;
        }

        float mx[kDflQpk], ls[kDflQpk], acc[kDflQpk][4];
#pragma unroll
        for (int hq = 0; hq < kDflQpk; hq++) {
            mx[hq] = -FLT_MAX; ls[hq] = 0.f;
            acc[hq][0] = acc[hq][1] = acc[hq][2] = acc[hq][3] = 0.f;
        }

        for (int j = 0; j < n; j++) {
            const int p = Ps[j];
            if (p >= 0 && (qpos - p) >= kDflWin) continue;
            const uint2 kr = *reinterpret_cast<const uint2*>(&Ks[j][lane * 4]);
            const bf162* kp = reinterpret_cast<const bf162*>(&kr);
            float2 k01 = __bfloat1622float2(kp[0]), k23 = __bfloat1622float2(kp[1]);
            float dt[kDflQpk];
#pragma unroll
            for (int hq = 0; hq < kDflQpk; hq++) {
                dt[hq] = qv[hq][0] * k01.x + qv[hq][1] * k01.y + qv[hq][2] * k23.x + qv[hq][3] * k23.y;
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1)
#pragma unroll
                for (int hq = 0; hq < kDflQpk; hq++) dt[hq] += __shfl_xor_sync(0xffffffffu, dt[hq], o);

            const uint2 vr = *reinterpret_cast<const uint2*>(&Vs[j][lane * 4]);
            const bf162* vp = reinterpret_cast<const bf162*>(&vr);
            float2 v01 = __bfloat1622float2(vp[0]), v23 = __bfloat1622float2(vp[1]);
#pragma unroll
            for (int hq = 0; hq < kDflQpk; hq++) {
                const float sc = dt[hq] * kScale;
                const float mn = fmaxf(mx[hq], sc);
                const float fa = (mx[hq] == -FLT_MAX) ? 0.f : __expf(mx[hq] - mn);
                const float fp = __expf(sc - mn);
                acc[hq][0] = acc[hq][0] * fa + fp * v01.x;
                acc[hq][1] = acc[hq][1] * fa + fp * v01.y;
                acc[hq][2] = acc[hq][2] * fa + fp * v23.x;
                acc[hq][3] = acc[hq][3] * fa + fp * v23.y;
                ls[hq] = ls[hq] * fa + fp;
                mx[hq] = mn;
            }
        }

#pragma unroll
        for (int hq = 0; hq < kDflQpk; hq++) {
            float* w = work + (((size_t)s * kDflNq + kvh * kDflQpk + hq) * B + t) * kDflAttnPart;
            w[lane * 4 + 0] = acc[hq][0];
            w[lane * 4 + 1] = acc[hq][1];
            w[lane * 4 + 2] = acc[hq][2];
            w[lane * 4 + 3] = acc[hq][3];
            if (lane == 0) { w[kDflHd] = mx[hq]; w[kDflHd + 1] = ls[hq]; }
        }
    }
}

__global__ void __launch_bounds__(128) k_dfl_attn_combine(
    const float* __restrict__ work, int B, bf16* __restrict__ out) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;
    float M = -FLT_MAX;
    for (int s = 0; s <= kDflSplits; s++) {
        const float* w = work + (((size_t)s * kDflNq + h) * B + t) * kDflAttnPart;
        if (w[kDflHd + 1] > 0.f) M = fmaxf(M, w[kDflHd]);
    }
    float a = 0.f, l = 0.f;
    for (int s = 0; s <= kDflSplits; s++) {
        const float* w = work + (((size_t)s * kDflNq + h) * B + t) * kDflAttnPart;
        if (w[kDflHd + 1] > 0.f) {
            float f = __expf(w[kDflHd] - M);
            a += w[d] * f;
            l += w[kDflHd + 1] * f;
        }
    }
    out[(size_t)t * kDflNq * kDflHd + h * kDflHd + d] = __float2bfloat16((l > 0.f) ? (a / l) : 0.f);
}

inline size_t dfl_attn_work_floats() {
    return (size_t)(kDflSplits + 1) * kDflNq * kDflMaxBlock * kDflAttnPart;
}

inline void dfl_attn(const bf16* q, const bf16* kb, const bf16* vb,
                     const bf16* k_ring, const bf16* v_ring, const int* tag,
                     const int* d_pos, int B, float* work, bf16* out, cudaStream_t st) {
    k_dfl_attn_split<<<dim3(kDflNkv, kDflSplits + 1), 256, 0, st>>>(
        q, kb, vb, k_ring, v_ring, tag, d_pos, B, work);
    k_dfl_attn_combine<<<dim3(kDflNq, B), 128, 0, st>>>(work, B, out);
}

// ---------------------------------------------------------------------------
// 8. Device-side P2P sum for TP2 drafter MLP (B <= 16 rows x H)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_dfl_p2p_sum(
    const float* __restrict__ local_x, const float* __restrict__ peer_x,
    float* __restrict__ out, int H,
    const uint32_t* __restrict__ local_flag, uint32_t* __restrict__ peer_flag,
    const DecodeArgs* __restrict__ d_args) {
    if (local_flag && peer_flag && d_args) {
        const uint32_t seq = d_args->seq;
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            __threadfence_system();
            p2p_st_release_sys(peer_flag, seq);
        }
        if (threadIdx.x == 0) {
            while (p2p_ld_acquire_sys(local_flag) != seq) {}
        }
        __syncthreads();
    }
    const int mi = blockIdx.x;
    const int n4 = H >> 2;
    const float4* lx = reinterpret_cast<const float4*>(local_x + (size_t)mi * H);
    const float4* px = reinterpret_cast<const float4*>(peer_x + (size_t)mi * H);
    float4* dst = reinterpret_cast<float4*>(out + (size_t)mi * H);
    for (int i = threadIdx.x; i < n4; i += 256) {
        float4 a = lx[i];
        float4 b = ld_cv_f4(px + i);
        dst[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
}

inline void dfl_p2p_sum(const float* local_x, const float* peer_x, float* out, int B, int H,
                        const uint32_t* local_flag, uint32_t* peer_flag,
                        const DecodeArgs* d_args, cudaStream_t st) {
    k_dfl_p2p_sum<<<B, 256, 0, st>>>(local_x, peer_x, out, H, local_flag, peer_flag, d_args);
}

// ---------------------------------------------------------------------------
// 9. Exact Top-16 per row (M <= 15 rows) + TP2 P2P merge + Bilinear Candidate Selector
// ---------------------------------------------------------------------------
template <int E>
__device__ void dfl_block_top16(float (&v)[E], int (&id)[E], float* outv, int* outid) {
    __shared__ float sv[8];
    __shared__ int si[8];
    __shared__ int win;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    for (int rd = 0; rd < kDflTopK; rd++) {
        float bv = -FLT_MAX;
        int bi = INT_MAX;
#pragma unroll
        for (int e = 0; e < E; e++)
            if (v[e] > bv || (v[e] == bv && id[e] < bi)) { bv = v[e]; bi = id[e]; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sv[wp] = bv; si[wp] = bi; }
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int i = 1; i < 8; i++)
                if (sv[i] > bv || (sv[i] == bv && si[i] < bi)) { bv = sv[i]; bi = si[i]; }
            outv[rd] = bv;
            outid[rd] = bi;
            win = bi;
        }
        __syncthreads();
        const int wn = win;
#pragma unroll
        for (int e = 0; e < E; e++)
            if (id[e] == wn) { v[e] = -FLT_MAX; id[e] = INT_MAX; }
        __syncthreads();
    }
}

constexpr int kDflTkChunk = 2048;
constexpr int kDflTkE = kDflTkChunk / 256;  // 8

__global__ void __launch_bounds__(256) k_dfl_top16_chunk(
    const float* __restrict__ logits, int v_local, int v_off, ValIdx* __restrict__ chunk) {
    const int r = blockIdx.x;
    const int c = blockIdx.y;
    float val[kDflTkE];
    int id[kDflTkE];
#pragma unroll
    for (int e = 0; e < kDflTkE; e++) {
        const int i = c * kDflTkChunk + e * 256 + threadIdx.x;
        if (i < v_local) { val[e] = logits[(size_t)r * v_local + i]; id[e] = v_off + i; }
        else             { val[e] = -FLT_MAX; id[e] = INT_MAX; }
    }
    __shared__ float ov[kDflTopK];
    __shared__ int oi[kDflTopK];
    dfl_block_top16<kDflTkE>(val, id, ov, oi);
    if (threadIdx.x < kDflTopK) {
        chunk[((size_t)r * gridDim.y + c) * kDflTopK + threadIdx.x] = {ov[threadIdx.x], oi[threadIdx.x]};
    }
}

__global__ void __launch_bounds__(256) k_dfl_top16_local_merge(
    const ValIdx* __restrict__ chunk, int nchunks, ValIdx* __restrict__ out) {
    const int r = blockIdx.x;
    constexpr int E = 8;  // supports up to 2048 candidates (128 chunks -> 262K local vocab)
    float val[E];
    int id[E];
    const int tot = nchunks * kDflTopK;
#pragma unroll
    for (int e = 0; e < E; e++) {
        const int idx = e * 256 + threadIdx.x;
        if (idx < tot) {
            ValIdx x = chunk[(size_t)r * tot + idx];
            val[e] = x.val; id[e] = x.idx;
        } else {
            val[e] = -FLT_MAX; id[e] = INT_MAX;
        }
    }
    __shared__ float ov[kDflTopK];
    __shared__ int oi[kDflTopK];
    dfl_block_top16<E>(val, id, ov, oi);
    if (threadIdx.x < kDflTopK) {
        out[(size_t)r * kDflTopK + threadIdx.x] = {ov[threadIdx.x], oi[threadIdx.x]};
    }
}

// Merge local + optional P2P peer top-16 into unary[M][16] and cand[M][16]
__global__ void __launch_bounds__(256) k_dfl_top16_p2p_merge(
    const ValIdx* __restrict__ local_p, const ValIdx* __restrict__ peer_p,
    float* __restrict__ unary, int* __restrict__ cand,
    const uint32_t* __restrict__ local_flag, uint32_t* __restrict__ peer_flag,
    const DecodeArgs* __restrict__ d_args) {
    if (local_flag && peer_flag && d_args) {
        const uint32_t seq = d_args->seq;
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            __threadfence_system();
            p2p_st_release_sys(peer_flag, seq);
        }
        if (threadIdx.x == 0) {
            while (p2p_ld_acquire_sys(local_flag) != seq) {}
        }
        __syncthreads();
    }
    const int r = blockIdx.x;
    float val[1] = {-FLT_MAX};
    int id[1] = {INT_MAX};
    if (threadIdx.x < kDflTopK) {
        ValIdx x = local_p[(size_t)r * kDflTopK + threadIdx.x];
        val[0] = x.val; id[0] = x.idx;
    } else if (peer_p && threadIdx.x < 2 * kDflTopK) {
        // Coherent P2P read of peer's top-16
        const uint2* pp = reinterpret_cast<const uint2*>(peer_p + (size_t)r * kDflTopK + (threadIdx.x - kDflTopK));
        uint2 raw;
        asm volatile("ld.global.cv.v2.u32 {%0, %1}, [%2];" : "=r"(raw.x), "=r"(raw.y) : "l"(pp));
        val[0] = __uint_as_float(raw.x);
        id[0] = (int)raw.y;
    }
    __shared__ float ov[kDflTopK];
    __shared__ int oi[kDflTopK];
    dfl_block_top16<1>(val, id, ov, oi);
    if (threadIdx.x < kDflTopK) {
        unary[(size_t)r * kDflTopK + threadIdx.x] = ov[threadIdx.x];
        cand[(size_t)r * kDflTopK + threadIdx.x] = oi[threadIdx.x];
    }
}

inline size_t dfl_topk_chunk_count(int v_local) {
    const int nc = (v_local + kDflTkChunk - 1) / kDflTkChunk;
    return (size_t)kDflMaxBlock * nc * kDflTopK;
}

inline void dfl_top16_local(const float* logits, int v_local, int v_off, int M,
                            ValIdx* chunk, ValIdx* pairs, cudaStream_t st) {
    const int nc = (v_local + kDflTkChunk - 1) / kDflTkChunk;
    k_dfl_top16_chunk<<<dim3(M, nc), 256, 0, st>>>(logits, v_local, v_off, chunk);
    k_dfl_top16_local_merge<<<M, 256, 0, st>>>(chunk, nc, pairs);
}

inline void dfl_top16_merge(const ValIdx* local_p, const ValIdx* peer_p, int M,
                            float* unary, int* cand,
                            const uint32_t* local_flag, uint32_t* peer_flag,
                            const DecodeArgs* d_args, cudaStream_t st) {
    k_dfl_top16_p2p_merge<<<M, 256, 0, st>>>(local_p, peer_p, unary, cand, local_flag, peer_flag, d_args);
}

// Bilinear candidate selector: 1 block of 256 threads (= kDflRank) reads pred_cb & succ_cb directly!
__global__ void __launch_bounds__(256) k_dfl_select(
    const float* __restrict__ unary, const int* __restrict__ cand,
    const float* __restrict__ hp,
    const bf16* __restrict__ pred_cb, const bf16* __restrict__ succ_cb,
    int M, int V, int* __restrict__ tokens) {
    __shared__ float part[8][kDflTopK];
    __shared__ int s_pred_tok;
    const int r = threadIdx.x;  // 0..255 (= kDflRank)
    const int lane = r & 31;
    const int wp = r >> 5;

    if (r == 0) {
        int a0 = tokens[0];
        s_pred_tok = (a0 >= 0 && a0 < V) ? a0 : 0;
    }
    __syncthreads();

    for (int j = 0; j < M; j++) {
        const int ptok = s_pred_tok;
        const float a = __bfloat162float(pred_cb[(size_t)ptok * kDflRank + r]) *
                        __bfloat162float(__float2bfloat16(hp[(size_t)j * kDflRank + r]));
        float s[kDflTopK];
#pragma unroll
        for (int k = 0; k < kDflTopK; k++) {
            int ctok = cand[(size_t)j * kDflTopK + k];
            if (ctok < 0 || ctok >= V) ctok = 0;
            s[k] = a * __bfloat162float(succ_cb[(size_t)ctok * kDflRank + r]);
        }
#pragma unroll
        for (int k = 0; k < kDflTopK; k++)
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) s[k] += __shfl_xor_sync(0xffffffffu, s[k], o);
        if (lane == 0) {
#pragma unroll
            for (int k = 0; k < kDflTopK; k++) part[wp][k] = s[k];
        }
        __syncthreads();

        if (r == 0) {
            int bk = 0;
            float bs = -FLT_MAX;
            for (int k = 0; k < kDflTopK; k++) {
                float x = unary[(size_t)j * kDflTopK + k];
#pragma unroll
                for (int w = 0; w < 8; w++) x += part[w][k];
                if (x > bs) { bs = x; bk = k; }
            }
            int chosen = cand[(size_t)j * kDflTopK + bk];
            if (chosen < 0 || chosen >= V) chosen = tokens[0];
            tokens[1 + j] = chosen;
            s_pred_tok = chosen;
        }
        __syncthreads();
    }
}

inline void dfl_select(const float* unary, const int* cand, const float* hp,
                       const bf16* pred_cb, const bf16* succ_cb,
                       int M, int V, int* tokens, cudaStream_t st) {
    k_dfl_select<<<1, 256, 0, st>>>(unary, cand, hp, pred_cb, succ_cb, M, V, tokens);
}

// Fill block input tokens [anchor, mask, mask, ..., mask]
__global__ void k_dfl_set_block_tokens(int* __restrict__ tok, const int* __restrict__ anchor,
                                       int mask_id, int B) {
    int i = threadIdx.x;
    if (i < B) tok[i] = (i == 0) ? *anchor : mask_id;
}

inline void dfl_set_block_tokens(int* tok, const int* anchor, int mask_id, int B, cudaStream_t st) {
    k_dfl_set_block_tokens<<<1, 32, 0, st>>>(tok, anchor, mask_id, B);
}

// Coherent P2P broadcast of rank 0's draft tokens[0..B-1] to rank 1
__global__ void k_dfl_bcast_toks(
    int* __restrict__ local_tok, const int* __restrict__ peer_tok, int B, int rank,
    const uint32_t* __restrict__ local_flag, uint32_t* __restrict__ peer_flag,
    const DecodeArgs* __restrict__ d_args) {
    const uint32_t seq = d_args->seq;
    if (threadIdx.x == 0) {
        if (rank == 0) __threadfence_system();
        p2p_st_release_sys(peer_flag, seq);
        while (p2p_ld_acquire_sys(local_flag) != seq) {}
    }
    __syncthreads();
    if (rank != 0 && threadIdx.x < B) {
        uint32_t v;
        asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(peer_tok + threadIdx.x));
        local_tok[threadIdx.x] = (int)v;
    }
}

inline void dfl_bcast_toks(int* local_tok, const int* peer_tok, int B, int rank,
                           const uint32_t* local_flag, uint32_t* peer_flag,
                           const DecodeArgs* d_args, cudaStream_t st) {
    k_dfl_bcast_toks<<<1, 32, 0, st>>>(local_tok, peer_tok, B, rank, local_flag, peer_flag, d_args);
}

// Multi-row local argmax for target verify (m <= 16 rows of [m, v_local] logits -> ValIdx[m])
__global__ void __launch_bounds__(256) k_argmax_local_rows(
    const float* __restrict__ logits, int v_local, int v_off, ValIdx* __restrict__ out) {
    __shared__ float sv[8];
    __shared__ int si[8];
    const int mi = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* row = logits + (size_t)mi * v_local;

    float best_v = -FLT_MAX;
    int best_i = -1;
    for (int i = tid; i < v_local; i += 256) {
        float x = row[i];
        if (x > best_v) { best_v = x; best_i = i + v_off; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, o);
        int oi = __shfl_xor_sync(0xffffffffu, best_i, o);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { sv[warp] = best_v; si[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        best_v = (lane < 8) ? sv[lane] : -FLT_MAX;
        best_i = (lane < 8) ? si[lane] : -1;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, o);
            int oi = __shfl_xor_sync(0xffffffffu, best_i, o);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) out[mi] = {best_v, best_i};
    }
}

inline void argmax_local_rows(const float* logits, int v_local, int v_off, int m, ValIdx* out, cudaStream_t st) {
    k_argmax_local_rows<<<m, 256, 0, st>>>(logits, v_local, v_off, out);
}

}  // namespace glimmer
