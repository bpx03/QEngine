#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>

#include "../../common/common.h"

namespace glimmer {

// Fractional-Q4 (group_size = 256) weight matrix on device.
// Packed nibble layout matches meta-models/Muse-Glimmer-1.5-30B-INT4:
//   q:    [N, K/2] uint8  (low nibble = even col, high nibble = odd col; uint4 in 0..15)
//   meta: [N, K/256] __half2 (x = scale, y = offset — bit-exact to checkpoint fp16!)
// Exact value: w[n, k] = (q[n, k] + meta[n, k/256].y) * meta[n, k/256].x
struct FQ4 {
    const uint32_t* q = nullptr;   // [N][K/8] uint32 (32 u32 per 256-weight group)
    const __half2* meta = nullptr; // [N][K/256] __half2 (scale, offset)
    int n = 0;
    int k = 0;
};

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float warp_min(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fminf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float block_sum_f(float v) {
    __shared__ float sh[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    v = warp_sum(v);
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    float out = 0.f;
    if (warp == 0) {
        out = (lane < nwarps) ? sh[lane] : 0.f;
        out = warp_sum(out);
        if (lane == 0) sh[0] = out;
    }
    __syncthreads();
    return sh[0];
}

__device__ __forceinline__ float block_max_f(float v) {
    __shared__ float sh[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    v = warp_max(v);
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    float out = 0.f;
    if (warp == 0) {
        out = (lane < nwarps) ? sh[lane] : 0.f;
        out = warp_max(out);
        if (lane == 0) sh[0] = out;
    }
    __syncthreads();
    return sh[0];
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.f + __expf(-x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.f / (1.f + __expf(-x));
}

// ---------------------------------------------------------------------------
// 1. Load-time metadata packing: (fp16 scale, fp16 offset) -> __half2(scale, offset)
// ---------------------------------------------------------------------------
__global__ void k_fq4_pack_meta(const __half* __restrict__ sc, const __half* __restrict__ off,
                                __half2* __restrict__ meta, size_t count) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    meta[idx] = __halves2half2(sc[idx], off[idx]);
}

inline void fq4_pack_meta(const __half* sc, const __half* off, __half2* meta, size_t count, cudaStream_t st) {
    int threads = 256;
    int blocks = (int)((count + threads - 1) / threads);
    k_fq4_pack_meta<<<blocks, threads, 0, st>>>(sc, off, meta, count);
}

// ---------------------------------------------------------------------------
// 2. Embed gather from FQ4 embed_tokens + scaleless RMSNorm -> resid [m][H] (fp32)
// ---------------------------------------------------------------------------
__global__ void k_embed_fq4_norm(const uint32_t* __restrict__ q, const __half2* __restrict__ meta,
                                 const int* __restrict__ tokens, int m, int H, float eps,
                                 float* __restrict__ resid) {
    const int mi = blockIdx.x;
    if (mi >= m) return;
    const int tok = tokens[mi];
    const int ng = H >> 8;  // H / 256
    float* out = resid + (size_t)mi * H;

    // Pass 1: dequantize row into resid & accumulate sum of squares
    // 256 threads/block: each thread handles 1 uint32 (8 cols) at a time
    const uint32_t* qrow = q + (size_t)tok * (H >> 3);
    const __half2* mrow = meta + (size_t)tok * ng;

    float ss = 0.f;
    const int n_u32 = H >> 3;
    for (int u = threadIdx.x; u < n_u32; u += blockDim.x) {
        const int g = u >> 5;  // 32 u32 per group of 256
        const float2 so = __half22float2(mrow[g]);
        const uint32_t p = qrow[u];
        float vals[8];
#pragma unroll
        for (int b = 0; b < 4; b++) {
            uint32_t byte = (p >> (8 * b)) & 0xFFu;
            float v0 = ((float)(byte & 0xFu) + so.y) * so.x;
            float v1 = ((float)(byte >> 4) + so.y) * so.x;
            // Match HF dequant().to(bf16) rounding
            v0 = __bfloat162float(__float2bfloat16(v0));
            v1 = __bfloat162float(__float2bfloat16(v1));
            vals[2 * b] = v0;
            vals[2 * b + 1] = v1;
            ss += v0 * v0 + v1 * v1;
        }
        float4* o4 = reinterpret_cast<float4*>(out + u * 8);
        o4[0] = make_float4(vals[0], vals[1], vals[2], vals[3]);
        o4[1] = make_float4(vals[4], vals[5], vals[6], vals[7]);
    }
    const float r = rsqrtf(block_sum_f(ss) / (float)H + eps);
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        out[i] *= r;
    }
}

inline void embed_fq4_norm(const FQ4& emb, const int* tokens, int m, float eps, float* resid, cudaStream_t st) {
    k_embed_fq4_norm<<<m, 256, 0, st>>>(emb.q, emb.meta, tokens, m, emb.k, eps, resid);
}

// ---------------------------------------------------------------------------
// 3. RMSNorm with (1 + w) offset: x (fp32) -> out (bf16), float4 single-pass
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_rmsnorm_plus1(
    const float* __restrict__ x, const bf16* __restrict__ w,
    int H, float eps, bf16* __restrict__ out) {
    const int mi = blockIdx.x;
    const float4* xr = reinterpret_cast<const float4*>(x + (size_t)mi * H);
    const uint2* wr = reinterpret_cast<const uint2*>(w);
    uint2* yr = reinterpret_cast<uint2*>(out + (size_t)mi * H);
    const int n4 = H >> 2;

    constexpr int kMaxV4 = 7;  // supports H <= 7168
    float4 reg[kMaxV4];
    float ss = 0.f;
    int cnt = 0;
    for (int i = threadIdx.x; i < n4; i += 256) {
        float4 v = xr[i];
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        if (cnt < kMaxV4) reg[cnt++] = v;
    }
    const float r = rsqrtf(block_sum_f(ss) / (float)H + eps);
    int k = 0;
    for (int i = threadIdx.x; i < n4; i += 256, k++) {
        float4 v = (k < kMaxV4) ? reg[k] : xr[i];
        uint2 wu = wr[i];
        const bf162* wp = reinterpret_cast<const bf162*>(&wu);
        float2 w01 = __bfloat1622float2(wp[0]);
        float2 w23 = __bfloat1622float2(wp[1]);
        bf162 o[2];
        o[0] = __floats2bfloat162_rn(v.x * r * (1.f + w01.x), v.y * r * (1.f + w01.y));
        o[1] = __floats2bfloat162_rn(v.z * r * (1.f + w23.x), v.w * r * (1.f + w23.y));
        yr[i] = *reinterpret_cast<const uint2*>(o);
    }
}

inline void rmsnorm_plus1(const float* x, const bf16* w, int m, int H, float eps, bf16* out, cudaStream_t st) {
    k_rmsnorm_plus1<<<m, 256, 0, st>>>(x, w, H, eps, out);
}

// Device-side per-step arguments for CUDA-graphed decode / verify / batched decode
constexpr int kMaxSlots = 32;
constexpr int kKvPageSize = 64;
constexpr int kKvPageShift = 6;
constexpr int kKvPageMask = 63;

struct DecodeArgs {
    int tok;
    int pos;
    uint32_t seq;
};

struct BatchArgs {
    int tok[kMaxSlots];
    int slot[kMaxSlots];
    int pos[kMaxSlots];
    uint32_t seq;
};

constexpr int kP2pSlots = 256;

__device__ __forceinline__ float4 ld_cv_f4(const float4* p) {
    float4 v;
    asm volatile("ld.global.cv.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ void p2p_st_release_sys(uint32_t* p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t p2p_ld_acquire_sys(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

// Standalone 1-thread device P2P barrier for multi-block (m > 1) all-reduce
__global__ void k_p2p_barrier(const uint32_t* __restrict__ local_flag,
                              uint32_t* __restrict__ peer_flag,
                              const DecodeArgs* __restrict__ d_args) {
    const uint32_t seq = d_args->seq;
    __threadfence_system();
    p2p_st_release_sys(peer_flag, seq);
    while (p2p_ld_acquire_sys(local_flag) != seq) {
        asm volatile("nanosleep.u32 32;");
    }
}

inline void p2p_barrier(const uint32_t* local_flag, uint32_t* peer_flag,
                        const DecodeArgs* d_args, cudaStream_t st) {
    k_p2p_barrier<<<1, 1, 0, st>>>(local_flag, peer_flag, d_args);
}

// ---------------------------------------------------------------------------
// 4. Fused (optional P2P peer sum) + Sandwich Post-Norm + Residual Add + Next Pre-Norm
//    Single-pass register-cached float4: reads local_x, peer_x (NVLink!), and resid ONCE!
//    If local_flag != nullptr (and m == 1): fuses device-side P2P barrier directly in CTA 0!
//    If peer != nullptr: s = local + peer; else s = local.
//    resid += rmsnorm(s, post_w, post_eps, +1)
//    If next_w != nullptr: next_out = bf16(rmsnorm(resid, next_w, pre_eps, +1))
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(512) k_sandwich_add_norm(
    const float* __restrict__ local_x,
    const float* __restrict__ peer_x,
    float* __restrict__ resid,
    const bf16* __restrict__ post_w,
    float post_eps,
    const bf16* __restrict__ next_w,
    float pre_eps,
    bf16* __restrict__ next_out,
    int H,
    const uint32_t* __restrict__ local_flag,
    uint32_t* __restrict__ peer_flag,
    const DecodeArgs* __restrict__ d_args) {
    if (local_flag && peer_flag && d_args) {
        const uint32_t seq = d_args->seq;
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            __threadfence_system();
            p2p_st_release_sys(peer_flag, seq);
        }
        if (threadIdx.x == 0) {
            while (p2p_ld_acquire_sys(local_flag) != seq) {
                // tight poll on local L2-coherent flag for minimal NVLink barrier latency
            }
        }
        __syncthreads();
    }

    const int mi = blockIdx.x;
    const int n4 = H >> 2;
    const float4* lx = reinterpret_cast<const float4*>(local_x + (size_t)mi * H);
    const float4* px = peer_x ? reinterpret_cast<const float4*>(peer_x + (size_t)mi * H) : nullptr;
    float4* rr = reinterpret_cast<float4*>(resid + (size_t)mi * H);
    const uint2* pw = reinterpret_cast<const uint2*>(post_w);

    // 512 threads x 4 float4 = 8192 floats (> H=6656): compile-time unrolled, 0 bytes stack!
    constexpr int kMaxV4 = 4;
    float4 sreg[kMaxV4];

    // Pass 1: single coalesced float4 read of local_x + peer_x (NVLink read ONCE, bypass L1!)
    float ss1 = 0.f;
#pragma unroll
    for (int k = 0; k < kMaxV4; k++) {
        const int i = threadIdx.x + k * 512;
        if (i < n4) {
            float4 a = lx[i];
            if (px) {
                float4 b = ld_cv_f4(px + i);
                a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
            }
            ss1 += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
            sreg[k] = a;
        }
    }
    const float r1 = rsqrtf(block_sum_f(ss1) / (float)H + post_eps);

    // Pass 2: update resid += norm(s) * (1 + post_w) and cache updated resid in sreg[]
    float ss2 = 0.f;
#pragma unroll
    for (int k = 0; k < kMaxV4; k++) {
        const int i = threadIdx.x + k * 512;
        if (i < n4) {
            float4 a = sreg[k];
            uint2 pwu = pw[i];
            const bf162* pwp = reinterpret_cast<const bf162*>(&pwu);
            float2 w01 = __bfloat1622float2(pwp[0]);
            float2 w23 = __bfloat1622float2(pwp[1]);
            float4 rv = rr[i];
            rv.x += a.x * r1 * (1.f + w01.x);
            rv.y += a.y * r1 * (1.f + w01.y);
            rv.z += a.z * r1 * (1.f + w23.x);
            rv.w += a.w * r1 * (1.f + w23.y);
            rr[i] = rv;
            ss2 += rv.x * rv.x + rv.y * rv.y + rv.z * rv.z + rv.w * rv.w;
            sreg[k] = rv;
        }
    }

    // Pass 3: emit next_out directly from sreg[] (zero re-reads of resid!)
    if (next_w && next_out) {
        const float r2 = rsqrtf(block_sum_f(ss2) / (float)H + pre_eps);
        const uint2* nw = reinterpret_cast<const uint2*>(next_w);
        uint2* yr = reinterpret_cast<uint2*>(next_out + (size_t)mi * H);
#pragma unroll
        for (int k = 0; k < kMaxV4; k++) {
            const int i = threadIdx.x + k * 512;
            if (i < n4) {
                float4 rv = sreg[k];
                uint2 nwu = nw[i];
                const bf162* nwp = reinterpret_cast<const bf162*>(&nwu);
                float2 w01 = __bfloat1622float2(nwp[0]);
                float2 w23 = __bfloat1622float2(nwp[1]);
                bf162 o[2];
                o[0] = __floats2bfloat162_rn(rv.x * r2 * (1.f + w01.x), rv.y * r2 * (1.f + w01.y));
                o[1] = __floats2bfloat162_rn(rv.z * r2 * (1.f + w23.x), rv.w * r2 * (1.f + w23.y));
                yr[i] = *reinterpret_cast<const uint2*>(o);
            }
        }
    }
}

inline void sandwich_add_norm(const float* local_x, const float* peer_x, float* resid,
                              const bf16* post_w, float post_eps,
                              const bf16* next_w, float pre_eps, bf16* next_out,
                              int m, int H, cudaStream_t st,
                              const uint32_t* local_flag = nullptr,
                              uint32_t* peer_flag = nullptr,
                              const DecodeArgs* d_args = nullptr) {
    k_sandwich_add_norm<<<m, 512, 0, st>>>(local_x, peer_x, resid, post_w, post_eps,
                                           next_w, pre_eps, next_out, H,
                                           local_flag, peer_flag, d_args);
}

// BF16-partial variant for prefill (m > 16): halves NVLink traffic (2x faster AR!)
__device__ __forceinline__ uint2 ld_cv_u2(const uint2* p) {
    uint2 v;
    asm volatile("ld.global.cv.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

__global__ void __launch_bounds__(512) k_sandwich_add_norm_bf16(
    const bf16* __restrict__ local_x,
    const bf16* __restrict__ peer_x,
    float* __restrict__ resid,
    const bf16* __restrict__ post_w,
    float post_eps,
    const bf16* __restrict__ next_w,
    float pre_eps,
    bf16* __restrict__ next_out,
    int H,
    const uint32_t* __restrict__ local_flag,
    uint32_t* __restrict__ peer_flag,
    const DecodeArgs* __restrict__ d_args) {
    if (local_flag && peer_flag && d_args) {
        const uint32_t seq = d_args->seq;
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            __threadfence_system();
            p2p_st_release_sys(peer_flag, seq);
        }
        if (threadIdx.x == 0) {
            while (p2p_ld_acquire_sys(local_flag) != seq) {
            }
        }
        __syncthreads();
    }

    const int mi = blockIdx.x;
    const int n4 = H >> 2;
    const uint2* lx = reinterpret_cast<const uint2*>(local_x + (size_t)mi * H);
    const uint2* px = peer_x ? reinterpret_cast<const uint2*>(peer_x + (size_t)mi * H) : nullptr;
    float4* rr = reinterpret_cast<float4*>(resid + (size_t)mi * H);
    const uint2* pw = reinterpret_cast<const uint2*>(post_w);

    constexpr int kMaxV4 = 4;
    float4 sreg[kMaxV4];

    float ss1 = 0.f;
#pragma unroll
    for (int k = 0; k < kMaxV4; k++) {
        const int i = threadIdx.x + k * 512;
        if (i < n4) {
            uint2 lu = lx[i];
            const bf162* lp = reinterpret_cast<const bf162*>(&lu);
            float2 a01 = __bfloat1622float2(lp[0]);
            float2 a23 = __bfloat1622float2(lp[1]);
            float4 a = make_float4(a01.x, a01.y, a23.x, a23.y);
            if (px) {
                uint2 pu = ld_cv_u2(px + i);
                const bf162* pp = reinterpret_cast<const bf162*>(&pu);
                float2 b01 = __bfloat1622float2(pp[0]);
                float2 b23 = __bfloat1622float2(pp[1]);
                a.x += b01.x; a.y += b01.y; a.z += b23.x; a.w += b23.y;
            }
            ss1 += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
            sreg[k] = a;
        }
    }
    const float r1 = rsqrtf(block_sum_f(ss1) / (float)H + post_eps);

    float ss2 = 0.f;
#pragma unroll
    for (int k = 0; k < kMaxV4; k++) {
        const int i = threadIdx.x + k * 512;
        if (i < n4) {
            float4 a = sreg[k];
            uint2 pwu = pw[i];
            const bf162* pwp = reinterpret_cast<const bf162*>(&pwu);
            float2 w01 = __bfloat1622float2(pwp[0]);
            float2 w23 = __bfloat1622float2(pwp[1]);
            float4 rv = rr[i];
            rv.x += a.x * r1 * (1.f + w01.x);
            rv.y += a.y * r1 * (1.f + w01.y);
            rv.z += a.z * r1 * (1.f + w23.x);
            rv.w += a.w * r1 * (1.f + w23.y);
            rr[i] = rv;
            ss2 += rv.x * rv.x + rv.y * rv.y + rv.z * rv.z + rv.w * rv.w;
            sreg[k] = rv;
        }
    }

    if (next_w && next_out) {
        const float r2 = rsqrtf(block_sum_f(ss2) / (float)H + pre_eps);
        const uint2* nw = reinterpret_cast<const uint2*>(next_w);
        uint2* yr = reinterpret_cast<uint2*>(next_out + (size_t)mi * H);
#pragma unroll
        for (int k = 0; k < kMaxV4; k++) {
            const int i = threadIdx.x + k * 512;
            if (i < n4) {
                float4 rv = sreg[k];
                uint2 nwu = nw[i];
                const bf162* nwp = reinterpret_cast<const bf162*>(&nwu);
                float2 w01 = __bfloat1622float2(nwp[0]);
                float2 w23 = __bfloat1622float2(nwp[1]);
                bf162 o[2];
                o[0] = __floats2bfloat162_rn(rv.x * r2 * (1.f + w01.x), rv.y * r2 * (1.f + w01.y));
                o[1] = __floats2bfloat162_rn(rv.z * r2 * (1.f + w23.x), rv.w * r2 * (1.f + w23.y));
                yr[i] = *reinterpret_cast<const uint2*>(o);
            }
        }
    }
}

__device__ __forceinline__ uint4 ld_cv_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

// Exp 6h: Fused P2P BF16 AllReduce + Sandwich Post-Norm + Residual Add + Next Pre-Norm + W4A8 EO-Quant!
// Eliminates 103x k_quant_x_fq4_eo launches AND 103x w.xn HBM write+read round-trips per step at B>=17!
__global__ void __launch_bounds__(512) k_sandwich_add_norm_bf16_w4a8(
    const bf16* __restrict__ local_x,
    const bf16* __restrict__ peer_x,
    float* __restrict__ resid,
    const bf16* __restrict__ post_w,
    float post_eps,
    const bf16* __restrict__ next_w,
    float pre_eps,
    int8_t* __restrict__ xq,
    float* __restrict__ x_sc,
    float* __restrict__ x_gsum,
    int H,
    const uint32_t* __restrict__ local_flag,
    uint32_t* __restrict__ peer_flag,
    const DecodeArgs* __restrict__ d_args) {
    if (local_flag && peer_flag && d_args) {
        const uint32_t seq = d_args->seq;
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            __threadfence_system();
            p2p_st_release_sys(peer_flag, seq);
        }
        if (threadIdx.x == 0) {
            while (p2p_ld_acquire_sys(local_flag) != seq) {
            }
        }
        __syncthreads();
    }

    const int mi = blockIdx.x;
    const int warp = threadIdx.x >> 5;  // 0..15 (16 warps/block)
    const int lane = threadIdx.x & 31;  // 0..31 -> 8 consecutive cols = 256 cols/warp = 1 W4A8 group!
    const int ng = H >> 8;              // 26 groups for H=6656 (fits in 2 passes of 16 warps!)

    const uint4* lx = reinterpret_cast<const uint4*>(local_x + (size_t)mi * H);
    const uint4* px = peer_x ? reinterpret_cast<const uint4*>(peer_x + (size_t)mi * H) : nullptr;
    float4* rr = reinterpret_cast<float4*>(resid + (size_t)mi * H);
    const uint4* pw = reinterpret_cast<const uint4*>(post_w);
    const uint4* nw = reinterpret_cast<const uint4*>(next_w);

    float4 s0[2], s1[2];

    // Pass 1: single coalesced uint4 read of local_x + peer_x (NVLink read ONCE!)
    float ss1 = 0.f;
#pragma unroll
    for (int k = 0; k < 2; k++) {
        const int g = warp + k * 16;
        if (g < ng) {
            const int idx8 = g * 32 + lane;
            uint4 lu = lx[idx8];
            const bf162* lp = reinterpret_cast<const bf162*>(&lu);
            float2 a0 = __bfloat1622float2(lp[0]);
            float2 a1 = __bfloat1622float2(lp[1]);
            float2 a2 = __bfloat1622float2(lp[2]);
            float2 a3 = __bfloat1622float2(lp[3]);
            if (px) {
                uint4 pu = ld_cv_u4(px + idx8);
                const bf162* pp = reinterpret_cast<const bf162*>(&pu);
                float2 b0 = __bfloat1622float2(pp[0]);
                float2 b1 = __bfloat1622float2(pp[1]);
                float2 b2 = __bfloat1622float2(pp[2]);
                float2 b3 = __bfloat1622float2(pp[3]);
                a0.x += b0.x; a0.y += b0.y; a1.x += b1.x; a1.y += b1.y;
                a2.x += b2.x; a2.y += b2.y; a3.x += b3.x; a3.y += b3.y;
            }
            ss1 += a0.x * a0.x + a0.y * a0.y + a1.x * a1.x + a1.y * a1.y +
                   a2.x * a2.x + a2.y * a2.y + a3.x * a3.x + a3.y * a3.y;
            s0[k] = make_float4(a0.x, a0.y, a1.x, a1.y);
            s1[k] = make_float4(a2.x, a2.y, a3.x, a3.y);
        }
    }
    const float r1 = rsqrtf(block_sum_f(ss1) / (float)H + post_eps);

    // Pass 2: update resid += norm(s) * (1 + post_w) and cache updated resid
    float ss2 = 0.f;
#pragma unroll
    for (int k = 0; k < 2; k++) {
        const int g = warp + k * 16;
        if (g < ng) {
            const int idx8 = g * 32 + lane;
            uint4 pwu = pw[idx8];
            const bf162* pwp = reinterpret_cast<const bf162*>(&pwu);
            float2 w0 = __bfloat1622float2(pwp[0]);
            float2 w1 = __bfloat1622float2(pwp[1]);
            float2 w2 = __bfloat1622float2(pwp[2]);
            float2 w3 = __bfloat1622float2(pwp[3]);
            float4 rv0 = rr[idx8 * 2];
            float4 rv1 = rr[idx8 * 2 + 1];
            rv0.x += s0[k].x * r1 * (1.f + w0.x);
            rv0.y += s0[k].y * r1 * (1.f + w0.y);
            rv0.z += s0[k].z * r1 * (1.f + w1.x);
            rv0.w += s0[k].w * r1 * (1.f + w1.y);
            rv1.x += s1[k].x * r1 * (1.f + w2.x);
            rv1.y += s1[k].y * r1 * (1.f + w2.y);
            rv1.z += s1[k].z * r1 * (1.f + w3.x);
            rv1.w += s1[k].w * r1 * (1.f + w3.y);
            rr[idx8 * 2]     = rv0;
            rr[idx8 * 2 + 1] = rv1;
            ss2 += rv0.x * rv0.x + rv0.y * rv0.y + rv0.z * rv0.z + rv0.w * rv0.w +
                   rv1.x * rv1.x + rv1.y * rv1.y + rv1.z * rv1.z + rv1.w * rv1.w;
            s0[k] = rv0;
            s1[k] = rv1;
        }
    }
    const float r2 = rsqrtf(block_sum_f(ss2) / (float)H + pre_eps);

    // Pass 3: compute pre-normed values (rounded to bf16 to match unfused bit-for-bit) + row amax
    float amax = 0.f;
#pragma unroll
    for (int k = 0; k < 2; k++) {
        const int g = warp + k * 16;
        if (g < ng) {
            const int idx8 = g * 32 + lane;
            uint4 nwu = nw[idx8];
            const bf162* nwp = reinterpret_cast<const bf162*>(&nwu);
            float2 w0 = __bfloat1622float2(nwp[0]);
            float2 w1 = __bfloat1622float2(nwp[1]);
            float2 w2 = __bfloat1622float2(nwp[2]);
            float2 w3 = __bfloat1622float2(nwp[3]);
            bf162 b0 = __floats2bfloat162_rn(s0[k].x * r2 * (1.f + w0.x), s0[k].y * r2 * (1.f + w0.y));
            bf162 b1 = __floats2bfloat162_rn(s0[k].z * r2 * (1.f + w1.x), s0[k].w * r2 * (1.f + w1.y));
            bf162 b2 = __floats2bfloat162_rn(s1[k].x * r2 * (1.f + w2.x), s1[k].y * r2 * (1.f + w2.y));
            bf162 b3 = __floats2bfloat162_rn(s1[k].z * r2 * (1.f + w3.x), s1[k].w * r2 * (1.f + w3.y));
            float2 f0 = __bfloat1622float2(b0);
            float2 f1 = __bfloat1622float2(b1);
            float2 f2 = __bfloat1622float2(b2);
            float2 f3 = __bfloat1622float2(b3);
            s0[k] = make_float4(f0.x, f0.y, f1.x, f1.y);
            s1[k] = make_float4(f2.x, f2.y, f3.x, f3.y);
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
        }
    }
    const float row_amax = block_max_f(amax);
    const float sc = __half2float(__float2half_rn(fmaxf(row_amax * (1.0f / 127.0f), 5.960464477539063e-8f)));
    if (threadIdx.x == 0) x_sc[mi] = sc;
    const float inv_sc = 1.0f / sc;

    // Pass 4: direct register -> W4A8 even/odd int8 + per-group int32 sum (zero w.xn HBM round-trip!)
    int8_t* xqr = xq + (size_t)mi * H;
    float* gsr = x_gsum + (size_t)mi * ng;
    const int blk32 = lane >> 2;
    const int sub4 = lane & 3;
#pragma unroll
    for (int k = 0; k < 2; k++) {
        const int g = warp + k * 16;
        if (g < ng) {
            int q0 = __float2int_rn(fminf(fmaxf(s0[k].x * inv_sc, -127.0f), 127.0f));
            int q1 = __float2int_rn(fminf(fmaxf(s0[k].y * inv_sc, -127.0f), 127.0f));
            int q2 = __float2int_rn(fminf(fmaxf(s0[k].z * inv_sc, -127.0f), 127.0f));
            int q3 = __float2int_rn(fminf(fmaxf(s0[k].w * inv_sc, -127.0f), 127.0f));
            int q4 = __float2int_rn(fminf(fmaxf(s1[k].x * inv_sc, -127.0f), 127.0f));
            int q5 = __float2int_rn(fminf(fmaxf(s1[k].y * inv_sc, -127.0f), 127.0f));
            int q6 = __float2int_rn(fminf(fmaxf(s1[k].z * inv_sc, -127.0f), 127.0f));
            int q7 = __float2int_rn(fminf(fmaxf(s1[k].w * inv_sc, -127.0f), 127.0f));
            int8_t qe[4] = {(int8_t)q0, (int8_t)q2, (int8_t)q4, (int8_t)q6};
            int8_t qo[4] = {(int8_t)q1, (int8_t)q3, (int8_t)q5, (int8_t)q7};
            const int base = g * 256 + blk32 * 32;
            *reinterpret_cast<uint32_t*>(xqr + base + sub4 * 4)      = *reinterpret_cast<uint32_t*>(qe);
            *reinterpret_cast<uint32_t*>(xqr + base + 16 + sub4 * 4) = *reinterpret_cast<uint32_t*>(qo);
            int32_t gsum = q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) gsum += __shfl_xor_sync(0xffffffffu, gsum, o);
            if (lane == 0) gsr[g] = (float)gsum;
        }
    }
}

inline void sandwich_add_norm_bf16_w4a8(const bf16* local_x, const bf16* peer_x, float* resid,
                                        const bf16* post_w, float post_eps,
                                        const bf16* next_w, float pre_eps,
                                        int8_t* xq, float* x_sc, float* x_gsum,
                                        int m, int H, cudaStream_t st,
                                        const uint32_t* local_flag = nullptr,
                                        uint32_t* peer_flag = nullptr,
                                        const DecodeArgs* d_args = nullptr) {
    k_sandwich_add_norm_bf16_w4a8<<<m, 512, 0, st>>>(
        local_x, peer_x, resid, post_w, post_eps, next_w, pre_eps,
        xq, x_sc, x_gsum, H, local_flag, peer_flag, d_args);
}

inline void sandwich_add_norm_bf16(const bf16* local_x, const bf16* peer_x, float* resid,
                                   const bf16* post_w, float post_eps,
                                   const bf16* next_w, float pre_eps, bf16* next_out,
                                   int m, int H, cudaStream_t st,
                                   const uint32_t* local_flag = nullptr,
                                   uint32_t* peer_flag = nullptr,
                                   const DecodeArgs* d_args = nullptr) {
    k_sandwich_add_norm_bf16<<<m, 512, 0, st>>>(local_x, peer_x, resid, post_w, post_eps,
                                                next_w, pre_eps, next_out, H,
                                                local_flag, peer_flag, d_args);
}

// ---------------------------------------------------------------------------
// 5. Fractional-Q4 g256 Decode GEMV (half2 meta, vectorized uint2 loads, fast LOP3 unpack)
//    m == 1: shape-dispatched for ~98% peak BW across all Glimmer shapes:
//      - K <= 2048 (o_proj): half-warp (16 threads/row, uint2 = 128B/group, zero syncthreads)
//      - N <= 8192 (qkvg, mlp_down): 4 warps/row, uint2 (eliminates tail waves!)
//      - N >  8192 (lm_head, mlp_gu): 2 warps/row, uint2 (~940 GB/s!)
//    m = 2..16: multi-row register-tiled GEMV (zero register spills)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float half_warp_sum(float v) {
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ void fq4_accum_u32_fast(uint32_t p, const bf162* xp, float& dq, float& sx) {
#pragma unroll
    for (int b = 0; b < 4; b++) {
        uint32_t s0 = (p >> (8 * b)) & 0xFu;
        uint32_t s1 = (p >> (8 * b + 4)) & 0xFu;
        float q0 = __uint_as_float(s0 | 0x4B000000u) - 8388608.f;
        float q1 = __uint_as_float(s1 | 0x4B000000u) - 8388608.f;
        float2 xf = __bfloat1622float2(xp[b]);
        dq = fmaf(q0, xf.x, fmaf(q1, xf.y, dq));
        sx += xf.x + xf.y;
    }
}

// m == 1: half-warp (16 threads/row, uint2 = 128B/group, 8 rows/block, zero syncthreads)
__global__ void __launch_bounds__(128) k_fq4_gemv1_hw_u2(
    const uint32_t* __restrict__ q, const __half2* __restrict__ meta, int N, int K,
    const bf16* __restrict__ x, float* __restrict__ y) {
    const int hw = threadIdx.x >> 4;
    const int lane16 = threadIdx.x & 15;
    const int row = blockIdx.x * 8 + hw;
    if (row >= N) return;

    const int ng = K >> 8;
    const uint32_t* qrow = q + (size_t)row * (K >> 3);
    const __half2* mrow = meta + (size_t)row * ng;

    float acc = 0.f;
    for (int g = 0; g < ng; g++) {
        uint2 p2;
        asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];"
                     : "=r"(p2.x), "=r"(p2.y) : "l"(qrow + g * 32 + lane16 * 2));
        const float2 so = __half22float2(__ldg(mrow + g));
        const int xbase = (g << 8) + (lane16 << 4);
        const uint4 xv0 = *reinterpret_cast<const uint4*>(x + xbase);
        const uint4 xv1 = *reinterpret_cast<const uint4*>(x + xbase + 8);
        float dq = 0.f, sx = 0.f;
        fq4_accum_u32_fast(p2.x, reinterpret_cast<const bf162*>(&xv0), dq, sx);
        fq4_accum_u32_fast(p2.y, reinterpret_cast<const bf162*>(&xv1), dq, sx);
        acc = fmaf(so.x, fmaf(so.y, sx, dq), acc);
    }
    float s = half_warp_sum(acc);
    if (lane16 == 0) y[row] = s;
}

// m == 1: WPR warps/row, B_ROWS rows/block, uint2 loads (2 groups per warp iteration)
template <int WPR, int B_ROWS>
__global__ void __launch_bounds__(WPR * B_ROWS * 32) k_fq4_gemv1_u2(
    const uint32_t* __restrict__ q, const __half2* __restrict__ meta, int N, int K,
    const bf16* __restrict__ x, float* __restrict__ y) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int local_r = warp / WPR;
    const int w_in_r = warp % WPR;
    const int row = blockIdx.x * B_ROWS + local_r;
    if (row >= N) return;

    const int ng = K >> 8;
    const uint32_t* qrow = q + (size_t)row * (K >> 3);
    const __half2* mrow = meta + (size_t)row * ng;

    float acc = 0.f;
    const int half_w = lane >> 4;
    const int lane16 = lane & 15;
    const int ng_even = ng & ~1;
    for (int g = w_in_r * 2; g < ng_even; g += WPR * 2) {
        const int gg = g + half_w;
        uint2 p2;
        asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];"
                     : "=r"(p2.x), "=r"(p2.y) : "l"(qrow + gg * 32 + lane16 * 2));
        const float2 so = __half22float2(__ldg(mrow + gg));
        const int xbase = (gg << 8) + (lane16 << 4);
        const uint4 xv0 = *reinterpret_cast<const uint4*>(x + xbase);
        const uint4 xv1 = *reinterpret_cast<const uint4*>(x + xbase + 8);
        float dq = 0.f, sx = 0.f;
        fq4_accum_u32_fast(p2.x, reinterpret_cast<const bf162*>(&xv0), dq, sx);
        fq4_accum_u32_fast(p2.y, reinterpret_cast<const bf162*>(&xv1), dq, sx);
        acc = fmaf(so.x, fmaf(so.y, sx, dq), acc);
    }
    if ((ng & 1) && w_in_r == 0) {
        const int g = ng - 1;
        uint32_t p;
        asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(p) : "l"(qrow + g * 32 + lane));
        const float2 so = __half22float2(__ldg(mrow + g));
        const uint4 xv = *reinterpret_cast<const uint4*>(x + (g << 8) + (lane << 3));
        float dq = 0.f, sx = 0.f;
        fq4_accum_u32_fast(p, reinterpret_cast<const bf162*>(&xv), dq, sx);
        acc = fmaf(so.x, fmaf(so.y, sx, dq), acc);
    }

    float s = warp_sum(acc);
    __shared__ float sh[B_ROWS][WPR];
    if (lane == 0) sh[local_r][w_in_r] = s;
    __syncthreads();
    if (w_in_r == 0 && lane < WPR) {
        float v = sh[local_r][lane];
#pragma unroll
        for (int o = (WPR >> 1); o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) y[row] = v;
    }
}

// Multi-row (m = 2..16) Fused FQ4-in-registers -> BF16 Tensor Core skinny GEMM
// 64 output rows/block (4 warps sharing sx[NT*8][264]) + optional Split-K (grid.y = sk)
// Achieves 10.6 ms total across all 52 target layers at m=16 (6.2x faster than dequant+cuBLAS!)
__device__ __forceinline__ void mma_m16n8k16_bf16(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t deq_byte_bf162(uint32_t byte, float s, float so) {
    float q0 = __uint_as_float((byte & 0xFu) | 0x4B000000u) - 8388608.f;
    float q1 = __uint_as_float(((byte >> 4) & 0xFu) | 0x4B000000u) - 8388608.f;
    bf162 r = __floats2bfloat162_rn(fmaf(q0, s, so), fmaf(q1, s, so));
    return *reinterpret_cast<const uint32_t*>(&r);
}

template <int NT, bool SPLIT_K>
__global__ void __launch_bounds__(128) k_fq4_mma_64r_sk(
    const uint32_t* __restrict__ q, const __half2* __restrict__ meta, int N, int K,
    const bf16* __restrict__ x, int ldx, float* __restrict__ y, int ldy, int m) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * 64 + warp * 16;
    if (blockIdx.x * 64 >= N) return;

    const int ng = K >> 8;
    const int sk = SPLIT_K ? gridDim.y : 1;
    const int sp = SPLIT_K ? blockIdx.y : 0;
    const int per = (ng + sk - 1) / sk;
    const int g0 = sp * per;
    const int g1 = min(ng, g0 + per);
    if (g0 >= g1) return;

    const int q_stride = K >> 3;

    __shared__ __align__(16) bf16 sx[NT * 8][264];
    __shared__ __align__(16) uint32_t sq[4][16][32];
    __shared__ float2 smeta[4][16];

    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; nt++)
        acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;

    const int g_lane = lane >> 2;
    const int tq = lane & 3;
    const int lr_base = lane >> 3;
    const int l8 = lane & 7;

    for (int grp = g0; grp < g1; grp++) {
        const int xcol0 = grp << 8;
#pragma unroll
        for (int idx = threadIdx.x; idx < NT * 8 * 32; idx += 128) {
            const int t = idx >> 5;
            const int c = (idx & 31) << 3;
            uint4 xv = (t < m) ? *reinterpret_cast<const uint4*>(x + (size_t)t * ldx + xcol0 + c) : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sx[t][c]) = xv;
        }
#pragma unroll
        for (int step = 0; step < 4; step++) {
            const int lr = step * 4 + lr_base;
            const int gr = row0 + lr;
            uint4 p4 = make_uint4(0, 0, 0, 0);
            if (gr < N) {
                asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
                             : "=r"(p4.x), "=r"(p4.y), "=r"(p4.z), "=r"(p4.w)
                             : "l"(q + (size_t)gr * q_stride + grp * 32 + l8 * 4));
            }
            *reinterpret_cast<uint4*>(&sq[warp][lr][l8 * 4]) = p4;
        }
        if (lane < 16) {
            const int gr = row0 + lane;
            float2 so = (gr < N) ? __half22float2(__ldg(meta + (size_t)gr * ng + grp)) : make_float2(0.f, 0.f);
            smeta[warp][lane] = make_float2(so.x, so.x * so.y);
        }
        __syncthreads();

        const float2 sz0 = smeta[warp][g_lane];
        const float2 sz1 = smeta[warp][g_lane + 8];
        const int sh = tq * 8;
#pragma unroll
        for (int kk = 0; kk < 16; kk++) {
            const uint32_t w0_lo = sq[warp][g_lane][kk * 2];
            const uint32_t w0_hi = sq[warp][g_lane][kk * 2 + 1];
            const uint32_t w1_lo = sq[warp][g_lane + 8][kk * 2];
            const uint32_t w1_hi = sq[warp][g_lane + 8][kk * 2 + 1];

            uint32_t a[4];
            a[0] = deq_byte_bf162(w0_lo >> sh, sz0.x, sz0.y);
            a[1] = deq_byte_bf162(w1_lo >> sh, sz1.x, sz1.y);
            a[2] = deq_byte_bf162(w0_hi >> sh, sz0.x, sz0.y);
            a[3] = deq_byte_bf162(w1_hi >> sh, sz1.x, sz1.y);

            const int col = kk * 16 + tq * 2;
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
        const int r0 = row0 + g_lane;
        const int r1 = row0 + g_lane + 8;
        const int t0 = nt * 8 + tq * 2;
        const int t1 = t0 + 1;
        if constexpr (!SPLIT_K) {
            if (r0 < N) {
                if (t0 < m) y[(size_t)t0 * ldy + r0] = acc[nt][0];
                if (t1 < m) y[(size_t)t1 * ldy + r0] = acc[nt][1];
            }
            if (r1 < N) {
                if (t0 < m) y[(size_t)t0 * ldy + r1] = acc[nt][2];
                if (t1 < m) y[(size_t)t1 * ldy + r1] = acc[nt][3];
            }
        } else {
            if (r0 < N) {
                if (t0 < m) atomicAdd(&y[(size_t)t0 * ldy + r0], acc[nt][0]);
                if (t1 < m) atomicAdd(&y[(size_t)t1 * ldy + r0], acc[nt][1]);
            }
            if (r1 < N) {
                if (t0 < m) atomicAdd(&y[(size_t)t0 * ldy + r1], acc[nt][2]);
                if (t1 < m) atomicAdd(&y[(size_t)t1 * ldy + r1], acc[nt][3]);
            }
        }
    }
}

inline void fq4_gemv(const FQ4& w, const bf16* x, int ldx, float* y, int ldy, int m, cudaStream_t st) {
    if (m == 1) {
        if (w.k <= 2048) {
            k_fq4_gemv1_hw_u2<<<(w.n + 7) / 8, 128, 0, st>>>(w.q, w.meta, w.n, w.k, x, y);
        } else if (w.n <= 8192) {
            k_fq4_gemv1_u2<4, 1><<<w.n, 128, 0, st>>>(w.q, w.meta, w.n, w.k, x, y);
        } else {
            k_fq4_gemv1_u2<2, 2><<<(w.n + 1) / 2, 128, 0, st>>>(w.q, w.meta, w.n, w.k, x, y);
        }
        return;
    }
    // m = 2..32: use fused BF16 Tensor Core MMA skinny GEMM
    const int bx = (w.n + 63) / 64;
    const int ng = w.k >> 8;
    const int sk = (bx <= 256 && ng >= 8) ? 4 : 1;
    if (sk > 1) {
        CUDA_CHECK(cudaMemsetAsync(y, 0, (size_t)m * ldy * sizeof(float), st));
        if (m <= 8)       k_fq4_mma_64r_sk<1, true><<<dim3(bx, sk), 128, 0, st>>>(w.q, w.meta, w.n, w.k, x, ldx, y, ldy, m);
        else if (m <= 16) k_fq4_mma_64r_sk<2, true><<<dim3(bx, sk), 128, 0, st>>>(w.q, w.meta, w.n, w.k, x, ldx, y, ldy, m);
        else if (m <= 24) k_fq4_mma_64r_sk<3, true><<<dim3(bx, sk), 128, 0, st>>>(w.q, w.meta, w.n, w.k, x, ldx, y, ldy, m);
        else              k_fq4_mma_64r_sk<4, true><<<dim3(bx, sk), 128, 0, st>>>(w.q, w.meta, w.n, w.k, x, ldx, y, ldy, m);
    } else {
        if (m <= 8)       k_fq4_mma_64r_sk<1, false><<<bx, 128, 0, st>>>(w.q, w.meta, w.n, w.k, x, ldx, y, ldy, m);
        else if (m <= 16) k_fq4_mma_64r_sk<2, false><<<bx, 128, 0, st>>>(w.q, w.meta, w.n, w.k, x, ldx, y, ldy, m);
        else if (m <= 24) k_fq4_mma_64r_sk<3, false><<<bx, 128, 0, st>>>(w.q, w.meta, w.n, w.k, x, ldx, y, ldy, m);
        else              k_fq4_mma_64r_sk<4, false><<<bx, 128, 0, st>>>(w.q, w.meta, w.n, w.k, x, ldx, y, ldy, m);
    }
}

// m == 1: Fused Gate+Up SwiGLU FQ4 GEMV with 2 warps/row + uint2 + half2 meta (~940 GB/s!)
template <int WPR, int B_ROWS>
__global__ void __launch_bounds__(WPR * B_ROWS * 32) k_fq4_gemv1_glu_u2(
    const uint32_t* __restrict__ qg, const __half2* __restrict__ mg,
    const uint32_t* __restrict__ qu, const __half2* __restrict__ mu,
    int N, int K, const bf16* __restrict__ x, bf16* __restrict__ out) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int local_r = warp / WPR;
    const int w_in_r = warp % WPR;
    const int row = blockIdx.x * B_ROWS + local_r;
    if (row >= N) return;

    const int ng = K >> 8;
    const uint32_t* qgr = qg + (size_t)row * (K >> 3);
    const __half2* mgr = mg + (size_t)row * ng;
    const uint32_t* qur = qu + (size_t)row * (K >> 3);
    const __half2* mur = mu + (size_t)row * ng;

    float ag = 0.f, au = 0.f;
    const int half_w = lane >> 4;
    const int lane16 = lane & 15;
    const int ng_even = ng & ~1;
    for (int g = w_in_r * 2; g < ng_even; g += WPR * 2) {
        const int gg = g + half_w;
        uint2 pg2, pu2;
        asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];"
                     : "=r"(pg2.x), "=r"(pg2.y) : "l"(qgr + gg * 32 + lane16 * 2));
        asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];"
                     : "=r"(pu2.x), "=r"(pu2.y) : "l"(qur + gg * 32 + lane16 * 2));
        const float2 sog = __half22float2(__ldg(mgr + gg));
        const float2 sou = __half22float2(__ldg(mur + gg));

        const int xbase = (gg << 8) + (lane16 << 4);
        const uint4 xv0 = *reinterpret_cast<const uint4*>(x + xbase);
        const uint4 xv1 = *reinterpret_cast<const uint4*>(x + xbase + 8);
        const bf162* xp0 = reinterpret_cast<const bf162*>(&xv0);
        const bf162* xp1 = reinterpret_cast<const bf162*>(&xv1);

        float dqg = 0.f, dqu = 0.f, sx = 0.f;
#pragma unroll
        for (int b = 0; b < 4; b++) {
            float2 xf = __bfloat1622float2(xp0[b]);
            float g0 = __uint_as_float(((pg2.x >> (8 * b)) & 0xFu) | 0x4B000000u) - 8388608.f;
            float g1 = __uint_as_float(((pg2.x >> (8 * b + 4)) & 0xFu) | 0x4B000000u) - 8388608.f;
            float u0 = __uint_as_float(((pu2.x >> (8 * b)) & 0xFu) | 0x4B000000u) - 8388608.f;
            float u1 = __uint_as_float(((pu2.x >> (8 * b + 4)) & 0xFu) | 0x4B000000u) - 8388608.f;
            dqg = fmaf(g0, xf.x, fmaf(g1, xf.y, dqg));
            dqu = fmaf(u0, xf.x, fmaf(u1, xf.y, dqu));
            sx += xf.x + xf.y;
        }
#pragma unroll
        for (int b = 0; b < 4; b++) {
            float2 xf = __bfloat1622float2(xp1[b]);
            float g0 = __uint_as_float(((pg2.y >> (8 * b)) & 0xFu) | 0x4B000000u) - 8388608.f;
            float g1 = __uint_as_float(((pg2.y >> (8 * b + 4)) & 0xFu) | 0x4B000000u) - 8388608.f;
            float u0 = __uint_as_float(((pu2.y >> (8 * b)) & 0xFu) | 0x4B000000u) - 8388608.f;
            float u1 = __uint_as_float(((pu2.y >> (8 * b + 4)) & 0xFu) | 0x4B000000u) - 8388608.f;
            dqg = fmaf(g0, xf.x, fmaf(g1, xf.y, dqg));
            dqu = fmaf(u0, xf.x, fmaf(u1, xf.y, dqu));
            sx += xf.x + xf.y;
        }
        ag = fmaf(sog.x, fmaf(sog.y, sx, dqg), ag);
        au = fmaf(sou.x, fmaf(sou.y, sx, dqu), au);
    }
    if ((ng & 1) && w_in_r == 0) {
        const int g = ng - 1;
        uint32_t pg, pu;
        asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(pg) : "l"(qgr + g * 32 + lane));
        asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(pu) : "l"(qur + g * 32 + lane));
        const float2 sog = __half22float2(__ldg(mgr + g));
        const float2 sou = __half22float2(__ldg(mur + g));
        const uint4 xv = *reinterpret_cast<const uint4*>(x + (g << 8) + (lane << 3));
        const bf162* xp = reinterpret_cast<const bf162*>(&xv);
        float dqg = 0.f, dqu = 0.f, sx = 0.f;
#pragma unroll
        for (int b = 0; b < 4; b++) {
            float2 xf = __bfloat1622float2(xp[b]);
            float g0 = __uint_as_float(((pg >> (8 * b)) & 0xFu) | 0x4B000000u) - 8388608.f;
            float g1 = __uint_as_float(((pg >> (8 * b + 4)) & 0xFu) | 0x4B000000u) - 8388608.f;
            float u0 = __uint_as_float(((pu >> (8 * b)) & 0xFu) | 0x4B000000u) - 8388608.f;
            float u1 = __uint_as_float(((pu >> (8 * b + 4)) & 0xFu) | 0x4B000000u) - 8388608.f;
            dqg = fmaf(g0, xf.x, fmaf(g1, xf.y, dqg));
            dqu = fmaf(u0, xf.x, fmaf(u1, xf.y, dqu));
            sx += xf.x + xf.y;
        }
        ag = fmaf(sog.x, fmaf(sog.y, sx, dqg), ag);
        au = fmaf(sou.x, fmaf(sou.y, sx, dqu), au);
    }

    float sg = warp_sum(ag);
    float su = warp_sum(au);
    __shared__ float shg[B_ROWS][WPR], shu[B_ROWS][WPR];
    if (lane == 0) { shg[local_r][w_in_r] = sg; shu[local_r][w_in_r] = su; }
    __syncthreads();
    if (w_in_r == 0 && lane < WPR) {
        float vg = shg[local_r][lane], vu = shu[local_r][lane];
#pragma unroll
        for (int o = (WPR >> 1); o > 0; o >>= 1) {
            vg += __shfl_xor_sync(0xffffffffu, vg, o);
            vu += __shfl_xor_sync(0xffffffffu, vu, o);
        }
        if (lane == 0) out[row] = __float2bfloat16(silu_f(vg) * vu);
    }
}

// Multi-row (m = 2..16) Fused Gate+Up SwiGLU FQ4 MMA skinny GEMM:
// 32 output rows/block (4 warps: warp 0/2 = gate, warp 1/3 = up), ZERO memset, ZERO atomicAdd,
// reads X ONCE for both gate & up, fuses silu(g)*u -> bf16 directly!
template <int NT>
__global__ void __launch_bounds__(128) k_fq4_mma_glu_32r(
    const uint32_t* __restrict__ qg, const __half2* __restrict__ mg,
    const uint32_t* __restrict__ qu, const __half2* __restrict__ mu,
    int N, int K, const bf16* __restrict__ x, int ldx, bf16* __restrict__ out, int ldo, int m) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int half_blk = warp >> 1;
    const int is_up = warp & 1;
    const int row0 = blockIdx.x * 32 + half_blk * 16;
    if (blockIdx.x * 32 >= N) return;

    const int ng = K >> 8;
    const int q_stride = K >> 3;
    const uint32_t* qptr = is_up ? qu : qg;
    const __half2* mptr = is_up ? mu : mg;

    __shared__ __align__(16) bf16 sx[NT * 8][264];
    __shared__ __align__(16) uint32_t sq[4][16][32];
    __shared__ float2 smeta[4][16];

    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; nt++)
        acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;

    const int g_lane = lane >> 2;
    const int tq = lane & 3;
    const int lr_base = lane >> 3;
    const int l8 = lane & 7;

    for (int grp = 0; grp < ng; grp++) {
        const int xcol0 = grp << 8;
#pragma unroll
        for (int idx = threadIdx.x; idx < NT * 8 * 32; idx += 128) {
            const int t = idx >> 5;
            const int c = (idx & 31) << 3;
            uint4 xv = (t < m) ? *reinterpret_cast<const uint4*>(x + (size_t)t * ldx + xcol0 + c) : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sx[t][c]) = xv;
        }
#pragma unroll
        for (int step = 0; step < 4; step++) {
            const int lr = step * 4 + lr_base;
            const int gr = row0 + lr;
            uint4 p4 = make_uint4(0, 0, 0, 0);
            if (gr < N) {
                asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
                             : "=r"(p4.x), "=r"(p4.y), "=r"(p4.z), "=r"(p4.w)
                             : "l"(qptr + (size_t)gr * q_stride + grp * 32 + l8 * 4));
            }
            *reinterpret_cast<uint4*>(&sq[warp][lr][l8 * 4]) = p4;
        }
        if (lane < 16) {
            const int gr = row0 + lane;
            float2 so = (gr < N) ? __half22float2(__ldg(mptr + (size_t)gr * ng + grp)) : make_float2(0.f, 0.f);
            smeta[warp][lane] = make_float2(so.x, so.x * so.y);
        }
        __syncthreads();

        const float2 sz0 = smeta[warp][g_lane];
        const float2 sz1 = smeta[warp][g_lane + 8];
        const int sh = tq * 8;
#pragma unroll
        for (int kk = 0; kk < 16; kk++) {
            const uint32_t w0_lo = sq[warp][g_lane][kk * 2];
            const uint32_t w0_hi = sq[warp][g_lane][kk * 2 + 1];
            const uint32_t w1_lo = sq[warp][g_lane + 8][kk * 2];
            const uint32_t w1_hi = sq[warp][g_lane + 8][kk * 2 + 1];

            uint32_t a[4];
            a[0] = deq_byte_bf162(w0_lo >> sh, sz0.x, sz0.y);
            a[1] = deq_byte_bf162(w1_lo >> sh, sz1.x, sz1.y);
            a[2] = deq_byte_bf162(w0_hi >> sh, sz0.x, sz0.y);
            a[3] = deq_byte_bf162(w1_hi >> sh, sz1.x, sz1.y);

            const int col = kk * 16 + tq * 2;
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

    // Fuse silu(gate) * up via sq smem buffer (2 KB of the 8 KB sq buffer)
    float* s_up = reinterpret_cast<float*>(&sq[0][0][0]);
    if (is_up) {
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            const int t0 = nt * 8 + tq * 2;
            const int base0 = (half_blk * 16 + g_lane) * (NT * 8) + t0;
            const int base1 = (half_blk * 16 + g_lane + 8) * (NT * 8) + t0;
            s_up[base0]     = acc[nt][0];
            s_up[base0 + 1] = acc[nt][1];
            s_up[base1]     = acc[nt][2];
            s_up[base1 + 1] = acc[nt][3];
        }
    }
    __syncthreads();
    if (!is_up) {
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            const int r0 = row0 + g_lane;
            const int r1 = row0 + g_lane + 8;
            const int t0 = nt * 8 + tq * 2;
            const int t1 = t0 + 1;
            const int base0 = (half_blk * 16 + g_lane) * (NT * 8) + t0;
            const int base1 = (half_blk * 16 + g_lane + 8) * (NT * 8) + t0;
            if (r0 < N) {
                if (t0 < m) out[(size_t)t0 * ldo + r0] = __float2bfloat16(silu_f(acc[nt][0]) * s_up[base0]);
                if (t1 < m) out[(size_t)t1 * ldo + r0] = __float2bfloat16(silu_f(acc[nt][1]) * s_up[base0 + 1]);
            }
            if (r1 < N) {
                if (t0 < m) out[(size_t)t0 * ldo + r1] = __float2bfloat16(silu_f(acc[nt][2]) * s_up[base1]);
                if (t1 < m) out[(size_t)t1 * ldo + r1] = __float2bfloat16(silu_f(acc[nt][3]) * s_up[base1 + 1]);
            }
        }
    }
}

inline void fq4_gemv_glu(const FQ4& wg, const FQ4& wu, const bf16* x, int ldx,
                         bf16* out, int ldo, int m, cudaStream_t st) {
    if (m == 1) {
        k_fq4_gemv1_glu_u2<2, 2><<<(wg.n + 1) / 2, 128, 0, st>>>(
            wg.q, wg.meta, wu.q, wu.meta, wg.n, wg.k, x, out);
        return;
    }
    const int blocks = (wg.n + 31) / 32;
    if (m <= 8)       k_fq4_mma_glu_32r<1><<<blocks, 128, 0, st>>>(wg.q, wg.meta, wu.q, wu.meta, wg.n, wg.k, x, ldx, out, ldo, m);
    else if (m <= 16) k_fq4_mma_glu_32r<2><<<blocks, 128, 0, st>>>(wg.q, wg.meta, wu.q, wu.meta, wg.n, wg.k, x, ldx, out, ldo, m);
    else if (m <= 24) k_fq4_mma_glu_32r<3><<<blocks, 128, 0, st>>>(wg.q, wg.meta, wu.q, wu.meta, wg.n, wg.k, x, ldx, out, ldo, m);
    else              k_fq4_mma_glu_32r<4><<<blocks, 128, 0, st>>>(wg.q, wg.meta, wu.q, wu.meta, wg.n, wg.k, x, ldx, out, ldo, m);
}

// ---------------------------------------------------------------------------
// 6. On-the-fly FQ4 -> BF16 dequantization for cuBLAS prefill GEMM
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_fq4_dequant_bf16(
    const uint32_t* __restrict__ q, const __half2* __restrict__ meta,
    bf16* __restrict__ out, int N, int K) {
    const int ng = K >> 8;
    const size_t total_groups = (size_t)N * ng;
    const int warp_global = ((blockIdx.x * blockDim.x) + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if ((size_t)warp_global >= total_groups) return;

    const float2 so = __half22float2(meta[warp_global]);
    const uint32_t p = q[(size_t)warp_global * 32 + lane];
    bf162 res[4];
#pragma unroll
    for (int b = 0; b < 4; b++) {
        uint32_t byte = (p >> (8 * b)) & 0xFFu;
        float v0 = ((float)(byte & 0xFu) + so.y) * so.x;
        float v1 = ((float)(byte >> 4) + so.y) * so.x;
        res[b] = __floats2bfloat162_rn(v0, v1);
    }
    uint4* dst = reinterpret_cast<uint4*>(out + ((size_t)warp_global << 8) + (lane << 3));
    *dst = *reinterpret_cast<const uint4*>(res);
}

inline void fq4_dequant_bf16(const FQ4& w, bf16* out, cudaStream_t st) {
    const size_t total_groups = (size_t)w.n * (w.k >> 8);
    const int warps_per_block = 8;
    const int blocks = (int)((total_groups + warps_per_block - 1) / warps_per_block);
    k_fq4_dequant_bf16<<<blocks, warps_per_block * 32, 0, st>>>(w.q, w.meta, out, w.n, w.k);
}

__global__ void k_silu_mul_bf16(const float* __restrict__ g, const float* __restrict__ u,
                                bf16* __restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16(silu_f(g[i]) * u[i]);
}

__global__ void k_silu_mul_bf16_in(const bf16* __restrict__ g, const bf16* __restrict__ u,
                                   bf16* __restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float gv = __bfloat162float(g[i]);
        float uv = __bfloat162float(u[i]);
        out[i] = __float2bfloat16(silu_f(gv) * uv);
    }
}

inline void silu_mul_bf16_in(const bf16* g, const bf16* u, bf16* out, size_t n, cudaStream_t st) {
    int blocks = (int)((n + 255) / 256);
    k_silu_mul_bf16_in<<<blocks, 256, 0, st>>>(g, u, out, n);
}

// ---------------------------------------------------------------------------
// 7. Attention Prep (head_dim = 128):
//    proj layout per row (stride qkvg_ld = 2*nq_l*128 + 2*nkv_l*128):
//      [0 .. nq_l*128)                       : Q
//      [nq_l*128 .. 2*nq_l*128)              : Gate (left in proj for combine!)
//      [2*nq_l*128 .. 2*nq_l*128 + nkv_l*128): K
//      [2*nq_l*128 + nkv_l*128 .. end)       : V
//    Applies weightless FP32 QK-RMSNorm (+ qk_scale_factor on Q), NEOX RoPE if is_swa,
//    writes Q -> q_buf [m][nq_l][128], K/V -> k_cache/v_cache [slot][nkv_l][128] (bf16).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) k_attn_prep_d128(
    const float* __restrict__ proj, int qkvg_ld,
    int nq_l, int nkv_l, int pos0, const int* __restrict__ d_pos, int m,
    bool is_swa, int swa_win, int kv_cap,
    float rms_eps, float qk_scale,
    const double* __restrict__ inv_freq,  // [64] (null if !is_swa)
    bf16* __restrict__ q_buf,
    bf16* __restrict__ k_cache,
    bf16* __restrict__ v_cache,
    const int* __restrict__ page_table,
    size_t swa_row_off) {
    const int mi = blockIdx.x;
    const int h_idx = blockIdx.y;  // 0..nq_l-1 = Q, nq_l..nq_l+nkv_l-1 = K (+ copies V)
    const int d = threadIdx.x;     // 0..127
    const int pos = (d_pos ? *d_pos : pos0) + mi;
    const float* row = proj + (size_t)mi * qkvg_ld;

    __shared__ float sh[128];

    if (h_idx < nq_l) {
        float val = row[h_idx * 128 + d];
        float r = rsqrtf(block_sum_f(val * val) / 128.f + rms_eps);
        val = val * r * qk_scale;
        if (is_swa) {
            sh[d] = val;
            __syncthreads();
            const int pair = (d < 64) ? d : (d - 64);
            double ang = (double)pos * inv_freq[pair];
            float s, c;
            sincosf((float)ang, &s, &c);
            val = (d < 64) ? (sh[pair] * c - sh[pair + 64] * s)
                           : (sh[pair + 64] * c + sh[pair] * s);
        }
        q_buf[((size_t)mi * nq_l + h_idx) * 128 + d] = __float2bfloat16(val);
    } else {
        const int kh = h_idx - nq_l;
        const int k_off = (2 * nq_l + kh) * 128;
        const int v_off = (2 * nq_l + nkv_l + kh) * 128;
        float val = row[k_off + d];
        float r = rsqrtf(block_sum_f(val * val) / 128.f + rms_eps);
        val = val * r;
        if (is_swa) {
            sh[d] = val;
            __syncthreads();
            const int pair = (d < 64) ? d : (d - 64);
            double ang = (double)pos * inv_freq[pair];
            float s, c;
            sincosf((float)ang, &s, &c);
            val = (d < 64) ? (sh[pair] * c - sh[pair + 64] * s)
                           : (sh[pair + 64] * c + sh[pair] * s);
        }
        const size_t slot_row = is_swa
            ? (swa_row_off + (size_t)(pos % kv_cap))
            : (page_table ? ((size_t)page_table[pos >> kKvPageShift] * kKvPageSize + (pos & kKvPageMask)) : (size_t)pos);
        const size_t dst_idx = (slot_row * nkv_l + kh) * 128 + d;
        k_cache[dst_idx] = __float2bfloat16(val);
        v_cache[dst_idx] = __float2bfloat16(row[v_off + d]);
    }
}

inline void attn_prep_d128(const float* proj, int qkvg_ld, int nq_l, int nkv_l,
                           int pos0, int m, bool is_swa, int swa_win, int kv_cap,
                           float rms_eps, float qk_scale, const double* inv_freq,
                           bf16* q_buf, bf16* k_cache, bf16* v_cache, cudaStream_t st,
                           const int* d_pos = nullptr, const int* page_table = nullptr,
                           size_t swa_row_off = 0) {
    dim3 grid(m, nq_l + nkv_l);
    k_attn_prep_d128<<<grid, 128, 0, st>>>(proj, qkvg_ld, nq_l, nkv_l, pos0, d_pos, m,
                                           is_swa, swa_win, kv_cap, rms_eps, qk_scale,
                                           inv_freq, q_buf, k_cache, v_cache, page_table, swa_row_off);
}

// ---------------------------------------------------------------------------
// 8. Decode Attention (head_dim = 128, BF16 KV, Split-K Flash-Decoding)
//    Fuses sigmoid(gate) into the split combine kernel!
//    Supports device-side pos (*d_pos) + dynamic active_splits for static CUDA graphs.
// ---------------------------------------------------------------------------
constexpr int kDecAttnMaxSplits = 32;

__global__ void __launch_bounds__(128) k_attn_dec_d128(
    const bf16* __restrict__ q_buf,
    const bf16* __restrict__ k_cache,
    const bf16* __restrict__ v_cache,
    int nq_l, int nkv_l, int pos0, const int* __restrict__ d_pos, int m,
    bool is_swa, int swa_win, int kv_cap, int n_splits,
    float* __restrict__ part_o,   // [m][nq_l][n_splits][128]
    float* __restrict__ part_ml,  // [m][nq_l][n_splits][2]
    const int* __restrict__ page_table,
    size_t swa_row_off)
{
    const int qh = blockIdx.x;
    const int mi = blockIdx.y;
    const int sp = blockIdx.z;
    const int warp = threadIdx.x >> 5;  // 0..3
    const int lane = threadIdx.x & 31;  // 0..31 -> 4 dims each = 128 dims

    const int qpos = (d_pos ? *d_pos : pos0) + mi;
    const int k_hi = qpos + 1;
    const int k_lo = is_swa ? max(0, k_hi - swa_win) : 0;
    const int total_k = k_hi - k_lo;
    const int active_splits = min(n_splits, max(1, (total_k + 63) >> 6));

    const size_t ml_idx = (((size_t)mi * nq_l + qh) * n_splits + sp) * 2;
    if (sp >= active_splits) {
        return;
    }

    const int per = (total_k + active_splits - 1) / active_splits;
    const int sb = k_lo + sp * per;
    const int se = min(k_hi, sb + per);
    float* po = part_o + (((size_t)mi * nq_l + qh) * n_splits + sp) * 128;

    if (sb >= se) {
        if (threadIdx.x == 0) {
            part_ml[ml_idx] = -FLT_MAX;
            part_ml[ml_idx + 1] = 0.f;
        }
        return;
    }

    const int kh = qh / (nq_l / nkv_l);
    // Load Q[mi, qh, lane*4 .. +3]
    const uint2 qraw = *reinterpret_cast<const uint2*>(q_buf + ((size_t)mi * nq_l + qh) * 128 + lane * 4);
    const bf162* qp = reinterpret_cast<const bf162*>(&qraw);
    float2 q01 = __bfloat1622float2(qp[0]);
    float2 q23 = __bfloat1622float2(qp[1]);

    constexpr float kScale = 0.08838834764831845f;  // 1 / sqrt(128)
    float mx = -FLT_MAX, l = 0.f;
    float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;

    for (int k = sb + warp; k < se; k += 4) {
        const size_t slot_row = is_swa
            ? (swa_row_off + (size_t)(k % kv_cap))
            : (page_table ? ((size_t)page_table[k >> kKvPageShift] * kKvPageSize + (k & kKvPageMask)) : (size_t)k);
        const size_t base = (slot_row * nkv_l + kh) * 128 + lane * 4;
        const uint2 kraw = *reinterpret_cast<const uint2*>(k_cache + base);
        const uint2 vraw = *reinterpret_cast<const uint2*>(v_cache + base);
        const bf162* kp = reinterpret_cast<const bf162*>(&kraw);
        const bf162* vp = reinterpret_cast<const bf162*>(&vraw);
        float2 k01 = __bfloat1622float2(kp[0]);
        float2 k23 = __bfloat1622float2(kp[1]);
        float dot = q01.x * k01.x + q01.y * k01.y + q23.x * k23.x + q23.y * k23.y;
        dot = warp_sum(dot) * kScale;

        float mn = fmaxf(mx, dot);
        float fa = (mx == -FLT_MAX) ? 0.f : __expf(mx - mn);
        float fp = __expf(dot - mn);
        l = l * fa + fp;

        float2 v01 = __bfloat1622float2(vp[0]);
        float2 v23 = __bfloat1622float2(vp[1]);
        o0 = o0 * fa + fp * v01.x;
        o1 = o1 * fa + fp * v01.y;
        o2 = o2 * fa + fp * v23.x;
        o3 = o3 * fa + fp * v23.y;
        mx = mn;
    }

    // Merge 4 warps in shared memory
    __shared__ float sm[4], sl[4], so[4][128];
    if (lane == 0) {
        sm[warp] = mx;
        sl[warp] = l;
    }
    so[warp][lane * 4 + 0] = o0;
    so[warp][lane * 4 + 1] = o1;
    so[warp][lane * 4 + 2] = o2;
    so[warp][lane * 4 + 3] = o3;
    __syncthreads();

    // Thread d (0..127) combines across the 4 warps
    const int d = threadIdx.x;
    float M = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    float L = 0.f, acc = 0.f;
#pragma unroll
    for (int w = 0; w < 4; w++) {
        if (sl[w] > 0.f) {
            float f = __expf(sm[w] - M);
            L += sl[w] * f;
            acc += so[w][d] * f;
        }
    }
    po[d] = acc;
    if (d == 0) {
        part_ml[ml_idx] = M;
        part_ml[ml_idx + 1] = L;
    }
}

// Multi-row (m = 2..16) KV-Sharing Split-K Verify Attention:
// Grid (nq_l, n_splits) = 512 blocks regardless of m! Stages 32 K/V rows in smem ONCE for all m tokens
// (16x fewer blocks & 16x less KV bandwidth than per-token k_attn_dec_d128!).
template <int MT_WARP>  // 1 for m<=8, 2 for m<=16
__global__ void __launch_bounds__(256) k_attn_verify_d128(
    const bf16* __restrict__ q_buf,
    const bf16* __restrict__ k_cache,
    const bf16* __restrict__ v_cache,
    int nq_l, int nkv_l, int pos0, const int* __restrict__ d_pos, int m,
    bool is_swa, int swa_win, int kv_cap, int n_splits,
    float* __restrict__ part_o,   // [m][nq_l][n_splits][128]
    float* __restrict__ part_ml,  // [m][nq_l][n_splits][2]
    const int* __restrict__ page_table,
    size_t swa_row_off)
{
    const int qh = blockIdx.x;
    const int sp = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;  // 0..7
    const int lane = tid & 31;  // 0..31 -> 4 dims each

    const int p0 = d_pos ? *d_pos : pos0;
    const int k_hi_all = p0 + m;
    const int k_lo_all = is_swa ? max(0, p0 + 1 - swa_win) : 0;
    const int total_k = k_hi_all - k_lo_all;
    const int active_splits = min(n_splits, max(1, (total_k + 63) >> 6));
    if (sp >= active_splits) return;

    const int per = (total_k + active_splits - 1) / active_splits;
    const int sb = k_lo_all + sp * per;
    const int se = min(k_hi_all, sb + per);
    const int kh = qh / (nq_l / nkv_l);

    __shared__ __align__(16) bf16 sk[32][128];
    __shared__ __align__(16) bf16 sv[32][128];

    float2 q01[MT_WARP], q23[MT_WARP];
    float mx[MT_WARP], ls[MT_WARP];
    float o0[MT_WARP], o1[MT_WARP], o2[MT_WARP], o3[MT_WARP];
    int qpos_a[MT_WARP], my_lo_a[MT_WARP];
    bool act[MT_WARP];

#pragma unroll
    for (int u = 0; u < MT_WARP; u++) {
        const int mi = warp + u * 8;
        act[u] = (mi < m);
        mx[u] = -FLT_MAX; ls[u] = 0.f;
        o0[u] = o1[u] = o2[u] = o3[u] = 0.f;
        qpos_a[u] = p0 + mi;
        my_lo_a[u] = is_swa ? max(0, qpos_a[u] + 1 - swa_win) : 0;
        if (act[u]) {
            const uint2 qraw = *reinterpret_cast<const uint2*>(q_buf + ((size_t)mi * nq_l + qh) * 128 + lane * 4);
            const bf162* qp = reinterpret_cast<const bf162*>(&qraw);
            q01[u] = __bfloat1622float2(qp[0]);
            q23[u] = __bfloat1622float2(qp[1]);
        } else {
            q01[u] = q23[u] = make_float2(0.f, 0.f);
        }
    }

    constexpr float kScale = 0.08838834764831845f;
    for (int k0 = sb; k0 < se; k0 += 32) {
        const int tend = min(32, se - k0);
        // 256 threads load 32 rows x 16 uint4s = 512 uint4s (2 iterations/thread)
        for (int idx = tid; idx < tend * 16; idx += 256) {
            const int r = idx >> 4;
            const int c = (idx & 15) << 3;
            const int k = k0 + r;
            const size_t slot_row = is_swa
                ? (swa_row_off + (size_t)(k % kv_cap))
                : (page_table ? ((size_t)page_table[k >> kKvPageShift] * kKvPageSize + (k & kKvPageMask)) : (size_t)k);
            const size_t base = (slot_row * nkv_l + kh) * 128 + c;
            *reinterpret_cast<uint4*>(&sk[r][c]) = *reinterpret_cast<const uint4*>(k_cache + base);
            *reinterpret_cast<uint4*>(&sv[r][c]) = *reinterpret_cast<const uint4*>(v_cache + base);
        }
        __syncthreads();

        for (int r = 0; r < tend; r++) {
            const int k = k0 + r;
            const uint2 kraw = *reinterpret_cast<const uint2*>(&sk[r][lane * 4]);
            const bf162* kp = reinterpret_cast<const bf162*>(&kraw);
            const float2 k01 = __bfloat1622float2(kp[0]);
            const float2 k23 = __bfloat1622float2(kp[1]);
            const uint2 vraw = *reinterpret_cast<const uint2*>(&sv[r][lane * 4]);
            const bf162* vp = reinterpret_cast<const bf162*>(&vraw);
            const float2 v01 = __bfloat1622float2(vp[0]);
            const float2 v23 = __bfloat1622float2(vp[1]);

#pragma unroll
            for (int u = 0; u < MT_WARP; u++) {
                if (act[u] && k >= my_lo_a[u] && k <= qpos_a[u]) {
                    float dot = q01[u].x * k01.x + q01[u].y * k01.y + q23[u].x * k23.x + q23[u].y * k23.y;
                    dot = warp_sum(dot) * kScale;
                    float mn = fmaxf(mx[u], dot);
                    float fa = (mx[u] == -FLT_MAX) ? 0.f : __expf(mx[u] - mn);
                    float fp = __expf(dot - mn);
                    ls[u] = ls[u] * fa + fp;
                    o0[u] = o0[u] * fa + fp * v01.x;
                    o1[u] = o1[u] * fa + fp * v01.y;
                    o2[u] = o2[u] * fa + fp * v23.x;
                    o3[u] = o3[u] * fa + fp * v23.y;
                    mx[u] = mn;
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int u = 0; u < MT_WARP; u++) {
        if (act[u]) {
            const int mi = warp + u * 8;
            float* po = part_o + (((size_t)mi * nq_l + qh) * n_splits + sp) * 128;
            po[lane * 4 + 0] = o0[u];
            po[lane * 4 + 1] = o1[u];
            po[lane * 4 + 2] = o2[u];
            po[lane * 4 + 3] = o3[u];
            if (lane == 0) {
                const size_t ml_idx = (((size_t)mi * nq_l + qh) * n_splits + sp) * 2;
                part_ml[ml_idx] = mx[u];
                part_ml[ml_idx + 1] = ls[u];
            }
        }
    }
}

__global__ void __launch_bounds__(128) k_attn_dec_comb_gate_d128(
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    const float* __restrict__ proj, int qkvg_ld,
    int nq_l, int pos0, const int* __restrict__ d_pos, int m,
    bool is_swa, int swa_win, int n_splits,
    bf16* __restrict__ out)  // [m][nq_l * 128]
{
    const int qh = blockIdx.x;
    const int mi = blockIdx.y;
    const int d = threadIdx.x;

    const int p0 = d_pos ? *d_pos : pos0;
    const int k_hi_all = (m > 1) ? (p0 + m) : (p0 + mi + 1);
    const int k_lo_all = is_swa ? max(0, ((m > 1) ? (p0 + 1) : (p0 + mi + 1)) - swa_win) : 0;
    const int total_k = k_hi_all - k_lo_all;
    const int active_splits = min(n_splits, max(1, (total_k + 63) >> 6));

    const float* ml = part_ml + ((size_t)mi * nq_l + qh) * n_splits * 2;
    const float* po = part_o + ((size_t)mi * nq_l + qh) * n_splits * 128;

    float M = -FLT_MAX;
    for (int s = 0; s < active_splits; s++) {
        if (ml[s * 2 + 1] > 0.f) M = fmaxf(M, ml[s * 2]);
    }

    float L = 0.f, acc = 0.f;
    for (int s = 0; s < active_splits; s++) {
        float ls = ml[s * 2 + 1];
        if (ls > 0.f) {
            float f = __expf(ml[s * 2] - M);
            L += ls * f;
            acc += po[(size_t)s * 128 + d] * f;
        }
    }
    float attn_v = (L > 0.f) ? (acc / L) : 0.f;
    float gate_v = proj[(size_t)mi * qkvg_ld + (nq_l + qh) * 128 + d];
    out[(size_t)mi * (nq_l * 128) + qh * 128 + d] = __float2bfloat16(attn_v * sigmoid_f(gate_v));
}

inline void attn_dec_d128(const bf16* q_buf, const bf16* k_cache, const bf16* v_cache,
                          const float* proj, int qkvg_ld,
                          int nq_l, int nkv_l, int pos0, int m,
                          bool is_swa, int swa_win, int kv_cap,
                          float* part_o, float* part_ml, bf16* out, cudaStream_t st,
                          const int* d_pos = nullptr, const int* page_table = nullptr,
                          size_t swa_row_off = 0) {
    int n_splits = kDecAttnMaxSplits;
    if (!d_pos) {
        const int max_k = is_swa ? min(pos0 + m, swa_win + m) : (pos0 + m);
        n_splits = (max_k + 63) / 64;
        if (n_splits < 1) n_splits = 1;
        if (n_splits > kDecAttnMaxSplits) n_splits = kDecAttnMaxSplits;
    }
    if (m == 1) {
        dim3 g1(nq_l, 1, n_splits);
        k_attn_dec_d128<<<g1, 128, 0, st>>>(q_buf, k_cache, v_cache, nq_l, nkv_l, pos0, d_pos, 1,
                                            is_swa, swa_win, kv_cap, n_splits, part_o, part_ml,
                                            page_table, swa_row_off);
    } else if (m <= 8) {
        dim3 g1(nq_l, n_splits);
        k_attn_verify_d128<1><<<g1, 256, 0, st>>>(q_buf, k_cache, v_cache, nq_l, nkv_l, pos0, d_pos, m,
                                                  is_swa, swa_win, kv_cap, n_splits, part_o, part_ml,
                                                  page_table, swa_row_off);
    } else {
        dim3 g1(nq_l, n_splits);
        k_attn_verify_d128<2><<<g1, 256, 0, st>>>(q_buf, k_cache, v_cache, nq_l, nkv_l, pos0, d_pos, m,
                                                  is_swa, swa_win, kv_cap, n_splits, part_o, part_ml,
                                                  page_table, swa_row_off);
    }
    dim3 g2(nq_l, m);
    k_attn_dec_comb_gate_d128<<<g2, 128, 0, st>>>(part_o, part_ml, proj, qkvg_ld, nq_l,
                                                  pos0, d_pos, m, is_swa, swa_win, n_splits, out);
}

// ---------------------------------------------------------------------------
// 9. Prefill Attention (head_dim = 128, BF16 Tensor Core FlashAttention-2)
//    Br = 64 Q rows/block (4 warps = 128 threads, 16 Q rows/warp), Bc = 32 KV rows/tile,
//    27.6 KB smem (3 blocks/SM, 0 spills), mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32.
//    Supports SWA-2048 + Global causal + fused sigmoid(gate) epilogue (~7.4x-8.6x faster than scalar!).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) k_attn_prefill_d128(
    const bf16* __restrict__ q_buf,
    const bf16* __restrict__ k_cache,
    const bf16* __restrict__ v_cache,
    const float* __restrict__ proj, int qkvg_ld,
    int nq_l, int nkv_l, int pos0, int m,
    bool is_swa, int swa_win, int kv_cap,
    bf16* __restrict__ out,
    const int* __restrict__ page_table,
    size_t swa_row_off) {
    const int qh = blockIdx.x;
    const int q_blk = blockIdx.y * 64;
    if (q_blk >= m) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_lane = lane >> 2;
    const int tq = lane & 3;
    const int kh = qh / (nq_l / nkv_l);

    constexpr int kQs = 136;
    constexpr int kKs = 136;
    constexpr int kVs = 40;
    __shared__ __align__(16) bf16 sQ[64][kQs];
    __shared__ __align__(16) union {
        bf16 sK[32][kKs];
        bf16 sVt[128][kVs];
    } kv_sm;

    for (int idx = tid; idx < 64 * 16; idx += 128) {
        const int r = idx >> 4;
        const int c = (idx & 15) << 3;
        const int mi = q_blk + r;
        uint4 v = (mi < m) ? *reinterpret_cast<const uint4*>(q_buf + ((size_t)mi * nq_l + qh) * 128 + c)
                           : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sQ[r][c]) = v;
    }

    const int blk_q_lo = pos0 + q_blk;
    const int blk_q_hi = pos0 + min(m, q_blk + 64) - 1;
    const int k_start = is_swa ? max(0, blk_q_lo - swa_win + 1) : 0;
    const int k_end = blk_q_hi + 1;

    const int mi0 = q_blk + warp * 16 + g_lane;
    const int mi1 = mi0 + 8;
    const int qpos0 = pos0 + mi0;
    const int qpos1 = pos0 + mi1;
    const int klo0 = is_swa ? max(0, qpos0 - swa_win + 1) : 0;
    const int klo1 = is_swa ? max(0, qpos1 - swa_win + 1) : 0;

    float mx0 = -FLT_MAX, mx1 = -FLT_MAX;
    float l0 = 0.f, l1 = 0.f;
    float O[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; nt++)
        O[nt][0] = O[nt][1] = O[nt][2] = O[nt][3] = 0.f;

    constexpr float kScale = 0.08838834764831845f;

    for (int k0 = k_start; k0 < k_end; k0 += 32) {
        const int tend = min(32, k_end - k0);
        // For Global NoPE (!is_swa), k_start == 0 so k0 is a multiple of 32 and all 32 rows share 1 64-tok page!
        const size_t glb_tile_base = (!is_swa && page_table)
            ? ((size_t)page_table[k0 >> kKvPageShift] * kKvPageSize + (k0 & kKvPageMask))
            : (size_t)k0;
        for (int idx = tid; idx < 32 * 16; idx += 128) {
            const int r = idx >> 4;
            const int c = (idx & 15) << 3;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (r < tend) {
                const size_t slot_row = is_swa ? (swa_row_off + (size_t)((k0 + r) % kv_cap)) : (glb_tile_base + r);
                v = *reinterpret_cast<const uint4*>(k_cache + (slot_row * nkv_l + kh) * 128 + c);
            }
            *reinterpret_cast<uint4*>(&kv_sm.sK[r][c]) = v;
        }
        __syncthreads();

        float S[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
            S[nt][0] = S[nt][1] = S[nt][2] = S[nt][3] = 0.f;

#pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            const bf16* qa0 = &sQ[warp * 16 + g_lane][kk + 2 * tq];
            const bf16* qa1 = &sQ[warp * 16 + g_lane + 8][kk + 2 * tq];
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(qa0);
            a[1] = *reinterpret_cast<const uint32_t*>(qa1);
            a[2] = *reinterpret_cast<const uint32_t*>(qa0 + 8);
            a[3] = *reinterpret_cast<const uint32_t*>(qa1 + 8);
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                const bf16* kr = &kv_sm.sK[nt * 8 + g_lane][kk + 2 * tq];
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(kr);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(kr + 8);
                mma_m16n8k16_bf16(S[nt], a, b0, b1);
            }
        }
        __syncthreads();

        for (int idx = tid; idx < 32 * 16; idx += 128) {
            const int r = idx >> 4;
            const int c = (idx & 15) << 3;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (r < tend) {
                const size_t slot_row = is_swa ? (swa_row_off + (size_t)((k0 + r) % kv_cap)) : (glb_tile_base + r);
                v = *reinterpret_cast<const uint4*>(v_cache + (slot_row * nkv_l + kh) * 128 + c);
            }
            const bf16* vp = reinterpret_cast<const bf16*>(&v);
#pragma unroll
            for (int e = 0; e < 8; e++) kv_sm.sVt[c + e][r] = vp[e];
        }

        float row_m0 = mx0, row_m1 = mx1;
#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            const int c0 = nt * 8 + 2 * tq;
            const int c1 = c0 + 1;
            const int k_c0 = k0 + c0;
            const int k_c1 = k0 + c1;
            const bool v00 = (c0 < tend) && (k_c0 >= klo0) && (k_c0 <= qpos0);
            const bool v01 = (c1 < tend) && (k_c1 >= klo0) && (k_c1 <= qpos0);
            const bool v10 = (c0 < tend) && (k_c0 >= klo1) && (k_c0 <= qpos1);
            const bool v11 = (c1 < tend) && (k_c1 >= klo1) && (k_c1 <= qpos1);
            S[nt][0] = v00 ? (S[nt][0] * kScale) : -FLT_MAX;
            S[nt][1] = v01 ? (S[nt][1] * kScale) : -FLT_MAX;
            S[nt][2] = v10 ? (S[nt][2] * kScale) : -FLT_MAX;
            S[nt][3] = v11 ? (S[nt][3] * kScale) : -FLT_MAX;
            row_m0 = fmaxf(row_m0, fmaxf(S[nt][0], S[nt][1]));
            row_m1 = fmaxf(row_m1, fmaxf(S[nt][2], S[nt][3]));
        }
        row_m0 = fmaxf(row_m0, __shfl_xor_sync(0xffffffffu, row_m0, 1));
        row_m0 = fmaxf(row_m0, __shfl_xor_sync(0xffffffffu, row_m0, 2));
        row_m1 = fmaxf(row_m1, __shfl_xor_sync(0xffffffffu, row_m1, 1));
        row_m1 = fmaxf(row_m1, __shfl_xor_sync(0xffffffffu, row_m1, 2));

        const float fa0 = (mx0 == -FLT_MAX) ? 0.f : __expf(mx0 - row_m0);
        const float fa1 = (mx1 == -FLT_MAX) ? 0.f : __expf(mx1 - row_m1);
        l0 *= fa0;
        l1 *= fa1;
#pragma unroll
        for (int nt = 0; nt < 16; nt++) {
            O[nt][0] *= fa0; O[nt][1] *= fa0;
            O[nt][2] *= fa1; O[nt][3] *= fa1;
        }

        float sum0 = 0.f, sum1 = 0.f;
        uint32_t P[2][4];
#pragma unroll
        for (int kt = 0; kt < 2; kt++) {
            const int nt0 = kt * 2;
            const int nt1 = kt * 2 + 1;
            float p00 = (S[nt0][0] == -FLT_MAX) ? 0.f : __expf(S[nt0][0] - row_m0);
            float p01 = (S[nt0][1] == -FLT_MAX) ? 0.f : __expf(S[nt0][1] - row_m0);
            float p02 = (S[nt0][2] == -FLT_MAX) ? 0.f : __expf(S[nt0][2] - row_m1);
            float p03 = (S[nt0][3] == -FLT_MAX) ? 0.f : __expf(S[nt0][3] - row_m1);
            float p10 = (S[nt1][0] == -FLT_MAX) ? 0.f : __expf(S[nt1][0] - row_m0);
            float p11 = (S[nt1][1] == -FLT_MAX) ? 0.f : __expf(S[nt1][1] - row_m0);
            float p12 = (S[nt1][2] == -FLT_MAX) ? 0.f : __expf(S[nt1][2] - row_m1);
            float p13 = (S[nt1][3] == -FLT_MAX) ? 0.f : __expf(S[nt1][3] - row_m1);
            sum0 += p00 + p01 + p10 + p11;
            sum1 += p02 + p03 + p12 + p13;
            bf162 b0 = __floats2bfloat162_rn(p00, p01);
            bf162 b1 = __floats2bfloat162_rn(p02, p03);
            bf162 b2 = __floats2bfloat162_rn(p10, p11);
            bf162 b3 = __floats2bfloat162_rn(p12, p13);
            P[kt][0] = *reinterpret_cast<const uint32_t*>(&b0);
            P[kt][1] = *reinterpret_cast<const uint32_t*>(&b1);
            P[kt][2] = *reinterpret_cast<const uint32_t*>(&b2);
            P[kt][3] = *reinterpret_cast<const uint32_t*>(&b3);
        }
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
        l0 += sum0;
        l1 += sum1;
        mx0 = row_m0;
        mx1 = row_m1;

        __syncthreads();

#pragma unroll
        for (int kt = 0; kt < 2; kt++) {
            const int col = kt * 16 + 2 * tq;
#pragma unroll
            for (int nt = 0; nt < 16; nt++) {
                const bf16* vr = &kv_sm.sVt[nt * 8 + g_lane][col];
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(vr);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(vr + 8);
                mma_m16n8k16_bf16(O[nt], P[kt], b0, b1);
            }
        }
        __syncthreads();
    }

    const float inv_l0 = (l0 > 0.f) ? (1.f / l0) : 0.f;
    const float inv_l1 = (l1 > 0.f) ? (1.f / l1) : 0.f;
    if (mi0 < m) {
        const float* gp0 = proj + (size_t)mi0 * qkvg_ld + (nq_l + qh) * 128;
        bf16* dst0 = out + (size_t)mi0 * (nq_l * 128) + qh * 128;
#pragma unroll
        for (int nt = 0; nt < 16; nt++) {
            const int d0 = nt * 8 + 2 * tq;
            float2 gv = *reinterpret_cast<const float2*>(gp0 + d0);
            bf162 rv = __floats2bfloat162_rn(O[nt][0] * inv_l0 * sigmoid_f(gv.x),
                                             O[nt][1] * inv_l0 * sigmoid_f(gv.y));
            *reinterpret_cast<bf162*>(dst0 + d0) = rv;
        }
    }
    if (mi1 < m) {
        const float* gp1 = proj + (size_t)mi1 * qkvg_ld + (nq_l + qh) * 128;
        bf16* dst1 = out + (size_t)mi1 * (nq_l * 128) + qh * 128;
#pragma unroll
        for (int nt = 0; nt < 16; nt++) {
            const int d0 = nt * 8 + 2 * tq;
            float2 gv = *reinterpret_cast<const float2*>(gp1 + d0);
            bf162 rv = __floats2bfloat162_rn(O[nt][2] * inv_l1 * sigmoid_f(gv.x),
                                             O[nt][3] * inv_l1 * sigmoid_f(gv.y));
            *reinterpret_cast<bf162*>(dst1 + d0) = rv;
        }
    }
}

inline void attn_prefill_d128(const bf16* q_buf, const bf16* k_cache, const bf16* v_cache,
                              const float* proj, int qkvg_ld,
                              int nq_l, int nkv_l, int pos0, int m,
                              bool is_swa, int swa_win, int kv_cap, bf16* out, cudaStream_t st,
                              const int* page_table = nullptr, size_t swa_row_off = 0) {
    dim3 grid(nq_l, (m + 63) / 64);
    k_attn_prefill_d128<<<grid, 128, 0, st>>>(
        q_buf, k_cache, v_cache, proj, qkvg_ld, nq_l, nkv_l, pos0, m, is_swa, swa_win, kv_cap, out,
        page_table, swa_row_off);
}

// ---------------------------------------------------------------------------
// 10. Logits output_multiplier + tanh softcap + local argmax / top-K
// ---------------------------------------------------------------------------
__global__ void k_logits_softcap(float* __restrict__ logits, size_t n, float mult, float softcap) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = logits[i] * mult;
    if (softcap > 0.f) v = softcap * tanhf(v / softcap);
    logits[i] = v;
}

inline void logits_softcap(float* logits, size_t n, float mult, float softcap, cudaStream_t st) {
    int blocks = (int)((n + 255) / 256);
    k_logits_softcap<<<blocks, 256, 0, st>>>(logits, n, mult, softcap);
}

struct ValIdx {
    float val;
    int idx;
};

__global__ void k_argmax_local(const float* __restrict__ logits, int v_local, int v_off,
                               ValIdx* __restrict__ out) {
    __shared__ float sv[8];
    __shared__ int si[8];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float best_v = -FLT_MAX;
    int best_i = -1;
    for (int i = tid; i < v_local; i += blockDim.x) {
        float x = logits[i];
        if (x > best_v) {
            best_v = x;
            best_i = i + v_off;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, o);
        int oi = __shfl_xor_sync(0xffffffffu, best_i, o);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        sv[warp] = best_v;
        si[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        best_v = (lane < (blockDim.x >> 5)) ? sv[lane] : -FLT_MAX;
        best_i = (lane < (blockDim.x >> 5)) ? si[lane] : -1;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, o);
            int oi = __shfl_xor_sync(0xffffffffu, best_i, o);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            out->val = best_v;
            out->idx = best_i;
        }
    }
}

inline void argmax_local(const float* logits, int v_local, int v_off, ValIdx* out, cudaStream_t st) {
    k_argmax_local<<<1, 256, 0, st>>>(logits, v_local, v_off, out);
}

// Local top-K (K <= 64) for sampling across TP ranks: simple iterative warp/block pass
// Since vocab/GPU is ~101K and K=64, we do chunked block top-K -> single block merge.
// For PoC simplicity: 1 block of 256 threads finds top-K in 1 pass? Better: 64 chunks -> 64*K or
// copy logits only when sampling? Wait: logits is only 404 KB/GPU (~0.4 ms over PCIe) OR
// a 1-kernel block-level top-64 over 101K floats takes ~0.08 ms on GPU!
// Let's write a clean 2-pass top-64 kernel: pass 1 = 128 blocks find top-64 each (or top-8), pass 2 merges!
// Actually: 128 blocks x top-16 = 2048 candidates (guaranteed superset of top-64? No, could have all 64 in 1 block).
// Even better: 32 blocks x top-64 -> 2048 candidates -> 1 block finds top-64! Guaranteed 100% exact!
constexpr int kTopKBlocks = 32;
constexpr int kTopKMax = 64;

// Clean exact top-64 with 32 register slots (supports up to 262,144 vocab/GPU):
__global__ void __launch_bounds__(256) k_topk_pass1(
    const float* __restrict__ logits, int v_local, int v_off, int K,
    ValIdx* __restrict__ out) {
    const int blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int chunk = (v_local + kTopKBlocks - 1) / kTopKBlocks;
    const int beg = blk * chunk;
    const int end = min(v_local, beg + chunk);

    float vals[32];
    int idxs[32];
    int cnt = 0;
    for (int i = beg + tid; i < end && cnt < 32; i += 256) {
        vals[cnt] = logits[i];
        idxs[cnt] = i + v_off;
        cnt++;
    }

    __shared__ float sv[8];
    __shared__ int si[8];
    __shared__ int win_idx;

    for (int k = 0; k < K; k++) {
        float bv = -FLT_MAX;
        int bi = -1;
        int bslot = -1;
        for (int j = 0; j < cnt; j++) {
            if (vals[j] > bv) {
                bv = vals[j];
                bi = idxs[j];
                bslot = j;
            }
        }
        float wv = bv;
        int wi = bi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, wv, o);
            int oi = __shfl_xor_sync(0xffffffffu, wi, o);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) { sv[warp] = wv; si[warp] = wi; }
        __syncthreads();
        if (warp == 0) {
            wv = (lane < 8) ? sv[lane] : -FLT_MAX;
            wi = (lane < 8) ? si[lane] : -1;
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, wv, o);
                int oi = __shfl_xor_sync(0xffffffffu, wi, o);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) {
                out[blk * K + k] = {wv, wi};
                win_idx = wi;
            }
        }
        __syncthreads();
        if (bslot >= 0 && bi == win_idx) vals[bslot] = -FLT_MAX;
    }
}

__global__ void __launch_bounds__(256) k_topk_pass2(
    const ValIdx* __restrict__ in, int n_in, int K, ValIdx* __restrict__ out) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float vals[8];
    int idxs[8];
    int cnt = 0;
    for (int i = tid; i < n_in && cnt < 8; i += 256) {
        vals[cnt] = in[i].val;
        idxs[cnt] = in[i].idx;
        cnt++;
    }

    __shared__ float sv[8];
    __shared__ int si[8];
    __shared__ int win_idx;

    for (int k = 0; k < K; k++) {
        float bv = -FLT_MAX;
        int bi = -1;
        int bslot = -1;
        for (int j = 0; j < cnt; j++) {
            if (vals[j] > bv) {
                bv = vals[j];
                bi = idxs[j];
                bslot = j;
            }
        }
        float wv = bv;
        int wi = bi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, wv, o);
            int oi = __shfl_xor_sync(0xffffffffu, wi, o);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) { sv[warp] = wv; si[warp] = wi; }
        __syncthreads();
        if (warp == 0) {
            wv = (lane < 8) ? sv[lane] : -FLT_MAX;
            wi = (lane < 8) ? si[lane] : -1;
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, wv, o);
                int oi = __shfl_xor_sync(0xffffffffu, wi, o);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) {
                out[k] = {wv, wi};
                win_idx = wi;
            }
        }
        __syncthreads();
        if (bslot >= 0 && bi == win_idx) vals[bslot] = -FLT_MAX;
    }
}

inline void topk_local_d(const float* logits, int v_local, int v_off, int K,
                         ValIdx* scratch, ValIdx* out, cudaStream_t st) {
    if (K > kTopKMax) K = kTopKMax;
    k_topk_pass1<<<kTopKBlocks, 256, 0, st>>>(logits, v_local, v_off, K, scratch);
    k_topk_pass2<<<1, 256, 0, st>>>(scratch, kTopKBlocks * K, K, out);
}

// ---------------------------------------------------------------------------
// 13. QAT-Native W4A8 INT8 Tensor Core Prefill GEMM & Fused SwiGLU
//     Exact match to Meta Muse Glimmer 1.5 QAT spec (qat_quantization_spec.json):
//       scale = fp16(max(amax / 127.0, 2^-24)) per token
//       xq    = rtne(x / scale).clamp(-127, 127)
//     Stores xq in 32-col even/odd split layout so native FQ4 nibbles unpack via
//     1x ldmatrix.x4 + 2 bitwise ops with zero weight repacking and zero spills.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void w4a8_cp_async16_cg(void* dst, const void* src) {
    unsigned smem = __cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem), "l"(src) : "memory");
}
__device__ __forceinline__ void w4a8_cp_async16_p(void* dst, const void* src, bool pred) {
    unsigned smem = __cvta_generic_to_shared(dst);
    int p = pred ? 1 : 0;
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ne.s32 p, %2, 0;\n"
        "  @p cp.async.cg.shared.global [%0], [%1], 16;\n"
        "  @!p st.shared.v4.u32 [%0], {0,0,0,0};\n"
        "}\n" :: "r"(smem), "l"(src), "r"(p) : "memory");
}
__device__ __forceinline__ void w4a8_cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void w4a8_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void w4a8_ldmatrix_x4(uint32_t d[4], const void* ptr) {
    unsigned smem = __cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(smem));
}
__device__ __forceinline__ void w4a8_mma_s8u8(int32_t c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void w4a8_mma_s8u8_z(int32_t c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ int w4a8_swz8(int r, int ch) { return (r << 3) | (ch ^ (r & 7)); }
__device__ __forceinline__ int w4a8_swz4(int r, int ch) { return (r << 2) | (ch ^ (r & 3)); }

__global__ void __launch_bounds__(256)
k_quant_x_fq4_eo(const bf16* __restrict__ x, int8_t* __restrict__ xq,
                 float* __restrict__ x_sc, float* __restrict__ x_gsum,
                 int M, int K) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int n_groups = K >> 8;
    const uint4* xv = reinterpret_cast<const uint4*>(x + (size_t)row * K);

    float amax = 0.f;
    const int n_v8 = K >> 3;
    for (int i = tid; i < n_v8; i += blockDim.x) {
        const uint4 v = xv[i];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float2 f = __bfloat1622float2(p[j]);
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    amax = warp_max(amax);
    __shared__ float s_max[8];
    if ((tid & 31) == 0) s_max[tid >> 5] = amax;
    __syncthreads();
    if (tid < 8) {
        float v = s_max[tid];
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffu, v, o));
        if (tid == 0) {
            float sc = fmaxf(v * (1.0f / 127.0f), 5.960464477539063e-8f); // 2^-24
            sc = __half2float(__float2half_rn(sc));
            s_max[0] = sc;
            x_sc[row] = sc;
        }
    }
    __syncthreads();
    const float inv_sc = 1.0f / s_max[0];

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;
    int8_t* xqr = xq + (size_t)row * K;
    float* gsr = x_gsum + (size_t)row * n_groups;
    const int blk32 = lane >> 2;
    const int sub4 = lane & 3;
    for (int g = warp; g < n_groups; g += n_warps) {
        const uint4 v = xv[g * 32 + lane];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        int32_t gsum = 0;
        int8_t qe[4], qo[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float2 f = __bfloat1622float2(p[j]);
            const int q0 = __float2int_rn(fminf(fmaxf(f.x * inv_sc, -127.0f), 127.0f));
            const int q1 = __float2int_rn(fminf(fmaxf(f.y * inv_sc, -127.0f), 127.0f));
            qe[j] = (int8_t)q0;
            qo[j] = (int8_t)q1;
            gsum += q0 + q1;
        }
        const int base = g * 256 + blk32 * 32;
        *reinterpret_cast<uint32_t*>(xqr + base + sub4 * 4)      = *reinterpret_cast<uint32_t*>(qe);
        *reinterpret_cast<uint32_t*>(xqr + base + 16 + sub4 * 4) = *reinterpret_cast<uint32_t*>(qo);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) gsum += __shfl_xor_sync(0xffffffffu, gsum, o);
        if (lane == 0) gsr[g] = (float)gsum;
    }
}

constexpr size_t kW4A8SmemBytes = 3 * (128 * 128 + 128 * 64) + 2 * 128 * sizeof(__half2) + 2 * 128 * sizeof(float);

template <bool OUT_F32, bool GLU>
__global__ void __launch_bounds__(512, 1)
k_fq4_w4a8_128x128(const int8_t* __restrict__ xq, const float* __restrict__ x_sc,
                   const float* __restrict__ x_gsum,
                   const uint8_t* __restrict__ wq0, const __half2* __restrict__ wm0,
                   const uint8_t* __restrict__ wq1, const __half2* __restrict__ wm1,
                   void* __restrict__ out_raw, int M, int N, int K) {
    constexpr int BM = 128, BN = 128, WR = 4, NST = 3;
    constexpr int WM = 32, WN = 32, MT = 2, NT = 4;
    constexpr int BN_OUT = GLU ? 64 : 128;
    constexpr int GRP = 16;

    extern __shared__ __align__(128) uint4 smem[];
    uint4*   sA = smem;
    uint4*   sB = sA + (size_t)NST * BM * 8;
    __half2* sM = reinterpret_cast<__half2*>(sB + (size_t)NST * BN * 4);
    float*   sG = reinterpret_cast<float*>(sM + 2 * BN);

    const int n_blocks = (N + BN_OUT - 1) / BN_OUT;
    const int m_blocks = (M + BM - 1) / BM;
    const int bid = blockIdx.x;
    const int grp = bid / (GRP * m_blocks);
    const int gsz = min(GRP, n_blocks - grp * GRP);
    const int rem = bid - grp * GRP * m_blocks;
    const int mb = rem / gsz;
    const int nb = grp * GRP + (rem % gsz);

    const int m0 = mb * BM;
    const int n0 = nb * BN_OUT;
    const bool full_m = (m0 + BM <= M);
    const bool full_n = (n0 + BN_OUT <= N);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wt = warp / WR;
    const int wr = warp % WR;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_groups = K >> 8;
    const int n_stages = K >> 7;
    const int half_K = K >> 1;

    float acc[MT][NT][4];
#pragma unroll
    for (int m = 0; m < MT; m++)
#pragma unroll
        for (int n = 0; n < NT; n++)
            acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.f;

    auto load_stage = [&](int s_idx, int k_st) {
        const int k_col = k_st * 128;
        uint4* a_dst = sA + (size_t)s_idx * BM * 8;
        uint4* b_dst = sB + (size_t)s_idx * BN * 4;
        if (full_m) {
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const int idx = tid + i * 512;
                const int r = idx >> 3, ch = idx & 7;
                w4a8_cp_async16_cg(a_dst + w4a8_swz8(r, ch),
                                   xq + (size_t)(m0 + r) * K + k_col + ch * 16);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const int idx = tid + i * 512;
                const int r = idx >> 3, ch = idx & 7, gr = m0 + r;
                w4a8_cp_async16_p(a_dst + w4a8_swz8(r, ch),
                                  xq + (size_t)min(gr, M - 1) * K + k_col + ch * 16, gr < M);
            }
        }
        {
            const int r = tid >> 2, ch = tid & 3;
            const uint8_t* src_b;
            int gr;
            if constexpr (GLU) {
                const int w_grp = r >> 5;
                const int is_up = (r >> 4) & 1;
                gr = n0 + w_grp * 16 + (r & 15);
                src_b = (is_up ? wq1 : wq0) + (size_t)min(gr, N - 1) * half_K + (k_col >> 1) + ch * 16;
            } else {
                gr = n0 + r;
                src_b = wq0 + (size_t)min(gr, N - 1) * half_K + (k_col >> 1) + ch * 16;
            }
            if (full_n) w4a8_cp_async16_cg(b_dst + w4a8_swz4(r, ch), src_b);
            else        w4a8_cp_async16_p(b_dst + w4a8_swz4(r, ch), src_b, gr < N);
        }
    };

    auto load_meta_gsum = [&](int buf, int gi) {
        if (tid < 128) {
            if constexpr (GLU) {
                const int w_grp = tid >> 5, is_up = (tid >> 4) & 1;
                const int gr = n0 + w_grp * 16 + (tid & 15);
                sM[buf * 128 + tid] = (gr < N) ? (is_up ? wm1 : wm0)[(size_t)gr * n_groups + gi]
                                               : __halves2half2(__float2half(0.f), __float2half(0.f));
            } else {
                const int gr = n0 + tid;
                sM[buf * 128 + tid] = (gr < N) ? wm0[(size_t)gr * n_groups + gi]
                                               : __halves2half2(__float2half(0.f), __float2half(0.f));
            }
        } else if (tid < 256) {
            const int mr = tid - 128, gr = m0 + mr;
            sG[buf * 128 + mr] = (gr < M) ? x_gsum[(size_t)gr * n_groups + gi] : 0.f;
        }
    };

#pragma unroll
    for (int s = 0; s < NST - 1; s++) {
        if (s < n_stages) load_stage(s, s);
        w4a8_cp_commit();
    }
    load_meta_gsum(0, 0);

    int32_t ci[MT][NT][4];
    constexpr uint32_t M4 = 0x0F0F0F0Fu;

    for (int gi = 0; gi < n_groups; gi++) {
#pragma unroll
        for (int sub = 0; sub < 2; sub++) {
            const int k_st = gi * 2 + sub;
            w4a8_cp_wait<NST - 2>();
            __syncthreads();

            const int cur_s = k_st % NST;
            const uint4* a_cur = sA + (size_t)cur_s * BM * 8;
            const uint4* b_cur = sB + (size_t)cur_s * BN * 4;

            uint32_t a_reg[2][MT][4];
            uint32_t b_raw[2][NT];
            auto load_k32 = [&](int ks, int rb) {
#pragma unroll
                for (int m = 0; m < MT; m++) {
                    const int r = wt * WM + m * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                    w4a8_ldmatrix_x4(a_reg[rb][m], a_cur + w4a8_swz8(r, ks * 2 + (lane >> 4)));
                }
                w4a8_ldmatrix_x4(b_raw[rb], b_cur + w4a8_swz4(wr * WN + lane, ks));
            };

            load_k32(0, 0);
#pragma unroll
            for (int ks = 0; ks < 4; ks++) {
                const int rb = ks & 1;
                if (ks + 1 < 4) load_k32(ks + 1, rb ^ 1);
#pragma unroll
                for (int n = 0; n < NT; n++) {
                    const uint32_t w = b_raw[rb][n];
                    const uint32_t b0 = w & M4;
                    const uint32_t b1 = (w >> 4) & M4;
#pragma unroll
                    for (int m = 0; m < MT; m++) {
                        if (sub == 0 && ks == 0) w4a8_mma_s8u8_z(ci[m][n], a_reg[rb][m], b0, b1);
                        else                     w4a8_mma_s8u8(ci[m][n], a_reg[rb][m], b0, b1);
                    }
                }
                if (ks == 0) {
                    const int next_k = k_st + NST - 1;
                    if (next_k < n_stages) load_stage(next_k % NST, next_k);
                    w4a8_cp_commit();
                }
            }
            if (sub == 0 && gi + 1 < n_groups) load_meta_gsum((gi + 1) & 1, gi + 1);
        }

        const int mbuf = gi & 1;
        const __half2* sm_cur = sM + mbuf * BN;
        const float*   sg_cur = sG + mbuf * BM;
        float w_sc[NT][2], w_of[NT][2];
#pragma unroll
        for (int n = 0; n < NT; n++) {
            const int r0 = wr * WN + n * 8 + 2 * t;
            const float2 m0f = __half22float2(sm_cur[r0]);
            const float2 m1f = __half22float2(sm_cur[r0 + 1]);
            w_sc[n][0] = m0f.x; w_of[n][0] = m0f.y;
            w_sc[n][1] = m1f.x; w_of[n][1] = m1f.y;
        }
#pragma unroll
        for (int m = 0; m < MT; m++) {
            const float gs0 = sg_cur[wt * WM + m * 16 + g];
            const float gs1 = sg_cur[wt * WM + m * 16 + g + 8];
#pragma unroll
            for (int n = 0; n < NT; n++) {
                acc[m][n][0] = fmaf(fmaf(w_of[n][0], gs0, (float)ci[m][n][0]), w_sc[n][0], acc[m][n][0]);
                acc[m][n][1] = fmaf(fmaf(w_of[n][1], gs0, (float)ci[m][n][1]), w_sc[n][1], acc[m][n][1]);
                acc[m][n][2] = fmaf(fmaf(w_of[n][0], gs1, (float)ci[m][n][2]), w_sc[n][0], acc[m][n][2]);
                acc[m][n][3] = fmaf(fmaf(w_of[n][1], gs1, (float)ci[m][n][3]), w_sc[n][1], acc[m][n][3]);
            }
        }
    }

    // Epilogue
#pragma unroll
    for (int m = 0; m < MT; m++) {
        const int r0 = m0 + wt * WM + m * 16 + g;
        const int r1 = r0 + 8;
        const float sc0 = (r0 < M) ? x_sc[r0] : 0.f;
        const float sc1 = (r1 < M) ? x_sc[r1] : 0.f;
        if constexpr (GLU) {
            bf16* out = reinterpret_cast<bf16*>(out_raw);
#pragma unroll
            for (int ni = 0; ni < 2; ni++) {
                const int c0 = n0 + wr * 16 + ni * 8 + 2 * t;
                if (c0 < N) {
                    if (r0 < M) {
                        const float g0 = acc[m][ni][0] * sc0, g1 = acc[m][ni][1] * sc0;
                        const float u0 = acc[m][ni + 2][0] * sc0, u1 = acc[m][ni + 2][1] * sc0;
                        *reinterpret_cast<__nv_bfloat162*>(out + (size_t)r0 * N + c0) =
                            __floats2bfloat162_rn(silu_f(g0) * u0, silu_f(g1) * u1);
                    }
                    if (r1 < M) {
                        const float g0 = acc[m][ni][2] * sc1, g1 = acc[m][ni][3] * sc1;
                        const float u0 = acc[m][ni + 2][2] * sc1, u1 = acc[m][ni + 2][3] * sc1;
                        *reinterpret_cast<__nv_bfloat162*>(out + (size_t)r1 * N + c0) =
                            __floats2bfloat162_rn(silu_f(g0) * u0, silu_f(g1) * u1);
                    }
                }
            }
        } else if constexpr (OUT_F32) {
            float* out = reinterpret_cast<float*>(out_raw);
#pragma unroll
            for (int n = 0; n < NT; n++) {
                const int c0 = n0 + wr * WN + n * 8 + 2 * t;
                if (c0 < N) {
                    if (r0 < M) {
                        *reinterpret_cast<float2*>(out + (size_t)r0 * N + c0) =
                            make_float2(acc[m][n][0] * sc0, acc[m][n][1] * sc0);
                    }
                    if (r1 < M) {
                        *reinterpret_cast<float2*>(out + (size_t)r1 * N + c0) =
                            make_float2(acc[m][n][2] * sc1, acc[m][n][3] * sc1);
                    }
                }
            }
        } else {
            bf16* out = reinterpret_cast<bf16*>(out_raw);
#pragma unroll
            for (int n = 0; n < NT; n++) {
                const int c0 = n0 + wr * WN + n * 8 + 2 * t;
                if (c0 < N) {
                    if (r0 < M) {
                        *reinterpret_cast<__nv_bfloat162*>(out + (size_t)r0 * N + c0) =
                            __floats2bfloat162_rn(acc[m][n][0] * sc0, acc[m][n][1] * sc0);
                    }
                    if (r1 < M) {
                        *reinterpret_cast<__nv_bfloat162*>(out + (size_t)r1 * N + c0) =
                            __floats2bfloat162_rn(acc[m][n][2] * sc1, acc[m][n][3] * sc1);
                    }
                }
            }
        }
    }
}

__device__ __forceinline__ void w4a8_ldmatrix_x2(uint32_t d[2], const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(d[0]), "=r"(d[1]) : "r"(addr));
}

// Exp 6c: Skinny W4A8 INT8 TC GEMM (M <= 32, 310 TOPS on sm_86 vs 71 TFLOPS BF16-FP32!)
// 128 threads (4 warps: WT=1, WR=4, WM=32, MT=2). GLU=true -> BN=128 (BN_OUT=64, WN=32, NT=4);
// GLU=false -> BN=64 (BN_OUT=64, WN=16, NT=2) for higher SM parallelism on qkvg/o_proj/mlp_down.
template <bool OUT_F32, bool GLU>
__global__ void __launch_bounds__(128, 2)
k_fq4_w4a8_32(const int8_t* __restrict__ xq, const float* __restrict__ x_sc,
              const float* __restrict__ x_gsum,
              const uint8_t* __restrict__ wq0, const __half2* __restrict__ wm0,
              const uint8_t* __restrict__ wq1, const __half2* __restrict__ wm1,
              void* __restrict__ out_raw, int M, int N, int K) {
    constexpr int BM = 32, NST = 3;
    constexpr int BN = GLU ? 128 : 64;
    constexpr int BN_OUT = 64;
    constexpr int MT = 2;
    constexpr int WN = GLU ? 32 : 16;
    constexpr int NT = GLU ? 4 : 2;

    __shared__ __align__(128) uint4 sA[NST * BM * 8];
    __shared__ __align__(128) uint4 sB[NST * BN * 4];
    __shared__ __half2 sM[2 * BN];
    __shared__ float sG[2 * BM];

    const int nb = blockIdx.x;
    const int n0 = nb * BN_OUT;
    if (n0 >= N) return;
    const bool full_n = (n0 + BN_OUT <= N);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;  // 0..3 == wr
    const int lane = tid & 31;
    const int wr = warp;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_groups = K >> 8;
    const int n_stages = K >> 7;
    const int half_K = K >> 1;

    float acc[MT][NT][4];
#pragma unroll
    for (int m = 0; m < MT; m++)
#pragma unroll
        for (int n = 0; n < NT; n++)
            acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.f;

    auto load_stage = [&](int s_idx, int k_st) {
        const int k_col = k_st * 128;
        uint4* a_dst = sA + (size_t)s_idx * BM * 8;
        uint4* b_dst = sB + (size_t)s_idx * BN * 4;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int idx = tid + i * 128;
            const int r = idx >> 3, ch = idx & 7;
            w4a8_cp_async16_p(a_dst + w4a8_swz8(r, ch),
                              xq + (size_t)min(r, M - 1) * K + k_col + ch * 16, r < M);
        }
        constexpr int B_ITERS = GLU ? 4 : 2;
#pragma unroll
        for (int i = 0; i < B_ITERS; i++) {
            const int idx = tid + i * 128;
            const int r = idx >> 2, ch = idx & 3;
            const uint8_t* src_b;
            int gr;
            if constexpr (GLU) {
                const int w_grp = r >> 5;
                const int is_up = (r >> 4) & 1;
                gr = n0 + w_grp * 16 + (r & 15);
                src_b = (is_up ? wq1 : wq0) + (size_t)min(gr, N - 1) * half_K + (k_col >> 1) + ch * 16;
            } else {
                gr = n0 + r;
                src_b = wq0 + (size_t)min(gr, N - 1) * half_K + (k_col >> 1) + ch * 16;
            }
            if (full_n) w4a8_cp_async16_cg(b_dst + w4a8_swz4(r, ch), src_b);
            else        w4a8_cp_async16_p(b_dst + w4a8_swz4(r, ch), src_b, gr < N);
        }
    };

    auto load_meta_gsum = [&](int buf, int gi) {
        if constexpr (GLU) {
            const int w_grp = tid >> 5, is_up = (tid >> 4) & 1;
            const int gr = n0 + w_grp * 16 + (tid & 15);
            sM[buf * BN + tid] = (gr < N) ? (is_up ? wm1 : wm0)[(size_t)gr * n_groups + gi]
                                          : __halves2half2(__float2half(0.f), __float2half(0.f));
            if (tid < BM) {
                sG[buf * BM + tid] = (tid < M) ? x_gsum[(size_t)tid * n_groups + gi] : 0.f;
            }
        } else {
            if (tid < BN) {
                const int gr = n0 + tid;
                sM[buf * BN + tid] = (gr < N) ? wm0[(size_t)gr * n_groups + gi]
                                              : __halves2half2(__float2half(0.f), __float2half(0.f));
            } else if (tid < BN + BM) {
                const int mr = tid - BN;
                sG[buf * BM + mr] = (mr < M) ? x_gsum[(size_t)mr * n_groups + gi] : 0.f;
            }
        }
    };

#pragma unroll
    for (int s = 0; s < NST - 1; s++) {
        if (s < n_stages) load_stage(s, s);
        w4a8_cp_commit();
    }
    load_meta_gsum(0, 0);

    int32_t ci[MT][NT][4];
    constexpr uint32_t M4 = 0x0F0F0F0Fu;

    for (int gi = 0; gi < n_groups; gi++) {
#pragma unroll
        for (int sub = 0; sub < 2; sub++) {
            const int k_st = gi * 2 + sub;
            w4a8_cp_wait<NST - 2>();
            __syncthreads();

            const int cur_s = k_st % NST;
            const uint4* a_cur = sA + (size_t)cur_s * BM * 8;
            const uint4* b_cur = sB + (size_t)cur_s * BN * 4;

            uint32_t a_reg[2][MT][4];
            uint32_t b_raw[2][NT];
            auto load_k32 = [&](int ks, int rb) {
#pragma unroll
                for (int m = 0; m < MT; m++) {
                    const int r = m * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                    w4a8_ldmatrix_x4(a_reg[rb][m], a_cur + w4a8_swz8(r, ks * 2 + (lane >> 4)));
                }
                if constexpr (GLU) {
                    w4a8_ldmatrix_x4(b_raw[rb], b_cur + w4a8_swz4(wr * WN + lane, ks));
                } else {
                    w4a8_ldmatrix_x2(b_raw[rb], b_cur + w4a8_swz4(wr * WN + (lane & 15), ks));
                }
            };

            load_k32(0, 0);
#pragma unroll
            for (int ks = 0; ks < 4; ks++) {
                const int rb = ks & 1;
                if (ks + 1 < 4) load_k32(ks + 1, rb ^ 1);
#pragma unroll
                for (int n = 0; n < NT; n++) {
                    const uint32_t w = b_raw[rb][n];
                    const uint32_t b0 = w & M4;
                    const uint32_t b1 = (w >> 4) & M4;
#pragma unroll
                    for (int m = 0; m < MT; m++) {
                        if (sub == 0 && ks == 0) w4a8_mma_s8u8_z(ci[m][n], a_reg[rb][m], b0, b1);
                        else                     w4a8_mma_s8u8(ci[m][n], a_reg[rb][m], b0, b1);
                    }
                }
                if (ks == 0) {
                    const int next_k = k_st + NST - 1;
                    if (next_k < n_stages) load_stage(next_k % NST, next_k);
                    w4a8_cp_commit();
                }
            }
            if (sub == 0 && gi + 1 < n_groups) load_meta_gsum((gi + 1) & 1, gi + 1);
        }

        const int mbuf = gi & 1;
        const __half2* sm_cur = sM + mbuf * BN;
        const float*   sg_cur = sG + mbuf * BM;
        float w_sc[NT][2], w_of[NT][2];
#pragma unroll
        for (int n = 0; n < NT; n++) {
            const int r0 = wr * WN + n * 8 + 2 * t;
            const float2 m0f = __half22float2(sm_cur[r0]);
            const float2 m1f = __half22float2(sm_cur[r0 + 1]);
            w_sc[n][0] = m0f.x; w_of[n][0] = m0f.y;
            w_sc[n][1] = m1f.x; w_of[n][1] = m1f.y;
        }
#pragma unroll
        for (int m = 0; m < MT; m++) {
            const float gs0 = sg_cur[m * 16 + g];
            const float gs1 = sg_cur[m * 16 + g + 8];
#pragma unroll
            for (int n = 0; n < NT; n++) {
                acc[m][n][0] = fmaf(fmaf(w_of[n][0], gs0, (float)ci[m][n][0]), w_sc[n][0], acc[m][n][0]);
                acc[m][n][1] = fmaf(fmaf(w_of[n][1], gs0, (float)ci[m][n][1]), w_sc[n][1], acc[m][n][1]);
                acc[m][n][2] = fmaf(fmaf(w_of[n][0], gs1, (float)ci[m][n][2]), w_sc[n][0], acc[m][n][2]);
                acc[m][n][3] = fmaf(fmaf(w_of[n][1], gs1, (float)ci[m][n][3]), w_sc[n][1], acc[m][n][3]);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MT; m++) {
        const int r0 = m * 16 + g;
        const int r1 = r0 + 8;
        const float sc0 = (r0 < M) ? x_sc[r0] : 0.f;
        const float sc1 = (r1 < M) ? x_sc[r1] : 0.f;
        if constexpr (GLU) {
            bf16* out = reinterpret_cast<bf16*>(out_raw);
#pragma unroll
            for (int ni = 0; ni < 2; ni++) {
                const int c0 = n0 + wr * 16 + ni * 8 + 2 * t;
                if (c0 < N) {
                    if (r0 < M) {
                        const float g0v = acc[m][ni][0] * sc0, g1v = acc[m][ni][1] * sc0;
                        const float u0v = acc[m][ni + 2][0] * sc0, u1v = acc[m][ni + 2][1] * sc0;
                        *reinterpret_cast<__nv_bfloat162*>(out + (size_t)r0 * N + c0) =
                            __floats2bfloat162_rn(silu_f(g0v) * u0v, silu_f(g1v) * u1v);
                    }
                    if (r1 < M) {
                        const float g0v = acc[m][ni][2] * sc1, g1v = acc[m][ni][3] * sc1;
                        const float u0v = acc[m][ni + 2][2] * sc1, u1v = acc[m][ni + 2][3] * sc1;
                        *reinterpret_cast<__nv_bfloat162*>(out + (size_t)r1 * N + c0) =
                            __floats2bfloat162_rn(silu_f(g0v) * u0v, silu_f(g1v) * u1v);
                    }
                }
            }
        } else if constexpr (OUT_F32) {
            float* out = reinterpret_cast<float*>(out_raw);
#pragma unroll
            for (int n = 0; n < NT; n++) {
                const int c0 = n0 + wr * WN + n * 8 + 2 * t;
                if (c0 < N) {
                    if (r0 < M) {
                        *reinterpret_cast<float2*>(out + (size_t)r0 * N + c0) =
                            make_float2(acc[m][n][0] * sc0, acc[m][n][1] * sc0);
                    }
                    if (r1 < M) {
                        *reinterpret_cast<float2*>(out + (size_t)r1 * N + c0) =
                            make_float2(acc[m][n][2] * sc1, acc[m][n][3] * sc1);
                    }
                }
            }
        } else {
            bf16* out = reinterpret_cast<bf16*>(out_raw);
#pragma unroll
            for (int n = 0; n < NT; n++) {
                const int c0 = n0 + wr * WN + n * 8 + 2 * t;
                if (c0 < N) {
                    if (r0 < M) {
                        *reinterpret_cast<__nv_bfloat162*>(out + (size_t)r0 * N + c0) =
                            __floats2bfloat162_rn(acc[m][n][0] * sc0, acc[m][n][1] * sc0);
                    }
                    if (r1 < M) {
                        *reinterpret_cast<__nv_bfloat162*>(out + (size_t)r1 * N + c0) =
                            __floats2bfloat162_rn(acc[m][n][2] * sc1, acc[m][n][3] * sc1);
                    }
                }
            }
        }
    }
}

inline void fq4_w4a8_init_device() {
    CUDA_CHECK(cudaFuncSetAttribute(k_fq4_w4a8_128x128<false, false>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kW4A8SmemBytes));
    CUDA_CHECK(cudaFuncSetAttribute(k_fq4_w4a8_128x128<true, false>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kW4A8SmemBytes));
    CUDA_CHECK(cudaFuncSetAttribute(k_fq4_w4a8_128x128<false, true>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kW4A8SmemBytes));
    auto set100 = [](auto fn) {
        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    };
    set100(k_fq4_w4a8_32<false, false>);
    set100(k_fq4_w4a8_32<true, false>);
    set100(k_fq4_w4a8_32<false, true>);
}

inline void fq4_w4a8_32_gemm_f32(const FQ4& w, const int8_t* xq, const float* x_sc, const float* x_gsum,
                                 float* out, int m, cudaStream_t st) {
    const int grid = (w.n + 63) / 64;
    k_fq4_w4a8_32<true, false><<<grid, 128, 0, st>>>(
        xq, x_sc, x_gsum, reinterpret_cast<const uint8_t*>(w.q), w.meta,
        nullptr, nullptr, out, m, w.n, w.k);
}

inline void fq4_w4a8_32_gemm_bf16(const FQ4& w, const int8_t* xq, const float* x_sc, const float* x_gsum,
                                  bf16* out, int m, cudaStream_t st) {
    const int grid = (w.n + 63) / 64;
    k_fq4_w4a8_32<false, false><<<grid, 128, 0, st>>>(
        xq, x_sc, x_gsum, reinterpret_cast<const uint8_t*>(w.q), w.meta,
        nullptr, nullptr, out, m, w.n, w.k);
}

inline void fq4_w4a8_32_glu_bf16(const FQ4& wg, const FQ4& wu, const int8_t* xq, const float* x_sc,
                                 const float* x_gsum, bf16* out, int m, cudaStream_t st) {
    const int grid = (wg.n + 63) / 64;
    k_fq4_w4a8_32<false, true><<<grid, 128, 0, st>>>(
        xq, x_sc, x_gsum, reinterpret_cast<const uint8_t*>(wg.q), wg.meta,
        reinterpret_cast<const uint8_t*>(wu.q), wu.meta, out, m, wg.n, wg.k);
}

inline void fq4_w4a8_quant_x(const bf16* x, int8_t* xq, float* x_sc, float* x_gsum,
                             int m, int k, cudaStream_t st) {
    k_quant_x_fq4_eo<<<m, 256, 0, st>>>(x, xq, x_sc, x_gsum, m, k);
}

inline void fq4_w4a8_gemm_bf16(const FQ4& w, const int8_t* xq, const float* x_sc, const float* x_gsum,
                               bf16* out, int m, cudaStream_t st) {
    const int grid = ((m + 127) / 128) * ((w.n + 127) / 128);
    k_fq4_w4a8_128x128<false, false><<<grid, 512, kW4A8SmemBytes, st>>>(
        xq, x_sc, x_gsum, reinterpret_cast<const uint8_t*>(w.q), w.meta,
        nullptr, nullptr, out, m, w.n, w.k);
}

inline void fq4_w4a8_gemm_f32(const FQ4& w, const int8_t* xq, const float* x_sc, const float* x_gsum,
                              float* out, int m, cudaStream_t st) {
    const int grid = ((m + 127) / 128) * ((w.n + 127) / 128);
    k_fq4_w4a8_128x128<true, false><<<grid, 512, kW4A8SmemBytes, st>>>(
        xq, x_sc, x_gsum, reinterpret_cast<const uint8_t*>(w.q), w.meta,
        nullptr, nullptr, out, m, w.n, w.k);
}

inline void fq4_w4a8_glu_bf16(const FQ4& wg, const FQ4& wu, const int8_t* xq, const float* x_sc,
                              const float* x_gsum, bf16* out, int m, cudaStream_t st) {
    const int grid = ((m + 127) / 128) * ((wg.n + 63) / 64);
    k_fq4_w4a8_128x128<false, true><<<grid, 512, kW4A8SmemBytes, st>>>(
        xq, x_sc, x_gsum, reinterpret_cast<const uint8_t*>(wg.q), wg.meta,
        reinterpret_cast<const uint8_t*>(wu.q), wu.meta, out, m, wg.n, wg.k);
}

// ---------------------------------------------------------------------------
// 14. QAT-Native fractional_q4 (group_size = 32) Global NoPE KV Cache
//     Exact match to Meta Muse Glimmer 1.5 QAT spec (qat_quantization_spec.json):
//       span   = (high - low > 0) ? (high - low) : fabsf(high)
//       scale  = fp16(max(span / 15.0, 2^-24))
//       offset = fp16(low / scale)
//       q      = rtne(x / scale - offset).clamp(0, 15)
//       dequant= (q + offset) * scale
//     Layout per (slot, kh):
//       k_q4 / v_q4:           [kv_cap][nkv_l][32] uint16_t (64 B = 4 groups x 8 u16 = 128 nibbles)
//       k_q4_meta / v_q4_meta: [kv_cap][nkv_l][4]  __half2  (16 B = 4 groups x half2(scale, offset))
//     Total = 80 B/head vs 256 B/head BF16 (3.2x smaller -> 1M context fits on 2x24 GB!).
// ---------------------------------------------------------------------------
__device__ __forceinline__ void kv4_quant_store_warp(float val, uint16_t* dst_q, __half2* dst_m,
                                                     int warp, int lane) {
    const float lo = warp_min(val);
    const float hi = warp_max(val);
    const float span = (hi - lo > 0.f) ? (hi - lo) : fabsf(hi);
    const __half sc_h = __float2half_rn(fmaxf(span * (1.f / 15.f), 5.960464477539063e-8f));
    const float sc = __half2float(sc_h);
    const __half of_h = __float2half_rn(lo / sc);
    const float of = __half2float(of_h);
    const uint32_t q = (uint32_t)min(15, max(0, __float2int_rn(val / sc - of)));
    const uint32_t q2 = q | (__shfl_down_sync(0xffffffffu, q, 1) << 4);
    const uint32_t q4 = q2 | (__shfl_down_sync(0xffffffffu, q2, 2) << 8);
    if ((lane & 3) == 0) dst_q[warp * 8 + (lane >> 2)] = (uint16_t)(q4 & 0xFFFFu);
    if (lane == 0) dst_m[warp] = __halves2half2(sc_h, of_h);
}

__global__ void __launch_bounds__(128) k_attn_prep_q4_d128(
    const float* __restrict__ proj, int qkvg_ld,
    int nq_l, int nkv_l, int pos0, const int* __restrict__ d_pos, int m,
    float rms_eps, float qk_scale,
    bf16* __restrict__ q_buf,
    uint16_t* __restrict__ k_q4, __half2* __restrict__ k_meta,
    uint16_t* __restrict__ v_q4, __half2* __restrict__ v_meta,
    const int* __restrict__ page_table) {
    const int mi = blockIdx.x;
    const int h_idx = blockIdx.y;
    const int d = threadIdx.x;  // 0..127 = warp*32 + lane
    const int warp = d >> 5;
    const int lane = d & 31;
    const int pos = (d_pos ? *d_pos : pos0) + mi;
    const float* row = proj + (size_t)mi * qkvg_ld;

    if (h_idx < nq_l) {
        float val = row[h_idx * 128 + d];
        float r = rsqrtf(block_sum_f(val * val) / 128.f + rms_eps);
        q_buf[((size_t)mi * nq_l + h_idx) * 128 + d] = __float2bfloat16(val * r * qk_scale);
    } else {
        const int kh = h_idx - nq_l;
        const int k_off = (2 * nq_l + kh) * 128;
        const int v_off = (2 * nq_l + nkv_l + kh) * 128;
        float kval = row[k_off + d];
        float r = rsqrtf(block_sum_f(kval * kval) / 128.f + rms_eps);
        kval *= r;
        const size_t phys_row = page_table
            ? ((size_t)page_table[pos >> kKvPageShift] * kKvPageSize + (pos & kKvPageMask))
            : (size_t)pos;
        const size_t head_idx = phys_row * nkv_l + kh;
        kv4_quant_store_warp(kval, k_q4 + head_idx * 32, k_meta + head_idx * 4, warp, lane);
        kv4_quant_store_warp(row[v_off + d], v_q4 + head_idx * 32, v_meta + head_idx * 4, warp, lane);
    }
}

inline void attn_prep_q4_d128(const float* proj, int qkvg_ld, int nq_l, int nkv_l,
                              int pos0, int m, float rms_eps, float qk_scale,
                              bf16* q_buf, uint16_t* k_q4, __half2* k_meta,
                              uint16_t* v_q4, __half2* v_meta, cudaStream_t st,
                              const int* d_pos = nullptr, const int* page_table = nullptr) {
    dim3 grid(m, nq_l + nkv_l);
    k_attn_prep_q4_d128<<<grid, 128, 0, st>>>(proj, qkvg_ld, nq_l, nkv_l, pos0, d_pos, m,
                                              rms_eps, qk_scale, q_buf, k_q4, k_meta, v_q4, v_meta, page_table);
}

__global__ void __launch_bounds__(128) k_attn_dec_q4_d128(
    const bf16* __restrict__ q_buf,
    const uint16_t* __restrict__ k_q4, const __half2* __restrict__ k_meta,
    const uint16_t* __restrict__ v_q4, const __half2* __restrict__ v_meta,
    int nq_l, int nkv_l, int pos0, const int* __restrict__ d_pos, int n_splits,
    float* __restrict__ part_o, float* __restrict__ part_ml,
    const int* __restrict__ page_table) {
    const int qh = blockIdx.x;
    const int sp = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;  // group 0..3

    const int qpos = d_pos ? *d_pos : pos0;
    const int total_k = qpos + 1;
    const int active_splits = min(n_splits, max(1, (total_k + 63) >> 6));
    const size_t ml_idx = ((size_t)qh * n_splits + sp) * 2;
    if (sp >= active_splits) return;

    const int per = (total_k + active_splits - 1) / active_splits;
    const int sb = sp * per;
    const int se = min(total_k, sb + per);
    float* po = part_o + ((size_t)qh * n_splits + sp) * 128;
    if (sb >= se) {
        if (threadIdx.x == 0) { part_ml[ml_idx] = -FLT_MAX; part_ml[ml_idx + 1] = 0.f; }
        return;
    }

    const int kh = qh / (nq_l / nkv_l);
    const uint2 qraw = *reinterpret_cast<const uint2*>(q_buf + (size_t)qh * 128 + lane * 4);
    const bf162* qp = reinterpret_cast<const bf162*>(&qraw);
    const float2 q01 = __bfloat1622float2(qp[0]);
    const float2 q23 = __bfloat1622float2(qp[1]);

    constexpr float kScale = 0.08838834764831845f;
    float mx = -FLT_MAX, l = 0.f;
    float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;

    for (int k = sb + warp; k < se; k += 4) {
        const size_t phys_row = page_table
            ? ((size_t)page_table[k >> kKvPageShift] * kKvPageSize + (k & kKvPageMask))
            : (size_t)k;
        const size_t hi = phys_row * nkv_l + kh;
        const uint32_t kp = (uint32_t)__ldg(k_q4 + hi * 32 + lane);
        const float2 km = __half22float2(__ldg(k_meta + hi * 4 + g));
        const float ksc = km.x, kos = km.x * km.y;
        const float k0 = fmaf((float)(kp & 0xFu), ksc, kos);
        const float k1 = fmaf((float)((kp >> 4) & 0xFu), ksc, kos);
        const float k2 = fmaf((float)((kp >> 8) & 0xFu), ksc, kos);
        const float k3 = fmaf((float)((kp >> 12) & 0xFu), ksc, kos);
        float dot = q01.x * k0 + q01.y * k1 + q23.x * k2 + q23.y * k3;
        dot = warp_sum(dot) * kScale;

        const float mn = fmaxf(mx, dot);
        const float fa = (mx == -FLT_MAX) ? 0.f : __expf(mx - mn);
        const float fp = __expf(dot - mn);
        l = l * fa + fp;

        const uint32_t vp = (uint32_t)__ldg(v_q4 + hi * 32 + lane);
        const float2 vm = __half22float2(__ldg(v_meta + hi * 4 + g));
        const float vsc = vm.x, vos = vm.x * vm.y;
        o0 = o0 * fa + fp * fmaf((float)(vp & 0xFu), vsc, vos);
        o1 = o1 * fa + fp * fmaf((float)((vp >> 4) & 0xFu), vsc, vos);
        o2 = o2 * fa + fp * fmaf((float)((vp >> 8) & 0xFu), vsc, vos);
        o3 = o3 * fa + fp * fmaf((float)((vp >> 12) & 0xFu), vsc, vos);
        mx = mn;
    }

    __shared__ float sm[4], sl[4], so[4][128];
    if (lane == 0) { sm[warp] = mx; sl[warp] = l; }
    so[warp][lane * 4 + 0] = o0;
    so[warp][lane * 4 + 1] = o1;
    so[warp][lane * 4 + 2] = o2;
    so[warp][lane * 4 + 3] = o3;
    __syncthreads();

    const int d = threadIdx.x;
    const float M = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    float L = 0.f, acc = 0.f;
#pragma unroll
    for (int w = 0; w < 4; w++) {
        if (sl[w] > 0.f) {
            float f = __expf(sm[w] - M);
            L += sl[w] * f;
            acc += so[w][d] * f;
        }
    }
    po[d] = acc;
    if (d == 0) { part_ml[ml_idx] = M; part_ml[ml_idx + 1] = L; }
}

template <int MT_WARP>
__global__ void __launch_bounds__(256) k_attn_verify_q4_d128(
    const bf16* __restrict__ q_buf,
    const uint16_t* __restrict__ k_q4, const __half2* __restrict__ k_meta,
    const uint16_t* __restrict__ v_q4, const __half2* __restrict__ v_meta,
    int nq_l, int nkv_l, int pos0, const int* __restrict__ d_pos, int m, int n_splits,
    float* __restrict__ part_o, float* __restrict__ part_ml,
    const int* __restrict__ page_table) {
    const int qh = blockIdx.x;
    const int sp = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int p0 = d_pos ? *d_pos : pos0;
    const int total_k = p0 + m;
    const int active_splits = min(n_splits, max(1, (total_k + 63) >> 6));
    if (sp >= active_splits) return;

    const int per = (total_k + active_splits - 1) / active_splits;
    const int sb = sp * per;
    const int se = min(total_k, sb + per);
    const int kh = qh / (nq_l / nkv_l);

    __shared__ __align__(16) bf16 sk[32][128];
    __shared__ __align__(16) bf16 sv[32][128];

    float2 q01[MT_WARP], q23[MT_WARP];
    float mx[MT_WARP], ls[MT_WARP];
    float o0[MT_WARP], o1[MT_WARP], o2[MT_WARP], o3[MT_WARP];
    int qpos_a[MT_WARP];
    bool act[MT_WARP];

#pragma unroll
    for (int u = 0; u < MT_WARP; u++) {
        const int mi = warp + u * 8;
        act[u] = (mi < m);
        mx[u] = -FLT_MAX; ls[u] = 0.f;
        o0[u] = o1[u] = o2[u] = o3[u] = 0.f;
        qpos_a[u] = p0 + mi;
        if (act[u]) {
            const uint2 qraw = *reinterpret_cast<const uint2*>(q_buf + ((size_t)mi * nq_l + qh) * 128 + lane * 4);
            const bf162* qp = reinterpret_cast<const bf162*>(&qraw);
            q01[u] = __bfloat1622float2(qp[0]);
            q23[u] = __bfloat1622float2(qp[1]);
        } else {
            q01[u] = q23[u] = make_float2(0.f, 0.f);
        }
    }

    constexpr float kScale = 0.08838834764831845f;
    for (int k0 = sb; k0 < se; k0 += 32) {
        const int tend = min(32, se - k0);
        for (int idx = tid; idx < tend * 32; idx += 256) {
            const int r = idx >> 5;
            const int l = idx & 31;
            const int g = l >> 3;
            const int k = k0 + r;
            const size_t phys_row = page_table
                ? ((size_t)page_table[k >> kKvPageShift] * kKvPageSize + (k & kKvPageMask))
                : (size_t)k;
            const size_t hi = phys_row * nkv_l + kh;
            const uint32_t kp = (uint32_t)__ldg(k_q4 + hi * 32 + l);
            const float2 km = __half22float2(__ldg(k_meta + hi * 4 + g));
            const float ksc = km.x, kos = km.x * km.y;
            bf162 k01 = __floats2bfloat162_rn(fmaf((float)(kp & 15u), ksc, kos),
                                              fmaf((float)((kp >> 4) & 15u), ksc, kos));
            bf162 k23 = __floats2bfloat162_rn(fmaf((float)((kp >> 8) & 15u), ksc, kos),
                                              fmaf((float)((kp >> 12) & 15u), ksc, kos));
            *reinterpret_cast<bf162*>(&sk[r][l * 4])     = k01;
            *reinterpret_cast<bf162*>(&sk[r][l * 4 + 2]) = k23;

            const uint32_t vp = (uint32_t)__ldg(v_q4 + hi * 32 + l);
            const float2 vm = __half22float2(__ldg(v_meta + hi * 4 + g));
            const float vsc = vm.x, vos = vm.x * vm.y;
            bf162 v01 = __floats2bfloat162_rn(fmaf((float)(vp & 15u), vsc, vos),
                                              fmaf((float)((vp >> 4) & 15u), vsc, vos));
            bf162 v23 = __floats2bfloat162_rn(fmaf((float)((vp >> 8) & 15u), vsc, vos),
                                              fmaf((float)((vp >> 12) & 15u), vsc, vos));
            *reinterpret_cast<bf162*>(&sv[r][l * 4])     = v01;
            *reinterpret_cast<bf162*>(&sv[r][l * 4 + 2]) = v23;
        }
        __syncthreads();

        for (int r = 0; r < tend; r++) {
            const int k = k0 + r;
            const uint2 kraw = *reinterpret_cast<const uint2*>(&sk[r][lane * 4]);
            const bf162* kp = reinterpret_cast<const bf162*>(&kraw);
            const float2 k01 = __bfloat1622float2(kp[0]);
            const float2 k23 = __bfloat1622float2(kp[1]);
            const uint2 vraw = *reinterpret_cast<const uint2*>(&sv[r][lane * 4]);
            const bf162* vp = reinterpret_cast<const bf162*>(&vraw);
            const float2 v01 = __bfloat1622float2(vp[0]);
            const float2 v23 = __bfloat1622float2(vp[1]);
#pragma unroll
            for (int u = 0; u < MT_WARP; u++) {
                if (act[u] && k <= qpos_a[u]) {
                    float dot = q01[u].x * k01.x + q01[u].y * k01.y + q23[u].x * k23.x + q23[u].y * k23.y;
                    dot = warp_sum(dot) * kScale;
                    float mn = fmaxf(mx[u], dot);
                    float fa = (mx[u] == -FLT_MAX) ? 0.f : __expf(mx[u] - mn);
                    float fp = __expf(dot - mn);
                    ls[u] = ls[u] * fa + fp;
                    o0[u] = o0[u] * fa + fp * v01.x;
                    o1[u] = o1[u] * fa + fp * v01.y;
                    o2[u] = o2[u] * fa + fp * v23.x;
                    o3[u] = o3[u] * fa + fp * v23.y;
                    mx[u] = mn;
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int u = 0; u < MT_WARP; u++) {
        if (act[u]) {
            const int mi = warp + u * 8;
            float* po = part_o + (((size_t)mi * nq_l + qh) * n_splits + sp) * 128;
            po[lane * 4 + 0] = o0[u];
            po[lane * 4 + 1] = o1[u];
            po[lane * 4 + 2] = o2[u];
            po[lane * 4 + 3] = o3[u];
            if (lane == 0) {
                const size_t ml_idx = (((size_t)mi * nq_l + qh) * n_splits + sp) * 2;
                part_ml[ml_idx] = mx[u];
                part_ml[ml_idx + 1] = ls[u];
            }
        }
    }
}

inline void attn_dec_q4_d128(const bf16* q_buf,
                             const uint16_t* k_q4, const __half2* k_meta,
                             const uint16_t* v_q4, const __half2* v_meta,
                             const float* proj, int qkvg_ld,
                             int nq_l, int nkv_l, int pos0, int m, int swa_win,
                             float* part_o, float* part_ml, bf16* out, cudaStream_t st,
                             const int* d_pos = nullptr, const int* page_table = nullptr) {
    int n_splits = kDecAttnMaxSplits;
    if (!d_pos) {
        n_splits = (pos0 + m + 63) / 64;
        if (n_splits < 1) n_splits = 1;
        if (n_splits > kDecAttnMaxSplits) n_splits = kDecAttnMaxSplits;
    }
    if (m == 1) {
        dim3 g1(nq_l, 1, n_splits);
        k_attn_dec_q4_d128<<<g1, 128, 0, st>>>(q_buf, k_q4, k_meta, v_q4, v_meta,
                                               nq_l, nkv_l, pos0, d_pos, n_splits, part_o, part_ml, page_table);
    } else if (m <= 8) {
        dim3 g1(nq_l, n_splits);
        k_attn_verify_q4_d128<1><<<g1, 256, 0, st>>>(q_buf, k_q4, k_meta, v_q4, v_meta,
                                                     nq_l, nkv_l, pos0, d_pos, m, n_splits, part_o, part_ml, page_table);
    } else {
        dim3 g1(nq_l, n_splits);
        k_attn_verify_q4_d128<2><<<g1, 256, 0, st>>>(q_buf, k_q4, k_meta, v_q4, v_meta,
                                                     nq_l, nkv_l, pos0, d_pos, m, n_splits, part_o, part_ml, page_table);
    }
    dim3 g2(nq_l, m);
    k_attn_dec_comb_gate_d128<<<g2, 128, 0, st>>>(part_o, part_ml, proj, qkvg_ld, nq_l,
                                                  pos0, d_pos, m, false, swa_win, n_splits, out);
}

__global__ void __launch_bounds__(128) k_attn_prefill_q4_d128(
    const bf16* __restrict__ q_buf,
    const uint16_t* __restrict__ k_q4, const __half2* __restrict__ k_meta,
    const uint16_t* __restrict__ v_q4, const __half2* __restrict__ v_meta,
    const float* __restrict__ proj, int qkvg_ld,
    int nq_l, int nkv_l, int pos0, int m, bf16* __restrict__ out,
    const int* __restrict__ page_table) {
    const int qh = blockIdx.x;
    const int q_blk = blockIdx.y * 64;
    if (q_blk >= m) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_lane = lane >> 2;
    const int tq = lane & 3;
    const int kh = qh / (nq_l / nkv_l);

    constexpr int kQs = 136;
    constexpr int kKs = 136;
    constexpr int kVs = 40;
    __shared__ __align__(16) bf16 sQ[64][kQs];
    __shared__ __align__(16) union {
        bf16 sK[32][kKs];
        bf16 sVt[128][kVs];
    } kv_sm;

    for (int idx = tid; idx < 64 * 16; idx += 128) {
        const int r = idx >> 4;
        const int c = (idx & 15) << 3;
        const int mi = q_blk + r;
        uint4 v = (mi < m) ? *reinterpret_cast<const uint4*>(q_buf + ((size_t)mi * nq_l + qh) * 128 + c)
                           : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sQ[r][c]) = v;
    }

    const int k_end = pos0 + min(m, q_blk + 64);
    const int mi0 = q_blk + warp * 16 + g_lane;
    const int mi1 = mi0 + 8;
    const int qpos0 = pos0 + mi0;
    const int qpos1 = pos0 + mi1;

    float mx0 = -FLT_MAX, mx1 = -FLT_MAX;
    float l0 = 0.f, l1 = 0.f;
    float O[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; nt++)
        O[nt][0] = O[nt][1] = O[nt][2] = O[nt][3] = 0.f;

    constexpr float kScale = 0.08838834764831845f;

    for (int k0 = 0; k0 < k_end; k0 += 32) {
        const int tend = min(32, k_end - k0);
        const size_t glb_tile_base = page_table
            ? ((size_t)page_table[k0 >> kKvPageShift] * kKvPageSize + (k0 & kKvPageMask))
            : (size_t)k0;
        for (int idx = tid; idx < 32 * 32; idx += 128) {
            const int r = idx >> 5;
            const int l = idx & 31;
            bf162 b01 = __floats2bfloat162_rn(0.f, 0.f);
            bf162 b23 = __floats2bfloat162_rn(0.f, 0.f);
            if (r < tend) {
                const size_t hi = (glb_tile_base + r) * nkv_l + kh;
                const uint32_t kp = (uint32_t)__ldg(k_q4 + hi * 32 + l);
                const float2 km = __half22float2(__ldg(k_meta + hi * 4 + (l >> 3)));
                const float ksc = km.x, kos = km.x * km.y;
                b01 = __floats2bfloat162_rn(fmaf((float)(kp & 15u), ksc, kos),
                                            fmaf((float)((kp >> 4) & 15u), ksc, kos));
                b23 = __floats2bfloat162_rn(fmaf((float)((kp >> 8) & 15u), ksc, kos),
                                            fmaf((float)((kp >> 12) & 15u), ksc, kos));
            }
            *reinterpret_cast<bf162*>(&kv_sm.sK[r][l * 4])     = b01;
            *reinterpret_cast<bf162*>(&kv_sm.sK[r][l * 4 + 2]) = b23;
        }
        __syncthreads();

        float S[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
            S[nt][0] = S[nt][1] = S[nt][2] = S[nt][3] = 0.f;

#pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            const bf16* qa0 = &sQ[warp * 16 + g_lane][kk + 2 * tq];
            const bf16* qa1 = &sQ[warp * 16 + g_lane + 8][kk + 2 * tq];
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(qa0);
            a[1] = *reinterpret_cast<const uint32_t*>(qa1);
            a[2] = *reinterpret_cast<const uint32_t*>(qa0 + 8);
            a[3] = *reinterpret_cast<const uint32_t*>(qa1 + 8);
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                const bf16* kr = &kv_sm.sK[nt * 8 + g_lane][kk + 2 * tq];
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(kr);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(kr + 8);
                mma_m16n8k16_bf16(S[nt], a, b0, b1);
            }
        }
        __syncthreads();

        for (int idx = tid; idx < 32 * 32; idx += 128) {
            const int r = idx >> 5;
            const int l = idx & 31;
            bf16 v0 = __float2bfloat16(0.f), v1 = v0, v2 = v0, v3 = v0;
            if (r < tend) {
                const size_t hi = (glb_tile_base + r) * nkv_l + kh;
                const uint32_t vp = (uint32_t)__ldg(v_q4 + hi * 32 + l);
                const float2 vm = __half22float2(__ldg(v_meta + hi * 4 + (l >> 3)));
                const float vsc = vm.x, vos = vm.x * vm.y;
                v0 = __float2bfloat16(fmaf((float)(vp & 15u), vsc, vos));
                v1 = __float2bfloat16(fmaf((float)((vp >> 4) & 15u), vsc, vos));
                v2 = __float2bfloat16(fmaf((float)((vp >> 8) & 15u), vsc, vos));
                v3 = __float2bfloat16(fmaf((float)((vp >> 12) & 15u), vsc, vos));
            }
            kv_sm.sVt[l * 4 + 0][r] = v0;
            kv_sm.sVt[l * 4 + 1][r] = v1;
            kv_sm.sVt[l * 4 + 2][r] = v2;
            kv_sm.sVt[l * 4 + 3][r] = v3;
        }

        float row_m0 = mx0, row_m1 = mx1;
#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            const int c0 = nt * 8 + 2 * tq;
            const int c1 = c0 + 1;
            const int k_c0 = k0 + c0;
            const int k_c1 = k0 + c1;
            S[nt][0] = ((c0 < tend) && (k_c0 <= qpos0)) ? (S[nt][0] * kScale) : -FLT_MAX;
            S[nt][1] = ((c1 < tend) && (k_c1 <= qpos0)) ? (S[nt][1] * kScale) : -FLT_MAX;
            S[nt][2] = ((c0 < tend) && (k_c0 <= qpos1)) ? (S[nt][2] * kScale) : -FLT_MAX;
            S[nt][3] = ((c1 < tend) && (k_c1 <= qpos1)) ? (S[nt][3] * kScale) : -FLT_MAX;
            row_m0 = fmaxf(row_m0, fmaxf(S[nt][0], S[nt][1]));
            row_m1 = fmaxf(row_m1, fmaxf(S[nt][2], S[nt][3]));
        }
        row_m0 = fmaxf(row_m0, __shfl_xor_sync(0xffffffffu, row_m0, 1));
        row_m0 = fmaxf(row_m0, __shfl_xor_sync(0xffffffffu, row_m0, 2));
        row_m1 = fmaxf(row_m1, __shfl_xor_sync(0xffffffffu, row_m1, 1));
        row_m1 = fmaxf(row_m1, __shfl_xor_sync(0xffffffffu, row_m1, 2));

        const float fa0 = (mx0 == -FLT_MAX) ? 0.f : __expf(mx0 - row_m0);
        const float fa1 = (mx1 == -FLT_MAX) ? 0.f : __expf(mx1 - row_m1);
        l0 *= fa0; l1 *= fa1;
#pragma unroll
        for (int nt = 0; nt < 16; nt++) {
            O[nt][0] *= fa0; O[nt][1] *= fa0;
            O[nt][2] *= fa1; O[nt][3] *= fa1;
        }

        float sum0 = 0.f, sum1 = 0.f;
        uint32_t P[2][4];
#pragma unroll
        for (int kt = 0; kt < 2; kt++) {
            const int nt0 = kt * 2, nt1 = kt * 2 + 1;
            float p00 = (S[nt0][0] == -FLT_MAX) ? 0.f : __expf(S[nt0][0] - row_m0);
            float p01 = (S[nt0][1] == -FLT_MAX) ? 0.f : __expf(S[nt0][1] - row_m0);
            float p02 = (S[nt0][2] == -FLT_MAX) ? 0.f : __expf(S[nt0][2] - row_m1);
            float p03 = (S[nt0][3] == -FLT_MAX) ? 0.f : __expf(S[nt0][3] - row_m1);
            float p10 = (S[nt1][0] == -FLT_MAX) ? 0.f : __expf(S[nt1][0] - row_m0);
            float p11 = (S[nt1][1] == -FLT_MAX) ? 0.f : __expf(S[nt1][1] - row_m0);
            float p12 = (S[nt1][2] == -FLT_MAX) ? 0.f : __expf(S[nt1][2] - row_m1);
            float p13 = (S[nt1][3] == -FLT_MAX) ? 0.f : __expf(S[nt1][3] - row_m1);
            sum0 += p00 + p01 + p10 + p11;
            sum1 += p02 + p03 + p12 + p13;
            bf162 b0 = __floats2bfloat162_rn(p00, p01);
            bf162 b1 = __floats2bfloat162_rn(p02, p03);
            bf162 b2 = __floats2bfloat162_rn(p10, p11);
            bf162 b3 = __floats2bfloat162_rn(p12, p13);
            P[kt][0] = *reinterpret_cast<const uint32_t*>(&b0);
            P[kt][1] = *reinterpret_cast<const uint32_t*>(&b1);
            P[kt][2] = *reinterpret_cast<const uint32_t*>(&b2);
            P[kt][3] = *reinterpret_cast<const uint32_t*>(&b3);
        }
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
        l0 += sum0; l1 += sum1;
        mx0 = row_m0; mx1 = row_m1;

        __syncthreads();

#pragma unroll
        for (int kt = 0; kt < 2; kt++) {
            const int col = kt * 16 + 2 * tq;
#pragma unroll
            for (int nt = 0; nt < 16; nt++) {
                const bf16* vr = &kv_sm.sVt[nt * 8 + g_lane][col];
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(vr);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(vr + 8);
                mma_m16n8k16_bf16(O[nt], P[kt], b0, b1);
            }
        }
        __syncthreads();
    }

    const float inv_l0 = (l0 > 0.f) ? (1.f / l0) : 0.f;
    const float inv_l1 = (l1 > 0.f) ? (1.f / l1) : 0.f;
    if (mi0 < m) {
        const float* gp0 = proj + (size_t)mi0 * qkvg_ld + (nq_l + qh) * 128;
        bf16* dst0 = out + (size_t)mi0 * (nq_l * 128) + qh * 128;
#pragma unroll
        for (int nt = 0; nt < 16; nt++) {
            const int d0 = nt * 8 + 2 * tq;
            float2 gv = *reinterpret_cast<const float2*>(gp0 + d0);
            *reinterpret_cast<bf162*>(dst0 + d0) = __floats2bfloat162_rn(
                O[nt][0] * inv_l0 * sigmoid_f(gv.x), O[nt][1] * inv_l0 * sigmoid_f(gv.y));
        }
    }
    if (mi1 < m) {
        const float* gp1 = proj + (size_t)mi1 * qkvg_ld + (nq_l + qh) * 128;
        bf16* dst1 = out + (size_t)mi1 * (nq_l * 128) + qh * 128;
#pragma unroll
        for (int nt = 0; nt < 16; nt++) {
            const int d0 = nt * 8 + 2 * tq;
            float2 gv = *reinterpret_cast<const float2*>(gp1 + d0);
            *reinterpret_cast<bf162*>(dst1 + d0) = __floats2bfloat162_rn(
                O[nt][2] * inv_l1 * sigmoid_f(gv.x), O[nt][3] * inv_l1 * sigmoid_f(gv.y));
        }
    }
}

inline void attn_prefill_q4_d128(const bf16* q_buf,
                                 const uint16_t* k_q4, const __half2* k_meta,
                                 const uint16_t* v_q4, const __half2* v_meta,
                                 const float* proj, int qkvg_ld,
                                 int nq_l, int nkv_l, int pos0, int m, bf16* out, cudaStream_t st,
                                 const int* page_table = nullptr) {
    dim3 grid(nq_l, (m + 63) / 64);
    k_attn_prefill_q4_d128<<<grid, 128, 0, st>>>(
        q_buf, k_q4, k_meta, v_q4, v_meta, proj, qkvg_ld, nq_l, nkv_l, pos0, m, out, page_table);
}

// ---------------------------------------------------------------------------
// 15. Multi-Slot Continuous Batching Kernels (B = 1..32 concurrent slots)
//     Each row mi in [0..B) addresses its own slot bargs->slot[mi] & bargs->pos[mi]:
//       - SWA-2048 layers: per-slot ring at slot * swa_cap + (pos % swa_cap)
//       - Global NoPE layers: paged pool via page_table[slot * max_pages + (pos >> 6)] * 64 + (pos & 63)
//     Fully device-driven (d_bargs) so static CUDA graphs work for every batch size B = 2..32!
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) k_attn_prep_batch_bf16(
    const float* __restrict__ proj, int qkvg_ld,
    int nq_l, int nkv_l, const BatchArgs* __restrict__ bargs,
    bool is_swa, int kv_cap, int max_pages, const int* __restrict__ page_table,
    float rms_eps, float qk_scale, const double* __restrict__ inv_freq,
    bf16* __restrict__ q_buf, bf16* __restrict__ k_cache, bf16* __restrict__ v_cache) {
    const int mi = blockIdx.x;
    const int h_idx = blockIdx.y;
    const int d = threadIdx.x;
    const int s = bargs->slot[mi];
    const int pos = bargs->pos[mi];
    const float* row = proj + (size_t)mi * qkvg_ld;

    __shared__ float sh[128];
    if (h_idx < nq_l) {
        float val = row[h_idx * 128 + d];
        float r = rsqrtf(block_sum_f(val * val) / 128.f + rms_eps);
        val = val * r * qk_scale;
        if (is_swa) {
            sh[d] = val;
            __syncthreads();
            const int pair = (d < 64) ? d : (d - 64);
            float sn, cs;
            sincosf((float)((double)pos * inv_freq[pair]), &sn, &cs);
            val = (d < 64) ? (sh[pair] * cs - sh[pair + 64] * sn)
                           : (sh[pair + 64] * cs + sh[pair] * sn);
        }
        q_buf[((size_t)mi * nq_l + h_idx) * 128 + d] = __float2bfloat16(val);
    } else {
        const int kh = h_idx - nq_l;
        const int k_off = (2 * nq_l + kh) * 128;
        const int v_off = (2 * nq_l + nkv_l + kh) * 128;
        float val = row[k_off + d];
        float r = rsqrtf(block_sum_f(val * val) / 128.f + rms_eps);
        val *= r;
        if (is_swa) {
            sh[d] = val;
            __syncthreads();
            const int pair = (d < 64) ? d : (d - 64);
            float sn, cs;
            sincosf((float)((double)pos * inv_freq[pair]), &sn, &cs);
            val = (d < 64) ? (sh[pair] * cs - sh[pair + 64] * sn)
                           : (sh[pair + 64] * cs + sh[pair] * sn);
        }
        const size_t phys_row = is_swa
            ? ((size_t)s * kv_cap + (size_t)(pos % kv_cap))
            : ((size_t)page_table[(size_t)s * max_pages + (pos >> kKvPageShift)] * kKvPageSize + (pos & kKvPageMask));
        const size_t dst_idx = (phys_row * nkv_l + kh) * 128 + d;
        k_cache[dst_idx] = __float2bfloat16(val);
        v_cache[dst_idx] = __float2bfloat16(row[v_off + d]);
    }
}

__global__ void __launch_bounds__(128) k_attn_prep_batch_q4(
    const float* __restrict__ proj, int qkvg_ld,
    int nq_l, int nkv_l, const BatchArgs* __restrict__ bargs,
    int max_pages, const int* __restrict__ page_table,
    float rms_eps, float qk_scale, bf16* __restrict__ q_buf,
    uint16_t* __restrict__ k_q4, __half2* __restrict__ k_meta,
    uint16_t* __restrict__ v_q4, __half2* __restrict__ v_meta) {
    const int mi = blockIdx.x;
    const int h_idx = blockIdx.y;
    const int d = threadIdx.x;
    const int warp = d >> 5;
    const int lane = d & 31;
    const int s = bargs->slot[mi];
    const int pos = bargs->pos[mi];
    const float* row = proj + (size_t)mi * qkvg_ld;

    if (h_idx < nq_l) {
        float val = row[h_idx * 128 + d];
        float r = rsqrtf(block_sum_f(val * val) / 128.f + rms_eps);
        q_buf[((size_t)mi * nq_l + h_idx) * 128 + d] = __float2bfloat16(val * r * qk_scale);
    } else {
        const int kh = h_idx - nq_l;
        const int k_off = (2 * nq_l + kh) * 128;
        const int v_off = (2 * nq_l + nkv_l + kh) * 128;
        float kval = row[k_off + d];
        float r = rsqrtf(block_sum_f(kval * kval) / 128.f + rms_eps);
        kval *= r;
        const size_t phys_row = (size_t)page_table[(size_t)s * max_pages + (pos >> kKvPageShift)] * kKvPageSize + (pos & kKvPageMask);
        const size_t hi = phys_row * nkv_l + kh;
        kv4_quant_store_warp(kval, k_q4 + hi * 32, k_meta + hi * 4, warp, lane);
        kv4_quant_store_warp(row[v_off + d], v_q4 + hi * 32, v_meta + hi * 4, warp, lane);
    }
}

__global__ void __launch_bounds__(128) k_attn_dec_batch_bf16(
    const bf16* __restrict__ q_buf,
    const bf16* __restrict__ k_cache, const bf16* __restrict__ v_cache,
    int nq_l, int nkv_l, const BatchArgs* __restrict__ bargs,
    bool is_swa, int swa_win, int kv_cap, int max_pages, const int* __restrict__ page_table,
    int n_splits, float* __restrict__ part_o, float* __restrict__ part_ml) {
    const int qh = blockIdx.x;
    const int mi = blockIdx.y;
    const int sp = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int s = bargs->slot[mi];
    const int qpos = bargs->pos[mi];
    const int k_hi = qpos + 1;
    const int k_lo = is_swa ? max(0, k_hi - swa_win) : 0;
    const int total_k = k_hi - k_lo;
    const int active_splits = min(n_splits, max(1, (total_k + 63) >> 6));
    if (sp >= active_splits) return;

    const int per = (total_k + active_splits - 1) / active_splits;
    const int sb = k_lo + sp * per;
    const int se = min(k_hi, sb + per);
    const size_t ml_idx = (((size_t)mi * nq_l + qh) * n_splits + sp) * 2;
    float* po = part_o + (((size_t)mi * nq_l + qh) * n_splits + sp) * 128;
    if (sb >= se) {
        if (threadIdx.x == 0) { part_ml[ml_idx] = -FLT_MAX; part_ml[ml_idx + 1] = 0.f; }
        return;
    }

    const int kh = qh / (nq_l / nkv_l);
    const size_t swa_off = (size_t)s * kv_cap;
    const int* pt = page_table ? (page_table + (size_t)s * max_pages) : nullptr;
    const uint2 qraw = *reinterpret_cast<const uint2*>(q_buf + ((size_t)mi * nq_l + qh) * 128 + lane * 4);
    const bf162* qp = reinterpret_cast<const bf162*>(&qraw);
    const float2 q01 = __bfloat1622float2(qp[0]);
    const float2 q23 = __bfloat1622float2(qp[1]);

    constexpr float kScale = 0.08838834764831845f;
    float mx = -FLT_MAX, l = 0.f;
    float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;

    for (int k = sb + warp; k < se; k += 4) {
        const size_t phys_row = is_swa
            ? (swa_off + (size_t)(k % kv_cap))
            : ((size_t)pt[k >> kKvPageShift] * kKvPageSize + (k & kKvPageMask));
        const size_t base = (phys_row * nkv_l + kh) * 128 + lane * 4;
        const uint2 kraw = *reinterpret_cast<const uint2*>(k_cache + base);
        const uint2 vraw = *reinterpret_cast<const uint2*>(v_cache + base);
        const bf162* kp = reinterpret_cast<const bf162*>(&kraw);
        const bf162* vp = reinterpret_cast<const bf162*>(&vraw);
        const float2 k01 = __bfloat1622float2(kp[0]);
        const float2 k23 = __bfloat1622float2(kp[1]);
        float dot = q01.x * k01.x + q01.y * k01.y + q23.x * k23.x + q23.y * k23.y;
        dot = warp_sum(dot) * kScale;

        const float mn = fmaxf(mx, dot);
        const float fa = (mx == -FLT_MAX) ? 0.f : __expf(mx - mn);
        const float fp = __expf(dot - mn);
        l = l * fa + fp;

        const float2 v01 = __bfloat1622float2(vp[0]);
        const float2 v23 = __bfloat1622float2(vp[1]);
        o0 = o0 * fa + fp * v01.x;
        o1 = o1 * fa + fp * v01.y;
        o2 = o2 * fa + fp * v23.x;
        o3 = o3 * fa + fp * v23.y;
        mx = mn;
    }

    __shared__ float sm[4], sl[4], so[4][128];
    if (lane == 0) { sm[warp] = mx; sl[warp] = l; }
    so[warp][lane * 4 + 0] = o0;
    so[warp][lane * 4 + 1] = o1;
    so[warp][lane * 4 + 2] = o2;
    so[warp][lane * 4 + 3] = o3;
    __syncthreads();

    const int d = threadIdx.x;
    const float M = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    float L = 0.f, acc = 0.f;
#pragma unroll
    for (int w = 0; w < 4; w++) {
        if (sl[w] > 0.f) {
            float f = __expf(sm[w] - M);
            L += sl[w] * f;
            acc += so[w][d] * f;
        }
    }
    po[d] = acc;
    if (d == 0) { part_ml[ml_idx] = M; part_ml[ml_idx + 1] = L; }
}

__global__ void __launch_bounds__(128) k_attn_dec_batch_q4(
    const bf16* __restrict__ q_buf,
    const uint16_t* __restrict__ k_q4, const __half2* __restrict__ k_meta,
    const uint16_t* __restrict__ v_q4, const __half2* __restrict__ v_meta,
    int nq_l, int nkv_l, const BatchArgs* __restrict__ bargs,
    int max_pages, const int* __restrict__ page_table,
    int n_splits, float* __restrict__ part_o, float* __restrict__ part_ml) {
    const int qh = blockIdx.x;
    const int mi = blockIdx.y;
    const int sp = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;

    const int s = bargs->slot[mi];
    const int total_k = bargs->pos[mi] + 1;
    const int active_splits = min(n_splits, max(1, (total_k + 63) >> 6));
    if (sp >= active_splits) return;

    const int per = (total_k + active_splits - 1) / active_splits;
    const int sb = sp * per;
    const int se = min(total_k, sb + per);
    const size_t ml_idx = (((size_t)mi * nq_l + qh) * n_splits + sp) * 2;
    float* po = part_o + (((size_t)mi * nq_l + qh) * n_splits + sp) * 128;
    if (sb >= se) {
        if (threadIdx.x == 0) { part_ml[ml_idx] = -FLT_MAX; part_ml[ml_idx + 1] = 0.f; }
        return;
    }

    const int kh = qh / (nq_l / nkv_l);
    const int* pt = page_table + (size_t)s * max_pages;
    const uint2 qraw = *reinterpret_cast<const uint2*>(q_buf + ((size_t)mi * nq_l + qh) * 128 + lane * 4);
    const bf162* qp = reinterpret_cast<const bf162*>(&qraw);
    const float2 q01 = __bfloat1622float2(qp[0]);
    const float2 q23 = __bfloat1622float2(qp[1]);

    constexpr float kScale = 0.08838834764831845f;
    float mx = -FLT_MAX, l = 0.f;
    float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;

    for (int k = sb + warp; k < se; k += 4) {
        const size_t phys_row = (size_t)pt[k >> kKvPageShift] * kKvPageSize + (k & kKvPageMask);
        const size_t hi = phys_row * nkv_l + kh;
        const uint32_t kp = (uint32_t)__ldg(k_q4 + hi * 32 + lane);
        const float2 km = __half22float2(__ldg(k_meta + hi * 4 + g));
        const float ksc = km.x, kos = km.x * km.y;
        const float k0 = fmaf((float)(kp & 15u), ksc, kos);
        const float k1 = fmaf((float)((kp >> 4) & 15u), ksc, kos);
        const float k2 = fmaf((float)((kp >> 8) & 15u), ksc, kos);
        const float k3 = fmaf((float)((kp >> 12) & 15u), ksc, kos);
        float dot = q01.x * k0 + q01.y * k1 + q23.x * k2 + q23.y * k3;
        dot = warp_sum(dot) * kScale;

        const float mn = fmaxf(mx, dot);
        const float fa = (mx == -FLT_MAX) ? 0.f : __expf(mx - mn);
        const float fp = __expf(dot - mn);
        l = l * fa + fp;

        const uint32_t vp = (uint32_t)__ldg(v_q4 + hi * 32 + lane);
        const float2 vm = __half22float2(__ldg(v_meta + hi * 4 + g));
        const float vsc = vm.x, vos = vm.x * vm.y;
        o0 = o0 * fa + fp * fmaf((float)(vp & 15u), vsc, vos);
        o1 = o1 * fa + fp * fmaf((float)((vp >> 4) & 15u), vsc, vos);
        o2 = o2 * fa + fp * fmaf((float)((vp >> 8) & 15u), vsc, vos);
        o3 = o3 * fa + fp * fmaf((float)((vp >> 12) & 15u), vsc, vos);
        mx = mn;
    }

    __shared__ float sm[4], sl[4], so[4][128];
    if (lane == 0) { sm[warp] = mx; sl[warp] = l; }
    so[warp][lane * 4 + 0] = o0;
    so[warp][lane * 4 + 1] = o1;
    so[warp][lane * 4 + 2] = o2;
    so[warp][lane * 4 + 3] = o3;
    __syncthreads();

    const int d = threadIdx.x;
    const float M = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    float L = 0.f, acc = 0.f;
#pragma unroll
    for (int w = 0; w < 4; w++) {
        if (sl[w] > 0.f) {
            float f = __expf(sm[w] - M);
            L += sl[w] * f;
            acc += so[w][d] * f;
        }
    }
    po[d] = acc;
    if (d == 0) { part_ml[ml_idx] = M; part_ml[ml_idx + 1] = L; }
}

__global__ void __launch_bounds__(128) k_attn_dec_comb_gate_batch_d128(
    const float* __restrict__ part_o, const float* __restrict__ part_ml,
    const float* __restrict__ proj, int qkvg_ld,
    int nq_l, const BatchArgs* __restrict__ bargs,
    bool is_swa, int swa_win, int n_splits, bf16* __restrict__ out) {
    const int qh = blockIdx.x;
    const int mi = blockIdx.y;
    const int d = threadIdx.x;

    const int k_hi = bargs->pos[mi] + 1;
    const int k_lo = is_swa ? max(0, k_hi - swa_win) : 0;
    const int active_splits = min(n_splits, max(1, (k_hi - k_lo + 63) >> 6));

    const float* ml = part_ml + ((size_t)mi * nq_l + qh) * n_splits * 2;
    const float* po = part_o + ((size_t)mi * nq_l + qh) * n_splits * 128;

    float M = -FLT_MAX;
    for (int s = 0; s < active_splits; s++) {
        if (ml[s * 2 + 1] > 0.f) M = fmaxf(M, ml[s * 2]);
    }
    float L = 0.f, acc = 0.f;
    for (int s = 0; s < active_splits; s++) {
        const float ls = ml[s * 2 + 1];
        if (ls > 0.f) {
            const float f = __expf(ml[s * 2] - M);
            L += ls * f;
            acc += po[(size_t)s * 128 + d] * f;
        }
    }
    const float attn_v = (L > 0.f) ? (acc / L) : 0.f;
    const float gate_v = proj[(size_t)mi * qkvg_ld + (nq_l + qh) * 128 + d];
    out[(size_t)mi * (nq_l * 128) + qh * 128 + d] = __float2bfloat16(attn_v * sigmoid_f(gate_v));
}

inline void attn_prep_batch_bf16(const float* proj, int qkvg_ld, int nq_l, int nkv_l,
                                 const BatchArgs* d_bargs, int B, bool is_swa, int kv_cap,
                                 int max_pages, const int* page_table, float rms_eps, float qk_scale,
                                 const double* inv_freq, bf16* q_buf, bf16* k_cache, bf16* v_cache,
                                 cudaStream_t st) {
    dim3 grid(B, nq_l + nkv_l);
    k_attn_prep_batch_bf16<<<grid, 128, 0, st>>>(
        proj, qkvg_ld, nq_l, nkv_l, d_bargs, is_swa, kv_cap, max_pages, page_table,
        rms_eps, qk_scale, inv_freq, q_buf, k_cache, v_cache);
}

inline void attn_prep_batch_q4(const float* proj, int qkvg_ld, int nq_l, int nkv_l,
                               const BatchArgs* d_bargs, int B, int max_pages, const int* page_table,
                               float rms_eps, float qk_scale, bf16* q_buf,
                               uint16_t* k_q4, __half2* k_meta, uint16_t* v_q4, __half2* v_meta,
                               cudaStream_t st) {
    dim3 grid(B, nq_l + nkv_l);
    k_attn_prep_batch_q4<<<grid, 128, 0, st>>>(
        proj, qkvg_ld, nq_l, nkv_l, d_bargs, max_pages, page_table,
        rms_eps, qk_scale, q_buf, k_q4, k_meta, v_q4, v_meta);
}

// Exp 6e: Tensor Core (mma_m16n8k16) GQA-16 Shared-KV Batched Decode Attention (BF16 KV)
// Glimmer 1.5 has nq=32, nkv=2 -> GQA-16 (nq_l=16, nkv_l=1 on TP2; 32/2 on TP1).
// All 16 Q heads fill M=16 of mma_m16n8k16 at 100% utilization with 16x less KV HBM reads!
// 1 CTA per (kh, mi, sp), 4 warps = 128 threads, 64 KV rows/iter (16 KV rows/warp), 0 spills.
__global__ void __launch_bounds__(128) k_attn_dec_gqa16_mma_bf16(
    const bf16* __restrict__ q_buf,
    const bf16* __restrict__ k_cache,
    const bf16* __restrict__ v_cache,
    int nq_l, int nkv_l, const BatchArgs* __restrict__ bargs,
    bool is_swa, int swa_win, int kv_cap,
    int max_pages, const int* __restrict__ page_table,
    int n_splits, float* __restrict__ part_o, float* __restrict__ part_ml) {
    const int kh = blockIdx.x;
    const int mi = blockIdx.y;
    const int sp = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;
    const int g_lane = lane >> 2; // 0..7 (rows g_lane and g_lane+8 = all 16 Q heads!)
    const int tq = lane & 3;      // 0..3

    const int s = bargs->slot[mi];
    const int qpos = bargs->pos[mi];
    const int k_hi = qpos + 1;
    const int k_lo = is_swa ? max(0, k_hi - swa_win) : 0;
    const int total_k = k_hi - k_lo;
    const int active_splits = min(n_splits, max(1, (total_k + 63) >> 6));
    if (sp >= active_splits) return;

    const int per = (total_k + active_splits - 1) / active_splits;
    const int sb = k_lo + sp * per;
    const int se = min(k_hi, sb + per);
    if (sb >= se) {
        if (tid < 16) {
            const int qh = kh * 16 + tid;
            const size_t ml_idx = (((size_t)mi * nq_l + qh) * n_splits + sp) * 2;
            part_ml[ml_idx] = -FLT_MAX;
            part_ml[ml_idx + 1] = 0.f;
        }
        return;
    }

    const size_t swa_off = (size_t)s * kv_cap;
    const int* pt = page_table ? (page_table + (size_t)s * max_pages) : nullptr;

    __shared__ __align__(16) bf16 sQ[16][128];
    __shared__ union {
        bf16 sK[64][136];
        bf16 sVt[128][68];
        float sO[4][8][128];
    } smem;
    __shared__ uint32_t s_row[64];
    __shared__ float sm[4][16];
    __shared__ float sl[4][16];

    // Load all 16 Q heads [16][128] -> sQ (256 uint4 = 2 per thread, coalesced!)
    const bf16* q_base = q_buf + ((size_t)mi * nq_l + kh * 16) * 128;
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int idx = tid + i * 128;
        const int q = idx >> 4;
        const int c = (idx & 15) << 3;
        *reinterpret_cast<uint4*>(&sQ[q][c]) = *reinterpret_cast<const uint4*>(q_base + q * 128 + c);
    }

    constexpr float kScale = 0.08838834764831845f;
    float mx0 = -FLT_MAX, mx1 = -FLT_MAX;
    float l0 = 0.f, l1 = 0.f;
    float O[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; nt++)
        O[nt][0] = O[nt][1] = O[nt][2] = O[nt][3] = 0.f;

    const int ld_r0 = tid >> 4;        // 0..7
    const int ld_c = (tid & 15) << 3;  // 0..120 (8 bf16 = 1 uint4)
    const int w_r0 = warp * 16;

    for (int k0 = sb; k0 < se; k0 += 64) {
        const int tend = min(64, se - k0);
        const int w_tend = max(0, min(16, tend - w_r0));

        // 0. Compute 64 physical row indices once in SMEM (zero registers, zero redundant modulo!)
        if (tid < tend) {
            const int k = k0 + tid;
            const size_t phys_row = is_swa
                ? (swa_off + (size_t)(k % kv_cap))
                : ((size_t)pt[k >> kKvPageShift] * kKvPageSize + (k & kKvPageMask));
            s_row[tid] = (uint32_t)(phys_row * nkv_l + kh);
        }
        __syncthreads();

        // 1. Cooperative coalesced load of up to 64 K rows -> smem.sK[64][136]
#pragma unroll
        for (int u = 0; u < 8; u++) {
            const int r = ld_r0 + u * 8;
            if (r < tend) {
                const size_t off = (size_t)s_row[r] * 128 + ld_c;
                *reinterpret_cast<uint4*>(&smem.sK[r][ld_c]) = *reinterpret_cast<const uint4*>(k_cache + off);
            }
        }
        __syncthreads();

        // 2. Tensor Core S = Q[16x128] @ K_warp[16x128]^T
        float S[2][4];
        if (w_tend > 0) {
            S[0][0] = S[0][1] = S[0][2] = S[0][3] = 0.f;
            S[1][0] = S[1][1] = S[1][2] = S[1][3] = 0.f;
#pragma unroll
            for (int kk = 0; kk < 8; kk++) {
                const bf16* qa0 = &sQ[g_lane][kk * 16 + 2 * tq];
                const bf16* qa1 = &sQ[g_lane + 8][kk * 16 + 2 * tq];
                uint32_t a[4];
                a[0] = *reinterpret_cast<const uint32_t*>(qa0);
                a[1] = *reinterpret_cast<const uint32_t*>(qa1);
                a[2] = *reinterpret_cast<const uint32_t*>(qa0 + 8);
                a[3] = *reinterpret_cast<const uint32_t*>(qa1 + 8);

                const bf16* kr0 = &smem.sK[w_r0 + g_lane][kk * 16 + 2 * tq];
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(kr0);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(kr0 + 8);
                mma_m16n8k16_bf16(S[0], a, b0, b1);

                const bf16* kr1 = &smem.sK[w_r0 + 8 + g_lane][kk * 16 + 2 * tq];
                b0 = *reinterpret_cast<const uint32_t*>(kr1);
                b1 = *reinterpret_cast<const uint32_t*>(kr1 + 8);
                mma_m16n8k16_bf16(S[1], a, b0, b1);
            }
        }
        __syncthreads();

        // 3. Cooperative coalesced load of 64 V rows transposed -> smem.sVt[128][68]
#pragma unroll
        for (int u = 0; u < 8; u++) {
            const int r = ld_r0 + u * 8;
            if (r < tend) {
                const size_t off = (size_t)s_row[r] * 128 + ld_c;
                const uint4 vraw = *reinterpret_cast<const uint4*>(v_cache + off);
                const bf16* vp = reinterpret_cast<const bf16*>(&vraw);
#pragma unroll
                for (int j = 0; j < 8; j++) smem.sVt[ld_c + j][r] = vp[j];
            } else {
                const bf16 z = __float2bfloat16(0.f);
#pragma unroll
                for (int j = 0; j < 8; j++) smem.sVt[ld_c + j][r] = z;
            }
        }

        // Overlap online softmax over 16 scores (both head halves 0..7 and 8..15) before __syncthreads()!
        uint32_t P[4] = {0u, 0u, 0u, 0u};
        if (w_tend > 0) {
            const int c0 = 2 * tq;
            const float s00 = (c0     < w_tend) ? (S[0][0] * kScale) : -FLT_MAX;
            const float s01 = (c0 + 1 < w_tend) ? (S[0][1] * kScale) : -FLT_MAX;
            const float s02 = (c0     < w_tend) ? (S[0][2] * kScale) : -FLT_MAX;
            const float s03 = (c0 + 1 < w_tend) ? (S[0][3] * kScale) : -FLT_MAX;
            const float s10 = (c0 + 8 < w_tend) ? (S[1][0] * kScale) : -FLT_MAX;
            const float s11 = (c0 + 9 < w_tend) ? (S[1][1] * kScale) : -FLT_MAX;
            const float s12 = (c0 + 8 < w_tend) ? (S[1][2] * kScale) : -FLT_MAX;
            const float s13 = (c0 + 9 < w_tend) ? (S[1][3] * kScale) : -FLT_MAX;

            float rm0 = fmaxf(mx0, fmaxf(fmaxf(s00, s01), fmaxf(s10, s11)));
            float rm1 = fmaxf(mx1, fmaxf(fmaxf(s02, s03), fmaxf(s12, s13)));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

            const float fa0 = (mx0 == -FLT_MAX) ? 0.f : __expf(mx0 - rm0);
            const float fa1 = (mx1 == -FLT_MAX) ? 0.f : __expf(mx1 - rm1);
            l0 *= fa0;
            l1 *= fa1;
#pragma unroll
            for (int nt = 0; nt < 16; nt++) {
                O[nt][0] *= fa0; O[nt][1] *= fa0;
                O[nt][2] *= fa1; O[nt][3] *= fa1;
            }

            const float p00 = (s00 == -FLT_MAX) ? 0.f : __expf(s00 - rm0);
            const float p01 = (s01 == -FLT_MAX) ? 0.f : __expf(s01 - rm0);
            const float p02 = (s02 == -FLT_MAX) ? 0.f : __expf(s02 - rm1);
            const float p03 = (s03 == -FLT_MAX) ? 0.f : __expf(s03 - rm1);
            const float p10 = (s10 == -FLT_MAX) ? 0.f : __expf(s10 - rm0);
            const float p11 = (s11 == -FLT_MAX) ? 0.f : __expf(s11 - rm0);
            const float p12 = (s12 == -FLT_MAX) ? 0.f : __expf(s12 - rm1);
            const float p13 = (s13 == -FLT_MAX) ? 0.f : __expf(s13 - rm1);

            float sum0 = p00 + p01 + p10 + p11;
            float sum1 = p02 + p03 + p12 + p13;
            sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
            sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
            sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
            sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
            l0 += sum0; mx0 = rm0;
            l1 += sum1; mx1 = rm1;

            bf162 b0 = __floats2bfloat162_rn(p00, p01);
            bf162 b1 = __floats2bfloat162_rn(p02, p03);
            bf162 b2 = __floats2bfloat162_rn(p10, p11);
            bf162 b3 = __floats2bfloat162_rn(p12, p13);
            P[0] = *reinterpret_cast<const uint32_t*>(&b0);
            P[1] = *reinterpret_cast<const uint32_t*>(&b1);
            P[2] = *reinterpret_cast<const uint32_t*>(&b2);
            P[3] = *reinterpret_cast<const uint32_t*>(&b3);
        }
        __syncthreads();

        // 4. Tensor Core O[16x128] += P[16x16] @ V_warp[16x128]
        if (w_tend > 0) {
#pragma unroll
            for (int nt = 0; nt < 16; nt++) {
                const bf16* vr = &smem.sVt[nt * 8 + g_lane][w_r0 + 2 * tq];
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(vr);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(vr + 8);
                mma_m16n8k16_bf16(O[nt], P, b0, b1);
            }
        }
        __syncthreads();
    }

    // 5. Epilogue: 4-warp reduction in two 8-head halves (reuses 16 KB smem.sO!)
    if (tq == 0) {
        sm[warp][g_lane]     = mx0;
        sl[warp][g_lane]     = l0;
        sm[warp][g_lane + 8] = mx1;
        sl[warp][g_lane + 8] = l1;
    }
    const int d = tid;  // 0..127
#pragma unroll
    for (int half = 0; half < 2; half++) {
#pragma unroll
        for (int nt = 0; nt < 16; nt++) {
            smem.sO[warp][g_lane][nt * 8 + 2 * tq]     = (half == 0) ? O[nt][0] : O[nt][2];
            smem.sO[warp][g_lane][nt * 8 + 2 * tq + 1] = (half == 0) ? O[nt][1] : O[nt][3];
        }
        __syncthreads();
#pragma unroll
        for (int q = 0; q < 8; q++) {
            const int ql = half * 8 + q;
            const float M = fmaxf(fmaxf(sm[0][ql], sm[1][ql]), fmaxf(sm[2][ql], sm[3][ql]));
            float L = 0.f, acc = 0.f;
#pragma unroll
            for (int w = 0; w < 4; w++) {
                const float lw = sl[w][ql];
                if (lw > 0.f) {
                    const float f = __expf(sm[w][ql] - M);
                    L += lw * f;
                    acc += smem.sO[w][q][d] * f;
                }
            }
            const int qh = kh * 16 + ql;
            part_o[(((size_t)mi * nq_l + qh) * n_splits + sp) * 128 + d] = acc;
            if (d == 0) {
                const size_t ml_idx = (((size_t)mi * nq_l + qh) * n_splits + sp) * 2;
                part_ml[ml_idx] = M;
                part_ml[ml_idx + 1] = L;
            }
        }
        if (half == 0) __syncthreads();
    }
}

inline void attn_dec_batch_bf16(const bf16* q_buf, const bf16* k_cache, const bf16* v_cache,
                                const float* proj, int qkvg_ld, int nq_l, int nkv_l,
                                const BatchArgs* d_bargs, int B, bool is_swa, int swa_win, int kv_cap,
                                int max_pages, const int* page_table,
                                float* part_o, float* part_ml, bf16* out, cudaStream_t st) {
    if (nq_l == nkv_l * 16 && B >= 2) {
        const int n_splits = (B >= 24) ? 10 : (B >= 12) ? 16 : kDecAttnMaxSplits;
        dim3 g1(nkv_l, B, n_splits);
        k_attn_dec_gqa16_mma_bf16<<<g1, 128, 0, st>>>(
            q_buf, k_cache, v_cache, nq_l, nkv_l, d_bargs, is_swa, swa_win, kv_cap,
            max_pages, page_table, n_splits, part_o, part_ml);
        dim3 g2(nq_l, B);
        k_attn_dec_comb_gate_batch_d128<<<g2, 128, 0, st>>>(
            part_o, part_ml, proj, qkvg_ld, nq_l, d_bargs, is_swa, swa_win, n_splits, out);
        return;
    }
    const int n_splits = kDecAttnMaxSplits;
    dim3 g1(nq_l, B, n_splits);
    k_attn_dec_batch_bf16<<<g1, 128, 0, st>>>(
        q_buf, k_cache, v_cache, nq_l, nkv_l, d_bargs, is_swa, swa_win, kv_cap,
        max_pages, page_table, n_splits, part_o, part_ml);
    dim3 g2(nq_l, B);
    k_attn_dec_comb_gate_batch_d128<<<g2, 128, 0, st>>>(
        part_o, part_ml, proj, qkvg_ld, nq_l, d_bargs, is_swa, swa_win, n_splits, out);
}

// Exp 6g: Tensor Core (mma_m16n8k16) GQA-16 Shared-KV Batched Decode Attention for Q4-g32 Global KV
__global__ void __launch_bounds__(128) k_attn_dec_gqa16_mma_q4(
    const bf16* __restrict__ q_buf,
    const uint16_t* __restrict__ k_q4, const __half2* __restrict__ k_meta,
    const uint16_t* __restrict__ v_q4, const __half2* __restrict__ v_meta,
    int nq_l, int nkv_l, const BatchArgs* __restrict__ bargs,
    int max_pages, const int* __restrict__ page_table,
    int n_splits, float* __restrict__ part_o, float* __restrict__ part_ml) {
    const int kh = blockIdx.x;
    const int mi = blockIdx.y;
    const int sp = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_lane = lane >> 2;
    const int tq = lane & 3;

    const int s = bargs->slot[mi];
    const int total_k = bargs->pos[mi] + 1;
    const int active_splits = min(n_splits, max(1, (total_k + 63) >> 6));
    if (sp >= active_splits) return;

    const int per = (total_k + active_splits - 1) / active_splits;
    const int sb = sp * per;
    const int se = min(total_k, sb + per);
    if (sb >= se) {
        if (tid < 16) {
            const int qh = kh * 16 + tid;
            const size_t ml_idx = (((size_t)mi * nq_l + qh) * n_splits + sp) * 2;
            part_ml[ml_idx] = -FLT_MAX;
            part_ml[ml_idx + 1] = 0.f;
        }
        return;
    }

    const int* pt = page_table + (size_t)s * max_pages;

    __shared__ __align__(16) bf16 sQ[16][128];
    __shared__ union {
        bf16 sK[64][136];
        bf16 sVt[128][68];
        float sO[4][8][128];
    } smem;
    __shared__ uint32_t s_row[64];
    __shared__ float sm[4][16];
    __shared__ float sl[4][16];

    const bf16* q_base = q_buf + ((size_t)mi * nq_l + kh * 16) * 128;
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int idx = tid + i * 128;
        const int q = idx >> 4;
        const int c = (idx & 15) << 3;
        *reinterpret_cast<uint4*>(&sQ[q][c]) = *reinterpret_cast<const uint4*>(q_base + q * 128 + c);
    }

    constexpr float kScale = 0.08838834764831845f;
    float mx0 = -FLT_MAX, mx1 = -FLT_MAX;
    float l0 = 0.f, l1 = 0.f;
    float O[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; nt++)
        O[nt][0] = O[nt][1] = O[nt][2] = O[nt][3] = 0.f;

    const int w_r0 = warp * 16;

    for (int k0 = sb; k0 < se; k0 += 64) {
        const int tend = min(64, se - k0);
        const int w_tend = max(0, min(16, tend - w_r0));

        if (tid < tend) {
            const int k = k0 + tid;
            const size_t phys_row = (size_t)pt[k >> kKvPageShift] * kKvPageSize + (k & kKvPageMask);
            s_row[tid] = (uint32_t)(phys_row * nkv_l + kh);
        }
        __syncthreads();

        // 1. Cooperative Q4 -> BF16 dequant of up to 64 K rows (128 threads = 4 rows x 32 lanes of 4 dims)
        for (int r = warp; r < tend; r += 4) {
            const size_t hi = (size_t)s_row[r];
            const uint32_t kp = (uint32_t)__ldg(k_q4 + hi * 32 + lane);
            const float2 km = __half22float2(__ldg(k_meta + hi * 4 + (lane >> 3)));
            const float ksc = km.x, kos = km.x * km.y;
            *reinterpret_cast<bf162*>(&smem.sK[r][lane * 4]) =
                __floats2bfloat162_rn(fmaf((float)(kp & 15u), ksc, kos), fmaf((float)((kp >> 4) & 15u), ksc, kos));
            *reinterpret_cast<bf162*>(&smem.sK[r][lane * 4 + 2]) =
                __floats2bfloat162_rn(fmaf((float)((kp >> 8) & 15u), ksc, kos), fmaf((float)((kp >> 12) & 15u), ksc, kos));
        }
        __syncthreads();

        // 2. Tensor Core S = Q[16x128] @ K_warp[16x128]^T
        float S[2][4];
        if (w_tend > 0) {
            S[0][0] = S[0][1] = S[0][2] = S[0][3] = 0.f;
            S[1][0] = S[1][1] = S[1][2] = S[1][3] = 0.f;
#pragma unroll
            for (int kk = 0; kk < 8; kk++) {
                const bf16* qa0 = &sQ[g_lane][kk * 16 + 2 * tq];
                const bf16* qa1 = &sQ[g_lane + 8][kk * 16 + 2 * tq];
                uint32_t a[4];
                a[0] = *reinterpret_cast<const uint32_t*>(qa0);
                a[1] = *reinterpret_cast<const uint32_t*>(qa1);
                a[2] = *reinterpret_cast<const uint32_t*>(qa0 + 8);
                a[3] = *reinterpret_cast<const uint32_t*>(qa1 + 8);

                const bf16* kr0 = &smem.sK[w_r0 + g_lane][kk * 16 + 2 * tq];
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(kr0);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(kr0 + 8);
                mma_m16n8k16_bf16(S[0], a, b0, b1);

                const bf16* kr1 = &smem.sK[w_r0 + 8 + g_lane][kk * 16 + 2 * tq];
                b0 = *reinterpret_cast<const uint32_t*>(kr1);
                b1 = *reinterpret_cast<const uint32_t*>(kr1 + 8);
                mma_m16n8k16_bf16(S[1], a, b0, b1);
            }
        }
        __syncthreads();

        // 3. Cooperative Q4 -> BF16 dequant of 64 V rows transposed -> smem.sVt[128][68]
        for (int r = warp; r < 64; r += 4) {
            if (r < tend) {
                const size_t hi = (size_t)s_row[r];
                const uint32_t vp = (uint32_t)__ldg(v_q4 + hi * 32 + lane);
                const float2 vm = __half22float2(__ldg(v_meta + hi * 4 + (lane >> 3)));
                const float vsc = vm.x, vos = vm.x * vm.y;
                smem.sVt[lane * 4 + 0][r] = __float2bfloat16(fmaf((float)(vp & 15u), vsc, vos));
                smem.sVt[lane * 4 + 1][r] = __float2bfloat16(fmaf((float)((vp >> 4) & 15u), vsc, vos));
                smem.sVt[lane * 4 + 2][r] = __float2bfloat16(fmaf((float)((vp >> 8) & 15u), vsc, vos));
                smem.sVt[lane * 4 + 3][r] = __float2bfloat16(fmaf((float)((vp >> 12) & 15u), vsc, vos));
            } else {
                const bf16 z = __float2bfloat16(0.f);
                smem.sVt[lane * 4 + 0][r] = z;
                smem.sVt[lane * 4 + 1][r] = z;
                smem.sVt[lane * 4 + 2][r] = z;
                smem.sVt[lane * 4 + 3][r] = z;
            }
        }

        uint32_t P[4] = {0u, 0u, 0u, 0u};
        if (w_tend > 0) {
            const int c0 = 2 * tq;
            const float s00 = (c0     < w_tend) ? (S[0][0] * kScale) : -FLT_MAX;
            const float s01 = (c0 + 1 < w_tend) ? (S[0][1] * kScale) : -FLT_MAX;
            const float s02 = (c0     < w_tend) ? (S[0][2] * kScale) : -FLT_MAX;
            const float s03 = (c0 + 1 < w_tend) ? (S[0][3] * kScale) : -FLT_MAX;
            const float s10 = (c0 + 8 < w_tend) ? (S[1][0] * kScale) : -FLT_MAX;
            const float s11 = (c0 + 9 < w_tend) ? (S[1][1] * kScale) : -FLT_MAX;
            const float s12 = (c0 + 8 < w_tend) ? (S[1][2] * kScale) : -FLT_MAX;
            const float s13 = (c0 + 9 < w_tend) ? (S[1][3] * kScale) : -FLT_MAX;

            float rm0 = fmaxf(mx0, fmaxf(fmaxf(s00, s01), fmaxf(s10, s11)));
            float rm1 = fmaxf(mx1, fmaxf(fmaxf(s02, s03), fmaxf(s12, s13)));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

            const float fa0 = (mx0 == -FLT_MAX) ? 0.f : __expf(mx0 - rm0);
            const float fa1 = (mx1 == -FLT_MAX) ? 0.f : __expf(mx1 - rm1);
            l0 *= fa0; l1 *= fa1;
#pragma unroll
            for (int nt = 0; nt < 16; nt++) {
                O[nt][0] *= fa0; O[nt][1] *= fa0;
                O[nt][2] *= fa1; O[nt][3] *= fa1;
            }

            const float p00 = (s00 == -FLT_MAX) ? 0.f : __expf(s00 - rm0);
            const float p01 = (s01 == -FLT_MAX) ? 0.f : __expf(s01 - rm0);
            const float p02 = (s02 == -FLT_MAX) ? 0.f : __expf(s02 - rm1);
            const float p03 = (s03 == -FLT_MAX) ? 0.f : __expf(s03 - rm1);
            const float p10 = (s10 == -FLT_MAX) ? 0.f : __expf(s10 - rm0);
            const float p11 = (s11 == -FLT_MAX) ? 0.f : __expf(s11 - rm0);
            const float p12 = (s12 == -FLT_MAX) ? 0.f : __expf(s12 - rm1);
            const float p13 = (s13 == -FLT_MAX) ? 0.f : __expf(s13 - rm1);

            float sum0 = p00 + p01 + p10 + p11;
            float sum1 = p02 + p03 + p12 + p13;
            sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
            sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
            sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
            sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
            l0 += sum0; mx0 = rm0;
            l1 += sum1; mx1 = rm1;

            bf162 b0 = __floats2bfloat162_rn(p00, p01);
            bf162 b1 = __floats2bfloat162_rn(p02, p03);
            bf162 b2 = __floats2bfloat162_rn(p10, p11);
            bf162 b3 = __floats2bfloat162_rn(p12, p13);
            P[0] = *reinterpret_cast<const uint32_t*>(&b0);
            P[1] = *reinterpret_cast<const uint32_t*>(&b1);
            P[2] = *reinterpret_cast<const uint32_t*>(&b2);
            P[3] = *reinterpret_cast<const uint32_t*>(&b3);
        }
        __syncthreads();

        if (w_tend > 0) {
#pragma unroll
            for (int nt = 0; nt < 16; nt++) {
                const bf16* vr = &smem.sVt[nt * 8 + g_lane][w_r0 + 2 * tq];
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(vr);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(vr + 8);
                mma_m16n8k16_bf16(O[nt], P, b0, b1);
            }
        }
        __syncthreads();
    }

    if (tq == 0) {
        sm[warp][g_lane]     = mx0;
        sl[warp][g_lane]     = l0;
        sm[warp][g_lane + 8] = mx1;
        sl[warp][g_lane + 8] = l1;
    }
    const int d = tid;
#pragma unroll
    for (int half = 0; half < 2; half++) {
#pragma unroll
        for (int nt = 0; nt < 16; nt++) {
            smem.sO[warp][g_lane][nt * 8 + 2 * tq]     = (half == 0) ? O[nt][0] : O[nt][2];
            smem.sO[warp][g_lane][nt * 8 + 2 * tq + 1] = (half == 0) ? O[nt][1] : O[nt][3];
        }
        __syncthreads();
#pragma unroll
        for (int q = 0; q < 8; q++) {
            const int ql = half * 8 + q;
            const float M = fmaxf(fmaxf(sm[0][ql], sm[1][ql]), fmaxf(sm[2][ql], sm[3][ql]));
            float L = 0.f, acc = 0.f;
#pragma unroll
            for (int w = 0; w < 4; w++) {
                const float lw = sl[w][ql];
                if (lw > 0.f) {
                    const float f = __expf(sm[w][ql] - M);
                    L += lw * f;
                    acc += smem.sO[w][q][d] * f;
                }
            }
            const int qh = kh * 16 + ql;
            part_o[(((size_t)mi * nq_l + qh) * n_splits + sp) * 128 + d] = acc;
            if (d == 0) {
                const size_t ml_idx = (((size_t)mi * nq_l + qh) * n_splits + sp) * 2;
                part_ml[ml_idx] = M;
                part_ml[ml_idx + 1] = L;
            }
        }
        if (half == 0) __syncthreads();
    }
}

inline void attn_dec_batch_q4(const bf16* q_buf,
                              const uint16_t* k_q4, const __half2* k_meta,
                              const uint16_t* v_q4, const __half2* v_meta,
                              const float* proj, int qkvg_ld, int nq_l, int nkv_l,
                              const BatchArgs* d_bargs, int B, int swa_win,
                              int max_pages, const int* page_table,
                              float* part_o, float* part_ml, bf16* out, cudaStream_t st) {
    if (nq_l == nkv_l * 16 && B >= 2) {
        const int n_splits = (B >= 24) ? 10 : (B >= 12) ? 16 : kDecAttnMaxSplits;
        dim3 g1(nkv_l, B, n_splits);
        k_attn_dec_gqa16_mma_q4<<<g1, 128, 0, st>>>(
            q_buf, k_q4, k_meta, v_q4, v_meta, nq_l, nkv_l, d_bargs,
            max_pages, page_table, n_splits, part_o, part_ml);
        dim3 g2(nq_l, B);
        k_attn_dec_comb_gate_batch_d128<<<g2, 128, 0, st>>>(
            part_o, part_ml, proj, qkvg_ld, nq_l, d_bargs, false, swa_win, n_splits, out);
        return;
    }
    const int n_splits = kDecAttnMaxSplits;
    dim3 g1(nq_l, B, n_splits);
    k_attn_dec_batch_q4<<<g1, 128, 0, st>>>(
        q_buf, k_q4, k_meta, v_q4, v_meta, nq_l, nkv_l, d_bargs,
        max_pages, page_table, n_splits, part_o, part_ml);
    dim3 g2(nq_l, B);
    k_attn_dec_comb_gate_batch_d128<<<g2, 128, 0, st>>>(
        part_o, part_ml, proj, qkvg_ld, nq_l, d_bargs, false, swa_win, n_splits, out);
}

// Batched multi-row top-K: grid(kTopKBlocks, B) -> grid(1, B)
__global__ void __launch_bounds__(256) k_topk_rows_pass1(
    const float* __restrict__ logits, int v_local, int v_off, int K, ValIdx* __restrict__ out) {
    const int blk = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* lr = logits + (size_t)row * v_local;

    const int per = (v_local + kTopKBlocks - 1) / kTopKBlocks;
    const int beg = blk * per;
    const int end = min(v_local, beg + per);

    float vals[32];
    int idxs[32];
    int cnt = 0;
    for (int i = beg + tid; i < end && cnt < 32; i += 256) {
        vals[cnt] = lr[i];
        idxs[cnt] = v_off + i;
        cnt++;
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    __shared__ int win_idx;

    for (int k = 0; k < K; k++) {
        float bv = -FLT_MAX;
        int bi = -1, bslot = -1;
        for (int j = 0; j < cnt; j++) {
            if (vals[j] > bv) { bv = vals[j]; bi = idxs[j]; bslot = j; }
        }
        float wv = bv; int wi = bi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, wv, o);
            int oi = __shfl_xor_sync(0xffffffffu, wi, o);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) { sv[warp] = wv; si[warp] = wi; }
        __syncthreads();
        if (warp == 0) {
            wv = (lane < 8) ? sv[lane] : -FLT_MAX;
            wi = (lane < 8) ? si[lane] : -1;
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, wv, o);
                int oi = __shfl_xor_sync(0xffffffffu, wi, o);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) {
                out[((size_t)row * kTopKBlocks + blk) * K + k] = {wv, wi};
                win_idx = wi;
            }
        }
        __syncthreads();
        if (bslot >= 0 && bi == win_idx) vals[bslot] = -FLT_MAX;
    }
}

__global__ void __launch_bounds__(256) k_topk_rows_pass2(
    const ValIdx* __restrict__ in, int n_in, int K, ValIdx* __restrict__ out) {
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const ValIdx* ir = in + (size_t)row * n_in;

    float vals[8];
    int idxs[8];
    int cnt = 0;
    for (int i = tid; i < n_in && cnt < 8; i += 256) {
        vals[cnt] = ir[i].val;
        idxs[cnt] = ir[i].idx;
        cnt++;
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    __shared__ int win_idx;

    for (int k = 0; k < K; k++) {
        float bv = -FLT_MAX;
        int bi = -1, bslot = -1;
        for (int j = 0; j < cnt; j++) {
            if (vals[j] > bv) { bv = vals[j]; bi = idxs[j]; bslot = j; }
        }
        float wv = bv; int wi = bi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, wv, o);
            int oi = __shfl_xor_sync(0xffffffffu, wi, o);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) { sv[warp] = wv; si[warp] = wi; }
        __syncthreads();
        if (warp == 0) {
            wv = (lane < 8) ? sv[lane] : -FLT_MAX;
            wi = (lane < 8) ? si[lane] : -1;
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, wv, o);
                int oi = __shfl_xor_sync(0xffffffffu, wi, o);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) {
                out[(size_t)row * K + k] = {wv, wi};
                win_idx = wi;
            }
        }
        __syncthreads();
        if (bslot >= 0 && bi == win_idx) vals[bslot] = -FLT_MAX;
    }
}

inline void topk_local_rows(const float* logits, int v_local, int v_off, int B, int K,
                            ValIdx* scratch, ValIdx* out, cudaStream_t st) {
    if (K > kTopKMax) K = kTopKMax;
    k_topk_rows_pass1<<<dim3(kTopKBlocks, B), 256, 0, st>>>(logits, v_local, v_off, K, scratch);
    k_topk_rows_pass2<<<dim3(1, B), 256, 0, st>>>(scratch, kTopKBlocks * K, K, out);
}

// Cross-slot global KV page copy (1 CTA per page): copies n_pages of [64][nkv_l][128] bf16 (or Q4)
__global__ void __launch_bounds__(256) k_copy_kv_pages_bf16(
    bf16* __restrict__ k_cache, bf16* __restrict__ v_cache,
    const int* __restrict__ src_pt, const int* __restrict__ dst_pt,
    int n_pages, int nkv_l) {
    const int p = blockIdx.x;
    if (p >= n_pages) return;
    const size_t n4 = (size_t)kKvPageSize * nkv_l * 16;  // uint4 count (128 bf16 = 16 uint4)
    const size_t sp = (size_t)src_pt[p] * n4;
    const size_t dp = (size_t)dst_pt[p] * n4;
    uint4* kc = reinterpret_cast<uint4*>(k_cache);
    uint4* vc = reinterpret_cast<uint4*>(v_cache);
    for (size_t i = threadIdx.x; i < n4; i += blockDim.x) {
        kc[dp + i] = kc[sp + i];
        vc[dp + i] = vc[sp + i];
    }
}

__global__ void __launch_bounds__(256) k_copy_kv_pages_q4(
    uint16_t* __restrict__ k_q4, __half2* __restrict__ k_meta,
    uint16_t* __restrict__ v_q4, __half2* __restrict__ v_meta,
    const int* __restrict__ src_pt, const int* __restrict__ dst_pt,
    int n_pages, int nkv_l) {
    const int p = blockIdx.x;
    if (p >= n_pages) return;
    const size_t nq4 = (size_t)kKvPageSize * nkv_l * 4;  // 32 u16 = 64 B = 4 uint4
    const size_t sq4 = (size_t)src_pt[p] * nq4;
    const size_t dq4 = (size_t)dst_pt[p] * nq4;
    uint4* kq = reinterpret_cast<uint4*>(k_q4);
    uint4* vq = reinterpret_cast<uint4*>(v_q4);
    for (size_t i = threadIdx.x; i < nq4; i += blockDim.x) {
        kq[dq4 + i] = kq[sq4 + i];
        vq[dq4 + i] = vq[sq4 + i];
    }
    const size_t nm = (size_t)kKvPageSize * nkv_l;  // 4 half2 = 16 B = 1 uint4
    const size_t sm = (size_t)src_pt[p] * nm;
    const size_t dm = (size_t)dst_pt[p] * nm;
    uint4* km = reinterpret_cast<uint4*>(k_meta);
    uint4* vm = reinterpret_cast<uint4*>(v_meta);
    for (size_t i = threadIdx.x; i < nm; i += blockDim.x) {
        km[dm + i] = km[sm + i];
        vm[dm + i] = vm[sm + i];
    }
}

// ---------------------------------------------------------------------------
// 16. Tier 8: Grammar Bitmask, Sparse Logit Bias / Static Ban, Exact LSE Logprobs
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_apply_mask_row(
    float* __restrict__ logits, int v_local, int v_off, const uint32_t* __restrict__ mask) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= v_local) return;
    const int g = v_off + i;
    if (!((mask[g >> 5] >> (g & 31)) & 1u)) {
        logits[i] = -FLT_MAX;
    }
}

inline void apply_mask_row(float* logits, int v_local, int v_off, const uint32_t* d_mask, cudaStream_t st) {
    k_apply_mask_row<<<(v_local + 255) / 256, 256, 0, st>>>(logits, v_local, v_off, d_mask);
}

__global__ void __launch_bounds__(256) k_apply_sparse_bias_ban(
    float* __restrict__ logits, int v_local, int v_off,
    const int* __restrict__ ids, const float* __restrict__ vals, int n, int apply_bans) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    const int id = ids[k];
    const int li = id - v_off;
    if (li < 0 || li >= v_local) return;
    const float cur = logits[li];
    if (cur <= -3.0e38f) return;  // already masked out by grammar
    const float v = vals[k];
    if (v <= -100.0f) {
        if (apply_bans) logits[li] = -FLT_MAX;
    } else {
        logits[li] = cur + v;
    }
}

inline void apply_sparse_bias_ban(float* logits, int v_local, int v_off,
                                  const int* d_ids, const float* d_vals, int n,
                                  bool apply_bans, cudaStream_t st) {
    if (n <= 0) return;
    k_apply_sparse_bias_ban<<<(n + 255) / 256, 256, 0, st>>>(
        logits, v_local, v_off, d_ids, d_vals, n, apply_bans ? 1 : 0);
}

// Exact double-precision per-row log-sum-exp over shard [v_off, v_off + v_local) for batched logprobs
__global__ void __launch_bounds__(512) k_logits_lse_rows(
    const float* __restrict__ logits, int v_local, double* __restrict__ out_lse) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* lr = logits + (size_t)row * v_local;

    float mx = -FLT_MAX;
    for (int i = tid; i < v_local; i += 512) {
        mx = fmaxf(mx, lr[i]);
    }
    const float row_mx = block_max_f(mx);

    double s = 0.0;
    for (int i = tid; i < v_local; i += 512) {
        s += exp((double)lr[i] - (double)row_mx);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    __shared__ double shd[16];
    if (lane == 0) shd[warp] = s;
    __syncthreads();
    if (warp == 0) {
        double v = (lane < 16) ? shd[lane] : 0.0;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) {
            out_lse[row] = (double)row_mx + log(v);
        }
    }
}

inline void logits_lse_rows(const float* logits, int v_local, int B, double* out_lse, cudaStream_t st) {
    k_logits_lse_rows<<<B, 512, 0, st>>>(logits, v_local, out_lse);
}

// ---------------------------------------------------------------------------
// 17. Tier 5: Paged Global KV Gather/Scatter for Host RAM & Disk Archiving
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_pack_global_kv_bf16(
    bf16* __restrict__ k_cache, bf16* __restrict__ v_cache,
    const int* __restrict__ page_table, int p0, int n_pages, int nkv_l,
    uint4* __restrict__ packed, int unpack) {
    const int bi = blockIdx.x;
    if (bi >= n_pages) return;
    const int pp = page_table[p0 + bi];
    const size_t u4_per_side = (size_t)kKvPageSize * nkv_l * (128 * sizeof(bf16) / sizeof(uint4));  // 1024 * nkv_l
    uint4* kp = reinterpret_cast<uint4*>(k_cache) + (size_t)pp * u4_per_side;
    uint4* vp = reinterpret_cast<uint4*>(v_cache) + (size_t)pp * u4_per_side;
    uint4* pk = packed + (size_t)bi * (2 * u4_per_side);
    uint4* pv = pk + u4_per_side;
    if (!unpack) {
        for (size_t i = threadIdx.x; i < u4_per_side; i += 256) {
            pk[i] = kp[i];
            pv[i] = vp[i];
        }
    } else {
        for (size_t i = threadIdx.x; i < u4_per_side; i += 256) {
            kp[i] = pk[i];
            vp[i] = pv[i];
        }
    }
}

inline void pack_global_kv_bf16(bf16* k_cache, bf16* v_cache, const int* page_table,
                                int p0, int n_pages, int nkv_l, void* packed, bool unpack, cudaStream_t st) {
    if (n_pages <= 0) return;
    k_pack_global_kv_bf16<<<n_pages, 256, 0, st>>>(
        k_cache, v_cache, page_table, p0, n_pages, nkv_l,
        reinterpret_cast<uint4*>(packed), unpack ? 1 : 0);
}

__global__ void __launch_bounds__(256) k_pack_global_kv_q4(
    uint16_t* __restrict__ k_q4, __half2* __restrict__ k_meta,
    uint16_t* __restrict__ v_q4, __half2* __restrict__ v_meta,
    const int* __restrict__ page_table, int p0, int n_pages, int nkv_l,
    uint4* __restrict__ packed, int unpack) {
    const int bi = blockIdx.x;
    if (bi >= n_pages) return;
    const int pp = page_table[p0 + bi];
    const size_t q_u4 = (size_t)kKvPageSize * nkv_l * (32 * sizeof(uint16_t) / sizeof(uint4));  // 256 * nkv_l
    const size_t m_u4 = (size_t)kKvPageSize * nkv_l * (4 * sizeof(__half2) / sizeof(uint4));    // 64 * nkv_l
    uint4* kq = reinterpret_cast<uint4*>(k_q4) + (size_t)pp * q_u4;
    uint4* km = reinterpret_cast<uint4*>(k_meta) + (size_t)pp * m_u4;
    uint4* vq = reinterpret_cast<uint4*>(v_q4) + (size_t)pp * q_u4;
    uint4* vm = reinterpret_cast<uint4*>(v_meta) + (size_t)pp * m_u4;
    uint4* dst = packed + (size_t)bi * (2 * (q_u4 + m_u4));
    uint4* pkq = dst;
    uint4* pkm = pkq + q_u4;
    uint4* pvq = pkm + m_u4;
    uint4* pvm = pvq + q_u4;
    if (!unpack) {
        for (size_t i = threadIdx.x; i < q_u4; i += 256) { pkq[i] = kq[i]; pvq[i] = vq[i]; }
        for (size_t i = threadIdx.x; i < m_u4; i += 256) { pkm[i] = km[i]; pvm[i] = vm[i]; }
    } else {
        for (size_t i = threadIdx.x; i < q_u4; i += 256) { kq[i] = pkq[i]; vq[i] = pvq[i]; }
        for (size_t i = threadIdx.x; i < m_u4; i += 256) { km[i] = pkm[i]; vm[i] = pvm[i]; }
    }
}

inline void pack_global_kv_q4(uint16_t* k_q4, __half2* k_meta, uint16_t* v_q4, __half2* v_meta,
                              const int* page_table, int p0, int n_pages, int nkv_l,
                              void* packed, bool unpack, cudaStream_t st) {
    if (n_pages <= 0) return;
    k_pack_global_kv_q4<<<n_pages, 256, 0, st>>>(
        k_q4, k_meta, v_q4, v_meta, page_table, p0, n_pages, nkv_l,
        reinterpret_cast<uint4*>(packed), unpack ? 1 : 0);
}

// ---------------------------------------------------------------------------
// 18. Tier 9: Multimodal Image Embedding Scatter (BF16 -> FP32 resid rows)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_scatter_img_embeds(
    float* __restrict__ resid, const bf16* __restrict__ img_embs,
    const int* __restrict__ dst_rows, int n_img, int H) {
    const int j = blockIdx.x;
    if (j >= n_img) return;
    const int dst_row = dst_rows[j];
    float* out = resid + (size_t)dst_row * H;
    const bf16* in = img_embs + (size_t)j * H;
    for (int c = threadIdx.x; c < H; c += 256) {
        out[c] = __bfloat162float(in[c]);
    }
}

inline void scatter_img_embeds(float* resid, const bf16* img_embs, const int* dst_rows,
                               int n_img, int H, cudaStream_t st) {
    if (n_img <= 0) return;
    k_scatter_img_embeds<<<n_img, 256, 0, st>>>(resid, img_embs, dst_rows, n_img, H);
}

// ---------------------------------------------------------------------------
// 19. Tier 10: Activation Steering (add / project on l_out resid) & Capture
// ---------------------------------------------------------------------------
__device__ __forceinline__ void steer_apply_row_and_norm(
    float* __restrict__ resid_row, int H, const float* __restrict__ w_dir,
    int mode, float scale, const bf16* __restrict__ norm_w, float eps, bf16* __restrict__ xn_row) {
    float4* r4 = reinterpret_cast<float4*>(resid_row);
    const float4* w4 = reinterpret_cast<const float4*>(w_dir);
    const int h4 = H >> 2;
    float c = scale;
    if (mode == 1) {
        float d = 0.f;
        for (int i = threadIdx.x; i < h4; i += 256) {
            float4 r = r4[i], v = w4[i];
            d += r.x * v.x + r.y * v.y + r.z * v.z + r.w * v.w;
        }
        c = -scale * block_sum_f(d);
    }
    float ss = 0.f;
    for (int i = threadIdx.x; i < h4; i += 256) {
        float4 r = r4[i];
        float4 v = w4[i];
        r.x += c * v.x; r.y += c * v.y; r.z += c * v.z; r.w += c * v.w;
        r4[i] = r;
        ss += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
    }
    if (!norm_w || !xn_row) return;
    const float rs = rsqrtf(block_sum_f(ss) / (float)H + eps);
    const uint2* wr = reinterpret_cast<const uint2*>(norm_w);
    uint2* yr = reinterpret_cast<uint2*>(xn_row);
    for (int i = threadIdx.x; i < h4; i += 256) {
        float4 r = r4[i];
        uint2 wu = wr[i];
        const bf162* wp = reinterpret_cast<const bf162*>(&wu);
        float2 w01 = __bfloat1622float2(wp[0]);
        float2 w23 = __bfloat1622float2(wp[1]);
        bf162 o[2];
        o[0] = __floats2bfloat162_rn(r.x * rs * (1.f + w01.x), r.y * rs * (1.f + w01.y));
        o[1] = __floats2bfloat162_rn(r.z * rs * (1.f + w23.x), r.w * rs * (1.f + w23.y));
        yr[i] = *reinterpret_cast<const uint2*>(o);
    }
}

__global__ void __launch_bounds__(256) k_steer_fix_single(
    float* __restrict__ resid, int H, const float* __restrict__ w_dir,
    int mode, float scale, const bf16* __restrict__ norm_w, float eps, bf16* __restrict__ xn) {
    const int row = blockIdx.x;
    steer_apply_row_and_norm(resid + (size_t)row * H, H, w_dir, mode, scale,
                             norm_w, eps, xn ? (xn + (size_t)row * H) : nullptr);
}

inline void steer_fix_single(float* resid, int m, int H, const float* steer_w,
                             int vec, int mode, int li, int layers, float scale,
                             const bf16* norm_w, float eps, bf16* xn, cudaStream_t st) {
    if (m <= 0 || !steer_w || vec < 0) return;
    const float* w_dir = steer_w + (((size_t)vec * 2 + mode) * layers + li) * H;
    k_steer_fix_single<<<m, 256, 0, st>>>(resid, H, w_dir, mode, scale, norm_w, eps, xn);
}

__global__ void __launch_bounds__(256) k_steer_fix_batch(
    float* __restrict__ resid, int H, const float* __restrict__ steer_w,
    const int* __restrict__ d_sl, const float* __restrict__ d_sc,
    const BatchArgs* __restrict__ d_bargs, int li, int layers,
    const bf16* __restrict__ norm_w, float eps, bf16* __restrict__ xn) {
    const int row = blockIdx.x;
    const int slot = d_bargs->slot[row];
    const int4 q = *reinterpret_cast<const int4*>(d_sl + slot * 4);
    if (q.x < 0 || li < q.z || li > q.w) return;
    const float* w_dir = steer_w + (((size_t)q.x * 2 + q.y) * layers + li) * H;
    steer_apply_row_and_norm(resid + (size_t)row * H, H, w_dir, q.y, d_sc[slot],
                             norm_w, eps, xn ? (xn + (size_t)row * H) : nullptr);
}

inline void steer_fix_batch(float* resid, int B, int H, const float* steer_w,
                            const int* d_sl, const float* d_sc, const BatchArgs* d_bargs,
                            int li, int layers, const bf16* norm_w, float eps, bf16* xn, cudaStream_t st) {
    if (B <= 0 || !steer_w) return;
    k_steer_fix_batch<<<B, 256, 0, st>>>(resid, H, steer_w, d_sl, d_sc, d_bargs, li, layers, norm_w, eps, xn);
}

__global__ void k_steer_set_slot(int* __restrict__ d_sl, float* __restrict__ d_sc,
                                 int slot, int4 v, float scale) {
    *reinterpret_cast<int4*>(d_sl + slot * 4) = v;
    d_sc[slot] = scale;
}

inline void steer_set_slot_dev(int* d_sl, float* d_sc, int slot, int vec, int mode, int lo, int hi,
                               float scale, cudaStream_t st) {
    k_steer_set_slot<<<1, 1, 0, st>>>(d_sl, d_sc, slot, make_int4(vec, mode, lo, hi), scale);
}

__global__ void k_steer_capture_resid(const float* __restrict__ resid, int m, int skip, int H,
                                      float* __restrict__ acc) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= H) return;
    float s = 0.f;
    for (int t = skip; t < m; t++) s += resid[(size_t)t * H + d];
    acc[d] += s;
}

inline void steer_capture_resid(const float* resid, int m, int skip, int H, float* acc, cudaStream_t st) {
    if (skip >= m || !acc) return;
    k_steer_capture_resid<<<(H + 255) / 256, 256, 0, st>>>(resid, m, skip, H, acc);
}

}  // namespace glimmer
