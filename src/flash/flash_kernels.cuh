#pragma once
#include "../idle_probe.cuh"  // [q35-idle] QE_IDLE_PROBE_SITE (empty unless QE_IDLE_PROBE)
// Flash-Next specific kernels (first version: correctness first, decode rows m <= MAXM processed together
// where rows are independent and sequentially where they are not: conv / recurrent state / indexer tail).
#include <cuda_fp8.h>
#include <cassert>

#include "../kernels/gemv_h16.cuh"
#ifndef QE_FLASH_DEV_TU
#define QE_FLASH_DEV_TU  // [q35-int6-rev L4] the device group size (flash.h)
#endif
#include "flash.h"
#include "../kernels/watchdog.cuh"
#include "../kernels/fzar.cuh"  // QE_WD_POLL in the exchange waits (a stranded rank traps instead of hanging)

#ifndef FLASH_HCU_H16
#define FLASH_HCU_H16 1  // prefill HC up: fp16-accumulate MMA per 64-k group (0: fp32 accumulate)
#endif
namespace flash {

__device__ __forceinline__ float silu(float x) { return x / (1.f + __expf(-x)); }
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ unsigned fkey(float f) {  // order-preserving float -> uint (larger float, larger key)
    const unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float kfloat(unsigned k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}


template <int NT>
__device__ __forceinline__ float block_sum(float v, float* sh) {  // NT threads, sh >= 32 floats
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float r = 0.f;
    for (int i = 0; i < NT / 32; i++) r += sh[i];
    return r;
}
template <int NT>
__device__ __forceinline__ float block_max(float v, float* sh) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float r = -INFINITY;
    for (int i = 0; i < NT / 32; i++) r = fmaxf(r, sh[i]);
    return r;
}

// ------------------------------------------------------------------ multimodal prompts
// Image rows: device-side ids >= kImgToken select rows of the image embedding table (vision encoder output, mapped
// host memory; Worker::set_image_table) in place of the token embedding, for the trunk and the MTP input.
__device__ const bf16* g_img = nullptr;
__device__ __forceinline__ const bf16* emb_row(const bf16* emb, int tok) {
    return tok >= kImgToken ? g_img + (size_t)(tok - kImgToken) * H : emb + (size_t)tok * H;
}
// Qwen M-RoPE positions (Worker::set_rope_slot / set_rope_chunk): rows of a multimodal prompt chunk take the (t, h, w)
// position of their table row, every other cache index p of slot s the text position p + shift(s) (text after
// images; 0 for text-only sequences, so text rows are bit-identical to the plain RoPE). The bound slot (cur) serves
// the single-sequence kernels, del[slot] the batched ones.
struct MmPos {
    const int* cur = nullptr;  // [2] bound slot, its shift
    const int* del = nullptr;  // [slots] shift
    const int* tab = nullptr;  // [3 + 3 * rows]: rows, first cache index, slot (-1: none), then (t, h, w) per row
};
__device__ MmPos g_mm;
// YaRN RoPE scaling (opt-in, Worker::set_yarn): per-frequency inverse frequencies (NTK-by-parts blend of the
// interpolated / extrapolated ones) and the attention factor; on = 0 keeps the native RoPE
struct YarnTab {
    int on = 0;
    float m = 1.f;
    float inv[ROT / 2] = {};
};
__device__ YarnTab g_yarn;
// QE_KV4_EMU (compile-time, off in the engine; tools/mb/kv4_rt.cu and gate builds define it): the FP8 writer can round
// rows through the 4-bit format (FLASH_KV4_EMU, [qfn-kv4-gate]); without it the default FP8 k_qsa_prep is master's
#ifndef QE_KV4_EMU
#define QE_KV4_EMU 0
#endif
#if QE_KV4_EMU
// FLASH_KV4_EMU (quality gate only, [qfn-kv4-gate]): the KV writer rounds each K / V row through the planned 4-bit format
// before the fp8 store: randomised 256-point Hadamard, groups of 32 with fp16 scales, 16 levels at half offsets
// ((n - 7.5) s, n = 0..15), the best of 4 clip ratios, then rotated back. Bit 0: K, bit 1: V, bit 2: no rotation,
// bit 3: 256 levels instead of 16 (sanity check of the rotation path: KL ~ fp8's own rounding), bit 4: V without
// rotation (K rotated: q.k needs no rotate-back; V rotated needs it before the output gate)
__device__ int g_kv4emu;
#endif
// angle of rotary frequency i (of ROT / 2) at cache index pos of slot `slot` (-1: the bound slot). Interleaved
// sections 11/11/10: frequency i uses the h position if i % 3 == 1, w if i % 3 == 2 (i < 30), else t
__device__ __forceinline__ float rope_freq(int pos, int i, int slot = -1) {
    int rp = pos;
    const MmPos m = g_mm;
    if (m.cur) {
        const int s = slot < 0 ? m.cur[0] : slot;
        const int r = pos - m.tab[1];
        if (m.tab[2] == s && r >= 0 && r < m.tab[0]) rp = m.tab[3 + 3 * r + (i % 3 == 1 ? 1 : (i % 3 == 2 && i < 30 ? 2 : 0))];
        else rp = pos + (slot < 0 ? m.cur[1] : m.del[slot]);
    }
    if (g_yarn.on) return (float)rp * g_yarn.inv[i];
    return (float)rp * powf((float)THETA, -2.f * i / ROT);
}
// sin / cos of a RoPE angle. YaRN (opt-in, FLASH_YARN / a context above 262,144): the fp32 angle reduced in double
// (the fast-math sincosf loses the phase of the high-frequency dims at 1M positions), times the attention factor
// (mscale) on both q and k as the reference applies it to cos / sin; off: the plain sincosf (bit-identical)
__device__ __forceinline__ void rope_sc(float f, float* sn, float* cs) {
    if (g_yarn.on) {
        double s, c;
        sincos((double)f, &s, &c);
        *sn = (float)s * g_yarn.m;
        *cs = (float)c * g_yarn.m;
        return;
    }
    sincosf(f, sn, cs);
}

// ------------------------------------------------------------------ embedding
// R[t][i * H + d] = embed[tok][d] for the 4 streams (embed: mapped host memory)
__global__ void k_embed(const bf16* __restrict__ emb, const int* __restrict__ tok, float* __restrict__ R) { QE_IDLE_PROBE_SITE;
    const int t = blockIdx.x;
    const bf16* e = emb_row(emb, tok[t]);
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        const float v = __bfloat162float(e[d]);
#pragma unroll
        for (int i = 0; i < HC; i++) R[(size_t)t * RW + i * H + d] = v;
    }
}

// ------------------------------------------------------------------ MTP input
// blockIdx.y == 0: en[t] = bf16(rms(embed[tok]) * (1 + we)); y = 1..4: hn[t * 4 + s] = bf16(rms(h[t][s]) * (1 + wh[s]))
static_assert(H % 256 == 0, "k_mtp_prep: 256 threads x H / 256 columns");
__global__ void k_mtp_prep(const bf16* __restrict__ emb, const int* __restrict__ tok, const float* __restrict__ h,
                           const bf16* __restrict__ we, const bf16* __restrict__ wh, bf16* __restrict__ en,
                           bf16* __restrict__ hn) { QE_IDLE_PROBE_SITE;
    __shared__ float sh[32];
    const int t = blockIdx.x, y = blockIdx.y;
    float v[H / 256];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < H / 256; j++) {
        const int d = threadIdx.x + j * 256;
        v[j] = y == 0 ? __bfloat162float(emb_row(emb, tok[t])[d]) : h[(size_t)t * RW + (y - 1) * H + d];
        ss += v[j] * v[j];
    }
    ss = block_sum<256>(ss, sh);
    const float r = rsqrtf(ss / H + EPS);
#pragma unroll
    for (int j = 0; j < H / 256; j++) {
        const int d = threadIdx.x + j * 256;
        if (y == 0) en[(size_t)t * H + d] = __float2bfloat16(v[j] * r * (1.f + __bfloat162float(we[d])));
        else hn[((size_t)t * HC + y - 1) * H + d] = __float2bfloat16(v[j] * r * (1.f + __bfloat162float(wh[(y - 1) * H + d])));
    }
}
// R[t][s] = fc_embedding(en[t]) + fc_hidden(hn[t][s])
__global__ void k_mtp_comb(const float* __restrict__ fe, const float* __restrict__ fh, float* __restrict__ R) { QE_IDLE_PROBE_SITE;
    const int t = blockIdx.x;
    for (int d = threadIdx.x; d < H; d += blockDim.x)
#pragma unroll
        for (int s = 0; s < HC; s++) R[(size_t)t * RW + s * H + d] = fe[(size_t)t * H + d] + fh[((size_t)t * HC + s) * H + d];
}

// ------------------------------------------------------------------ hyper-connections
// hn[t][i][d] = bf16(R * rsqrt(mean_i(R^2) + eps) * (1 + w)), grid (HC, m), 256 threads
__global__ void k_hc_norm(const float* __restrict__ R, const bf16* __restrict__ w, bf16* __restrict__ hn) { QE_IDLE_PROBE_SITE;
    __shared__ float sh[32];
    const int i = blockIdx.x, t = blockIdx.y;
    const float* r = R + (size_t)t * RW + i * H;
    float ss = 0.f;
    for (int d = threadIdx.x; d < H; d += 256) ss += r[d] * r[d];
    ss = block_sum<256>(ss, sh);
    const float inv = rsqrtf(ss / H + EPS);
    for (int d = threadIdx.x; d < H; d += 256)
        hn[(size_t)t * RW + i * H + d] = __float2bfloat16(r[d] * inv * (1.f + __bfloat162float(w[i * H + d])));
}
// zb = bf16(silu(z / HC)) (320 columns, zero pad to 384), inj = 2 sigmoid(z[320 + i] / HC)
__global__ void k_hc_mid(const float* __restrict__ z, bf16* __restrict__ zb, float* __restrict__ inj, int m) { QE_IDLE_PROBE_SITE;
    const int t = blockIdx.x;
    for (int j = threadIdx.x; j < HCU_K; j += blockDim.x)
        zb[(size_t)t * HCU_K + j] = __float2bfloat16(j < LOWRANK ? silu(z[(size_t)t * HCD_ROWS + j] / HC) : 0.f);
    if (threadIdx.x < HC) inj[t * HC + threadIdx.x] = 2.f * sigm(z[(size_t)t * HCD_ROWS + LOWRANK + threadIdx.x] / HC);
}
// x[t][d] = mean_i(sigmoid(g[t][i][d]) * hn[t][i][d]) -> bf16 x and XH xh (row stride H)
__global__ void k_hc_mix(const float* __restrict__ g, const bf16* __restrict__ hn, bf16* __restrict__ x,
                         __half* __restrict__ xh) { QE_IDLE_PROBE_SITE;
    const int t = blockIdx.x;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < HC; i++)
            s += sigm(g[(size_t)t * RW + i * H + d]) * __bfloat162float(hn[(size_t)t * RW + i * H + d]);
        s *= 1.f / HC;
        x[(size_t)t * H + d] = __float2bfloat16(s);
        if (xh) store_xh(xh + (size_t)t * H, d, s);
    }
}
// R[t][i][d] += inj[t][i] * y[t][d]; y is zeroed after use (the next all-reduce adds into it)
__global__ void k_hc_write(float* __restrict__ R, const float* __restrict__ inj, float* __restrict__ y) { QE_IDLE_PROBE_SITE;
    const int t = blockIdx.x;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        const float v = y[(size_t)t * H + d];
        y[(size_t)t * H + d] = 0.f;
#pragma unroll
        for (int i = 0; i < HC; i++) R[(size_t)t * RW + i * H + d] += inj[t * HC + i] * v;
    }
}

// Activation steering (QE_STEER / QE_STEER_DIR) at a layer output, the point llama.cpp names "l_last" (the residual
// after the FFN hyper-connection combine), on each of the HC streams. Loaded vectors share one buffer
// w[vec][mode][layer][H] (strength folded in: add alpha v, project sqrt(alpha) unit v); every row picks
// {vector, mode, lo, hi} and the scale of its slot (sl[slot * 4], vector < 0: off) - per slot in batched steps (rslot),
// the bound slot's copy (index 0) otherwise. These live at fixed addresses: changing them changes no graph.
// add: R_i += scale w; project: R_i -= scale (R_i . w) w. dw[vec][mode][layer][stream][HCD_ROWS]: the next HC read's
// fused down weights applied to w (computed by the decode down kernel itself at load), the correction of the fused path.
// the row's w index (vector * 2 + mode, or -1) with its scale and mode
__device__ __forceinline__ int steer_row(const SteerArg& a, int t, float& sc, int& mode) {
    if (a.li < 0) return -1;
    const int slot = a.rslot ? a.rslot[t] : 0;
    const int* q = a.sl + slot * 4;
    const int v = q[0];
    if (v < 0 || a.li < q[2] || a.li > q[3]) return -1;
    sc = a.sc[slot];
    mode = q[1];
    return v * 2 + mode;
}
// Separate steering kernel (layer 0 / 47 outputs, prefill, unfused HC paths): one block per row; an unsteered row
// exits before touching memory. y != nullptr: the layer's residual update is still pending (R += inj * y): applied
// here first (the same fma as k_hc_write) and y cleared for the row (the next HC read then adds inj * 0, exact).
constexpr int STEER_T = 512, STEER_PT = H / STEER_T;
static_assert(H % STEER_T == 0, "steer: H / 512");
__global__ void __launch_bounds__(STEER_T) k_steer(float* __restrict__ R, const float* __restrict__ inj, float* __restrict__ y,
                                                   SteerArg a) { QE_IDLE_PROBE_SITE;
    const int t = blockIdx.x, tid = threadIdx.x;
    float sc = 0.f;
    int mode = 0;
    const int vi = steer_row(a, t, sc, mode);
    if (vi < 0) return;
    const float* w = a.w + ((size_t)vi * LAYERS + a.li) * H;
    float* rr = R + (size_t)t * RW;
    float io[HC];
#pragma unroll
    for (int i = 0; i < HC; i++) io[i] = y ? inj[t * HC + i] : 0.f;
    float v[HC][STEER_PT], wv[STEER_PT];
#pragma unroll
    for (int j = 0; j < STEER_PT; j++) {
        const int d = tid + j * STEER_T;
        wv[j] = w[d];
        float yv = 0.f;
        if (y) { yv = y[(size_t)t * H + d]; y[(size_t)t * H + d] = 0.f; }
#pragma unroll
        for (int i = 0; i < HC; i++) {
            float x = rr[i * H + d];
            if (y) x += io[i] * yv;
            v[i][j] = x;
        }
    }
    float c[HC];
    if (mode == 1) {  // project
        __shared__ float red[STEER_T / 32][HC];
        __shared__ float dot[HC];
#pragma unroll
        for (int i = 0; i < HC; i++) {
            float q = 0.f;
#pragma unroll
            for (int j = 0; j < STEER_PT; j++) q += v[i][j] * wv[j];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
            if ((tid & 31) == 0) red[tid >> 5][i] = q;
        }
        __syncthreads();
        if (tid < HC) {
            float s2 = 0.f;
            for (int k = 0; k < STEER_T / 32; k++) s2 += red[k][tid];
            dot[tid] = s2;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < HC; i++) c[i] = -sc * dot[i];
    } else {
#pragma unroll
        for (int i = 0; i < HC; i++) c[i] = sc;
    }
#pragma unroll
    for (int j = 0; j < STEER_PT; j++)
#pragma unroll
        for (int i = 0; i < HC; i++) rr[i * H + tid + j * STEER_T] = v[i][j] + c[i] * wv[j];
}
// ------------------------------------------------------------------ fused hyper-connection read
// int8 pair -> fp16x2 (exact integers), as gemv.cu
__device__ __forceinline__ uint32_t s8x2_f16(uint32_t t) {
    uint32_t v = ((t ^ 0x00800080u) & 0x00FF00FFu) | 0x64006400u;
    __half2 h = __hsub2(*reinterpret_cast<__half2*>(&v), __float2half2_rn(1152.f));
    return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void mma16(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void a_from_w8(uint32_t lo, uint32_t hi, uint32_t a[4]) {
    a[0] = s8x2_f16(__byte_perm(lo, 0, 0x4140));
    a[1] = s8x2_f16(__byte_perm(lo, 0, 0x4342));
    a[2] = s8x2_f16(__byte_perm(hi, 0, 0x4140));
    a[3] = s8x2_f16(__byte_perm(hi, 0, 0x4342));
}
// W8 expert accumulation for one 128-k group (the callers are the W8 sides of `if constexpr (Bits == 4)`):
// the group's four weight uint4 are its two 64-k chunks c as two k32 steps s each, word pairs (x, y) and (z, w)
// being the two 16-k steps whose XH activation fragments are (b0[c].x, b0[c].y), (b0[c].z, b0[c].w) and
// (b1[c].x, b1[c].y), (b1[c].z, b1[c].w). One fp32 MMA sum over the group's eight steps, then the bf16 group
// scale folds once. Tiles [0, nt) run, the executed set under the callers' row clamp, nt = min(NT, (m + 7) >> 3);
// the fold runs over all NT because folding a dead tile only touches registers that never reach memory.
template <int NT>
__device__ __forceinline__ void w8_group_acc(int nt, const uint4* wv, const uint4* b0, const uint4* b1,
                                             float* acc, float sg, float sg8) {
    float cw[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) cw[j][0] = cw[j][1] = cw[j][2] = cw[j][3] = 0.f;
#pragma unroll
    for (int c = 0; c < 2; c++)
#pragma unroll
        for (int s = 0; s < 2; s++) {
            const uint4 wc = wv[2 * c + s];
            const uint32_t words[4] = {wc.x, wc.y, wc.z, wc.w};
#pragma unroll
            for (int q = 0; q < 2; q++) {
                uint32_t a[4];
                a_from_w8(words[2 * q], words[2 * q + 1], a);
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    if (j >= nt) break;
                    const uint4& bb = s ? b1[c * NT + j] : b0[c * NT + j];
                    mma16(cw[j], a, q ? bb.z : bb.x, q ? bb.w : bb.y);
                }
            }
        }
#pragma unroll
    for (int j = 0; j < NT; j++) {
        acc[j * 4 + 0] = __fmaf_rn(cw[j][0], sg, acc[j * 4 + 0]);
        acc[j * 4 + 1] = __fmaf_rn(cw[j][1], sg, acc[j * 4 + 1]);
        acc[j * 4 + 2] = __fmaf_rn(cw[j][2], sg8, acc[j * 4 + 2]);
        acc[j * 4 + 3] = __fmaf_rn(cw[j][3], sg8, acc[j * 4 + 3]);
    }
}
__device__ __forceinline__ uint32_t f2h2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}
// Down part: u[t][i][j] = sum_d D'[j][i, d] R[t][i, d] per stream i (D' = D (1 + w_norm) folded, W8 layout over
// K = 10240, rows 0..319 down, 320..323 inject, pad to 336), raw residual (the norm is a per-stream scalar applied
// later); blocks of tile 0 also write ss[t][i] = sum_d R^2. grid (21 tiles, 4 streams), 8 warps split the 20 groups.
template <int NT>
__global__ void __launch_bounds__(256) k_hcd(const uint4* __restrict__ q, const bf16* __restrict__ s, const float* __restrict__ R,
                                             float* __restrict__ u, float* __restrict__ ss, int m,
                                             const float* __restrict__ y = nullptr, const float* __restrict__ injp = nullptr,
                                             float* __restrict__ Rn = nullptr) { QE_IDLE_PROBE_SITE;
    // y != nullptr: the residual update of the previous block is fused in: x = R + inj[br] * y, and the blocks of
    // tile 0 write the updated stream to Rn (ping-pong buffer) and its sums of squares
    const int r = blockIdx.x, br = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t4 = lane & 3;
    constexpr int K = RW, groups = K >> 7;   // 80 groups over the 4 streams
    const int gb = br * (H / 128) + warp * (H / 128) / 8, ge = br * (H / 128) + (warp + 1) * (H / 128) / 8;
    const uint4* qp = q + (size_t)r * (K >> 5) * 32 + lane;
    const bf16* sp = s + (size_t)r * groups * 16;
    bool act[NT];
    const float* xr[NT];
    const float* yr[NT];
    float ij[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) {
        act[j] = 8 * j + g < m;
        const int tok = act[j] ? 8 * j + g : 0;
        xr[j] = R + (size_t)tok * RW + 2 * t4;
        yr[j] = y ? y + (size_t)tok * H + 2 * t4 - br * H : nullptr;
        ij[j] = y ? injp[tok * HC + br] : 0.f;
    }
    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    uint4 w[3][4];
#pragma unroll
    for (int a = 0; a < 3; a++)
        if (gb + a < ge)
#pragma unroll
            for (int i = 0; i < 4; i++) w[a][i] = __ldg(qp + (size_t)((gb + a) * 4 + i) * 32);
#pragma unroll
    for (int a = 0; a < 3; a++) {
        const int gi = gb + a;
        if (gi >= ge) break;
        const float sg = __bfloat162float(sp[gi * 16 + g]), sg8 = __bfloat162float(sp[gi * 16 + g + 8]);
        float c[NT][4];
#pragma unroll
        for (int j = 0; j < NT; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const uint32_t ws[4] = {w[a][i].x, w[a][i].y, w[a][i].z, w[a][i].w};
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int k0 = gi * 128 + (i * 2 + h) * 16;
                uint32_t aa[4];
                a_from_w8(ws[h * 2], ws[h * 2 + 1], aa);
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    float2 x0 = act[j] ? *reinterpret_cast<const float2*>(xr[j] + k0) : make_float2(0.f, 0.f);
                    float2 x1 = act[j] ? *reinterpret_cast<const float2*>(xr[j] + k0 + 8) : make_float2(0.f, 0.f);
                    if (y && act[j]) {
                        const float2 y0 = *reinterpret_cast<const float2*>(yr[j] + k0), y1 = *reinterpret_cast<const float2*>(yr[j] + k0 + 8);
                        x0.x += ij[j] * y0.x; x0.y += ij[j] * y0.y; x1.x += ij[j] * y1.x; x1.y += ij[j] * y1.y;
                    }
                    mma16(c[j], aa, f2h2(x0.x, x0.y), f2h2(x1.x, x1.y));
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NT; j++) {
            acc[j][0] += c[j][0] * sg; acc[j][1] += c[j][1] * sg; acc[j][2] += c[j][2] * sg8; acc[j][3] += c[j][3] * sg8;
        }
    }
    __shared__ float red[8][NT][32][4];
#pragma unroll
    for (int j = 0; j < NT; j++)
#pragma unroll
        for (int i = 0; i < 4; i++) red[warp][j][lane][i] = acc[j][i];
    if (r == 0) {  // sum of squares of stream br, all rows at once (one reduction)
        __shared__ float red3[8][8 * NT];
        float q2[8 * NT];
#pragma unroll
        for (int t = 0; t < 8 * NT; t++) q2[t] = 0.f;
        for (int d = threadIdx.x; d < H; d += 256)
#pragma unroll
            for (int t = 0; t < 8 * NT; t++)
                if (t < m) {
                    float v = R[(size_t)t * RW + br * H + d];
                    if (y) {
                        v += injp[t * HC + br] * y[(size_t)t * H + d];
                        Rn[(size_t)t * RW + br * H + d] = v;
                    }
                    q2[t] += v * v;
                }
#pragma unroll
        for (int t = 0; t < 8 * NT; t++) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) q2[t] += __shfl_xor_sync(0xffffffffu, q2[t], o);
            if (lane == 0) red3[warp][t] = q2[t];
        }
        __syncthreads();
        if (threadIdx.x < m) {
            float a = 0.f;
            for (int w2 = 0; w2 < 8; w2++) a += red3[w2][threadIdx.x];
            ss[threadIdx.x * HC + br] = a;
        }
    }
    __syncthreads();
    if (warp != 0) return;
#pragma unroll
    for (int j = 0; j < NT; j++) {
        for (int w2 = 1; w2 < 8; w2++)
#pragma unroll
            for (int i = 0; i < 4; i++) acc[j][i] += red[w2][j][lane][i];
        const int n0 = 8 * j + 2 * t4, n1 = n0 + 1, row0 = r * 16;
        float* ub = u + br * HCD_ROWS;
        if (n0 < m) { ub[(size_t)n0 * HC * HCD_ROWS + row0 + g] = acc[j][0]; ub[(size_t)n0 * HC * HCD_ROWS + row0 + g + 8] = acc[j][2]; }
        if (n1 < m) { ub[(size_t)n1 * HC * HCD_ROWS + row0 + g] = acc[j][1]; ub[(size_t)n1 * HC * HCD_ROWS + row0 + g + 8] = acc[j][3]; }
    }
}
// [q35-idle] waits on flags / counters in the decode exchange and segment chains: __nanosleep costs >= 1,024 ns on
// sm_86 whatever its argument (H1), so a set flag is seen up to 1 us late. g_wsleep = 0 (FLASH_WAIT_SLEEP=0, the
// Qwen4 default) spins on the load instead; 1 keeps the sleep (QFN default).
static __device__ int g_wsleep = 1;
__device__ __forceinline__ void qe_wsleep(unsigned ns) { if (g_wsleep) __nanosleep(ns); }
// [q35-elc] early-launch chain: a consumer kernel launched next to its producer (graph side branch) does its
// independent prologue, then waits here for the producer's blocks (spin on ld.acquire, no nanosleep: H1 >= 1 us per
// sleep). c = {done, ack}: the consumer block that acks last resets both for the slot's next use. The producer
// signals with elc_signal after its last global store. Every block of both grids fits on the card at once (sizes
// checked at the launch site), so a spinning consumer never keeps a producer block from running.
__device__ __forceinline__ void elc_signal(unsigned* c) {
    __syncthreads();
    if (threadIdx.x == 0) asm volatile("red.release.gpu.global.add.u32 [%0], 1;" ::"l"(c) : "memory");
}
__device__ __forceinline__ void elc_wait(unsigned* c, unsigned need, unsigned nblk) {
    if (threadIdx.x == 0) {
        unsigned v;
        do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(c) : "memory"); } while (v < need);
        if (atomicAdd(c + 1, 1u) == nblk - 1) { c[0] = 0u; c[1] = 0u; }
    }
    __syncthreads();
}
// Decode HC down split by groups (no wave tail): one warp per (16-row tile r, 128-k group gi), blocks of 4 warps,
// grid (21 tiles, 20). Partial u of the group -> P[t][stream][group in stream][HCD_ROWS] (summed in a fixed order by
// k_hc_mid_dec: deterministic, no atomics). Same per-group arithmetic as k_hcd.
constexpr int HCD_GPS = H / 128;  // 128-k groups per stream (QFN 20)
// GPW groups per warp (partials per stream: HCD_GPS / GPW); y != nullptr: the pending residual update is applied on
// the fly (x = R + inj[stream] * y; k_hc_mid_dec writes the updated R)
constexpr int HCD_GPW = 2, HCD_NP = HCD_GPS / HCD_GPW;
template <int NT, bool ELC = false>
// [qfn-lb-sweep] min blocks 1 here (NT = 1 only: NT >= 2 would take 246-254 registers, two waves, review L2) and on k_hcu:
// same code, a faster ptxas schedule (c=1 trace: 6.72 -> 6.37 us,
// k_hcu 4.67 -> 4.54 us; bit-identical). The same bound on k_hc_mid_dec was slower (5.02 -> 5.66 us), k_route_f / k_dn_rec_d level
__global__ void __launch_bounds__(128, NT == 1 ? 1 : 0) k_hcd_s(const uint4* __restrict__ q, const bf16* __restrict__ s, const float* __restrict__ R,
                                               float* __restrict__ P, int m, const float* __restrict__ y = nullptr,
                                               const float* __restrict__ injp = nullptr, unsigned* elc_done = nullptr) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wi = blockIdx.y * 4 + warp, gi0 = wi * HCD_GPW, br = gi0 / HCD_GPS, pq = (gi0 % HCD_GPS) / HCD_GPW;
    const int g = lane >> 2, t4 = lane & 3;
    constexpr int K = RW, groups = K >> 7;
    const uint4* qp = q + (size_t)r * (K >> 5) * 32 + lane;
    uint4 w[HCD_GPW][4];
#pragma unroll
    for (int a = 0; a < HCD_GPW; a++)
#pragma unroll
        for (int i = 0; i < 4; i++) w[a][i] = __ldg(qp + (size_t)((gi0 + a) * 4 + i) * 32);
    const bf16* sp = s + (size_t)r * groups * 16;
    float ij[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) { const int tok = 8 * j + g; ij[j] = y && tok < m ? injp[tok * HC + br] : 0.f; }
    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
#pragma unroll
    for (int a = 0; a < HCD_GPW; a++) {
        const int gi = gi0 + a;
        const float sg = __bfloat162float(sp[gi * 16 + g]), sg8 = __bfloat162float(sp[gi * 16 + g + 8]);
        float c[NT][4];
#pragma unroll
        for (int j = 0; j < NT; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const uint32_t ws[4] = {w[a][i].x, w[a][i].y, w[a][i].z, w[a][i].w};
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int k0 = gi * 128 + (i * 2 + h) * 16;
                uint32_t aa[4];
                a_from_w8(ws[h * 2], ws[h * 2 + 1], aa);
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    const int tok = 8 * j + g;
                    const bool act = tok < m;
                    const float* xr = R + (size_t)(act ? tok : 0) * RW + 2 * t4;
                    float2 x0 = act ? *reinterpret_cast<const float2*>(xr + k0) : make_float2(0.f, 0.f);
                    float2 x1 = act ? *reinterpret_cast<const float2*>(xr + k0 + 8) : make_float2(0.f, 0.f);
                    if (y && act) {
                        const float* yr = y + (size_t)tok * H + 2 * t4 - br * H;
                        const float2 y0 = *reinterpret_cast<const float2*>(yr + k0), y1 = *reinterpret_cast<const float2*>(yr + k0 + 8);
                        x0.x += ij[j] * y0.x; x0.y += ij[j] * y0.y; x1.x += ij[j] * y1.x; x1.y += ij[j] * y1.y;
                    }
                    mma16(c[j], aa, f2h2(x0.x, x0.y), f2h2(x1.x, x1.y));
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NT; j++) {
            acc[j][0] += c[j][0] * sg; acc[j][1] += c[j][1] * sg; acc[j][2] += c[j][2] * sg8; acc[j][3] += c[j][3] * sg8;
        }
    }
#pragma unroll
    for (int j = 0; j < NT; j++) {
        const int n0 = 8 * j + 2 * t4, n1 = n0 + 1, row0 = r * 16;
        if (n0 < m) {
            float* pb = P + (((size_t)n0 * HC + br) * HCD_NP + pq) * HCD_ROWS + row0;
            pb[g] = acc[j][0]; pb[g + 8] = acc[j][2];
        }
        if (n1 < m) {
            float* pb = P + (((size_t)n1 * HC + br) * HCD_NP + pq) * HCD_ROWS + row0;
            pb[g] = acc[j][1]; pb[g + 8] = acc[j][3];
        }
    }
    if (ELC && elc_done) elc_signal(elc_done);
}
// [q35-fzar] k_hcd_s (NT = 1, rows <= 8) whose pending y comes from the fused all-reduce: each warp first forms the y
// values of its 256-column range for all rows in shared memory, with every word load of the range issued at once (one
// round trip; re-polling only words whose tag has not arrived): the own fp32 partial (own) and the peers' bf16 tile words
// (fz), summed as allreduce_ll16_kernel MODE 1; the warps of row tile 0 / stream 0 also write y (yout) for k_hc_mid_dec /
// k_hcu. The group loop is k_hcd_s's with y read from shared memory (bit-identical).
__global__ void __launch_bounds__(128, 1) k_hcd_fz(const uint4* __restrict__ q, const bf16* __restrict__ s, const float* __restrict__ R,
                                                 float* __restrict__ P, int m, float* __restrict__ yout,
                                                 const float* __restrict__ injp, const float* __restrict__ own, const FzAr fz) {
    __shared__ __align__(16) float ys[4][8][HCD_GPW * 128];
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wi = blockIdx.y * 4 + warp, gi0 = wi * HCD_GPW, br = gi0 / HCD_GPS, pq = (gi0 % HCD_GPS) / HCD_GPW;
    const int g = lane >> 2, t4 = lane & 3;
    constexpr int K = RW, groups = K >> 7;
    const uint4* qp = q + (size_t)r * (K >> 5) * 32 + lane;
    uint4 w[HCD_GPW][4];
#pragma unroll
    for (int a = 0; a < HCD_GPW; a++)
#pragma unroll
        for (int i = 0; i < 4; i++) w[a][i] = __ldg(qp + (size_t)((gi0 + a) * 4 + i) * 32);
    // y of columns [c0, c0 + 256) of stream-local y for every row < m: items (row, tile) over the lanes
    constexpr int TPW = HCD_GPW * 128 / 16;  // tiles per warp range (16)
    const int c0 = (gi0 % HCD_GPS) * 128;
    const bool wy = r == 0 && br == 0;  // y writer
    {
        const unsigned ep = *fz.epoch;
        const uint32_t tag = fz_tag(fz, ep);
        const int peer = 1 - fz.rank;  // (fz: 2 ranks)
        constexpr int IPL = 8 * TPW / 32;  // items per lane at m = 8 (4)
        uint4 wd[IPL][kFzWords];
        float4 ov[IPL][4];  // own partial of the item's tile
        bool need[IPL];
#pragma unroll
        for (int k = 0; k < IPL; k++) {  // all loads first (peer words and the own partial)
            const int it = lane + 32 * k, t = it / TPW, tl = it % TPW;
            need[k] = t < m;
            if (need[k]) {
                const uint4* wp = fz_row(fz, fz.pull ? peer : fz.rank, peer, t, ep) + (c0 / 16 + tl) * kFzWords;
#pragma unroll
                for (int x = 0; x < kFzWords; x++) wd[k][x] = fz_ld(wp + x);
                const float4* op4 = reinterpret_cast<const float4*>(own + (size_t)t * H + c0 + tl * 16);
#pragma unroll
                for (int x = 0; x < 4; x++) ov[k][x] = op4[x];
            }
        }
#pragma unroll
        for (int k = 0; k < IPL; k++) {
            const int it = lane + 32 * k, t = it / TPW, tl = it % TPW;
            if (!need[k]) continue;
            const uint4* wp = fz_row(fz, fz.pull ? peer : fz.rank, peer, t, ep) + (c0 / 16 + tl) * kFzWords;
#pragma unroll
            for (int x = 0; x < kFzWords; x++)
                for (unsigned sp = 0; (wd[k][x].w & 0xFFFF0000u) != tag; sp++) {
                    wd[k][x] = fz_ld(wp + x);
                    if (sp == (1u << 25)) {
                        printf("[fzar] rank %d: no words from %d (row %d tile %d tag %08x, seen %08x)\n", fz.rank, peer, t, c0 / 16 + tl, tag, wd[k][x].w);
                        __trap();
                    }
                }
            const float* op = reinterpret_cast<const float*>(&ov[k][0]);
            float* yo = &ys[warp][t][tl * 16];
#pragma unroll
            for (int e = 0; e < 16; e++) {
                const float pv = fz_val(fz_pick(wd[k][e / 7], e % 7));
                const float mv = fz_val(fz_bits(op[e]));
                float acc = 0.f;
                if (fz.rank == 0) { acc += mv; acc += pv; } else { acc += pv; acc += mv; }  // rank order
                const float yv = 0.f + fz_val(fz_bits(acc));
                yo[e] = yv;
                if (wy) yout[(size_t)t * H + c0 + tl * 16 + e] = yv;
            }
        }
        __syncwarp();
    }
    const bf16* sp = s + (size_t)r * groups * 16;
    const int tok = g;
    const bool act = tok < m;
    const float ij = act ? injp[tok * HC + br] : 0.f;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int a = 0; a < HCD_GPW; a++) {
        const int gi = gi0 + a;
        const float sg = __bfloat162float(sp[gi * 16 + g]), sg8 = __bfloat162float(sp[gi * 16 + g + 8]);
        float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const uint32_t ws[4] = {w[a][i].x, w[a][i].y, w[a][i].z, w[a][i].w};
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int k0 = gi * 128 + (i * 2 + h) * 16;
                uint32_t aa[4];
                a_from_w8(ws[h * 2], ws[h * 2 + 1], aa);
                const float* xr = R + (size_t)(act ? tok : 0) * RW + 2 * t4;
                float2 x0 = act ? *reinterpret_cast<const float2*>(xr + k0) : make_float2(0.f, 0.f);
                float2 x1 = act ? *reinterpret_cast<const float2*>(xr + k0 + 8) : make_float2(0.f, 0.f);
                if (act) {
                    const float* yr = &ys[warp][tok][k0 - br * H - c0 + 2 * t4];
                    const float2 y0 = *reinterpret_cast<const float2*>(yr), y1 = *reinterpret_cast<const float2*>(yr + 8);
                    x0.x += ij * y0.x; x0.y += ij * y0.y; x1.x += ij * y1.x; x1.y += ij * y1.y;
                }
                mma16(c, aa, f2h2(x0.x, x0.y), f2h2(x1.x, x1.y));
            }
        }
        acc[0] += c[0] * sg; acc[1] += c[1] * sg; acc[2] += c[2] * sg8; acc[3] += c[3] * sg8;
    }
    const int n0 = 2 * t4, n1 = n0 + 1, row0 = r * 16;
    if (n0 < m) {
        float* pb = P + (((size_t)n0 * HC + br) * HCD_NP + pq) * HCD_ROWS + row0;
        pb[g] = acc[0]; pb[g + 8] = acc[2];
    }
    if (n1 < m) {
        float* pb = P + (((size_t)n1 * HC + br) * HCD_NP + pq) * HCD_ROWS + row0;
        pb[g] = acc[1]; pb[g + 8] = acc[3];
    }
}
// [q35-fzar] clear the words a fused read consumed (grid m rows): push = this card's receive words, pull = the peer's own
// words (over P2P, fenced before this card's next words become visible to that peer). Its own launch, after the reader,
// so k_hc_mid_dec stays as it was (owned by the q35-idle work)
__global__ void k_fz_clear(const FzAr fzc) {
    const unsigned ep = *fzc.epoch;
    for (int g2 = 0; g2 < fzc.ngpu; g2++)
        if (g2 != fzc.rank) {
            uint4* wp = fz_row(fzc, fzc.pull ? g2 : fzc.rank, g2, blockIdx.x, ep);
            for (int i = threadIdx.x; i < (H / 16) * kFzWords; i += blockDim.x) fz_st(wp + i, make_uint4(0u, 0u, 0u, 0u));
        }
    if (fzc.pull) __threadfence_system();
}
// k_hcd_s for batched steps (m > 8): block = (group pair wi, 7 of the 21 row tiles), one warp per tile. The pair's
// 256 inputs of every row (R + inj * y, fp16) are staged in shared memory once per block instead of being loaded and
// converted by each of the 21 tile warps. Per-warp arithmetic and outputs as k_hcd_s (bit-identical).
#ifdef HC_PROF  // bench/hc_bench.cu: per-block phase timestamps
__device__ unsigned long long g_hcprof[4096][4];
__device__ __forceinline__ unsigned long long gtimer() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
#define HCPROF(i) do { if (threadIdx.x == 0) g_hcprof[blockIdx.y * gridDim.x + blockIdx.x][i] = gtimer(); } while (0)
#else
#define HCPROF(i) do {} while (0)
#endif
constexpr int HCDX_TW = 7, HCDX_LD = 2 * 128 + 8;  // tiles per block (21 = 3 x 7), padded row (halves)
template <int NT>
__global__ void __launch_bounds__(32 * HCDX_TW, 2) k_hcd_x(const uint4* __restrict__ q, const bf16* __restrict__ s, const float* __restrict__ R,
                                                        float* __restrict__ P, int m, const float* __restrict__ y = nullptr,
                                                        const float* __restrict__ injp = nullptr) { QE_IDLE_PROBE_SITE;
    __shared__ __align__(16) __half xs[8 * NT][HCDX_LD];
    HCPROF(0);
    const int wi = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    constexpr bool kTail = (HCD_ROWS / 16) % HCDX_TW != 0;
    const int rt = blockIdx.y * HCDX_TW + warp;
    const bool tile_ok = !kTail || rt < HCD_ROWS / 16;
    const int r = tile_ok ? rt : 0;
    const int gi0 = wi * HCD_GPW, br = gi0 / HCD_GPS, pq = (gi0 % HCD_GPS) / HCD_GPW;
    const int g = lane >> 2, t4 = lane & 3;
    constexpr int K = RW, groups = K >> 7;
    const uint4* qp = q + (size_t)r * (K >> 5) * 32 + lane;
    uint4 w[HCD_GPW][4];
#pragma unroll
    for (int a = 0; a < HCD_GPW; a++)
#pragma unroll
        for (int i = 0; i < 4; i++) w[a][i] = __ldg(qp + (size_t)((gi0 + a) * 4 + i) * 32);
    // staging in XC-iteration chunks: every load of a chunk is issued before its first use (2 round trips instead of
    // ~18 dependent ones) with registers left for 2 blocks per SM; same values and arithmetic as one load-convert loop
    constexpr int XN = 8 * NT * 128, XIT = (XN + 32 * HCDX_TW - 1) / (32 * HCDX_TW), XC = (XIT + 1) / 2;
    const bf16* sp = s + (size_t)r * groups * 16;
    float sgv[HCD_GPW], sg8v[HCD_GPW];  // scales with the weights (not after the barrier)
#pragma unroll
    for (int a = 0; a < HCD_GPW; a++) { sgv[a] = __bfloat162float(sp[(gi0 + a) * 16 + g]); sg8v[a] = __bfloat162float(sp[(gi0 + a) * 16 + g + 8]); }
#pragma unroll
    for (int c0 = 0; c0 < XIT; c0 += XC) {
        float2 xv[XC], yv[XC];
        float ijv[XC];
#pragma unroll
        for (int u = 0; u < XC; u++) {  // pairs of columns
            const int idx = threadIdx.x + (c0 + u) * 32 * HCDX_TW, tok = idx >> 7, kk = (idx & 127) * 2;
            xv[u] = make_float2(0.f, 0.f);
            yv[u] = make_float2(0.f, 0.f);
            ijv[u] = 0.f;
            if (c0 + u < XIT && idx < XN && tok < m) {
                const int k = gi0 * 128 + kk;
                xv[u] = *reinterpret_cast<const float2*>(R + (size_t)tok * RW + k);
                if (y) {
                    ijv[u] = injp[tok * HC + br];
                    yv[u] = *reinterpret_cast<const float2*>(y + (size_t)tok * H + k - br * H);
                }
            }
        }
#pragma unroll
        for (int u = 0; u < XC; u++) {
            const int idx = threadIdx.x + (c0 + u) * 32 * HCDX_TW, tok = idx >> 7, kk = (idx & 127) * 2;
            if (c0 + u >= XIT || idx >= XN) break;
            float2 v = xv[u];
            if (y && tok < m) { v.x += ijv[u] * yv[u].x; v.y += ijv[u] * yv[u].y; }
            *reinterpret_cast<uint32_t*>(&xs[tok][kk]) = f2h2(v.x, v.y);
        }
    }
    __syncthreads();
    HCPROF(1);
    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
#pragma unroll
    for (int a = 0; a < HCD_GPW; a++) {
        const int gi = gi0 + a;
        const float sg = sgv[a], sg8 = sg8v[a];
        float c[NT][4];
#pragma unroll
        for (int j = 0; j < NT; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const uint32_t ws[4] = {w[a][i].x, w[a][i].y, w[a][i].z, w[a][i].w};
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int k0 = a * 128 + (i * 2 + h) * 16;
                uint32_t aa[4];
                a_from_w8(ws[h * 2], ws[h * 2 + 1], aa);
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&xs[8 * j + g][k0 + 2 * t4]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&xs[8 * j + g][k0 + 8 + 2 * t4]);
                    mma16(c[j], aa, b0, b1);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NT; j++) {
            acc[j][0] += c[j][0] * sg; acc[j][1] += c[j][1] * sg; acc[j][2] += c[j][2] * sg8; acc[j][3] += c[j][3] * sg8;
        }
    }
#pragma unroll
    for (int j = 0; j < NT; j++) {
        const int n0 = 8 * j + 2 * t4, n1 = n0 + 1, row0 = r * 16;
        if (n0 < m && tile_ok) {
            float* pb = P + (((size_t)n0 * HC + br) * HCD_NP + pq) * HCD_ROWS + row0;
            pb[g] = acc[j][0]; pb[g + 8] = acc[j][2];
        }
        if (n1 < m && tile_ok) {
            float* pb = P + (((size_t)n1 * HC + br) * HCD_NP + pq) * HCD_ROWS + row0;
            pb[g] = acc[j][1]; pb[g + 8] = acc[j][3];
        }
    }
#ifdef HC_PROF
    __syncthreads();
#endif
    HCPROF(2);
}
// per row: u = the 20 group partials summed in order, ss = sum of squares of each stream, rinv, h = silu(z / 4) (fp16),
// inj (as k_hc_mid_pf). grid m, 512 threads.
static_assert(H % 512 == 0, "k_hc_mid_dec: 512-column passes without a tail");
template <bool ELC = false>
__global__ void __launch_bounds__(512) k_hc_mid_dec(const float* __restrict__ P, float* __restrict__ R,
                                                    __half* __restrict__ hh, float* __restrict__ rinv, float* __restrict__ inj,
                                                    const float* __restrict__ y = nullptr, const float* __restrict__ injo = nullptr,
                                                    SteerArg sa = SteerArg(), unsigned* elc_c = nullptr, unsigned elc_need = 0,
                                                    unsigned* elc_done = nullptr) { QE_IDLE_PROBE_SITE;
    // y != nullptr: R += inj_old * y here (k_hcd_s used the same values); inj is overwritten only after the barrier
    const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float red[16][HC];
    __shared__ float ri[HC];
    __shared__ float sdot[HC];
    float q2[HC] = {0.f, 0.f, 0.f, 0.f};
    float* rr = R + (size_t)t * RW;
    // [q35-hcld] the down kernel's partials are complete at entry (plain path): loaded first, summed in the same order
    float pv[HC][HCD_NP];
    if (!ELC && tid < LOWRANK + HC)
#pragma unroll
        for (int i = 0; i < HC; i++)
#pragma unroll
            for (int gq = 0; gq < HCD_NP; gq++) pv[i][gq] = P[((size_t)t * HC + i) * HCD_NP * HCD_ROWS + tid + (size_t)gq * HCD_ROWS];
    float io[HC];
#pragma unroll
    for (int i = 0; i < HC; i++) io[i] = y ? injo[t * HC + i] : 0.f;
    // steering of the previous layer's output fused in (SteerArg): R' = R + c_i w per stream, the down sums of the
    // unsteered R (k_hcd_s) corrected by c_i dw_i (linear in R); c_i = scale (add) or -scale (R_i . w) (project)
    float ssc = 0.f;
    int mode = 0;
    const int svi = steer_row(sa, t, ssc, mode);
    float cst[HC] = {0.f, 0.f, 0.f, 0.f};
    // [q35-elc] elc_c: launched next to k_hcd_s, which reads R + inj * y: R is written only after k_hcd_s is done
    // (the row loads, the update, the sums of squares and rinv run before; same values and order)
    float vk[HC][H / 512];
    if (svi >= 0) {
        if (ELC) elc_wait(elc_c, elc_need, gridDim.x);
        const float* w = sa.w + ((size_t)svi * LAYERS + sa.li) * H;
        float v[HC][H / 512], wv[H / 512];
#pragma unroll
        for (int j = 0; j < H / 512; j++) {
            const int d = tid + j * 512;
            wv[j] = w[d];
            const float yv = y ? y[(size_t)t * H + d] : 0.f;
#pragma unroll
            for (int i = 0; i < HC; i++) {
                float x = rr[i * H + d];
                if (y) x += io[i] * yv;
                v[i][j] = x;
            }
        }
        if (mode == 1) {
#pragma unroll
            for (int i = 0; i < HC; i++) {
                float q = 0.f;
#pragma unroll
                for (int j = 0; j < H / 512; j++) q += v[i][j] * wv[j];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
                if (lane == 0) red[warp][i] = q;
            }
            __syncthreads();
            if (tid < HC) {
                float a = 0.f;
                for (int w2 = 0; w2 < 16; w2++) a += red[w2][tid];
                sdot[tid] = a;
            }
            __syncthreads();
#pragma unroll
            for (int i = 0; i < HC; i++) cst[i] = -ssc * sdot[i];
        } else {
#pragma unroll
            for (int i = 0; i < HC; i++) cst[i] = ssc;
        }
#pragma unroll
        for (int j = 0; j < H / 512; j++)
#pragma unroll
            for (int i = 0; i < HC; i++) {
                const float x = v[i][j] + cst[i] * wv[j];
                rr[i * H + tid + j * 512] = x;
                q2[i] += x * x;
            }
    } else {
        // every load of the row first (5 x (4 + 1) independent loads per thread), then the update and the sums in the
        // former order (bit-identical): the rolled loop waited one load round trip per 512 columns
        float v[HC][H / 512], yv[H / 512];
#pragma unroll
        for (int j = 0; j < H / 512; j++) {
            const int d = tid + j * 512;
            yv[j] = y ? y[(size_t)t * H + d] : 0.f;
#pragma unroll
            for (int i = 0; i < HC; i++) v[i][j] = rr[i * H + d];
        }
#pragma unroll
        for (int j = 0; j < H / 512; j++)
#pragma unroll
            for (int i = 0; i < HC; i++) {
                float x = v[i][j];
                if (y) {
                    x += io[i] * yv[j];
                    if (ELC) vk[i][j] = x;
                    else rr[i * H + tid + j * 512] = x;
                }
                q2[i] += x * x;
            }
    }
#pragma unroll
    for (int i = 0; i < HC; i++) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) q2[i] += __shfl_xor_sync(0xffffffffu, q2[i], o);
        if (lane == 0) red[warp][i] = q2[i];
    }
    __syncthreads();
    if (tid < HC) {
        float a = 0.f;
        for (int w2 = 0; w2 < 16; w2++) a += red[w2][tid];
        ri[tid] = rsqrtf(a / H + EPS);
        rinv[t * HC + tid] = ri[tid];
    }
    __syncthreads();
    if (ELC && svi < 0) {
        elc_wait(elc_c, elc_need, gridDim.x);
        if (y)
#pragma unroll
            for (int j = 0; j < H / 512; j++)
#pragma unroll
                for (int i = 0; i < HC; i++) rr[i * H + tid + j * 512] = vk[i][j];
    }
    if (tid < LOWRANK + HC) {
        float z = 0.f;
#pragma unroll
        for (int i = 0; i < HC; i++) {
            const float* pb = P + ((size_t)t * HC + i) * HCD_NP * HCD_ROWS + tid;
            float u = 0.f;
#pragma unroll
            for (int gq = 0; gq < HCD_NP; gq++) u += ELC ? __ldcg(pb + (size_t)gq * HCD_ROWS) : pv[i][gq];
            if (svi >= 0) u += cst[i] * sa.dw[(((size_t)svi * LAYERS + sa.li) * HC + i) * HCD_ROWS + tid];
            z += u * ri[i];
        }
        if (tid < LOWRANK) hh[(size_t)t * LOWRANK + tid] = __float2half_rn(silu(z / HC));
        else if (inj) inj[t * HC + tid - LOWRANK] = 2.f * sigm(z / HC);
    }
    if (ELC && elc_done) elc_signal(elc_done);
}
// activation capture (make_vector, qe_capture): acc[d] += sum over rows t >= skip of the layer-output residual's
// stream mean (R + inj * y when the update is pending)
__global__ void k_capture(const float* __restrict__ R, const float* __restrict__ inj, const float* __restrict__ y, int m, int skip,
                          float* __restrict__ acc) { QE_IDLE_PROBE_SITE;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= H) return;
    float s = 0.f;
    for (int t = skip; t < m; t++) {
        const float yv = y ? y[(size_t)t * H + d] : 0.f;
#pragma unroll
        for (int i = 0; i < HC; i++) s += R[(size_t)t * RW + i * H + d] + (y ? inj[t * HC + i] * yv : 0.f);
    }
    acc[d] += s * (1.f / HC);
}
// dw of one (vector, layer): sum of the down kernel's group partials of row s, stream s (the order of k_hc_mid_dec)
__global__ void k_steer_dw(const float* __restrict__ P, float* __restrict__ dw) { QE_IDLE_PROBE_SITE;
    const int s = blockIdx.x, r = threadIdx.x;
    if (r >= HCD_ROWS) return;
    const float* pb = P + ((size_t)s * HC + s) * HCD_NP * HCD_ROWS + r;
    float u = 0.f;
    for (int gq = 0; gq < HCD_NP; gq++) u += pb[(size_t)gq * HCD_ROWS];
    dw[s * HCD_ROWS + r] = u;
}

// Up part + mix. Prologue (every block): z_j = sum_i u[t][i][j] * rinv_i, h = silu(z / 4) (fp16, smem); block 0
// writes inj = 2 sigmoid(z[320 + i] / 4). U rows are permuted so a 16-row tile = 4 hidden dims x 4 streams
// (row dd * 4 + i of tile T <-> U row i * 2560 + 4T + dd), INT8 with g64 scales; one warp per tile, K = 320.
// x[t][d] = mean_i sigmoid(U h)[i, d] * R[t][i, d] * rinv_i * (1 + w[i, d]) -> bf16 x and XH xh.
constexpr int HCU_TILES = RW / 16, HCU_KS = LOWRANK / 16, HCU_G = LOWRANK / 64;
// [qfn-tailpf] at a kernel's end: this block's slice of [pf, pf + pfb) into L2 (the next dense op's weights, known when the
// step is built), so the next kernel's first loads hit L2 instead of starting a DRAM round trip after the boundary
__device__ __forceinline__ void tail_prefetch_l2(const char* pf, size_t pfb) {
    if (!pf) return;
    const unsigned nb = gridDim.x * gridDim.y, b = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned nt = blockDim.x * blockDim.y, t = threadIdx.y * blockDim.x + threadIdx.x;
    const size_t sl = (pfb + nb - 1) / nb, b0 = sl * b, b1 = min(pfb, b0 + sl);
    for (size_t o = b0 + (size_t)t * 128; o < b1; o += (size_t)nt * 128) asm volatile("prefetch.global.L2 [%0];" ::"l"(pf + o));
}
template <int NT, bool ELC = false>
__global__ void __launch_bounds__(256, 1) k_hcu(const uint4* __restrict__ q, const __half* __restrict__ s, const float* __restrict__ u,
                                             const float* __restrict__ ss, const float* __restrict__ R, const bf16* __restrict__ nw,
                                             float* __restrict__ inj, bf16* __restrict__ x, __half* __restrict__ xh, int m,
                                             float* __restrict__ yzero = nullptr, const __half* __restrict__ hhg = nullptr,
                                             const float* __restrict__ rinvg = nullptr, const char* __restrict__ pf = nullptr,
                                             size_t pfb = 0, unsigned* elc_c = nullptr, unsigned elc_need = 0) { QE_IDLE_PROBE_SITE;
    // [q35-elc] elc_c: launched next to k_hcd_s / k_hc_mid_dec: the weights are loaded first, then the wait for the mid
    // kernel (R, h, rinv are its outputs; y is still read by the down / mid kernels: cleared after the wait)
    if (yzero && !ELC) {  // the fused residual update consumed y: clear it for the next all-reduce (spread over the blocks)
        if (m > 8) {
            for (int i = (blockIdx.x * 256 + threadIdx.x) * 4; i < m * H; i += gridDim.x * 256 * 4)
                *reinterpret_cast<float4*>(yzero + i) = make_float4(0.f, 0.f, 0.f, 0.f);
        } else if (blockIdx.x == gridDim.x - 1)
            for (int i = threadIdx.x; i < m * H; i += 256) yzero[i] = 0.f;
    }
    HCPROF(0);
    __shared__ __align__(16) __half hs[8 * NT][LOWRANK + 8];
    __shared__ float rinv[8 * NT][HC];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int T = blockIdx.x * 8 + warp;
    uint4 w[HCU_KS / 2];  // weights first: their DRAM latency overlaps the prologue
    float rr[NT][4];      // the epilogue's R values, loaded with the weights (same values, read before any write of R)
    if (T < HCU_TILES) {
        const uint4* qp = q + (size_t)T * (HCU_KS / 2) * 32 + lane;
#pragma unroll
        for (int i = 0; i < HCU_KS / 2; i++) w[i] = __ldg(qp + (size_t)i * 32);
    }
    if (ELC) {
        elc_wait(elc_c, elc_need, gridDim.x);
        if (yzero) {
            if (m > 8) {
                for (int i = (blockIdx.x * 256 + threadIdx.x) * 4; i < m * H; i += gridDim.x * 256 * 4)
                    *reinterpret_cast<float4*>(yzero + i) = make_float4(0.f, 0.f, 0.f, 0.f);
            } else if (blockIdx.x == gridDim.x - 1)
                for (int i = threadIdx.x; i < m * H; i += 256) yzero[i] = 0.f;
        }
    }
    if (T < HCU_TILES) {
        const int g0 = lane >> 2, t40 = lane & 3, i0 = g0 & 3;
#pragma unroll
        for (int j = 0; j < NT; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int dd = (e >> 1) * 2 + (g0 >> 2), tok = 8 * j + 2 * t40 + (e & 1);
                rr[j][e] = tok < m ? (ELC ? __ldcg(R + (size_t)tok * RW + i0 * H + T * 4 + dd) : R[(size_t)tok * RW + i0 * H + T * 4 + dd]) : 0.f;
            }
    }
    if (hhg) {  // h and rinv precomputed (k_hc_mid_dec)
        if (tid < m * HC) rinv[tid / HC][tid % HC] = ELC ? __ldcg(rinvg + tid) : rinvg[tid];
        // 16-byte copies, all loads of the thread issued first (one round trip; rows are 640 / 656 bytes: aligned)
        constexpr int HV = LOWRANK / 8, HIT = (8 * NT * HV + 255) / 256;
        uint4 hv[HIT];
#pragma unroll
        for (int it = 0; it < HIT; it++) {
            const int idx = tid + it * 256;
            if (idx < m * HV) hv[it] = ELC ? __ldcg(reinterpret_cast<const uint4*>(hhg + (size_t)(idx / HV) * LOWRANK) + idx % HV)
                                             : reinterpret_cast<const uint4*>(hhg + (size_t)(idx / HV) * LOWRANK)[idx % HV];
        }
#pragma unroll
        for (int it = 0; it < HIT; it++) {
            const int idx = tid + it * 256;
            if (idx < m * HV) reinterpret_cast<uint4*>(&hs[idx / HV][0])[idx % HV] = hv[it];
        }
    } else {
    if (tid < m * HC) rinv[tid / HC][tid % HC] = rsqrtf(ss[tid] / H + EPS);
    __syncthreads();
    for (int idx = tid; idx < m * (LOWRANK + HC); idx += 256) {
        const int t = idx / (LOWRANK + HC), j = idx % (LOWRANK + HC);
        float z = 0.f;
#pragma unroll
        for (int i = 0; i < HC; i++) z += u[((size_t)t * HC + i) * HCD_ROWS + j] * rinv[t][i];
        if (j < LOWRANK) hs[t][j] = __float2half_rn(silu(z / HC));
        else if (blockIdx.x == 0 && inj) inj[t * HC + j - LOWRANK] = 2.f * sigm(z / HC);
    }
    }
    for (int idx = tid; idx < (8 * NT - m) * (LOWRANK + 8); idx += 256) hs[m + idx / (LOWRANK + 8)][idx % (LOWRANK + 8)] = __float2half_rn(0.f);
    __syncthreads();
    HCPROF(1);
    if (T >= HCU_TILES) return;
    const int g = lane >> 2, t4 = lane & 3;
    const __half* sp = s + (size_t)T * HCU_G * 16;
    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
#pragma unroll
    for (int gi = 0; gi < HCU_G; gi++) {
        float c[NT][4];
#pragma unroll
        for (int j = 0; j < NT; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const uint4 wv = w[gi * 2 + i];
            const uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int k0 = gi * 64 + (i * 2 + h) * 16;
                uint32_t aa[4];
                a_from_w8(ws[h * 2], ws[h * 2 + 1], aa);
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&hs[8 * j + g][k0 + 2 * t4]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&hs[8 * j + g][k0 + 8 + 2 * t4]);
                    mma16(c[j], aa, b0, b1);
                }
            }
        }
        const float sg = __half2float(sp[gi * 16 + g]), sg8 = __half2float(sp[gi * 16 + g + 8]);
#pragma unroll
        for (int j = 0; j < NT; j++) {
            acc[j][0] += c[j][0] * sg; acc[j][1] += c[j][1] * sg; acc[j][2] += c[j][2] * sg8; acc[j][3] += c[j][3] * sg8;
        }
    }
    HCPROF(2);
    // rows g (dd = g / 4, stream g % 4) and g + 8 (dd = 2 + g / 4); tokens 8 j + 2 t4 (+1)
    const int i = g & 3;
#pragma unroll
    for (int j = 0; j < NT; j++) {
        float v[4];
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int dd = (e >> 1) * 2 + (g >> 2), tok = 8 * j + 2 * t4 + (e & 1);
            const int d = T * 4 + dd;
            const float gate = sigm(acc[j][(e >> 1) * 2 + (e & 1)]);
            v[e] = tok < m ? gate * rr[j][e] * rinv[tok][i] * (1.f + __bfloat162float(nw[i * H + d])) : 0.f;
        }
#pragma unroll
        for (int e = 0; e < 4; e++) {
            v[e] += __shfl_xor_sync(0xffffffffu, v[e], 4);
            v[e] += __shfl_xor_sync(0xffffffffu, v[e], 8);
        }
        if (i == 0) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int dd = (e >> 1) * 2 + (g >> 2), tok = 8 * j + 2 * t4 + (e & 1);
                if (tok >= m) continue;
                const int d = T * 4 + dd;
                const float xv = v[e] * (1.f / HC);
                x[(size_t)tok * H + d] = __float2bfloat16(xv);
                if (xh) store_xh(xh + (size_t)tok * H, d, xv);
            }
        }
    }
    tail_prefetch_l2(pf, pfb);  // [qfn-tailpf]
}

// ------------------------------------------------------------------ PLE (layer 1)
// per (row, stream): key_n = norm_key(key_i), q_n = norm_query(R_i), gate = sgnsqrt(<key_n, q_n> / sqrt(H)),
// gv_i = sigmoid(gate) * value, gvn_i = norm_conv(gv_i). grid (HC, m), 256 threads
__global__ void k_ple_gate(const float* __restrict__ key, const float* __restrict__ val, const float* __restrict__ R,
                           const bf16* __restrict__ nk, const bf16* __restrict__ nq, const bf16* __restrict__ nc,
                           float* __restrict__ gv, float* __restrict__ gvn) { QE_IDLE_PROBE_SITE;
    __shared__ float sh[32];
    const int i = blockIdx.x, t = blockIdx.y;
    const float* k = key + (size_t)t * RW + i * H;
    const float* r = R + (size_t)t * RW + i * H;
    float sk = 0.f, sq = 0.f;
    for (int d = threadIdx.x; d < H; d += 256) { sk += k[d] * k[d]; sq += r[d] * r[d]; }
    sk = block_sum<256>(sk, sh);
    sq = block_sum<256>(sq, sh);
    const float ik = rsqrtf(sk / H + EPS), iq = rsqrtf(sq / H + EPS);
    float dot = 0.f;
    for (int d = threadIdx.x; d < H; d += 256)
        dot += (k[d] * ik * (1.f + __bfloat162float(nk[i * H + d]))) * (r[d] * iq * (1.f + __bfloat162float(nq[i * H + d])));
    dot = block_sum<256>(dot, sh) / sqrtf((float)H);
    const float g = copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot);
    const float s = sigm(g);
    const float* v = val + (size_t)t * H;
    float sc = 0.f;
    for (int d = threadIdx.x; d < H; d += 256) { const float a = s * v[d]; sc += a * a; }
    sc = block_sum<256>(sc, sh);
    const float ic = rsqrtf(sc / H + EPS);
    for (int d = threadIdx.x; d < H; d += 256) {
        const float a = s * v[d];
        gv[(size_t)t * RW + i * H + d] = a;
        gvn[(size_t)t * RW + i * H + d] = a * ic * (1.f + __bfloat162float(nc[i * H + d]));
    }
}
// dilated causal conv (k = 4, dilation 3) over gvn with a 9-row history, R += gv + silu(conv); rows in order.
// Deferred commit as k_dn_conv_d: hist holds the committed history, pend [MAXM][RW] the last forward's rows.
__global__ void k_ple_conv(const float* __restrict__ gv, const float* __restrict__ gvn, const bf16* __restrict__ cw,
                           float* __restrict__ hist, float* __restrict__ pend, const int* __restrict__ pn,
                           float* __restrict__ R, int m, bool now = false) { QE_IDLE_PROBE_SITE;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= RW) return;
    float h[9];
#pragma unroll
    for (int j = 0; j < 9; j++) h[j] = hist[j * RW + c];  // h[0] = oldest (t - 9)
    const int n = *pn;
    for (int r = 0; r < n; r++) {
#pragma unroll
        for (int j = 0; j < 8; j++) h[j] = h[j + 1];
        h[8] = pend[(size_t)r * RW + c];
    }
#pragma unroll
    for (int j = 0; j < 9; j++) hist[j * RW + c] = h[j];
    const float w0 = __bfloat162float(cw[c * 4 + 0]), w1 = __bfloat162float(cw[c * 4 + 1]);
    const float w2 = __bfloat162float(cw[c * 4 + 2]), w3 = __bfloat162float(cw[c * 4 + 3]);
    for (int t = 0; t < m; t++) {
        const float cur = gvn[(size_t)t * RW + c];
        if (!now) pend[(size_t)t * RW + c] = cur;
        const float o = w0 * h[0] + w1 * h[3] + w2 * h[6] + w3 * cur;
        R[(size_t)t * RW + c] += gv[(size_t)t * RW + c] + silu(o);
#pragma unroll
        for (int j = 0; j < 8; j++) h[j] = h[j + 1];
        h[8] = cur;
    }
    if (now)
#pragma unroll
        for (int j = 0; j < 9; j++) hist[j * RW + c] = h[j];
}

// ------------------------------------------------------------------ DeltaNet
// causal conv (k = 4) + silu over ch channels, rows in order; history [3][ch] (oldest first)
__global__ void k_dn_conv(const float* __restrict__ proj, int ld, int ch, const bf16* __restrict__ cw,
                          float* __restrict__ hist, float* __restrict__ out, int m) { QE_IDLE_PROBE_SITE;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    float h0 = hist[c], h1 = hist[ch + c], h2 = hist[2 * ch + c];
    const float w0 = __bfloat162float(cw[c * 4]), w1 = __bfloat162float(cw[c * 4 + 1]);
    const float w2 = __bfloat162float(cw[c * 4 + 2]), w3 = __bfloat162float(cw[c * 4 + 3]);
    for (int t = 0; t < m; t++) {
        const float x = proj[(size_t)t * ld + c];
        out[(size_t)t * ch + c] = silu(w0 * h0 + w1 * h1 + w2 * h2 + w3 * x);
        h0 = h1; h1 = h2; h2 = x;
    }
    hist[c] = h0; hist[ch + c] = h1; hist[2 * ch + c] = h2;
}
// one block per local value head, 128 threads (thread j = value column j); S [128 k][128 v] in smem.
// cv rows: [q kl*128][k kl*128][v vl*128]; ab rows [b vl][a vl]; o [m][vl][128]
__global__ void __launch_bounds__(128) k_dn_rec(const float* __restrict__ cv, int ch, int kl, int vl, int k_first,
                                                int v_first, const float* __restrict__ ab, const float* __restrict__ A,
                                                const float* __restrict__ dtb, float* __restrict__ S,
                                                float* __restrict__ o, int m) { QE_IDLE_PROBE_SITE;
    extern __shared__ float sm[];
    float* Ss = sm;               // 128 x 128
    float* qs = sm + 128 * 128;   // 128
    float* ks = qs + 128;         // 128
    __shared__ float red[32];
    const int hv = blockIdx.x, j = threadIdx.x;
    const int kh = (v_first + hv) / (LNV / LNK) - k_first;  // local key head
    float* Sg = S + (size_t)hv * 128 * 128;
    for (int i = j; i < 128 * 128; i += 128) Ss[i] = Sg[i];
    const float Ah = A[hv], dt = dtb[hv];
    for (int t = 0; t < m; t++) {
        const float* row = cv + (size_t)t * ch;
        const float q = row[kh * 128 + j], k = row[kl * 128 + kh * 128 + j], v = row[2 * kl * 128 + hv * 128 + j];
        const float qq = block_sum<128>(q * q, red), kk = block_sum<128>(k * k, red);
        qs[j] = q * rsqrtf(qq + 1e-6f) * rsqrtf(128.f);
        ks[j] = k * rsqrtf(kk + 1e-6f);
        const float b = ab[(size_t)t * dn_ab_ld(vl) + hv], a = ab[(size_t)t * dn_ab_ld(vl) + vl + hv];
        const float beta = sigm(b);
        const float xa = a + dt;
        const float sp = xa > 20.f ? xa : log1pf(__expf(xa));
        const float decay = __expf(Ah * sp);
        __syncthreads();
        float mem = 0.f;
        for (int kk2 = 0; kk2 < 128; kk2++) {
            const float s = Ss[kk2 * 128 + j] * decay;
            Ss[kk2 * 128 + j] = s;
            mem += s * ks[kk2];
        }
        const float delta = (v - mem) * beta;
        float out = 0.f;
        for (int kk2 = 0; kk2 < 128; kk2++) {
            const float s = Ss[kk2 * 128 + j] + ks[kk2] * delta;
            Ss[kk2 * 128 + j] = s;
            out += s * qs[kk2];
        }
        o[((size_t)t * vl + hv) * 128 + j] = out;
        __syncthreads();
    }
    for (int i = j; i < 128 * 128; i += 128) Sg[i] = Ss[i];
}
// Parallel variant: grid (vl heads, 16 column groups of 8 value columns), 128 threads; thread t holds S rows
// [8 (t % 16), +8) of column cg * 8 + t / 16 in registers. State layout ST[head][v][k] (k contiguous).
__global__ void __launch_bounds__(128) k_dn_rec2(const float* __restrict__ cv, int ch, int kl, int vl, int k_first,
                                                 int v_first, const float* __restrict__ ab, const float* __restrict__ A,
                                                 const float* __restrict__ dtb, float* __restrict__ ST,
                                                 float* __restrict__ o, int m) { QE_IDLE_PROBE_SITE;
    __shared__ float qs[128], ks[128];
    __shared__ float red[32];
    const int hv = blockIdx.x, cg = blockIdx.y, t = threadIdx.x;
    const int col = cg * 8 + (t >> 4), kb = (t & 15) * 8;
    const int kh = (v_first + hv) / (LNV / LNK) - k_first;
    float* sp = ST + ((size_t)hv * 128 + col) * 128 + kb;
    float s[8];
    {
        const float4 a = *reinterpret_cast<const float4*>(sp), b = *reinterpret_cast<const float4*>(sp + 4);
        s[0] = a.x; s[1] = a.y; s[2] = a.z; s[3] = a.w; s[4] = b.x; s[5] = b.y; s[6] = b.z; s[7] = b.w;
    }
    const float Ah = A[hv], dt = dtb[hv];
    for (int r = 0; r < m; r++) {
        const float* row = cv + (size_t)r * ch;
        const float q = row[kh * 128 + t], k = row[kl * 128 + kh * 128 + t];
        const float qq = block_sum<128>(q * q, red), kk = block_sum<128>(k * k, red);
        qs[t] = q * rsqrtf(qq + 1e-6f) * rsqrtf(128.f);
        ks[t] = k * rsqrtf(kk + 1e-6f);
        __syncthreads();
        const float b = ab[(size_t)r * dn_ab_ld(vl) + hv], a = ab[(size_t)r * dn_ab_ld(vl) + vl + hv];
        const float beta = sigm(b);
        const float xa = a + dt;
        const float spl = xa > 20.f ? xa : log1pf(__expf(xa));
        const float decay = __expf(Ah * spl);
        float mem = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) { s[i] *= decay; mem += s[i] * ks[kb + i]; }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) mem += __shfl_xor_sync(0xffffffffu, mem, off);
        const float v = row[2 * kl * 128 + hv * 128 + col];
        const float delta = (v - mem) * beta;
        float out = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) { s[i] += ks[kb + i] * delta; out += s[i] * qs[kb + i]; }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) out += __shfl_xor_sync(0xffffffffu, out, off);
        if ((t & 15) == 0) o[((size_t)r * vl + hv) * 128 + col] = out;
    }
    *reinterpret_cast<float4*>(sp) = make_float4(s[0], s[1], s[2], s[3]);
    *reinterpret_cast<float4*>(sp + 4) = make_float4(s[4], s[5], s[6], s[7]);
}
// ---- deferred commit (speculative verify): a forward never commits its rows to the recurrent state; the next
// forward first commits the `*pn` accepted rows of the previous one from their saved inputs, then computes its
// own rows from that state. Plain decoding commits every row one step late (no cost).
// conv: hist [3][ch] = state; pend [MAXM][ch] raw inputs of the last forward (per channel: same thread -> no race)
__global__ void k_dn_conv_d(const float* __restrict__ proj, int ld, int ch, const bf16* __restrict__ cw,
                            float* __restrict__ hist, float* __restrict__ pend, const int* __restrict__ pn,
                            float* __restrict__ out, int m, bool now = false) { QE_IDLE_PROBE_SITE;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    float h0 = hist[c], h1 = hist[ch + c], h2 = hist[2 * ch + c];
    const int n = *pn;
    for (int r = 0; r < n; r++) {
        const float x = pend[(size_t)r * ch + c];
        h0 = h1; h1 = h2; h2 = x;
    }
    hist[c] = h0; hist[ch + c] = h1; hist[2 * ch + c] = h2;
    const float w0 = __bfloat162float(cw[c * 4]), w1 = __bfloat162float(cw[c * 4 + 1]);
    const float w2 = __bfloat162float(cw[c * 4 + 2]), w3 = __bfloat162float(cw[c * 4 + 3]);
    for (int t = 0; t < m; t++) {
        const float x = proj[(size_t)t * ld + c];
        if (!now) pend[(size_t)t * ch + c] = x;
        out[(size_t)t * ch + c] = silu(w0 * h0 + w1 * h1 + w2 * h2 + w3 * x);
        h0 = h1; h1 = h2; h2 = x;
    }
    if (now) { hist[c] = h0; hist[ch + c] = h1; hist[2 * ch + c] = h2; }  // prefill: rows committed at once
}
// row-parallel k_dn_conv_d for prefill chunks (rows committed at once): grid (ceil(ch / 256), ceil(m / 16)); the
// history (after the pending rows of a previous forward) is only read here, k_dn_conv_hist writes the new one after
__device__ __forceinline__ void dn_hist_after_pend(const float* hist, const float* pend, int n, int ch, int c, float& h0,
                                                   float& h1, float& h2) {
    h0 = hist[c]; h1 = hist[ch + c]; h2 = hist[2 * ch + c];
    for (int r = 0; r < n; r++) { const float x = pend[(size_t)r * ch + c]; h0 = h1; h1 = h2; h2 = x; }
}
__global__ void k_dn_conv_par(const float* __restrict__ proj, int ld, int ch, const bf16* __restrict__ cw,
                              const float* __restrict__ hist, const float* __restrict__ pend, const int* __restrict__ pn,
                              float* __restrict__ out, int m) { QE_IDLE_PROBE_SITE;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    const int t0 = blockIdx.y * 16, t1 = min(m, t0 + 16);
    float h0, h1, h2;
    if (t0 >= 3) {
        h0 = proj[(size_t)(t0 - 3) * ld + c]; h1 = proj[(size_t)(t0 - 2) * ld + c]; h2 = proj[(size_t)(t0 - 1) * ld + c];
    } else {
        float a0, a1, a2;
        dn_hist_after_pend(hist, pend, *pn, ch, c, a0, a1, a2);
        float w[6] = {a0, a1, a2, 0.f, 0.f, 0.f};
        for (int t = 0; t < t0; t++) w[3 + t] = proj[(size_t)t * ld + c];
        h0 = w[t0]; h1 = w[t0 + 1]; h2 = w[t0 + 2];
    }
    const float w0 = __bfloat162float(cw[c * 4]), w1 = __bfloat162float(cw[c * 4 + 1]);
    const float w2 = __bfloat162float(cw[c * 4 + 2]), w3 = __bfloat162float(cw[c * 4 + 3]);
    for (int t = t0; t < t1; t++) {
        const float x = proj[(size_t)t * ld + c];
        out[(size_t)t * ch + c] = silu(w0 * h0 + w1 * h1 + w2 * h2 + w3 * x);
        h0 = h1; h1 = h2; h2 = x;
    }
}
__global__ void k_dn_conv_hist(const float* __restrict__ proj, int ld, int ch, float* __restrict__ hist,
                               const float* __restrict__ pend, const int* __restrict__ pn, int m) { QE_IDLE_PROBE_SITE;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    float h0, h1, h2;
    if (m >= 3) {
        h0 = proj[(size_t)(m - 3) * ld + c]; h1 = proj[(size_t)(m - 2) * ld + c]; h2 = proj[(size_t)(m - 1) * ld + c];
    } else {
        dn_hist_after_pend(hist, pend, *pn, ch, c, h0, h1, h2);
        for (int t = 0; t < m; t++) { const float x = proj[(size_t)t * ld + c]; h0 = h1; h1 = h2; h2 = x; }
    }
    hist[c] = h0; hist[ch + c] = h1; hist[2 * ch + c] = h2;
}
// inputs of the chunked delta rule (as dn_qk_kernel of the 27B engine, same arithmetic as k_dn_rec_d): per row
// L2-normalized q (/ sqrt(128)) and k of the local key heads -> qk [m][2][kl][128], decay and beta of the local value
// heads -> gb [m][2][vl]. grid (m, kl + 1), 128 threads
__global__ void k_dn_qk(const float* __restrict__ cv, int ch, int kl, int vl, int k_first, int v_first,
                        const float* __restrict__ ab, const float* __restrict__ A, const float* __restrict__ dtb,
                        float* __restrict__ qk, float* __restrict__ gb, int abn = 1, size_t abst = 0) { QE_IDLE_PROBE_SITE;
    __shared__ float red[32];
    const int r = blockIdx.x, kh = blockIdx.y, t = threadIdx.x;
    if (kh == kl) {
        for (int hv = t; hv < vl; hv += blockDim.x) {
            // [qfn-bdec-abks] abn K-slice partials of the a / b GEMV (stride abst), summed in slice order
            float b = ab[(size_t)r * dn_ab_ld(vl) + hv], a = ab[(size_t)r * dn_ab_ld(vl) + vl + hv];
            for (int sp = 1; sp < abn; sp++) { b += ab[sp * abst + (size_t)r * dn_ab_ld(vl) + hv]; a += ab[sp * abst + (size_t)r * dn_ab_ld(vl) + vl + hv]; }
            const float xa = a + dtb[hv];
            const float spl = xa > 20.f ? xa : log1pf(__expf(xa));
            gb[(size_t)r * 2 * vl + hv] = __expf(A[hv] * spl);
            gb[(size_t)r * 2 * vl + vl + hv] = sigm(b);
        }
        return;
    }
    const float* row = cv + (size_t)r * ch;
    const float q = row[kh * 128 + t], k = row[kl * 128 + kh * 128 + t];
    const float qq = block_sum<128>(q * q, red), kk = block_sum<128>(k * k, red);
    float* o = qk + (size_t)r * 2 * kl * 128;
    o[kh * 128 + t] = q * rsqrtf(qq + 1e-6f) * rsqrtf(128.f);
    o[kl * 128 + kh * 128 + t] = k * rsqrtf(kk + 1e-6f);
}
// recurrence with deferred commit. pend: 2 parity buffers [MAXM][vl][DREC] (k 128, v 128, beta, decay) ; par = this
// forward's parity (the previous forward wrote 1 - par). Blocks of one head share pend, hence the parity buffers.
constexpr int DREC = 2 * 128 + 2;
#define DNP(t) (((t) >> 3) * 12 + ((t) & 7))  // [qfn-gdn-bank] padded index of a q / k entry
constexpr int DNREC_R = 4;  // [q35-dnrec] rows of the barrier-free row loop (4 rows x 2 norms x 4 warps = red[32])
// [q35-dnfuse] OUT: k_dn_out fused in (decode). Each block writes its o columns, the head's last block (ctr[hv], reset by
// it) applies k_dn_out's gated RMSNorm to the head's rows with the same arithmetic (bf16 out to outb); every block
// prefetches its slice of the next weights (pf) as k_dn_out's blocks did
template <bool OUT = false>
__global__ void __launch_bounds__(128) k_dn_rec_d(const float* __restrict__ cv, int ch, int kl, int vl, int k_first,
                                                  int v_first, const float* __restrict__ ab, const float* __restrict__ A,
                                                  const float* __restrict__ dtb, float* __restrict__ ST,
                                                  float* __restrict__ pend, const int* __restrict__ pn,
                                                  const unsigned* __restrict__ step, float* __restrict__ o, int m,
                                                  bool now = false, const float* __restrict__ z = nullptr, int ldz = 0,
                                                  const bf16* __restrict__ nw = nullptr, bf16* __restrict__ outb = nullptr,
                                                  int ldo = 0, unsigned* __restrict__ ctr = nullptr,
                                                  const char* __restrict__ pf = nullptr, size_t pfb = 0) { QE_IDLE_PROBE_SITE;
    // [qfn-gdn-bank] q / k rows padded: lane group (t & 15) reads its 8 entries at a 12-float stride (was 8: a 2-4-way
    // shared-memory bank conflict on the 16 lane groups); same values, same order
    __shared__ __align__(16) float qs[16 * 12], ks[16 * 12];
    __shared__ __align__(16) float qs4[DNREC_R][16 * 12], ks4[DNREC_R][16 * 12];  // [q35-dnrec]
    __shared__ float red[32];
    const int hv = blockIdx.x, cg = blockIdx.y, t = threadIdx.x;
    const int col = cg * 8 + (t >> 4), kb = (t & 15) * 8, kbp = (t & 15) * 12;
    const int kh = (v_first + hv) / (LNV / LNK) - k_first;
    const unsigned par = *step & 1u;
    const float* pold = pend + (size_t)(1u - par) * MAXP * vl * DREC;
    float* pnew = pend + (size_t)par * MAXP * vl * DREC;
    float* sp = ST + ((size_t)hv * 128 + col) * 128 + kb;
    float s[8];
    {
        const float4 a = *reinterpret_cast<const float4*>(sp), b = *reinterpret_cast<const float4*>(sp + 4);
        s[0] = a.x; s[1] = a.y; s[2] = a.z; s[3] = a.w; s[4] = b.x; s[5] = b.y; s[6] = b.z; s[7] = b.w;
    }
    // commit the accepted rows of the previous forward
    const int n = *pn;
    for (int r = 0; r < n; r++) {
        const float* pr = pold + ((size_t)r * vl + hv) * DREC;
        const float beta = pr[256], decay = pr[257];
        float mem = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) { s[i] *= decay; mem += s[i] * pr[kb + i]; }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) mem += __shfl_xor_sync(0xffffffffu, mem, off);
        const float delta = (pr[128 + col] - mem) * beta;
#pragma unroll
        for (int i = 0; i < 8; i++) s[i] += pr[kb + i] * delta;
    }
    *reinterpret_cast<float4*>(sp) = make_float4(s[0], s[1], s[2], s[3]);
    *reinterpret_cast<float4*>(sp + 4) = make_float4(s[4], s[5], s[6], s[7]);
    const float Ah = A[hv], dt = dtb[hv];
    // [q35-dnrec] up to 4 rows (decode / verify): every row's q / k / v / a / b loaded and both norms of all rows reduced
    // in one pass (the same shuffle tree and warp order as block_sum<128>: bitwise), q / k rows kept per row in shared
    // memory, so the row loop has no barrier (was 6 per row)
    if (m <= DNREC_R && !now) {
        float qv[DNREC_R], kv[DNREC_R], vv[DNREC_R], bb[DNREC_R], aa[DNREC_R], sq[2 * DNREC_R];
#pragma unroll
        for (int r = 0; r < DNREC_R; r++) {
            if (r >= m) break;
            const float* row = cv + (size_t)r * ch;
            qv[r] = row[kh * 128 + t];
            kv[r] = row[kl * 128 + kh * 128 + t];
            vv[r] = row[2 * kl * 128 + hv * 128 + col];
            bb[r] = ab[(size_t)r * dn_ab_ld(vl) + hv];
            aa[r] = ab[(size_t)r * dn_ab_ld(vl) + vl + hv];
        }
#pragma unroll
        for (int r = 0; r < DNREC_R; r++) { sq[2 * r] = r < m ? qv[r] * qv[r] : 0.f; sq[2 * r + 1] = r < m ? kv[r] * kv[r] : 0.f; }
#pragma unroll
        for (int u = 0; u < 2 * DNREC_R; u++)
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq[u] += __shfl_xor_sync(0xffffffffu, sq[u], off);
        const int w = t >> 5, l = t & 31;
        if (l == 0)
#pragma unroll
            for (int u = 0; u < 2 * DNREC_R; u++) red[u * 4 + w] = sq[u];
        __syncthreads();
#pragma unroll
        for (int r = 0; r < DNREC_R; r++) {
            if (r >= m) break;
            float qq = 0.f, kk = 0.f;
            for (int i = 0; i < 4; i++) qq += red[(2 * r) * 4 + i];
            for (int i = 0; i < 4; i++) kk += red[(2 * r + 1) * 4 + i];
            qs4[r][DNP(t)] = qv[r] * rsqrtf(qq + 1e-6f) * rsqrtf(128.f);
            ks4[r][DNP(t)] = kv[r] * rsqrtf(kk + 1e-6f);
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < DNREC_R; r++) {
            if (r >= m) break;
            const float beta = sigm(bb[r]);
            const float xa = aa[r] + dt;
            const float spl = xa > 20.f ? xa : log1pf(__expf(xa));
            const float decay = __expf(Ah * spl);
            const float v = vv[r];
            {
                float* pw = pnew + ((size_t)r * vl + hv) * DREC;
                if (cg == 0) {
                    pw[t] = ks4[r][DNP(t)];
                    if (t == 0) { pw[256] = beta; pw[257] = decay; }
                }
                if ((t & 15) == 0) pw[128 + col] = v;
            }
            float mem = 0.f;
#pragma unroll
            for (int i = 0; i < 8; i++) { s[i] *= decay; mem += s[i] * ks4[r][kbp + i]; }
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) mem += __shfl_xor_sync(0xffffffffu, mem, off);
            const float delta = (v - mem) * beta;
            float out = 0.f;
#pragma unroll
            for (int i = 0; i < 8; i++) { s[i] += ks4[r][kbp + i] * delta; out += s[i] * qs4[r][kbp + i]; }
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) out += __shfl_xor_sync(0xffffffffu, out, off);
            if ((t & 15) == 0) o[((size_t)r * vl + hv) * 128 + col] = out;
        }
    } else
    for (int r = 0; r < m; r++) {
        const float* row = cv + (size_t)r * ch;
        const float q = row[kh * 128 + t], k = row[kl * 128 + kh * 128 + t];
        const float qq = block_sum<128>(q * q, red), kk = block_sum<128>(k * k, red);
        qs[DNP(t)] = q * rsqrtf(qq + 1e-6f) * rsqrtf(128.f);
        ks[DNP(t)] = k * rsqrtf(kk + 1e-6f);
        __syncthreads();
        const float b = ab[(size_t)r * dn_ab_ld(vl) + hv], a = ab[(size_t)r * dn_ab_ld(vl) + vl + hv];
        const float beta = sigm(b);
        const float xa = a + dt;
        const float spl = xa > 20.f ? xa : log1pf(__expf(xa));
        const float decay = __expf(Ah * spl);
        const float v = row[2 * kl * 128 + hv * 128 + col];
        if (!now) {
            float* pw = pnew + ((size_t)r * vl + hv) * DREC;
            if (cg == 0) {
                pw[t] = ks[DNP(t)];
                if (t == 0) { pw[256] = beta; pw[257] = decay; }
            }
            if ((t & 15) == 0) pw[128 + col] = v;
        }
        float mem = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) { s[i] *= decay; mem += s[i] * ks[kbp + i]; }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) mem += __shfl_xor_sync(0xffffffffu, mem, off);
        const float delta = (v - mem) * beta;
        float out = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) { s[i] += ks[kbp + i] * delta; out += s[i] * qs[kbp + i]; }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) out += __shfl_xor_sync(0xffffffffu, out, off);
        if ((t & 15) == 0) o[((size_t)r * vl + hv) * 128 + col] = out;
        __syncthreads();
    }
    if (now) {  // prefill: the rows are committed at once
        *reinterpret_cast<float4*>(sp) = make_float4(s[0], s[1], s[2], s[3]);
        *reinterpret_cast<float4*>(sp + 4) = make_float4(s[4], s[5], s[6], s[7]);
    }
    if constexpr (OUT) {
        __shared__ unsigned s_last;
        __threadfence();
        __syncthreads();
        if (t == 0) s_last = atomicAdd(ctr + hv, 1u) == gridDim.y - 1;
        __syncthreads();
        if (s_last) {
            if (t == 0) ctr[hv] = 0u;
            for (int r = 0; r < m; r++) {  // = k_dn_out of (hv, r): j = t
                const float v = __ldcg(o + ((size_t)r * vl + hv) * 128 + t);
                const float ss = block_sum<128>(v * v, red);
                const float nn = __bfloat162float(__float2bfloat16(v * rsqrtf(ss / 128.f + EPS)));
                const float rr = __bfloat162float(nw[t]) * nn * sigm(z[(size_t)r * ldz + hv * 128 + t]);
                outb[(size_t)r * ldo + hv * 128 + t] = __float2bfloat16(rr);
            }
        }
        tail_prefetch_l2(pf, pfb);
    }
}
// [q35-ahead] step s (1-based count of spec steps on this card) may write em_ only after the host has read step s-1's
// tokens (*ack = steps the host finished): a launched-ahead step never overwrites tokens the host has not read
__global__ void k_ack_wait(unsigned* __restrict__ seq, const volatile unsigned* ack) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x != 0) return;
    const unsigned s = atomicAdd(seq, 1u) + 1u;
    while ((int)(*ack + 1u - s) < 0) {}
}
__global__ void k_step_bump(unsigned* step) { QE_IDLE_PROBE_SITE; *step += 1u; }
// gated RMSNorm per value head: bf16(w * bf16(rms(o))) * sigmoid(z) -> XH (row stride ldo halves)
__global__ void k_dn_out(const float* __restrict__ o, const float* __restrict__ z, int ldz, const bf16* __restrict__ w,
                         int vl, __half* __restrict__ out, int ldo, bf16* __restrict__ outb = nullptr,
                         const char* __restrict__ pf = nullptr, size_t pfb = 0) { QE_IDLE_PROBE_SITE;
    __shared__ float red[32];
    const int hv = blockIdx.x, t = blockIdx.y, j = threadIdx.x;
    const float v = o[((size_t)t * vl + hv) * 128 + j];
    const float ss = block_sum<128>(v * v, red);
    const float n = __bfloat162float(__float2bfloat16(v * rsqrtf(ss / 128.f + EPS)));
    const float r = __bfloat162float(w[j]) * n * sigm(z[(size_t)t * ldz + hv * 128 + j]);
    if (outb) outb[(size_t)t * ldo + hv * 128 + j] = __float2bfloat16(r);
    else store_xh(out + (size_t)t * ldo, hv * 128 + j, r);
    tail_prefetch_l2(pf, pfb);  // [qfn-tailpf]
}

// ------------------------------------------------------------------ QSA
__device__ __forceinline__ int own_row(const Plan& p, int pos) {  // -1: not owned
    const int r = pos % p.period - p.own0;
    if (r < 0 || r >= p.own) return -1;
    return pos / p.period * p.own + r;
}
// ---- KV streaming (FLASH_KV_STREAM): the K / V rows + scales of every logical row live in mapped pinned host memory
// (hk / hv / hks / hvs, [logical rows][2][256] as the device arrays), VRAM keeps a block cache per layer: physical
// block i = device rows [4 i, 4 i + 4) of kc / vc / ks / vs. pt[logical block] = physical block or -1 (not cached:
// readers fall back to the host row). Logical row g = region start row + owned row of the sequence. pt == nullptr:
// no streaming (device rows = logical rows, as before).
// K / V row pointers and scales of the sequence row r (region start rb) for kv head kvh. K4 (4-bit rows, kv4_mode):
// 128 bytes of nibbles per (row, kv head), the scale pointer at its 8 fp16 group scales (4 floats)
template <bool K4 = false>
__device__ __forceinline__ void kv_rowp(const KvMap& km, const uint8_t* kc, const uint8_t* vc, const float* ks,
                                        const float* vs, size_t rb, int r, int kvh, const uint8_t*& kp,
                                        const uint8_t*& vp, const float*& ksp, const float*& vsp) {
    constexpr size_t HB = K4 ? HD / 2 : HD, SF = K4 ? 4 : 1;
    size_t row = (size_t)r;
    if (km.pt) {
        const size_t g = rb + (size_t)r;
        const int b = km.pt[g >> 2];
        if (b >= 0) row = (size_t)b * 4 + (g & 3);
        else { kc = km.hk; vc = km.hv; ks = km.hks; vs = km.hvs; row = g; }
    }
    kp = kc + (row * NKV + kvh) * HB;
    vp = vc + (row * NKV + kvh) * HB;
    ksp = ks + (row * NKV + kvh) * SF;
    vsp = vs + (row * NKV + kvh) * SF;
}
// a slot region's K / V / scale arrays (region start row rb)
template <bool K4 = false, typename P8, typename PF>  // (P8 / PF: the kernels' __restrict__ pointer parameters)
__device__ __forceinline__ void kv_region(size_t rb, P8& kc, P8& vc, PF& ks, PF& vs) {
    constexpr size_t HB = K4 ? HD / 2 : HD, SF = K4 ? 4 : 1;
    kc += rb * NKV * HB; vc += rb * NKV * HB; ks += rb * NKV * SF; vs += rb * NKV * SF;
}
// ---- 4-bit K / V ([qfn-kv4-real]; design from the gate [qfn-kv4-gate])
// 8 nibbles (one 32-bit word: byte i = code 2i | code 2i + 1 << 4) -> 8 fp16 values (code - 7.5) x s in 4 half2 words,
// dims in order. 1024 + code is exact in fp16 (0x6400 | code), minus 1032 = code - 8 exact, then one rounding: (code - 8)
// s + s / 2 (hs = s / 2, exact)
__device__ __forceinline__ void n4x8_h(uint32_t w, __half2 s, __half2 hs, uint32_t* o) {
    const uint32_t x = w & 0x0F0F0F0Fu, y = (w >> 4) & 0x0F0F0F0Fu;
    const uint32_t lo = __byte_perm(x, y, 0x5140), hi = __byte_perm(x, y, 0x7362);  // codes 0..3 / 4..7 as bytes
    const uint32_t p[4] = {__byte_perm(lo, 0x64u, 0x4140), __byte_perm(lo, 0x64u, 0x4342), __byte_perm(hi, 0x64u, 0x4140),
                           __byte_perm(hi, 0x64u, 0x4342)};
    const __half2 c8 = __halves2half2(__ushort_as_half((unsigned short)0x6408u), __ushort_as_half((unsigned short)0x6408u));  // 1032
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const __half2 v = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&p[i]), c8), s, hs);
        o[i] = *reinterpret_cast<const uint32_t*>(&v);
    }
}
// one 32-dim group (16 bytes of nibbles) with its fp16 scale -> 32 fp16 values at dst (4 uint4, 16-byte aligned)
__device__ __forceinline__ void n4x32_st(uint4 w, unsigned short sb, __half* dst) {
    const __half sh = __ushort_as_half(sb);
    const __half2 s = __halves2half2(sh, sh), hs = __hmul2(s, __float2half2_rn(0.5f));
    uint32_t o[16];
    n4x8_h(w.x, s, hs, o); n4x8_h(w.y, s, hs, o + 4); n4x8_h(w.z, s, hs, o + 8); n4x8_h(w.w, s, hs, o + 12);
    uint4* d = reinterpret_cast<uint4*>(dst);
    d[0] = make_uint4(o[0], o[1], o[2], o[3]); d[1] = make_uint4(o[4], o[5], o[6], o[7]);
    d[2] = make_uint4(o[8], o[9], o[10], o[11]); d[3] = make_uint4(o[12], o[13], o[14], o[15]);
}
// q (24 heads), k, v (2 heads) of row t: RMSNorm (1 + w) + partial RoPE (64 dims, rotate_half) -> qb [m][24 + 4][256]
// one 256-value row through the 4-bit format and back (FLASH_KV4_EMU), thread d holds value d; xs: 256 floats of smem.
// Block-uniform call (every thread of the block). Rotation: y = H D x / 16 (H Walsh-Hadamard, D random signs), its
// inverse x = D H y / 16.
__device__ __forceinline__ float kv4_sign(int d) { return ((unsigned)(d + 1) * 2654435761u) >> 31 ? -1.f : 1.f; }
__device__ float kv4_fwht(float v, int d, float* xs) {
    __syncthreads();
    xs[d] = v;
    for (int b = 1; b < HD; b <<= 1) {
        __syncthreads();
        const float a = xs[d], c = xs[d ^ b];
        __syncthreads();
        xs[d] = (d & b) ? c - a : a + c;
    }
    __syncthreads();
    return xs[d] * (1.f / 16.f);
}
#if QE_KV4_EMU
__device__ float kv4_emu_row(float x, int d, bool rot, float* xs, bool l8 = false) {
    const float hl = l8 ? 127.5f : 7.5f, top = l8 ? 255.f : 15.f;
    float y = rot ? kv4_fwht(x * kv4_sign(d), d, xs) : x;
    // group of 32 = this warp: absmax, then the clip ratio with the least squared error
    float am = fabsf(y);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    float best = INFINITY, out = 0.f;
#pragma unroll
    for (int c = 0; c < 4; c++) {
        const float s = __half2float(__float2half(am * (1.f - 0.1f * c) / hl));
        float q = 0.f;
        if (s > 0.f) {
            const float n = fminf(fmaxf(floorf(y / s) + hl + 0.5f, 0.f), top);
            q = (n - hl) * s;
        }
        float e = (q - y) * (q - y);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
        if (e < best) { best = e; out = q; }
    }
    return rot ? kv4_fwht(out, d, xs) * kv4_sign(d) : out;
}
#endif
// the 4-bit code of value y (thread d of a 256-thread block holding dim d, rotated) in its group of 32 (= this warp):
// absmax, then the clip ratio (1, 0.9, 0.8, 0.7) whose fp16 scale gives the least squared error over the group; levels
// (code - 7.5) s, code = clamp(floor(y / s) + 8, 0, 15). A zero group: scale 0 (reads as zeros). A group with a NaN /
// Inf value: scale NaN, so the whole group reads as NaN and the fault propagates as in FP8 (guards see it). The
// warp sums are butterflies (every lane the same value: a + b = b + a), so the lanes agree on the clip.
// Saturating by construction: the group range is capped at KV4_VMAX (larger values clamp to the top level), so every
// dequantised K / V value has |x| <= 7.5 s <= KV4_VMAX = 2048 and the fp16 scale is finite. The readers' fp16 sums:
// k_qsa_pfsel's PVH tile (16 keys, P <= 1) <= 16 x 2048 = 32,768 < 65,504; its fp16 Q.K chains (QKH) are bounded by
// the q / k norm weights, checked at load (Worker::alloc_state, kv4_qkh_ok_; fp32 Q.K where the bound fails)
constexpr float KV4_VMAX = 2048.f;
__device__ __forceinline__ void kv4_code(float y, int& code, unsigned short& sb) {
    float am = fabsf(y);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    am = fminf(am, KV4_VMAX);
    float best = INFINITY;
    code = 8;
    sb = 0;
    if (__any_sync(0xffffffffu, !isfinite(y))) {  // (fmaxf / fminf drop NaN, the cap drops Inf: test the values themselves)
        sb = 0x7e00u;  // fp16 NaN
        return;
    }
#pragma unroll
    for (int c = 0; c < 4; c++) {
        const __half sh = __float2half(am * (1.f - 0.1f * c) / 7.5f);
        const float s = __half2float(sh);
        int n = 8;
        float q = 0.f;
        if (s > 0.f) {
            n = (int)fminf(fmaxf(floorf(y / s) + 8.f, 0.f), 15.f);
            q = ((float)n - 7.5f) * s;
        }
        float e = (q - y) * (q - y);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
        if (e < best) { best = e; code = n; sb = __half_as_ushort(sh); }
    }
}
// (q heads, k0, k1, v0, v1); owned rows also go to the fp8 cache. grid (28, m), 256 threads
// K4 (FLASH_KV_BITS=4): every row (q, k, v) is rotated after RoPE (kv4_fwht: q.k unchanged, V rotated back in the
// combine), owned k / v rows go to the 4-bit cache (K4 = false: master's FP8 writer)
// [q35-xll] q word format, head-aligned: per q head 43 words of 6 fp16 values (q / 16) + the exchange number s
// [q4int2-review L1] the tagged-word exchanges share their slots with the flag-based ones (raw fp16 / fp32 data): the tag
// word is a NaN pattern (0x7FC00000 | 22 bits of s) that finite data can never produce (fp32 quiet NaN, or an fp16 NaN in
// the high half of an fp16 pair); stale tagged words hold s - 2's tag
__device__ __forceinline__ unsigned xll_tag(unsigned s) { return 0x7FC00000u | (s & 0x003FFFFFu); }
constexpr int kQllHW = (HD + 5) / 6;                // words per head (43)
static_assert(NKV == 2, "[q4int2-review L15] the tagged q path assumes NKV == 2 (k_qsa_dec's group of NQ / NKV heads in qls)");
// [qfn4-xll-epoch] review L2: the tag holds 22 bits of s, so a word left in a slot from exchange s0 would pass as s0 +
// k 2^22 (same parity). Each tagged consumer of exchange s clears the tag words of the OTHER slot (written at s - 1,
// read by then on this card; the peers write it again only at s + 1, after this card's output of s), rows 0..7, so a
// slot only holds words of its last exchange (left: a run of > 2^22 exchanges with no tagged exchange of one parity)
constexpr int kXllRows = 8;  // rows of a tagged exchange (mr <= 8)
// [q35-xll] fused q send of k_qsa_prep (decode, the ranks of xll_ranks_ok): the q-head blocks also store their head's
// tagged words into every peer's slot (the words k_qxsend16_ll would store: same fp16 values)
// [qfn4-xllf3] xd[g] = peer g's receive buffer (nullptr: this card / no send); rw = words per row (QPC x kQllHW)
struct QllSend { float* xd[4] = {}; const unsigned* xseq = nullptr; size_t rank_off = 0, slot_floats = 0; unsigned slot_mask = 0; int rw = 0; };
template <bool K4 = false>
// proj rows [q nqp heads (global qh0..)][gate local][k 2][v 2]; grid (nqp + 4, m)
__global__ void k_qsa_prep(const float* __restrict__ proj, int ld, const bf16* __restrict__ qn, const bf16* __restrict__ kn,
                           const int* __restrict__ pos0, float* __restrict__ qb, uint8_t* __restrict__ kc,
                           uint8_t* __restrict__ vc, float* __restrict__ ks, float* __restrict__ vs, Plan p, int nqp, int qh0,
                           const int* __restrict__ rpos = nullptr, const int* __restrict__ rbase = nullptr,
                           const int* __restrict__ rsl = nullptr, KvMap km = KvMap(), QllSend qsend = QllSend()) { QE_IDLE_PROBE_SITE;
    __shared__ float red[32];
    __shared__ float xs[HD];
    const int hb = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const int h = hb < nqp ? qh0 + hb : NQ + hb - nqp;  // q head (global) or NQ + {k0, k1, v0, v1}
    // batched rows (rpos / rbase, flash_batch.cuh): the row's own position and KV region (first row of its slot)
    const int pos = rpos ? rpos[t] : *pos0 + t;
    const size_t rb0 = rbase ? (size_t)rbase[t] : 0;
    if (rbase && !km.pt) kv_region<K4>(rb0, kc, vc, ks, vs);
    const int kvo = (nqp + (p.q1 - p.q0)) * HD;
    const float* src;
    const bf16* w = nullptr;
    if (h < NQ) { src = proj + (size_t)t * ld + hb * HD; w = qn; }
    else if (h < NQ + 2) { src = proj + (size_t)t * ld + kvo + (h - NQ) * HD; w = kn; }
    else src = proj + (size_t)t * ld + kvo + 2 * HD + (h - NQ - 2) * HD;
    float x = src[d];
    if (w) {
        const float ss = block_sum<256>(x * x, red);
        x = x * rsqrtf(ss / HD + EPS) * (1.f + __bfloat162float(w[d]));
        xs[d] = x;
        __syncthreads();
        if (d < ROT) {
            const int i = d & 31;
            const float f = rope_freq(pos, i, rsl ? rsl[t] : -1);
            float sn, cs;
            rope_sc(f, &sn, &cs);
            x = d < 32 ? xs[d] * cs - xs[d + 32] * sn : xs[d] * cs + xs[d - 32] * sn;
        }
    }
    if constexpr (K4) x = kv4_fwht(x * kv4_sign(d), d, xs);  // (block-uniform: every block of the launch)
    qb[((size_t)t * (NQ + 4) + h) * HD + d] = x;
    if (qsend.xseq && h < NQ) {  // [q35-xll] this head's tagged q words to every peer (block-uniform branch)
        __shared__ float qx[HD];
        qx[d] = x;
        __syncthreads();
        if (d < kQllHW) {
            const unsigned s = *qsend.xseq + 1;
            constexpr float k = 1.f / 16.f;
            unsigned u[3];
#pragma unroll
            for (int j = 0; j < 3; j++) {
                const int c = 6 * d + 2 * j;
                u[j] = c < HD ? f2h2(qx[c] * k, qx[c + 1] * k) : 0u;
            }
            // (slot_floats = ngpu x XROWS x qper, rank_off = rank x XROWS x qper: k_qxsend16_ll's slot of this sender)
#pragma unroll
            for (int g = 0; g < 4; g++) {
                if (!qsend.xd[g]) continue;
                uint4* dst = reinterpret_cast<uint4*>(qsend.xd[g] + (size_t)(s & qsend.slot_mask) * qsend.slot_floats + qsend.rank_off) +
                             (size_t)t * qsend.rw + hb * kQllHW + d;
                asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(dst), "r"(u[0]), "r"(u[1]), "r"(u[2]), "r"(xll_tag(s)) : "memory");
            }
        }
    }
    if (h >= NQ) {  // k / v -> cache if owned (fp8 e4m3, scale per (row, head))
        const int row = own_row(p, pos);
        if (row < 0) return;
        if constexpr (K4) {  // 4-bit: nibble byte d / 2 from the even threads, the group's fp16 scale from lane 0 of each warp
            int n;
            unsigned short sb;
            kv4_code(x, n, sb);
            const int n1 = __shfl_down_sync(0xffffffffu, n, 1);
            const uint8_t byte = (uint8_t)(n | (n1 << 4));
            const int kvh = (h - NQ) & 1;
            const bool isk = h < NQ + 2;
            const bool wb = !(d & 1), ws = (d & 31) == 0;
            if (km.pt) {  // streaming: the host row always (write-through), the cached block's row when it is resident
                const size_t g = rb0 + (size_t)row;
                if (wb) __stwt((isk ? km.hk : km.hv) + (g * NKV + kvh) * (HD / 2) + (d >> 1), byte);
                if (ws) __stwt(reinterpret_cast<unsigned short*>(isk ? km.hks : km.hvs) + (g * NKV + kvh) * 8 + (d >> 5), sb);
                const int b = km.pt[g >> 2];
                if (b < 0) return;
                const size_t pr = (size_t)b * 4 + (g & 3);
                if (wb) (isk ? kc : vc)[(pr * NKV + kvh) * (HD / 2) + (d >> 1)] = byte;
                if (ws) reinterpret_cast<unsigned short*>(isk ? ks : vs)[(pr * NKV + kvh) * 8 + (d >> 5)] = sb;
                return;
            }
            if (wb) (isk ? kc : vc)[((size_t)row * NKV + kvh) * (HD / 2) + (d >> 1)] = byte;
            if (ws) reinterpret_cast<unsigned short*>(isk ? ks : vs)[((size_t)row * NKV + kvh) * 8 + (d >> 5)] = sb;
            return;
        }
#if QE_KV4_EMU
        if (const int em = g_kv4emu; em & (h < NQ + 2 ? 1 : 2)) x = kv4_emu_row(x, d, !(em & 4) && !((em & 16) && h >= NQ + 2), xs, em & 8);
#endif
        const float mx = block_max<256>(fabsf(x), red);
        const float sc = mx > 0.f ? mx / 448.f : 1.f;
        const int kvh = (h - NQ) & 1;
        const bool isk = h < NQ + 2;
        __nv_fp8_e4m3 q8(x / sc);
        const uint8_t q8b = *reinterpret_cast<uint8_t*>(&q8);
        if (km.pt) {  // streaming: the host row always (write-through), the cached block's row when it is resident
            const size_t g = rb0 + (size_t)row;
            __stwt((isk ? km.hk : km.hv) + (g * NKV + kvh) * HD + d, q8b);
            if (d == 0) __stwt((isk ? km.hks : km.hvs) + g * NKV + kvh, sc);
            const int b = km.pt[g >> 2];
            if (b < 0) return;
            const size_t pr = (size_t)b * 4 + (g & 3);
            (isk ? kc : vc)[(pr * NKV + kvh) * HD + d] = q8b;
            if (d == 0) (isk ? ks : vs)[pr * NKV + kvh] = sc;
            return;
        }
        (isk ? kc : vc)[((size_t)row * NKV + kvh) * HD + d] = q8b;
        if (d == 0) (isk ? ks : vs)[row * NKV + kvh] = sc;
    }
}
// indexer: q heads (layernorm 1 + w, RoPE at pos), raw key into the tail ring; a completed block of 4 is pooled
// (mean, layernorm, RoPE at the block start) and stored by its owner. Rows in order: one block, 128 threads.
__global__ void k_idx_prep(const float* __restrict__ ip, int ld, const bf16* __restrict__ qn, const bf16* __restrict__ kn,
                           const int* __restrict__ pos0, float* __restrict__ iq, float* __restrict__ tail,
                           bf16* __restrict__ ikb, Plan p, int m, const int* __restrict__ kvb0 = nullptr) { QE_IDLE_PROBE_SITE;
    __shared__ float red[32];
    __shared__ float xs[IDX_HD];
    const int d = threadIdx.x;
    if (kvb0) ikb += (size_t)(*kvb0 / IDX_R) * IDX_HD;  // slot region (rows)
    auto norm_rope = [&](float x, const bf16* w, int pos) {
        const float ss = block_sum<128>(x * x, red);
        x = x * rsqrtf(ss / IDX_HD + EPS) * (1.f + __bfloat162float(w[d]));
        __syncthreads();
        xs[d] = x;
        __syncthreads();
        if (d < ROT) {
            const int i = d & 31;
            const float f = rope_freq(pos, i);
            float sn, cs;
            rope_sc(f, &sn, &cs);
            x = d < 32 ? xs[d] * cs - xs[d + 32] * sn : xs[d] * cs + xs[d - 32] * sn;
        }
        return x;
    };
    for (int t = 0; t < m; t++) {
        const int pos = *pos0 + t;
        for (int h = 0; h < IDX_NH; h++) iq[((size_t)t * IDX_NH + h) * IDX_HD + d] = norm_rope(ip[(size_t)t * ld + h * IDX_HD + d], qn, pos);
        const float rk = __bfloat162float(__float2bfloat16(ip[(size_t)t * ld + IDX_NH * IDX_HD + d]));
        tail[(pos & (IDX_TAIL - 1)) * IDX_HD + d] = rk;
        __syncthreads();
        if ((pos & 3) == 3) {
            float s = 0.f;
            for (int i = 0; i < 4; i++) s += tail[((pos - i) & (IDX_TAIL - 1)) * IDX_HD + d];
            const float pooled = __bfloat162float(__float2bfloat16(s * 0.25f));
            const float kr = norm_rope(pooled, kn, pos - 3);
            const int row = own_row(p, pos - 3);
            if (row >= 0) ikb[(size_t)(row >> 2) * IDX_HD + d] = __float2bfloat16(kr);
        }
        __syncthreads();
    }
}
// Row-parallel k_idx_prep for prefill chunks: grid m, block t does the q heads of row t and, when pos_t closes a
// block of 4, its pooled key (raw keys of earlier rows from ip or, before the chunk, from tail). The tail update
// (last raw keys of the chunk) is k_idx_tail, launched after.
__global__ void k_idx_prep_rows(const float* __restrict__ ip, int ld, const bf16* __restrict__ qn, const bf16* __restrict__ kn,
                                const int* __restrict__ pos0, float* __restrict__ iq, const float* __restrict__ tail,
                                bf16* __restrict__ ikb, Plan p, const int* __restrict__ kvb0 = nullptr) { QE_IDLE_PROBE_SITE;
    __shared__ float red[32];
    __shared__ float xs[IDX_HD];
    const int d = threadIdx.x, t = blockIdx.x;
    const int pos = *pos0 + t;
    if (kvb0) ikb += (size_t)(*kvb0 / IDX_R) * IDX_HD;  // slot region (rows)
    auto norm_rope = [&](float x, const bf16* w, int ps) {
        const float ss = block_sum<128>(x * x, red);
        x = x * rsqrtf(ss / IDX_HD + EPS) * (1.f + __bfloat162float(w[d]));
        __syncthreads();
        xs[d] = x;
        __syncthreads();
        if (d < ROT) {
            const int i = d & 31;
            const float f = rope_freq(ps, i);
            float sn, cs;
            rope_sc(f, &sn, &cs);
            x = d < 32 ? xs[d] * cs - xs[d + 32] * sn : xs[d] * cs + xs[d - 32] * sn;
        }
        return x;
    };
    for (int h = 0; h < IDX_NH; h++) iq[((size_t)t * IDX_NH + h) * IDX_HD + d] = norm_rope(ip[(size_t)t * ld + h * IDX_HD + d], qn, pos);
    if ((pos & 3) == 3) {
        float s = 0.f;
        for (int i = 0; i < 4; i++) {
            const int tt = t - i;
            s += tt >= 0 ? __bfloat162float(__float2bfloat16(ip[(size_t)tt * ld + IDX_NH * IDX_HD + d])) : tail[((pos - i) & (IDX_TAIL - 1)) * IDX_HD + d];
        }
        const float pooled = __bfloat162float(__float2bfloat16(s * 0.25f));
        const float kr = norm_rope(pooled, kn, pos - 3);
        const int row = own_row(p, pos - 3);
        if (row >= 0) ikb[(size_t)(row >> 2) * IDX_HD + d] = __float2bfloat16(kr);
    }
}
__global__ void k_idx_tail(const float* __restrict__ ip, int ld, const int* __restrict__ pos0, float* __restrict__ tail, int m) { QE_IDLE_PROBE_SITE;
    const int d = threadIdx.x;
    // every row (a verify step's accepted rows can be any prefix of them), the last IDX_TAIL of a prefill chunk
    for (int t = max(0, m - IDX_TAIL); t < m; t++)
        tail[((*pos0 + t) & (IDX_TAIL - 1)) * IDX_HD + d] = __bfloat162float(__float2bfloat16(ip[(size_t)t * ld + IDX_NH * IDX_HD + d]));
}
// Partial attention of all 24 q heads over the keys this card owns with position <= pos_t (short context:
// every key selected). out row [24][HD + 2]: unnormalized sum, max, sum of exp. grid (24, m), 256 threads.
__global__ void k_qsa_attn(const float* __restrict__ qb, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
                           const float* __restrict__ ks, const float* __restrict__ vs, const int* __restrict__ pos0,
                           float* __restrict__ out, Plan p, const int* __restrict__ kvb0 = nullptr) { QE_IDLE_PROBE_SITE;
    __shared__ float qs[HD];
    __shared__ float wm[8], wl[8];
    __shared__ float wacc[8][HD];
    const int h = blockIdx.x, t = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (kvb0) { const size_t rb = *kvb0; kc += rb * NKV * HD; vc += rb * NKV * HD; ks += rb * NKV; vs += rb * NKV; }  // slot region
    const int kvh = h / (NQ / NKV);
    const int pos = *pos0 + t;
    qs[threadIdx.x] = qb[((size_t)t * (NQ + 4) + h) * HD + threadIdx.x] * (1.f / 16.f);
    __syncthreads();
    float q8[8];
#pragma unroll
    for (int e = 0; e < 8; e++) q8[e] = qs[lane * 8 + e];
    float mx = -INFINITY, l = 0.f, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    // owned positions <= pos: rows 0..nrows-1 where row r <-> position (r / own) * period + own0 + r % own
    const int nper = pos / p.period, rem = pos % p.period - p.own0;
    const int nrows = nper * p.own + (rem < 0 ? 0 : min(rem + 1, p.own));
    for (int r = warp; r < nrows; r += 8) {
        const uint8_t* kr = kc + ((size_t)r * NKV + kvh) * HD + lane * 8;
        const uint2 kw = *reinterpret_cast<const uint2*>(kr);
        const uint8_t* kb = reinterpret_cast<const uint8_t*>(&kw);
        float s = 0.f;
#pragma unroll
        for (int e = 0; e < 8; e++) s += q8[e] * float(*reinterpret_cast<const __nv_fp8_e4m3*>(kb + e));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        s *= ks[r * NKV + kvh];
        const float nm = fmaxf(mx, s);
        const float c = __expf(mx - nm), e1 = __expf(s - nm);
        l = l * c + e1;
        const uint2 vw = *reinterpret_cast<const uint2*>(vc + ((size_t)r * NKV + kvh) * HD + lane * 8);
        const uint8_t* vb = reinterpret_cast<const uint8_t*>(&vw);
        const float vsc = vs[r * NKV + kvh] * e1;
#pragma unroll
        for (int e = 0; e < 8; e++) acc[e] = acc[e] * c + vsc * float(*reinterpret_cast<const __nv_fp8_e4m3*>(vb + e));
        mx = nm;
    }
    if (lane == 0) { wm[warp] = mx; wl[warp] = l; }
#pragma unroll
    for (int e = 0; e < 8; e++) wacc[warp][lane * 8 + e] = acc[e];
    __syncthreads();
    float M = -INFINITY;
    for (int w = 0; w < 8; w++) M = fmaxf(M, wm[w]);
    float* o = out + ((size_t)t * NQ + h) * (HD + 2);
    float a = 0.f, L = 0.f;
    for (int w = 0; w < 8; w++) {
        const float c = wm[w] == -INFINITY ? 0.f : __expf(wm[w] - M);
        a += c * wacc[w][threadIdx.x];
        L += c * wl[w];
    }
    o[threadIdx.x] = a;
    if (threadIdx.x == 0) { o[HD] = M; o[HD + 1] = L; }
}
// P2P exchange of the partial attention: every card sends each peer the rows of that peer's 8 q heads
// ([MAXM][8][HD + 2]) into the peer's receive buffer [2 slots][ngpu senders][MAXM][8][HD + 2], then raises
// the peer's flag[sender] = s (release, system scope). One block per peer.
struct Xchg {
    float* recv[4];       // receive buffer of every rank (device pointers, peer access)
    unsigned* flags[4];   // [ngpu senders] flag words of every rank
    unsigned* seq;        // local exchange counter
    unsigned* done;       // local arrival counter of k_qsa_comb2 blocks
    unsigned* scnt;       // local per-peer arrival counters of the sending blocks
};
constexpr int XROWS = PFM;  // rows of the exchange buffers (a whole prefill chunk)
// slots of the QSA exchange receive ring (q / partials / indexer); the slot index is s & (XSLOT - 1). 2 slots are
// enough: the consumer accepts flag >= s, and the per-layer all-reduce keeps the cards within one exchange of each
// other. (prefill-r4 tried 4 slots and a consumer -> sender credit handshake while hunting the 2-GPU garbage: no
// effect, the cause was a load-time copy race; bench/patches/qfn_r4_garbage_hunt_full.patch)
constexpr int XSLOT = 2;
// per-row floats of a receive slot: the QSA q heads of one card (3 cards: 8, 2 cards: 12) x (HD + 2) partial records;
// the q exchange uses qper (x HD). Allocations: the plan's value (3 cards: the former constant 8 x (HD + 2))
#ifdef QE_Q35
// [q35-tp3] uneven q-head split (16 heads on 3 cards: 5 / 5 / 6, the extra heads on the last ranks so that a slot read of
// QPC heads from any rank's first head stays inside the NQ heads). QPC = the exchange slot's capacity (heads per rank,
// rounded up); qbeg / qown = the rank's first head / a head's owner. Even splits: the same values as below.
__host__ __device__ __forceinline__ int QPC(const Plan& p) { return (NQ + p.ngpu - 1) / p.ngpu; }
__host__ __device__ __forceinline__ int qbeg(const Plan& p, int r) {
    const int b = NQ / p.ngpu, x = NQ % p.ngpu;
    return r * b + (r > p.ngpu - x ? r - (p.ngpu - x) : 0);
}
__host__ __device__ __forceinline__ int qown(const Plan& p, int h) {
    int r = 0;
    while (r + 1 < p.ngpu && qbeg(p, r + 1) <= h) r++;
    return r;
}
#else
__host__ __device__ __forceinline__ int QPC(const Plan& p) { return NQ / p.ngpu; }
__host__ __device__ __forceinline__ int qbeg(const Plan& p, int r) { return r * QPC(p); }
__host__ __device__ __forceinline__ int qown(const Plan& p, int h) { return h / QPC(p); }
#endif
__host__ __device__ __forceinline__ int xper(const Plan& p) { return QPC(p) * (HD + 2); }
__host__ __device__ __forceinline__ int qper(const Plan& p) { return QPC(p) * HD; }
// grid (peers, blocks per peer): the last block of a peer raises its flag
__device__ __forceinline__ void xsend_done(const Xchg& xc, int peer, unsigned s, const Plan& p) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        if (atomicAdd(xc.scnt + peer, 1u) == gridDim.y - 1) {
            xc.scnt[peer] = 0u;
            __threadfence_system();
            qe_st_release_sys(xc.flags[peer] + p.rank, s);
        }
    }
}
// Row all-gather of the sequence-parallel HC prefill: every card copies its own rows [r0, r1) of up to 3 arrays
// (x bf16, xh fp16, or the residual R) into the same rows of every peer's array (P2P stores), then raises the peer's
// flag[sender] = s; k_row_ag_wait waits for the flags of all peers and advances the local counter.
struct RowAg {
    char* dst[3][4];      // [array][rank] base pointers (device, peer access)
    int rowb[3];          // bytes per row (multiple of 16; 0: array unused)
    unsigned* flags[4];   // [rank] flag words [ngpu senders]
    unsigned* seq;        // local counter
    unsigned* scnt;       // local per-peer block counters
    unsigned* acks[4];    // pull mode: [rank] ack words [ngpu readers] (a reader is done with the owner's rows)
    int rr[8];            // pull mode: rows [rr[2g], rr[2g + 1]) of rank g
    unsigned pm;          // Comm::pullm (bit 4 i + j: rank i reads rank j's rows)
};
// Pull variant of k_row_ag (prefill-r4): SM stores into the peers' memory stall this card's memory system for the
// kernels next to them (tools/mb/mb_gdn.cu), loads of the same bytes from the peer barely. Per directed pair (a.pm bit
// 4 i + j: rank i reads rank j's rows, Comm::pullm): k_row_ag_mix stores this card's rows into the pushed peers' arrays
// (+ their flag after the rows) and raises the "rows ready" flag of the pulling peers; k_row_ag_pull (block x = peer
// slot) waits for a pulled peer's flag, copies its rows into the local arrays (P2P loads) and acks in the peer's
// memory; k_row_ag_fin waits for the pushed peers' rows and for the acks of the peers that read this card's rows (the
// MoE quantizes them in place next), then advances the sequence.
__device__ __forceinline__ bool ag_pull(unsigned pm, int reader, int owner) { return (pm >> (4 * reader + owner)) & 1u; }
__global__ void k_row_ag_mix(RowAg a, int r0, int r1, int rank, int ngpu, unsigned amask) { QE_IDLE_PROBE_SITE;
    const int peer = blockIdx.x >= (unsigned)rank ? blockIdx.x + 1 : blockIdx.x;
    const unsigned s = *a.seq + 1;
    if (ag_pull(a.pm, peer, rank)) {
        if (blockIdx.y == 0 && threadIdx.x == 0) { __threadfence_system(); qe_st_release_sys(a.flags[peer] + rank, s); }
        return;
    }
    for (int k = 0; k < 3; k++) {
        if (!((amask >> k) & 1) || r1 <= r0) continue;
        const size_t n16 = (size_t)(r1 - r0) * a.rowb[k] / 16;
        const uint4* src = reinterpret_cast<const uint4*>(a.dst[k][rank] + (size_t)r0 * a.rowb[k]);
        uint4* dst = reinterpret_cast<uint4*>(a.dst[k][peer] + (size_t)r0 * a.rowb[k]);
        for (size_t i = (size_t)blockIdx.y * blockDim.x + threadIdx.x; i < n16; i += (size_t)gridDim.y * blockDim.x) dst[i] = src[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        if (atomicAdd(a.scnt + peer, 1u) == gridDim.y - 1) {
            a.scnt[peer] = 0u;
            __threadfence_system();
            qe_st_release_sys(a.flags[peer] + rank, s);
        }
    }
}
__global__ void k_row_ag_pull(RowAg a, int rank, int ngpu, unsigned amask) { QE_IDLE_PROBE_SITE;
    const int peer = blockIdx.x >= (unsigned)rank ? blockIdx.x + 1 : blockIdx.x;
    if (!ag_pull(a.pm, rank, peer)) return;
    const unsigned s = *a.seq + 1;
    if (threadIdx.x == 0)
        for (unsigned long long it = 0, ws_ = 0; (int)(qe_ld_acquire_sys(a.flags[rank] + peer) - s) < 0; it++) {
            qe_wsleep(20);
            QE_WD_POLL(ws_, kWdRowAg, peer, s, qe_ld_acquire_sys(a.flags[rank] + peer));
            if (it == (1ull << 27)) printf("[flash] stall: rank %d row-AG pull wait for %d: seq %u\n", rank, peer, s);
        }
    __syncthreads();
    const int r0 = a.rr[2 * peer], r1 = a.rr[2 * peer + 1];
    for (int k = 0; k < 3; k++) {
        if (!((amask >> k) & 1) || r1 <= r0) continue;
        const size_t n16 = (size_t)(r1 - r0) * a.rowb[k] / 16;
        const uint4* src = reinterpret_cast<const uint4*>(a.dst[k][peer] + (size_t)r0 * a.rowb[k]);
        uint4* dst = reinterpret_cast<uint4*>(a.dst[k][rank] + (size_t)r0 * a.rowb[k]);
        size_t i = (size_t)blockIdx.y * blockDim.x + threadIdx.x;
        const size_t st = (size_t)gridDim.y * blockDim.x;
        for (; i + st < n16; i += 2 * st) {  // two loads in flight per thread
            const uint4 v0 = __ldcv(src + i), v1 = __ldcv(src + i + st);
            dst[i] = v0;
            dst[i + st] = v1;
        }
        if (i < n16) dst[i] = __ldcv(src + i);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(a.scnt + 4 + peer, 1u) == gridDim.y - 1) {
            a.scnt[4 + peer] = 0u;
            qe_st_release_sys(a.acks[peer] + rank, s);
        }
    }
}
__global__ void k_row_ag_fin(RowAg a, int rank, int ngpu) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x != 0) return;
    const unsigned s = *a.seq + 1;
    for (int g = 0; g < ngpu; g++) {
        if (g == rank) continue;
        if (!ag_pull(a.pm, rank, g))  // g pushed its rows: its flag lands after them
            for (unsigned long long it = 0, ws_ = 0; (int)(qe_ld_acquire_sys(a.flags[rank] + g) - s) < 0; it++) {
                qe_wsleep(20);
                QE_WD_POLL(ws_, kWdRowAg, g, s, qe_ld_acquire_sys(a.flags[rank] + g));
                if (it == (1ull << 27)) printf("[flash] stall: rank %d row-AG wait for %d: seq %u\n", rank, g, s);
            }
        if (ag_pull(a.pm, g, rank))  // g reads this card's rows: wait until it is done
            for (unsigned long long it = 0, ws_ = 0; (int)(qe_ld_acquire_sys(a.acks[rank] + g) - s) < 0; it++) {
                qe_wsleep(20);
                QE_WD_POLL(ws_, kWdRowAg, g, s, qe_ld_acquire_sys(a.acks[rank] + g));
                if (it == (1ull << 27)) printf("[flash] stall: rank %d row-AG ack wait for %d: seq %u\n", rank, g, s);
            }
    }
    __threadfence_system();
    *a.seq = s;
}
__global__ void k_row_ag(RowAg a, int r0, int r1, int rank, int ngpu, unsigned amask) { QE_IDLE_PROBE_SITE;
    const int peer = blockIdx.x >= (unsigned)rank ? blockIdx.x + 1 : blockIdx.x;
    const unsigned s = *a.seq + 1;
    for (int k = 0; k < 3; k++) {
        if (!((amask >> k) & 1) || r1 <= r0) continue;
        const size_t n16 = (size_t)(r1 - r0) * a.rowb[k] / 16;
        const uint4* src = reinterpret_cast<const uint4*>(a.dst[k][rank] + (size_t)r0 * a.rowb[k]);
        uint4* dst = reinterpret_cast<uint4*>(a.dst[k][peer] + (size_t)r0 * a.rowb[k]);
        for (size_t i = (size_t)blockIdx.y * blockDim.x + threadIdx.x; i < n16; i += (size_t)gridDim.y * blockDim.x) dst[i] = src[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        if (atomicAdd(a.scnt + peer, 1u) == gridDim.y - 1) {
            a.scnt[peer] = 0u;
            __threadfence_system();
            qe_st_release_sys(a.flags[peer] + rank, s);
        }
    }
}
// x (bf16) of gathered rows from their fp16 copy: only xh crosses the links (5 KB per row, as the all-reduce's sums);
// every card converts all rows of the chunk, own ones included, so all cards hold the same x
__global__ void k_xh_to_x(const __half* __restrict__ xh, bf16* __restrict__ x, size_t n2) { QE_IDLE_PROBE_SITE;
    // n2 = rows * H / 2; xh rows are in the XH column order (xh_pos) and scaled by 1 / kXhScale (clamped at kXhClamp)
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n2; i += (size_t)gridDim.x * blockDim.x) {
        const size_t e = 2 * i, r = e / H;
        const int k = (int)(e % H);
        const __half* row = xh + r * H;
        const float a = __half2float(row[xh_pos(k)]) * kXhScale, b = __half2float(row[xh_pos(k + 1)]) * kXhScale;
        reinterpret_cast<bf162*>(x)[i] = __floats2bfloat162_rn(a, b);
    }
}
// copy-engine variant: the rows went by cudaMemcpyAsync (peer copies on the same stream, complete before this
// kernel starts); raise every peer's flag[rank] = s
__global__ void k_row_ag_flag(RowAg a, int rank, int ngpu) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x != 0) return;
    const unsigned s = *a.seq + 1;
    __threadfence_system();
    for (int g = 0; g < ngpu; g++)
        if (g != rank) qe_st_release_sys(a.flags[g] + rank, s);
}
__global__ void k_row_ag_wait(RowAg a, int rank, int ngpu) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x != 0) return;
    const unsigned s = *a.seq + 1;
    for (int g = 0; g < ngpu; g++)
        if (g != rank)
            for (unsigned long long it = 0, ws_ = 0; (int)(qe_ld_acquire_sys(a.flags[rank] + g) - s) < 0; it++) {
                qe_wsleep(20);
                QE_WD_POLL(ws_, kWdRowAg, g, s, qe_ld_acquire_sys(a.flags[rank] + g));
                if (it == (1ull << 27)) printf("[flash] stall: rank %d row-AG wait for %d: seq %u, seen %u\n", rank, g, s, qe_ld_acquire_sys(a.flags[rank] + g));
            }
    __threadfence_system();
    *a.seq = s;
}
// ---- staged prefill transfers (comm_select_path: FLASH_COMM=ce / host, or auto on slow SM stores)
// host-staged row all-gather: the sender waits until every peer has copied its previous rows out of its pinned staging
// rows (ack words, raised after the peer's H2D), so the staging rows can be reused
struct AckP {
    unsigned* w[4];  // [rank] the ack words [4 senders] of every card for this channel
};
__global__ void k_rag_ackwait(const unsigned* __restrict__ mine, const unsigned* seq, int rank, int ngpu) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x != 0) return;
    const unsigned s = *seq;
    for (int g = 0; g < ngpu; g++)
        if (g != rank)
            for (unsigned long long it = 0, ws_ = 0; (int)(qe_ld_acquire_sys(mine + g) - s) < 0; it++) {
                qe_wsleep(64);
                QE_WD_POLL(ws_, kWdRowAg, g, s, qe_ld_acquire_sys(mine + g));
                if (it == (1ull << 26)) printf("[flash] stall: rank %d row-AG ack wait for %d: seq %u, seen %u\n", rank, g, s, qe_ld_acquire_sys(mine + g));
            }
}
__global__ void k_rag_ack(AckP a, const unsigned* seq, int rank, int ngpu) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x != 0) return;
    const unsigned s = *seq;
    __threadfence_system();
    for (int g = 0; g < ngpu; g++)
        if (g != rank) qe_st_release_sys(a.w[g] + rank, s);
}
// staged QSA exchange: the send kernel wrote into the local outbox, the copies follow; raise the receivers' flags with
// the exchange's sequence number (flags: [rank] the flag words [4 senders] of every card)
struct FlagP {
    unsigned* f[4];
};
// (add: 1 = the exchange counter's next value; 0 = seq points at a precomputed flag value, the pipelined partials)
__global__ void k_xs_flag(FlagP p, const unsigned* seq, int rank, int ngpu, int add = 1) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x != 0) return;
    const unsigned s = *seq + add;
    __threadfence_system();
    for (int g = 0; g < ngpu; g++)
        if (g != rank) qe_st_release_sys(p.f[g] + rank, s);
}
// host-staged exchange: the peers' rows are in the receive slot (H2D before this kernel): raise this card's own flag
// words of every sender, which the consumer kernel waits for
// copy-engine staged transfers: the transfer's flag value (*seq + 1) into a local word, which the stream's copies then
// write into the peers' flag words after the rows
__global__ void k_seq_word(unsigned* w, const unsigned* seq, int ahead = 0) { QE_IDLE_PROBE_SITE; *w = *seq + 1 + ahead; }
__global__ void k_xs_local(unsigned* mine, const unsigned* seq, int rank, int ngpu, int add = 1) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x != 0) return;
    const unsigned s = *seq + add;
    __threadfence();
    for (int g = 0; g < ngpu; g++)
        if (g != rank) qe_st_release_sys(mine + g, s);
}
// wait for the peers' flags of the exchange (host words), without advancing the counter (the consumer kernel does)
__global__ void k_xs_wait(const unsigned* __restrict__ mine, const unsigned* seq, int rank, int ngpu, int add = 1) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x != 0) return;
    const unsigned s = *seq + add;
    for (int g = 0; g < ngpu; g++)
        if (g != rank)
            for (unsigned long long it = 0, ws_ = 0; (int)(qe_ld_acquire_sys(mine + g) - s) < 0; it++) {
                qe_wsleep(64);
                QE_WD_POLL(ws_, kWdRowAg, g, s, qe_ld_acquire_sys(mine + g));
                if (it == (1ull << 26)) printf("[flash] stall: rank %d staged exchange wait for %d: seq %u, seen %u\n", rank, g, s, qe_ld_acquire_sys(mine + g));
            }
    __threadfence_system();
}
// no peer access, direct (unstaged) exchanges (decode / verify rows): the peers' rows landed in this card's host-mapped
// receive slot (their SM stores + flags). One pass copies them into the device slot of the same layout and raises the
// device flag words, so the consumer kernels (k_qsa_dec in every split block, k_qsa_comb2 / comb16) poll and read device
// memory instead of issuing small PCIe reads per block (decode k_qsa_dec 27.9 -> 211.5 us per call without P2P).
// grid (ngpu - 1 owners, blocks per owner); bytes: the exchange's rows of one owner (multiple of 8)
__global__ void k_xpull(const float* __restrict__ hrecv, float* __restrict__ drecv, const unsigned* __restrict__ hflags,
                        unsigned* dflags, const unsigned* seq, unsigned* cnt, int rank, int ngpu, size_t per_owner, int bytes) { QE_IDLE_PROBE_SITE;
    __shared__ unsigned s_s;
    const int owner = blockIdx.x >= (unsigned)rank ? blockIdx.x + 1 : blockIdx.x;
    if (threadIdx.x == 0) {
        const unsigned s = *seq + 1;
        for (unsigned ws_ = 0; (int)(qe_ld_acquire_sys(hflags + owner) - s) < 0;) { qe_wsleep(20); QE_WD_POLL(ws_, kWdQsaX, owner, s, qe_ld_acquire_sys(hflags + owner)); }
        s_s = s;
    }
    __syncthreads();
    const unsigned s = s_s;
    const size_t off = ((size_t)(s & (XSLOT - 1)) * ngpu + owner) * per_owner;
    const uint2* src = reinterpret_cast<const uint2*>(hrecv + off);
    uint2* dst = reinterpret_cast<uint2*>(drecv + off);
    for (int i = blockIdx.y * blockDim.x + threadIdx.x; i < bytes / 8; i += gridDim.y * blockDim.x) dst[i] = __ldcv(src + i);
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(cnt + owner, 1u) == gridDim.y - 1) {
            cnt[owner] = 0u;
            __threadfence();
            qe_st_release_sys(dflags + owner, s);
        }
    }
}
// receive slots of the QSA exchanges by an even counter at the start of a prefill batch: the host then knows the slot
// parity of every staged exchange of the batch (its copies are addressed on the host, also in a replayed graph)
// staged batches: align the exchange counters to a multiple of XSLOT, so exchange k of the batch (host counter k = 1,
// 2, ...) uses slot k & (XSLOT - 1), the slot the consumers read (s & (XSLOT - 1), s = seq + 1); was parity (2 slots)
__global__ void k_xpar_align(unsigned* a, unsigned* b) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *a += (XSLOT - *a % XSLOT) % XSLOT;
        *b += (XSLOT - *b % XSLOT) % XSLOT;
    }
}
__global__ void k_xsend(const float* __restrict__ part, int m, const __grid_constant__ Xchg xc, Plan p) { QE_IDLE_PROBE_SITE;
    const int peer = blockIdx.x >= (unsigned)p.rank ? blockIdx.x + 1 : blockIdx.x;
    const unsigned s = *xc.seq + 1;
    float* dst = xc.recv[peer] + ((size_t)(s & (XSLOT - 1)) * p.ngpu + p.rank) * XROWS * xper(p);
    const int h0 = qbeg(p, peer);
    for (int idx = blockIdx.y * blockDim.x + threadIdx.x; idx < m * xper(p) / 2; idx += gridDim.y * blockDim.x) {
        const int t = idx / (xper(p) / 2), r = idx % (xper(p) / 2);
        reinterpret_cast<float2*>(dst)[idx] = reinterpret_cast<const float2*>(part + ((size_t)t * NQ + h0) * (HD + 2))[r];
    }
    xsend_done(xc, peer, s, p);
}
// [q35-xll] decode partial exchange with the flag inside the data: k_xsend_ll stores each 3 floats of the row's partial
// records with the exchange number s as the 4th word (16-byte P2P stores are single transactions, as LL16), into the
// row's word area of the slot; no fence, no flag (st.release.sys / ld.acquire.sys flag: 2.08 us one way vs 0.90 us for a
// tagged word). k_qsa_comb2_ll polls only its record's words (s never repeats: slots alternate, stale words hold s - 2).
// Same values as k_xsend / k_qsa_comb2 (bit-identical).
// [q35-xll] partial word format, head-aligned: per (row, peer head) 86 words of 3 floats (the HD + 2 record) + s
constexpr int kPllHW = (HD + 2 + 2) / 3;  // 86
__device__ __forceinline__ int xll_words(const Plan& p) { return (xper(p) + 2) / 3; }
__global__ void k_xsend_ll(const float* __restrict__ part, int m, const __grid_constant__ Xchg xc, Plan p) {
    const int peer = blockIdx.x >= (unsigned)p.rank ? blockIdx.x + 1 : blockIdx.x;
    const unsigned s = *xc.seq + 1;
    uint4* dst = reinterpret_cast<uint4*>(xc.recv[peer] + ((size_t)(s & (XSLOT - 1)) * p.ngpu + p.rank) * XROWS * xper(p));
    const int h0 = qbeg(p, peer), qpc = QPC(p), nw = qpc * kPllHW;
    for (int idx = blockIdx.y * blockDim.x + threadIdx.x; idx < m * nw; idx += gridDim.y * blockDim.x) {
        const int t = idx / nw, w = idx % nw, hl = w / kPllHW, wj = w % kPllHW;
        const float* src = part + ((size_t)t * NQ + h0 + hl) * (HD + 2);
        float f[3];
#pragma unroll
        for (int k = 0; k < 3; k++) f[k] = 3 * wj + k < HD + 2 ? src[3 * wj + k] : 0.f;
        const uint4 v = make_uint4(__float_as_uint(f[0]), __float_as_uint(f[1]), __float_as_uint(f[2]), xll_tag(s));
        asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(dst + idx), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
    }
}
__global__ void k_qsa_comb2_ll(const float* __restrict__ part, int m, const float* __restrict__ proj, int ld,
                               bf16* __restrict__ out, int ldo, const __grid_constant__ Xchg xc, Plan p, int gate_off, bool rot = false) {
    __shared__ float xs[HD];
    __shared__ float pr[4][HD + 2 + 6];  // the peers' records of this (head, row)
    const int hl = blockIdx.x, t = blockIdx.y, d = threadIdx.x, h = p.q0 + hl;
    const unsigned s = *xc.seq + 1;
    {  // [qfn4-xll-epoch] the other slot's tag words (rows 0..7, every peer), spread over the launch's blocks
        const int nb = gridDim.x * gridDim.y, bi = blockIdx.y * gridDim.x + blockIdx.x, per = kXllRows * QPC(p) * kPllHW;
        for (int i = bi * blockDim.x + threadIdx.x; i < p.ngpu * per; i += nb * blockDim.x) {
            const int g = i / per;
            if (g == p.rank) continue;
            uint4* o = reinterpret_cast<uint4*>(xc.recv[p.rank] + ((size_t)((s + 1) & (XSLOT - 1)) * p.ngpu + g) * XROWS * xper(p));
            reinterpret_cast<unsigned*>(o + (i - g * per))[3] = 0u;
        }
    }
    for (int g = 0; g < p.ngpu; g++) {
        if (g == p.rank) continue;
        const uint4* src = reinterpret_cast<const uint4*>(xc.recv[p.rank] + ((size_t)(s & (XSLOT - 1)) * p.ngpu + g) * XROWS * xper(p)) +
                           ((size_t)t * QPC(p) + hl) * kPllHW;
        for (int w = d; w < kPllHW; w += blockDim.x) {
            uint4 v;
            unsigned ws_ = 0;
            do {
                asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src + w) : "memory");
                QE_WD_POLL(ws_, kWdQsaX, g, s, v.w);
            } while (v.w != xll_tag(s));
            const float fv[3] = {__uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z)};
#pragma unroll
            for (int k = 0; k < 3; k++) {
                const int fi = 3 * w + k;
                if (fi < HD + 2) pr[g][fi] = fv[k];
            }
        }
    }
    __syncthreads();
    float M = -INFINITY;
    for (int g = 0; g < p.ngpu; g++) {
        const float* o = g == p.rank ? part + ((size_t)t * NQ + h) * (HD + 2) : pr[g];
        M = fmaxf(M, g == p.rank ? __ldcg(o + HD) : o[HD]);
    }
    float a = 0.f, L = 0.f;
    for (int g = 0; g < p.ngpu; g++) {
        const bool own = g == p.rank;
        const float* o = own ? part + ((size_t)t * NQ + h) * (HD + 2) : pr[g];
        const float mg = own ? __ldcg(o + HD) : o[HD];
        if (mg == -INFINITY) continue;
        const float c = __expf(mg - M);
        a += c * (own ? __ldcg(o + d) : o[d]);
        L += c * (own ? __ldcg(o + HD + 1) : o[HD + 1]);
    }
    float v = a / L;
    if (rot) v = kv4_fwht(v, d, xs) * kv4_sign(d);
    const float gate = proj[(size_t)t * ld + gate_off + hl * HD + d];
    out[(size_t)t * ldo + hl * HD + d] = __float2bfloat16(v * sigm(gate));
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(xc.done, 1u) == gridDim.x * gridDim.y - 1) {
            *xc.done = 0;
            *xc.seq = s;
            __threadfence();
        }
    }
}
// wait for the peers' partials, combine with the own one, * sigmoid(gate) -> bf16 input of o_proj
// rot (4-bit cache): the merged output is in the rotated space of V (kv4_fwht at the write); rotated back before the
// element-wise sigmoid gate (which does not commute with the rotation). Block-uniform (HD threads, no early exit)
__global__ void k_qsa_comb2(const float* __restrict__ part, int m, const float* __restrict__ proj, int ld,
                            bf16* __restrict__ out, int ldo, const __grid_constant__ Xchg xc, Plan p, int gate_off, bool rot = false) { QE_IDLE_PROBE_SITE;
    __shared__ unsigned s_s;
    __shared__ float xs[HD];
    if (threadIdx.x == 0) {
        const unsigned s = *xc.seq + 1;
        for (int g = 0; g < p.ngpu; g++)
            if (g != p.rank)
                for (unsigned ws_ = 0; (int)(qe_ld_acquire_sys(xc.flags[p.rank] + g) - s) < 0;) { qe_wsleep(20); QE_WD_POLL(ws_, kWdQsaX, g, s, qe_ld_acquire_sys(xc.flags[p.rank] + g)); }
        s_s = s;
    }
    __syncthreads();
    const unsigned s = s_s;
    const int hl = blockIdx.x, t = blockIdx.y, d = threadIdx.x, h = p.q0 + hl;
    const float* rb = xc.recv[p.rank] + (size_t)(s & (XSLOT - 1)) * p.ngpu * XROWS * xper(p);
    float M = -INFINITY;
    for (int g = 0; g < p.ngpu; g++) {
        const float* o = g == p.rank ? part + ((size_t)t * NQ + h) * (HD + 2) : rb + ((size_t)g * XROWS + t) * xper(p) + hl * (HD + 2);
        M = fmaxf(M, __ldcg(o + HD));
    }
    float a = 0.f, L = 0.f;
    for (int g = 0; g < p.ngpu; g++) {
        const float* o = g == p.rank ? part + ((size_t)t * NQ + h) * (HD + 2) : rb + ((size_t)g * XROWS + t) * xper(p) + hl * (HD + 2);
        const float mg = __ldcg(o + HD);
        if (mg == -INFINITY) continue;
        const float c = __expf(mg - M);
        a += c * __ldcg(o + d);
        L += c * __ldcg(o + HD + 1);
    }
    float v = a / L;
    if (rot) v = kv4_fwht(v, d, xs) * kv4_sign(d);
    const float gate = proj[(size_t)t * ld + gate_off + hl * HD + d];
    out[(size_t)t * ldo + hl * HD + d] = __float2bfloat16(v * sigm(gate));
    // last block: the exchange is complete on this card
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(xc.done, 1u) == gridDim.x * gridDim.y - 1) {
            *xc.done = 0;
            *xc.seq = s;
            __threadfence();
        }
    }
}
// ------------------------------------------------------------------ QSA block selection (indexer)
// owned positions <= pos (rows of this card's cache)
__device__ __forceinline__ int owned_upto(const Plan& p, int pos) {
    if (pos < 0) return 0;
    const int nper = pos / p.period, rem = pos % p.period - p.own0;
    return nper * p.own + (rem < 0 ? 0 : min(rem + 1, p.own));
}
// ---- KV streaming: block residency. One call per (layer, kind) launch: every block a coming reader / writer of the
// call's rows needs is made resident in the layer's block cache, synchronously (copied from the host rows by the
// warp that claims it). Physical block state st[i] = (use id << 32) | logical block (0xffffffff: none); a block used
// by the current call (use id == call id) is never evicted, so the call's whole set stays until its kernels ran.
// Victims: a clock over the physical blocks (hand), first block whose use id is older. No victim (the call needs
// more than P blocks): the block stays uncached (pt -1) and its readers read the host rows.
// entries e = warp0, warp0 + nw, ... of a row: its selected blocks sel[0..ns) then its blocks [tb0, tb1) (tail, or
// every visible block without selection); rb = the row's region start row
// pout (optional): per entry the resolved block for the reader (physical block, or -(logical block + 1): host rows)
__device__ __forceinline__ void kv_need_ents(const KvPool& kp, unsigned id, size_t rb, const int* sel, int ns, int tb0,
                                             int tb1, int warp0, int nw, int* pout = nullptr) {
    const int lane = threadIdx.x & 31;
    const int ne = ns + (tb1 - tb0);
    for (int e = warp0; e < ne; e += nw) {
        const int b = (int)(rb / IDX_R) + (e < ns ? sel[e] : tb0 + (e - ns));  // logical block
        int phys = -1, res = -(b + 1);
        bool load = false;
        if (lane == 0) {
            for (int tries = 0; tries < 1 << 20; tries++) {
                const int c = __ldcg(kp.pt + b);
                if (c >= 0) {
                    const unsigned long long w = __ldcg(kp.st + c);
                    if ((unsigned)w != (unsigned)b) continue;  // being evicted: its pt changes next
                    if ((unsigned)(w >> 32) == id) { res = c; break; }  // hit, already marked by this call
                    if (atomicCAS(kp.st + c, w, ((unsigned long long)id << 32) | (unsigned)b) == w) { res = c; break; }  // hit
                    continue;
                }
                if (c == -2) {  // another warp loads it in this call: without a result list nothing to wait for
                    if (!pout) break;
                    __nanosleep(32);
                    continue;
                }
                if (atomicCAS(kp.pt + b, -1, -2) != -1) continue;
                // claimed: a victim among the blocks the cache may use now (ctl[6])
                const int Pe = (int)__ldcg(kp.ctl + 6);
                for (int k = 0; k < 2 * Pe && phys < 0; k++) {
                    const int i = (int)(atomicAdd(kp.ctl + 1, 1u) % (unsigned)Pe);
                    const unsigned long long w = __ldcg(kp.st + i);
                    if ((unsigned)(w >> 32) >= id) continue;
                    if (atomicCAS(kp.st + i, w, ((unsigned long long)id << 32) | (unsigned)b) != w) continue;
                    const unsigned o = (unsigned)w;
                    if (o != 0xffffffffu) atomicCAS(kp.pt + o, i, -1);
                    phys = i;
                }
                if (phys < 0) { atomicExch(kp.pt + b, -1); atomicAdd(kp.ctl + 4, 1u); }
                else { load = true; atomicAdd(kp.ctl + 3, 1u); res = phys; }
                break;
            }
            if (pout) pout[e] = res;
        }
        load = __shfl_sync(0xffffffffu, load, 0);
        phys = __shfl_sync(0xffffffffu, phys, 0);
        if (!load) continue;
        const size_t g0 = (size_t)b * IDX_R, d0 = (size_t)phys * IDX_R;
        if (kp.k4) {  // 4-bit: 4 rows = K 1024 B, V 1024 B (64 uint4 each), scales 32 + 32 floats
            const uint4* sk = reinterpret_cast<const uint4*>(kp.m.hk + g0 * NKV * (HD / 2));
            const uint4* sv = reinterpret_cast<const uint4*>(kp.m.hv + g0 * NKV * (HD / 2));
            uint4* dk = reinterpret_cast<uint4*>(kp.kc + d0 * NKV * (HD / 2));
            uint4* dv = reinterpret_cast<uint4*>(kp.vc + d0 * NKV * (HD / 2));
            uint4 x[4];
#pragma unroll
            for (int j = 0; j < 2; j++) { x[j] = __ldcv(sk + lane + 32 * j); x[2 + j] = __ldcv(sv + lane + 32 * j); }
            const float a = __ldcv(kp.m.hks + g0 * NKV * 4 + lane), c = __ldcv(kp.m.hvs + g0 * NKV * 4 + lane);
#pragma unroll
            for (int j = 0; j < 2; j++) { dk[lane + 32 * j] = x[j]; dv[lane + 32 * j] = x[2 + j]; }
            kp.ks[d0 * NKV * 4 + lane] = a;
            kp.vs[d0 * NKV * 4 + lane] = c;
            __threadfence();
            __syncwarp();
            if (lane == 0) atomicExch(kp.pt + b, phys);
            continue;
        }
        // 4 rows: K 2048 B, V 2048 B (128 uint4 each), scales 8 + 8 floats
        const uint4* sk = reinterpret_cast<const uint4*>(kp.m.hk + g0 * NKV * HD);
        const uint4* sv = reinterpret_cast<const uint4*>(kp.m.hv + g0 * NKV * HD);
        uint4* dk = reinterpret_cast<uint4*>(kp.kc + d0 * NKV * HD);
        uint4* dv = reinterpret_cast<uint4*>(kp.vc + d0 * NKV * HD);
        uint4 x[8];
#pragma unroll
        for (int j = 0; j < 4; j++) { x[j] = __ldcv(sk + lane + 32 * j); x[4 + j] = __ldcv(sv + lane + 32 * j); }
        float sc = 0.f;
        if (lane < 8) sc = __ldcv(kp.m.hks + g0 * NKV + lane);
        else if (lane < 16) sc = __ldcv(kp.m.hvs + g0 * NKV + lane - 8);
#pragma unroll
        for (int j = 0; j < 4; j++) { dk[lane + 32 * j] = x[j]; dv[lane + 32 * j] = x[4 + j]; }
        if (lane < 8) kp.ks[d0 * NKV + lane] = sc;
        else if (lane < 16) kp.vs[d0 * NKV + lane - 8] = sc;
        __threadfence();
        __syncwarp();
        if (lane == 0) atomicExch(kp.pt + b, phys);
    }
}
// the row's block range besides its selection: the tail (rows of its incomplete block) or, without selection (ns < 0),
// every visible block
__device__ __forceinline__ void kv_need_range(const Plan& p, int pos, int ns, int& tb0, int& tb1) {
    const int nra = owned_upto(p, pos);
    tb1 = (nra + IDX_R - 1) / IDX_R;
    tb0 = ns < 0 ? 0 : owned_upto(p, IDX_R * ((pos + 1) / IDX_R) - 1) / IDX_R;
}
// the last block of a call advances the call id (thread 0, after the block's entries)
__device__ __forceinline__ void kv_need_done(const KvPool& kp, unsigned id, unsigned nblocks) {
    __threadfence();
    if (atomicAdd(kp.ctl + 2, 1u) == nblocks - 1) {
        kp.ctl[2] = 0;
        atomicExch(kp.ctl, id);
        __threadfence();
    }
}
// readers' keys of each row resident (no selection, or a selection not fused into k_idx_select).
// grid (ceil(KN_ENT / 8), rows), 256 threads (a warp per entry)
constexpr int KN_ENT = IDX_TOPB + 2;
__global__ void __launch_bounds__(256) k_kv_need(KvPool kp, const int* __restrict__ pos0, const int* __restrict__ rpos,
                                                 const int* __restrict__ rbase, const int* __restrict__ sel,
                                                 const int* __restrict__ nsel, int lbmax, Plan p, int toff = 0,
                                                 int* __restrict__ psel = nullptr) { QE_IDLE_PROBE_SITE;
    const unsigned id = __ldcg(kp.ctl) + 1;
    const int t = blockIdx.y + toff;
    const int pos = rpos ? rpos[t] : *pos0 + t;
    const size_t rb = rbase ? (size_t)rbase[t] : 0;
    int ns = sel ? nsel[t] : -1, tb0, tb1;
    kv_need_range(p, pos, ns, tb0, tb1);
    if (ns < 0) ns = 0;
    kv_need_ents(kp, id, rb, sel ? sel + (size_t)t * lbmax : nullptr, ns, tb0, tb1, blockIdx.x * 8 + (threadIdx.x >> 5), gridDim.x * 8,
                 psel ? psel + (size_t)blockIdx.y * lbmax : nullptr);
    __syncthreads();
    if (threadIdx.x == 0) kv_need_done(kp, id, gridDim.x * gridDim.y);
}
// the cache may use physical blocks [0, pe) from now on: blocks >= pe are dropped (lent to the expert cache)
__global__ void k_kv_trim(KvPool kp, int pe) { QE_IDLE_PROBE_SITE;
    if (blockIdx.x == 0 && threadIdx.x == 0) kp.ctl[6] = (unsigned)pe;
    for (int i = pe + blockIdx.x * blockDim.x + threadIdx.x; i < kp.P; i += gridDim.x * blockDim.x) {
        const unsigned long long w = kp.st[i];
        const unsigned o = (unsigned)w;
        if (o != 0xffffffffu && kp.pt[o] == i) kp.pt[o] = -1;
        kp.st[i] = 0xffffffffull;
    }
}
// drop the cached copies of logical blocks [b0, b1) (their host rows changed: archive restore, region move)
__global__ void k_kv_inval(KvPool kp, int b0, int b1) { QE_IDLE_PROBE_SITE;
    for (int b = b0 + blockIdx.x * blockDim.x + threadIdx.x; b < b1; b += gridDim.x * blockDim.x) {
        const int c = kp.pt[b];
        if (c >= 0) { kp.st[c] = 0xffffffffull; kp.pt[b] = -1; }
    }
}
// scores[t][lb] = sum_h relu(iq_h . K_lb) / sqrt(128) of this card's complete visible blocks (when the row selects:
// more than IDX_TOPB complete blocks visible). grid (ceil(lbmax / 256), m)
__global__ void k_idx_score(const bf16* __restrict__ ikb, const float* __restrict__ iq, const int* __restrict__ pos0,
                            Plan p, int lbmax, float* __restrict__ scores, const int* __restrict__ rpos = nullptr,
                            const int* __restrict__ rbase = nullptr) { QE_IDLE_PROBE_SITE;
    __shared__ float qs[IDX_NH * IDX_HD];
    const int t = blockIdx.y;
    const int pos = rpos ? rpos[t] : *pos0 + t, nbg = (pos + 1) / IDX_R;
    if (rbase) ikb += (size_t)(rbase[t] / IDX_R) * IDX_HD;
    if (nbg <= IDX_TOPB) return;
    for (int i = threadIdx.x; i < IDX_NH * IDX_HD; i += blockDim.x) qs[i] = iq[(size_t)t * IDX_NH * IDX_HD + i];
    __syncthreads();
    const int nlb = owned_upto(p, IDX_R * nbg - 1) / IDX_R;
    const int lb = blockIdx.x * blockDim.x + threadIdx.x;
    if (lb >= nlb) return;
    const uint4* kp = reinterpret_cast<const uint4*>(ikb + (size_t)lb * IDX_HD);
    float acc[IDX_NH] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
    for (int c = 0; c < IDX_HD / 8; c++) {
        const uint4 v = kp[c];
        const bf16* kb = reinterpret_cast<const bf16*>(&v);
#pragma unroll
        for (int e = 0; e < 8; e++) {
            const float kf = __bfloat162float(kb[e]);
#pragma unroll
            for (int h = 0; h < IDX_NH; h++) acc[h] += qs[h * IDX_HD + c * 8 + e] * kf;
        }
    }
    float sc = 0.f;
#pragma unroll
    for (int h = 0; h < IDX_NH; h++) sc += fmaxf(acc[h], 0.f);
    scores[(size_t)t * lbmax + lb] = sc * rsqrtf((float)IDX_HD);
}
// the same scores for a tile of 16 rows x 64 blocks per block: the 16 rows' queries and the 64 blocks' keys staged in
// shared memory once (keys read once per 16 rows instead of once per row). grid (ceil(lbmax / 64), ceil(m / 16)),
// 256 threads, dynamic smem IS_SMEM. Same arithmetic per score as k_idx_score (fp32, heads summed in order).
constexpr int IS_ROWS = 16, IS_BLK = 64;
constexpr size_t IS_SMEM = (size_t)(IS_ROWS * IDX_NH * IDX_HD + IDX_HD * (IS_BLK + 1)) * 4;
// [e-idxtile] R rows per tile (16, or 8 / 4 for decode rows: 256 / R threads per row, IS_BLK * R / 256 blocks each);
// every R gives each score the same chain (k ascending, fp32 FMA per head, heads summed in order)
template <int R = IS_ROWS>
__global__ void __launch_bounds__(256) k_idx_score_t(const bf16* __restrict__ ikb, const float* __restrict__ iq,
                                                     const int* __restrict__ pos0, Plan p, int lbmax, int m,
                                                     float* __restrict__ scores, const int* __restrict__ kvb0 = nullptr) { QE_IDLE_PROBE_SITE;
    extern __shared__ float is_sm[];
    if (kvb0) ikb += (size_t)(*kvb0 / IDX_R) * IDX_HD;  // slot region (rows, uniform)
    constexpr int TPR = 256 / R, JB = IS_BLK / TPR;  // threads per row, blocks per thread (R 16: 16, 4)
    float* qs = is_sm;                                // [R rows][4 heads][128]
    float* ks = is_sm + R * IDX_NH * IDX_HD;          // [128][65] (transposed, padded)
    const int r0 = blockIdx.y * R, b0 = blockIdx.x * IS_BLK, tid = threadIdx.x;
    // the tile's largest block count (its last valid row)
    const int rl = min(m, r0 + R) - 1;
    const int posl = *pos0 + rl, nbgl = (posl + 1) / IDX_R;
    const int nlbl = nbgl > IDX_TOPB ? owned_upto(p, IDX_R * nbgl - 1) / IDX_R : 0;
    if (b0 >= nlbl) return;
    for (int i = tid; i < R * IDX_NH * IDX_HD; i += 256) {
        const int r = i / (IDX_NH * IDX_HD);
        qs[i] = r0 + r < m ? iq[(size_t)(r0 + r) * IDX_NH * IDX_HD + i % (IDX_NH * IDX_HD)] : 0.f;
    }
    for (int i = tid; i < IS_BLK * IDX_HD / 8; i += 256) {
        const int b = i / (IDX_HD / 8), c = i % (IDX_HD / 8);
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (b0 + b < nlbl) v = *reinterpret_cast<const uint4*>(ikb + (size_t)(b0 + b) * IDX_HD + c * 8);  // (visible blocks only: past them a slot region near the top of the pool ends; [e-idxtile] fix)
        const bf16* kb = reinterpret_cast<const bf16*>(&v);
#pragma unroll
        for (int e = 0; e < 8; e++) ks[(c * 8 + e) * (IS_BLK + 1) + b] = __bfloat162float(kb[e]);
    }
    __syncthreads();
    const int r = tid / TPR, bq = tid % TPR;  // row r, blocks bq + TPR j
    float acc[JB][IDX_NH];
#pragma unroll
    for (int j = 0; j < JB; j++)
#pragma unroll
        for (int h = 0; h < IDX_NH; h++) acc[j][h] = 0.f;
    const float* qr = qs + r * IDX_NH * IDX_HD;
#pragma unroll 4
    for (int k = 0; k < IDX_HD; k++) {
        float kk[JB];
#pragma unroll
        for (int j = 0; j < JB; j++) kk[j] = ks[k * (IS_BLK + 1) + bq + TPR * j];
#pragma unroll
        for (int h = 0; h < IDX_NH; h++) {
            const float qv = qr[h * IDX_HD + k];
#pragma unroll
            for (int j = 0; j < JB; j++) acc[j][h] += qv * kk[j];
        }
    }
    const int t = r0 + r;
    if (t >= m) return;
    const int pos = *pos0 + t, nbg = (pos + 1) / IDX_R;
    if (nbg <= IDX_TOPB) return;
    const int nlb = owned_upto(p, IDX_R * nbg - 1) / IDX_R;
#pragma unroll
    for (int j = 0; j < JB; j++) {
        const int lb = b0 + bq + TPR * j;
        if (lb >= nlb) continue;
        float sc = 0.f;
#pragma unroll
        for (int h = 0; h < IDX_NH; h++) sc += fmaxf(acc[j][h], 0.f);
        scores[(size_t)t * lbmax + lb] = sc * rsqrtf((float)IDX_HD);
    }
}
// [fp-idxtc] the same scores on tensor cores: bf16 MMA (fp32 accumulation) with q split into bf16 hi + lo (the keys
// are bf16 already), so each product carries q to ~2^-16 relative; summation order differs from the fp32 SIMT kernels
// (scores equal to ~1e-6 relative, not bit-identical: a top-512 pick can change on near-ties). Block: 8 warps x 4 rows
// (an m16 tile = 4 rows x 4 heads, q-row = row * 4 + head) against IT_BLK key blocks staged once in shared memory;
// per head relu, then the head sum across the lanes holding the 4 heads. grid (ceil(lbmax / IT_BLK), ceil(m / 32)).
__device__ __forceinline__ void ta_ldsm4(uint32_t r[4], const void* p);
__device__ __forceinline__ void mma_bf(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1);
constexpr int IT_BLK = 128, IT_ROWS = 32, IT_SROW = IDX_HD + 8;
constexpr size_t IT_SMEM = (size_t)IT_BLK * IT_SROW * 2;
__device__ __forceinline__ uint32_t bf2_pack(float a, float b) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__global__ void __launch_bounds__(256) k_idx_score_mma(const bf16* __restrict__ ikb, const float* __restrict__ iq,
                                                       const int* __restrict__ pos0, Plan p, int lbmax, int m,
                                                       float* __restrict__ scores, const int* __restrict__ kvb0 = nullptr) { QE_IDLE_PROBE_SITE;
    extern __shared__ __align__(16) unsigned char it_sm[];
    bf16* Ks = reinterpret_cast<bf16*>(it_sm);  // [IT_BLK][IT_SROW]
    if (kvb0) ikb += (size_t)(*kvb0 / IDX_R) * IDX_HD;
    const int r0 = blockIdx.y * IT_ROWS, b0 = blockIdx.x * IT_BLK, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    const int rl = min(m, r0 + IT_ROWS) - 1;
    const int posl = *pos0 + rl, nbgl = (posl + 1) / IDX_R;
    const int nlbl = nbgl > IDX_TOPB ? owned_upto(p, IDX_R * nbgl - 1) / IDX_R : 0;
    if (b0 >= nlbl) return;
    // keys: IT_BLK x 128 bf16 (16 pieces of 16 B per key), zero past lbmax
    for (int i = tid; i < IT_BLK * (IDX_HD / 8); i += 256) {
        const int b = i >> 4, c = i & 15;
        const unsigned dst = (unsigned)__cvta_generic_to_shared(Ks + b * IT_SROW + c * 8);
        if (b0 + b < min(lbmax, nlbl))  // (live blocks only: no read past the tile's last visible block, review L1)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(ikb + (size_t)(b0 + b) * IDX_HD + c * 8));
        else
            *reinterpret_cast<uint4*>(Ks + b * IT_SROW + c * 8) = make_uint4(0u, 0u, 0u, 0u);
    }
    asm volatile("cp.async.commit_group;");
    // q fragments while the keys land: q-rows g (row rr0 = g >> 2, head g & 3) and g + 8 (row 2 + (g >> 2))
    const int rw0 = r0 + 4 * warp;  // this warp's first row
    const int h = g & 3, ra = rw0 + (g >> 2), rb = rw0 + 2 + (g >> 2);
    const float* qa_p = ra < m ? iq + ((size_t)ra * IDX_NH + h) * IDX_HD : nullptr;
    const float* qb_p = rb < m ? iq + ((size_t)rb * IDX_NH + h) * IDX_HD : nullptr;
    uint32_t ah[IDX_HD / 16][4], al[IDX_HD / 16][4];
#pragma unroll
    for (int kk = 0; kk < IDX_HD / 16; kk++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const float* qp = (e & 1) ? qb_p : qa_p;
            const int c = kk * 16 + 2 * t4 + ((e & 2) ? 8 : 0);
            const float2 v = qp ? *reinterpret_cast<const float2*>(qp + c) : make_float2(0.f, 0.f);
            const float hx = __bfloat162float(__float2bfloat16_rn(v.x)), hy = __bfloat162float(__float2bfloat16_rn(v.y));
            ah[kk][e] = bf2_pack(hx, hy);
            al[kk][e] = bf2_pack(v.x - hx, v.y - hy);
        }
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    const float rs = rsqrtf((float)IDX_HD);
    const int posa = *pos0 + ra, posb = *pos0 + rb;
    const int nbga = (posa + 1) / IDX_R, nbgb = (posb + 1) / IDX_R;
    const int nlba = ra < m && nbga > IDX_TOPB ? owned_upto(p, IDX_R * nbga - 1) / IDX_R : 0;
    const int nlbb = rb < m && nbgb > IDX_TOPB ? owned_upto(p, IDX_R * nbgb - 1) / IDX_R : 0;
#pragma unroll 2
    for (int kg = 0; kg < IT_BLK / 16; kg++) {  // 16 key blocks per step: two n8 tiles
        float c[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
        for (int kk = 0; kk < IDX_HD / 16; kk++) {
            uint32_t b[4];
            ta_ldsm4(b, Ks + (kg * 16 + (lane & 7) + ((lane >> 4) << 3)) * IT_SROW + kk * 16 + ((lane >> 3) & 1) * 8);
            mma_bf(c[0], ah[kk], b[0], b[1]);
            mma_bf(c[1], ah[kk], b[2], b[3]);
            mma_bf(c[0], al[kk], b[0], b[1]);
            mma_bf(c[1], al[kk], b[2], b[3]);
        }
        // relu per head, then the sum over the 4 heads (lanes g, g ^ 1.. differ in bits 2-3 of the lane)
#pragma unroll
        for (int j = 0; j < 2; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                float v = fmaxf(c[j][e], 0.f);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                c[j][e] = v;
            }
        if (h == 0) {  // lanes of head 0 store: c[j][0..1] row ra, c[j][2..3] row rb, blocks kg*16 + 8 j + 2 t4 (+1)
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int lb = b0 + kg * 16 + 8 * j + 2 * t4;
                if (lb < nlba) scores[(size_t)ra * lbmax + lb] = c[j][0] * rs;
                if (lb + 1 < nlba) scores[(size_t)ra * lbmax + lb + 1] = c[j][1] * rs;
                if (lb < nlbb) scores[(size_t)rb * lbmax + lb] = c[j][2] * rs;
                if (lb + 1 < nlbb) scores[(size_t)rb * lbmax + lb + 1] = c[j][3] * rs;
            }
        }
    }
}
// the digit of the k-th largest key from a 256-bin histogram, by warp 0 (blockDim >= 32): lane l sums bins 255 - 8 l
// .. 248 - 8 l, a shuffle scan finds the lane where the count from the top reaches k, that lane walks its 8 bins. The
// same digit and remainder as the serial scan it replaced (d from 255 down to 1, the first with acc + hist[d] >= k,
// else 0), ~30x shorter on the block's critical path
// Requires blockDim.x >= 32 with warp 0 complete (full-mask shuffles / ballot; every caller launches >= 64 threads).
// No off-switch: it is not a tuning choice, and it is equal to the serial scan for every histogram and k (hand proof
// and a 20M-case host emulation in; tools/mb/mb_idxsel.cu checks it against a serial copy).
__device__ __forceinline__ void radix_digit_w(const unsigned* hist, unsigned k, unsigned* s_digit, unsigned* s_rem) {
    assert(blockDim.x >= 32);  // (debug builds; NDEBUG in Release)
    const int lane = threadIdx.x & 31;
    unsigned h[8], c = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) { h[i] = hist[255 - 8 * lane - i]; c += h[i]; }
    unsigned inc = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const unsigned v = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += v; }
    const unsigned bal = __ballot_sync(0xffffffffu, inc >= k);
    const int L = bal ? __ffs(bal) - 1 : 31;
    if (lane == L) {
        unsigned acc = inc - c;
        int d = 255 - 8 * L;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            d = 255 - 8 * L - i;
            if (d == 0 || acc + h[i] >= k) break;
            acc += h[i];
        }
        *s_digit = d;
        *s_rem = k - acc;
    }
}
// k-th largest key (1-based) of n keys in smem via 4 passes of 8-bit radix (block-wide); returns the key
// the same over keys in global memory written by this block (k_idx_local<true>): coherent (L2) loads
__device__ unsigned radix_kth_g(const unsigned* keys, int n, int k, unsigned* hist) {
    unsigned prefix = 0u, mask = 0u;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0u;
        __syncthreads();
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const unsigned kk = __ldcg(keys + i);
            if ((kk & mask) == prefix) atomicAdd(&hist[(kk >> shift) & 255u], 1u);
        }
        __syncthreads();
        __shared__ unsigned s_digit, s_rem;
        if (threadIdx.x < 32) radix_digit_w(hist, (unsigned)k, &s_digit, &s_rem);
        __syncthreads();
        prefix |= s_digit << shift;
        mask |= 255u << shift;
        k = s_rem;
        __syncthreads();
    }
    return prefix;
}
__device__ unsigned radix_kth(const unsigned* __restrict__ keys, int n, int k, unsigned* hist) {
    unsigned prefix = 0u, mask = 0u;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0u;
        __syncthreads();
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const unsigned kk = keys[i];
            if ((kk & mask) == prefix) atomicAdd(&hist[(kk >> shift) & 255u], 1u);
        }
        __syncthreads();
        __shared__ unsigned s_digit, s_rem;
        if (threadIdx.x < 32) radix_digit_w(hist, (unsigned)k, &s_digit, &s_rem);
        __syncthreads();
        prefix |= s_digit << shift;
        mask |= 255u << shift;
        k = s_rem;
        __syncthreads();
    }
    return prefix;
}
// local top-IDX_TOPB scores of row t -> send buffer (as keys; fewer blocks: all of them, pad 0 = -inf).
// One block per row, dynamic smem lbmax keys; GK (the keys of a card's whole context do not fit shared memory: 2 cards
// own 1/2 of the positions, 262144 -> 32768 blocks = 128 KB): the keys replace the row's scores in place (global
// memory), k_idx_select then reads them as keys (skeys)
template <bool GK = false>
__global__ void k_idx_local(float* __restrict__ scores, const int* __restrict__ pos0, Plan p, int lbmax,
                            unsigned* __restrict__ out, const int* __restrict__ rpos = nullptr) { QE_IDLE_PROBE_SITE;
    extern __shared__ unsigned keys_sm[];
    __shared__ unsigned hist[256];
    __shared__ int s_cnt;
    const int t = blockIdx.x;
    unsigned* keys = GK ? reinterpret_cast<unsigned*>(scores + (size_t)t * lbmax) : keys_sm;
    const int pos = rpos ? rpos[t] : *pos0 + t, nbg = (pos + 1) / IDX_R;
    unsigned* o = out + (size_t)t * IDX_TOPB;
    if (nbg <= IDX_TOPB) {
        for (int i = threadIdx.x; i < IDX_TOPB; i += blockDim.x) o[i] = 0u;
        return;
    }
    const int nlb = owned_upto(p, IDX_R * nbg - 1) / IDX_R;
    for (int i = threadIdx.x; i < nlb; i += blockDim.x) keys[i] = fkey(scores[(size_t)t * lbmax + i]);
    if (GK) __threadfence_block();
    if (threadIdx.x == 0) s_cnt = 0;
    __syncthreads();
    if (nlb <= IDX_TOPB) {
        for (int i = threadIdx.x; i < IDX_TOPB; i += blockDim.x) o[i] = i < nlb ? (GK ? __ldcg(keys + i) : keys[i]) : 0u;
        return;
    }
    if (GK) {
        const unsigned kth = radix_kth_g(keys, nlb, IDX_TOPB, hist);
        for (int i = threadIdx.x; i < nlb; i += blockDim.x) {
            const unsigned kk = __ldcg(keys + i);
            if (kk > kth) o[atomicAdd(&s_cnt, 1)] = kk;
        }
        __syncthreads();
        for (int i = threadIdx.x; i < nlb; i += blockDim.x)
            if (__ldcg(keys + i) == kth) { const int j = atomicAdd(&s_cnt, 1); if (j < IDX_TOPB) o[j] = kth; }
        return;
    }
    const unsigned kth = radix_kth(keys, nlb, IDX_TOPB, hist);
    // keys > kth first, then == kth until IDX_TOPB
    for (int i = threadIdx.x; i < nlb; i += blockDim.x)
        if (keys[i] > kth) o[atomicAdd(&s_cnt, 1)] = keys[i];
    __syncthreads();
    for (int i = threadIdx.x; i < nlb; i += blockDim.x)
        if (keys[i] == kth) { const int j = atomicAdd(&s_cnt, 1); if (j < IDX_TOPB) o[j] = kth; }
}
// [q35-idxseg] decode rows: k_idx_local split over segments of IDX_SEG blocks (one CUDA block each, keys in shared
// memory) -> each segment's top-IDX_TOPB keys (fewer: all, pad 0) in cand [t][S][IDX_TOPB]; k_idx_local_merge then takes
// the top-IDX_TOPB of a row's S x IDX_TOPB candidates into out. The kept keys (as values) are the ones k_idx_local
// keeps, so k_idx_select's threshold and selection are the same. grid (S, rows)
constexpr int IDX_SEG = 2048, IDX_SMALL = 4096;  // segment size; rows up to IDX_SMALL blocks: one block (k_idx_local_seg1)
__global__ void __launch_bounds__(512) k_idx_local_seg(const float* __restrict__ scores, const int* __restrict__ pos0, Plan p,
                                                       int lbmax, int S, unsigned* __restrict__ cand,
                                                       const int* __restrict__ rpos = nullptr) { QE_IDLE_PROBE_SITE;
    __shared__ unsigned keys[IDX_SEG];
    __shared__ unsigned hist[256];
    __shared__ int s_cnt;
    const int s = blockIdx.x, t = blockIdx.y;
    const int pos = rpos ? rpos[t] : *pos0 + t, nbg = (pos + 1) / IDX_R;
    unsigned* o = cand + ((size_t)t * S + s) * IDX_TOPB;
    const int nlb = nbg <= IDX_TOPB ? 0 : owned_upto(p, IDX_R * nbg - 1) / IDX_R;
    const int lo = s * IDX_SEG, n = max(0, min(nlb, lo + IDX_SEG) - lo);
    for (int i = threadIdx.x; i < n; i += blockDim.x) keys[i] = fkey(scores[(size_t)t * lbmax + lo + i]);
    if (threadIdx.x == 0) s_cnt = 0;
    __syncthreads();
    if (n <= IDX_TOPB) {
        for (int i = threadIdx.x; i < IDX_TOPB; i += blockDim.x) o[i] = i < n ? keys[i] : 0u;
        return;
    }
    const unsigned kth = radix_kth(keys, n, IDX_TOPB, hist);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        if (keys[i] > kth) o[atomicAdd(&s_cnt, 1)] = keys[i];
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        if (keys[i] == kth) { const int j = atomicAdd(&s_cnt, 1); if (j < IDX_TOPB) o[j] = kth; }
}
// one launch: the segments of k_idx_local_seg, then the row's last-arriving segment block (ctr[t]: counter, reset by
// it) merges as k_idx_local_merge does. grid (S, rows), 512 threads; smem: the merge's S x IDX_TOPB keys (dynamic)
__global__ void __launch_bounds__(512) k_idx_local_seg1(const float* __restrict__ scores, const int* __restrict__ pos0, Plan p,
                                                        int lbmax, int S, unsigned* __restrict__ cand, unsigned* __restrict__ ctr,
                                                        unsigned* __restrict__ out, const int* __restrict__ rpos = nullptr,
                                                        int gm = 0) { QE_IDLE_PROBE_SITE;
    // gm ([q35-ctx-1m]): the merge reads the S x IDX_TOPB candidates from global memory (L2, __ldcg) instead of shared
    // memory, for S beyond the opt-in (1M context on 2 cards: 64 segments, 128 KB); same keys, same threshold
    extern __shared__ unsigned mk[];
    __shared__ unsigned keys[IDX_SEG];
    __shared__ unsigned hist[256];
    __shared__ int s_cnt;
    __shared__ unsigned s_last;
    const int s = blockIdx.x, t = blockIdx.y;
    const int pos = rpos ? rpos[t] : *pos0 + t, nbg = (pos + 1) / IDX_R;
    const int nlb = nbg <= IDX_TOPB ? 0 : owned_upto(p, IDX_R * nbg - 1) / IDX_R;
    if (nlb <= IDX_SMALL) {  // shallow rows: one block, one radix over all keys (as k_idx_local; two passes cost more)
        if (s != 0) return;
        unsigned* ot = out + (size_t)t * IDX_TOPB;
        if (nbg <= IDX_TOPB) {
            for (int i = threadIdx.x; i < IDX_TOPB; i += blockDim.x) ot[i] = 0u;
            return;
        }
        for (int i = threadIdx.x; i < nlb; i += blockDim.x) mk[i] = fkey(scores[(size_t)t * lbmax + i]);
        if (threadIdx.x == 0) s_cnt = 0;
        __syncthreads();
        if (nlb <= IDX_TOPB) {
            for (int i = threadIdx.x; i < IDX_TOPB; i += blockDim.x) ot[i] = i < nlb ? mk[i] : 0u;
            return;
        }
        const unsigned kth = radix_kth(mk, nlb, IDX_TOPB, hist);
        for (int i = threadIdx.x; i < nlb; i += blockDim.x)
            if (mk[i] > kth) ot[atomicAdd(&s_cnt, 1)] = mk[i];
        __syncthreads();
        for (int i = threadIdx.x; i < nlb; i += blockDim.x)
            if (mk[i] == kth) { const int j = atomicAdd(&s_cnt, 1); if (j < IDX_TOPB) ot[j] = kth; }
        return;
    }
    const int sr = min(S, (nlb + IDX_SEG - 1) / IDX_SEG);  // segments this row uses
    if (s >= sr) return;  // (an empty segment takes no part in the count)
    unsigned* o = cand + ((size_t)t * S + s) * IDX_TOPB;
    const int lo = s * IDX_SEG, n = max(0, min(nlb, lo + IDX_SEG) - lo);
    for (int i = threadIdx.x; i < n; i += blockDim.x) keys[i] = fkey(scores[(size_t)t * lbmax + lo + i]);
    if (threadIdx.x == 0) s_cnt = 0;
    __syncthreads();
    if (n <= IDX_TOPB) {
        for (int i = threadIdx.x; i < IDX_TOPB; i += blockDim.x) o[i] = i < n ? keys[i] : 0u;
    } else {
        const unsigned kth = radix_kth(keys, n, IDX_TOPB, hist);
        for (int i = threadIdx.x; i < n; i += blockDim.x)
            if (keys[i] > kth) o[atomicAdd(&s_cnt, 1)] = keys[i];
        __syncthreads();
        for (int i = threadIdx.x; i < n; i += blockDim.x)
            if (keys[i] == kth) { const int j = atomicAdd(&s_cnt, 1); if (j < IDX_TOPB) o[j] = kth; }
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) s_last = atomicAdd(ctr + t, 1u) == (unsigned)(sr - 1);
    __syncthreads();
    if (!s_last) return;
    unsigned* ot = out + (size_t)t * IDX_TOPB;
    if (threadIdx.x == 0) ctr[t] = 0u;
    if (nbg <= IDX_TOPB) {
        for (int i = threadIdx.x; i < IDX_TOPB; i += blockDim.x) ot[i] = 0u;
        return;
    }
    const int nm = sr * IDX_TOPB;
    if (gm) {
        const unsigned* cg = cand + (size_t)t * S * IDX_TOPB;
        if (threadIdx.x == 0) s_cnt = 0;
        __syncthreads();
        const unsigned kth = radix_kth_g(cg, nm, IDX_TOPB, hist);
        for (int i = threadIdx.x; i < nm; i += blockDim.x) { const unsigned kk = __ldcg(cg + i); if (kk > kth) ot[atomicAdd(&s_cnt, 1)] = kk; }
        __syncthreads();
        for (int i = threadIdx.x; i < nm; i += blockDim.x)
            if (__ldcg(cg + i) == kth) { const int j = atomicAdd(&s_cnt, 1); if (j < IDX_TOPB) ot[j] = kth; }
        return;
    }
    for (int i = threadIdx.x; i < nm; i += blockDim.x) mk[i] = __ldcg(cand + (size_t)t * S * IDX_TOPB + i);
    if (threadIdx.x == 0) s_cnt = 0;
    __syncthreads();
    const unsigned kth = radix_kth(mk, nm, IDX_TOPB, hist);
    for (int i = threadIdx.x; i < nm; i += blockDim.x)
        if (mk[i] > kth) ot[atomicAdd(&s_cnt, 1)] = mk[i];
    __syncthreads();
    for (int i = threadIdx.x; i < nm; i += blockDim.x)
        if (mk[i] == kth) { const int j = atomicAdd(&s_cnt, 1); if (j < IDX_TOPB) ot[j] = kth; }
}
// one block per row: top-IDX_TOPB of the row's S x IDX_TOPB candidates (dynamic smem S x IDX_TOPB keys) -> out, as
// k_idx_local writes it (rows with <= IDX_TOPB complete blocks: zeros, as k_idx_local)
__global__ void k_idx_local_merge(const unsigned* __restrict__ cand, const int* __restrict__ pos0, Plan p, int S,
                                  unsigned* __restrict__ out, const int* __restrict__ rpos = nullptr) { QE_IDLE_PROBE_SITE;
    extern __shared__ unsigned keys_sm[];
    __shared__ unsigned hist[256];
    __shared__ int s_cnt;
    const int t = blockIdx.x;
    const int pos = rpos ? rpos[t] : *pos0 + t, nbg = (pos + 1) / IDX_R;
    unsigned* o = out + (size_t)t * IDX_TOPB;
    if (nbg <= IDX_TOPB) {
        for (int i = threadIdx.x; i < IDX_TOPB; i += blockDim.x) o[i] = 0u;
        return;
    }
    // only the segments this row's complete blocks reach (the others hold no key: shallow rows merge few candidates)
    const int nlb = owned_upto(p, IDX_R * nbg - 1) / IDX_R;
    const int n = min(S, (nlb + IDX_SEG - 1) / IDX_SEG) * IDX_TOPB;
    for (int i = threadIdx.x; i < n; i += blockDim.x) keys_sm[i] = cand[(size_t)t * S * IDX_TOPB + i];
    if (threadIdx.x == 0) s_cnt = 0;
    __syncthreads();
    const unsigned kth = radix_kth(keys_sm, n, IDX_TOPB, hist);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        if (keys_sm[i] > kth) o[atomicAdd(&s_cnt, 1)] = keys_sm[i];
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        if (keys_sm[i] == kth) { const int j = atomicAdd(&s_cnt, 1); if (j < IDX_TOPB) o[j] = kth; }
}
// every card sends its local top keys of all rows to both peers ([2 slots][ngpu][MAXM][IDX_TOPB] keys)
// pace > 0 (test, slow-link emulation of the SM-store path): the stores are spread over bytes * pace ns, so they are in
// flight (and tax the card's other kernels) as long as on a link of 1 / pace GB/s
__global__ void k_idx_send(const unsigned* __restrict__ loc, int m, const __grid_constant__ Xchg xc, Plan p, float pace = 0.f,
                           unsigned long long* busy = nullptr) { QE_IDLE_PROBE_SITE;
    const int peer = blockIdx.x >= (unsigned)p.rank ? blockIdx.x + 1 : blockIdx.x;
    const unsigned s = *xc.seq + 1;
    unsigned* dst = reinterpret_cast<unsigned*>(xc.recv[peer]) + ((size_t)(s & (XSLOT - 1)) * p.ngpu + p.rank) * XROWS * IDX_TOPB;
    if (pace > 0.f) {
        __shared__ unsigned long long s_t0;
        if (threadIdx.x == 0) {  // this peer's bytes take their turn on the card's emulated egress link (FIFO, as the copies)
            unsigned long long now;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
            unsigned long long st = now;
            if (busy) {
                const unsigned long long d = (unsigned long long)((double)m * IDX_TOPB * 4 * pace);
                unsigned long long old = *(volatile unsigned long long*)busy;
                for (;;) {
                    st = old > now ? old : now;
                    const unsigned long long seen = atomicCAS(busy, old, st + d);
                    if (seen == old) break;
                    old = seen;
                }
            }
            s_t0 = st;
        }
        __syncthreads();
        const unsigned long long t0 = s_t0;
        constexpr int CH = 4096;  // words per paced piece
        for (int c0 = 0; c0 < m * IDX_TOPB; c0 += CH) {
            if (threadIdx.x == 0)
                for (;;) {
                    unsigned long long t;
                    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
                    if (t >= t0 + (unsigned long long)((double)c0 * 4 * pace)) break;
                    __nanosleep(500);
                }
            __syncthreads();
            for (int idx = c0 + threadIdx.x; idx < min(m * IDX_TOPB, c0 + CH); idx += blockDim.x) dst[idx] = loc[idx];
        }
    } else
    for (int idx = threadIdx.x; idx < m * IDX_TOPB; idx += blockDim.x) dst[idx] = loc[idx];
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        qe_st_release_sys(xc.flags[peer] + p.rank, s);
    }
}
// k_idx_send over gridDim.y blocks per peer with 16-byte stores (perf F.2: the single 256-thread block per peer moved
// the 2 MB of a 512-row chunk at ~7 GB/s); the last block of a peer raises its flag (xsend_done, scnt counters)
__global__ void k_idx_send16(const unsigned* __restrict__ loc, int m, const __grid_constant__ Xchg xc, Plan p) { QE_IDLE_PROBE_SITE;
    const int peer = blockIdx.x >= (unsigned)p.rank ? blockIdx.x + 1 : blockIdx.x;
    const unsigned s = *xc.seq + 1;
    uint4* dst = reinterpret_cast<uint4*>(reinterpret_cast<unsigned*>(xc.recv[peer]) +
                                          ((size_t)(s & (XSLOT - 1)) * p.ngpu + p.rank) * XROWS * IDX_TOPB);
    const uint4* src = reinterpret_cast<const uint4*>(loc);
    for (int idx = blockIdx.y * blockDim.x + threadIdx.x; idx < m * IDX_TOPB / 4; idx += gridDim.y * blockDim.x) dst[idx] = src[idx];
    xsend_done(xc, peer, s, p);
}
// global threshold = IDX_TOPB-th largest of the ngpu x IDX_TOPB gathered keys (ngpu <= kMaxTp); compact this card's selected blocks
// (score key >= threshold) into sel[t][0..nsel[t]). One block per row; the last block bumps the exchange.
__global__ void k_idx_select(const float* __restrict__ scores, const unsigned* __restrict__ loc, const int* __restrict__ pos0,
                             Plan p, int lbmax, const __grid_constant__ Xchg xc, int* __restrict__ sel, int* __restrict__ nsel,
                             const int* __restrict__ rpos = nullptr, bool skeys = false, KvPool kp = KvPool(),
                             const int* __restrict__ rbase = nullptr, int* __restrict__ psel = nullptr) { QE_IDLE_PROBE_SITE;
    __shared__ unsigned keys[kMaxTp * IDX_TOPB];  // ngpu <= kMaxTp (make_plan)
    __shared__ unsigned hist[256];
    __shared__ unsigned s_s;
    __shared__ int s_cnt;
    const int t = blockIdx.x;
    if (threadIdx.x == 0) {
        const unsigned s = *xc.seq + 1;
        for (int g = 0; g < p.ngpu; g++)
            if (g != p.rank)
                for (unsigned ws_ = 0; (int)(qe_ld_acquire_sys(xc.flags[p.rank] + g) - s) < 0;) { qe_wsleep(20); QE_WD_POLL(ws_, kWdQsaX, g, s, qe_ld_acquire_sys(xc.flags[p.rank] + g)); }
        s_s = s;
        s_cnt = 0;
    }
    __syncthreads();
    const int pos = rpos ? rpos[t] : *pos0 + t, nbg = (pos + 1) / IDX_R;
    if (nbg > IDX_TOPB) {
        const unsigned* rb = reinterpret_cast<const unsigned*>(xc.recv[p.rank]) + (size_t)(s_s & (XSLOT - 1)) * p.ngpu * XROWS * IDX_TOPB;
        for (int i = threadIdx.x; i < p.ngpu * IDX_TOPB; i += blockDim.x) {
            const int g = i / IDX_TOPB, j = i % IDX_TOPB;
            keys[i] = g == p.rank ? loc[(size_t)t * IDX_TOPB + j] : __ldcg(rb + ((size_t)g * XROWS + t) * IDX_TOPB + j);
        }
        __syncthreads();
        const unsigned thr = radix_kth(keys, p.ngpu * IDX_TOPB, IDX_TOPB, hist);
        const int nlb = owned_upto(p, IDX_R * nbg - 1) / IDX_R;
        // ordered compaction (ascending block index: the same list every run, no atomic order)
        __shared__ int wcnt[32];
        const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
        for (int b0 = 0; b0 < nlb; b0 += blockDim.x) {
            const int i = b0 + threadIdx.x;
            const float sv = i < nlb ? scores[(size_t)t * lbmax + i] : 0.f;
            const bool f = i < nlb && (skeys ? __float_as_uint(sv) : fkey(sv)) >= thr;
            const unsigned bal = __ballot_sync(0xffffffffu, f);
            if (lane == 0) wcnt[wid] = __popc(bal);
            __syncthreads();
            int base = s_cnt;
            for (int w = 0; w < wid; w++) base += wcnt[w];
            if (f) {
                const int j = base + __popc(bal & ((1u << lane) - 1u));
                if (j < lbmax) sel[(size_t)t * lbmax + j] = i;
            }
            __syncthreads();
            if (threadIdx.x == 0) for (int w = 0; w < nw; w++) s_cnt += wcnt[w];
            __syncthreads();
        }
        if (threadIdx.x == 0) nsel[t] = min(s_cnt, lbmax);
    } else if (threadIdx.x == 0) {
        nsel[t] = -1;  // no selection: every visible key
    }
    __syncthreads();
    if (kp.ctl) {  // KV streaming: this row's keys resident (the selection just written by this block)
        const unsigned id = __ldcg(kp.ctl) + 1;
        int ns = nbg > IDX_TOPB ? min(s_cnt, lbmax) : -1, tb0, tb1;
        kv_need_range(p, pos, ns, tb0, tb1);
        if (ns < 0) ns = 0;
        kv_need_ents(kp, id, rbase ? (size_t)rbase[t] : 0, sel + (size_t)t * lbmax, ns, tb0, tb1, threadIdx.x >> 5, blockDim.x >> 5,
                     psel ? psel + (size_t)t * lbmax : nullptr);
        __syncthreads();
        if (threadIdx.x == 0) kv_need_done(kp, id, gridDim.x);
    }
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(xc.done, 1u) == gridDim.x - 1) {
            *xc.done = 0;
            *xc.seq = s_s;
            __threadfence();
        }
    }
}

// [q35-idxsel] k_idx_select for decode rows on one rank without KV streaming, over segments of IDX_SEG blocks: grid
// (S, rows). Every block takes the threshold from the row's IDX_TOPB kept keys (loc), counts its segment's selected
// blocks, publishes the count (cnt[t][s] + 1, 0 = not yet), waits for the lower segments' counts (all blocks of the
// launch are resident: S x rows small), writes its indices at their place in the ascending list. The row's last block
// writes nsel and resets the counts; the launch's last block bumps the sequence as k_idx_select does. Same output.
__global__ void __launch_bounds__(512) k_idx_select_seg(const float* __restrict__ scores, const unsigned* __restrict__ loc,
                                                        const int* __restrict__ pos0, Plan p, int lbmax, int S,
                                                        const __grid_constant__ Xchg xc, int* __restrict__ sel,
                                                        int* __restrict__ nsel, unsigned* __restrict__ cnt,
                                                        unsigned* __restrict__ rowdone, const int* __restrict__ rpos = nullptr,
                                                        const unsigned* __restrict__ thr_in = nullptr) { QE_IDLE_PROBE_SITE;
    __shared__ unsigned keys[IDX_TOPB];
    __shared__ unsigned hist[256];
    __shared__ int wcnt[16];
    __shared__ int s_n, s_base;
    __shared__ unsigned s_last;
    const int s = blockIdx.x, t = blockIdx.y, lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const int pos = rpos ? rpos[t] : *pos0 + t, nbg = (pos + 1) / IDX_R;
    const bool on = nbg > IDX_TOPB;
    const int nlb = on ? owned_upto(p, IDX_R * nbg - 1) / IDX_R : 0;
    const int sr = on ? max(1, min(S, (nlb + IDX_SEG - 1) / IDX_SEG)) : 1;
    if (s < sr && on) {
        unsigned thr;
        if (thr_in) thr = thr_in[t];  // [e-idxsel-tp] TP ranks: the global threshold of k_idx_thr
        else {
        for (int i = threadIdx.x; i < IDX_TOPB; i += blockDim.x) keys[i] = loc[(size_t)t * IDX_TOPB + i];
        __syncthreads();
        thr = radix_kth(keys, IDX_TOPB, IDX_TOPB, hist);
        }
        const int lo = s * IDX_SEG, hi = min(nlb, lo + IDX_SEG);
        // pass 1: count
        int c = 0;
        for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) c += fkey(scores[(size_t)t * lbmax + i]) >= thr;
        for (int o = 16; o > 0; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
        if (lane == 0) wcnt[wid] = c;
        __syncthreads();
        if (threadIdx.x == 0) {
            int n = 0;
            for (int w = 0; w < nw; w++) n += wcnt[w];
            s_n = n;
            __threadfence();
            atomicExch(cnt + (size_t)t * S + s, (unsigned)n + 1u);
            int base = 0;  // the lower segments' counts (published by blocks of the same launch)
            for (int q = 0; q < s; q++) {
                unsigned v;
                while ((v = atomicAdd(cnt + (size_t)t * S + q, 0u)) == 0u) qe_wsleep(32);
                base += (int)v - 1;
            }
            s_base = base;
        }
        __syncthreads();
        // pass 2: ordered writes (as k_idx_select's compaction, from this segment's base)
        int run = s_base;
        for (int b0 = lo; b0 < hi; b0 += blockDim.x) {
            const int i = b0 + threadIdx.x;
            const bool f = i < hi && fkey(scores[(size_t)t * lbmax + i]) >= thr;
            const unsigned bal = __ballot_sync(0xffffffffu, f);
            if (lane == 0) wcnt[wid] = __popc(bal);
            __syncthreads();
            int base = run;
            for (int w = 0; w < wid; w++) base += wcnt[w];
            if (f) {
                const int j = base + __popc(bal & ((1u << lane) - 1u));
                if (j < lbmax) sel[(size_t)t * lbmax + j] = i;
            }
            int tot = 0;
            for (int w = 0; w < nw; w++) tot += wcnt[w];
            run += tot;
            __syncthreads();
        }
    }
    // row completion: the row's last block (of its sr) writes nsel and clears the counts
    if (threadIdx.x == 0) {
        __threadfence();
        if (s < sr) {
            s_last = atomicAdd(rowdone + t, 1u) == (unsigned)(sr - 1);
            if (s_last) {
                rowdone[t] = 0u;
                if (on) {
                    int tot = 0;
                    for (int q = 0; q < sr; q++) { tot += (int)atomicAdd(cnt + (size_t)t * S + q, 0u) - 1; cnt[(size_t)t * S + q] = 0u; }
                    nsel[t] = min(tot, lbmax);
                } else {
                    nsel[t] = -1;  // no selection: every visible key
                }
            }
        }
        const unsigned s0 = *xc.seq + 1;  // (one rank: no peer flags to wait for)
        __threadfence();
        if (atomicAdd(xc.done, 1u) == gridDim.x * gridDim.y - 1) {
            *xc.done = 0;
            *xc.seq = s0;
            __threadfence();
        }
    }
}
// [e-idxsel-tp] TP ranks, decode rows: the head of k_idx_select alone (wait for the peers' keys, the global threshold =
// IDX_TOPB-th largest of the ngpu x IDX_TOPB gathered keys) -> thr[t]; k_idx_select_seg(thr_in) then compacts the
// selected blocks over segments (k_idx_select did it in one block per row: 62 us per call at 504K). Same threshold,
// same ascending list. Does not bump the exchange (k_idx_select_seg does). One block per row, 1024 threads
__global__ void k_idx_thr(const unsigned* __restrict__ loc, const int* __restrict__ pos0, Plan p,
                          const __grid_constant__ Xchg xc, unsigned* __restrict__ thr) { QE_IDLE_PROBE_SITE;
    __shared__ unsigned keys[kMaxTp * IDX_TOPB];
    __shared__ unsigned hist[256];
    __shared__ unsigned s_s;
    const int t = blockIdx.x;
    if (threadIdx.x == 0) {
        const unsigned s = *xc.seq + 1;
        for (int g = 0; g < p.ngpu; g++)
            if (g != p.rank)
                for (unsigned ws_ = 0; (int)(qe_ld_acquire_sys(xc.flags[p.rank] + g) - s) < 0;) { qe_wsleep(20); QE_WD_POLL(ws_, kWdQsaX, g, s, qe_ld_acquire_sys(xc.flags[p.rank] + g)); }
        s_s = s;
    }
    __syncthreads();
    const int pos = *pos0 + t, nbg = (pos + 1) / IDX_R;
    if (nbg <= IDX_TOPB) return;
    const unsigned* rb = reinterpret_cast<const unsigned*>(xc.recv[p.rank]) + (size_t)(s_s & (XSLOT - 1)) * p.ngpu * XROWS * IDX_TOPB;
    for (int i = threadIdx.x; i < p.ngpu * IDX_TOPB; i += blockDim.x) {
        const int g = i / IDX_TOPB, j = i % IDX_TOPB;
        keys[i] = g == p.rank ? loc[(size_t)t * IDX_TOPB + j] : __ldcg(rb + ((size_t)g * XROWS + t) * IDX_TOPB + j);
    }
    __syncthreads();
    const unsigned th = radix_kth(keys, p.ngpu * IDX_TOPB, IDX_TOPB, hist);
    if (threadIdx.x == 0) thr[t] = th;
}
// [q4pf-idxsel1] one rank (every block of the context on this card): k_idx_local + k_idx_select in one kernel. The
// threshold of k_idx_select is the IDX_TOPB-th largest of the local top keys = the IDX_TOPB-th largest key of the row
// (radix over the scores, keys formed on the fly: no key array, no second radix), then the same ordered compaction of
// key >= threshold: the same sel / nsel (bit-identical), and the same exchange counter bump. One block per row, 1024
// threads. Not for KV streaming (kp) or several ranks.
__global__ void __launch_bounds__(1024) k_idx_sel1(const float* __restrict__ scores, const int* __restrict__ pos0, Plan p, int lbmax,
                                                   const __grid_constant__ Xchg xc, int* __restrict__ sel, int* __restrict__ nsel) { QE_IDLE_PROBE_SITE;
    __shared__ unsigned hist[256];
    __shared__ int s_cnt;
    __shared__ int wcnt[32];
    const int t = blockIdx.x;
    if (threadIdx.x == 0) s_cnt = 0;
    const int pos = *pos0 + t, nbg = (pos + 1) / IDX_R;
    const float* sr = scores + (size_t)t * lbmax;
    if (nbg > IDX_TOPB) {
        const int nlb = owned_upto(p, IDX_R * nbg - 1) / IDX_R;
        unsigned thr = 0u;  // (<= IDX_TOPB blocks: the pads make the threshold 0, every block passes)
        if (nlb > IDX_TOPB) {
            unsigned prefix = 0u, mask = 0u, k = IDX_TOPB;
            for (int shift = 24; shift >= 0; shift -= 8) {
                for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0u;
                __syncthreads();
                for (int i = threadIdx.x; i < nlb; i += blockDim.x) {
                    const unsigned kk = fkey(sr[i]);
                    if ((kk & mask) == prefix) atomicAdd(&hist[(kk >> shift) & 255u], 1u);
                }
                __syncthreads();
                __shared__ unsigned s_digit, s_rem;
                if (threadIdx.x < 32) radix_digit_w(hist, k, &s_digit, &s_rem);
                __syncthreads();
                prefix |= s_digit << shift;
                mask |= 255u << shift;
                k = s_rem;
                __syncthreads();
            }
            thr = prefix;
        }
        __syncthreads();
        const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
        for (int b0 = 0; b0 < nlb; b0 += blockDim.x) {
            const int i = b0 + threadIdx.x;
            const bool f = i < nlb && fkey(sr[i]) >= thr;
            const unsigned bal = __ballot_sync(0xffffffffu, f);
            if (lane == 0) wcnt[wid] = __popc(bal);
            __syncthreads();
            int base = s_cnt;
            for (int w = 0; w < wid; w++) base += wcnt[w];
            if (f) {
                const int j = base + __popc(bal & ((1u << lane) - 1u));
                if (j < lbmax) sel[(size_t)t * lbmax + j] = i;
            }
            __syncthreads();
            if (threadIdx.x == 0) for (int w = 0; w < nw; w++) s_cnt += wcnt[w];
            __syncthreads();
        }
        if (threadIdx.x == 0) nsel[t] = min(s_cnt, lbmax);
    } else if (threadIdx.x == 0) {
        nsel[t] = -1;
    }
    if (threadIdx.x == 0) {  // the exchange counter as k_idx_select (seq + 1 once per launch)
        const unsigned s = *xc.seq + 1;
        __threadfence();
        if (atomicAdd(xc.done, 1u) == gridDim.x - 1) {
            *xc.done = 0;
            *xc.seq = s;
            __threadfence();
        }
    }
}
// [pfs-sel1s] k_idx_sel1 with one pass over the row's scores in global memory (at 128K a 512-row launch re-read ~64 MB of
// scores 5 times from DRAM: 313 us per call). The first pass keeps the keys' top 16 bits in shared memory (2 bytes per
// block; rows of up to `cap` blocks) and the top-byte histogram; the second digit comes from the shared copy; only the
// blocks whose top 16 bits equal the threshold's prefix re-read their full key (a gather) for the low two digits; the
// ordered compaction tests top16 > prefix from shared memory and gathers the full key only on equality. Same radix
// digits (radix_digit_w), so the same threshold, the same ordered list: bit-identical. Rows past `cap`: the k_idx_sel1
// passes. Dynamic shared memory: cap * 2 bytes.
__global__ void __launch_bounds__(1024) k_idx_sel1s(const float* __restrict__ scores, const int* __restrict__ pos0, Plan p, int lbmax,
                                                    const __grid_constant__ Xchg xc, int* __restrict__ sel, int* __restrict__ nsel, int cap) { QE_IDLE_PROBE_SITE;
    extern __shared__ unsigned short h16[];
    __shared__ unsigned hist[256];
    __shared__ int s_cnt;
    __shared__ int wcnt[32];
    __shared__ unsigned s_digit, s_rem;
    const int t = blockIdx.x;
    if (threadIdx.x == 0) s_cnt = 0;
    const int pos = *pos0 + t, nbg = (pos + 1) / IDX_R;
    const float* sr = scores + (size_t)t * lbmax;
    if (nbg > IDX_TOPB) {
        const int nlb = owned_upto(p, IDX_R * nbg - 1) / IDX_R;
        const bool sm = nlb <= cap;
        unsigned thr = 0u;
        if (nlb > IDX_TOPB) {
            unsigned prefix = 0u, mask = 0u, k = IDX_TOPB;
            for (int shift = 24; shift >= 0; shift -= 8) {
                for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0u;
                __syncthreads();
                if (!sm) {  // (long rows: the k_idx_sel1 pass)
                    for (int i = threadIdx.x; i < nlb; i += blockDim.x) {
                        const unsigned kk = fkey(sr[i]);
                        if ((kk & mask) == prefix) atomicAdd(&hist[(kk >> shift) & 255u], 1u);
                    }
                } else if (shift == 24) {  // the one full pass: top 16 bits kept
                    for (int i = threadIdx.x; i < nlb; i += blockDim.x) {
                        const unsigned kk = fkey(sr[i]);
                        h16[i] = (unsigned short)(kk >> 16);
                        atomicAdd(&hist[kk >> 24], 1u);
                    }
                } else if (shift == 16) {
                    for (int i = threadIdx.x; i < nlb; i += blockDim.x) {
                        const unsigned hk = (unsigned)h16[i] << 16;
                        if ((hk & mask) == prefix) atomicAdd(&hist[(hk >> 16) & 255u], 1u);
                    }
                } else {  // low digits: only the blocks with the prefix's top 16 bits read their key again
                    const unsigned p16 = prefix >> 16;
                    for (int i = threadIdx.x; i < nlb; i += blockDim.x) {
                        if (h16[i] != p16) continue;
                        const unsigned kk = fkey(sr[i]);
                        if ((kk & mask) == prefix) atomicAdd(&hist[(kk >> shift) & 255u], 1u);
                    }
                }
                __syncthreads();
                if (threadIdx.x < 32) radix_digit_w(hist, k, &s_digit, &s_rem);
                __syncthreads();
                prefix |= s_digit << shift;
                mask |= 255u << shift;
                k = s_rem;
                __syncthreads();
            }
            thr = prefix;
        }
        __syncthreads();
        const unsigned t16 = thr >> 16;
        const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
        for (int b0 = 0; b0 < nlb; b0 += blockDim.x) {
            const int i = b0 + threadIdx.x;
            bool f = false;
            if (i < nlb) {
                if (!sm || nlb <= IDX_TOPB) f = fkey(sr[i]) >= thr;
                else {
                    const unsigned hh = h16[i];
                    f = hh > t16 || (hh == t16 && fkey(sr[i]) >= thr);
                }
            }
            const unsigned bal = __ballot_sync(0xffffffffu, f);
            if (lane == 0) wcnt[wid] = __popc(bal);
            __syncthreads();
            int base = s_cnt;
            for (int w = 0; w < wid; w++) base += wcnt[w];
            if (f) {
                const int j = base + __popc(bal & ((1u << lane) - 1u));
                if (j < lbmax) sel[(size_t)t * lbmax + j] = i;
            }
            __syncthreads();
            if (threadIdx.x == 0) for (int w = 0; w < nw; w++) s_cnt += wcnt[w];
            __syncthreads();
        }
        if (threadIdx.x == 0) nsel[t] = min(s_cnt, lbmax);
    } else if (threadIdx.x == 0) {
        nsel[t] = -1;
    }
    if (threadIdx.x == 0) {  // the exchange counter as k_idx_select (seq + 1 once per launch)
        const unsigned s = *xc.seq + 1;
        __threadfence();
        if (atomicAdd(xc.done, 1u) == gridDim.x - 1) {
            *xc.done = 0;
            *xc.seq = s;
            __threadfence();
        }
    }
}
// gate counters of KV streaming (FLASH_SELWIN, debug): per call (one layer of one forward) the selected blocks of
// the rows vs windows of the last 8K / 16K / 32K positions, and the union of the call's blocks vs a recency cache
// (block stamped with the call id of its last use; miss = not used in the last H calls of this layer). One block.
// c[0] rows, 1 selected, 2 sel outside 8K, 3 outside 16K, 4 outside 32K, 5 union, 6 union out 16K, 7 union out 32K,
// 8 miss(out 16K, H=1), 9 miss(16K, H=8), 10 miss(16K, H=64), 11 miss(32K, H=8), 12 calls, 13 visible owned blocks,
// 14 miss(16K, never used)
__global__ void k_sel_win(const int* __restrict__ sel, const int* __restrict__ nsel, const int* __restrict__ pos0, int m,
                          int lbmax, Plan p, unsigned* __restrict__ stamp, unsigned* __restrict__ cid,
                          unsigned long long* __restrict__ c) { QE_IDLE_PROBE_SITE;
    __shared__ unsigned s_id;
    __shared__ unsigned long long acc[15];
    if (threadIdx.x < 15) acc[threadIdx.x] = 0;
    if (threadIdx.x == 0) s_id = *cid + 1;
    __syncthreads();
    const unsigned id = s_id;
    for (int t = 0; t < m; t++) {
        const int ns = nsel[t];
        if (ns < 0) continue;
        const int pos = *pos0 + t;
        if (threadIdx.x == 0) { atomicAdd(&acc[0], 1ull); atomicAdd(&acc[1], (unsigned long long)ns);
                                atomicAdd(&acc[13], (unsigned long long)(owned_upto(p, pos) / IDX_R)); }
        for (int i = threadIdx.x; i < ns; i += blockDim.x) {
            const int b = sel[(size_t)t * lbmax + i], r = b * IDX_R;
            const int bp = (r / p.own) * p.period + p.own0 + r % p.own + IDX_R - 1;  // last position of the block
            const int age = pos - bp;
            if (age > 8192) atomicAdd(&acc[2], 1ull);
            if (age > 16384) atomicAdd(&acc[3], 1ull);
            if (age > 32768) atomicAdd(&acc[4], 1ull);
            const unsigned old = atomicMax(stamp + b, id);
            if (old < id) {
                atomicAdd(&acc[5], 1ull);
                if (age > 16384) {
                    atomicAdd(&acc[6], 1ull);
                    if (id - old > 1) atomicAdd(&acc[8], 1ull);
                    if (id - old > 8) atomicAdd(&acc[9], 1ull);
                    if (id - old > 64) atomicAdd(&acc[10], 1ull);
                    if (old == 0) atomicAdd(&acc[14], 1ull);
                }
                if (age > 32768) { atomicAdd(&acc[7], 1ull); if (id - old > 8) atomicAdd(&acc[11], 1ull); }
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) { *cid = id; acc[12] = 1; }
    __syncthreads();
    if (threadIdx.x < 15) atomicAdd(c + threadIdx.x, acc[threadIdx.x]);
}

// QSA variant B: q is computed for the local heads only; every card sends its 8 heads' q rows ([MAXM][8][HD]) to
// both peers (receive buffer [2 slots][ngpu][MAXM][8][HD]); the attention waits for the peer's flag per block.
__global__ void k_qxsend(const float* __restrict__ qb, int m, const __grid_constant__ Xchg xc, Plan p) { QE_IDLE_PROBE_SITE;
    const int peer = blockIdx.x >= (unsigned)p.rank ? blockIdx.x + 1 : blockIdx.x;
    const unsigned s = *xc.seq + 1;
    float* dst = xc.recv[peer] + ((size_t)(s & (XSLOT - 1)) * p.ngpu + p.rank) * XROWS * qper(p);
    for (int idx = blockIdx.y * blockDim.x + threadIdx.x; idx < m * qper(p) / 4; idx += gridDim.y * blockDim.x) {
        const int t = idx / (qper(p) / 4), r = idx % (qper(p) / 4);
        reinterpret_cast<float4*>(dst)[idx] = reinterpret_cast<const float4*>(qb + ((size_t)t * (NQ + 4) + p.q0) * HD)[r];
    }
    xsend_done(xc, peer, s, p);
}
// fp16 exchange formats (prefill chunks, tensor-core attention only): q heads as fp16 * 1/16 ([t][8][HD] halves in the
// slot), partials as the normalized output in fp16 + (max, sum) fp32: a record of XP16 floats per (row, head)
constexpr int XP16 = HD / 2 + 4;  // 128 floats of halves, m, l, pad (16-byte aligned records)
__global__ void k_qxsend16(const float* __restrict__ qb, int m, const __grid_constant__ Xchg xc, Plan p) { QE_IDLE_PROBE_SITE;
    const int peer = blockIdx.x >= (unsigned)p.rank ? blockIdx.x + 1 : blockIdx.x;
    const unsigned s = *xc.seq + 1;
    __half* dst = reinterpret_cast<__half*>(xc.recv[peer] + ((size_t)(s & (XSLOT - 1)) * p.ngpu + p.rank) * XROWS * qper(p));
    for (int idx = blockIdx.y * blockDim.x + threadIdx.x; idx < m * qper(p) / 8; idx += gridDim.y * blockDim.x) {
        const int t = idx / (qper(p) / 8), r = idx % (qper(p) / 8);
        const float4* src = reinterpret_cast<const float4*>(qb + ((size_t)t * (NQ + 4) + p.q0) * HD) + 2 * r;
        const float4 a = src[0], b = src[1];
        constexpr float k = 1.f / 16.f;
        reinterpret_cast<uint4*>(dst)[idx] = make_uint4(f2h2(a.x * k, a.y * k), f2h2(a.z * k, a.w * k), f2h2(b.x * k, b.y * k), f2h2(b.z * k, b.w * k));
    }
    xsend_done(xc, peer, s, p);
}
// [q35-xll] k_qxsend16 with the exchange number in each 16-byte word (6 fp16 q values + s): no fence, no flag
__global__ void k_qxsend16_ll(const float* __restrict__ qb, int m, const __grid_constant__ Xchg xc, Plan p) {
    const int peer = blockIdx.x >= (unsigned)p.rank ? blockIdx.x + 1 : blockIdx.x;
    const unsigned s = *xc.seq + 1;
    const int qp = qper(p);
    uint4* dst = reinterpret_cast<uint4*>(xc.recv[peer] + ((size_t)(s & (XSLOT - 1)) * p.ngpu + p.rank) * XROWS * qp);
    const int rw = QPC(p) * kQllHW;  // [qfn4-xllq3] words per row of this card's QPC heads
    for (int idx = blockIdx.y * blockDim.x + threadIdx.x; idx < m * rw; idx += gridDim.y * blockDim.x) {
        const int t = idx / rw, w = idx % rw, hh = w / kQllHW, wj = w % kQllHW;
        const float* src = qb + ((size_t)t * (NQ + 4) + p.q0 + hh) * HD;
        constexpr float k = 1.f / 16.f;
        unsigned u[3];
#pragma unroll
        for (int j = 0; j < 3; j++) {
            const int c = 6 * wj + 2 * j;
            u[j] = c < HD ? f2h2(src[c] * k, src[c + 1] * k) : 0u;
        }
        asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(dst + idx), "r"(u[0]), "r"(u[1]), "r"(u[2]), "r"(xll_tag(s)) : "memory");
    }
}
// FLASH_QX_LOCAL: the q heads of owner `peer` (computed on this card into qb) in the fp16 format of k_qxsend16, into this
// card's own receive slot of that owner; the last block of an owner raises this card's own flag word for it
__global__ void k_qxlocal16(const float* __restrict__ qb, int m, const __grid_constant__ Xchg xc, Plan p) { QE_IDLE_PROBE_SITE;
    const int owner = blockIdx.x >= (unsigned)p.rank ? blockIdx.x + 1 : blockIdx.x;
    const unsigned s = *xc.seq + 1;
    __half* dst = reinterpret_cast<__half*>(xc.recv[p.rank] + ((size_t)(s & (XSLOT - 1)) * p.ngpu + owner) * XROWS * qper(p));
    for (int idx = blockIdx.y * blockDim.x + threadIdx.x; idx < m * qper(p) / 8; idx += gridDim.y * blockDim.x) {
        const int t = idx / (qper(p) / 8), r = idx % (qper(p) / 8);
        const float4* src = reinterpret_cast<const float4*>(qb + ((size_t)t * (NQ + 4) + qbeg(p, owner)) * HD) + 2 * r;
        const float4 a = src[0], b = src[1];
        constexpr float k = 1.f / 16.f;
        reinterpret_cast<uint4*>(dst)[idx] = make_uint4(f2h2(a.x * k, a.y * k), f2h2(a.z * k, a.w * k), f2h2(b.x * k, b.y * k), f2h2(b.z * k, b.w * k));
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(xc.scnt + owner, 1u) == gridDim.y - 1) {
            xc.scnt[owner] = 0u;
            __threadfence();
            qe_st_release_sys(xc.flags[p.rank] + owner, s);
        }
    }
}
// ahead: exchanges of this kind sent but not yet consumed here (pipelined QSA chunks, prefill-r3)
__global__ void k_xsend16(const float* __restrict__ part, int m, const __grid_constant__ Xchg xc, Plan p, int ahead = 0) { QE_IDLE_PROBE_SITE;
    const int peer = blockIdx.x >= (unsigned)p.rank ? blockIdx.x + 1 : blockIdx.x;
    const unsigned s = *xc.seq + 1 + ahead;
    float* dst = xc.recv[peer] + ((size_t)(s & (XSLOT - 1)) * p.ngpu + p.rank) * XROWS * xper(p);
    const int qpc = QPC(p), h0 = qbeg(p, peer);
    for (int idx = blockIdx.y * blockDim.x + threadIdx.x; idx < m * qpc * 32; idx += gridDim.y * blockDim.x) {
        const int rec = idx >> 5, l8 = idx & 31, t = rec / qpc, hl = rec - t * qpc;
        const float* src = part + ((size_t)t * NQ + h0 + hl) * (HD + 2);
        const float L = src[HD + 1], inv = L > 0.f ? 1.f / L : 0.f;
        const float2* s2 = reinterpret_cast<const float2*>(src) + 4 * l8;  // records of HD + 2 floats: 8-byte aligned
        const float2 a0 = s2[0], a1 = s2[1], b0 = s2[2], b1 = s2[3];
        const float4 a = make_float4(a0.x, a0.y, a1.x, a1.y), b = make_float4(b0.x, b0.y, b1.x, b1.y);
        float* rd = dst + (size_t)rec * XP16;
        reinterpret_cast<uint4*>(rd)[l8] = make_uint4(f2h2(a.x * inv, a.y * inv), f2h2(a.z * inv, a.w * inv), f2h2(b.x * inv, b.y * inv), f2h2(b.z * inv, b.w * inv));
        if (l8 == 0) *reinterpret_cast<float2*>(rd + HD / 2) = make_float2(src[HD], L);
    }
    xsend_done(xc, peer, s, p);
}
// as k_qsa_comb2 with the peers' partials in the fp16 format
__global__ void k_qsa_comb16(const float* __restrict__ part, int m, const float* __restrict__ proj, int ld,
                             bf16* __restrict__ out, int ldo, const __grid_constant__ Xchg xc, Plan p, int gate_off, bool rot = false) { QE_IDLE_PROBE_SITE;
    __shared__ unsigned s_s;
    __shared__ float xs[HD];
    if (threadIdx.x == 0) {
        const unsigned s = *xc.seq + 1;
        for (int g = 0; g < p.ngpu; g++)
            if (g != p.rank)
                for (unsigned ws_ = 0; (int)(qe_ld_acquire_sys(xc.flags[p.rank] + g) - s) < 0;) { qe_wsleep(20); QE_WD_POLL(ws_, kWdQsaX, g, s, qe_ld_acquire_sys(xc.flags[p.rank] + g)); }
        s_s = s;
    }
    __syncthreads();
    const unsigned s = s_s;
    const int hl = blockIdx.x, t = blockIdx.y, d = threadIdx.x, h = p.q0 + hl;
    const float* rb = xc.recv[p.rank] + (size_t)(s & (XSLOT - 1)) * p.ngpu * XROWS * xper(p);
    const float* own = part + ((size_t)t * NQ + h) * (HD + 2);
    float M = __ldcg(own + HD);
    for (int g = 0; g < p.ngpu; g++)
        if (g != p.rank) M = fmaxf(M, __ldcg(rb + ((size_t)g * XROWS * xper(p)) + ((size_t)t * QPC(p) + hl) * XP16 + HD / 2));
    float a = 0.f, L = 0.f;
    {
        const float mg = __ldcg(own + HD);
        if (mg != -INFINITY) {
            const float c = __expf(mg - M);
            a += c * __ldcg(own + d);
            L += c * __ldcg(own + HD + 1);
        }
    }
    for (int g = 0; g < p.ngpu; g++) {
        if (g == p.rank) continue;
        const float* rec = rb + ((size_t)g * XROWS * xper(p)) + ((size_t)t * QPC(p) + hl) * XP16;
        const float mg = __ldcg(rec + HD / 2);
        if (mg == -INFINITY) continue;
        const float w = __expf(mg - M) * __ldcg(rec + HD / 2 + 1);
        a += w * __half2float(reinterpret_cast<const __half*>(rec)[d]);
        L += w;
    }
    float v = a / L;
    if (rot) v = kv4_fwht(v, d, xs) * kv4_sign(d);  // (as k_qsa_comb2)
    const float gate = proj[(size_t)t * ld + gate_off + hl * HD + d];
    out[(size_t)t * ldo + hl * HD + d] = __float2bfloat16(v * sigm(gate));
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(xc.done, 1u) == gridDim.x * gridDim.y - 1) {
            *xc.done = 0;
            *xc.seq = s;
            __threadfence();
        }
    }
}
// as k_qsa_attn, q of a peer's head from the receive buffer (after its flag); the last block bumps the q exchange
__global__ void k_qsa_attn_b(const float* __restrict__ qb, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
                             const float* __restrict__ ks, const float* __restrict__ vs, const int* __restrict__ pos0,
                             float* __restrict__ out, Plan p, const __grid_constant__ Xchg xq, const int* __restrict__ sel,
                             const int* __restrict__ nsel, int lbmax, const int* __restrict__ kvb0 = nullptr) { QE_IDLE_PROBE_SITE;
    __shared__ float qs[HD];
    __shared__ float wm[8], wl[8];
    __shared__ float wacc[8][HD];
    __shared__ unsigned s_s;
    if (kvb0) { const size_t rb = *kvb0; kc += rb * NKV * HD; vc += rb * NKV * HD; ks += rb * NKV; vs += rb * NKV; }  // slot region
    const int h = blockIdx.x, t = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int owner = qown(p, h);
    if (threadIdx.x == 0) {
        const unsigned s = *xq.seq + 1;
        if (owner != p.rank)
            for (unsigned ws_ = 0; (int)(qe_ld_acquire_sys(xq.flags[p.rank] + owner) - s) < 0;) { qe_wsleep(20); QE_WD_POLL(ws_, kWdQsaX, owner, s, qe_ld_acquire_sys(xq.flags[p.rank] + owner)); }
        s_s = s;
    }
    __syncthreads();
    const float* qsrc = owner == p.rank ? qb + ((size_t)t * (NQ + 4) + h) * HD
                                        : xq.recv[p.rank] + (((size_t)(s_s & (XSLOT - 1)) * p.ngpu + owner) * XROWS + t) * qper(p) + (h - qbeg(p, owner)) * HD;
    qs[threadIdx.x] = __ldcg(qsrc + threadIdx.x) * (1.f / 16.f);
    __syncthreads();
    const int kvh = h / (NQ / NKV);
    const int pos = *pos0 + t;
    float q8[8];
#pragma unroll
    for (int e = 0; e < 8; e++) q8[e] = qs[lane * 8 + e];
    float mx = -INFINITY, l = 0.f, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    // keys: all owned rows <= pos (no selection), else the rows of the selected blocks + the owned tail rows
    const int ns = sel ? nsel[t] : -1;
    const int nrows_all = owned_upto(p, pos);
    const int rc = ns < 0 ? nrows_all : owned_upto(p, IDX_R * ((pos + 1) / IDX_R) - 1);  // rows of complete blocks
    const int nit = ns < 0 ? nrows_all : ns * IDX_R + (nrows_all - rc);
    for (int it = warp; it < nit; it += 8) {
        const int r = ns < 0 ? it : (it < ns * IDX_R ? sel[(size_t)t * lbmax + it / IDX_R] * IDX_R + it % IDX_R : rc + it - ns * IDX_R);
        const uint2 kw = *reinterpret_cast<const uint2*>(kc + ((size_t)r * NKV + kvh) * HD + lane * 8);
        const uint8_t* kb = reinterpret_cast<const uint8_t*>(&kw);
        float sc = 0.f;
#pragma unroll
        for (int e = 0; e < 8; e++) sc += q8[e] * float(*reinterpret_cast<const __nv_fp8_e4m3*>(kb + e));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sc += __shfl_xor_sync(0xffffffffu, sc, o);
        sc *= ks[r * NKV + kvh];
        const float nm = fmaxf(mx, sc);
        const float c = __expf(mx - nm), e1 = __expf(sc - nm);
        l = l * c + e1;
        const uint2 vw = *reinterpret_cast<const uint2*>(vc + ((size_t)r * NKV + kvh) * HD + lane * 8);
        const uint8_t* vb = reinterpret_cast<const uint8_t*>(&vw);
        const float vsc = vs[r * NKV + kvh] * e1;
#pragma unroll
        for (int e = 0; e < 8; e++) acc[e] = acc[e] * c + vsc * float(*reinterpret_cast<const __nv_fp8_e4m3*>(vb + e));
        mx = nm;
    }
    if (lane == 0) { wm[warp] = mx; wl[warp] = l; }
#pragma unroll
    for (int e = 0; e < 8; e++) wacc[warp][lane * 8 + e] = acc[e];
    __syncthreads();
    float M = -INFINITY;
    for (int w = 0; w < 8; w++) M = fmaxf(M, wm[w]);
    float* o = out + ((size_t)t * NQ + h) * (HD + 2);
    float a = 0.f, L = 0.f;
    for (int w = 0; w < 8; w++) {
        const float c = wm[w] == -INFINITY ? 0.f : __expf(wm[w] - M);
        a += c * wacc[w][threadIdx.x];
        L += c * wl[w];
    }
    o[threadIdx.x] = a;
    if (threadIdx.x == 0) { o[HD] = M; o[HD + 1] = L; }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(xq.done, 1u) == gridDim.x * gridDim.y - 1) {
            *xq.done = 0;
            *xq.seq = s_s;
            __threadfence();
        }
    }
}
// Prefill attention: block = (q head, 8 query rows), one warp per row walks all its keys (K/V of the block's rows are
// shared through L1); 2 keys per iteration. Same outputs as k_qsa_attn_b (unnormalized sum, max, sum of exp).
__global__ void __launch_bounds__(256) k_qsa_attn_rows(const float* __restrict__ qb, const uint8_t* __restrict__ kc,
                                                       const uint8_t* __restrict__ vc, const float* __restrict__ ks,
                                                       const float* __restrict__ vs, const int* __restrict__ pos0,
                                                       float* __restrict__ out, Plan p, const __grid_constant__ Xchg xq, const int* __restrict__ sel,
                                                       const int* __restrict__ nsel, int lbmax, int m,
                                                       const int* __restrict__ kvb0 = nullptr) { QE_IDLE_PROBE_SITE;
    __shared__ unsigned s_s;
    if (kvb0) { const size_t rb = *kvb0; kc += rb * NKV * HD; vc += rb * NKV * HD; ks += rb * NKV; vs += rb * NKV; }  // slot region
    const int h = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int t = blockIdx.y * 8 + warp;
    const int owner = qown(p, h);
    if (threadIdx.x == 0) {
        const unsigned s = *xq.seq + 1;
        if (owner != p.rank)
            for (unsigned ws_ = 0; (int)(qe_ld_acquire_sys(xq.flags[p.rank] + owner) - s) < 0;) { qe_wsleep(20); QE_WD_POLL(ws_, kWdQsaX, owner, s, qe_ld_acquire_sys(xq.flags[p.rank] + owner)); }
        s_s = s;
    }
    __syncthreads();
    if (t < m) {
        const float* qsrc = owner == p.rank ? qb + ((size_t)t * (NQ + 4) + h) * HD
                                            : xq.recv[p.rank] + (((size_t)(s_s & (XSLOT - 1)) * p.ngpu + owner) * XROWS + t) * qper(p) + (h - qbeg(p, owner)) * HD;
        float q8[8];
#pragma unroll
        for (int e = 0; e < 8; e++) q8[e] = __ldcg(qsrc + lane * 8 + e) * (1.f / 16.f);
        const int kvh = h / (NQ / NKV);
        const int pos = *pos0 + t;
        const int ns = sel ? nsel[t] : -1;
        const int nrows_all = owned_upto(p, pos);
        const int rc = ns < 0 ? nrows_all : owned_upto(p, IDX_R * ((pos + 1) / IDX_R) - 1);
        const int nit = ns < 0 ? nrows_all : ns * IDX_R + (nrows_all - rc);
        float mx = -INFINITY, l = 0.f, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int it = 0; it < nit; it++) {
            const int r = ns < 0 ? it : (it < ns * IDX_R ? sel[(size_t)t * lbmax + it / IDX_R] * IDX_R + it % IDX_R : rc + it - ns * IDX_R);
            const uint2 kw = *reinterpret_cast<const uint2*>(kc + ((size_t)r * NKV + kvh) * HD + lane * 8);
            const uint2 vw = *reinterpret_cast<const uint2*>(vc + ((size_t)r * NKV + kvh) * HD + lane * 8);
            const float ksc = ks[r * NKV + kvh], vsc0 = vs[r * NKV + kvh];
            const uint8_t* kb = reinterpret_cast<const uint8_t*>(&kw);
            float sc = 0.f;
#pragma unroll
            for (int e = 0; e < 8; e++) sc += q8[e] * float(*reinterpret_cast<const __nv_fp8_e4m3*>(kb + e));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sc += __shfl_xor_sync(0xffffffffu, sc, o);
            sc *= ksc;
            const float nm = fmaxf(mx, sc);
            const float c = __expf(mx - nm), e1 = __expf(sc - nm);
            l = l * c + e1;
            const uint8_t* vb = reinterpret_cast<const uint8_t*>(&vw);
            const float vsc = vsc0 * e1;
#pragma unroll
            for (int e = 0; e < 8; e++) acc[e] = acc[e] * c + vsc * float(*reinterpret_cast<const __nv_fp8_e4m3*>(vb + e));
            mx = nm;
        }
        float* o = out + ((size_t)t * NQ + h) * (HD + 2);
#pragma unroll
        for (int e = 0; e < 8; e++) o[lane * 8 + e] = acc[e];
        if (lane == 0) { o[HD] = mx; o[HD + 1] = l; }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(xq.done, 1u) == gridDim.x * gridDim.y - 1) {
            *xq.done = 0;
            *xq.seq = s_s;
            __threadfence();
        }
    }
}
// Prefill attention on tensor cores (no block selection: all owned rows <= pos). Block = (q head, 64 query rows),
// 4 warps x 16 rows; key tiles of 32 owned rows. K stays raw fp8 widened exactly to fp16 (its per-row scale applied to
// the scores), V widened with its per-row scale; fp16 mma, fp32 online softmax. Same outputs as k_qsa_attn_rows.
constexpr int TA_ROWS = 64, TA_KEYS = 32, TA_SROW = HD + 8;
constexpr size_t TA_SMEM = (size_t)(TA_ROWS + 2 * TA_KEYS) * TA_SROW * 2 + TA_KEYS * 4;
__device__ __forceinline__ void ta_ldsm4(uint32_t r[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((unsigned)__cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void ta_ldsm4t(uint32_t r[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((unsigned)__cvta_generic_to_shared(p)));
}
__device__ __forceinline__ uint32_t ta_f8x2(unsigned short v) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)v, __NV_E4M3);
    return (uint32_t)h.x | ((uint32_t)h.y << 16);
}
__global__ void __launch_bounds__(128) k_qsa_attn_tc(const float* __restrict__ qb, const uint8_t* __restrict__ kc,
                                                     const uint8_t* __restrict__ vc, const float* __restrict__ ks,
                                                     const float* __restrict__ vs, const int* __restrict__ pos0,
                                                     float* __restrict__ out, Plan p, const __grid_constant__ Xchg xq, int m,
                                                     const int* __restrict__ kvb0 = nullptr) { QE_IDLE_PROBE_SITE;
    extern __shared__ __align__(16) unsigned char ta_sm[];
    if (kvb0) { const size_t rb = *kvb0; kc += rb * NKV * HD; vc += rb * NKV * HD; ks += rb * NKV; vs += rb * NKV; }  // slot region
    __half* Qs = reinterpret_cast<__half*>(ta_sm);
    __half* Ks = Qs + TA_ROWS * TA_SROW;
    __half* Vs = Ks + TA_KEYS * TA_SROW;
    float* kss = reinterpret_cast<float*>(Vs + TA_KEYS * TA_SROW);
    __shared__ unsigned s_s;
    const int h = blockIdx.x, tb = blockIdx.y * TA_ROWS, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int owner = qown(p, h), kvh = h / (NQ / NKV);
    if (threadIdx.x == 0) {
        const unsigned s = *xq.seq + 1;
        if (owner != p.rank)
            for (unsigned ws_ = 0; (int)(qe_ld_acquire_sys(xq.flags[p.rank] + owner) - s) < 0;) { qe_wsleep(20); QE_WD_POLL(ws_, kWdQsaX, owner, s, qe_ld_acquire_sys(xq.flags[p.rank] + owner)); }
        s_s = s;
    }
    __syncthreads();
    const int pos = *pos0;
    for (int idx = threadIdx.x; idx < TA_ROWS * (HD / 4); idx += blockDim.x) {
        const int r = idx / (HD / 4), c4 = idx % (HD / 4), t = tb + r;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (t < m) {
            const float* qsrc = owner == p.rank ? qb + ((size_t)t * (NQ + 4) + h) * HD
                                                : xq.recv[p.rank] + (((size_t)(s_s & (XSLOT - 1)) * p.ngpu + owner) * XROWS + t) * qper(p) + (h - qbeg(p, owner)) * HD;
            v = __ldcg(reinterpret_cast<const float4*>(qsrc) + c4);
        }
        __half2* d = reinterpret_cast<__half2*>(Qs + r * TA_SROW + c4 * 4);
        d[0] = __floats2half2_rn(v.x * (1.f / 16.f), v.y * (1.f / 16.f));
        d[1] = __floats2half2_rn(v.z * (1.f / 16.f), v.w * (1.f / 16.f));
    }
    const int kend = owned_upto(p, pos + min(tb + TA_ROWS, m) - 1);
    const int r0 = warp * 16 + (lane >> 2), r1 = r0 + 8;
    const int nr0 = tb + r0 < m ? owned_upto(p, pos + tb + r0) : 0;
    const int nr1 = tb + r1 < m ? owned_upto(p, pos + tb + r1) : 0;
    const int wmax = __reduce_max_sync(0xffffffffu, max(nr0, nr1));
    float o[HD / 8][4];
#pragma unroll
    for (int j = 0; j < HD / 8; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    for (int k0 = 0; k0 < kend; k0 += TA_KEYS) {
        __syncthreads();
        for (int c = threadIdx.x; c < TA_KEYS * (HD / 16); c += blockDim.x) {
            const int key = c / (HD / 16), ch = c % (HD / 16), r = k0 + key;
            uint4 kw = make_uint4(0, 0, 0, 0), vw = make_uint4(0, 0, 0, 0);
            float vsc = 0.f;
            if (r < kend) {
                kw = *reinterpret_cast<const uint4*>(kc + ((size_t)r * NKV + kvh) * HD + ch * 16);
                vw = *reinterpret_cast<const uint4*>(vc + ((size_t)r * NKV + kvh) * HD + ch * 16);
                vsc = vs[r * NKV + kvh];
            }
            const unsigned short* kb = reinterpret_cast<const unsigned short*>(&kw);
            const unsigned short* vb = reinterpret_cast<const unsigned short*>(&vw);
            uint32_t kh[8], vh[8];
#pragma unroll
            for (int e = 0; e < 8; e++) {
                kh[e] = ta_f8x2(kb[e]);
                const uint32_t v2 = ta_f8x2(vb[e]);
                const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&v2));
                const __half2 hv = __floats2half2_rn(f.x * vsc, f.y * vsc);
                vh[e] = *reinterpret_cast<const uint32_t*>(&hv);
            }
            uint4* kd = reinterpret_cast<uint4*>(Ks + key * TA_SROW + ch * 16);
            uint4* vd = reinterpret_cast<uint4*>(Vs + key * TA_SROW + ch * 16);
            kd[0] = make_uint4(kh[0], kh[1], kh[2], kh[3]);
            kd[1] = make_uint4(kh[4], kh[5], kh[6], kh[7]);
            vd[0] = make_uint4(vh[0], vh[1], vh[2], vh[3]);
            vd[1] = make_uint4(vh[4], vh[5], vh[6], vh[7]);
        }
        if (threadIdx.x < TA_KEYS) kss[threadIdx.x] = k0 + threadIdx.x < kend ? ks[(k0 + threadIdx.x) * NKV + kvh] : 0.f;
        __syncthreads();
        if (wmax <= k0) continue;  // all rows of this warp end before this tile
        float s[4][4];
#pragma unroll
        for (int j = 0; j < 4; j++) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
        for (int kk = 0; kk < HD / 16; kk++) {
            uint32_t a[4];
            ta_ldsm4(a, Qs + (warp * 16 + (lane & 15)) * TA_SROW + kk * 16 + (lane >> 4) * 8);
#pragma unroll
            for (int np = 0; np < 2; np++) {
                uint32_t b[4];
                ta_ldsm4(b, Ks + (np * 16 + (lane & 7) + ((lane >> 4) << 3)) * TA_SROW + kk * 16 + ((lane >> 3) & 1) * 8);
                mma16(s[2 * np], a, b[0], b[1]);
                mma16(s[2 * np + 1], a, b[2], b[3]);
            }
        }
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const int key = j * 8 + (lane & 3) * 2 + e, kg = k0 + key;
                const float sc = kss[key];
                s[j][e] = kg < nr0 ? s[j][e] * sc : -INFINITY;
                s[j][2 + e] = kg < nr1 ? s[j][2 + e] * sc : -INFINITY;
                mx0 = fmaxf(mx0, s[j][e]);
                mx1 = fmaxf(mx1, s[j][2 + e]);
            }
#pragma unroll
        for (int x = 1; x <= 2; x <<= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, x));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, x));
        }
        const float nm0 = fmaxf(m0, mx0), nm1 = fmaxf(m1, mx1);
        const float c0 = nm0 == -INFINITY ? 1.f : __expf(m0 - nm0), c1 = nm1 == -INFINITY ? 1.f : __expf(m1 - nm1);
        float ls0 = 0.f, ls1 = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                s[j][e] = nm0 == -INFINITY ? 0.f : __expf(s[j][e] - nm0);
                s[j][2 + e] = nm1 == -INFINITY ? 0.f : __expf(s[j][2 + e] - nm1);
                ls0 += s[j][e];
                ls1 += s[j][2 + e];
            }
        l0 = l0 * c0 + ls0;
        l1 = l1 * c1 + ls1;
        m0 = nm0;
        m1 = nm1;
#pragma unroll
        for (int j = 0; j < HD / 8; j++) { o[j][0] *= c0; o[j][1] *= c0; o[j][2] *= c1; o[j][3] *= c1; }
#pragma unroll
        for (int s2 = 0; s2 < 2; s2++) {
            uint32_t a[4];
            a[0] = f2h2(s[2 * s2][0], s[2 * s2][1]);
            a[1] = f2h2(s[2 * s2][2], s[2 * s2][3]);
            a[2] = f2h2(s[2 * s2 + 1][0], s[2 * s2 + 1][1]);
            a[3] = f2h2(s[2 * s2 + 1][2], s[2 * s2 + 1][3]);
#pragma unroll
            for (int dp = 0; dp < HD / 16; dp++) {
                uint32_t b[4];
                ta_ldsm4t(b, Vs + (s2 * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * TA_SROW + dp * 16 + (lane >> 4) * 8);
                mma16(o[2 * dp], a, b[0], b[1]);
                mma16(o[2 * dp + 1], a, b[2], b[3]);
            }
        }
    }
#pragma unroll
    for (int x = 1; x <= 2; x <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, x);
        l1 += __shfl_xor_sync(0xffffffffu, l1, x);
    }
    if (tb + r0 < m) {
        float* ob = out + ((size_t)(tb + r0) * NQ + h) * (HD + 2);
#pragma unroll
        for (int j = 0; j < HD / 8; j++) *reinterpret_cast<float2*>(ob + j * 8 + (lane & 3) * 2) = make_float2(o[j][0], o[j][1]);
        if ((lane & 3) == 0) { ob[HD] = m0; ob[HD + 1] = l0; }
    }
    if (tb + r1 < m) {
        float* ob = out + ((size_t)(tb + r1) * NQ + h) * (HD + 2);
#pragma unroll
        for (int j = 0; j < HD / 8; j++) *reinterpret_cast<float2*>(ob + j * 8 + (lane & 3) * 2) = make_float2(o[j][2], o[j][3]);
        if ((lane & 3) == 0) { ob[HD] = m1; ob[HD + 1] = l1; }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(xq.done, 1u) == gridDim.x * gridDim.y - 1) {
            *xq.done = 0;
            *xq.seq = s_s;
            __threadfence();
        }
    }
}
// v2: block = 4 warps = 2 q heads of one kv head x 2 groups of 16 rows (32 rows), Q fragments in registers, K / V tiles
// of 32 owned rows widened once for both heads; the keys are split into gridDim.z ranges (more blocks for short
// prefill chunks), split z writes its partial to dst.o[z]; k_attn_merge combines the splits (z > 1).
struct AttnDst { float* o[8]; };
// 4 e4m3 bytes -> 4 fp16 values / 256 (exact, subnormals included): the e4m3 bits shifted into an fp16 word are the value
// times 2^-8 (exponent bias 7 vs 15); the 2^8 goes into the scales
__device__ __forceinline__ void f8x4_h(uint32_t w, uint32_t& lo, uint32_t& hi) {
    const uint32_t a = __byte_perm(w, 0, 0x4140), b = __byte_perm(w, 0, 0x4342);
    lo = ((a & 0x007F007Fu) << 7) | ((a & 0x00800080u) << 8);
    hi = ((b & 0x007F007Fu) << 7) | ((b & 0x00800080u) << 8);
}
constexpr int TB_KEYS = 32;
constexpr size_t TB_SMEM = (size_t)2 * TB_KEYS * TA_SROW * 2 + TB_KEYS * 4 + 2 * TB_KEYS * HD + 3 * TB_KEYS * 4;
// K4: 4-bit rows (kv4_mode): 128 nibble bytes + 8 fp16 group scales per (key, kv head) staged, widened to fp16
// (code - 7.5) s with one rounding (n4x8_h; the scales go into the values: key / value scales 1)
template <int RG, bool Q16 = false, bool K4 = false>  // 16-row groups per block (block = 2 heads x RG warps); Q16: peers' q in fp16
__global__ void __launch_bounds__(64 * RG) k_qsa_attn_tc2(const float* __restrict__ qb, const uint8_t* __restrict__ kc,
                                                      const uint8_t* __restrict__ vc, const float* __restrict__ ks,
                                                      const float* __restrict__ vs, const int* __restrict__ pos0,
                                                      const __grid_constant__ AttnDst dst, Plan p, const __grid_constant__ Xchg xq, int m,
                                                      const int* __restrict__ kvb0 = nullptr, KvMap km = KvMap()) { QE_IDLE_PROBE_SITE;
    extern __shared__ __align__(16) unsigned char ta_sm[];
    const size_t rb0 = kvb0 ? (size_t)*kvb0 : 0;
    if (kvb0 && !km.pt) kv_region<K4>(rb0, kc, vc, ks, vs);  // slot region
    __half* Ks = reinterpret_cast<__half*>(ta_sm);
    __half* Vs = Ks + TB_KEYS * TA_SROW;
    float* kss = reinterpret_cast<float*>(Vs + TB_KEYS * TA_SROW);
    __shared__ unsigned s_s;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = blockIdx.x * 2 + warp / RG, tb = blockIdx.y * 16 * RG, rg = warp % RG;
    const int kvh = (blockIdx.x * 2) / (NQ / NKV);
    if (threadIdx.x == 0) {
        const unsigned s = *xq.seq + 1;
        for (int hh = blockIdx.x * 2; hh < blockIdx.x * 2 + 2; hh++) {
            const int ow = qown(p, hh);
            if (ow != p.rank)
                for (unsigned ws_ = 0; (int)(qe_ld_acquire_sys(xq.flags[p.rank] + ow) - s) < 0;) { qe_wsleep(20); QE_WD_POLL(ws_, kWdQsaX, ow, s, qe_ld_acquire_sys(xq.flags[p.rank] + ow)); }
        }
        s_s = s;
    }
    __syncthreads();
    const int owner = qown(p, h);
    const int pos = *pos0;
    const int g = lane >> 2, t4 = lane & 3;
    const int r0 = rg * 16 + g, r1 = r0 + 8;  // rows of this lane within the block
    // Q fragments (fp16, * 1/16) of rows r0 / r1
    uint32_t qa[HD / 16][4];
    {
        auto qrow = [&](int t) -> const float* {
            if (tb + t >= m) return nullptr;
            const int tt = tb + t;
            return owner == p.rank ? qb + ((size_t)tt * (NQ + 4) + h) * HD
                                   : xq.recv[p.rank] + (((size_t)(s_s & (XSLOT - 1)) * p.ngpu + owner) * XROWS + tt) * qper(p) + (h - qbeg(p, owner)) * HD;
        };
        if (Q16 && owner != p.rank) {
            auto qrow16 = [&](int t) -> const __half* {
                if (tb + t >= m) return nullptr;
                return reinterpret_cast<const __half*>(xq.recv[p.rank] + ((size_t)(s_s & (XSLOT - 1)) * p.ngpu + owner) * XROWS * qper(p)) +
                       (size_t)(tb + t) * qper(p) + (h - qbeg(p, owner)) * HD;
            };
            const __half* h0 = qrow16(r0);
            const __half* h1 = qrow16(r1);
#pragma unroll
            for (int kk = 0; kk < HD / 16; kk++) {
                const int c = kk * 16 + 2 * t4;
                qa[kk][0] = h0 ? __ldcg(reinterpret_cast<const unsigned*>(h0 + c)) : 0u;
                qa[kk][1] = h1 ? __ldcg(reinterpret_cast<const unsigned*>(h1 + c)) : 0u;
                qa[kk][2] = h0 ? __ldcg(reinterpret_cast<const unsigned*>(h0 + c + 8)) : 0u;
                qa[kk][3] = h1 ? __ldcg(reinterpret_cast<const unsigned*>(h1 + c + 8)) : 0u;
            }
        } else {
        const float* q0 = qrow(r0);
        const float* q1 = qrow(r1);
#pragma unroll
        for (int kk = 0; kk < HD / 16; kk++) {
            const int c = kk * 16 + 2 * t4;
            float2 a = q0 ? __ldcg(reinterpret_cast<const float2*>(q0 + c)) : make_float2(0.f, 0.f);
            float2 b = q1 ? __ldcg(reinterpret_cast<const float2*>(q1 + c)) : make_float2(0.f, 0.f);
            float2 a8 = q0 ? __ldcg(reinterpret_cast<const float2*>(q0 + c + 8)) : make_float2(0.f, 0.f);
            float2 b8 = q1 ? __ldcg(reinterpret_cast<const float2*>(q1 + c + 8)) : make_float2(0.f, 0.f);
            qa[kk][0] = f2h2(a.x * (1.f / 16.f), a.y * (1.f / 16.f));
            qa[kk][1] = f2h2(b.x * (1.f / 16.f), b.y * (1.f / 16.f));
            qa[kk][2] = f2h2(a8.x * (1.f / 16.f), a8.y * (1.f / 16.f));
            qa[kk][3] = f2h2(b8.x * (1.f / 16.f), b8.y * (1.f / 16.f));
        }
        }
    }
    const int kend = owned_upto(p, pos + min(tb + 16 * RG, m) - 1);
    const int nr0 = tb + r0 < m ? owned_upto(p, pos + tb + r0) : 0;
    const int nr1 = tb + r1 < m ? owned_upto(p, pos + tb + r1) : 0;
    const int wmax = __reduce_max_sync(0xffffffffu, max(nr0, nr1));
    const int ntile = (kend + TB_KEYS - 1) / TB_KEYS, S = gridDim.z, z = blockIdx.z;
    const int tile0 = z * ntile / S, tile1 = (z + 1) * ntile / S;
    float o[HD / 8][4];
#pragma unroll
    for (int j = 0; j < HD / 8; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    // raw fp8 tiles + scales staged by cp.async one tile ahead
    uint8_t* Kr = reinterpret_cast<uint8_t*>(kss + TB_KEYS);
    uint8_t* Vr = Kr + TB_KEYS * HD;
    float* ksr = reinterpret_cast<float*>(Vr + TB_KEYS * HD);
    float* vsr = ksr + TB_KEYS;
    float* vss = vsr + TB_KEYS;  // V scales * 256 of the current tile (applied to P)
    // K4 staging (inside the fp8 raw area): K nibbles [32][128], V nibbles [32][128], K scales [32][8], V scales [32][8]
    uint8_t* Kr4 = Kr;
    uint8_t* Vr4 = Kr + TB_KEYS * (HD / 2);
    unsigned short* Ks4 = reinterpret_cast<unsigned short*>(Vr4 + TB_KEYS * (HD / 2));
    unsigned short* Vs4 = Ks4 + TB_KEYS * 8;
    auto issue = [&](int tile) {
        const int k0 = tile * TB_KEYS;
        if constexpr (K4) {
            for (int c = threadIdx.x; c < TB_KEYS * 8; c += blockDim.x) {
                const int key = c >> 3, ch = c & 7, r = k0 + key;
                const bool ok = r < kend;
                const uint8_t *k8, *v8;
                const float *s0, *s1;
                kv_rowp<true>(km, kc, vc, ks, vs, rb0, ok ? r : 0, kvh, k8, v8, s0, s1);
                const unsigned sk = (unsigned)__cvta_generic_to_shared(Kr4 + key * (HD / 2) + ch * 16);
                const unsigned sv = (unsigned)__cvta_generic_to_shared(Vr4 + key * (HD / 2) + ch * 16);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sk), "l"(k8 + ch * 16), "r"(ok ? 16 : 0));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sv), "l"(v8 + ch * 16), "r"(ok ? 16 : 0));
                if (ch == 0) {
                    const unsigned a = (unsigned)__cvta_generic_to_shared(Ks4 + key * 8);
                    const unsigned b = (unsigned)__cvta_generic_to_shared(Vs4 + key * 8);
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(a), "l"(s0), "r"(ok ? 16 : 0));
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(b), "l"(s1), "r"(ok ? 16 : 0));
                }
            }
            asm volatile("cp.async.commit_group;");
            return;
        }
        for (int c = threadIdx.x; c < TB_KEYS * (HD / 16); c += blockDim.x) {
            const int key = c / (HD / 16), ch = c % (HD / 16), r = k0 + key;
            const bool ok = r < kend;
            const uint8_t *k8, *v8;
            const float *s0, *s1;
            kv_rowp(km, kc, vc, ks, vs, rb0, ok ? r : 0, kvh, k8, v8, s0, s1);
            const unsigned sk = (unsigned)__cvta_generic_to_shared(Kr + key * HD + ch * 16);
            const unsigned sv = (unsigned)__cvta_generic_to_shared(Vr + key * HD + ch * 16);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sk), "l"(k8 + ch * 16), "r"(ok ? 16 : 0));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sv), "l"(v8 + ch * 16), "r"(ok ? 16 : 0));
        }
        if (threadIdx.x < TB_KEYS) {
            const int r = k0 + threadIdx.x;
            const bool ok = r < kend;
            const uint8_t *k8, *v8;
            const float *s0, *s1;
            kv_rowp(km, kc, vc, ks, vs, rb0, ok ? r : 0, kvh, k8, v8, s0, s1);
            const unsigned a = (unsigned)__cvta_generic_to_shared(ksr + threadIdx.x);
            const unsigned b = (unsigned)__cvta_generic_to_shared(vsr + threadIdx.x);
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(a), "l"(s0), "r"(ok ? 4 : 0));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(b), "l"(s1), "r"(ok ? 4 : 0));
        }
        asm volatile("cp.async.commit_group;");
    };
    if (tile0 < tile1) issue(tile0);
    for (int tile = tile0; tile < tile1; tile++) {
        const int k0 = tile * TB_KEYS;
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();  // staging complete; every warp is done with the previous fp16 tile
        if constexpr (K4) {
            for (int c = threadIdx.x; c < TB_KEYS * 8; c += blockDim.x) {  // (key, group of 32 dims)
                const int key = c >> 3, ch = c & 7;
                n4x32_st(*reinterpret_cast<const uint4*>(Kr4 + key * (HD / 2) + ch * 16), Ks4[key * 8 + ch], Ks + key * TA_SROW + ch * 32);
                n4x32_st(*reinterpret_cast<const uint4*>(Vr4 + key * (HD / 2) + ch * 16), Vs4[key * 8 + ch], Vs + key * TA_SROW + ch * 32);
            }
            if (threadIdx.x < TB_KEYS) { kss[threadIdx.x] = 1.f; vss[threadIdx.x] = 1.f; }
        } else {
        for (int c = threadIdx.x; c < TB_KEYS * (HD / 16); c += blockDim.x) {
            const int key = c / (HD / 16), ch = c % (HD / 16);
            const uint4 kw = *reinterpret_cast<const uint4*>(Kr + key * HD + ch * 16);
            const uint4 vw = *reinterpret_cast<const uint4*>(Vr + key * HD + ch * 16);
            uint32_t kh[8], vh[8];
            f8x4_h(kw.x, kh[0], kh[1]); f8x4_h(kw.y, kh[2], kh[3]); f8x4_h(kw.z, kh[4], kh[5]); f8x4_h(kw.w, kh[6], kh[7]);
            f8x4_h(vw.x, vh[0], vh[1]); f8x4_h(vw.y, vh[2], vh[3]); f8x4_h(vw.z, vh[4], vh[5]); f8x4_h(vw.w, vh[6], vh[7]);
            uint4* kd = reinterpret_cast<uint4*>(Ks + key * TA_SROW + ch * 16);
            uint4* vd = reinterpret_cast<uint4*>(Vs + key * TA_SROW + ch * 16);
            kd[0] = make_uint4(kh[0], kh[1], kh[2], kh[3]);
            kd[1] = make_uint4(kh[4], kh[5], kh[6], kh[7]);
            vd[0] = make_uint4(vh[0], vh[1], vh[2], vh[3]);
            vd[1] = make_uint4(vh[4], vh[5], vh[6], vh[7]);
        }
        if (threadIdx.x < TB_KEYS) { kss[threadIdx.x] = ksr[threadIdx.x] * 256.f; vss[threadIdx.x] = vsr[threadIdx.x] * 256.f; }
        }
        __syncthreads();  // fp16 tile ready, staging free
        if (tile + 1 < tile1) issue(tile + 1);
        if (wmax <= k0) continue;
        float s[4][4];
#pragma unroll
        for (int j = 0; j < 4; j++) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
        for (int kk = 0; kk < HD / 16; kk++) {
#pragma unroll
            for (int np = 0; np < 2; np++) {
                uint32_t b[4];
                ta_ldsm4(b, Ks + (np * 16 + (lane & 7) + ((lane >> 4) << 3)) * TA_SROW + kk * 16 + ((lane >> 3) & 1) * 8);
                mma16(s[2 * np], qa[kk], b[0], b[1]);
                mma16(s[2 * np + 1], qa[kk], b[2], b[3]);
            }
        }
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const int key = j * 8 + t4 * 2 + e, kg = k0 + key;
                const float sc = kss[key];
                s[j][e] = kg < nr0 ? s[j][e] * sc : -INFINITY;
                s[j][2 + e] = kg < nr1 ? s[j][2 + e] * sc : -INFINITY;
                mx0 = fmaxf(mx0, s[j][e]);
                mx1 = fmaxf(mx1, s[j][2 + e]);
            }
#pragma unroll
        for (int x = 1; x <= 2; x <<= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, x));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, x));
        }
        const float nm0 = fmaxf(m0, mx0), nm1 = fmaxf(m1, mx1);
        const float c0 = nm0 == -INFINITY ? 1.f : __expf(m0 - nm0), c1 = nm1 == -INFINITY ? 1.f : __expf(m1 - nm1);
        float ls0 = 0.f, ls1 = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                s[j][e] = nm0 == -INFINITY ? 0.f : __expf(s[j][e] - nm0);
                s[j][2 + e] = nm1 == -INFINITY ? 0.f : __expf(s[j][2 + e] - nm1);
                ls0 += s[j][e];
                ls1 += s[j][2 + e];
            }
        l0 = l0 * c0 + ls0;
        l1 = l1 * c1 + ls1;
        m0 = nm0;
        m1 = nm1;
#pragma unroll
        for (int j = 0; j < HD / 8; j++) { o[j][0] *= c0; o[j][1] *= c0; o[j][2] *= c1; o[j][3] *= c1; }
#pragma unroll
        for (int j = 0; j < 4; j++) {  // P * V scale of its key (V is widened unscaled)
            const float va = vss[j * 8 + t4 * 2], vb = vss[j * 8 + t4 * 2 + 1];
            s[j][0] *= va; s[j][1] *= vb; s[j][2] *= va; s[j][3] *= vb;
        }
#pragma unroll
        for (int s2 = 0; s2 < 2; s2++) {
            uint32_t a[4];
            a[0] = f2h2(s[2 * s2][0], s[2 * s2][1]);
            a[1] = f2h2(s[2 * s2][2], s[2 * s2][3]);
            a[2] = f2h2(s[2 * s2 + 1][0], s[2 * s2 + 1][1]);
            a[3] = f2h2(s[2 * s2 + 1][2], s[2 * s2 + 1][3]);
#pragma unroll
            for (int dp = 0; dp < HD / 16; dp++) {
                uint32_t b[4];
                ta_ldsm4t(b, Vs + (s2 * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * TA_SROW + dp * 16 + (lane >> 4) * 8);
                mma16(o[2 * dp], a, b[0], b[1]);
                mma16(o[2 * dp + 1], a, b[2], b[3]);
            }
        }
    }
#pragma unroll
    for (int x = 1; x <= 2; x <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, x);
        l1 += __shfl_xor_sync(0xffffffffu, l1, x);
    }
    float* out = dst.o[z];
    if (tb + r0 < m) {
        float* ob = out + ((size_t)(tb + r0) * NQ + h) * (HD + 2);
#pragma unroll
        for (int j = 0; j < HD / 8; j++) *reinterpret_cast<float2*>(ob + j * 8 + t4 * 2) = make_float2(o[j][0], o[j][1]);
        if (t4 == 0) { ob[HD] = m0; ob[HD + 1] = l0; }
    }
    if (tb + r1 < m) {
        float* ob = out + ((size_t)(tb + r1) * NQ + h) * (HD + 2);
#pragma unroll
        for (int j = 0; j < HD / 8; j++) *reinterpret_cast<float2*>(ob + j * 8 + t4 * 2) = make_float2(o[j][2], o[j][3]);
        if (t4 == 0) { ob[HD] = m1; ob[HD + 1] = l1; }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(xq.done, 1u) == gridDim.x * gridDim.y * gridDim.z - 1) {
            *xq.done = 0;
            *xq.seq = s_s;
            __threadfence();
        }
    }
}
// fused partial send of k_attn_merge (2 ranks, decode): the blocks of the peer's heads also store their merged record's
// tagged words into the peer's slot (the words k_xsend_ll would store)
// [qfn4-xllf3] fused partial send of k_attn_merge (the ranks of xll_ranks_ok): xd[g] = owner g's receive buffer
// (nullptr: this card / no send); heads split evenly, nh = QPC per owner
struct PllSend { float* xd[4] = {}; const unsigned* xseq = nullptr; size_t rank_off = 0, slot_floats = 0; unsigned slot_mask = 0; int nh = 0; };
// merge the key splits 1..S-1 into split 0 (dst.o[0]): grid (NQ, m), HD threads
__global__ void k_attn_merge(const __grid_constant__ AttnDst dst, int S, const PllSend ps = PllSend()) { QE_IDLE_PROBE_SITE;
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const size_t off = ((size_t)t * NQ + h) * (HD + 2);
    float M = -INFINITY;
#pragma unroll
    for (int z = 0; z < 8; z++) if (z < S) M = fmaxf(M, dst.o[z][off + HD]);
    float a = 0.f, L = 0.f;
#pragma unroll
    for (int z = 0; z < 8; z++) {
        if (z >= S) break;
        const float mz = dst.o[z][off + HD];
        if (mz == -INFINITY) continue;
        const float c = __expf(mz - M);
        a += c * dst.o[z][off + d];
        L += c * dst.o[z][off + HD + 1];
    }
    __syncthreads();
    dst.o[0][off + d] = a;
    if (d == 0) { dst.o[0][off + HD] = M; dst.o[0][off + HD + 1] = L; }
    const int pow_ = ps.nh > 0 ? min(h / ps.nh, 3) : 0;  // the head's owner (even split)
    if (ps.xseq && ps.xd[pow_]) {  // [q35-xll] (block-uniform)
        __shared__ float rec[HD + 4];
        rec[d] = a;
        if (d == 0) { rec[HD] = M; rec[HD + 1] = L; rec[HD + 2] = 0.f; rec[HD + 3] = 0.f; }
        __syncthreads();
        if (d < kPllHW) {
            const unsigned sq = *ps.xseq + 1;
            uint4* w = reinterpret_cast<uint4*>(ps.xd[pow_] + (size_t)(sq & ps.slot_mask) * ps.slot_floats + ps.rank_off) +
                       ((size_t)t * ps.nh + (h - pow_ * ps.nh)) * kPllHW + d;
            const uint4 v = make_uint4(__float_as_uint(rec[3 * d]), __float_as_uint(rec[3 * d + 1]),
                                       __float_as_uint(3 * d + 2 < HD + 2 ? rec[3 * d + 2] : 0.f), xll_tag(sq));
            asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(w), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
        }
    }
}
// [q35-qtail] one card: k_attn_merge + k_qsa_comb2 in one kernel (grid (NQ, m), HD threads). The merge's sums as
// k_attn_merge (same order); then the combine of the single (own) partial exactly as k_qsa_comb2 does it (c = exp(0)
// applied, the same division, rotation, gate and the exchange counters' bump): bit-identical outputs
__global__ void k_attn_mcomb1(const __grid_constant__ AttnDst dst, int S, int m, const float* __restrict__ proj, int ld,
                              bf16* __restrict__ out, int ldo, const __grid_constant__ Xchg xc, Plan p, int gate_off, bool rot = false) { QE_IDLE_PROBE_SITE;
    __shared__ float xs[HD];
    const int hl = blockIdx.x, t = blockIdx.y, d = threadIdx.x, h = p.q0 + hl;
    const size_t off = ((size_t)t * NQ + h) * (HD + 2);
    float M = -INFINITY;
#pragma unroll
    for (int z = 0; z < 8; z++) if (z < S) M = fmaxf(M, dst.o[z][off + HD]);
    float a = 0.f, L = 0.f;
#pragma unroll
    for (int z = 0; z < 8; z++) {
        if (z >= S) break;
        const float mz = dst.o[z][off + HD];
        if (mz == -INFINITY) continue;
        const float c = __expf(mz - M);
        a += c * dst.o[z][off + d];
        L += c * dst.o[z][off + HD + 1];
    }
    // k_qsa_comb2 over the one partial (a, M, L)
    float a2 = 0.f, L2 = 0.f;
    if (M != -INFINITY) {
        const float c = __expf(M - M);
        a2 += c * a;
        L2 += c * L;
    }
    float v = a2 / L2;
    if (rot) v = kv4_fwht(v, d, xs) * kv4_sign(d);
    const float gate = proj[(size_t)t * ld + gate_off + hl * HD + d];
    out[(size_t)t * ldo + hl * HD + d] = __float2bfloat16(v * sigm(gate));
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(xc.done, 1u) == gridDim.x * gridDim.y - 1) {
            *xc.done = 0;
            *xc.seq = *xc.seq + 1;
            __threadfence();
        }
    }
}
// Decode / verify attention (m <= 32 rows): block = (kv head, row t, key split z) with 4 warps; the 12 q heads of the
// kv head are the 16-row MMA tile (rows 12..15 zero), so every K / V tile serves all 12 heads. Keys: all owned rows
// <= pos_t (sel == nullptr) or the row's selected blocks + its tail (as k_qsa_attn_b). Each warp walks its own
// 16-key tiles of the block's slice (fp8 -> fp16 in its smem), the 4 warps merge at the end; split z writes its
// partial to dst.o[z] (k_attn_merge combines the splits).
constexpr int QD_KEYS = 16, QD_SROW = HD + 8;
constexpr size_t QD_SMEM = (size_t)4 * 2 * QD_KEYS * QD_SROW * 2 + 4 * 2 * QD_KEYS * 4;
// KV1 (prefill rows, FLASH_QD_KV1): one 16-key buffer per warp, K then V of the same tile in it, and the 4 warps merged
// one after another into one 16-row buffer: half the shared memory (2 blocks per SM instead of 1, the 255 registers
// still fit twice), the same tiles, the same order of every sum (bit-identical)
constexpr size_t QD_SMEM1 = (size_t)4 * QD_KEYS * QD_SROW * 2 + 4 * 2 * QD_KEYS * 4;
// KV1 merge buffer row stride: HD + 8 floats, so the 8 row groups of a warp's fragment start in different banks (stride HD
// put all 8 on one bank: 8-way conflicts in every merge access, [qfn-qsa-merge-pad])
constexpr int QD_MS = HD + 8;
static_assert((size_t)4 * QD_KEYS * QD_SROW * 2 >= (size_t)16 * QD_MS * 4, "KV1: the merge buffer reuses the K / V area");
// GATE (tools/mb/mb_qsa.cu only, timing, wrong outputs): 1 = a warp loads / widens every second of its tiles (the
// per-row conversion work of two rows sharing each tile), 2 = only its first tile (no load / widening cost at all),
// 3 = 2 + no softmax (scale, max, exp, rescale), 4 = 3 + one ldmatrix per phase (MMA issue only), 5 = 2 + P.V in
// fp16-accumulate MMA added to the fp32 o (lossy candidate, [qfn-qsa-sm-gate]), 6 = no tiles (the
// block's fixed cost: flag wait, q fragments, merge, output), 7 = 6 without the merge / output, 8 = 7 without the
// q-flag wait (launch, setup and the completion count only)
// (GATE != 0 compiles only where QE_MB_GATES is defined: tools/mb/mb_qsa.cu; the engine cannot instantiate a gate)
#ifndef QE_MB_GATES
#define QE_MB_GATES 0
#endif
// K4: 4-bit rows (kv4_mode): a lane's half row is 64 nibble bytes + 4 fp16 group scales, widened to fp16
// (code - 7.5) s with one rounding (n4x8_h; the key / value scales are 1)
template <bool KV1 = false, int GATE = 0, bool K4 = false>
__global__ void __launch_bounds__(128) k_qsa_dec(const float* __restrict__ qb, const uint8_t* __restrict__ kc,
                                                 const uint8_t* __restrict__ vc, const float* __restrict__ ks,
                                                 const float* __restrict__ vs, const int* __restrict__ pos0, const __grid_constant__ AttnDst dst,
                                                 Plan p, const __grid_constant__ Xchg xq, const int* __restrict__ sel, const int* __restrict__ nsel,
                                                 int lbmax, const int* __restrict__ rpos = nullptr,
                                                 const int* __restrict__ rbase = nullptr, bool q16 = false,
                                                 KvMap km = KvMap(), const int* __restrict__ psel = nullptr, int mint = 0,
                                                 bool qll = false) { QE_IDLE_PROBE_SITE;
    static_assert(GATE == 0 || QE_MB_GATES, "k_qsa_dec GATE variants are timing-only (tools/mb/mb_qsa.cu)");
    // qll ([q35-xll], 2 ranks, decode): the peer's q rows came as tagged words (k_qxsend16_ll: 6 fp16 + the exchange
    // number s); the block polls its row's words into shared memory instead of waiting on the flag
    __shared__ __align__(16) __half qls[(NQ / NKV) * HD];
    // q16: the peers' q rows arrived as fp16 (k_qxsend16: q / 16, the same values this kernel converts to)
    // mint > 0: the row uses Se = clamp(key tiles / mint, 1, S) of the S key splits (a short key list in 8 splits is
    // mostly per-block overhead: q loads, 16 KB of partials per block, the merge); blocks z >= Se only mark their
    // partial empty (M = -inf, which k_attn_merge skips). Se = S (long lists) gives the same work split as mint = 0.
    extern __shared__ __align__(16) unsigned char qd_sm[];
    __shared__ unsigned s_s;
    __shared__ float wm[4][16], wl[4][16];
    const int kvh = blockIdx.x, t = blockIdx.y, z = blockIdx.z, S0 = gridDim.z;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    constexpr int HPG0 = NQ / NKV;
    // the row's key list (batched rows: the row's own position and KV region)
    const int pos = rpos ? rpos[t] : *pos0 + t;
    const int ns = sel ? nsel[t] : -1;
    const int nrows_all = owned_upto(p, pos);
    const int rc = ns < 0 ? nrows_all : owned_upto(p, IDX_R * ((pos + 1) / IDX_R) - 1);
    const int nit = ns < 0 ? nrows_all : ns * IDX_R + (nrows_all - rc);
    const int ntile = (nit + QD_KEYS - 1) / QD_KEYS;
    // mint < 0 (chunks, [qfn-boot-det] M1): the keys are always cut into the S0 ranges of mint = 0 (chunk c = split c of
    // S0) and each of the Se = clamp(tiles / |mint|) blocks computes chunks [z S0 / Se, (z + 1) S0 / Se), one partial per
    // chunk: every partial (and so the merge) is bit-identical to mint = 0 whatever Se the launch size gave
    const bool chunk = mint < 0;
    const int mi = chunk ? -mint : mint;
    const int S = mi > 0 ? max(1, min(S0, ntile / mi)) : S0;
    if (z >= S) {  // unused split of a short key list: empty partial, then the completion count as every block
        if (threadIdx.x < HPG0 && !chunk) {
            float* out = dst.o[z] + ((size_t)t * NQ + kvh * HPG0 + threadIdx.x) * (HD + 2);
            out[HD] = -INFINITY;
            out[HD + 1] = 0.f;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            const unsigned s = *xq.seq + 1;
            __threadfence();
            if (atomicAdd(xq.done, 1u) == gridDim.x * gridDim.y * gridDim.z - 1) {
                *xq.done = 0;
                *xq.seq = s;
                __threadfence();
            }
        }
        return;
    }
    constexpr int NB = KV1 ? 1 : 2;  // K / V buffers per warp
    __half* Ks = reinterpret_cast<__half*>(qd_sm) + (size_t)warp * NB * QD_KEYS * QD_SROW;
    __half* Vs = KV1 ? Ks : Ks + QD_KEYS * QD_SROW;
    float* kss = reinterpret_cast<float*>(reinterpret_cast<__half*>(qd_sm) + (size_t)4 * NB * QD_KEYS * QD_SROW) + warp * 2 * QD_KEYS;
    float* vss = kss + QD_KEYS;
    constexpr int HPG = NQ / NKV;  // 12 q heads per kv head
    if (qll) {
        // [qfn4-xllq3] per head of this kv group: its owner's tagged words (2 ranks: one owner = kv head kvh; more ranks:
        // a group's HPG heads can span two owners, own heads skipped); qls holds the group's heads in order
        const unsigned s = *xq.seq + 1;
        const int rw = QPC(p) * kQllHW;  // words per row of one owner's slot (as k_qxsend16_ll)
        {  // [qfn4-xll-epoch] the other slot's tag words (rows 0..7, every peer), spread over the launch's blocks
            const int nb = gridDim.x * gridDim.y * gridDim.z, bi = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
            const int per = kXllRows * rw;
            for (int i = bi * blockDim.x + threadIdx.x; i < p.ngpu * per; i += nb * blockDim.x) {
                const int g = i / per;
                if (g == p.rank) continue;
                uint4* o = reinterpret_cast<uint4*>(xq.recv[p.rank] + ((size_t)((s + 1) & (XSLOT - 1)) * p.ngpu + g) * XROWS * qper(p));
                reinterpret_cast<unsigned*>(o + (i - g * per))[3] = 0u;
            }
        }
        __shared__ int s_qo[NQ / NKV][2];  // [review L4] per head of the group: owner, word offset in its row
        if (threadIdx.x < HPG) {
            const int h = kvh * HPG + threadIdx.x, ow = qown(p, h);
            s_qo[threadIdx.x][0] = ow;
            s_qo[threadIdx.x][1] = (h - qbeg(p, ow)) * kQllHW;
        }
        __syncthreads();
        for (int w = threadIdx.x; w < HPG * kQllHW; w += blockDim.x) {
            const int hh = w / kQllHW, wj = w % kQllHW, ow = s_qo[hh][0];
            if (ow == p.rank) continue;
            const uint4* src = reinterpret_cast<const uint4*>(xq.recv[p.rank] + ((size_t)(s & (XSLOT - 1)) * p.ngpu + ow) * XROWS * qper(p)) +
                               (size_t)t * rw + s_qo[hh][1] + wj;
            uint4 v;
            unsigned ws_ = 0;
            do {
                asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src) : "memory");
                QE_WD_POLL(ws_, kWdQsaX, ow, s, v.w);
            } while (v.w != xll_tag(s));
            const unsigned u[3] = {v.x, v.y, v.z};
#pragma unroll
            for (int k = 0; k < 3; k++)
                if (6 * wj + 2 * k < HD) *reinterpret_cast<unsigned*>(&qls[hh * HD + 6 * wj + 2 * k]) = u[k];
        }
        if (threadIdx.x == 0) s_s = s;
    } else
    if (threadIdx.x == 0) {
        const unsigned s = *xq.seq + 1;
#ifdef QE_Q35
        for (int ow = qown(p, kvh * HPG); ow < qown(p, kvh * HPG + HPG - 1); ow++)  // (the last owner: below)
            if (GATE != 8 && ow != p.rank) for (unsigned ws_ = 0; (int)(qe_ld_acquire_sys(xq.flags[p.rank] + ow) - s) < 0;) { qe_wsleep(20); QE_WD_POLL(ws_, kWdQsaX, ow, s, qe_ld_acquire_sys(xq.flags[p.rank] + ow)); }
        const int ow2 = qown(p, kvh * HPG + HPG - 1);
#else
        for (int hh = kvh * HPG; hh < kvh * HPG + HPG; hh += QPC(p)) {
            const int ow = hh / QPC(p);
            if (GATE != 8 && ow != p.rank) for (unsigned ws_ = 0; (int)(qe_ld_acquire_sys(xq.flags[p.rank] + ow) - s) < 0;) { qe_wsleep(20); QE_WD_POLL(ws_, kWdQsaX, ow, s, qe_ld_acquire_sys(xq.flags[p.rank] + ow)); }
        }
        const int ow2 = (kvh * HPG + HPG - 1) / QPC(p);
#endif
        if (GATE != 8 && ow2 != p.rank) for (unsigned ws_ = 0; (int)(qe_ld_acquire_sys(xq.flags[p.rank] + ow2) - s) < 0;) { qe_wsleep(20); QE_WD_POLL(ws_, kWdQsaX, ow2, s, qe_ld_acquire_sys(xq.flags[p.rank] + ow2)); }
        s_s = s;
    }
    __syncthreads();
    // Q fragments of heads kvh * 12 + g (rows g) and + g + 8 (rows g + 8 < 12)
    uint32_t qa[HD / 16][4];
    {
        auto qrow = [&](int h) -> const float* {
            const int owner = qown(p, h);
            return owner == p.rank ? qb + ((size_t)t * (NQ + 4) + h) * HD
                                   : xq.recv[p.rank] + (((size_t)(s_s & (XSLOT - 1)) * p.ngpu + owner) * XROWS + t) * qper(p) + (h - qbeg(p, owner)) * HD;
        };
        auto qrow16 = [&](int h) -> const __half* {  // fp16 rows of a peer (nullptr: own head, fp32)
            const int owner = qown(p, h);
            if (qll) return owner == p.rank ? nullptr : qls + (h - kvh * HPG) * HD;  // (shared memory; [qfn4-xllq3] group order)
            return owner == p.rank || !q16 ? nullptr
                 : reinterpret_cast<const __half*>(xq.recv[p.rank] + ((size_t)(s_s & (XSLOT - 1)) * p.ngpu + owner) * XROWS * qper(p)) +
                       (size_t)t * qper(p) + (h - qbeg(p, owner)) * HD;
        };
        const int h0 = kvh * HPG + g, h1 = kvh * HPG + g + 8;
        const float* q0 = qrow(h0);
        const float* q1 = g + 8 < HPG ? qrow(h1) : nullptr;
        const __half* q0h = qrow16(h0);
        const __half* q1h = g + 8 < HPG ? qrow16(h1) : nullptr;
        auto ld2 = [&](const float* f, const __half* hp, int c) -> uint32_t {
            if (hp) return qll ? *reinterpret_cast<const unsigned*>(hp + c) : __ldcg(reinterpret_cast<const unsigned*>(hp + c));
            if (!f) return 0u;
            const float2 a = __ldcg(reinterpret_cast<const float2*>(f + c));
            return f2h2(a.x * (1.f / 16.f), a.y * (1.f / 16.f));
        };
#pragma unroll
        for (int kk = 0; kk < HD / 16; kk++) {
            const int c = kk * 16 + 2 * t4;
            qa[kk][0] = ld2(q0, q0h, c);
            qa[kk][1] = ld2(q1, q1h, c);
            qa[kk][2] = ld2(q0, q0h, c + 8);
            qa[kk][3] = ld2(q1, q1h, c + 8);
        }
    }
    const size_t rb0 = rbase ? (size_t)rbase[t] : 0;
    if (rbase && !km.pt) kv_region<K4>(rb0, kc, vc, ks, vs);
    auto key_row = [&](int it) { return ns < 0 ? it : (it < ns * IDX_R ? sel[(size_t)t * lbmax + it / IDX_R] * IDX_R + it % IDX_R : rc + it - ns * IDX_R); };
    const int cz0 = chunk ? z * S0 / S : z, cz1 = chunk ? (z + 1) * S0 / S : z + 1;
    for (int cz = cz0; cz < cz1; cz++) {
    if (cz > cz0) __syncthreads();  // the previous chunk's output reads of acc_s (the K / V area) are done
    const int SP = chunk ? S0 : S;
    const int tile0 = cz * ntile / SP, tile1 = GATE >= 6 ? tile0 : (cz + 1) * ntile / SP;  // (GATE 6: no tiles, the fixed cost)
    float o[HD / 8][4];
#pragma unroll
    for (int j = 0; j < HD / 8; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    for (int tile = tile0 + warp; tile < tile1; tile += 4) {
        const int k0 = tile * QD_KEYS;
        const uint4* vrow = nullptr;  // (KV1: this lane's V half-row, loaded after Q.K)
        bool vok = false;
        uint2 vsc4 = make_uint2(0u, 0u);  // (K4, KV1: the V half-row's 4 group scales)
        const int wti = (tile - tile0 - warp) >> 2;  // (GATE: this warp's tile count)
        const bool gld = GATE == 0 || (GATE == 1 ? (wti & 1) == 0 : wti == 0);
        // 16 keys x 256 fp8 for K and V: lane owns key (lane >> 1), half (lane & 1) of the row = 128 bytes = 8 uint4
        if (gld) {
            const int key = lane >> 1, hf = lane & 1, it = k0 + key;
            const bool ok = it < nit;
            const int r = ok ? key_row(it) : 0;
            const uint8_t *kr8, *vr8;
            const float *ksr, *vsr;
            if (psel) {  // KV streaming, blocks resolved by the residency pass: entry it / 4 (selection, then the tail)
                constexpr size_t HB = K4 ? HD / 2 : HD, SF = K4 ? 4 : 1;
                const int bl = ok ? psel[(size_t)(sel ? t : 0) * lbmax + (it >> 2)] : 0;
                const size_t row = bl >= 0 ? (size_t)bl * 4 + (it & 3) : (size_t)(-bl - 1) * 4 + (it & 3);
                const uint8_t* kb_ = bl >= 0 ? kc : km.hk;
                const uint8_t* vb_ = bl >= 0 ? vc : km.hv;
                kr8 = kb_ + (row * NKV + kvh) * HB;
                vr8 = vb_ + (row * NKV + kvh) * HB;
                ksr = (bl >= 0 ? ks : km.hks) + (row * NKV + kvh) * SF;
                vsr = (bl >= 0 ? vs : km.hvs) + (row * NKV + kvh) * SF;
            } else
            kv_rowp<K4>(km, kc, vc, ks, vs, rb0, r, kvh, kr8, vr8, ksr, vsr);
            if constexpr (K4) {  // half row hf: dims 128 hf .. + 127 = groups 4 hf .. 4 hf + 3 (16 nibble bytes each)
                const uint4* kp = reinterpret_cast<const uint4*>(kr8 + hf * 64);
                const uint4* vp = reinterpret_cast<const uint4*>(vr8 + hf * 64);
                const uint2 ksc = ok ? __ldg(reinterpret_cast<const uint2*>(ksr) + hf) : make_uint2(0u, 0u);
                vsc4 = ok ? __ldg(reinterpret_cast<const uint2*>(vsr) + hf) : make_uint2(0u, 0u);
                vrow = vp;
                vok = ok;
                if (KV1 && ok) asm volatile("prefetch.global.L2 [%0];" ::"l"(vp));
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    const unsigned short sk = (unsigned short)(((c & 2) ? ksc.y : ksc.x) >> (16 * (c & 1)));
                    n4x32_st(ok ? __ldg(kp + c) : make_uint4(0, 0, 0, 0), sk, Ks + key * QD_SROW + hf * 128 + c * 32);
                    if (!KV1) {
                        const unsigned short sv = (unsigned short)(((c & 2) ? vsc4.y : vsc4.x) >> (16 * (c & 1)));
                        n4x32_st(ok ? __ldg(vp + c) : make_uint4(0, 0, 0, 0), sv, Vs + key * QD_SROW + hf * 128 + c * 32);
                    }
                }
                if (hf == 0) {
                    kss[key] = ok ? 1.f : 0.f;
                    vss[key] = ok ? 1.f : 0.f;
                }
            } else {
            const uint4* kp = reinterpret_cast<const uint4*>(kr8 + hf * 128);
            const uint4* vp = reinterpret_cast<const uint4*>(vr8 + hf * 128);
            vrow = vp;
            vok = ok;
            if (KV1 && ok) asm volatile("prefetch.global.L2 [%0];" ::"l"(vp));  // V half-row (one 128 B line) during Q.K (review L2)
#pragma unroll
            for (int c = 0; c < 8; c++) {
                if (KV1) {  // K only now; V into the same buffer after Q.K
                    const uint4 kw = ok ? __ldg(kp + c) : make_uint4(0, 0, 0, 0);
                    uint32_t kh[8];
                    f8x4_h(kw.x, kh[0], kh[1]); f8x4_h(kw.y, kh[2], kh[3]); f8x4_h(kw.z, kh[4], kh[5]); f8x4_h(kw.w, kh[6], kh[7]);
                    uint4* kd = reinterpret_cast<uint4*>(Ks + key * QD_SROW + hf * 128 + c * 16);
                    kd[0] = make_uint4(kh[0], kh[1], kh[2], kh[3]); kd[1] = make_uint4(kh[4], kh[5], kh[6], kh[7]);
                    continue;
                }
                const uint4 kw = ok ? __ldg(kp + c) : make_uint4(0, 0, 0, 0), vw = ok ? __ldg(vp + c) : make_uint4(0, 0, 0, 0);
                uint32_t kh[8], vh[8];
                f8x4_h(kw.x, kh[0], kh[1]); f8x4_h(kw.y, kh[2], kh[3]); f8x4_h(kw.z, kh[4], kh[5]); f8x4_h(kw.w, kh[6], kh[7]);
                f8x4_h(vw.x, vh[0], vh[1]); f8x4_h(vw.y, vh[2], vh[3]); f8x4_h(vw.z, vh[4], vh[5]); f8x4_h(vw.w, vh[6], vh[7]);
                uint4* kd = reinterpret_cast<uint4*>(Ks + key * QD_SROW + hf * 128 + c * 16);
                uint4* vd = reinterpret_cast<uint4*>(Vs + key * QD_SROW + hf * 128 + c * 16);
                kd[0] = make_uint4(kh[0], kh[1], kh[2], kh[3]); kd[1] = make_uint4(kh[4], kh[5], kh[6], kh[7]);
                vd[0] = make_uint4(vh[0], vh[1], vh[2], vh[3]); vd[1] = make_uint4(vh[4], vh[5], vh[6], vh[7]);
            }
            if (hf == 0) {
                kss[key] = ok ? *ksr * 256.f : 0.f;
                vss[key] = ok ? *vsr * 256.f : 0.f;
            }
            }  // (fp8)
        }
        __syncwarp();
        float sc[2][4];
#pragma unroll
        for (int j = 0; j < 2; j++) sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
        uint32_t bq[4];
#pragma unroll
        for (int kk = 0; kk < HD / 16; kk++) {
            uint32_t* b = bq;
            if (GATE != 4 || kk == 0) ta_ldsm4(b, Ks + ((lane & 7) + ((lane >> 4) << 3)) * QD_SROW + kk * 16 + ((lane >> 3) & 1) * 8);
            mma16(sc[0], qa[kk], b[0], b[1]);
            mma16(sc[1], qa[kk], b[2], b[3]);
        }
        float c0 = 1.f, c1 = 1.f;
        if constexpr (GATE < 3 || GATE == 5) {
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int j = 0; j < 2; j++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const int key = j * 8 + t4 * 2 + e;
                const bool ok = k0 + key < nit;
                const float kf = kss[key];
                sc[j][e] = ok ? sc[j][e] * kf : -INFINITY;
                sc[j][2 + e] = ok ? sc[j][2 + e] * kf : -INFINITY;
                mx0 = fmaxf(mx0, sc[j][e]);
                mx1 = fmaxf(mx1, sc[j][2 + e]);
            }
#pragma unroll
        for (int x = 1; x <= 2; x <<= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, x));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, x));
        }
        const float nm0 = fmaxf(m0, mx0), nm1 = fmaxf(m1, mx1);
        c0 = nm0 == -INFINITY ? 1.f : __expf(m0 - nm0);
        c1 = nm1 == -INFINITY ? 1.f : __expf(m1 - nm1);
        float ls0 = 0.f, ls1 = 0.f;
#pragma unroll
        for (int j = 0; j < 2; j++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                sc[j][e] = nm0 == -INFINITY ? 0.f : __expf(sc[j][e] - nm0);
                sc[j][2 + e] = nm1 == -INFINITY ? 0.f : __expf(sc[j][2 + e] - nm1);
                ls0 += sc[j][e];
                ls1 += sc[j][2 + e];
            }
        l0 = l0 * c0 + ls0;
        l1 = l1 * c1 + ls1;
        m0 = nm0;
        m1 = nm1;
#pragma unroll
        for (int j = 0; j < HD / 8; j++) { o[j][0] *= c0; o[j][1] *= c0; o[j][2] *= c1; o[j][3] *= c1; }
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const float va = vss[j * 8 + t4 * 2], vb = vss[j * 8 + t4 * 2 + 1];
            sc[j][0] *= va; sc[j][1] *= vb; sc[j][2] *= va; sc[j][3] *= vb;
        }
        }  // (GATE 3 / 4: no softmax)
        if (KV1 && gld && K4) {  // (4-bit) V of the tile into the K buffer
            __syncwarp();
            const int key = lane >> 1, hf = lane & 1;
#pragma unroll
            for (int c = 0; c < 4; c++) {
                const unsigned short sv = (unsigned short)(((c & 2) ? vsc4.y : vsc4.x) >> (16 * (c & 1)));
                n4x32_st(vok ? __ldg(vrow + c) : make_uint4(0, 0, 0, 0), sv, Vs + key * QD_SROW + hf * 128 + c * 32);
            }
            __syncwarp();
        } else if (KV1 && gld) {  // V of the tile into the K buffer (every lane's Q.K fragments were read: ldmatrix before mma)
            __syncwarp();
            const int key = lane >> 1, hf = lane & 1;
#pragma unroll
            for (int c = 0; c < 8; c++) {
                const uint4 vw = vok ? __ldg(vrow + c) : make_uint4(0, 0, 0, 0);
                uint32_t vh[8];
                f8x4_h(vw.x, vh[0], vh[1]); f8x4_h(vw.y, vh[2], vh[3]); f8x4_h(vw.z, vh[4], vh[5]); f8x4_h(vw.w, vh[6], vh[7]);
                uint4* vd = reinterpret_cast<uint4*>(Vs + key * QD_SROW + hf * 128 + c * 16);
                vd[0] = make_uint4(vh[0], vh[1], vh[2], vh[3]); vd[1] = make_uint4(vh[4], vh[5], vh[6], vh[7]);
            }
            __syncwarp();
        }
        uint32_t a[4];
        a[0] = f2h2(sc[0][0], sc[0][1]);
        a[1] = f2h2(sc[0][2], sc[0][3]);
        a[2] = f2h2(sc[1][0], sc[1][1]);
        a[3] = f2h2(sc[1][2], sc[1][3]);
        uint32_t bv[4];
#pragma unroll
        for (int dp = 0; dp < HD / 16; dp++) {
            uint32_t* b = bv;
            if (GATE != 4 || dp == 0) ta_ldsm4t(b, Vs + ((lane & 7) + ((lane >> 3) & 1) * 8) * QD_SROW + dp * 16 + (lane >> 4) * 8);
            if constexpr (GATE == 5) {  // (spill-free form: the o *= c rescale above stays, only the MMA is swapped)
                uint32_t h0[2] = {0u, 0u}, h1[2] = {0u, 0u};
                xh_mma(h0, a, b[0], b[1]);
                xh_mma(h1, a, b[2], b[3]);
                const float2 e0 = __half22float2(*reinterpret_cast<const __half2*>(&h0[0]));
                const float2 e1 = __half22float2(*reinterpret_cast<const __half2*>(&h0[1]));
                const float2 e2 = __half22float2(*reinterpret_cast<const __half2*>(&h1[0]));
                const float2 e3 = __half22float2(*reinterpret_cast<const __half2*>(&h1[1]));
                o[2 * dp][0] += e0.x; o[2 * dp][1] += e0.y; o[2 * dp][2] += e1.x; o[2 * dp][3] += e1.y;
                o[2 * dp + 1][0] += e2.x; o[2 * dp + 1][1] += e2.y; o[2 * dp + 1][2] += e3.x; o[2 * dp + 1][3] += e3.y;
            } else {
                mma16(o[2 * dp], a, b[0], b[1]);
                mma16(o[2 * dp + 1], a, b[2], b[3]);
            }
        }
        __syncwarp();
    }
#pragma unroll
    for (int x = 1; x <= 2; x <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, x);
        l1 += __shfl_xor_sync(0xffffffffu, l1, x);
    }
    if constexpr (GATE < 7) {
    // merge the 4 warps: rows g (head g) and g + 8 (head g + 8 < 12)
    if (t4 == 0) { wm[warp][g] = m0; wm[warp][g + 8] = m1; wl[warp][g] = l0; wl[warp][g + 8] = l1; }
    __syncthreads();
    float M0 = -INFINITY, M1 = -INFINITY;
#pragma unroll
    for (int w = 0; w < 4; w++) { M0 = fmaxf(M0, wm[w][g]); M1 = fmaxf(M1, wm[w][g + 8]); }
    const float f0 = m0 == -INFINITY ? 0.f : __expf(m0 - M0), f1 = m1 == -INFINITY ? 0.f : __expf(m1 - M1);
    float L0 = 0.f, L1 = 0.f;
#pragma unroll
    for (int w = 0; w < 4; w++) {
        L0 += wm[w][g] == -INFINITY ? 0.f : __expf(wm[w][g] - M0) * wl[w][g];
        L1 += wm[w][g + 8] == -INFINITY ? 0.f : __expf(wm[w][g + 8] - M1) * wl[w][g + 8];
    }
    // sum the warps' scaled accumulators through shared memory (reuses the K / V area: [4 warps][16 rows][HD])
    __syncthreads();
    float* acc_s = reinterpret_cast<float*>(qd_sm);
    if (KV1) {  // one 16-row buffer: warp 0 writes, warps 1..3 add in turn (((a0 + a1) + a2) + a3, as the 4-buffer sum)
        for (int w = 0; w < 4; w++) {
            if (warp == w) {
#pragma unroll
                for (int j = 0; j < HD / 8; j++) {
                    const int c = j * 8 + t4 * 2;
                    float2* r0 = reinterpret_cast<float2*>(acc_s + (size_t)g * QD_MS + c);
                    float2* r1 = reinterpret_cast<float2*>(acc_s + (size_t)(g + 8) * QD_MS + c);
                    // (explicit rounding: the 4-buffer path rounds o * f on its store, then adds; no FMA contraction here)
                    float2 a0 = make_float2(__fmul_rn(o[j][0], f0), __fmul_rn(o[j][1], f0));
                    float2 a1 = make_float2(__fmul_rn(o[j][2], f1), __fmul_rn(o[j][3], f1));
                    if (w != 0) {
                        const float2 p0 = *r0, p1 = *r1;
                        a0 = make_float2(__fadd_rn(p0.x, a0.x), __fadd_rn(p0.y, a0.y));
                        a1 = make_float2(__fadd_rn(p1.x, a1.x), __fadd_rn(p1.y, a1.y));
                    }
                    *r0 = a0;
                    *r1 = a1;
                }
            }
            __syncthreads();
        }
    } else {
#pragma unroll
    for (int j = 0; j < HD / 8; j++) {
        const int c = j * 8 + t4 * 2;
        acc_s[((size_t)warp * 16 + g) * HD + c] = o[j][0] * f0;
        acc_s[((size_t)warp * 16 + g) * HD + c + 1] = o[j][1] * f0;
        acc_s[((size_t)warp * 16 + g + 8) * HD + c] = o[j][2] * f1;
        acc_s[((size_t)warp * 16 + g + 8) * HD + c + 1] = o[j][3] * f1;
    }
    __syncthreads();
    }
    float* out = dst.o[cz];
    for (int idx = threadIdx.x; idx < HPG * HD; idx += 128) {
        const int row = idx / HD, d = idx % HD;
        const float v = KV1 ? acc_s[(size_t)row * QD_MS + d]
                            : acc_s[(size_t)row * HD + d] + acc_s[((size_t)16 + row) * HD + d] + acc_s[((size_t)32 + row) * HD + d] +
                                  acc_s[((size_t)48 + row) * HD + d];
        out[((size_t)t * NQ + kvh * HPG + row) * (HD + 2) + d] = v;
    }
    if (threadIdx.x < HPG) {
        const int row = threadIdx.x;
        float M = -INFINITY, L = 0.f;
        for (int w = 0; w < 4; w++) M = fmaxf(M, wm[w][row]);
        for (int w = 0; w < 4; w++) if (wm[w][row] != -INFINITY) L += __expf(wm[w][row] - M) * wl[w][row];
        out[((size_t)t * NQ + kvh * HPG + row) * (HD + 2) + HD] = M;
        out[((size_t)t * NQ + kvh * HPG + row) * (HD + 2) + HD + 1] = L;
    }
    (void)L0; (void)L1;
    }  // (GATE 7 / 8: no merge / output)
    }  // chunks
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(xq.done, 1u) == gridDim.x * gridDim.y * gridDim.z - 1) {
            *xq.done = 0;
            *xq.seq = s_s;
            __threadfence();
        }
    }
}
#ifdef QE_Q35  // [q4pf-rowt] / [q4pf-rowp] assume 8 q heads per kv head (QFN: 12); review H1
// [q4pf2c-rowtp] TP ranks: the q rows of kv head kvh's 8 heads may belong to a peer (the q exchange, as k_qsa_dec):
// thread 0 waits for every owner's flag of exchange s; rp_qrow / rp_qrow16 address a head's row (own: qb fp32; peer: the
// receive slot, fp32 or fp16 = q / 16 as k_qxsend16 sent it). One rank: own rows only (the flag loop is empty).
__device__ __forceinline__ void rp_qwait(const Plan& p, const Xchg& xq, int kvh, unsigned s) {
    constexpr int HPG = NQ / NKV;
    for (int h = kvh * HPG; h < kvh * HPG + HPG; h++) {
        const int ow = qown(p, h);
        if (ow == p.rank || (h > kvh * HPG && qown(p, h - 1) == ow)) continue;
        for (unsigned ws_ = 0; (int)(qe_ld_acquire_sys(xq.flags[p.rank] + ow) - s) < 0;) { __nanosleep(20); QE_WD_POLL(ws_, kWdQsaX, ow, s, qe_ld_acquire_sys(xq.flags[p.rank] + ow)); }
    }
}
// Q^T fragments of row t, head kvh * 8 + g (dims kk * 16 + 2 t4 (+1) and + 8): bit-identical to the own-row load for
// fp32 rows; peer fp16 rows hold the same q / 16 values k_qsa_dec reads
__device__ __forceinline__ void rp_qfrag(uint32_t (*qf)[2], const float* qb, const Plan& p, const Xchg& xq, bool q16, unsigned s,
                                         int t, int h, int t4) {
    const int owner = qown(p, h);
    if (owner != p.rank && q16) {
        const __half* hp = reinterpret_cast<const __half*>(xq.recv[p.rank] + ((size_t)(s & (XSLOT - 1)) * p.ngpu + owner) * XROWS * qper(p)) +
                           (size_t)t * qper(p) + (h - qbeg(p, owner)) * HD;
#pragma unroll
        for (int kk = 0; kk < HD / 16; kk++) {
            const int c = kk * 16 + 2 * t4;
            qf[kk][0] = __ldcg(reinterpret_cast<const unsigned*>(hp + c));
            qf[kk][1] = __ldcg(reinterpret_cast<const unsigned*>(hp + c + 8));
        }
        return;
    }
    const float* q0 = owner == p.rank ? qb + ((size_t)t * (NQ + 4) + h) * HD
                                      : xq.recv[p.rank] + (((size_t)(s & (XSLOT - 1)) * p.ngpu + owner) * XROWS + t) * qper(p) + (h - qbeg(p, owner)) * HD;
#pragma unroll
    for (int kk = 0; kk < HD / 16; kk++) {
        const int c = kk * 16 + 2 * t4;
        const float2 a = __ldcg(reinterpret_cast<const float2*>(q0 + c));
        const float2 b = __ldcg(reinterpret_cast<const float2*>(q0 + c + 8));
        qf[kk][0] = f2h2(a.x * (1.f / 16.f), a.y * (1.f / 16.f));
        qf[kk][1] = f2h2(b.x * (1.f / 16.f), b.y * (1.f / 16.f));
    }
}
// [q4pf-rowt] prefill rows from position kPfselMax, one rank, FP8 K / V: k_qsa_dec<true> (KV1) with the MMAs transposed.
// With 8 q heads per kv head (Qwen4-35B) the q rows filled half of each 16-row tile; here S^T = K Q^T (keys as M, the
// 8 heads as N of m16n8k16) and O^T = V^T P^T (dims as M), so every tile is full: half the MMAs, o in 64 registers
// instead of 128. The keys, the per-element softmax (max / exp / scales), the per-thread row-sum order (0 + s_2t +
// s_2t+1 + s_8+2t + s_9+2t per tile, lanes summed (01)(23) at the end), the 4-warp merge and the output are those of
// k_qsa_dec<true>; the MMAs see the same products in the same k order. grid (NKV, m), 128 threads, QD_SMEM1.
// Only HPG == 8 (static_assert), S = 1, own q rows (fp32), no 4-bit K / V, no streaming psel.
template <int GATE = 0, bool F16 = false>  // (GATE: timing-only variants for tools/mb/mb_rowt.cu: 1 = only each warp's first tile loaded / widened, 2 = no MMAs, 3 = K / V bytes loaded but not widened / stored;
// F16: [q4pf-kv16] kc / vc are fp16 copies of the widened K / V ([row][NKV][HD] halves = the fp8 values / 256), loaded by cp.async)
__global__ void __launch_bounds__(128) k_qsa_rowt(const float* __restrict__ qb, const uint8_t* __restrict__ kc,
                                                  const uint8_t* __restrict__ vc, const float* __restrict__ ks,
                                                  const float* __restrict__ vs, const int* __restrict__ pos0, const __grid_constant__ AttnDst dst,
                                                  Plan p, const __grid_constant__ Xchg xq, const int* __restrict__ sel, const int* __restrict__ nsel,
                                                  int lbmax, const int* __restrict__ rbase, KvMap km, bool q16 = false) { QE_IDLE_PROBE_SITE;
    constexpr int HPG = NQ / NKV;
    static_assert(HPG == 8, "k_qsa_rowt: 8 q heads per kv head (the N of m16n8k16)");
    extern __shared__ __align__(16) unsigned char qd_sm[];
    __shared__ unsigned s_s;
    __shared__ float wm[4][16], wl[4][16];
    __shared__ __align__(16) __half ps[4][16][8 + 2];  // per warp P^T staging [key][head]
    const int kvh = blockIdx.x, t = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const int pos = *pos0 + t;
    const int ns = sel ? nsel[t] : -1;
    const int nrows_all = owned_upto(p, pos);
    const int rc = ns < 0 ? nrows_all : owned_upto(p, IDX_R * ((pos + 1) / IDX_R) - 1);
    const int nit = ns < 0 ? nrows_all : ns * IDX_R + (nrows_all - rc);
    const int ntile = (nit + QD_KEYS - 1) / QD_KEYS;
    __half* Ks = reinterpret_cast<__half*>(qd_sm) + (size_t)warp * QD_KEYS * QD_SROW;
    __half* Vs = Ks;
    float* kss = reinterpret_cast<float*>(reinterpret_cast<__half*>(qd_sm) + (size_t)4 * QD_KEYS * QD_SROW) + warp * 2 * QD_KEYS;
    float* vss = kss + QD_KEYS;
    if (threadIdx.x == 0) {
        s_s = *xq.seq + 1;
        if (p.ngpu > 1) rp_qwait(p, xq, kvh, s_s);
    }
    __syncthreads();
    // Q^T fragments (B of S^T = K Q^T): head kvh * 8 + g, dims kk * 16 + 2 t4 (+ 1) and + 8 (q / 16 in fp16, as k_qsa_dec)
    uint32_t qf[HD / 16][2];
    rp_qfrag(qf, qb, p, xq, q16, s_s, t, kvh * HPG + g, t4);
    const size_t rb0 = rbase ? (size_t)rbase[t] : 0;
    if (rbase && !km.pt) kv_region<false>(rb0, kc, vc, ks, vs);
    auto key_row = [&](int it) { return ns < 0 ? it : (it < ns * IDX_R ? sel[(size_t)t * lbmax + it / IDX_R] * IDX_R + it % IDX_R : rc + it - ns * IDX_R); };
    // o^T[dp]: dims dp * 16 + g (c0 / c1) and + 8 (c2 / c3), heads 2 t4 (c0 / c2) and 2 t4 + 1 (c1 / c3)
    float o[HD / 16][4];
#pragma unroll
    for (int j = 0; j < HD / 16; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float ma = -INFINITY, mb = -INFINITY, la = 0.f, lb = 0.f;  // heads 2 t4 (a), 2 t4 + 1 (b)
    for (int tile = warp; tile < ntile; tile += 4) {
        const int k0 = tile * QD_KEYS;
        const uint4* vrow = nullptr;
        bool vok = false;
        const bool gld = GATE != 1 || tile == warp;
        if (gld) {
            const int key = lane >> 1, hf = lane & 1, it = k0 + key;
            const bool ok = it < nit;
            const int r = ok ? key_row(it) : 0;
            const uint8_t *kr8, *vr8;
            const float *ksr, *vsr;
            kv_rowp<false>(km, kc, vc, ks, vs, rb0, r, kvh, kr8, vr8, ksr, vsr);
            const uint4* kp = reinterpret_cast<const uint4*>(kr8 + hf * 128);
            const uint4* vp = reinterpret_cast<const uint4*>(vr8 + hf * 128);
            vrow = vp;
            vok = ok;
            if (ok) asm volatile("prefetch.global.L2 [%0];" ::"l"(vp));
if constexpr (F16) {
                const __half* k16 = reinterpret_cast<const __half*>(kc) + ((size_t)r * NKV + kvh) * HD + hf * 128;
                vrow = reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(vc) + ((size_t)r * NKV + kvh) * HD + hf * 128);
#pragma unroll
                for (int c = 0; c < 16; c++) {
                    const unsigned sa = (unsigned)__cvta_generic_to_shared(Ks + key * QD_SROW + hf * 128 + c * 8);
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sa), "l"(k16 + c * 8), "r"(ok ? 16 : 0));
                }
                asm volatile("cp.async.commit_group;");
                asm volatile("cp.async.wait_group 0;");
            } else if constexpr (GATE == 3) {  // timing: the K bytes loaded, no widening / shared stores
                uint32_t x = 0;
#pragma unroll
                for (int c = 0; c < 8; c++) { const uint4 kw = ok ? __ldg(kp + c) : make_uint4(0, 0, 0, 0); x ^= kw.x ^ kw.y ^ kw.z ^ kw.w; }
                if (x == 0x12345678u) Ks[key] = __float2half(1.f);
            } else
#pragma unroll
            for (int c = 0; c < 8; c++) {
                const uint4 kw = ok ? __ldg(kp + c) : make_uint4(0, 0, 0, 0);
                uint32_t kh[8];
                f8x4_h(kw.x, kh[0], kh[1]); f8x4_h(kw.y, kh[2], kh[3]); f8x4_h(kw.z, kh[4], kh[5]); f8x4_h(kw.w, kh[6], kh[7]);
                uint4* kd = reinterpret_cast<uint4*>(Ks + key * QD_SROW + hf * 128 + c * 16);
                kd[0] = make_uint4(kh[0], kh[1], kh[2], kh[3]); kd[1] = make_uint4(kh[4], kh[5], kh[6], kh[7]);
            }
            if (hf == 0) {
                kss[key] = ok ? *ksr * 256.f : 0.f;
                vss[key] = ok ? *vsr * 256.f : 0.f;
            }
        }
        __syncwarp();
        float sc[4] = {0.f, 0.f, 0.f, 0.f};  // keys g (0, 1) / g + 8 (2, 3), heads 2 t4 (0, 2) / 2 t4 + 1 (1, 3)
#pragma unroll
        for (int kk = 0; kk < HD / 16; kk++) {
            uint32_t a[4];
            ta_ldsm4(a, Ks + ((lane & 7) + ((lane >> 3) & 1) * 8) * QD_SROW + kk * 16 + (lane >> 4) * 8);
            if (GATE != 2) mma16(sc, a, qf[kk][0], qf[kk][1]);
        }
        const bool okg = k0 + g < nit, okg8 = k0 + g + 8 < nit;
        {
            const float kg = kss[g], kg8 = kss[g + 8];
            sc[0] = okg ? sc[0] * kg : -INFINITY;
            sc[1] = okg ? sc[1] * kg : -INFINITY;
            sc[2] = okg8 ? sc[2] * kg8 : -INFINITY;
            sc[3] = okg8 ? sc[3] * kg8 : -INFINITY;
        }
        float mxa = fmaxf(sc[0], sc[2]), mxb = fmaxf(sc[1], sc[3]);
#pragma unroll
        for (int x = 4; x <= 16; x <<= 1) {
            mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, x));
            mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, x));
        }
        const float nma = fmaxf(ma, mxa), nmb = fmaxf(mb, mxb);
        const float ca = nma == -INFINITY ? 1.f : __expf(ma - nma);
        const float cb = nmb == -INFINITY ? 1.f : __expf(mb - nmb);
        sc[0] = nma == -INFINITY ? 0.f : __expf(sc[0] - nma);
        sc[1] = nmb == -INFINITY ? 0.f : __expf(sc[1] - nmb);
        sc[2] = nma == -INFINITY ? 0.f : __expf(sc[2] - nma);
        sc[3] = nmb == -INFINITY ? 0.f : __expf(sc[3] - nmb);
        // the tile's row sums in k_qsa_dec's order: the even-g lane (g = 2 u) sums keys 2u, 2u + 1, 8 + 2u, 9 + 2u
        {
            const float n0 = __shfl_down_sync(0xffffffffu, sc[0], 4), n1 = __shfl_down_sync(0xffffffffu, sc[1], 4);
            const float n2 = __shfl_down_sync(0xffffffffu, sc[2], 4), n3 = __shfl_down_sync(0xffffffffu, sc[3], 4);
            float lsa = 0.f, lsb = 0.f;
            lsa += sc[0]; lsa += n0; lsa += sc[2]; lsa += n2;
            lsb += sc[1]; lsb += n1; lsb += sc[3]; lsb += n3;
            la = la * ca + lsa;
            lb = lb * cb + lsb;
        }
        ma = nma;
        mb = nmb;
#pragma unroll
        for (int j = 0; j < HD / 16; j++) { o[j][0] *= ca; o[j][1] *= cb; o[j][2] *= ca; o[j][3] *= cb; }
        {
            const float vg = vss[g], vg8 = vss[g + 8];
            ps[warp][g][2 * t4] = __float2half_rn(sc[0] * vg);
            ps[warp][g][2 * t4 + 1] = __float2half_rn(sc[1] * vg);
            ps[warp][g + 8][2 * t4] = __float2half_rn(sc[2] * vg8);
            ps[warp][g + 8][2 * t4 + 1] = __float2half_rn(sc[3] * vg8);
        }
        __syncwarp();  // every lane's ldmatrix of K is done (before its mma) and P^T is staged
        if (gld) {  // V of the tile into the K buffer
            const int key = lane >> 1, hf = lane & 1;
if constexpr (F16) {
#pragma unroll
                for (int c = 0; c < 16; c++) {
                    const unsigned sa = (unsigned)__cvta_generic_to_shared(Vs + key * QD_SROW + hf * 128 + c * 8);
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sa), "l"(vrow + c), "r"(vok ? 16 : 0));
                }
                asm volatile("cp.async.commit_group;");
                asm volatile("cp.async.wait_group 0;");
            } else if constexpr (GATE == 3) {
                uint32_t x = 0;
#pragma unroll
                for (int c = 0; c < 8; c++) { const uint4 vw = vok ? __ldg(vrow + c) : make_uint4(0, 0, 0, 0); x ^= vw.x ^ vw.y ^ vw.z ^ vw.w; }
                if (x == 0x12345678u) Vs[key] = __float2half(1.f);
            } else
#pragma unroll
            for (int c = 0; c < 8; c++) {
                const uint4 vw = vok ? __ldg(vrow + c) : make_uint4(0, 0, 0, 0);
                uint32_t vh[8];
                f8x4_h(vw.x, vh[0], vh[1]); f8x4_h(vw.y, vh[2], vh[3]); f8x4_h(vw.z, vh[4], vh[5]); f8x4_h(vw.w, vh[6], vh[7]);
                uint4* vd = reinterpret_cast<uint4*>(Vs + key * QD_SROW + hf * 128 + c * 16);
                vd[0] = make_uint4(vh[0], vh[1], vh[2], vh[3]); vd[1] = make_uint4(vh[4], vh[5], vh[6], vh[7]);
            }
        }
        __syncwarp();
        uint32_t pb0, pb1;  // B of O^T = V^T P^T: keys 2 t4 (+1) / 2 t4 + 8 (+9), head g
        {
            const __half2 x0 = __halves2half2(ps[warp][2 * t4][g], ps[warp][2 * t4 + 1][g]);
            const __half2 x1 = __halves2half2(ps[warp][2 * t4 + 8][g], ps[warp][2 * t4 + 9][g]);
            pb0 = *reinterpret_cast<const uint32_t*>(&x0);
            pb1 = *reinterpret_cast<const uint32_t*>(&x1);
        }
#pragma unroll
        for (int dp = 0; dp < HD / 16; dp++) {
            uint32_t a[4];
            ta_ldsm4t(a, Vs + ((lane & 7) + (lane >> 4) * 8) * QD_SROW + dp * 16 + ((lane >> 3) & 1) * 8);
            if (GATE != 2) mma16(o[dp], a, pb0, pb1);
        }
        __syncwarp();
    }
    // the row sums of the even-g lanes over u = 0..3 in k_qsa_dec's lane order ((u0 + u1) + (u2 + u3))
    la += __shfl_xor_sync(0xffffffffu, la, 8);
    lb += __shfl_xor_sync(0xffffffffu, lb, 8);
    la += __shfl_xor_sync(0xffffffffu, la, 16);
    lb += __shfl_xor_sync(0xffffffffu, lb, 16);
    if (g == 0) { wm[warp][2 * t4] = ma; wm[warp][2 * t4 + 1] = mb; wl[warp][2 * t4] = la; wl[warp][2 * t4 + 1] = lb; }
    __syncthreads();
    float Ma = -INFINITY, Mb = -INFINITY;
#pragma unroll
    for (int w = 0; w < 4; w++) { Ma = fmaxf(Ma, wm[w][2 * t4]); Mb = fmaxf(Mb, wm[w][2 * t4 + 1]); }
    const float fa = ma == -INFINITY ? 0.f : __expf(ma - Ma), fb = mb == -INFINITY ? 0.f : __expf(mb - Mb);
    __syncthreads();
    float* acc_s = reinterpret_cast<float*>(qd_sm);  // [head][QD_MS] (reuses the K / V area)
    for (int w = 0; w < 4; w++) {
        if (warp == w) {
#pragma unroll
            for (int dp = 0; dp < HD / 16; dp++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int d = dp * 16 + g + (e >> 1) * 8, h = 2 * t4 + (e & 1);
                    float* r = acc_s + (size_t)h * QD_MS + d;
                    float a = __fmul_rn(o[dp][e], (e & 1) ? fb : fa);
                    if (w != 0) a = __fadd_rn(*r, a);
                    *r = a;
                }
        }
        __syncthreads();
    }
    float* out = dst.o[0];
    for (int idx = threadIdx.x; idx < HPG * HD; idx += 128) {
        const int row = idx / HD, d = idx % HD;
        out[((size_t)t * NQ + kvh * HPG + row) * (HD + 2) + d] = acc_s[(size_t)row * QD_MS + d];
    }
    if (threadIdx.x < HPG) {
        const int row = threadIdx.x;
        float M = -INFINITY, L = 0.f;
        for (int w = 0; w < 4; w++) M = fmaxf(M, wm[w][row]);
        for (int w = 0; w < 4; w++) if (wm[w][row] != -INFINITY) L += __expf(wm[w][row] - M) * wl[w][row];
        out[((size_t)t * NQ + kvh * HPG + row) * (HD + 2) + HD] = M;
        out[((size_t)t * NQ + kvh * HPG + row) * (HD + 2) + HD + 1] = L;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(xq.done, 1u) == gridDim.x * gridDim.y - 1) {
            *xq.done = 0;
            *xq.seq = s_s;
            __threadfence();
        }
    }
}
// [q4pf-rowp] prefill rows in pairs (t0 = 2 blockIdx.y, t1 = t0 + 1) over their selected blocks split in three key
// streams: blocks both rows selected (one K / V load, both rows' MMAs), blocks only row 0 / only row 1 selected (one
// row's MMAs), each row's tail rows (< IDX_R keys) in its own stream. The loads per row drop to (union / 2) of a row's
// keys (unions of 2 rows: x1.37 at 12K, x1.50 at 86K) and the MMAs stay at one row's keys. Per row the arithmetic of
// k_qsa_rowt (transposed tiles, the same softmax per element and row-sum order inside a tile) over its keys in another
// order (stream order): the softmax sums round differently (sum-order). A row whose list does not fit RP_CAP (score
// ties) runs its blocks in its own stream from global memory (no sharing). grid (NKV, ceil(m / 2)), 128 threads, QD_SMEM1.
constexpr int RP_CAP = 640;
struct RpRow {
    float ma = -INFINITY, mb = -INFINITY, la = 0.f, lb = 0.f;
    float o[HD / 16][4];
};
__device__ __forceinline__ void rp_tile(RpRow& R, float sc[4], const float* kss, const float* vss, int k0, int nk, int g, int t4,
                                        __half (*ps)[8 + 2]) {
    // sc: S^T of 16 keys (rows g / g + 8) x heads 2 t4 (+1); keys k0 + key valid while < nk
    const bool okg = k0 + g < nk, okg8 = k0 + g + 8 < nk;
    {
        const float kg = kss[g], kg8 = kss[g + 8];
        sc[0] = okg ? sc[0] * kg : -INFINITY;
        sc[1] = okg ? sc[1] * kg : -INFINITY;
        sc[2] = okg8 ? sc[2] * kg8 : -INFINITY;
        sc[3] = okg8 ? sc[3] * kg8 : -INFINITY;
    }
    float mxa = fmaxf(sc[0], sc[2]), mxb = fmaxf(sc[1], sc[3]);
#pragma unroll
    for (int x = 4; x <= 16; x <<= 1) {
        mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, x));
        mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, x));
    }
    const float nma = fmaxf(R.ma, mxa), nmb = fmaxf(R.mb, mxb);
    const float ca = nma == -INFINITY ? 1.f : __expf(R.ma - nma);
    const float cb = nmb == -INFINITY ? 1.f : __expf(R.mb - nmb);
    sc[0] = nma == -INFINITY ? 0.f : __expf(sc[0] - nma);
    sc[1] = nmb == -INFINITY ? 0.f : __expf(sc[1] - nmb);
    sc[2] = nma == -INFINITY ? 0.f : __expf(sc[2] - nma);
    sc[3] = nmb == -INFINITY ? 0.f : __expf(sc[3] - nmb);
    {
        const float n0 = __shfl_down_sync(0xffffffffu, sc[0], 4), n1 = __shfl_down_sync(0xffffffffu, sc[1], 4);
        const float n2 = __shfl_down_sync(0xffffffffu, sc[2], 4), n3 = __shfl_down_sync(0xffffffffu, sc[3], 4);
        float lsa = 0.f, lsb = 0.f;
        lsa += sc[0]; lsa += n0; lsa += sc[2]; lsa += n2;
        lsb += sc[1]; lsb += n1; lsb += sc[3]; lsb += n3;
        R.la = R.la * ca + lsa;
        R.lb = R.lb * cb + lsb;
    }
    R.ma = nma;
    R.mb = nmb;
#pragma unroll
    for (int j = 0; j < HD / 16; j++) { R.o[j][0] *= ca; R.o[j][1] *= cb; R.o[j][2] *= ca; R.o[j][3] *= cb; }
    const float vg = vss[g], vg8 = vss[g + 8];
    ps[g][2 * t4] = __float2half_rn(sc[0] * vg);
    ps[g][2 * t4 + 1] = __float2half_rn(sc[1] * vg);
    ps[g + 8][2 * t4] = __float2half_rn(sc[2] * vg8);
    ps[g + 8][2 * t4 + 1] = __float2half_rn(sc[3] * vg8);
}
__global__ void __launch_bounds__(128, 2) k_qsa_rowp(const float* __restrict__ qb, const uint8_t* __restrict__ kc,
                                                     const uint8_t* __restrict__ vc, const float* __restrict__ ks,
                                                     const float* __restrict__ vs, const int* __restrict__ pos0, const __grid_constant__ AttnDst dst,
                                                     Plan p, const __grid_constant__ Xchg xq, const int* __restrict__ sel, const int* __restrict__ nsel,
                                                     int lbmax, int m, const int* __restrict__ rbase, KvMap km, bool q16 = false) { QE_IDLE_PROBE_SITE;
    constexpr int HPG = NQ / NKV;
    static_assert(HPG == 8, "k_qsa_rowp: 8 q heads per kv head");
    extern __shared__ __align__(16) unsigned char qd_sm[];
    __shared__ unsigned s_s;
    __shared__ float wm[4][16], wl[4][16];
    __shared__ __align__(16) __half ps[4][2][16][8 + 2];
    __shared__ int lst[3][RP_CAP];  // block ids: both, only row 0, only row 1
    __shared__ int s_n[3], s_wc[4], s_full;
    const int kvh = blockIdx.x, t0 = 2 * blockIdx.y;
    const bool two = t0 + 1 < m;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    int pos[2], ns[2], nb[2], rc[2], tl[2];
    for (int r = 0; r < 2; r++) {
        const int t = two || r == 0 ? t0 + r : t0;
        pos[r] = *pos0 + t;
        const int nbg = (pos[r] + 1) / IDX_R;
        ns[r] = sel ? nsel[t] : -1;
        rc[r] = owned_upto(p, IDX_R * nbg - 1);
        nb[r] = ns[r] < 0 ? rc[r] / IDX_R : ns[r];  // no selection: every complete block
        tl[r] = owned_upto(p, pos[r]) - rc[r];
    }
    if (!two) { nb[1] = 0; tl[1] = 0; }
    auto blk = [&](int r, int i) { return ns[r] < 0 ? i : sel[(size_t)(t0 + r) * lbmax + i]; };
    const bool fit = nb[0] <= RP_CAP && nb[1] <= RP_CAP;
    if (threadIdx.x == 0) {
        s_s = *xq.seq + 1;
        s_n[0] = s_n[1] = s_n[2] = 0;
        if (p.ngpu > 1) rp_qwait(p, xq, kvh, s_s);
    }
    __syncthreads();
    if (fit) {  // categories, ascending block order (ordered ballot compaction)
        for (int r = 0; r < 2; r++) {
            const int o = 1 - r;
            for (int i0 = 0; i0 < nb[r]; i0 += 128) {
                const int i = i0 + threadIdx.x;
                bool in_o = false;
                int b = 0;
                if (i < nb[r]) {
                    b = blk(r, i);
                    int lo = 0, hi = nb[o];
                    while (lo < hi) { const int mid = (lo + hi) >> 1; if (blk(o, mid) < b) lo = mid + 1; else hi = mid; }
                    in_o = lo < nb[o] && blk(o, lo) == b;
                }
                // row 0 writes "both" (in_o) and "only 0"; row 1 writes only "only 1"
                for (int c = 0; c < 2; c++) {
                    const bool f = i < nb[r] && (r == 0 ? (c == 0 ? in_o : !in_o) : (c == 1 && !in_o));
                    const int cat = r == 0 ? c : 2;
                    if (r == 1 && c == 0) continue;
                    const unsigned bal = __ballot_sync(0xffffffffu, f);
                    if (lane == 0) s_wc[warp] = __popc(bal);
                    __syncthreads();
                    int base = s_n[cat];
                    for (int w = 0; w < warp; w++) base += s_wc[w];
                    if (f) lst[cat][base + __popc(bal & ((1u << lane) - 1u))] = b;
                    __syncthreads();
                    if (threadIdx.x == 0) s_n[cat] += s_wc[0] + s_wc[1] + s_wc[2] + s_wc[3];
                    __syncthreads();
                }
            }
        }
    }
    // key streams: 0 both, 1 only row 0 (+ its tail), 2 only row 1 (+ its tail)
    const int nbo = fit ? s_n[0] : 0;
    const int nk[3] = {nbo * IDX_R, (fit ? s_n[1] : nb[0]) * IDX_R + tl[0], (fit ? s_n[2] : nb[1]) * IDX_R + tl[1]};
    const int nbs[3] = {nbo, fit ? s_n[1] : nb[0], fit ? s_n[2] : nb[1]};
    auto key_pos = [&](int st, int it) {
        if (it < nbs[st] * IDX_R) {
            const int i = it / IDX_R;
            const int b = fit ? lst[st][i] : blk(st - 1, i);
            return b * IDX_R + it % IDX_R;
        }
        return rc[st - 1] + it - nbs[st] * IDX_R;
    };
    __half* Ks = reinterpret_cast<__half*>(qd_sm) + (size_t)warp * QD_KEYS * QD_SROW;
    __half* Vs = Ks;
    float* kss = reinterpret_cast<float*>(reinterpret_cast<__half*>(qd_sm) + (size_t)4 * QD_KEYS * QD_SROW) + warp * 2 * QD_KEYS;
    float* vss = kss + QD_KEYS;
    uint32_t qf[2][HD / 16][2];
#pragma unroll
    for (int r = 0; r < 2; r++) rp_qfrag(qf[r], qb, p, xq, q16, s_s, t0 + (two ? r : 0), kvh * HPG + g, t4);
    const size_t rb0 = rbase ? (size_t)rbase[t0] : 0;
    if (rbase && !km.pt) kv_region<false>(rb0, kc, vc, ks, vs);
    RpRow st[2];
#pragma unroll
    for (int r = 0; r < 2; r++)
#pragma unroll
        for (int j = 0; j < HD / 16; j++) st[r].o[j][0] = st[r].o[j][1] = st[r].o[j][2] = st[r].o[j][3] = 0.f;
    const int nt0 = (nk[0] + QD_KEYS - 1) / QD_KEYS, nt1 = (nk[1] + QD_KEYS - 1) / QD_KEYS, nt2 = (nk[2] + QD_KEYS - 1) / QD_KEYS;
    for (int T = warp; T < nt0 + nt1 + nt2; T += 4) {
        const int sm = T < nt0 ? 0 : T < nt0 + nt1 ? 1 : 2;
        const int k0 = (T - (sm == 0 ? 0 : sm == 1 ? nt0 : nt0 + nt1)) * QD_KEYS;
        const int nks = nk[sm];
        const uint4* vrow = nullptr;
        bool vok = false;
        {
            const int key = lane >> 1, hf = lane & 1, it = k0 + key;
            const bool ok = it < nks;
            const int r = ok ? key_pos(sm, it) : 0;
            const uint8_t *kr8, *vr8;
            const float *ksr, *vsr;
            kv_rowp<false>(km, kc, vc, ks, vs, rb0, r, kvh, kr8, vr8, ksr, vsr);
            const uint4* kp = reinterpret_cast<const uint4*>(kr8 + hf * 128);
            const uint4* vp = reinterpret_cast<const uint4*>(vr8 + hf * 128);
            vrow = vp;
            vok = ok;
            if (ok) asm volatile("prefetch.global.L2 [%0];" ::"l"(vp));
#pragma unroll
            for (int c = 0; c < 8; c++) {
                const uint4 kw = ok ? __ldg(kp + c) : make_uint4(0, 0, 0, 0);
                uint32_t kh[8];
                f8x4_h(kw.x, kh[0], kh[1]); f8x4_h(kw.y, kh[2], kh[3]); f8x4_h(kw.z, kh[4], kh[5]); f8x4_h(kw.w, kh[6], kh[7]);
                uint4* kd = reinterpret_cast<uint4*>(Ks + key * QD_SROW + hf * 128 + c * 16);
                kd[0] = make_uint4(kh[0], kh[1], kh[2], kh[3]); kd[1] = make_uint4(kh[4], kh[5], kh[6], kh[7]);
            }
            if (hf == 0) {
                kss[key] = ok ? *ksr * 256.f : 0.f;
                vss[key] = ok ? *vsr * 256.f : 0.f;
            }
        }
        __syncwarp();
        const bool r0 = sm != 2, r1 = sm != 1;  // rows that use this tile
        float sc0[4] = {0.f, 0.f, 0.f, 0.f}, sc1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kk = 0; kk < HD / 16; kk++) {
            uint32_t a[4];
            ta_ldsm4(a, Ks + ((lane & 7) + ((lane >> 3) & 1) * 8) * QD_SROW + kk * 16 + (lane >> 4) * 8);
            if (r0) mma16(sc0, a, qf[0][kk][0], qf[0][kk][1]);
            if (r1) mma16(sc1, a, qf[1][kk][0], qf[1][kk][1]);
        }
        if (r0) rp_tile(st[0], sc0, kss, vss, k0, nks, g, t4, ps[warp][0]);
        if (r1) rp_tile(st[1], sc1, kss, vss, k0, nks, g, t4, ps[warp][1]);
        __syncwarp();
        {  // V of the tile into the K buffer
            const int key = lane >> 1, hf = lane & 1;
#pragma unroll
            for (int c = 0; c < 8; c++) {
                const uint4 vw = vok ? __ldg(vrow + c) : make_uint4(0, 0, 0, 0);
                uint32_t vh[8];
                f8x4_h(vw.x, vh[0], vh[1]); f8x4_h(vw.y, vh[2], vh[3]); f8x4_h(vw.z, vh[4], vh[5]); f8x4_h(vw.w, vh[6], vh[7]);
                uint4* vd = reinterpret_cast<uint4*>(Vs + key * QD_SROW + hf * 128 + c * 16);
                vd[0] = make_uint4(vh[0], vh[1], vh[2], vh[3]); vd[1] = make_uint4(vh[4], vh[5], vh[6], vh[7]);
            }
        }
        __syncwarp();
        uint32_t pb[2][2];
#pragma unroll
        for (int r = 0; r < 2; r++) {
            const __half2 x0 = __halves2half2(ps[warp][r][2 * t4][g], ps[warp][r][2 * t4 + 1][g]);
            const __half2 x1 = __halves2half2(ps[warp][r][2 * t4 + 8][g], ps[warp][r][2 * t4 + 9][g]);
            pb[r][0] = *reinterpret_cast<const uint32_t*>(&x0);
            pb[r][1] = *reinterpret_cast<const uint32_t*>(&x1);
        }
#pragma unroll
        for (int dp = 0; dp < HD / 16; dp++) {
            uint32_t a[4];
            ta_ldsm4t(a, Vs + ((lane & 7) + (lane >> 4) * 8) * QD_SROW + dp * 16 + ((lane >> 3) & 1) * 8);
            if (r0) mma16(st[0].o[dp], a, pb[0][0], pb[0][1]);
            if (r1) mma16(st[1].o[dp], a, pb[1][0], pb[1][1]);
        }
        __syncwarp();
    }
#pragma unroll
    for (int r = 0; r < 2; r++) {
        st[r].la += __shfl_xor_sync(0xffffffffu, st[r].la, 8);
        st[r].lb += __shfl_xor_sync(0xffffffffu, st[r].lb, 8);
        st[r].la += __shfl_xor_sync(0xffffffffu, st[r].la, 16);
        st[r].lb += __shfl_xor_sync(0xffffffffu, st[r].lb, 16);
        if (g == 0) {
            wm[warp][8 * r + 2 * t4] = st[r].ma; wm[warp][8 * r + 2 * t4 + 1] = st[r].mb;
            wl[warp][8 * r + 2 * t4] = st[r].la; wl[warp][8 * r + 2 * t4 + 1] = st[r].lb;
        }
    }
    __syncthreads();
    float* acc_s = reinterpret_cast<float*>(qd_sm);  // [row * 8 + head][QD_MS]
    float fa[2], fb[2];
#pragma unroll
    for (int r = 0; r < 2; r++) {
        float Ma = -INFINITY, Mb = -INFINITY;
        for (int w = 0; w < 4; w++) { Ma = fmaxf(Ma, wm[w][8 * r + 2 * t4]); Mb = fmaxf(Mb, wm[w][8 * r + 2 * t4 + 1]); }
        fa[r] = st[r].ma == -INFINITY ? 0.f : __expf(st[r].ma - Ma);
        fb[r] = st[r].mb == -INFINITY ? 0.f : __expf(st[r].mb - Mb);
    }
    __syncthreads();
    for (int w = 0; w < 4; w++) {
        if (warp == w) {
#pragma unroll
            for (int r = 0; r < 2; r++)
#pragma unroll
                for (int dp = 0; dp < HD / 16; dp++)
#pragma unroll
                    for (int e = 0; e < 4; e++) {
                        const int d = dp * 16 + g + (e >> 1) * 8, h = 8 * r + 2 * t4 + (e & 1);
                        float* q = acc_s + (size_t)h * QD_MS + d;
                        float a = __fmul_rn(st[r].o[dp][e], (e & 1) ? fb[r] : fa[r]);
                        if (w != 0) a = __fadd_rn(*q, a);
                        *q = a;
                    }
        }
        __syncthreads();
    }
    float* out = dst.o[0];
    for (int idx = threadIdx.x; idx < (two ? 2 : 1) * HPG * HD; idx += 128) {
        const int row = idx / HD, d = idx % HD, r = row / HPG;
        out[((size_t)(t0 + r) * NQ + kvh * HPG + row % HPG) * (HD + 2) + d] = acc_s[(size_t)row * QD_MS + d];
    }
    if (threadIdx.x < (two ? 2 : 1) * HPG) {
        const int row = threadIdx.x, r = row / HPG;
        float M = -INFINITY, L = 0.f;
        for (int w = 0; w < 4; w++) M = fmaxf(M, wm[w][row]);
        for (int w = 0; w < 4; w++) if (wm[w][row] != -INFINITY) L += __expf(wm[w][row] - M) * wl[w][row];
        out[((size_t)(t0 + r) * NQ + kvh * HPG + row % HPG) * (HD + 2) + HD] = M;
        out[((size_t)(t0 + r) * NQ + kvh * HPG + row % HPG) * (HD + 2) + HD + 1] = L;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(xq.done, 1u) == gridDim.x * gridDim.y - 1) {
            *xq.done = 0;
            *xq.seq = s_s;
            __threadfence();
        }
    }
    (void)s_full;
}
#endif  // QE_Q35 (k_qsa_rowt / k_qsa_rowp: 8 q heads per kv head)
// Many-row GEMV for prefill chunks: y[t][n] = sum_k x[t][k] W[n][k] over m rows in one launch, grid (N / 16 tiles,
// ceil(m / 32) row groups), 4 warps split K; W8 (int8 g128, fp16 mma on exact int8 values, x widened bf16 -> fp16)
// or W16 (bf16 mma). The decode GEMVs cover <= 32 rows with N / 16 blocks; here the row groups fill the GPU.
__device__ __forceinline__ uint32_t bf2_to_h2(uint32_t v) {
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v));
    const __half2 h = __floats2half2_rn(f.x, f.y);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ void mma_bf(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
template <bool W8M, int NT = 4, int NW = 4>
__global__ void __launch_bounds__(NW * 32) k_rows_gemv(const uint4* __restrict__ wq, const bf16* __restrict__ ws, int K,
                                                   const bf16* __restrict__ x, int ldx, float* __restrict__ y, int ldy, int m) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x, t0 = blockIdx.y * 8 * NT, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t4 = lane & 3;
    const int nks = K >> 4;  // k-steps
    const int kb = warp * nks / NW, ke = (warp + 1) * nks / NW;
    const uint32_t* xr[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) {
        const int t = t0 + 8 * j + g;
        xr[j] = reinterpret_cast<const uint32_t*>(x + (size_t)(t < m ? t : t0) * ldx) + t4;
    }
    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    if constexpr (W8M) {
        // [N/16][K/32][32][16 B]: one load = two k-steps; scales per 128-k group (8 k-steps)
        const uint4* qp = wq + (size_t)r * (K >> 5) * 32 + lane;
        const bf16* sp = ws + (size_t)r * (K >> 7) * 16;
        for (int k2 = kb >> 1; k2 < (ke >> 1); k2 += 4) {  // one 128-k group per iteration (kb, ke multiples of 8)
            const int gi = k2 >> 2;
            float c[NT][4];
#pragma unroll
            for (int j = 0; j < NT; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const uint4 w = __ldg(qp + (size_t)(k2 + i) * 32);
                const uint32_t wv[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    uint32_t a[4];
                    a_from_w8(wv[h * 2], wv[h * 2 + 1], a);
                    const int k0 = ((k2 + i) * 2 + h) * 8;  // in bf16 pairs
#pragma unroll
                    for (int j = 0; j < NT; j++) mma16(c[j], a, bf2_to_h2(__ldg(xr[j] + k0)), bf2_to_h2(__ldg(xr[j] + k0 + 4)));
                }
            }
            const float sg = __bfloat162float(sp[gi * 16 + g]), sg8 = __bfloat162float(sp[gi * 16 + g + 8]);
#pragma unroll
            for (int j = 0; j < NT; j++) { acc[j][0] += c[j][0] * sg; acc[j][1] += c[j][1] * sg; acc[j][2] += c[j][2] * sg8; acc[j][3] += c[j][3] * sg8; }
        }
    } else {
        const uint4* wp = wq + (size_t)r * nks * 32 + lane;
        for (int ks = kb; ks < ke; ks++) {
            const uint4 w = __ldg(wp + (size_t)ks * 32);
            const uint32_t a[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
            for (int j = 0; j < NT; j++) mma_bf(acc[j], a, __ldg(xr[j] + ks * 8), __ldg(xr[j] + ks * 8 + 4));
        }
    }
    __shared__ float red[NW][NT][4][32];
#pragma unroll
    for (int j = 0; j < NT; j++)
#pragma unroll
        for (int i = 0; i < 4; i++) red[warp][j][i][lane] = acc[j][i];
    __syncthreads();
    if (warp != 0) return;
#pragma unroll
    for (int j = 0; j < NT; j++) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float v = 0.f;
#pragma unroll
            for (int w = 0; w < NW; w++) v += red[w][j][i][lane];
            acc[j][i] = v;
        }
        const int n0 = t0 + 8 * j + 2 * t4, n1 = n0 + 1, row0 = r * 16;
        if (n0 < m) { y[(size_t)n0 * ldy + row0 + g] = acc[j][0]; y[(size_t)n0 * ldy + row0 + g + 8] = acc[j][2]; }
        if (n1 < m) { y[(size_t)n1 * ldy + row0 + g] = acc[j][1]; y[(size_t)n1 * ldy + row0 + g + 8] = acc[j][3]; }
    }
}
// Prefill GEMM for W8 / W16 matrices: block = 4 warps x one 16-row weight tile each (64 outputs), 32 rows; the x rows are
// staged per 128-k chunk in shared memory (cp.async, 2 stages) and shared by the 4 warps; bf16 mma (int8 weights widened
// exactly to bf16). grid (N / 64, ceil(m / 32)). N must be a multiple of 64, K of 128, ldx of 8.
constexpr int RG_XS = 128 + 8;  // smem row (bf16)
__device__ __forceinline__ uint32_t s8x2_bf16(uint32_t v) {  // two int8 (bytes 0, 1 of v) -> bf16x2 (exact)
    const int a = (int)(signed char)(v & 0xFF), b = (int)(signed char)((v >> 8) & 0xFF);
    const __nv_bfloat162 h = __floats2bfloat162_rn((float)a, (float)b);
    return *reinterpret_cast<const uint32_t*>(&h);
}
template <bool W8M, int RM = 32>  // RM rows per block (32 / 64)
__global__ void __launch_bounds__(128) k_rows_gemm(const uint4* __restrict__ wq, const bf16* __restrict__ ws, int K, int N,
                                                   const bf16* __restrict__ x, int ldx, float* __restrict__ y, int ldy, int m) { QE_IDLE_PROBE_SITE;
    __shared__ __align__(16) bf16 xs[2][RM][RG_XS];
    constexpr int NTT = RM / 8;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const int Tr = blockIdx.x * 4 + warp, t0 = blockIdx.y * RM;
    const bool live = Tr * 16 < N;  // N % 64 != 0: the last block's extra warps only help staging
    const int T = live ? Tr : 0;
    const int nchunk = K / 128;
    auto stage = [&](int ck, int buf) {
        for (int i = threadIdx.x; i < RM * 16; i += 128) {  // RM rows x 16 chunks of 16 bytes
            const int r = i >> 4, c = i & 15, t = t0 + r;
            const bool ok = t < m;
            const unsigned sa = (unsigned)__cvta_generic_to_shared(&xs[buf][r][c * 8]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sa),
                         "l"(x + (size_t)(ok ? t : t0) * ldx + ck * 128 + c * 8), "r"(ok ? 16 : 0));
        }
        asm volatile("cp.async.commit_group;");
    };
    float acc[NTT][4];
#pragma unroll
    for (int j = 0; j < NTT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    stage(0, 0);
    for (int ck = 0; ck < nchunk; ck++) {
        const int buf = ck & 1;
        // this warp's weights of the chunk (issued before the wait: their latency overlaps it)
        uint4 w[W8M ? 4 : 8];
        if constexpr (W8M) {
#pragma unroll
            for (int i = 0; i < 4; i++) w[i] = __ldg(wq + ((size_t)T * (K >> 5) + ck * 4 + i) * 32 + lane);
        } else {
#pragma unroll
            for (int i = 0; i < 8; i++) w[i] = __ldg(wq + ((size_t)T * (K >> 4) + ck * 8 + i) * 32 + lane);
        }
        if (ck + 1 < nchunk) { stage(ck + 1, buf ^ 1); asm volatile("cp.async.wait_group 1;"); }
        else asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        float c[NTT][4];
#pragma unroll
        for (int j = 0; j < NTT; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#pragma unroll
        for (int kp = 0; kp < 4; kp++) {  // pairs of k-steps (32 k)
            uint32_t b[NTT][4];
#pragma unroll
            for (int j = 0; j < NTT; j++) ta_ldsm4(b[j], &xs[buf][j * 8 + (lane & 7)][kp * 32 + (lane >> 3) * 8]);
#pragma unroll
            for (int h = 0; h < 2; h++) {
                uint32_t a[4];
                if constexpr (W8M) {
                    const uint4 wv = w[kp];
                    const uint32_t lo = h ? wv.z : wv.x, hi = h ? wv.w : wv.y;
                    a[0] = s8x2_bf16(lo); a[1] = s8x2_bf16(lo >> 16); a[2] = s8x2_bf16(hi); a[3] = s8x2_bf16(hi >> 16);
                } else {
                    const uint4 wv = w[kp * 2 + h];
                    a[0] = wv.x; a[1] = wv.y; a[2] = wv.z; a[3] = wv.w;
                }
#pragma unroll
                for (int j = 0; j < NTT; j++) mma_bf(c[j], a, b[j][2 * h], b[j][2 * h + 1]);
            }
        }
        if constexpr (W8M) {
            const float sg = __bfloat162float(ws[((size_t)T * nchunk + ck) * 16 + g]), sg8 = __bfloat162float(ws[((size_t)T * nchunk + ck) * 16 + g + 8]);
#pragma unroll
            for (int j = 0; j < NTT; j++) { acc[j][0] += c[j][0] * sg; acc[j][1] += c[j][1] * sg; acc[j][2] += c[j][2] * sg8; acc[j][3] += c[j][3] * sg8; }
        } else {
#pragma unroll
            for (int j = 0; j < NTT; j++) { acc[j][0] += c[j][0]; acc[j][1] += c[j][1]; acc[j][2] += c[j][2]; acc[j][3] += c[j][3]; }
        }
        __syncthreads();  // the buffer is restaged two chunks later
    }
    if (!live) return;
    const int row0 = T * 16;
#pragma unroll
    for (int j = 0; j < NTT; j++) {
        const int n0 = t0 + 8 * j + 2 * t4, n1 = n0 + 1;
        if (n0 < m) { y[(size_t)n0 * ldy + row0 + g] = acc[j][0]; y[(size_t)n0 * ldy + row0 + g + 8] = acc[j][2]; }
        if (n1 < m) { y[(size_t)n1 * ldy + row0 + g] = acc[j][1]; y[(size_t)n1 * ldy + row0 + g + 8] = acc[j][3]; }
    }
}
// combine the cards' partials of the local q heads, * sigmoid(gate) -> XH input of o_proj. grid (local heads, m)
__global__ void k_qsa_comb(const float* __restrict__ all, int ngpu, int m, const float* __restrict__ proj, int ld,
                           bf16* __restrict__ out, int ldo, Plan p, bool rot = false) { QE_IDLE_PROBE_SITE;
    __shared__ float xs[HD];
    const int hl = blockIdx.x, t = blockIdx.y, d = threadIdx.x, h = p.q0 + hl;
    // all: per row t the gathered [ngpu][24][HD + 2] (one all-gather per row)
    const size_t per = (size_t)NQ * (HD + 2);
    float M = -INFINITY;
    for (int g = 0; g < ngpu; g++) M = fmaxf(M, all[((size_t)t * ngpu + g) * per + (size_t)h * (HD + 2) + HD]);
    float a = 0.f, L = 0.f;
    for (int g = 0; g < ngpu; g++) {
        const float* o = all + ((size_t)t * ngpu + g) * per + (size_t)h * (HD + 2);
        if (o[HD] == -INFINITY) continue;
        const float c = __expf(o[HD] - M);
        a += c * o[d];
        L += c * o[HD + 1];
    }
    float v = a / L;
    if (rot) v = kv4_fwht(v, d, xs) * kv4_sign(d);  // (as k_qsa_comb2)
    const float gate = proj[(size_t)t * ld + NQ * HD + hl * HD + d];
    out[(size_t)t * ldo + hl * HD + d] = __float2bfloat16(v * sigm(gate));
}

// ------------------------------------------------------------------ MoE
// Router: softmax over 512, top-10 (value desc, index asc), renormalized (norm_topk_prob); shared gate sigmoid.
// Jobs = local 128-wide intermediate groups of every expert hit by any row (+ the shared expert's local groups),
// in (expert, group) order; jw[job][t] = routing weight of row t (0 if not routed). One block of 512 threads.
// (not launched; no cold groups and no [q35-nf4] INT8 shared-expert records: re-enabling it needs flash.h grp_job)
__global__ void k_route(const float* __restrict__ lg, int m, const int* __restrict__ gmap, const char* __restrict__ groups,
                        MoeJob* __restrict__ jobs, float* __restrict__ jw, int* __restrict__ njobs) { QE_IDLE_PROBE_SITE;
    __shared__ float red[32];
    __shared__ float wsel[DECM][TOPK];
    __shared__ int isel[DECM][TOPK];
    __shared__ float bv[16];
    __shared__ int bi[16];
    __shared__ int cnt[NE + 1];
    const int e = threadIdx.x;
    bool hit = false;
    for (int t = 0; t < m; t++) {
        const float x = lg[t * RROWS + e];
        const float mx = block_max<512>(x, red);
        const float ex = __expf(x - mx);
        const float den = block_sum<512>(ex, red);
        const float pr = ex / den;
        bool taken = false;
        float tot = 0.f;
        for (int k = 0; k < TOPK; k++) {
            float v = taken ? -1.f : pr;
            int idx = e;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
                const int i2 = __shfl_xor_sync(0xffffffffu, idx, o);
                if (v2 > v || (v2 == v && i2 < idx)) { v = v2; idx = i2; }
            }
            __syncthreads();
            if ((e & 31) == 0) { bv[e >> 5] = v; bi[e >> 5] = idx; }
            __syncthreads();
            if (e == 0) {
                float V = bv[0]; int I = bi[0];
                for (int w = 1; w < 16; w++) if (bv[w] > V || (bv[w] == V && bi[w] < I)) { V = bv[w]; I = bi[w]; }
                wsel[t][k] = V; isel[t][k] = I;
            }
            __syncthreads();
            if (isel[t][k] == e) taken = true;
            tot += wsel[t][k];
        }
        hit |= taken;
        __syncthreads();
        if (e < TOPK) wsel[t][e] /= tot;
        __syncthreads();
    }
    // local groups per expert (gmap[e * 5 + g] = local index or -1); expert NE = shared (always)
    auto ngr = [&](int ex) { int c = 0; for (int g = 0; g < 5; g++) c += gmap[ex * 5 + g] >= 0; return c; };
    cnt[e] = hit ? ngr(e) : 0;
    if (e == 0) cnt[NE] = ngr(NE);
    __syncthreads();
    // exclusive prefix over 513 entries (thread e owns e; thread 0 also NE): simple serial-chunk scan
    __shared__ int pre[NE + 1];
    if (e == 0) {
        int a = 0;
        for (int i = 0; i <= NE; i++) { pre[i] = a; a += cnt[i]; }
        *njobs = a;
    }
    __syncthreads();
    auto emit = [&](int ex, bool shared) {
        int j = pre[ex];
        for (int g = 0; g < 5; g++) {
            const int li = gmap[ex * 5 + g];
            if (li < 0) continue;
            const char* b = groups + (size_t)li * GRP_BYTES;
            MoeJob jb;
            jb.gq = reinterpret_cast<const uint4*>(b);
            jb.gs = reinterpret_cast<const __half*>(b + GG_Q);
            jb.dq = reinterpret_cast<const uint4*>(b + GG_Q + GG_S);
            jb.ds = reinterpret_cast<const __half*>(b + GG_Q + GG_S + GD_Q);
            jobs[j] = jb;
            for (int t = 0; t < m; t++) {
                float w = 0.f;
                if (shared) w = sigm(lg[t * RROWS + NE]);
                else for (int k = 0; k < TOPK; k++) if (isel[t][k] == ex) w = wsel[t][k];
                jw[j * MAXM + t] = w;
            }
            j++;
        }
    };
    if (cnt[e]) emit(e, false);
    if (e == 0) emit(NE, true);
}
// a group scale in its register-staging type: fp16 scales stay __half until the fold at 4 bits (the INT4-era
// kernels stage them that way; keeping the type keeps the INT4 schedules), W8 scales are floats right away
template <int Bits> struct ScaleRaw { using type = float; };
template <> struct ScaleRaw<4> { using type = __half; };
template <int Bits>
__device__ __forceinline__ typename ScaleRaw<Bits>::type gs_raw(const void* p, size_t i) {
    if constexpr (Bits == 8) return __bfloat162float(static_cast<const bf16*>(p)[i]);
    else return static_cast<const __half*>(p)[i];
}
template <int Bits>
__device__ __forceinline__ float gs_f(typename ScaleRaw<Bits>::type s) {
    if constexpr (Bits == 8) return s;
    else return __half2float(s);
}


// Router: softmax over 512, top-10 (value desc, index asc), renormalized (norm_topk_prob); shared gate sigmoid.
// Jobs = local 128-wide intermediate groups of every expert hit by any row (+ the shared expert's local groups),
// in (expert, group) order; jw[job][t] = routing weight of row t (0 if not routed). One block of 512 threads.
__global__ void k_route(const float* __restrict__ lg, int m, const int* __restrict__ gmap, const char* __restrict__ groups,
                        MoeJob* __restrict__ jobs, float* __restrict__ jw, int* __restrict__ njobs) {
    __shared__ float red[32];
    __shared__ float wsel[MAXM][TOPK];
    __shared__ int isel[MAXM][TOPK];
    __shared__ float bv[16];
    __shared__ int bi[16];
    __shared__ int cnt[NE + 1];
    const int e = threadIdx.x;
    bool hit = false;
    for (int t = 0; t < m; t++) {
        const float x = lg[t * 528 + e];
        const float mx = block_max<512>(x, red);
        const float ex = __expf(x - mx);
        const float den = block_sum<512>(ex, red);
        const float pr = ex / den;
        bool taken = false;
        float tot = 0.f;
        for (int k = 0; k < TOPK; k++) {
            float v = taken ? -1.f : pr;
            int idx = e;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
                const int i2 = __shfl_xor_sync(0xffffffffu, idx, o);
                if (v2 > v || (v2 == v && i2 < idx)) { v = v2; idx = i2; }
            }
            __syncthreads();
            if ((e & 31) == 0) { bv[e >> 5] = v; bi[e >> 5] = idx; }
            __syncthreads();
            if (e == 0) {
                float V = bv[0]; int I = bi[0];
                for (int w = 1; w < 16; w++) if (bv[w] > V || (bv[w] == V && bi[w] < I)) { V = bv[w]; I = bi[w]; }
                wsel[t][k] = V; isel[t][k] = I;
            }
            __syncthreads();
            if (isel[t][k] == e) taken = true;
            tot += wsel[t][k];
        }
        hit |= taken;
        __syncthreads();
        if (e < TOPK) wsel[t][e] /= tot;
        __syncthreads();
    }
    // local groups per expert (gmap[e * 5 + g] = local index or -1); expert NE = shared (always)
    auto ngr = [&](int ex) { int c = 0; for (int g = 0; g < 5; g++) c += gmap[ex * 5 + g] >= 0; return c; };
    cnt[e] = hit ? ngr(e) : 0;
    if (e == 0) cnt[NE] = ngr(NE);
    __syncthreads();
    // exclusive prefix over 513 entries (thread e owns e; thread 0 also NE): simple serial-chunk scan
    __shared__ int pre[NE + 1];
    if (e == 0) {
        int a = 0;
        for (int i = 0; i <= NE; i++) { pre[i] = a; a += cnt[i]; }
        *njobs = a;
    }
    __syncthreads();
    auto emit = [&](int ex, bool shared) {
        int j = pre[ex];
        for (int g = 0; g < 5; g++) {
            const int li = gmap[ex * 5 + g];
            if (li < 0) continue;
            const char* b = groups + (size_t)li * GRP_BYTES;
            MoeJob jb;
            jb.gq = reinterpret_cast<const uint4*>(b);
            jb.gs = reinterpret_cast<const __half*>(b + GG_Q);
            jb.dq = reinterpret_cast<const uint4*>(b + GG_Q + GG_S);
            jb.ds = reinterpret_cast<const __half*>(b + GG_Q + GG_S + GD_Q);
            jobs[j] = jb;
            for (int t = 0; t < m; t++) {
                float w = 0.f;
                if (shared) w = sigm(lg[t * 528 + NE]);
                else for (int k = 0; k < TOPK; k++) if (isel[t][k] == ex) w = wsel[t][k];
                jw[j * MAXM + t] = w;
            }
            j++;
        }
    };
    if (cnt[e]) emit(e, false);
    if (e == 0) emit(NE, true);
}
// Faster router: top-10 on the logits (softmax is monotonic; with norm_topk_prob the full denominator cancels:
// w_i = exp(l_i - l_max) / sum_sel exp(l_j - l_max)). Per warp a local top-10 by warp argmax, warp 0 merges the
// 16 x 10 candidates. Ties: value desc, index asc. Jobs: the hit experts' local 128-wide groups and the shared
// expert's, in (expert, group) order; jw[job][t] = row t's routing weight (0 if not routed). 512 threads.
__device__ __forceinline__ void warp_argmax(float& v, int& i) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
        const int i2 = __shfl_xor_sync(0xffffffffu, i, o);
        if (v2 > v || (v2 == v && i2 < i)) { v = v2; i = i2; }
    }
}
// lg: nsplit K-slices of the router logits [nsplit][MAXM][528] (summed here)
#ifdef ROUTE_PROF
__device__ long long g_rprof[16];
#define RP(k) do { __syncthreads(); if (threadIdx.x == 0) g_rprof[k] = clock64(); } while (0)
#else
#define RP(k) __syncthreads()  // the phase barriers are needed either way
#endif
__global__ void __launch_bounds__(NE) k_route2(const float* __restrict__ lg, int m, const int* __restrict__ gmap,
                                                const char* __restrict__ groups, MoeJob* __restrict__ jobs,
                                                float* __restrict__ jw, int* __restrict__ njobs, int nsplit,
                                                int* __restrict__ stats = nullptr, ColdTab ct = nullptr,
                                                int ndev = 1 << 30, unsigned* __restrict__ coldcnt = nullptr) { QE_IDLE_PROBE_SITE;
    __shared__ float cv[NWE][TOPK];
    __shared__ int ci[NWE][TOPK];
    __shared__ float wsel[DECM][TOPK];
    __shared__ int isel[DECM][TOPK];
    __shared__ int hitm[NE];
    __shared__ int wtot[NWE];
    const int e = threadIdx.x, warp = e >> 5, lane = e & 31;
    int gm[NGRP];
#pragma unroll
    for (int g = 0; g < NGRP; g++) gm[g] = gmap[e * NGRP + g];
    float xs[DECM];
#pragma unroll
    for (int t = 0; t < DECM; t++) {
        xs[t] = 0.f;
        if (t < m)
            for (int sp = 0; sp < nsplit; sp++) xs[t] += lg[((size_t)sp * MAXM + t) * RROWS + e];
    }
    __shared__ float shw[DECM];
    __shared__ int shg[NGRP];
    if (e < m) {  // shared expert gate of row e
        float x = 0.f;
        for (int sp = 0; sp < nsplit; sp++) x += lg[((size_t)sp * MAXM + e) * RROWS + NE];
        shw[e] = sigm(x);
    }
    if (e >= 32 && e < 32 + NGRP) shg[e - 32] = gmap[NE * NGRP + e - 32];
    hitm[e] = 0;
    RP(0);
    for (int t = 0; t < m; t++) {
        float x = 0.f;
#pragma unroll
        for (int tt = 0; tt < DECM; tt++) if (tt == t) x = xs[tt];
        // per warp: top-10 by redux.sync max on order-preserving keys; ties -> lowest lane (= lowest index)
        unsigned key = fkey(x);
        for (int k = 0; k < TOPK; k++) {
            const unsigned M = __reduce_max_sync(0xffffffffu, key);
            const unsigned b = __ballot_sync(0xffffffffu, key == M);
            const int l = __ffs(b) - 1;
            if (lane == l) key = 0u;
            if (lane == 0) { cv[warp][k] = __uint_as_float(M); ci[warp][k] = warp * 32 + l; }
        }
        RP(1);
        if (warp == 0) {  // merge 16 x 10 candidates (keys), ties by expert index
            unsigned lk[RL2];
            int li[RL2];
#pragma unroll
            for (int j = 0; j < RL2; j++) { const int c = lane * RL2 + j; lk[j] = __float_as_uint(cv[c / TOPK][c % TOPK]); li[j] = ci[c / TOPK][c % TOPK]; }
            float mx = 0.f, tot = 0.f;
            for (int k = 0; k < TOPK; k++) {
                unsigned bk = 0u;
                int bi = 0x7fffffff;
#pragma unroll
                for (int j = 0; j < RL2; j++)
                    if (lk[j] > bk || (lk[j] == bk && li[j] < bi)) { bk = lk[j]; bi = li[j]; }
                const unsigned M = __reduce_max_sync(0xffffffffu, bk);
                const int I = (int)__reduce_min_sync(0xffffffffu, bk == M ? (unsigned)bi : 0xffffffffu);
#pragma unroll
                for (int j = 0; j < RL2; j++) if (lk[j] == M && li[j] == I) lk[j] = 0u;
                const float v = kfloat(M);
                if (k == 0) mx = v;
                const float w = __expf(v - mx);
                tot += w;
                if (lane == 0) { wsel[t][k] = w; isel[t][k] = I; }
            }
            __syncwarp();
            if (lane < TOPK) {
                wsel[t][lane] /= tot;
                hitm[isel[t][lane]] = 1;
                if (stats) atomicAdd(stats + isel[t][lane], 1);
            }
        }
        __syncthreads();
    }
    RP(2);
    // jobs: count local groups of hit experts, block exclusive scan, emit
    int c = 0;
    if (hitm[e])
#pragma unroll
        for (int g = 0; g < NGRP; g++) c += gm[g] >= 0;
    int inc = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += n;
    }
    if (lane == 31) wtot[warp] = inc;
    __syncthreads();
    int base = 0;
    for (int w = 0; w < warp; w++) base += wtot[w];
    int total = 0;
    for (int w = 0; w < NWE; w++) total += wtot[w];
    auto emit = [&](int ex, int j, bool shared) {
        for (int g = 0; g < NGRP; g++) {
            const int li = shared ? shg[g] : gm[g];
            if (li < 0) continue;
            MoeJob jb = grp_job(groups, li, ndev, ct, coldcnt, gmap, shared ? g : -1);
            jobs[j] = jb;
            for (int t = 0; t < m; t++) {
                float w = 0.f;
                if (shared) w = shw[t];
                else for (int k = 0; k < TOPK; k++) if (isel[t][k] == ex) w = wsel[t][k];
                jw[j * MAXM + t] = w;
            }
            j++;
        }
    };
    RP(3);
    if (c) emit(e, base + inc - c, false);
    RP(4);
    if (e == 0) {
        int ns = 0;
        for (int g = 0; g < NGRP; g++) ns += shg[g] >= 0;
        // (KEEP: the shared expert's groups go last; k_moe_dn WF 1 / 5 finds its INT8 records as the list tail; FLASH_JOBCHK checks it)
        emit(NE, total, true);
        *njobs = total + ns;
    }
}
// (k_route3: not launched; like k_route it builds jobs without flash.h grp_job: no cold groups, no INT8 shared records)
// Router v3: one block per row computes the row's top-10 (per-warp redux.sync top-10, then the 160 candidates are
// ranked in parallel: rank = #candidates with a larger key or an equal key and a lower index); the last block to
// finish builds the jobs of all rows (as k_route2). sel: global scratch [DECM][TOPK] (idx, weight), cnt: arrival.
__global__ void __launch_bounds__(512) k_route3(const float* __restrict__ lg, int m, const int* __restrict__ gmap,
                                                const char* __restrict__ groups, MoeJob* __restrict__ jobs,
                                                float* __restrict__ jw, int* __restrict__ njobs, int nsplit,
                                                int* __restrict__ gsel, float* __restrict__ gw, unsigned* __restrict__ cnt) { QE_IDLE_PROBE_SITE;
    __shared__ unsigned ck[16 * TOPK];
    __shared__ int ci2[16 * TOPK];
    __shared__ float wv[TOPK];
    __shared__ int wi[TOPK];
    __shared__ unsigned s_last;
    const int e = threadIdx.x, warp = e >> 5, lane = e & 31, t = blockIdx.x;
    float x = 0.f;
    for (int sp = 0; sp < nsplit; sp++) x += lg[((size_t)sp * MAXM + t) * RROWS + e];
    unsigned key = fkey(x);
    for (int k = 0; k < TOPK; k++) {
        const unsigned M = __reduce_max_sync(0xffffffffu, key);
        const unsigned b = __ballot_sync(0xffffffffu, key == M);
        const int l = __ffs(b) - 1;
        if (lane == l) key = 0u;
        if (lane == 0) { ck[warp * TOPK + k] = M; ci2[warp * TOPK + k] = warp * 32 + l; }
    }
    __syncthreads();
    if (e < 16 * TOPK) {
        const unsigned mk = ck[e];
        const int mi = ci2[e];
        int rank = 0;
        for (int j = 0; j < 16 * TOPK; j++) {
            const unsigned kj = ck[j];
            rank += kj > mk || (kj == mk && ci2[j] < mi);
        }
        if (rank < TOPK) { wv[rank] = kfloat(mk); wi[rank] = mi; }
    }
    __syncthreads();
    if (e < 32) {
        const float v = e < TOPK ? __expf(wv[e] - wv[0]) : 0.f;
        float tot = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
        if (e < TOPK) { gsel[t * TOPK + e] = wi[e]; gw[t * TOPK + e] = v / tot; }
    }
    // last row block builds the jobs
    __syncthreads();
    if (e == 0) {
        __threadfence();
        s_last = atomicAdd(cnt, 1u) == (unsigned)m - 1;
    }
    __syncthreads();
    if (!s_last) return;
    __shared__ int isel[DECM][TOPK];
    __shared__ float wsel[DECM][TOPK];
    __shared__ int hitm[NE];
    __shared__ float shw[DECM];
    __shared__ int shg[NGRP];
    __shared__ int wtot[16];
    hitm[e] = 0;
    if (e < m) {
        float xx = 0.f;
        for (int sp = 0; sp < nsplit; sp++) xx += lg[((size_t)sp * MAXM + e) * RROWS + NE];
        shw[e] = sigm(xx);
    }
    if (e >= 32 && e < 32 + NGRP) shg[e - 32] = gmap[NE * NGRP + e - 32];
    int gm[NGRP];
#pragma unroll
    for (int g = 0; g < NGRP; g++) gm[g] = gmap[e * NGRP + g];
    __syncthreads();
    if (e < m * TOPK) {
        const int tt = e / TOPK, k = e % TOPK;
        const int id = __ldcg(gsel + tt * TOPK + k);
        isel[tt][k] = id;
        wsel[tt][k] = __ldcg(gw + tt * TOPK + k);
        hitm[id] = 1;
    }
    __syncthreads();
    int c = 0;
    if (hitm[e])
#pragma unroll
        for (int g = 0; g < NGRP; g++) c += gm[g] >= 0;
    int inc = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += n;
    }
    if (lane == 31) wtot[warp] = inc;
    __syncthreads();
    int base = 0, total = 0;
    for (int w = 0; w < 16; w++) { if (w < warp) base += wtot[w]; total += wtot[w]; }
    auto emit = [&](int ex, int j, bool shared) {
        for (int g = 0; g < NGRP; g++) {
            const int li = shared ? shg[g] : gm[g];
            if (li < 0) continue;
            const char* b = groups + (size_t)li * GRP_BYTES;
            MoeJob jb;
            jb.gq = reinterpret_cast<const uint4*>(b);
            jb.gs = reinterpret_cast<const __half*>(b + GG_Q);
            jb.dq = reinterpret_cast<const uint4*>(b + GG_Q + GG_S);
            jb.ds = reinterpret_cast<const __half*>(b + GG_Q + GG_S + GD_Q);
            jobs[j] = jb;
            for (int tt = 0; tt < m; tt++) {
                float w = 0.f;
                if (shared) w = shw[tt];
                else for (int k = 0; k < TOPK; k++) if (isel[tt][k] == ex) w = wsel[tt][k];
                jw[j * MAXM + tt] = w;
            }
            j++;
        }
    };
    if (c) emit(e, base + inc - c, false);
    if (e == 0) {
        int ns = 0;
        for (int g = 0; g < NGRP; g++) ns += shg[g] >= 0;
        emit(NE, total, true);
        *njobs = total + ns;
        *cnt = 0u;
    }
}
// Router v4: (a) k_topk_rows: one block per row, top-10 by per-warp redux.sync + parallel ranking of the 160
// candidates (ties by index), renormalized weights -> gsel/gw [MAXM][10] and the shared gate -> gsh[MAXM];
// (b) k_jobs: one block builds the jobs of all rows (hit experts' local groups in (expert, group) order + shared).
__global__ void __launch_bounds__(NE) k_topk_rows(const float* __restrict__ lg, int nsplit, int* __restrict__ gsel,
                                                   float* __restrict__ gw, float* __restrict__ gsh, int* __restrict__ stats,
                                                   int split_rows = MAXM) { QE_IDLE_PROBE_SITE;
    __shared__ unsigned ck[NWE * TOPK];
    __shared__ int ci2[NWE * TOPK];
    __shared__ float wv[TOPK];
    __shared__ int wi[TOPK];
    const int e = threadIdx.x, warp = e >> 5, lane = e & 31, t = blockIdx.x;
    float x = 0.f;
    for (int sp = 0; sp < nsplit; sp++) x += lg[((size_t)sp * split_rows + t) * RROWS + e];
    if (e == 0) {
        float xs = 0.f;
        for (int sp = 0; sp < nsplit; sp++) xs += lg[((size_t)sp * split_rows + t) * RROWS + NE];
        gsh[t] = sigm(xs);
    }
    // 10 rounds of a block-wide argmax: per warp redux.sync max + lowest lane, the 16 warp winners (double-buffered
    // smem) compared by every thread (ties: lower index) - one barrier per round
    unsigned key = fkey(x);
    for (int k = 0; k < TOPK; k++) {
        const unsigned M = __reduce_max_sync(0xffffffffu, key);
        const int l = __ffs(__ballot_sync(0xffffffffu, key == M)) - 1;
        if (lane == 0) { ck[(k & 1) * NWE + warp] = M; ci2[(k & 1) * NWE + warp] = warp * 32 + l; }
        __syncthreads();
        unsigned bk = ck[(k & 1) * NWE];
        int bi = ci2[(k & 1) * NWE];
#pragma unroll
        for (int w2 = 1; w2 < NWE; w2++) {
            const unsigned k2 = ck[(k & 1) * NWE + w2];
            if (k2 > bk) { bk = k2; bi = ci2[(k & 1) * NWE + w2]; }  // same key: the lower warp (lower index) wins
        }
        if (bi == e) key = 0u;
        if (e == 0) { wv[k] = kfloat(bk); wi[k] = bi; }
    }
    __syncthreads();
    if (e < 32) {
        const float v = e < TOPK ? __expf(wv[e] - wv[0]) : 0.f;
        float tot = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
        if (e < TOPK) {
            gsel[t * TOPK + e] = wi[e];
            gw[t * TOPK + e] = v / tot;
            if (stats) atomicAdd(stats + wi[e], 1);
        }
    }
}
__device__ unsigned long long g_jobstat[MAXM + 1][2];  // debug FLASH_JOBSTAT: per row count {jobs, calls} of k_jobs
__global__ void __launch_bounds__(NE) k_jobs(int m, const int* __restrict__ gmap, const char* __restrict__ groups,
                                              ColdTab ct, int ndev, const int* __restrict__ gsel,
                                              const float* __restrict__ gw, const float* __restrict__ gsh,
                                              MoeJob* __restrict__ jobs, float* __restrict__ jw, int* __restrict__ njobs,
                                              unsigned* __restrict__ coldcnt, int* __restrict__ jrow = nullptr) { QE_IDLE_PROBE_SITE;
    __shared__ int isel[DECM][TOPK];
    __shared__ float wsel[DECM][TOPK];
    __shared__ int hitm[NE];
    __shared__ float shw[DECM];
    __shared__ int shg[NGRP];
    __shared__ int wtot[NWE];
    constexpr int KSL = DECM + 4;  // padded: thread e reads row e (9-word stride, conflict-free)
    __shared__ __align__(4) signed char ksel[NE][KSL];  // ksel[expert][row] = its top-k slot or -1
    const int e = threadIdx.x, warp = e >> 5, lane = e & 31;
    int gm[NGRP];
#pragma unroll
    for (int g = 0; g < NGRP; g++) gm[g] = gmap[e * NGRP + g];
    hitm[e] = 0;
    for (int i = 0; i < KSL / 4; i++) reinterpret_cast<int*>(ksel[e])[i] = -1;
    if (e < m) shw[e] = gsh[e];
    if (e >= 32 && e < 32 + NGRP) shg[e - 32] = gmap[NE * NGRP + e - 32];
    __syncthreads();
    if (e < m * TOPK) {
        const int tt = e / TOPK, k = e % TOPK;
        const int id = gsel[tt * TOPK + k];
        isel[tt][k] = id;
        wsel[tt][k] = gw[tt * TOPK + k];
        hitm[id] = 1;
        ksel[id][tt] = (signed char)k;
    }
    __syncthreads();
    int c = 0;
    if (hitm[e])
#pragma unroll
        for (int g = 0; g < NGRP; g++) c += gm[g] >= 0;
    int inc = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += n;
    }
    if (lane == 31) wtot[warp] = inc;
    __syncthreads();
    int base = 0, total = 0;
    for (int w = 0; w < NWE; w++) { if (w < warp) base += wtot[w]; total += wtot[w]; }
    auto emit = [&](int ex, int j, bool shared) {
        for (int g = 0; g < NGRP; g++) {
            const int li = shared ? shg[g] : gm[g];
            if (li < 0) continue;
            MoeJob jb = grp_job(groups, li, ndev, ct, coldcnt, gmap, shared ? g : -1);
            jobs[j] = jb;
            int nr = 0;  // grouped MoE (jrow): the rows that picked the expert, in row order, weights compacted
            for (int tt = 0; tt < m; tt++) {
                float w = 0.f;
                bool hit = shared;
                if (shared) w = shw[tt];
                else {
                    const int k = ksel[ex][tt];
                    if (k >= 0) { w = wsel[tt][k]; hit = true; }
                }
                if (!jrow) jw[j * MAXM + tt] = w;
                else if (hit) { jrow[j * (MAXM + 1) + 1 + nr] = tt; jw[j * MAXM + nr] = w; nr++; }
            }
            if (jrow) jrow[j * (MAXM + 1)] = nr;
            j++;
        }
    };
    if (!jrow) {  // dense row weights per job (m <= 8 path): one thread per expert
    if (c) emit(e, base + inc - c, false);
        if (e == 0) {
            int ns = 0;
            for (int g = 0; g < NGRP; g++) ns += shg[g] >= 0;
            // (KEEP: the shared expert's groups go last; k_moe_dn WF 1 / 5 finds its INT8 records as the list tail; FLASH_JOBCHK checks it)
            emit(NE, total, true);
            *njobs = total + ns;
            atomicAdd(&g_jobstat[m][0], (unsigned long long)(total + ns));
            atomicAdd(&g_jobstat[m][1], 1ull);
        }
        return;
    }
    static_assert(DECM <= 32, "k_jobs: the row lists use one warp lane per row");
    // grouped rows: the job records per expert (thread e), then the compacted row lists by one warp per expert
    // (ballot over the m <= 32 rows keeps the row order; the same lists and weights as emit())
    __shared__ int jst[NE + 1], jct[NE + 1], hl[NE + 1], nhit;
    if (e == 0) nhit = 0;
    __syncthreads();
    auto rec = [&](int j, int li, int shg_g = -1) {
        jobs[j] = grp_job(groups, li, ndev, ct, coldcnt, gmap, shg_g);
    };
    if (c) {
        int j = base + inc - c;
        jst[e] = j; jct[e] = c;
#pragma unroll
        for (int g = 0; g < NGRP; g++) if (gm[g] >= 0) rec(j++, gm[g]);
        hl[atomicAdd(&nhit, 1)] = e;  // (order of the list does not matter: each expert writes its own jobs)
    }
    if (e == 0) {
        int ns = 0, j = total;
        // (KEEP: the shared expert's groups go last; k_moe_dn WF 1 / 5 finds its INT8 records as the list tail; FLASH_JOBCHK checks it)
        for (int g = 0; g < NGRP; g++) if (shg[g] >= 0) { rec(j++, shg[g], g); ns++; }
        jst[NE] = total; jct[NE] = ns;
        if (ns) hl[atomicAdd(&nhit, 1)] = NE;
        *njobs = total + ns;
        atomicAdd(&g_jobstat[m][0], (unsigned long long)(total + ns));
        atomicAdd(&g_jobstat[m][1], 1ull);
    }
    __syncthreads();
    for (int h = warp; h < nhit; h += NWE) {
        const int ex = hl[h];
        const bool shared = ex == NE;
        const int tt = lane;
        float w = 0.f;
        bool hit = false;
        if (tt < m) {
            if (shared) { w = shw[tt]; hit = true; }
            else { const int k = ksel[ex][tt]; if (k >= 0) { w = wsel[tt][k]; hit = true; } }
        }
        const unsigned msk = __ballot_sync(0xffffffffu, hit);
        const int nr = __popc(msk), pos = __popc(msk & ((1u << lane) - 1u));
        for (int q = 0; q < jct[ex]; q++) {
            const int j = jst[ex] + q;
            if (hit) { jrow[j * (MAXM + 1) + 1 + pos] = tt; jw[j * MAXM + pos] = w; }
            if (lane == 0) jrow[j * (MAXM + 1)] = nr;
        }
    }
}

// [qfn-bdec4-jobs] k_jobs (grouped rows) on gridDim.x blocks: every block derives the same hit set and job offsets
// (one thread per expert, the same scan), then writes the job records and row lists of its slice of the experts only
// (block b: experts [b * NE / nb, (b + 1) * NE / nb); the shared expert: the last block). Outputs identical to k_jobs
// with jrow (bit-identical job list, rows and weights).
__global__ void __launch_bounds__(NE) k_jobs_p(int m, const int* __restrict__ gmap, const char* __restrict__ groups,
                                                ColdTab ct, int ndev, const int* __restrict__ gsel,
                                                const float* __restrict__ gw, const float* __restrict__ gsh,
                                                MoeJob* __restrict__ jobs, float* __restrict__ jw, int* __restrict__ njobs,
                                                unsigned* __restrict__ coldcnt, int* __restrict__ jrow) { QE_IDLE_PROBE_SITE;
    __shared__ float wsel[DECM][TOPK];
    __shared__ int hitm[NE];
    __shared__ float shw[DECM];
    __shared__ int shg[NGRP];
    __shared__ int wtot[NWE];
    constexpr int KSL = DECM + 4;
    __shared__ __align__(4) signed char ksel[NE][KSL];
    __shared__ int jst[NE + 1], jct[NE + 1], hl[NE + 1], nhit;
    const int e = threadIdx.x, warp = e >> 5, lane = e & 31, nb = gridDim.x, b = blockIdx.x;
    const int e0 = b * NE / nb, e1 = (b + 1) * NE / nb;
    int gm[NGRP];
#pragma unroll
    for (int g = 0; g < NGRP; g++) gm[g] = gmap[e * NGRP + g];
    hitm[e] = 0;
    for (int i = 0; i < KSL / 4; i++) reinterpret_cast<int*>(ksel[e])[i] = -1;
    if (e < m) shw[e] = gsh[e];
    if (e >= 32 && e < 32 + NGRP) shg[e - 32] = gmap[NE * NGRP + e - 32];
    if (e == 0) nhit = 0;
    __syncthreads();
    if (e < m * TOPK) {
        const int tt = e / TOPK, k = e % TOPK;
        const int id = gsel[tt * TOPK + k];
        wsel[tt][k] = gw[tt * TOPK + k];
        hitm[id] = 1;
        ksel[id][tt] = (signed char)k;
    }
    __syncthreads();
    int c = 0;
    if (hitm[e])
#pragma unroll
        for (int g = 0; g < NGRP; g++) c += gm[g] >= 0;
    int inc = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += n;
    }
    if (lane == 31) wtot[warp] = inc;
    __syncthreads();
    int base = 0, total = 0;
    for (int w = 0; w < NWE; w++) { if (w < warp) base += wtot[w]; total += wtot[w]; }
    auto rec = [&](int j, int li, int shg_g = -1) {
        jobs[j] = grp_job(groups, li, ndev, ct, coldcnt, gmap, shg_g);
    };
    if (c && e >= e0 && e < e1) {
        int j = base + inc - c;
        jst[e] = j; jct[e] = c;
#pragma unroll
        for (int g = 0; g < NGRP; g++) if (gm[g] >= 0) rec(j++, gm[g]);
        hl[atomicAdd(&nhit, 1)] = e;
    }
    if (e == 0 && b == nb - 1) {
        int ns = 0, j = total;
        // (KEEP: the shared expert's groups go last; k_moe_dn WF 1 / 5 finds its INT8 records as the list tail; FLASH_JOBCHK checks it)
        for (int g = 0; g < NGRP; g++) if (shg[g] >= 0) { rec(j++, shg[g], g); ns++; }
        jst[NE] = total; jct[NE] = ns;
        if (ns) hl[atomicAdd(&nhit, 1)] = NE;
        *njobs = total + ns;
        atomicAdd(&g_jobstat[m][0], (unsigned long long)(total + ns));
        atomicAdd(&g_jobstat[m][1], 1ull);
    }
    __syncthreads();
    for (int h = warp; h < nhit; h += NWE) {
        const int ex = hl[h];
        const bool shared = ex == NE;
        const int tt = lane;
        float w = 0.f;
        bool hit = false;
        if (tt < m) {
            if (shared) { w = shw[tt]; hit = true; }
            else { const int k = ksel[ex][tt]; if (k >= 0) { w = wsel[tt][k]; hit = true; } }
        }
        const unsigned msk = __ballot_sync(0xffffffffu, hit);
        const int nr = __popc(msk), pos = __popc(msk & ((1u << lane) - 1u));
        for (int q = 0; q < jct[ex]; q++) {
            const int j = jst[ex] + q;
            if (hit) { jrow[j * (MAXM + 1) + 1 + pos] = tt; jw[j * MAXM + pos] = w; }
            if (lane == 0) jrow[j * (MAXM + 1)] = nr;
        }
    }
}

// Router v5 (decode, m <= 8, INT8 router): router GEMV + top-10 + job list in one kernel (was 3 launches:
// gemv_w8 8.0 + k_topk_rows 5.5 + k_jobs 4.8 us per layer at m = 4). GEMV: grid (9 tile quads, 5 K splits) x 16
// warps, warp = (16-row tile, 128-k group); the 4 groups of a split are summed by one warp in gemv_w8_kernel's
// order (its 5 warps x 4 groups, acc += c * sg, then warps 1..4 added in order): logits bit-identical to gemv_w8.
// The last block to finish adds the 5 splits, takes the top-10 of each row with one warp per row (lowest index on
// ties, as k_topk_rows) and builds the jobs (k_jobs).
constexpr int RF_TILES = RROWS / 16, RF_SPLIT = H / 128 / 4;  // QFN 33 / 5, Qwen4-35B 17 / 4
static_assert(RROWS % 16 == 0 && (H / 128) % 4 == 0 && NE <= 512, "k_route_f: tiles / K splits / one thread per expert");
__global__ void __launch_bounds__(512) k_route_f(const uint4* __restrict__ q, const bf16* __restrict__ s,
                                                 const bf16* __restrict__ x, int m, float* __restrict__ part,
                                                 unsigned* __restrict__ cnt, float* __restrict__ lg,
                                                 int* __restrict__ gsel, float* __restrict__ gw, float* __restrict__ gsh,
                                                 int* __restrict__ stats, const int* __restrict__ gmap,
                                                 const char* __restrict__ groups, ColdTab ct, int ndev,
                                                 MoeJob* __restrict__ jobs, float* __restrict__ jw,
                                                 int* __restrict__ njobs, unsigned* __restrict__ coldcnt) { QE_IDLE_PROBE_SITE;
    constexpr int K = H, groupsK = K >> 7;
    __shared__ float cs[16][32][4];
    __shared__ float sgs[16][32][2];
    __shared__ unsigned s_last;
    const int e = threadIdx.x, warp = e >> 5, lane = e & 31;
    const int g = lane >> 2, t = lane & 3;
    {
        const int tile = blockIdx.x * 4 + (warp >> 2), gi = blockIdx.y * 4 + (warp & 3);
        if (tile < RF_TILES) {
            const uint4* qp = q + (size_t)tile * (K >> 5) * 32 + lane;
            const bf16* sp = s + (size_t)tile * groupsK * 16;
            const bool act = g < m;
            const bf16* xr = x + (size_t)(act ? g : 0) * H + 2 * t;
            uint4 w[4];
#pragma unroll
            for (int i = 0; i < 4; i++) w[i] = __ldg(qp + (size_t)(gi * 4 + i) * 32);
            float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const uint32_t ws[4] = {w[i].x, w[i].y, w[i].z, w[i].w};
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int k0 = gi * 128 + (i * 2 + h) * 16;
                    uint32_t a[4];
                    a_from_w8(ws[h * 2], ws[h * 2 + 1], a);
                    // [q35-rfx] x loaded unconditionally (xr is clamped to row 0), the value selected after: the loads
                    // no longer sit behind a branch per k-step (same values)
                    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xr + k0));
                    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xr + k0 + 8));
                    const uint32_t b0 = act ? f2h2(f0.x, f0.y) : 0u, b1 = act ? f2h2(f1.x, f1.y) : 0u;
                    mma16(c, a, b0, b1);
                }
            }
#pragma unroll
            for (int i = 0; i < 4; i++) cs[warp][lane][i] = c[i];
            sgs[warp][lane][0] = __bfloat162float(sp[gi * 16 + g]);
            sgs[warp][lane][1] = __bfloat162float(sp[gi * 16 + g + 8]);
        }
        __syncthreads();
        if (tile < RF_TILES && (warp & 3) == 0) {
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float sg = sgs[warp + j][lane][0], sg8 = sgs[warp + j][lane][1];
                acc[0] += cs[warp + j][lane][0] * sg;
                acc[1] += cs[warp + j][lane][1] * sg;
                acc[2] += cs[warp + j][lane][2] * sg8;
                acc[3] += cs[warp + j][lane][3] * sg8;
            }
            *reinterpret_cast<float4*>(part + (((size_t)blockIdx.y * RF_TILES + tile) * 32 + lane) * 4) =
                make_float4(acc[0], acc[1], acc[2], acc[3]);
        }
    }
    __syncthreads();
    if (e == 0) {
        __threadfence();
        s_last = atomicAdd(cnt, 1u) == gridDim.x * gridDim.y - 1;
    }
    __syncthreads();
    if (!s_last) return;
    // ---- last block: logits, top-10 per row, jobs
    __shared__ float lgs[8][RROWS];
    __shared__ float wsel[8][TOPK];
    __shared__ int hitm[NE];
    __shared__ float shw[8];
    __shared__ int shg[NGRP];
    __shared__ int wtot[16];
    __shared__ __align__(8) signed char ksel[NE][8];
    constexpr bool RF_ALL = NE == 512;  // [qwen4-35b] one thread per expert (QFN); fewer experts: threads e >= NE hold none
    const bool eh = RF_ALL || e < NE;
    int gm[NGRP];
#pragma unroll
    for (int gg = 0; gg < NGRP; gg++) gm[gg] = eh ? gmap[e * NGRP + gg] : -1;
    if (eh) {
        hitm[e] = 0;
        *reinterpret_cast<unsigned long long*>(ksel[e]) = ~0ull;
    }
    if (e >= 32 && e < 32 + NGRP) shg[e - 32] = gmap[NE * NGRP + e - 32];
    constexpr int RF_IT = (RF_TILES * 32 + 511) / 512;
    float4 pv[RF_IT][RF_SPLIT];  // all partial loads in flight at once
#pragma unroll
    for (int u = 0; u < RF_IT; u++) {
        const int it = e + u * 512;
        if (it < RF_TILES * 32)
#pragma unroll
            for (int ks = 0; ks < RF_SPLIT; ks++)
                pv[u][ks] = __ldcg(reinterpret_cast<const float4*>(part + ((size_t)ks * RF_TILES * 32 + it) * 4));
    }
#pragma unroll
    for (int u = 0; u < RF_IT; u++) {
        const int it = e + u * 512;
        if (it >= RF_TILES * 32) continue;
        const int tile = it >> 5, ln = it & 31;
        float4 a = pv[u][0];
#pragma unroll
        for (int ks = 1; ks < RF_SPLIT; ks++) {
            const float4 b = pv[u][ks];
            a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
        }
        const int gg = ln >> 2, tt = ln & 3, n0 = 2 * tt, n1 = 2 * tt + 1, r0 = tile * 16 + gg;
        if (n0 < m) { lgs[n0][r0] = a.x; lgs[n0][r0 + 8] = a.z; lg[(size_t)n0 * RROWS + r0] = a.x; lg[(size_t)n0 * RROWS + r0 + 8] = a.z; }
        if (n1 < m) { lgs[n1][r0] = a.y; lgs[n1][r0 + 8] = a.w; lg[(size_t)n1 * RROWS + r0] = a.y; lg[(size_t)n1 * RROWS + r0 + 8] = a.w; }
    }
    __syncthreads();
    if (warp < m) {  // top-10 of row `warp`: lane holds experts lane + 32 i; 10 rounds of warp max + lowest index
        const int tr = warp;
        unsigned key[NWE];
#pragma unroll
        for (int i = 0; i < NWE; i++) key[i] = fkey(lgs[tr][lane + 32 * i]);
        unsigned lm = key[0];
        int li = 0;
#pragma unroll
        for (int i = 1; i < NWE; i++) if (key[i] > lm) { lm = key[i]; li = i; }
        float myv = 0.f, top = 0.f;
        int myi = 0;
        for (int k = 0; k < TOPK; k++) {
            const unsigned M = __reduce_max_sync(0xffffffffu, lm);
            const unsigned I = __reduce_min_sync(0xffffffffu, lm == M ? (unsigned)(lane + 32 * li) : 0xffffffffu);
            if (k == 0) top = kfloat(M);
            if (lane == k) { myv = kfloat(M); myi = (int)I; }
            if (lane == (int)(I & 31)) {
#pragma unroll
                for (int i = 0; i < NWE; i++) if (i == li) key[i] = 0u;
                lm = key[0]; li = 0;
#pragma unroll
                for (int i = 1; i < NWE; i++) if (key[i] > lm) { lm = key[i]; li = i; }
            }
        }
        const float v = lane < TOPK ? __expf(myv - top) : 0.f;
        float tot = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
        if (lane < TOPK) {
            const float wgt = v / tot;
            gsel[tr * TOPK + lane] = myi;
            gw[tr * TOPK + lane] = wgt;
            wsel[tr][lane] = wgt;
            hitm[myi] = 1;
            ksel[myi][tr] = (signed char)lane;
            if (stats) atomicAdd(stats + myi, 1);
        }
        if (lane == 0) {
            const float sh = sigm(0.f + lgs[tr][NE]);
            gsh[tr] = sh;
            shw[tr] = sh;
        }
    }
    __syncthreads();
    int c = 0;
    if (eh && hitm[e])
#pragma unroll
        for (int gg = 0; gg < NGRP; gg++) c += gm[gg] >= 0;
    int inc = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += n;
    }
    if (lane == 31) wtot[warp] = inc;
    __syncthreads();
    int base = 0, total = 0;
    for (int w2 = 0; w2 < 16; w2++) { if (w2 < warp) base += wtot[w2]; total += wtot[w2]; }
    auto emit = [&](int ex, int j, bool shared) {
        for (int gg = 0; gg < NGRP; gg++) {
            const int li = shared ? shg[gg] : gm[gg];
            if (li < 0) continue;
            MoeJob jb = grp_job(groups, li, ndev, ct, coldcnt, gmap, shared ? gg : -1);
            jobs[j] = jb;
            for (int tt = 0; tt < m; tt++) {
                float w = 0.f;
                if (shared) w = shw[tt];
                else if (ksel[ex][tt] >= 0) w = wsel[tt][ksel[ex][tt]];
                jw[j * MAXM + tt] = w;
            }
            j++;
        }
    };
    if (c) emit(e, base + inc - c, false);
    if (e == 0) {
        int ns = 0;
        for (int gg = 0; gg < NGRP; gg++) ns += shg[gg] >= 0;
        // (KEEP: the shared expert's groups go last; k_moe_dn WF 1 / 5 finds its INT8 records as the list tail; FLASH_JOBCHK checks it)
        emit(NE, total, true);
        *njobs = total + ns;
        *cnt = 0u;
    }
}

#ifdef QE_Q35
// [q35-int6] high bits of an INT6 matrix [N][K] (2-bit fields, 16 per word in column order) -> one uint2 per uint4 of the
// repack_w4 layout (the low words): word x of the uint2 holds the uint4's words 0 (A) / 1 (B), y words 2 / 3; slot n of a
// low word (repack_w4: nibble n) gets its 2 bits at, A: 4 + 2n (n < 4) / 20 + 2 (n - 4), B: {0, 2, 12, 14}[n & 3] + 16 (n >> 2)
// (gemv_h16.cuh xh_dequant_i6, flash_pfq.cuh q_dequant_i6)
__device__ __forceinline__ uint32_t i6_src_hi(const uint32_t* q, int K, int row, int k) {
    return (q[(size_t)row * (K >> 4) + (k >> 4)] >> (2 * (k & 15))) & 3u;
}
__global__ void k_i6_hi(const uint32_t* __restrict__ src, int N, int K, uint2* __restrict__ dst) {
    const size_t u = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (u >= (size_t)N * K / 32) return;
    uint32_t out[2] = {0u, 0u};
    const int chunks = K >> 6;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const size_t idx = 4 * u + j;  // the low word's index (repack_w4_kernel)
        const int lane = (idx >> 2) & 31;
        const size_t chunk_id = idx >> 7;
        const int r = chunk_id / chunks, c = chunk_id % chunks;
        const int g = lane >> 2, t = lane & 3;
        const int k0 = c * 64 + j * 16 + 2 * t, row = r * 16 + g;
        const uint32_t sl[8] = {i6_src_hi(src, K, row, k0), i6_src_hi(src, K, row + 8, k0), i6_src_hi(src, K, row, k0 + 8),
                                i6_src_hi(src, K, row + 8, k0 + 8), i6_src_hi(src, K, row, k0 + 1), i6_src_hi(src, K, row + 8, k0 + 1),
                                i6_src_hi(src, K, row, k0 + 9), i6_src_hi(src, K, row + 8, k0 + 9)};
        constexpr int pb[4] = {0, 2, 12, 14};
        uint32_t o = 0;
#pragma unroll
        for (int n = 0; n < 8; n++) o |= sl[n] << ((j & 1) == 0 ? (n < 4 ? 4 + 2 * n : 20 + 2 * (n - 4)) : pb[n & 3] + 16 * (n >> 2));
        out[j >> 1] |= o;
    }
    dst[u] = make_uint2(out[0], out[1]);
}
#endif
// [q35-nf4] WF 2 / 3: the NF4 pair table in shared memory (built by the block; nullptr / no code for the other formats)
#define QE_NF4_TABLE_NOSYNC                     \
    uint32_t* nf4t = nullptr;                   \
    if constexpr (WF == 2 || WF == 3) {        \
        __shared__ uint32_t nf4t_s[256];        \
        nf4_table_init(nf4t_s);                 \
        nf4t = nf4t_s;                          \
    }                                           \
    (void)nf4t
#define QE_NF4_TABLE      \
    QE_NF4_TABLE_NOSYNC;  \
    if constexpr (WF == 2 || WF == 3) __syncthreads()
// gate_up of every job: one block per (16-row tile of the group's 256 GLU-interleaved rows, job), 4 warps split
// K = 2560; NT 8-token tiles. Epilogue: act = silu(gate) * up * jw[job][t] -> XH acth[job][t][128]. H16 numerics.
template <int NT, int WF = 0>  // WF: weight format (xh_dequant_w; 1 = NF4, QE_Q35 "nf4" checkpoints)
// [qfn-moedec-ld] min blocks per SM: same code, a ptxas schedule that is faster (mb_moedec 49 jobs: gu 22.2 -> 22.0 us,
// dn 15.5 -> 13.3 us; any min-blocks bound gives the dn schedule); bit-identical. NT = 1 only (the default m <= 8 path):
__device__ int g_moe_dn_1w = 0;

// NT 2..4 (FLASH_MOE_G=0, FX gate config) keep their master registers, no spills (review L3 / L4)
// [q35-int6-rev M1] WF 4 (INT6, + 16 registers of preloaded high words): 8 blocks capped it at 64 registers with an 8 B
// spill; 5 blocks = 90 registers, no spill (mb_i6dec pair 49 jobs m 1 41.2 -> 40.3 us, m 4 42.6 -> 41.4, 66 jobs level;
// 7 / 6 blocks lose at 66 jobs)
__global__ void __launch_bounds__(128, NT == 1 ? (WF == 4 ? 5 : 8) : 0) k_moe_gu(const MoeJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                const float* __restrict__ jw, const __half* __restrict__ x,
                                                __half* __restrict__ acth, int m) { QE_IDLE_PROBE_SITE;
    const int job = blockIdx.y;
    if (job >= *njobs) return;
    const MoeJob jb = jobs[job];
    const int r = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarps = 4;
    const int g = lane >> 2, t4 = lane & 3;
    constexpr int groups = H >> 7, chunks = (H >> 6) * (Bits / 4), NW = Bits / 2;  // weight uint4 per 128-k group
    const int gb = warp * groups / nwarps;  // this warp's 128-k groups, as GW-wide chunk runs
    const uint4* qp = jb.gq + (size_t)r * chunks * 32 + lane;
    const void* sp = jb.gs;
    const uint4* xr[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) {
        const int tok = 8 * j + g < m ? 8 * j + g : 0;
        xr[j] = reinterpret_cast<const uint4*>(x + (size_t)tok * H + t4 * 16);
    }
    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    if (job_s8<WF>(jb.gq)) {  // [q35-nf4] INT8 shared-expert record (W8 layout; weights loaded per group)
        const uint4* q8 = job_untag(jb.gq) + (size_t)r * (H / 32) * 32 + lane;
        const bf16* s8 = reinterpret_cast<const bf16*>(jb.gs) + (size_t)r * groups * 16;
        // the next group's 4 uint4 + scales in flight while this one computes (a dependent load per chunk made the
        // shared-expert blocks the kernel's tail)
        uint4 nw[4];
        bf16 ns0 = bf16(0.f), ns8 = bf16(0.f);
        if (gb < ge) {
#pragma unroll
            for (int i = 0; i < 4; i++) nw[i] = __ldg(q8 + (size_t)(4 * gb + i) * 32);
            ns0 = s8[gb * 16 + g]; ns8 = s8[gb * 16 + g + 8];
        }
        for (int gi = gb; gi < ge; gi++) {
            const uint4 cw[4] = {nw[0], nw[1], nw[2], nw[3]};
            const float sg = __bfloat162float(ns0) * (16.f * kXhScale);
            const float sg8 = __bfloat162float(ns8) * (16.f * kXhScale);
            if (gi + 1 < ge) {
#pragma unroll
                for (int i = 0; i < 4; i++) nw[i] = __ldg(q8 + (size_t)(4 * (gi + 1) + i) * 32);
                ns0 = s8[(gi + 1) * 16 + g]; ns8 = s8[(gi + 1) * 16 + g + 8];
            }
#pragma unroll
            for (int c = 0; c < 2; c++) {
                const int ch = 2 * gi + c;
                const uint4 wa = cw[2 * c], wb = cw[2 * c + 1];
                uint32_t hacc[NT][2];
                uint4 b0[NT], b1[NT];
#pragma unroll
                for (int j = 0; j < NT; j++) { hacc[j][0] = hacc[j][1] = 0u; b0[j] = xr[j][(size_t)ch * 8]; b1[j] = xr[j][(size_t)ch * 8 + 1]; }
                const uint32_t w8[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    uint32_t a[4];
                    xh_dequant_w8(w8[2 * q], w8[2 * q + 1], a);
#pragma unroll
                    for (int j = 0; j < NT; j++) {
                        const uint4& bb = (q >> 1) ? b1[j] : b0[j];
                        xh_mma(hacc[j], a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                    }
                }
#pragma unroll
                for (int j = 0; j < NT; j++) xh_flush(acc[j], hacc[j], sg, sg8);
            }
        }
    } else {
    // all of the warp's weights and scales first (5 groups): one memory round trip, which matters for cold groups
    // read over PCIe from host memory
    constexpr int GW = groups / 4;
    uint4 wv[GW][2];
    uint2 hv[GW][2];  // [q35-int6] WF 4: the high-bit words of wv (same index in the group's gate_up high plane)
    float sgv[GW][2];
#pragma unroll
    for (int a2 = 0; a2 < GW; a2++) {
        const int gi = gb + a2;
        wv[a2][0] = __ldg(qp + (size_t)(2 * gi) * 32);
        wv[a2][1] = __ldg(qp + (size_t)(2 * gi + 1) * 32);
        if constexpr (WF == 4) {
            const uint2* hp = reinterpret_cast<const uint2*>(reinterpret_cast<const char*>(jb.gq) + I6_GH_OFF) + (size_t)r * chunks * 32 + lane;
            hv[a2][0] = __ldg(hp + (size_t)(2 * gi) * 32);
            hv[a2][1] = __ldg(hp + (size_t)(2 * gi + 1) * 32);
        } else {
            hv[a2][0] = hv[a2][1] = make_uint2(0u, 0u);
        }
        sgv[a2][0] = __half2float(sp[gi * 16 + g]) * (kXhScale * wf_scale<WF>());
        sgv[a2][1] = __half2float(sp[gi * 16 + g + 8]) * (kXhScale * wf_scale<WF>());
    }
    QE_NF4_TABLE;
#pragma unroll
    for (int a2 = 0; a2 < GW; a2++) {
        const int gi = gb + a2;
        const float sg = sgv[a2][0], sg8 = sgv[a2][1];
        if constexpr (Bits == 4) {
#pragma unroll
        for (int c = 0; c < 2; c++) {
            const int ch = 2 * gi + c;
            const uint4 wc = c ? w1 : w0;
            const uint2 hc = c ? hv[a2][1] : hv[a2][0];
            uint32_t hacc[NT][2];
            uint4 b0[NT], b1[NT];
#pragma unroll
            for (int j = 0; j < NT; j++) { hacc[j][0] = hacc[j][1] = 0u; b0[j] = xr[j][(size_t)ch * 8]; b1[j] = xr[j][(size_t)ch * 8 + 1]; }
            const uint32_t words[4] = {wc.x, wc.y, wc.z, wc.w};
#pragma unroll
            for (int q = 0; q < 4; q++) {
                uint32_t a[4];
                xh_dequant_wh<WF>(words[q], hc, a, nf4t, q);
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    hacc[j][0] = hacc[j][1] = 0u;
                    b0[j] = xr[j][(size_t)chunk * 8];
                    b1[j] = xr[j][(size_t)chunk * 8 + 1];
                }
                const uint32_t words[4] = {wc.x, wc.y, wc.z, wc.w};
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    uint32_t a[4];
                    xh_dequant(words[q], a);
#pragma unroll
                    for (int j = 0; j < NT; j++) {
                        const uint4& bb = (q >> 1) ? b1[j] : b0[j];
                        xh_mma(hacc[j], a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                    }
                }
#pragma unroll
                for (int j = 0; j < NT; j++) xh_flush(acc[j], hacc[j], sg, sg8);
            }
        } else {
            uint4 b0[2][NT], b1[2][NT];
#pragma unroll
            for (int ch = 0; ch < 2; ch++) {
                const int chunk = 2 * gi + ch;
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    b0[ch][j] = xr[j][(size_t)chunk * 8];
                    b1[ch][j] = xr[j][(size_t)chunk * 8 + 1];
                }
            }
            w8_group_acc<NT>(NT, wv[a2], &b0[0][0], &b1[0][0], &acc[0][0], sg, sg8);
        }
    }
    }
    __shared__ float red[4][NT][32][4];
#pragma unroll
    for (int j = 0; j < NT; j++)
#pragma unroll
        for (int i = 0; i < 4; i++) red[warp][j][lane][i] = acc[j][i];
    __syncthreads();
    if (warp != 0) return;
    __half* ab = acth + (size_t)job * MAXM * GRP;
    const int col = r * 8 + g;
#pragma unroll
    for (int j = 0; j < NT; j++) {
        for (int w2 = 1; w2 < nwarps; w2++)
#pragma unroll
            for (int i = 0; i < 4; i++) acc[j][i] += red[w2][j][lane][i];
        const int n0 = 8 * j + 2 * t4, n1 = n0 + 1;
        if (n0 < m) store_xh(ab + (size_t)n0 * GRP, col, silu(acc[j][0]) * acc[j][2] * jw[job * MAXM + n0]);
        if (n1 < m) store_xh(ab + (size_t)n1 * GRP, col, silu(acc[j][1]) * acc[j][3] * jw[job * MAXM + n1]);
    }
}
// decode MoE down sums in exact fixed point ([qfn-boot-det] M1): every job's per-row term (h x sg, as xh_flush) is
// rounded once to a multiple of 2^-30 and added as an integer, so the sum of a row is independent of the job order and of
// how the jobs are split over warps (the job list is the union of all rows' experts); one conversion back at the end
// nf: t x 0 summed = 0 while every term is finite, NaN after an inf / NaN term (the integer sums would hide it as a
// finite value): the kernels poison their outputs with it, so the non-finite guards still see a fault
__device__ __forceinline__ void xh_flush_fx(long long acc[4], uint32_t h[2], float sg, float sg8, float& nf) {
    const float2 lo = __half22float2(*reinterpret_cast<__half2*>(&h[0]));
    const float2 hi = __half22float2(*reinterpret_cast<__half2*>(&h[1]));
    const float t0 = lo.x * sg, t1 = lo.y * sg, t2 = hi.x * sg8, t3 = hi.y * sg8;
    acc[0] += __float2ll_rn(t0 * kDnFx);
    acc[1] += __float2ll_rn(t1 * kDnFx);
    acc[2] += __float2ll_rn(t2 * kDnFx);
    acc[3] += __float2ll_rn(t3 * kDnFx);
    nf += ((t0 * 0.f + t1 * 0.f) + (t2 * 0.f + t3 * 0.f));
    h[0] = h[1] = 0u;
}
template <bool FX, typename A>
__device__ __forceinline__ void dn_flush(A acc[4], uint32_t h[2], float sg, float sg8, float& nf) {
    if constexpr (FX) xh_flush_fx(acc, h, sg, sg8, nf);
    else xh_flush(acc, h, sg, sg8);
}
template <bool FX, class Acc>
__device__ __forceinline__ void dn_add(Acc& acc, float term, float& nf) {
    if constexpr (FX) { acc += __float2ll_rn(term * kDnFx); nf += term * 0.f; }
    else acc += term;
}
// down of all jobs as ONE GEMV: N = 2560, K = 128 x njobs (job j's K slice = its 128 activations, already weighted).
// One block per 16-row tile, 8 warps split the jobs; partial sums -> part[t][2560] directly.
// debug FLASH_MOE_DN_1W=1: warp 0 sums every job in list order (a row's sum independent of the other rows' jobs)
// FX ([qfn-boot-det] M1, FLASH_ATTN_CHUNK=1 = full batch invariance): exact fixed-point sums (xh_flush_fx); FX = false:
// float sums, the default (a row's sum then depends on how the job list falls on the 8 warps)
// PUSH ([q35-fzar], NT = 1): the finished tile also goes to the peers' fused all-reduce words (fz_push_tile)
// [q35-kf] k_moe_dn WF 1 / 5: routed jobs and the INT8 shared-expert records (the list's tail) in two loops (QE_DN_SPLIT=0 at
// build time: the mixed per-job loop)
#ifndef QE_DN_SPLIT
#define QE_DN_SPLIT 1
#endif
constexpr bool kDnSplit = QE_DN_SPLIT != 0;
template <int NT, bool FX = false, bool PUSH = false, int WF = 0>
__global__ void __launch_bounds__(256, NT == 1 ? 2 : 0) k_moe_dn(const MoeJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                const __half* __restrict__ acth, float* __restrict__ part, int m,
                                                const FzAr fz = FzAr()) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarps = 8;
    const int g = lane >> 2, t4 = lane & 3;
    const int nj = *njobs;
    const int nwj = g_moe_dn_1w ? 1 : nwarps;
    const int jb0 = warp < nwj ? warp * nj / nwj : 0, jb1 = warp < nwj ? (warp + 1) * nj / nwj : 0;
    using Acc = typename std::conditional<FX, long long, float>::type;
    Acc acc[NT][4];
    __shared__ float nfb;
    float nf = 0.f;
    if (FX && threadIdx.x == 0) nfb = 0.f;
    QE_NF4_TABLE_NOSYNC;
    if (FX || WF == 2 || WF == 3) __syncthreads();
    Acc acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0;
    if constexpr (kDnSplit && wf_has_rec(WF) && WF != 4) {  // (INT6 keeps the mixed loop below: its routed words need the high-bit plane)
    // [q35-kf] the INT8 shared-expert records are the tail of the job list (every job builder emits the shared expert's
    // groups last; FLASH_JOBCHK=1 checks it per launch, k_jobtail in flash.cu): the warp's routed jobs run a pipeline without the per-job format branch (no record registers), then
    // its records; same jobs in the same order with the same arithmetic as the mixed loop below (bit-identical)
    int rs = jb1;
    while (rs > jb0 && job_s8<WF>(jobs[rs - 1].gq)) rs--;
    uint4 nw0 = make_uint4(0, 0, 0, 0), nw1 = nw0;
    float ns0 = 0.f, ns8 = 0.f;
    if (jb0 < rs) {
        const MoeJob jb = jobs[jb0];
        const uint4* qp = jb.dq + (size_t)r * NW * 32 + lane;
#pragma unroll
        for (int q = 0; q < NW; q++) nw[q] = __ldg(qp + (size_t)q * 32);
        ns0 = moe_scale<Bits>(jb.ds, (size_t)r * 16 + g) * kXhScale;
        ns8 = moe_scale<Bits>(jb.ds, (size_t)r * 16 + g + 8) * kXhScale;
    }
    for (int jj = jb0; jj < rs; jj++) {
        const uint4 w0 = nw0, w1 = nw1;
        const float sg = ns0, sg8 = ns8;
        if (jj + 1 < rs) {
            const MoeJob jn = jobs[jj + 1];
            const uint4* qn = jn.dq + (size_t)r * NW * 32 + lane;
#pragma unroll
            for (int q = 0; q < NW; q++) nw[q] = __ldg(qn + (size_t)q * 32);
            ns0 = moe_scale<Bits>(jn.ds, (size_t)r * 16 + g) * kXhScale;
            ns8 = moe_scale<Bits>(jn.ds, (size_t)r * 16 + g + 8) * kXhScale;
        }
        if constexpr (Bits == 4) {
#pragma unroll
        for (int c = 0; c < 2; c++) {
            const uint4 wc = c ? w1 : w0;
            uint32_t hacc[NT][2];
            uint4 b0[NT], b1[NT];
#pragma unroll
            for (int j = 0; j < NT; j++) {
                const int tok = 8 * j + g < m ? 8 * j + g : 0;
                const uint4* xr = reinterpret_cast<const uint4*>(acth + ((size_t)jj * MAXM + tok) * GRP + t4 * 16);
                hacc[j][0] = hacc[j][1] = 0u;
                b0[j] = xr[c * 8];
                b1[j] = xr[c * 8 + 1];
            }
            const uint32_t words[4] = {wc.x, wc.y, wc.z, wc.w};
#pragma unroll
            for (int q = 0; q < 4; q++) {
                uint32_t a[4];
                xh_dequant_w<WF>(words[q], a, nf4t, q);
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    const int tok = 8 * j + g < m ? 8 * j + g : 0;
                    const uint4* xr = reinterpret_cast<const uint4*>(acth + ((size_t)jj * MAXM + tok) * GRP + t4 * 16);
                    hacc[j][0] = hacc[j][1] = 0u;
                    b0[j] = xr[c * 8];
                    b1[j] = xr[c * 8 + 1];
                }
                const uint32_t words[4] = {wc.x, wc.y, wc.z, wc.w};
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    uint32_t a[4];
                    xh_dequant(words[q], a);
#pragma unroll
                    for (int j = 0; j < NT; j++) {
                        const uint4& bb = (q >> 1) ? b1[j] : b0[j];
                        xh_mma(hacc[j], a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                    }
                }
#pragma unroll
                for (int j = 0; j < NT; j++) dn_flush<FX>(acc[j], hacc[j], sg, sg8, nf);
            }
        } else {
            uint4 b0[2][NT], b1[2][NT];
#pragma unroll
            for (int c = 0; c < 2; c++)
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    const int tok = 8 * j + g < m ? 8 * j + g : 0;
                    const uint4* xr = reinterpret_cast<const uint4*>(acth + ((size_t)jj * MAXM + tok) * GRP + t4 * 16);
                    b0[c][j] = xr[c * 8];
                    b1[c][j] = xr[c * 8 + 1];
                }
            if constexpr (FX) {
                float term[NT][4] = {};
                w8_group_acc<NT>(NT, w, &b0[0][0], &b1[0][0], &term[0][0], sg, sg8);
#pragma unroll
                for (int j = 0; j < NT; j++)
#pragma unroll
                    for (int i = 0; i < 4; i++) dn_add<true>(acc[j][i], term[j][i], nf);
            } else {
                w8_group_acc<NT>(NT, w, &b0[0][0], &b1[0][0], &acc[0][0], sg, sg8);
            }
        }
    }
    for (int jj = rs; jj < jb1; jj++) {  // records (<= NGRP per list)
        const MoeJob jr = jobs[jj];
        const uint4* q8n = jr.dq + (size_t)r * 4 * 32 + lane;
        const uint4 cw[4] = {__ldg(q8n), __ldg(q8n + 32), __ldg(q8n + 64), __ldg(q8n + 96)};
        const bf16* s8n = reinterpret_cast<const bf16*>(jr.ds);
        const float tg = __bfloat162float(s8n[r * 16 + g]) * (16.f * kXhScale), tg8 = __bfloat162float(s8n[r * 16 + g + 8]) * (16.f * kXhScale);
#pragma unroll
        for (int c = 0; c < 2; c++) {
            const uint4 wa = cw[2 * c], wb = cw[2 * c + 1];
            uint32_t hacc[NT][2];
            uint4 b0[NT], b1[NT];
#pragma unroll
            for (int j = 0; j < NT; j++) {
                const int tok = 8 * j + g < m ? 8 * j + g : 0;
                const uint4* xr = reinterpret_cast<const uint4*>(acth + ((size_t)jj * MAXM + tok) * GRP + t4 * 16);
                hacc[j][0] = hacc[j][1] = 0u;
                b0[j] = xr[c * 8];
                b1[j] = xr[c * 8 + 1];
            }
            const uint32_t w8[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
            for (int q = 0; q < 4; q++) {
                uint32_t a[4];
                xh_dequant_w8(w8[2 * q], w8[2 * q + 1], a);
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    const uint4& bb = (q >> 1) ? b1[j] : b0[j];
                    xh_mma(hacc[j], a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                }
            }
#pragma unroll
            for (int j = 0; j < NT; j++) dn_flush<FX>(acc[j], hacc[j], tg, tg8, nf);
        }
    }
    } else {
    // software pipeline over the jobs: the next job's weights / scales are loaded while this one computes
    uint4 nw0 = make_uint4(0, 0, 0, 0), nw1 = nw0;
    float ns0 = 0.f, ns8 = 0.f;
    bool nq8 = false;  // [q35-nf4] the next job is an INT8 shared-expert record (WF 1): nw0, nw1, nx2, nx3 its 4 uint4
    uint4 nx2 = nw0, nx3 = nw0;
    uint2 nh0 = make_uint2(0u, 0u), nh1 = nh0;  // [q35-int6] WF 4: the high-bit words of nw0 / nw1
    if (jb0 < jb1) {
        const MoeJob jb = jobs[jb0];
        nq8 = job_s8<WF>(jb.gq);
        if (nq8) {
            const uint4* q8n = jb.dq + (size_t)r * 4 * 32 + lane;
            nw0 = __ldg(q8n); nw1 = __ldg(q8n + 32); nx2 = __ldg(q8n + 64); nx3 = __ldg(q8n + 96);
            const bf16* s8n = reinterpret_cast<const bf16*>(jb.ds);
            ns0 = __bfloat162float(s8n[r * 16 + g]) * (16.f * kXhScale); ns8 = __bfloat162float(s8n[r * 16 + g + 8]) * (16.f * kXhScale);
        } else {
        const uint4* qp = jb.dq + (size_t)r * 2 * 32 + lane;
        nw0 = __ldg(qp); nw1 = __ldg(qp + 32);
        if constexpr (WF == 4) {
            const uint2* hp = reinterpret_cast<const uint2*>(reinterpret_cast<const char*>(jb.dq) + I6_DH_OFF) + (size_t)r * 2 * 32 + lane;
            nh0 = __ldg(hp); nh1 = __ldg(hp + 32);
        }
        ns0 = __half2float(jb.ds[r * 16 + g]) * (kXhScale * wf_scale<WF>()); ns8 = __half2float(jb.ds[r * 16 + g + 8]) * (kXhScale * wf_scale<WF>());
        }
    }
    for (int jj = jb0; jj < jb1; jj++) {
        const uint4 w0 = nw0, w1 = nw1, x2 = nx2, x3 = nx3;
        const uint2 h0 = nh0, h1 = nh1;
        const float sg = ns0, sg8 = ns8;
        const bool q8 = nq8;
        if (jj + 1 < jb1) {
            const MoeJob jn = jobs[jj + 1];
            const uint4* qn = jn.dq + (size_t)r * 2 * 32 + lane;
            nq8 = job_s8<WF>(jn.gq);
            if (nq8) {  // [q35-nf4] INT8 record: its W8 down tile (4 uint4 per lane), bf16 scales x 16
                const uint4* q8n = jn.dq + (size_t)r * 4 * 32 + lane;
                nw0 = __ldg(q8n); nw1 = __ldg(q8n + 32); nx2 = __ldg(q8n + 64); nx3 = __ldg(q8n + 96);
                const bf16* s8n = reinterpret_cast<const bf16*>(jn.ds);
                ns0 = __bfloat162float(s8n[r * 16 + g]) * (16.f * kXhScale); ns8 = __bfloat162float(s8n[r * 16 + g + 8]) * (16.f * kXhScale);
            } else {
            nw0 = __ldg(qn); nw1 = __ldg(qn + 32);
            if constexpr (WF == 4) {
                const uint2* hn = reinterpret_cast<const uint2*>(reinterpret_cast<const char*>(jn.dq) + I6_DH_OFF) + (size_t)r * 2 * 32 + lane;
                nh0 = __ldg(hn); nh1 = __ldg(hn + 32);
            }
            ns0 = __half2float(jn.ds[r * 16 + g]) * (kXhScale * wf_scale<WF>()); ns8 = __half2float(jn.ds[r * 16 + g + 8]) * (kXhScale * wf_scale<WF>());
            }
        }
        if (q8) {  // [q35-nf4] INT8 shared-expert record (weights / scales prefetched as above)
            const float tg = sg, tg8 = sg8;
            const uint4 cw[4] = {w0, w1, x2, x3};
#pragma unroll
            for (int c = 0; c < 2; c++) {
                const uint4 wa = cw[2 * c], wb = cw[2 * c + 1];
                uint32_t hacc[NT][2];
                uint4 b0[NT], b1[NT];
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    const int tok = 8 * j + g < m ? 8 * j + g : 0;
                    const uint4* xr = reinterpret_cast<const uint4*>(acth + ((size_t)jj * MAXM + tok) * GRP + t4 * 16);
                    hacc[j][0] = hacc[j][1] = 0u;
                    b0[j] = xr[c * 8];
                    b1[j] = xr[c * 8 + 1];
                }
                const uint32_t w8[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    uint32_t a[4];
                    xh_dequant_w8(w8[2 * q], w8[2 * q + 1], a);
#pragma unroll
                    for (int j = 0; j < NT; j++) {
                        const uint4& bb = (q >> 1) ? b1[j] : b0[j];
                        xh_mma(hacc[j], a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                    }
                }
#pragma unroll
                for (int j = 0; j < NT; j++) dn_flush<FX>(acc[j], hacc[j], tg, tg8, nf);
            }
            continue;
        }
#pragma unroll
        for (int c = 0; c < 2; c++) {
            const uint4 wc = c ? w1 : w0;
            const uint2 hc = c ? h1 : h0;
            uint32_t hacc[NT][2];
            uint4 b0[NT], b1[NT];
#pragma unroll
            for (int j = 0; j < NT; j++) {
                const int tok = 8 * j + g < m ? 8 * j + g : 0;
                const uint4* xr = reinterpret_cast<const uint4*>(acth + ((size_t)jj * MAXM + tok) * GRP + t4 * 16);
                hacc[j][0] = hacc[j][1] = 0u;
                b0[j] = xr[c * 8];
                b1[j] = xr[c * 8 + 1];
            }
            const uint32_t words[4] = {wc.x, wc.y, wc.z, wc.w};
#pragma unroll
            for (int q = 0; q < 4; q++) {
                uint32_t a[4];
                xh_dequant_wh<WF>(words[q], hc, a, nf4t, q);
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    const uint4& bb = (q >> 1) ? b1[j] : b0[j];
                    xh_mma(hacc[j], a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                }
            }
#pragma unroll
            for (int j = 0; j < NT; j++) dn_flush<FX>(acc[j], hacc[j], sg, sg8, nf);
        }
    }
    }
    __shared__ Acc red[8][NT][32][4];
    if (FX && nf != 0.f) nfb = nf;
#pragma unroll
    for (int j = 0; j < NT; j++)
#pragma unroll
        for (int i = 0; i < 4; i++) red[warp][j][lane][i] = acc[j][i];
    __syncthreads();
    if (warp != 0) {
        if constexpr (PUSH && NT == 1) { if (fz.tail) fz_tail(fz, m); else if (fz.sig) fz_signal(fz); }  // [q35-arl] / [q35-ear]
        return;
    }
    const int row0 = r * 16;
#pragma unroll
    for (int j = 0; j < NT; j++) {
        for (int w2 = 1; w2 < nwarps; w2++)
#pragma unroll
            for (int i = 0; i < 4; i++) acc[j][i] += red[w2][j][lane][i];
        const int n0 = 8 * j + 2 * t4, n1 = n0 + 1;
        const float pz = FX ? nfb : 0.f;  // NaN after a non-finite term in this block, else 0
        if (n0 < m) { part[(size_t)n0 * H + row0 + g] = dn_out(acc[j][0]) + pz; part[(size_t)n0 * H + row0 + g + 8] = dn_out(acc[j][2]) + pz; }
        if (n1 < m) { part[(size_t)n1 * H + row0 + g] = dn_out(acc[j][1]) + pz; part[(size_t)n1 * H + row0 + g + 8] = dn_out(acc[j][3]) + pz; }
        if constexpr (PUSH && NT == 1)
            if (!fz.tail && !fz.sig) fz_push_tile(fz, r, m, dn_out(acc[j][0]) + pz, dn_out(acc[j][1]) + pz, dn_out(acc[j][2]) + pz, dn_out(acc[j][3]) + pz);
    }
    if constexpr (PUSH && NT == 1) { if (fz.tail) fz_tail(fz, m); else if (fz.sig) fz_signal(fz); }  // [q35-arl] / [q35-ear]
}

#ifdef QE_Q35
__device__ __forceinline__ int ld_nc_opaque(const int* p) {  // [q35-gug-spill] a load the compiler cannot hoist or CSE
    int v;
    asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
#endif
// Grouped MoE for batched steps (m > 8): a job computes only the rows that picked its expert (jrow[job] = {count,
// rows...}), in 8-row tiles (up to 4, the tiles past the count skipped), instead of all m rows with zero weights.
// acth[job][slot][128] holds the job's rows compacted (slot = index in its row list). Per row the arithmetic is the
// same as k_moe_gu / k_moe_dn (same k order, same per-chunk fp16 sums and fp32 flushes, jobs in list order; a skipped
// job added +0 there), so with FLASH_MOE_DN_1W=1 a row's result does not depend on the other rows.
template <int WF = 0>
__global__ void __launch_bounds__(128) k_moe_gu_g(const MoeJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                  const int* __restrict__ jrow, const float* __restrict__ jw,
                                                  const __half* __restrict__ x, __half* __restrict__ acth) { QE_IDLE_PROBE_SITE;
    constexpr int NT = 4;
    QE_NF4_TABLE;
#ifdef QE_Q35
    // [q35-gug-spill] the job count re-read per loop test (opaque load, not hoisted): held across the job body it was
    // the kernel's one spilled register (H 2048: 96 regs, 8 B stack); QFN (H 2560) does not spill and keeps the held form
    for (int job = blockIdx.y; job < ld_nc_opaque(njobs); job += gridDim.y) {  // grid y below the job bound: blocks loop
#else
    const int nj = *njobs;
    for (int job = blockIdx.y; job < nj; job += gridDim.y) {  // grid y below the job bound: blocks loop
#endif
    const MoeJob jb = jobs[job];
    const int* rl = jrow + job * (MAXM + 1);
    const int cnt = rl[0], nt = (cnt + 7) >> 3;
    const int r = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarps = 4;
    const int g = lane >> 2, t4 = lane & 3;
    constexpr int groups = H >> 7, chunks = (H >> 6) * (Bits / 4), NW = Bits / 2;
    const int gb = warp * groups / nwarps;
    const uint4* qp = jb.gq + (size_t)r * chunks * 32 + lane;
    const void* sp = jb.gs;
    const uint4* xr[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) {
        const int sl = 8 * j + g;
        const int tok = sl < cnt ? rl[1 + sl] : rl[1];
        xr[j] = reinterpret_cast<const uint4*>(x + (size_t)tok * H + t4 * 16);
    }
    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    if (job_s8<WF>(jb.gq)) {  // [q35-nf4] INT8 shared-expert record (as k_moe_gu)
        const uint4* q8 = job_untag(jb.gq) + (size_t)r * (H / 32) * 32 + lane;
        const bf16* s8 = reinterpret_cast<const bf16*>(jb.gs) + (size_t)r * groups * 16;
        const int ge = (warp + 1) * groups / nwarps;
        // the next group's 4 uint4 + scales in flight while this one computes (a dependent load per chunk made the
        // shared-expert blocks the kernel's tail)
        uint4 nw[4];
        bf16 ns0 = bf16(0.f), ns8 = bf16(0.f);
        if (gb < ge) {
#pragma unroll
            for (int i = 0; i < 4; i++) nw[i] = __ldg(q8 + (size_t)(4 * gb + i) * 32);
            ns0 = s8[gb * 16 + g]; ns8 = s8[gb * 16 + g + 8];
        }
#pragma unroll 1
        for (int gi = gb; gi < ge; gi++) {
            const uint4 cw[4] = {nw[0], nw[1], nw[2], nw[3]};
            const float sg = __bfloat162float(ns0) * (16.f * kXhScale);
            const float sg8 = __bfloat162float(ns8) * (16.f * kXhScale);
            if (gi + 1 < ge) {
#pragma unroll
                for (int i = 0; i < 4; i++) nw[i] = __ldg(q8 + (size_t)(4 * (gi + 1) + i) * 32);
                ns0 = s8[(gi + 1) * 16 + g]; ns8 = s8[(gi + 1) * 16 + g + 8];
            }
#pragma unroll
            for (int c = 0; c < 2; c++) {
                const int ch = 2 * gi + c;
                const uint4 wa = cw[2 * c], wb = cw[2 * c + 1];
                uint32_t hacc[NT][2];
                uint4 b0[NT], b1[NT];
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    hacc[j][0] = hacc[j][1] = 0u;
                    if (j < nt) { b0[j] = xr[j][(size_t)ch * 8]; b1[j] = xr[j][(size_t)ch * 8 + 1]; }
                }
                const uint32_t w8[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    uint32_t a[4];
                    xh_dequant_w8(w8[2 * q], w8[2 * q + 1], a);
#pragma unroll
                    for (int j = 0; j < NT; j++)
                        if (j < nt) {
                            const uint4& bb = (q >> 1) ? b1[j] : b0[j];
                            xh_mma(hacc[j], a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                        }
                }
#pragma unroll
                for (int j = 0; j < NT; j++) if (j < nt) xh_flush(acc[j], hacc[j], sg, sg8);
            }
        }
    } else {
    constexpr int GW = groups / 4;
    uint4 wv[GW][2];
    uint2 hv[GW][2];  // [q35-int6] WF 4: the high-bit words of wv (same index in the group's gate_up high plane)
    float sgv[GW][2];
#pragma unroll
    for (int a2 = 0; a2 < GW; a2++) {
        const int gi = gb + a2;
        wv[a2][0] = __ldg(qp + (size_t)(2 * gi) * 32);
        wv[a2][1] = __ldg(qp + (size_t)(2 * gi + 1) * 32);
        if constexpr (WF == 4) {
            const uint2* hp = reinterpret_cast<const uint2*>(reinterpret_cast<const char*>(jb.gq) + I6_GH_OFF) + (size_t)r * chunks * 32 + lane;
            hv[a2][0] = __ldg(hp + (size_t)(2 * gi) * 32);
            hv[a2][1] = __ldg(hp + (size_t)(2 * gi + 1) * 32);
        } else {
            hv[a2][0] = hv[a2][1] = make_uint2(0u, 0u);
        }
        sgv[a2][0] = __half2float(sp[gi * 16 + g]) * (kXhScale * wf_scale<WF>());
        sgv[a2][1] = __half2float(sp[gi * 16 + g + 8]) * (kXhScale * wf_scale<WF>());
    }
#pragma unroll
    for (int a2 = 0; a2 < GW; a2++) {
        const int gi = gb + a2;
        const float sg = sgv[a2][0], sg8 = sgv[a2][1];
        if constexpr (Bits == 4) {
#pragma unroll
        for (int c = 0; c < 2; c++) {
            const int ch = 2 * gi + c;
            const uint4 wc = c ? w1 : w0;
            const uint2 hc = c ? hv[a2][1] : hv[a2][0];
            uint32_t hacc[NT][2];
            uint4 b0[NT], b1[NT];
#pragma unroll
            for (int j = 0; j < NT; j++) {
                hacc[j][0] = hacc[j][1] = 0u;
                if (j < nt) { b0[j] = xr[j][(size_t)ch * 8]; b1[j] = xr[j][(size_t)ch * 8 + 1]; }
            }
            const uint32_t words[4] = {wc.x, wc.y, wc.z, wc.w};
#pragma unroll
            for (int q = 0; q < 4; q++) {
                uint32_t a[4];
                xh_dequant_wh<WF>(words[q], hc, a, nf4t, q);
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    hacc[j][0] = hacc[j][1] = 0u;
                    if (j < nt) { b0[j] = xr[j][(size_t)ch * 8]; b1[j] = xr[j][(size_t)ch * 8 + 1]; }
                }
                const uint32_t words[4] = {wc.x, wc.y, wc.z, wc.w};
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    uint32_t a[4];
                    xh_dequant(words[q], a);
#pragma unroll
                    for (int j = 0; j < NT; j++) {
                        if (j < nt) {
                            const uint4& bb = (q >> 1) ? b1[j] : b0[j];
                            xh_mma(hacc[j], a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < NT; j++) if (j < nt) xh_flush(acc[j], hacc[j], sg, sg8);
            }
        } else {
            uint4 b0[2][NT], b1[2][NT];  // past-nt tiles stay unloaded, the helper stops at nt and their folds are dead
#pragma unroll
            for (int c = 0; c < 2; c++) {
                const int ch = 2 * gi + c;
#pragma unroll
                for (int j = 0; j < NT; j++)
                    if (j < nt) { b0[c][j] = xr[j][(size_t)ch * 8]; b1[c][j] = xr[j][(size_t)ch * 8 + 1]; }
            }
            w8_group_acc<NT>(nt, wv[a2], &b0[0][0], &b1[0][0], &acc[0][0], sg, sg8);
        }
    }
    }
    __shared__ float red[4][NT][32][4];
#pragma unroll
    for (int j = 0; j < NT; j++)
        if (j < nt)
#pragma unroll
            for (int i = 0; i < 4; i++) red[warp][j][lane][i] = acc[j][i];
    __syncthreads();
    if (warp == 0) {
    __half* ab = acth + (size_t)job * MAXM * GRP;
    const int col = r * 8 + g;
#pragma unroll
    for (int j = 0; j < NT; j++) {
        if (j >= nt) break;
        for (int w2 = 1; w2 < nwarps; w2++)
#pragma unroll
            for (int i = 0; i < 4; i++) acc[j][i] += red[w2][j][lane][i];
        const int n0 = 8 * j + 2 * t4, n1 = n0 + 1;
        if (n0 < cnt) store_xh(ab + (size_t)n0 * GRP, col, silu(acc[j][0]) * acc[j][2] * jw[job * MAXM + n0]);
        if (n1 < cnt) store_xh(ab + (size_t)n1 * GRP, col, silu(acc[j][1]) * acc[j][3] * jw[job * MAXM + n1]);
    }
    }
    __syncthreads();
    }
}
// down: one block per 16 output rows, 8 warps split the job list (as k_moe_dn); each job's tiles cover only its rows,
// the fp32 sums live in shared memory per (warp, batch row) and are added over the warps in order at the end
template <bool FX = false, int WF = 0>  // FX: exact fixed-point sums (as k_moe_dn)
__global__ void __launch_bounds__(256) k_moe_dn_g(const MoeJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                  const int* __restrict__ jrow, const __half* __restrict__ acth,
                                                  float* __restrict__ part, int m) { QE_IDLE_PROBE_SITE;
    using Acc = typename std::conditional<FX, long long, float>::type;
    __shared__ Acc sacc[8][DECM][16];
    __shared__ float nfb;  // FX: NaN after a non-finite term (xh_flush_fx), else 0
    float nf = 0.f;
    if (FX && threadIdx.x == 0) nfb = 0.f;
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarps = 8;
    const int g = lane >> 2, t4 = lane & 3;
    for (int i = threadIdx.x; i < 8 * DECM * 16; i += 256) (&sacc[0][0][0])[i] = 0;
    QE_NF4_TABLE_NOSYNC;
    __syncthreads();
    const int nj = *njobs;
    // the 8 warps split the job list evenly; the sums are exact fixed point (xh_flush_fx), so a row's result does not
    // depend on how the list (the union of every row's experts) falls on the warps ([qfn-boot-det] M1)
    const int nwj = g_moe_dn_1w ? 1 : nwarps;
    const int jb0 = warp < nwj ? warp * nj / nwj : 0, jb1 = warp < nwj ? (warp + 1) * nj / nwj : 0;
    Acc (*sa)[16] = sacc[warp];
    // software pipeline: the next job's weights, scales, row count, first-tile rows and activations are loaded while
    // this one computes (the activation slot g is read even past the count: those MMA columns are discarded)
    struct Pre { uint4 w0, w1, w2, w3, b[4]; uint2 h0, h1; float s0, s8; int cnt, r0, r1; bool q8; };  // h0 / h1: [q35-int6] WF 4
    auto load = [&](int jj, Pre& p) {
        const MoeJob jb = jobs[jj];
        p.q8 = job_s8<WF>(jb.gq);
        if (p.q8) {  // [q35-nf4] INT8 shared-expert record: W8 down tile r (4 uint4 per lane), bf16 scales x 16
            const uint4* q8p = jb.dq + (size_t)r * 4 * 32 + lane;
            p.w0 = __ldg(q8p); p.w1 = __ldg(q8p + 32); p.w2 = __ldg(q8p + 64); p.w3 = __ldg(q8p + 96);
            const bf16* s8p = reinterpret_cast<const bf16*>(jb.ds);
            p.s0 = __bfloat162float(s8p[r * 16 + g]) * (16.f * kXhScale); p.s8 = __bfloat162float(s8p[r * 16 + g + 8]) * (16.f * kXhScale);
        } else {
        const uint4* qp = jb.dq + (size_t)r * 2 * 32 + lane;
        p.w0 = __ldg(qp); p.w1 = __ldg(qp + 32);
        if constexpr (WF == 4) {
            const uint2* hp = reinterpret_cast<const uint2*>(reinterpret_cast<const char*>(jb.dq) + I6_DH_OFF) + (size_t)r * 2 * 32 + lane;
            p.h0 = __ldg(hp); p.h1 = __ldg(hp + 32);
        } else {
            p.h0 = p.h1 = make_uint2(0u, 0u);
        }
        p.s0 = __half2float(jb.ds[r * 16 + g]) * (kXhScale * wf_scale<WF>()); p.s8 = __half2float(jb.ds[r * 16 + g + 8]) * (kXhScale * wf_scale<WF>());
        }
        const int* rl = jrow + jj * (MAXM + 1);
        p.cnt = rl[0]; p.r0 = rl[1 + 2 * t4]; p.r1 = rl[2 + 2 * t4];
        // the activation slot of the FIRST tile clamps to row 0 past the count, exactly as the further
        // tiles below clamp theirs: with FX the padding slot's nf is folded into every row of the block
        // (nfb), so a NaN sitting in a dead row propagates through the whole block - the discarded-MMA-
        // columns argument only holds without the fixed-point flush
        const int sl = g < p.cnt ? g : 0;
        const uint4* xr = reinterpret_cast<const uint4*>(acth + ((size_t)jj * MAXM + sl) * GRP + t4 * 16);
        p.b[0] = xr[0]; p.b[1] = xr[1]; p.b[2] = xr[8]; p.b[3] = xr[9];
    };
    auto tile = [&](const Pre& pw, float sg, float sg8, const uint4* bb4, int cnt, int t0, int row0, int row1) {
        const uint4& w0 = pw.w0;
        const uint4& w1 = pw.w1;
        const int n0 = t0 + 2 * t4, n1 = n0 + 1;
        if (n0 >= cnt) row0 = -1;
        if (n1 >= cnt) row1 = -1;
        Acc acc[4];
        acc[0] = row0 >= 0 ? sa[row0][g] : 0;
        acc[2] = row0 >= 0 ? sa[row0][g + 8] : 0;
        acc[1] = row1 >= 0 ? sa[row1][g] : 0;
        acc[3] = row1 >= 0 ? sa[row1][g + 8] : 0;
        if constexpr (Bits == 4) {
#pragma unroll
        for (int c = 0; c < 2; c++) {
            const uint4 wc = c ? w1 : w0;
            uint32_t hacc[2] = {0u, 0u};
            const uint4 b0 = bb4[c * 2], b1 = bb4[c * 2 + 1];
            if (wf_has_rec(WF) && pw.q8) {
                const uint4 wa = c ? pw.w2 : pw.w0, wb = c ? pw.w3 : pw.w1;
                const uint32_t w8[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    uint32_t a[4];
                    xh_dequant_w8(w8[2 * q], w8[2 * q + 1], a);
                    const uint4& bb = (q >> 1) ? b1 : b0;
                    xh_mma(hacc, a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                }
            } else {
            const uint32_t words[4] = {wc.x, wc.y, wc.z, wc.w};
            const uint2 hc = c ? pw.h1 : pw.h0;
#pragma unroll
            for (int q = 0; q < 4; q++) {
                uint32_t a[4];
                xh_dequant_wh<WF>(words[q], hc, a, nf4t, q);
                const uint4& bb = (q >> 1) ? b1 : b0;
                xh_mma(hacc, a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
            }
            }
            dn_flush<FX>(acc, hacc, sg, sg8, nf);
        }
        if (row0 >= 0) { sa[row0][g] = acc[0]; sa[row0][g + 8] = acc[2]; }
        if (row1 >= 0) { sa[row1][g] = acc[1]; sa[row1][g + 8] = acc[3]; }
        __syncwarp();
    };
    Pre cur, nxt;
    if (jb0 < jb1) load(jb0, nxt);
    for (int jj = jb0; jj < jb1; jj++) {
        cur = nxt;
        if (jj + 1 < jb1) load(jj + 1, nxt);
        tile(cur, cur.s0, cur.s8, cur.b, cur.cnt, 0, cur.r0, cur.r1);
        for (int t0 = 8; t0 < cur.cnt; t0 += 8) {  // further tiles (shared expert, popular experts): direct loads
            const int* rl = jrow + jj * (MAXM + 1);
            const int sl = t0 + g < cur.cnt ? t0 + g : 0;
            const uint4* xr = reinterpret_cast<const uint4*>(acth + ((size_t)jj * MAXM + sl) * GRP + t4 * 16);
            uint4 bb4[4] = {xr[0], xr[1], xr[8], xr[9]};
            const int n0 = t0 + 2 * t4;
            tile(cur, cur.s0, cur.s8, bb4, cur.cnt, t0, n0 < cur.cnt ? rl[1 + n0] : -1, n0 + 1 < cur.cnt ? rl[2 + n0] : -1);
        }
    }
    if (FX && nf != 0.f) nfb = nf;
    __syncthreads();
    for (int i = threadIdx.x; i < m * 16; i += 256) {
        const int t = i >> 4, c = i & 15;
        Acc v = sacc[0][t][c];
        for (int w2 = 1; w2 < nwarps; w2++) v += sacc[w2][t][c];
        part[(size_t)t * H + r * 16 + c] = FX ? dn_out(v) + nfb : dn_out(v);
    }
}

// ------------------------------------------------------------------ device-side speculative step
// n-gram embedding rows of the verify rows (hash as HF Qwen4ExpTextNGramEmbedding, table in mapped host memory)
// ngram_dec (one quantized row, 16 threads x 10 values): ngram_fmt.h
// a staged row (FLASH_NGRAM_PIN=0 / disk mode): slots of the table's row bytes (ngram_row_bytes(fmt)), back to back
__device__ __forceinline__ void ngram_gather_q8(const NgramDev& ng, const uint8_t* q, int sub, bf16* __restrict__ dst) {
    ngram_dec(q, ng.fmt, sub, dst);
}
__device__ __forceinline__ void ngram_gather(const NgramDev& ng, long long row, int sub, bf16* __restrict__ dst) {
    if (ng.is8) {  // quantized table: byte rows of ngram_row_bytes(fmt)
        ngram_dec(ng.q8[row / NGRAM_ROWS] + (size_t)(row % NGRAM_ROWS) * ngram_row_bytes(ng.fmt), ng.fmt, sub, dst);
        return;
    }
    const bf16* src = ng.shard[row / NGRAM_ROWS] + (size_t)(row % NGRAM_ROWS) * PLE_DIM;
#pragma unroll
    for (int e = 0; e < PLE_DIM / 16; e++) dst[sub * (PLE_DIM / 16) + e] = src[sub * (PLE_DIM / 16) + e];
}
__global__ void k_ngram(const int* __restrict__ vtok, const int* __restrict__ hist2, NgramDev ng, bf16* __restrict__ out) { QE_IDLE_PROBE_SITE;
    const int j = blockIdx.x, tid = threadIdx.x;
    const long long t0 = vtok[j];
    const long long t1 = j >= 1 ? vtok[j - 1] : hist2[1];
    const long long t2r = j >= 2 ? vtok[j - 2] : (j == 1 ? hist2[1] : hist2[0]);
    const long long s1 = t1, s2 = t1 == EOS ? (long long)EOS : t2r;
    auto mul = [](long long a, long long b) { return (long long)((unsigned long long)a * (unsigned long long)b); };
    const long long big = mul(t0, ng.mult[0]) ^ mul(s1, ng.mult[1]);
    const long long tri = big ^ mul(s2, ng.mult[2]);
    const int hd = tid >> 4, sub = tid & 15;
    const long long mixed = hd < PLE_HEADS / 2 ? big : tri;
    long long r = mixed % ng.vsz[hd];
    if (r < 0) r += ng.vsz[hd];
    const long long row = r + ng.voff[hd];
    if (ng.phase == 1) { if (sub == 0) ng.req[j * PLE_HEADS + hd] = row; return; }
    if (ng.phase == 2) { ngram_gather_q8(ng, ng.stage + (size_t)(j * PLE_HEADS + hd) * ngram_row_bytes(ng.fmt), sub, out + (size_t)j * H + hd * PLE_DIM); return; }
    ngram_gather(ng, row, sub, out + (size_t)j * H + hd * PLE_DIM);
}
// staged n-gram rows: after the row-id pass, announce n rows to the host thread and wait until it has copied them
__global__ void k_ngram_handoff(NgramDev ng, int n) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x != 0) return;
    __threadfence_system();
    const unsigned s = ng.flags[0] + 1;
    ng.flags[2] = n;
    __threadfence_system();
    qe_st_release_sys(ng.flags, s);
    for (unsigned ws_ = 0; (int)(qe_ld_acquire_sys(ng.flags + 1) - s) < 0;) { qe_wsleep(64); QE_WD_POLL(ws_, kWdQsaX, 1, s, qe_ld_acquire_sys(ng.flags + 1)); }
}
__global__ void k_accept(const int* __restrict__ vtok, const int* __restrict__ otok, int k, int* __restrict__ posd,
                         int* __restrict__ mposd, int* __restrict__ acc, int* __restrict__ hist2, int* __restrict__ em) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x != 0) return;
    int a = 0;
    while (a < k && vtok[a + 1] == otok[a] && otok[a] != EOS && otok[a] != EOS + 2) a++;
    em[0] = a + 1;
    for (int i = 0; i <= a; i++) em[1 + i] = otok[i];
    *mposd = posd[0];
    int h0 = hist2[0], h1 = hist2[1];
    for (int i = 0; i <= a; i++) { h0 = h1; h1 = vtok[i]; }
    hist2[0] = h0;
    hist2[1] = h1;
    posd[0] += a + 1;
    posd[1] = a + 1;
    *acc = a;
}
__global__ void k_draft0(const int* __restrict__ motok, const int* __restrict__ acc, int* __restrict__ dr) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x == 0) dr[0] = motok[*acc];
}
__global__ void k_setpos(int* __restrict__ mposd, const int* __restrict__ posd, int off) { QE_IDLE_PROBE_SITE; *mposd = posd[0] + off; }
// [qfn-mtp-conf] draft head with confidence: per row this card's (max logit, its token, sum of exp(l - max)) over its
// draft-vocabulary slice (out [m][4]); same max / first-index rule as argmax_local_kernel
// vs: the rows that count in the sum (the balanced draft head pads its slice to a multiple of 16 by repeating its last
// token: those copies must not add to the sum, qfn_redund review L6; they never win the argmax, ties take the first)
__global__ void __launch_bounds__(1024) k_argmax_conf_local(const float* __restrict__ logits, int v, float* __restrict__ out,
                                                          const int* __restrict__ map, int vs) { QE_IDLE_PROBE_SITE;
    __shared__ float bv[32], bs[32];
    __shared__ int bi[32];
    __shared__ float gmax;
    const int mi = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const float* row = logits + (size_t)mi * v;
    float best = -FLT_MAX;
    int idx = 0;
    for (int i = threadIdx.x; i < v; i += blockDim.x)
        if (row[i] > best) { best = row[i]; idx = i; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ob = __shfl_xor_sync(0xffffffffu, best, o);
        const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
        if (ob > best || (ob == best && oi < idx)) { best = ob; idx = oi; }
    }
    if (lane == 0) { bv[warp] = best; bi[warp] = idx; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < nw; w++)
            if (bv[w] > best || (bv[w] == best && bi[w] < idx)) { best = bv[w]; idx = bi[w]; }
        gmax = best;
        bi[0] = idx;
    }
    __syncthreads();
    const float mx = gmax;
    float se = 0.f;
    for (int i = threadIdx.x; i < vs; i += blockDim.x) se += __expf(row[i] - mx);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) se += __shfl_xor_sync(0xffffffffu, se, o);
    if (lane == 0) bs[warp] = se;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.f;
        for (int w = 0; w < nw; w++) t += bs[w];
        out[mi * 4] = mx;
        out[mi * 4 + 1] = __int_as_float(map ? map[bi[0]] : bi[0]);
        out[mi * 4 + 2] = t;
        out[mi * 4 + 3] = 0.f;
    }
}
// rows' token (argmax_final_kernel's rule over the cards) and p(top-1) = 1 / sum_r S_r exp(M_r - M)
__global__ void k_argmax_conf_final(const float* __restrict__ all, int ngpu, int m, int* __restrict__ tokens, float* __restrict__ conf) { QE_IDLE_PROBE_SITE;
    const int mi = threadIdx.x;
    if (mi >= m) return;
    float best = -FLT_MAX;
    int idx = INT_MAX;
    for (int g = 0; g < ngpu; g++) {
        const float v = all[(g * m + mi) * 4];
        const int i = __float_as_int(all[(g * m + mi) * 4 + 1]);
        if (v > best || (v == best && i < idx)) { best = v; idx = i; }
    }
    float s = 0.f;
    for (int g = 0; g < ngpu; g++) s += all[(g * m + mi) * 4 + 2] * __expf(all[(g * m + mi) * 4] - best);
    tokens[mi] = idx == INT_MAX ? 0 : idx;
    conf[mi] = s > 0.f ? 1.f / s : 0.f;
}
// chain state after the first draft (row *acc of the verify rows' draft head): prod = p1, drafts = 1, go = prod >= tau
// (a later draft only lowers the product: below tau already, no chain pass is computed)
__global__ void k_conf0(const float* __restrict__ conf, const int* __restrict__ acc, float* __restrict__ prod,
                        int* __restrict__ go, int* __restrict__ em, float tau, int kmin, int kmax) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x) return;
    const float p = conf[*acc];
    *prod = p;
    *go = kmax > 1 && (kmin > 1 || p >= tau);
    em[MAXM + 1] = 1;
}
__global__ void k_conf_cond(cudaGraphConditionalHandle h, const int* __restrict__ go) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x == 0) cudaGraphSetConditional(h, *go ? 1u : 0u);
}
// after chain pass j (draft j + 1 in dr[j], its p in conf[0]): kept while the running product stays >= tau
__global__ void k_conf_upd(const float* __restrict__ conf, float* __restrict__ prod, int* __restrict__ go,
                           int* __restrict__ em, float tau, int j, int kmin, int kmax) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x) return;
    const float p = *prod * conf[0];
    *prod = p;
    if (j + 1 <= kmin || p >= tau) {  // (the first kmin drafts are always kept)
        em[MAXM + 1] = j + 1;
        *go = j + 1 < kmax && (j + 1 < kmin || p >= tau);
    } else {
        *go = 0;
    }
}
// next verify rows = [last emitted, the em[MAXM + 1] drafts the chain kept]
__global__ void k_next_conf(int* __restrict__ vtok, const int* __restrict__ otok, const int* __restrict__ acc,
                            const int* __restrict__ dr, const int* __restrict__ em) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x != 0) return;
    vtok[0] = otok[*acc];
    const int k = em[MAXM + 1];
    for (int i = 0; i < k; i++) vtok[1 + i] = dr[i];
}
__global__ void k_set_last_tok(int* __restrict__ toks, int n, const int* __restrict__ src) { QE_IDLE_PROBE_SITE; toks[n - 1] = *src; }
// [q35-head4r] pairs [m][2] (value, local row) -> (value, token id) through the head's row map
__global__ void k_pairs_map(float* __restrict__ pairs, const int* __restrict__ map, int m) { QE_IDLE_PROBE_SITE;
    const int r = threadIdx.x;
    if (r < m) pairs[r * 2 + 1] = __int_as_float(map[__float_as_int(pairs[r * 2 + 1])]);
}
__global__ void k_copy_row(float* __restrict__ dst, const float* __restrict__ src, const int* __restrict__ rowp, int defrow) { QE_IDLE_PROBE_SITE;
    const int row = rowp ? *rowp : defrow;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < RW) dst[i] = src[(size_t)row * RW + i];
}
__global__ void k_next(int* __restrict__ vtok, const int* __restrict__ otok, const int* __restrict__ acc,
                       const int* __restrict__ dr, int k, int* __restrict__ em) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x != 0) return;
    vtok[0] = otok[*acc];
    for (int i = 0; i < k; i++) vtok[1 + i] = dr[i];
}

// ------------------------------------------------------------------ lookup drafts (device side, in the step graph)
// hd: token history (prompt + every emitted token); the emitted tokens of the step (em) are appended, then the
// longest earlier match of the history's suffix (<= 32 tokens) gives the drafts: the tokens that followed it
// region of the text so far (lookup policy): rg[0] inside <tool_call> .. </tool_call>, rg[1] odd number of ``` fences
constexpr int TOK_TOOL_OPEN = 248058, TOK_TOOL_CLOSE = 248059, TOK_FENCE = 71093, TOK_FENCE_SP = 52451;
__host__ __device__ inline void lk_region_tok(int t, int* rg) {
    if (t == TOK_TOOL_OPEN) rg[0] = 1;
    else if (t == TOK_TOOL_CLOSE) rg[0] = 0;
    else if (t == TOK_FENCE || t == TOK_FENCE_SP) rg[1] ^= 1;
}
__global__ void k_hist_add(int* __restrict__ hd, int* __restrict__ hn, const int* __restrict__ em, int* __restrict__ rg) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x != 0) return;
    const int n = *hn, c = em[0];
    for (int i = 0; i < c; i++) { hd[n + i] = em[1 + i]; lk_region_tok(em[1 + i], rg); }
    *hn = n + c;
}
// candidate end position j < n - 1: match length of hd[.. j] with the suffix hd[.. n - 1] -> max (len, j)
__global__ void k_lk_scan(const int* __restrict__ hd, const int* __restrict__ hn, unsigned long long* __restrict__ best) { QE_IDLE_PROBE_SITE;
    const int n = *hn;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long key = 0ull;
    if (j < n - 1 && hd[j] == hd[n - 1]) {
        int s = 1;
        while (s < 32 && j - s >= 0 && hd[j - s] == hd[n - 1 - s]) s++;
        key = ((unsigned long long)s << 32) | (unsigned)j;
    }
    // block max, one atomic per block
    for (int o = 16; o > 0; o >>= 1) { const unsigned long long t = __shfl_xor_sync(0xffffffffu, key, o); key = t > key ? t : key; }
    __shared__ unsigned long long wmax[8];
    if ((threadIdx.x & 31) == 0) wmax[threadIdx.x >> 5] = key;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long b = 0ull;
        for (int w = 0; w < (int)(blockDim.x >> 5); w++) b = wmax[w] > b ? wmax[w] : b;
        if (b) atomicMax(best, b);
    }
}
// global answer corpus (SuffixDecoding style, qe_lookup_corpus): earlier answers separated by -1; candidate end j of
// the corpus: match length with the history's suffix (<= 32, never across a separator) -> max (len, j). Grid-stride
// over the filled part (cn), so the cost follows the corpus size
__global__ void k_lk_scan_c(const int* __restrict__ cd, const int* __restrict__ cn, const int* __restrict__ hd,
                            const int* __restrict__ hn, unsigned long long* __restrict__ best) { QE_IDLE_PROBE_SITE;
    const int n = *hn, nc = cn[1] > 0 ? cn[1] : cn[0];
    if (n < 1) return;
    const int last = hd[n - 1];
    unsigned long long key = 0ull;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < nc - 1; j += gridDim.x * blockDim.x)
        if (cd[j] == last && cd[j + 1] >= 0) {
            int s = 1;
            while (s < 32 && j - s >= 0 && n - 1 - s >= 0 && cd[j - s] == hd[n - 1 - s]) s++;
            const unsigned long long k2 = ((unsigned long long)s << 32) | (unsigned)j;
            key = k2 > key ? k2 : key;
        }
    for (int o = 16; o > 0; o >>= 1) { const unsigned long long t = __shfl_xor_sync(0xffffffffu, key, o); key = t > key ? t : key; }
    __shared__ unsigned long long wmax[8];
    if ((threadIdx.x & 31) == 0) wmax[threadIdx.x >> 5] = key;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long b = 0ull;
        for (int w = 0; w < (int)(blockDim.x >> 5); w++) b = wmax[w] > b ? wmax[w] : b;
        if (b) atomicMax(best, b);
    }
}
// drafts: L tokens after the match: lmax when the match has >= hi tokens, llo when >= mmin, else 0 (an MTP step);
// out (host-mapped): [L, drafts...]; lk (device): the same for the next step's verify rows. best is reset.
// cd (corpus, may be null): its match (bestc) is taken when strictly longer than the history's and >= cmin tokens
// (another request's text: a short match there rarely continues); the drafts stop at the answer's end
__global__ void k_lk_emit(const int* __restrict__ hd, const int* __restrict__ hn, unsigned long long* __restrict__ best,
                          int mmin, int llo, int hi, int lmax, int* __restrict__ lk, int* __restrict__ out,
                          const int* __restrict__ rg, const int* __restrict__ rp, const int* __restrict__ cd = nullptr,
                          unsigned long long* __restrict__ bestc = nullptr, int cmin = 12) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x != 0) return;
    const unsigned long long b = *best;
    *best = 0ull;
    int s = (int)(b >> 32), j = (int)(b & 0xffffffffu), n = *hn;
    if (cd) {
        const unsigned long long bc = *bestc;
        *bestc = 0ull;
        const int sc = (int)(bc >> 32);
        if (sc > s && sc >= cmin) {  // drafts from the corpus: point hd at it, n - 1 - j = the tokens before the separator
            const int jc = (int)(bc & 0xffffffffu);
            int run = 0;
            while (run < 32 && cd[jc + 1 + run] >= 0) run++;
            hd = cd;
            s = sc;
            j = jc;
            n = jc + 1 + run;
        }
    }
    int L = 0;
    if (rp) {  // region policy rp = {code: nmin, beta x4, lmin, lmax; text: nmin, beta x4, lmin, lmax}
        const int* q = rp + ((rg[0] || rg[1]) ? 0 : 4);
        if (s >= q[0]) L = min(min(max(s * q[1] / 4, q[2]), q[3]), n - 1 - j);
    } else if (s >= mmin) L = min(s >= hi ? lmax : llo, n - 1 - j);
    lk[0] = L;
    out[0] = L;
    out[31] = s;  // raw match length (statistics / policy tuning)
    for (int i = 0; i < L; i++) { lk[1 + i] = hd[j + 1 + i]; out[1 + i] = hd[j + 1 + i]; }
}
// guard: count non-finite values of the lm_head input (m rows of h values) into a host-mapped counter (blocks that saw
// one) and flag the rows (host-mapped, row index clamped to rows - 1): which sequence of a batch to fail
__global__ void k_nonfinite(const bf16* __restrict__ x, int m, int h, unsigned* __restrict__ cnt, unsigned* __restrict__ rows,
                            int nrows) { QE_IDLE_PROBE_SITE;
    int bad = 0;
    const int n = m * h;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        if (!isfinite(__bfloat162float(x[i]))) {
            bad = 1;
            if (rows) rows[min(i / h, nrows - 1)] = 1u;
        }
    if (__syncthreads_or(bad) && threadIdx.x == 0) atomicAdd(cnt, 1u);
}
// MTP draft chain after a lookup step only when the next step is an MTP step (no lookup drafts)
__global__ void k_lk_cond(cudaGraphConditionalHandle h, const int* __restrict__ lk) { QE_IDLE_PROBE_SITE;
    if (threadIdx.x == 0) cudaGraphSetConditional(h, lk[0] == 0 ? 1u : 0u);
}
// next verify rows = [last emitted token, the L lookup drafts]
__global__ void k_vtok_lk(int* __restrict__ vtok, const int* __restrict__ lk, int L) { QE_IDLE_PROBE_SITE;
    const int i = threadIdx.x;
    if (i < L) vtok[1 + i] = lk[1 + i];
}
// ------------------------------------------------------------------ prefill (C rows per chunk)
// HC down for C rows: k_hcd with the block's weights held in registers across 32-row token groups
__global__ void __launch_bounds__(256) k_hcd_pf(const uint4* __restrict__ q, const bf16* __restrict__ s, const float* __restrict__ R,
                                                float* __restrict__ u, float* __restrict__ ss, int C) { QE_IDLE_PROBE_SITE;
    constexpr int NT = 4;
    const int r = blockIdx.x, br = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t4 = lane & 3;
    constexpr int K = RW, groups = K >> 7;
    const int gb = br * (H / 128) + warp * (H / 128) / 8, ge = br * (H / 128) + (warp + 1) * (H / 128) / 8;
    const uint4* qp = q + (size_t)r * (K >> 5) * 32 + lane;
    const bf16* sp = s + (size_t)r * groups * 16;
    uint4 w[3][4];
    float sgv[3], sg8v[3];
#pragma unroll
    for (int a = 0; a < 3; a++)
        if (gb + a < ge) {
#pragma unroll
            for (int i = 0; i < 4; i++) w[a][i] = __ldg(qp + (size_t)((gb + a) * 4 + i) * 32);
            sgv[a] = __bfloat162float(sp[(gb + a) * 16 + g]);
            sg8v[a] = __bfloat162float(sp[(gb + a) * 16 + g + 8]);
        }
    __shared__ float red[8][NT][32][4];
    for (int t0 = 0; t0 < C; t0 += 8 * NT) {
        const int m = min(8 * NT, C - t0);
        bool act[NT];
        const float* xr[NT];
#pragma unroll
        for (int j = 0; j < NT; j++) {
            act[j] = 8 * j + g < m;
            xr[j] = R + (size_t)(t0 + (act[j] ? 8 * j + g : 0)) * RW + 2 * t4;
        }
        float acc[NT][4];
#pragma unroll
        for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
#pragma unroll
        for (int a = 0; a < 3; a++) {
            const int gi = gb + a;
            if (gi >= ge) break;
            float c[NT][4];
#pragma unroll
            for (int j = 0; j < NT; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const uint32_t ws[4] = {w[a][i].x, w[a][i].y, w[a][i].z, w[a][i].w};
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int k0 = gi * 128 + (i * 2 + h) * 16;
                    uint32_t aa[4];
                    a_from_w8(ws[h * 2], ws[h * 2 + 1], aa);
#pragma unroll
                    for (int j = 0; j < NT; j++) {
                        const float2 x0 = act[j] ? *reinterpret_cast<const float2*>(xr[j] + k0) : make_float2(0.f, 0.f);
                        const float2 x1 = act[j] ? *reinterpret_cast<const float2*>(xr[j] + k0 + 8) : make_float2(0.f, 0.f);
                        mma16(c[j], aa, f2h2(x0.x, x0.y), f2h2(x1.x, x1.y));
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < NT; j++) {
                acc[j][0] += c[j][0] * sgv[a]; acc[j][1] += c[j][1] * sgv[a]; acc[j][2] += c[j][2] * sg8v[a]; acc[j][3] += c[j][3] * sg8v[a];
            }
        }
#pragma unroll
        for (int j = 0; j < NT; j++)
#pragma unroll
            for (int i = 0; i < 4; i++) red[warp][j][lane][i] = acc[j][i];
        __syncthreads();
        if (warp == 0) {
#pragma unroll
            for (int j = 0; j < NT; j++) {
                for (int w2 = 1; w2 < 8; w2++)
#pragma unroll
                    for (int i = 0; i < 4; i++) acc[j][i] += red[w2][j][lane][i];
                const int n0 = 8 * j + 2 * t4, n1 = n0 + 1, row0 = r * 16;
                float* ub = u + br * HCD_ROWS + (size_t)t0 * HC * HCD_ROWS;
                if (n0 < m) { ub[(size_t)n0 * HC * HCD_ROWS + row0 + g] = acc[j][0]; ub[(size_t)n0 * HC * HCD_ROWS + row0 + g + 8] = acc[j][2]; }
                if (n1 < m) { ub[(size_t)n1 * HC * HCD_ROWS + row0 + g] = acc[j][1]; ub[(size_t)n1 * HC * HCD_ROWS + row0 + g + 8] = acc[j][3]; }
            }
        }
        __syncthreads();
    }
    if (r == 0) {  // sums of squares of stream br: one warp per row
        for (int t = warp; t < C; t += 8) {
            float q2 = 0.f;
            const float* rr = R + (size_t)t * RW + br * H;
            for (int d = lane; d < H; d += 32) q2 += rr[d] * rr[d];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) q2 += __shfl_xor_sync(0xffffffffu, q2, o);
            if (lane == 0) ss[t * HC + br] = q2;
        }
    }
}
// ---- prefill HC v2: activations staged in shared memory (fp16), K split into slices, partial sums by atomics
// grid (3 tile groups of 7 tiles, 4 streams x 4 K-slices of 640, token groups of 32), 7 warps (one 16-row tile each)
constexpr int HKS = H / 4;  // QFN 640, Qwen4-35B 512
// deterministic mode (FLASH_DETERMINISTIC=1): float sums by integer atomics on a 2^-30 fixed-point grid
constexpr double FX_SCALE = 1073741824.0;
__device__ __forceinline__ unsigned long long fx_of(float v) { return (unsigned long long)__double2ll_rn((double)v * FX_SCALE); }
__global__ void k_fx_to_f(unsigned long long* __restrict__ ip, float* __restrict__ out, size_t n) { QE_IDLE_PROBE_SITE;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        out[i] = (float)((double)(long long)ip[i] / FX_SCALE);
        ip[i] = 0ull;
    }
}
// debug: order-independent hash of the selected block set of row blockIdx.x (+ its count)
__global__ void k_dbg_selhash(const int* __restrict__ isel, const int* __restrict__ insel, int stride, unsigned long long* __restrict__ out) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x, n = insel[r];
    unsigned long long h = threadIdx.x == 0 ? (unsigned long long)(n + 7) * 0x9E3779B97F4A7C15ull : 0ull;
    for (int i = threadIdx.x; i < n; i += blockDim.x) h += ((unsigned long long)(isel[(size_t)r * stride + i] + 1) * 0xBF58476D1CE4E5B9ull) ^ 0x94D049BB133111EBull;
    for (int o = 16; o > 0; o >>= 1) h += __shfl_xor_sync(0xffffffffu, h, o);
    if ((threadIdx.x & 31) == 0) atomicAdd(out, h);
}
// NQ = K quarters per block (grid.y = HC * 4 / NQ). NQ = 2 (default): each output gets exactly 2 float atomic adds onto
// the zeroed buffer, and 0 + a + b == 0 + b + a exactly (RN add is commutative), so the sums do not depend on the block
// order ([qfn-boot-det]); NQ = 1 (FLASH_HCD_KS=4): 4 adds in any order (run to run noise)
// the exactly-2-adds argument needs: K of one stream = 4 quarters of HKS, 3 x 7 warps = all HCD_ROWS / 16 tiles
// (Qwen4-35B: 17 tiles of 21 warps, the 4 extra warps hold no tile: `tile` below)
static_assert(H == 4 * HKS && HKS % 128 == 0 && 3 * 7 * 16 >= HCD_ROWS, "k_hcd_pf2: grid / K split assumptions changed");
template <int NQ = 1>
__global__ void __launch_bounds__(224) k_hcd_pf2(const uint4* __restrict__ q, const bf16* __restrict__ s, const float* __restrict__ R,
                                                 float* __restrict__ u, int C, float* __restrict__ ss = nullptr,
                                                 unsigned long long* __restrict__ fxu = nullptr,
                                                 unsigned long long* __restrict__ fxss = nullptr) { QE_IDLE_PROBE_SITE;
    // ss (optional, zeroed): per (row, stream) sum of squares of R, added by the blocks of output group 0
    // fxu / fxss (deterministic mode): the same sums as exact fixed point (k_fx_to_f -> u / ss after)
    static_assert(NQ == 1 || NQ == 2, "k_hcd_pf2: NQ = 2 (2 adds per output, order-independent) or 1 (the old 4-way split)");
    constexpr int KSN = 4 / NQ;  // K splits per stream
    __shared__ __half act[32][HKS + 8];
    const int tg = blockIdx.x, br = blockIdx.y / KSN, ks = blockIdx.y % KSN, t0 = blockIdx.z * 32;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const int m = min(32, C - t0);
    const int T = tg * 7 + warp;
    const bool tile = T < HCD_ROWS / 16;
    constexpr int K = RW, groups = K >> 7;
    const uint4* qp = q + (size_t)(tile ? T : 0) * (K >> 5) * 32 + lane;
    const bf16* sp = s + (size_t)(tile ? T : 0) * groups * 16;
    float acc[4][4];
#pragma unroll
    for (int j = 0; j < 4; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    float sq[5] = {0.f, 0.f, 0.f, 0.f, 0.f};  // rows warp, warp + 7, ... (32 rows over 7 warps: <= 5 each)
#pragma unroll 1
    for (int qq = 0; qq < NQ; qq++) {
        const int kbase = br * H + (ks * NQ + qq) * HKS;
        if (qq) __syncthreads();  // the previous quarter's act reads are done
#pragma unroll
        for (int ri = 0; ri < 5; ri++) {
            const int r = warp + ri * 7;
            if (r >= 32) break;
            float a = 0.f;
            for (int c4 = lane; c4 < HKS / 4; c4 += 32) {
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (r < m) v = *reinterpret_cast<const float4*>(R + (size_t)(t0 + r) * RW + kbase + c4 * 4);
                *reinterpret_cast<__half2*>(&act[r][c4 * 4]) = __floats2half2_rn(v.x, v.y);
                *reinterpret_cast<__half2*>(&act[r][c4 * 4 + 2]) = __floats2half2_rn(v.z, v.w);
                a += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
            if (ss && tg == 0) {
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
                sq[ri] += a;
            }
        }
        __syncthreads();
        if (tile) {
            const int g0 = kbase >> 7;
#pragma unroll 1
            for (int gi = g0; gi < g0 + HKS / 128; gi++) {
                uint4 w[4];
#pragma unroll
                for (int i = 0; i < 4; i++) w[i] = __ldg(qp + (size_t)(gi * 4 + i) * 32);
                const float sg = __bfloat162float(sp[gi * 16 + g]), sg8 = __bfloat162float(sp[gi * 16 + g + 8]);
                float c[4][4];
#pragma unroll
                for (int j = 0; j < 4; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const uint32_t ws[4] = {w[i].x, w[i].y, w[i].z, w[i].w};
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const int kl = (gi - g0) * 128 + (i * 2 + h) * 16;  // within the slice
                        uint32_t aa[4];
                        a_from_w8(ws[h * 2], ws[h * 2 + 1], aa);
#pragma unroll
                        for (int j = 0; j < 4; j++) {
                            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&act[8 * j + g][kl + 2 * t4]);
                            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&act[8 * j + g][kl + 8 + 2 * t4]);
                            mma16(c[j], aa, b0, b1);
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    acc[j][0] += c[j][0] * sg; acc[j][1] += c[j][1] * sg; acc[j][2] += c[j][2] * sg8; acc[j][3] += c[j][3] * sg8;
                }
            }
        }
    }
    if (ss && tg == 0 && lane == 0) {
#pragma unroll
        for (int ri = 0; ri < 5; ri++) {
            const int r = warp + ri * 7;
            if (r < 32 && r < m) {
                if (fxss) atomicAdd(fxss + (size_t)(t0 + r) * HC + br, fx_of(sq[ri]));
                else atomicAdd(ss + (size_t)(t0 + r) * HC + br, sq[ri]);
            }
        }
    }
    if (!tile) return;
    const int row0 = T * 16;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const int n0 = 8 * j + 2 * t4, n1 = n0 + 1;
        float* ub = u + br * HCD_ROWS;
        if (fxu) {
            unsigned long long* fb = fxu + br * HCD_ROWS;
            if (n0 < m) {
                atomicAdd(fb + (size_t)(t0 + n0) * HC * HCD_ROWS + row0 + g, fx_of(acc[j][0]));
                atomicAdd(fb + (size_t)(t0 + n0) * HC * HCD_ROWS + row0 + g + 8, fx_of(acc[j][2]));
            }
            if (n1 < m) {
                atomicAdd(fb + (size_t)(t0 + n1) * HC * HCD_ROWS + row0 + g, fx_of(acc[j][1]));
                atomicAdd(fb + (size_t)(t0 + n1) * HC * HCD_ROWS + row0 + g + 8, fx_of(acc[j][3]));
            }
            continue;
        }
        if (n0 < m) {
            atomicAdd(ub + (size_t)(t0 + n0) * HC * HCD_ROWS + row0 + g, acc[j][0]);
            atomicAdd(ub + (size_t)(t0 + n0) * HC * HCD_ROWS + row0 + g + 8, acc[j][2]);
        }
        if (n1 < m) {
            atomicAdd(ub + (size_t)(t0 + n1) * HC * HCD_ROWS + row0 + g, acc[j][1]);
            atomicAdd(ub + (size_t)(t0 + n1) * HC * HCD_ROWS + row0 + g + 8, acc[j][3]);
        }
    }
}
// [q4pf-hcfuse] one-rank prefill HC down (trunk_batch_1r): k_hcd_pf2<2> with all HCD_ROWS / 16 output tiles in one
// block (one warp per tile), so every R element is read by exactly one block, which may apply the pending residual
// update in place: UPD: R_i += inj_i * y (as k_hc_write; fmaf = its contracted FFMA), the updated R written back,
// staged and squared. Per (row, stream) the same sums as k_hcd_pf2<2>: each lane stages the same columns, the same
// shuffle reduce, 2 quarters per block, 2 K-split blocks = exactly 2 float atomic adds per output onto zero
// (bit-identical to k_hc_write + k_hcd_pf2<2>). grid (HC * 2, ceil(C / 32)), 32 * HCD_ROWS / 16 threads
// [q4pf-hcd2b] 2 blocks per SM (56 registers, no spill; ncu at 1: long-scoreboard bound staging, 34 % occupancy)
template <bool UPD>
// (2 blocks per SM only at 17 warps: QFN 21 warps x 2 would cap the registers at ~48, review L9)
__global__ void __launch_bounds__(32 * (HCD_ROWS / 16), HCD_ROWS / 16 <= 17 ? 2 : 1) k_hcd_pf1(const uint4* __restrict__ q, const bf16* __restrict__ s, float* __restrict__ R,
                                                               const float* __restrict__ y, const float* __restrict__ inj,
                                                               float* __restrict__ u, int C, float* __restrict__ ss) { QE_IDLE_PROBE_SITE;
    constexpr int NQ = 2, NW = HCD_ROWS / 16;
    __shared__ __half act[32][HKS + 8];
    const int br = blockIdx.x >> 1, ks = blockIdx.x & 1, t0 = blockIdx.y * 32;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const int m = min(32, C - t0);
    const int T = warp;
    constexpr int K = RW, groups = K >> 7;
    const uint4* qp = q + (size_t)T * (K >> 5) * 32 + lane;
    const bf16* sp = s + (size_t)T * groups * 16;
    float acc[4][4];
#pragma unroll
    for (int j = 0; j < 4; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    constexpr int RPW = (32 + NW - 1) / NW;  // rows per warp in the staging
    float sq[RPW];
#pragma unroll
    for (int ri = 0; ri < RPW; ri++) sq[ri] = 0.f;
#pragma unroll 1
    for (int qq = 0; qq < NQ; qq++) {
        const int kbase = br * H + (ks * NQ + qq) * HKS;
        if (qq) __syncthreads();  // the previous quarter's act reads are done
#pragma unroll
        for (int ri = 0; ri < RPW; ri++) {
            const int r = warp + ri * NW;
            if (r >= 32) break;
            float a = 0.f;
            float injv = 0.f;
            if (UPD && r < m) injv = inj[(size_t)(t0 + r) * HC + br];
            for (int c4 = lane; c4 < HKS / 4; c4 += 32) {
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (r < m) {
                    float4* rp = reinterpret_cast<float4*>(R + (size_t)(t0 + r) * RW + kbase + c4 * 4);
                    v = *rp;
                    if (UPD) {
                        const float4 yv = *reinterpret_cast<const float4*>(y + (size_t)(t0 + r) * H + (kbase - br * H) + c4 * 4);
                        v.x = fmaf(injv, yv.x, v.x); v.y = fmaf(injv, yv.y, v.y); v.z = fmaf(injv, yv.z, v.z); v.w = fmaf(injv, yv.w, v.w);
                        *rp = v;
                    }
                }
                *reinterpret_cast<__half2*>(&act[r][c4 * 4]) = __floats2half2_rn(v.x, v.y);
                *reinterpret_cast<__half2*>(&act[r][c4 * 4 + 2]) = __floats2half2_rn(v.z, v.w);
                a += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            sq[ri] += a;
        }
        __syncthreads();
        const int g0 = kbase >> 7;
#pragma unroll 1
        for (int gi = g0; gi < g0 + HKS / 128; gi++) {
            uint4 w[4];
#pragma unroll
            for (int i = 0; i < 4; i++) w[i] = __ldg(qp + (size_t)(gi * 4 + i) * 32);
            const float sg = __bfloat162float(sp[gi * 16 + g]), sg8 = __bfloat162float(sp[gi * 16 + g + 8]);
            float c[4][4];
#pragma unroll
            for (int j = 0; j < 4; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const uint32_t ws[4] = {w[i].x, w[i].y, w[i].z, w[i].w};
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int kl = (gi - g0) * 128 + (i * 2 + h) * 16;
                    uint32_t aa[4];
                    a_from_w8(ws[h * 2], ws[h * 2 + 1], aa);
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&act[8 * j + g][kl + 2 * t4]);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&act[8 * j + g][kl + 8 + 2 * t4]);
                        mma16(c[j], aa, b0, b1);
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < 4; j++) {
                acc[j][0] += c[j][0] * sg; acc[j][1] += c[j][1] * sg; acc[j][2] += c[j][2] * sg8; acc[j][3] += c[j][3] * sg8;
            }
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int ri = 0; ri < RPW; ri++) {
            const int r = warp + ri * NW;
            if (r < 32 && r < m) atomicAdd(ss + (size_t)(t0 + r) * HC + br, sq[ri]);
        }
    }
    const int row0 = T * 16;
    float* ub = u + br * HCD_ROWS;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const int n0 = 8 * j + 2 * t4, n1 = n0 + 1;
        if (n0 < m) {
            atomicAdd(ub + (size_t)(t0 + n0) * HC * HCD_ROWS + row0 + g, acc[j][0]);
            atomicAdd(ub + (size_t)(t0 + n0) * HC * HCD_ROWS + row0 + g + 8, acc[j][2]);
        }
        if (n1 < m) {
            atomicAdd(ub + (size_t)(t0 + n1) * HC * HCD_ROWS + row0 + g, acc[j][1]);
            atomicAdd(ub + (size_t)(t0 + n1) * HC * HCD_ROWS + row0 + g + 8, acc[j][3]);
        }
    }
}
// BENCH ONLY (bench/flash_hc_pf_bench.cu; no engine call site): 4 float atomic adds per output in block order, so its sums
// are run-to-run noise ([qfn-boot-det]); wiring it into the engine needs the 2-add split of k_hcd_pf2 first.
// k_hcd_pf2 with all 21 output tiles in one block of 21 warps (the R slice is staged once instead of 3 times) and the
// per (row, stream) sum of squares of R accumulated during the staging (ss must be zeroed; 4 K quarters add into it).
// grid (16 = 4 streams x 4 K quarters, ceil(C / 32)), 672 threads
__global__ void __launch_bounds__(672) k_hcd_pf3(const uint4* __restrict__ q, const bf16* __restrict__ s, const float* __restrict__ R,
                                                 float* __restrict__ u, float* __restrict__ ss, int C) { QE_IDLE_PROBE_SITE;
    __shared__ __half act[32][HKS + 8];
    const int br = blockIdx.x >> 2, ks = blockIdx.x & 3, t0 = blockIdx.y * 32;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const int m = min(32, C - t0);
    const int kbase = br * H + ks * HKS;
    for (int r = warp; r < 32; r += blockDim.x >> 5) {  // a warp per row: the sum of squares reduces in-warp
        float a = 0.f;
        for (int c4 = lane; c4 < HKS / 4; c4 += 32) {
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (r < m) v = *reinterpret_cast<const float4*>(R + (size_t)(t0 + r) * RW + kbase + c4 * 4);
            *reinterpret_cast<__half2*>(&act[r][c4 * 4]) = __floats2half2_rn(v.x, v.y);
            *reinterpret_cast<__half2*>(&act[r][c4 * 4 + 2]) = __floats2half2_rn(v.z, v.w);
            a += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0 && r < m) atomicAdd(ss + (size_t)(t0 + r) * HC + br, a);
    }
    __syncthreads();
    const int T = warp;
    if (T >= HCD_ROWS / 16) return;
    constexpr int K = RW, groups = K >> 7;
    const uint4* qp = q + (size_t)T * (K >> 5) * 32 + lane;
    const bf16* sp = s + (size_t)T * groups * 16;
    float acc[4][4];
#pragma unroll
    for (int j = 0; j < 4; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    const int g0 = kbase >> 7;
#pragma unroll 1
    for (int gi = g0; gi < g0 + HKS / 128; gi++) {
        uint4 w[4];
#pragma unroll
        for (int i = 0; i < 4; i++) w[i] = __ldg(qp + (size_t)(gi * 4 + i) * 32);
        const float sg = __bfloat162float(sp[gi * 16 + g]), sg8 = __bfloat162float(sp[gi * 16 + g + 8]);
        float c[4][4];
#pragma unroll
        for (int j = 0; j < 4; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const uint32_t ws[4] = {w[i].x, w[i].y, w[i].z, w[i].w};
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int kl = (gi - g0) * 128 + (i * 2 + h) * 16;
                uint32_t aa[4];
                a_from_w8(ws[h * 2], ws[h * 2 + 1], aa);
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    if (8 * j >= m) break;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&act[8 * j + g][kl + 2 * t4]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&act[8 * j + g][kl + 8 + 2 * t4]);
                    mma16(c[j], aa, b0, b1);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            acc[j][0] += c[j][0] * sg; acc[j][1] += c[j][1] * sg; acc[j][2] += c[j][2] * sg8; acc[j][3] += c[j][3] * sg8;
        }
    }
    const int row0 = T * 16;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const int n0 = 8 * j + 2 * t4, n1 = n0 + 1;
        float* ub = u + br * HCD_ROWS;
        if (n0 < m) {
            atomicAdd(ub + (size_t)(t0 + n0) * HC * HCD_ROWS + row0 + g, acc[j][0]);
            atomicAdd(ub + (size_t)(t0 + n0) * HC * HCD_ROWS + row0 + g + 8, acc[j][2]);
        }
        if (n1 < m) {
            atomicAdd(ub + (size_t)(t0 + n1) * HC * HCD_ROWS + row0 + g, acc[j][1]);
            atomicAdd(ub + (size_t)(t0 + n1) * HC * HCD_ROWS + row0 + g + 8, acc[j][3]);
        }
    }
}
// per (row, stream) sum of squares of R. grid (C, 4), 256 threads
__global__ void k_ss_pf(const float* __restrict__ R, float* __restrict__ ss) { QE_IDLE_PROBE_SITE;
    __shared__ float sh[32];
    const int t = blockIdx.x, br = blockIdx.y;
    float a = 0.f;
    for (int d = threadIdx.x; d < H; d += 256) { const float v = R[(size_t)t * RW + br * H + d]; a += v * v; }
    a = block_sum<256>(a, sh);
    if (threadIdx.x == 0) ss[t * HC + br] = a;
}
// per row: rinv, h = silu(z / 4) (fp16) and inj. grid C, 352 threads
__global__ void k_hc_mid_pf(const float* __restrict__ u, const float* __restrict__ ss, __half* __restrict__ hh,
                            float* __restrict__ rinv, float* __restrict__ inj) { QE_IDLE_PROBE_SITE;
    const int t = blockIdx.x, j = threadIdx.x;
    float ri[HC];
#pragma unroll
    for (int i = 0; i < HC; i++) ri[i] = rsqrtf(ss[t * HC + i] / H + EPS);
    if (j < HC) rinv[t * HC + j] = ri[j];
    if (j < LOWRANK + HC) {
        float z = 0.f;
#pragma unroll
        for (int i = 0; i < HC; i++) z += u[((size_t)t * HC + i) * HCD_ROWS + j] * ri[i];
        if (j < LOWRANK) hh[(size_t)t * LOWRANK + j] = __float2half_rn(silu(z / HC));
        else if (inj) inj[t * HC + j - LOWRANK] = 2.f * sigm(z / HC);
    }
}
// [q4pf-hcfuse] k_hc_mid_pf that clears its inputs after reading them (u: all HCD_ROWS of the 4 streams, ss), so the
// next HC down adds onto zero without memsets. grid C, 352 threads (>= HCD_ROWS)
__global__ void k_hc_mid_pf1(float* __restrict__ u, float* __restrict__ ss, __half* __restrict__ hh,
                             float* __restrict__ rinv, float* __restrict__ inj) { QE_IDLE_PROBE_SITE;
    static_assert(HCD_ROWS <= 352, "k_hc_mid_pf1: one thread per u row");
    const int t = blockIdx.x, j = threadIdx.x;
    float ri[HC];
#pragma unroll
    for (int i = 0; i < HC; i++) ri[i] = rsqrtf(ss[t * HC + i] / H + EPS);
    if (j < HC) rinv[t * HC + j] = ri[j];
    if (j < LOWRANK + HC) {
        float z = 0.f;
#pragma unroll
        for (int i = 0; i < HC; i++) z += u[((size_t)t * HC + i) * HCD_ROWS + j] * ri[i];
        if (j < LOWRANK) hh[(size_t)t * LOWRANK + j] = __float2half_rn(silu(z / HC));
        else if (inj) inj[t * HC + j - LOWRANK] = 2.f * sigm(z / HC);
    }
    __syncthreads();  // every thread has read ss
    if (j < HCD_ROWS)
#pragma unroll
        for (int i = 0; i < HC; i++) u[((size_t)t * HC + i) * HCD_ROWS + j] = 0.f;
    if (j < HC) ss[t * HC + j] = 0.f;
}
// HC up + mix for C rows from precomputed h / rinv (as k_hcu_pf without the per-block prologue)
__global__ void __launch_bounds__(256) k_hcu_pf2(const uint4* __restrict__ q, const __half* __restrict__ s, const __half* __restrict__ hh,
                                                 const float* __restrict__ rinvg, const float* __restrict__ R, const bf16* __restrict__ nw,
                                                 bf16* __restrict__ x, __half* __restrict__ xh, int C) { QE_IDLE_PROBE_SITE;
    constexpr int NT = 4;
    __shared__ __align__(16) __half hsb[2][8 * NT][LOWRANK + 8];  // double-buffered h rows (cp.async one group ahead)
    __shared__ __align__(16) float rinvb[2][8 * NT][HC];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int T = blockIdx.x * 8 + warp;
    const int g = lane >> 2, t4 = lane & 3;
    uint4 w[HCU_KS / 2];
    float sgv[HCU_G], sg8v[HCU_G];
    if (T < HCU_TILES) {
        const uint4* qp = q + (size_t)T * (HCU_KS / 2) * 32 + lane;
#pragma unroll
        for (int i = 0; i < HCU_KS / 2; i++) w[i] = __ldg(qp + (size_t)i * 32);
        const __half* sp = s + (size_t)T * HCU_G * 16;
#pragma unroll
        for (int gi = 0; gi < HCU_G; gi++) { sgv[gi] = __half2float(sp[gi * 16 + g]); sg8v[gi] = __half2float(sp[gi * 16 + g + 8]); }
    }
    auto stage = [&](int t0, int buf) {
        const int m = min(8 * NT, C - t0);
        for (int i = tid; i < 8 * NT * LOWRANK / 8; i += 256) {  // 16-byte pieces
            const int r = i / (LOWRANK / 8), c8 = i % (LOWRANK / 8);
            const bool ok = r < m;
            const unsigned sa = (unsigned)__cvta_generic_to_shared(&hsb[buf][r][c8 * 8]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sa),
                         "l"(hh + (size_t)(t0 + (ok ? r : 0)) * LOWRANK + c8 * 8), "r"(ok ? 16 : 0));
        }
        if (tid < 8 * NT * HC) {
            const bool ok = tid / HC < m;
            const unsigned sa = (unsigned)__cvta_generic_to_shared(&rinvb[buf][tid / HC][tid % HC]);
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(sa), "l"(rinvg + (size_t)t0 * HC + (ok ? tid : 0)),
                         "r"(ok ? 4 : 0));
        }
        asm volatile("cp.async.commit_group;");
    };
    const int step = gridDim.y * 8 * NT;
    if (blockIdx.y * 8 * NT < C) stage(blockIdx.y * 8 * NT, 0);
    int buf = 0;
    for (int t0 = blockIdx.y * 8 * NT; t0 < C; t0 += step, buf ^= 1) {
        const int m = min(8 * NT, C - t0);
        if (t0 + step < C) { stage(t0 + step, buf ^ 1); asm volatile("cp.async.wait_group 1;"); }
        else asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        __half (*hs)[LOWRANK + 8] = hsb[buf];
        float (*rinv)[HC] = rinvb[buf];
        if (T >= HCU_TILES) { __syncthreads(); continue; }
        // residual values of the epilogue first (independent of the MMAs: their latency overlaps them)
        float rv[NT][4];
        {
            const int i = g & 3;
#pragma unroll
            for (int j = 0; j < NT; j++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int dd = (e >> 1) * 2 + (g >> 2), tok = 8 * j + 2 * t4 + (e & 1);
                    rv[j][e] = tok < m ? __ldg(R + (size_t)(t0 + tok) * RW + i * H + T * 4 + dd) : 0.f;
                }
        }
        float acc[NT][4];
#pragma unroll
        for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
#pragma unroll
        for (int gi = 0; gi < HCU_G; gi++) {
#if FLASH_HCU_H16  // fp16-accumulate MMA per 64-k group (2x tensor rate), flushed to fp32 with the group scale
            uint32_t c[NT][2];
#pragma unroll
            for (int j = 0; j < NT; j++) c[j][0] = c[j][1] = 0u;
#else
            float c[NT][4];
#pragma unroll
            for (int j = 0; j < NT; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#endif
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const uint4 wv = w[gi * 2 + i];
                const uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int k0 = gi * 64 + (i * 2 + h) * 16;
                    uint32_t aa[4];
                    a_from_w8(ws[h * 2], ws[h * 2 + 1], aa);
#pragma unroll
                    for (int j = 0; j < NT; j++) {
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&hs[8 * j + g][k0 + 2 * t4]);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&hs[8 * j + g][k0 + 8 + 2 * t4]);
#if FLASH_HCU_H16
                        xh_mma(c[j], aa, b0, b1);
#else
                        mma16(c[j], aa, b0, b1);
#endif
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < NT; j++) {
#if FLASH_HCU_H16
            {
                const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&c[j][0]));
                const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&c[j][1]));
                acc[j][0] += lo.x * sgv[gi]; acc[j][1] += lo.y * sgv[gi]; acc[j][2] += hi.x * sg8v[gi]; acc[j][3] += hi.y * sg8v[gi];
            }
#else
                acc[j][0] += c[j][0] * sgv[gi]; acc[j][1] += c[j][1] * sgv[gi]; acc[j][2] += c[j][2] * sg8v[gi]; acc[j][3] += c[j][3] * sg8v[gi];
#endif
            }
        }
        const int i = g & 3;
#pragma unroll
        for (int j = 0; j < NT; j++) {
            float v[4];
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int dd = (e >> 1) * 2 + (g >> 2), tok = 8 * j + 2 * t4 + (e & 1);
                const int d = T * 4 + dd;
                const float gate = sigm(acc[j][(e >> 1) * 2 + (e & 1)]);
                v[e] = tok < m ? gate * rv[j][e] * rinv[tok][i] * (1.f + __bfloat162float(nw[i * H + d])) : 0.f;
            }
#pragma unroll
            for (int e = 0; e < 4; e++) {
                v[e] += __shfl_xor_sync(0xffffffffu, v[e], 4);
                v[e] += __shfl_xor_sync(0xffffffffu, v[e], 8);
            }
            if (i == 0) {
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int dd = (e >> 1) * 2 + (g >> 2), tok = 8 * j + 2 * t4 + (e & 1);
                    if (tok >= m) continue;
                    const int d = T * 4 + dd;
                    const float xv = v[e] * (1.f / HC);
                    x[(size_t)(t0 + tok) * H + d] = __float2bfloat16(xv);
                    if (xh) store_xh(xh + (size_t)(t0 + tok) * H, d, xv);
                }
            }
        }
        __syncthreads();  // this buffer is restaged by the next iteration's prefetch
    }
}
// [q4pf-hcu1] k_hcu_pf2 with NT 8-row token tiles per stage and MINB blocks per SM (the same per-row arithmetic:
// bit-identical); one-rank trunk only
template <int NT, int MINB>
__global__ void __launch_bounds__(256, MINB) k_hcu_pf1(const uint4* __restrict__ q, const __half* __restrict__ s, const __half* __restrict__ hh,
                                                 const float* __restrict__ rinvg, const float* __restrict__ R, const bf16* __restrict__ nw,
                                                 bf16* __restrict__ x, __half* __restrict__ xh, int C) { QE_IDLE_PROBE_SITE;
    __shared__ __align__(16) __half hsb[2][8 * NT][LOWRANK + 8];  // double-buffered h rows (cp.async one group ahead)
    __shared__ __align__(16) float rinvb[2][8 * NT][HC];
    // [q4pf-hcu-rs] the epilogue's residual values of the block's 32 columns x 4 streams, staged by cp.async with h
    // (coalesced 16-byte pieces instead of 4-byte loads per thread); rows past C zero-filled (the old loads gave 0.f)
    __shared__ __align__(16) float rsb[2][8 * NT][HC][32];
    static_assert(HCU_TILES % 8 == 0 && HCU_TILES / 8 * 32 == H, "k_hcu_pf1: a block's tiles = 32 consecutive columns");
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int T = blockIdx.x * 8 + warp;
    const int g = lane >> 2, t4 = lane & 3;
    uint4 w[HCU_KS / 2];
    float sgv[HCU_G], sg8v[HCU_G];
    if (T < HCU_TILES) {
        const uint4* qp = q + (size_t)T * (HCU_KS / 2) * 32 + lane;
#pragma unroll
        for (int i = 0; i < HCU_KS / 2; i++) w[i] = __ldg(qp + (size_t)i * 32);
        const __half* sp = s + (size_t)T * HCU_G * 16;
#pragma unroll
        for (int gi = 0; gi < HCU_G; gi++) { sgv[gi] = __half2float(sp[gi * 16 + g]); sg8v[gi] = __half2float(sp[gi * 16 + g + 8]); }
    }
    auto stage = [&](int t0, int buf) {
        const int m = min(8 * NT, C - t0);
        for (int i = tid; i < 8 * NT * LOWRANK / 8; i += 256) {  // 16-byte pieces
            const int r = i / (LOWRANK / 8), c8 = i % (LOWRANK / 8);
            const bool ok = r < m;
            const unsigned sa = (unsigned)__cvta_generic_to_shared(&hsb[buf][r][c8 * 8]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sa),
                         "l"(hh + (size_t)(t0 + (ok ? r : 0)) * LOWRANK + c8 * 8), "r"(ok ? 16 : 0));
        }
        if (tid < 8 * NT * HC) {
            const bool ok = tid / HC < m;
            const unsigned sa = (unsigned)__cvta_generic_to_shared(&rinvb[buf][tid / HC][tid % HC]);
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(sa), "l"(rinvg + (size_t)t0 * HC + (ok ? tid : 0)),
                         "r"(ok ? 4 : 0));
        }
        for (int i = tid; i < 8 * NT * HC * 8; i += 256) {  // R: [row][stream][8 pieces of 4 floats]
            const int r = i / (HC * 8), si = (i / 8) % HC, pc = i % 8;
            const bool ok = r < m;
            const unsigned sa = (unsigned)__cvta_generic_to_shared(&rsb[buf][r][si][pc * 4]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sa),
                         "l"(R + (size_t)(t0 + (ok ? r : 0)) * RW + si * H + blockIdx.x * 32 + pc * 4), "r"(ok ? 16 : 0));
        }
        asm volatile("cp.async.commit_group;");
    };
    const int step = gridDim.y * 8 * NT;
    if (blockIdx.y * 8 * NT < C) stage(blockIdx.y * 8 * NT, 0);
    int buf = 0;
    for (int t0 = blockIdx.y * 8 * NT; t0 < C; t0 += step, buf ^= 1) {
        const int m = min(8 * NT, C - t0);
        if (t0 + step < C) { stage(t0 + step, buf ^ 1); asm volatile("cp.async.wait_group 1;"); }
        else asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        __half (*hs)[LOWRANK + 8] = hsb[buf];
        float (*rinv)[HC] = rinvb[buf];
        if (T >= HCU_TILES) { __syncthreads(); continue; }
        // residual values of the epilogue first (independent of the MMAs: their latency overlaps them)
        float rv[NT][4];
        {
            const int i = g & 3;
#pragma unroll
            for (int j = 0; j < NT; j++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int dd = (e >> 1) * 2 + (g >> 2), tok = 8 * j + 2 * t4 + (e & 1);
                    rv[j][e] = rsb[buf][tok][i][warp * 4 + dd];
                }
        }
        float acc[NT][4];
#pragma unroll
        for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
#pragma unroll
        for (int gi = 0; gi < HCU_G; gi++) {
#if FLASH_HCU_H16  // fp16-accumulate MMA per 64-k group (2x tensor rate), flushed to fp32 with the group scale
            uint32_t c[NT][2];
#pragma unroll
            for (int j = 0; j < NT; j++) c[j][0] = c[j][1] = 0u;
#else
            float c[NT][4];
#pragma unroll
            for (int j = 0; j < NT; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#endif
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const uint4 wv = w[gi * 2 + i];
                const uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int k0 = gi * 64 + (i * 2 + h) * 16;
                    uint32_t aa[4];
                    a_from_w8(ws[h * 2], ws[h * 2 + 1], aa);
#pragma unroll
                    for (int j = 0; j < NT; j++) {
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&hs[8 * j + g][k0 + 2 * t4]);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&hs[8 * j + g][k0 + 8 + 2 * t4]);
#if FLASH_HCU_H16
                        xh_mma(c[j], aa, b0, b1);
#else
                        mma16(c[j], aa, b0, b1);
#endif
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < NT; j++) {
#if FLASH_HCU_H16
            {
                const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&c[j][0]));
                const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&c[j][1]));
                acc[j][0] += lo.x * sgv[gi]; acc[j][1] += lo.y * sgv[gi]; acc[j][2] += hi.x * sg8v[gi]; acc[j][3] += hi.y * sg8v[gi];
            }
#else
                acc[j][0] += c[j][0] * sgv[gi]; acc[j][1] += c[j][1] * sgv[gi]; acc[j][2] += c[j][2] * sg8v[gi]; acc[j][3] += c[j][3] * sg8v[gi];
#endif
            }
        }
        const int i = g & 3;
#pragma unroll
        for (int j = 0; j < NT; j++) {
            float v[4];
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int dd = (e >> 1) * 2 + (g >> 2), tok = 8 * j + 2 * t4 + (e & 1);
                const int d = T * 4 + dd;
                const float gate = sigm(acc[j][(e >> 1) * 2 + (e & 1)]);
                v[e] = tok < m ? gate * rv[j][e] * rinv[tok][i] * (1.f + __bfloat162float(nw[i * H + d])) : 0.f;
            }
#pragma unroll
            for (int e = 0; e < 4; e++) {
                v[e] += __shfl_xor_sync(0xffffffffu, v[e], 4);
                v[e] += __shfl_xor_sync(0xffffffffu, v[e], 8);
            }
            if (i == 0) {
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int dd = (e >> 1) * 2 + (g >> 2), tok = 8 * j + 2 * t4 + (e & 1);
                    if (tok >= m) continue;
                    const int d = T * 4 + dd;
                    const float xv = v[e] * (1.f / HC);
                    x[(size_t)(t0 + tok) * H + d] = __float2bfloat16(xv);
                    if (xh) store_xh(xh + (size_t)(t0 + tok) * H, d, xv);
                }
            }
        }
        __syncthreads();  // this buffer is restaged by the next iteration's prefetch
    }
}
// [q4pf2-hcu] one-rank HC up + mix, k_hcu_pf1 rebuilt around its shared-memory traffic (same per-output arithmetic:
// bit-identical). k_hcu_pf1 per 16-token stage and warp: 64 4-byte B-fragment loads, the epilogue's 8 residual loads
// 16-way bank-conflicted ([tok][stream][32] read at one column per warp), (1 + w) from global memory, and 32 two-byte
// x / xh stores from a quarter of the lanes. Here: B fragments by ldmatrix.x4 (2 k16 steps per load), the residual
// pieces XOR-swizzled by (token, stream) (2-way), (1 + w) in registers, the x / xh tile assembled in shared memory by
// all lanes (the stream sum is a butterfly: every lane of a group holds it) and written by 16-byte stores one stage
// later, NST-stage cp.async ring with one barrier per stage, MMAs without asm volatile (the compiler interleaves the
// token tiles' chains). W16: the weight fragments converted to fp16 once (64 registers) instead of per stage.
// dynamic shared memory: hcu3_smem<NT, NST>(); grid (HCU_TILES / 8, row splits), 256 threads
__device__ __forceinline__ void hcu3_mma(uint32_t c[2], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
        : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
template <int NT, int NST> __host__ __device__ constexpr int hcu3_smem() {
    return NST * (8 * NT * (LOWRANK + 8) * 2 + 8 * NT * HC * 4 + 8 * NT * HC * 32 * 4) + 2 * 8 * NT * 32 * 2 * 2;
}
template <int NT, int NST, int MINB, bool W16>
__global__ void __launch_bounds__(256, MINB) k_hcu_pf3(const uint4* __restrict__ q, const __half* __restrict__ s, const __half* __restrict__ hh,
                                                 const float* __restrict__ rinvg, const float* __restrict__ R, const bf16* __restrict__ nw,
                                                 bf16* __restrict__ x, __half* __restrict__ xh, int C) { QE_IDLE_PROBE_SITE;
    static_assert(FLASH_HCU_H16, "k_hcu_pf3: fp16-accumulate form only");
    static_assert(HCU_TILES % 8 == 0 && HCU_TILES / 8 * 32 == H && NST >= 2, "k_hcu_pf3 shape");
    constexpr int TR = 8 * NT, HS = LOWRANK + 8;
    extern __shared__ __align__(16) unsigned char hcu3_sm[];
    __half* const hsb = reinterpret_cast<__half*>(hcu3_sm);                                   // [NST][TR][HS]
    float* const rinvb = reinterpret_cast<float*>(hcu3_sm + NST * TR * HS * 2);              // [NST][TR][HC]
    float* const rsb = rinvb + NST * TR * HC;                                                 // [NST][TR][HC][32] swizzled
    __half* const xob = reinterpret_cast<__half*>(rsb + NST * TR * HC * 32);                 // [2][TR][32] x (bf16 bits)
    __half* const xhob = xob + 2 * TR * 32;                                                   // [2][TR][32] xh, run order
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int T = blockIdx.x * 8 + warp;
    const int g = lane >> 2, t4 = lane & 3, si = g & 3;
    const int d0 = blockIdx.x * 32;
    // weights (16 rows of the tile, K = LOWRANK) and their g64 scales, once
    uint4 w[HCU_KS / 2];
    float sgv[HCU_G], sg8v[HCU_G];
    {
        const uint4* qp = q + (size_t)T * (HCU_KS / 2) * 32 + lane;
#pragma unroll
        for (int i = 0; i < HCU_KS / 2; i++) w[i] = __ldg(qp + (size_t)i * 32);
        const __half* sp = s + (size_t)T * HCU_G * 16;
#pragma unroll
        for (int gi = 0; gi < HCU_G; gi++) { sgv[gi] = __half2float(sp[gi * 16 + g]); sg8v[gi] = __half2float(sp[gi * 16 + g + 8]); }
    }
    uint32_t af[W16 ? HCU_KS : 1][4];
    if constexpr (W16) {
#pragma unroll
        for (int kk = 0; kk < HCU_KS; kk++) {
            const uint4 wv = w[kk >> 1];
            a_from_w8((kk & 1) ? wv.z : wv.x, (kk & 1) ? wv.w : wv.y, af[kk]);
        }
    }
    // (1 + w) of the lane's two columns of stream si (rows g: dd = g >> 2, g + 8: dd = 2 + (g >> 2))
    float nwf[2];
#pragma unroll
    for (int h2 = 0; h2 < 2; h2++) nwf[h2] = 1.f + __bfloat162float(nw[si * H + T * 4 + h2 * 2 + (g >> 2)]);
    const int ntile = (C + TR - 1) / TR;
    auto stage = [&](int it, int b) {
        const int tt = blockIdx.y + it * gridDim.y;
        if (tt < ntile) {
            const int t0 = tt * TR, m = min(TR, C - t0);
            for (int i = tid; i < TR * LOWRANK / 8; i += 256) {  // h: 16-byte pieces
                const int r = i / (LOWRANK / 8), c8 = i % (LOWRANK / 8);
                const bool ok = r < m;
                const unsigned sa = (unsigned)__cvta_generic_to_shared(hsb + ((size_t)b * TR + r) * HS + c8 * 8);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sa),
                             "l"(hh + (size_t)(t0 + (ok ? r : 0)) * LOWRANK + c8 * 8), "r"(ok ? 16 : 0));
            }
            if (tid < TR * HC) {
                const bool ok = tid / HC < m;
                const unsigned sa = (unsigned)__cvta_generic_to_shared(rinvb + (size_t)b * TR * HC + tid);
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(sa), "l"(rinvg + (size_t)t0 * HC + (ok ? tid : 0)),
                             "r"(ok ? 4 : 0));
            }
            for (int i = tid; i < TR * HC * 8; i += 256) {  // R: [row][stream][8 pieces], piece pc at pc ^ h(row, stream)
                const int r = i / (HC * 8), sj = (i / 8) % HC, pc = i % 8;
                const bool ok = r < m;
                const int ps = pc ^ (((r >> 1) & 3) | ((sj & 1) << 2));
                const unsigned sa = (unsigned)__cvta_generic_to_shared(rsb + (((size_t)b * TR + r) * HC + sj) * 32 + ps * 4);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sa),
                             "l"(R + (size_t)(t0 + (ok ? r : 0)) * RW + sj * H + d0 + pc * 4), "r"(ok ? 16 : 0));
            }
        }
        asm volatile("cp.async.commit_group;");
    };
    // the x / xh tile of iteration it (buffer it & 1) to global memory: TR rows x (4 x-pieces + 4 xh runs) of 16 bytes
    const int cb = d0 & ~63, b5 = (d0 >> 5) & 1;
    auto flush_out = [&](int it) {
        const int tt = blockIdx.y + it * gridDim.y;
        if (it < 0 || tt >= ntile) return;
        const int t0 = tt * TR, m = min(TR, C - t0);
        if (tid < TR * 8) {
            const int r = tid >> 3, pc = tid & 7;
            if (r < m) {
                if (pc < 4) {
                    const uint4 v = *reinterpret_cast<const uint4*>(xob + ((it & 1) * TR + r) * 32 + pc * 8);
                    *reinterpret_cast<uint4*>(x + (size_t)(t0 + r) * H + d0 + pc * 8) = v;
                } else if (xh) {
                    const int rr = pc - 4;  // run rr = b1 | b2 << 1: positions (b5 << 3 | b1 << 4 | b2 << 5) + [0, 8)
                    const uint4 v = *reinterpret_cast<const uint4*>(xhob + ((it & 1) * TR + r) * 32 + rr * 8);
                    *reinterpret_cast<uint4*>(xh + (size_t)(t0 + r) * H + cb + (b5 << 3) + ((rr & 1) << 4) + ((rr >> 1) << 5)) = v;
                }
            }
        }
    };
    const int niter = ntile > (int)blockIdx.y ? (ntile - (int)blockIdx.y + (int)gridDim.y - 1) / (int)gridDim.y : 0;
#pragma unroll
    for (int p = 0; p < NST - 1; p++) stage(p, p);
    for (int it = 0; it < niter; it++) {
        const int b = it % NST;
        asm volatile("cp.async.wait_group %0;" ::"n"(NST - 2));
        __syncthreads();  // stage it landed; buffer (it - 1) % NST and the out tile (it - 1) & 1 are complete / free
        flush_out(it - 1);
        stage(it + NST - 1, (it + NST - 1) % NST);
        const __half* hs = hsb + (size_t)b * TR * HS;
        const float* rinv = rinvb + (size_t)b * TR * HC;
        const float* rs = rsb + (size_t)b * TR * HC * 32;
        float rv[NT][4];
#pragma unroll
        for (int j = 0; j < NT; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int dd = (e >> 1) * 2 + (g >> 2), tok = 8 * j + 2 * t4 + (e & 1);
                const int ps = warp ^ (((tok >> 1) & 3) | ((si & 1) << 2));
                rv[j][e] = rs[((size_t)tok * HC + si) * 32 + ps * 4 + dd];
            }
        float acc[NT][4];
#pragma unroll
        for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
        // ldmatrix row addresses: lane L -> token 8 j + (L & 7), k offset 8 (L >> 3) within a 32-k pair of steps
        const unsigned hbase = (unsigned)__cvta_generic_to_shared(hs + (lane & 7) * HS + (lane >> 3) * 8);
#pragma unroll
        for (int gi = 0; gi < HCU_G; gi++) {
            uint32_t c[NT][2];
#pragma unroll
            for (int j = 0; j < NT; j++) c[j][0] = c[j][1] = 0u;
#pragma unroll
            for (int i = 0; i < 2; i++) {  // k16 steps 2i, 2i + 1 of the group: one ldmatrix.x4 per token tile
                uint32_t bb[NT][4];
#pragma unroll
                for (int j = 0; j < NT; j++)
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(bb[j][0]), "=r"(bb[j][1]), "=r"(bb[j][2]), "=r"(bb[j][3])
                                 : "r"(hbase + (unsigned)((8 * j * HS + gi * 64 + i * 32) * 2)));
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    uint32_t aa[4];
                    if constexpr (W16) {
                        aa[0] = af[gi * 4 + i * 2 + h][0]; aa[1] = af[gi * 4 + i * 2 + h][1];
                        aa[2] = af[gi * 4 + i * 2 + h][2]; aa[3] = af[gi * 4 + i * 2 + h][3];
                    } else {
                        const uint4 wv = w[gi * 2 + i];
                        a_from_w8(h ? wv.z : wv.x, h ? wv.w : wv.y, aa);
                    }
#pragma unroll
                    for (int j = 0; j < NT; j++) hcu3_mma(c[j], aa, bb[j][2 * h], bb[j][2 * h + 1]);
                }
            }
#pragma unroll
            for (int j = 0; j < NT; j++) {
                const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&c[j][0]));
                const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&c[j][1]));
                acc[j][0] += lo.x * sgv[gi]; acc[j][1] += lo.y * sgv[gi]; acc[j][2] += hi.x * sg8v[gi]; acc[j][3] += hi.y * sg8v[gi];
            }
        }
        __half* xo = xob + (it & 1) * TR * 32;
        __half* xho = xhob + (it & 1) * TR * 32;
#pragma unroll
        for (int j = 0; j < NT; j++) {
            float v[4];
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int tok = 8 * j + 2 * t4 + (e & 1);
                const float gate = sigm(acc[j][(e >> 1) * 2 + (e & 1)]);
                v[e] = gate * rv[j][e] * rinv[tok * HC + si] * nwf[e >> 1];
            }
#pragma unroll
            for (int e = 0; e < 4; e++) {
                v[e] += __shfl_xor_sync(0xffffffffu, v[e], 4);
                v[e] += __shfl_xor_sync(0xffffffffu, v[e], 8);
            }
            // every lane of the stream group holds the 4 sums; lane si stores element e = si
            float vs = v[0];
#pragma unroll
            for (int e = 1; e < 4; e++) vs = si == e ? v[e] : vs;
            const int dd = (si >> 1) * 2 + (g >> 2), tok = 8 * j + 2 * t4 + (si & 1);
            const int dl = warp * 4 + dd;  // column within the block's 32
            const float xv = vs * (1.f / HC);
            xo[tok * 32 + dl] = __ushort_as_half(__bfloat16_as_ushort(__float2bfloat16(xv)));
            // xh run order: dl bits b0..b4 -> run b1 | b2 << 1, inner b0 | b3 << 1 | b4 << 2
            const int run = ((dl >> 1) & 1) | (((dl >> 2) & 1) << 1), inner = (dl & 1) | (((dl >> 3) & 1) << 1) | (((dl >> 4) & 1) << 2);
            xho[tok * 32 + run * 8 + inner] = to_xh(xv);
        }
    }
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    flush_out(niter - 1);
}
// HC up + mix for C rows, weights in registers across 32-row groups (prologue per group as k_hcu)
__global__ void __launch_bounds__(256) k_hcu_pf(const uint4* __restrict__ q, const __half* __restrict__ s, const float* __restrict__ u,
                                                const float* __restrict__ ss, const float* __restrict__ R, const bf16* __restrict__ nw,
                                                float* __restrict__ inj, bf16* __restrict__ x, __half* __restrict__ xh, int C) { QE_IDLE_PROBE_SITE;
    constexpr int NT = 4;
    __shared__ __half hs[8 * NT][LOWRANK + 8];
    __shared__ float rinv[8 * NT][HC];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int T = blockIdx.x * 8 + warp;
    const int g = lane >> 2, t4 = lane & 3;
    uint4 w[HCU_KS / 2];
    float sgv[HCU_G], sg8v[HCU_G];
    if (T < HCU_TILES) {
        const uint4* qp = q + (size_t)T * (HCU_KS / 2) * 32 + lane;
#pragma unroll
        for (int i = 0; i < HCU_KS / 2; i++) w[i] = __ldg(qp + (size_t)i * 32);
        const __half* sp = s + (size_t)T * HCU_G * 16;
#pragma unroll
        for (int gi = 0; gi < HCU_G; gi++) { sgv[gi] = __half2float(sp[gi * 16 + g]); sg8v[gi] = __half2float(sp[gi * 16 + g + 8]); }
    }
    for (int t0 = 0; t0 < C; t0 += 8 * NT) {
        const int m = min(8 * NT, C - t0);
        __syncthreads();
        if (tid < m * HC) rinv[tid / HC][tid % HC] = rsqrtf(ss[(size_t)t0 * HC + tid] / H + EPS);
        __syncthreads();
        for (int idx = tid; idx < m * (LOWRANK + HC); idx += 256) {
            const int t = idx / (LOWRANK + HC), j = idx % (LOWRANK + HC);
            float z = 0.f;
#pragma unroll
            for (int i = 0; i < HC; i++) z += u[((size_t)(t0 + t) * HC + i) * HCD_ROWS + j] * rinv[t][i];
            if (j < LOWRANK) hs[t][j] = __float2half_rn(silu(z / HC));
            else if (blockIdx.x == 0 && inj) inj[(t0 + t) * HC + j - LOWRANK] = 2.f * sigm(z / HC);
        }
        for (int idx = tid; idx < (8 * NT - m) * (LOWRANK + 8); idx += 256) hs[m + idx / (LOWRANK + 8)][idx % (LOWRANK + 8)] = __float2half_rn(0.f);
        __syncthreads();
        if (T >= HCU_TILES) continue;
        float acc[NT][4];
#pragma unroll
        for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
#pragma unroll
        for (int gi = 0; gi < HCU_G; gi++) {
            float c[NT][4];
#pragma unroll
            for (int j = 0; j < NT; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const uint4 wv = w[gi * 2 + i];
                const uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int k0 = gi * 64 + (i * 2 + h) * 16;
                    uint32_t aa[4];
                    a_from_w8(ws[h * 2], ws[h * 2 + 1], aa);
#pragma unroll
                    for (int j = 0; j < NT; j++) {
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&hs[8 * j + g][k0 + 2 * t4]);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&hs[8 * j + g][k0 + 8 + 2 * t4]);
                        mma16(c[j], aa, b0, b1);
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < NT; j++) {
                acc[j][0] += c[j][0] * sgv[gi]; acc[j][1] += c[j][1] * sgv[gi]; acc[j][2] += c[j][2] * sg8v[gi]; acc[j][3] += c[j][3] * sg8v[gi];
            }
        }
        const int i = g & 3;
#pragma unroll
        for (int j = 0; j < NT; j++) {
            float v[4];
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int dd = (e >> 1) * 2 + (g >> 2), tok = 8 * j + 2 * t4 + (e & 1);
                const int d = T * 4 + dd;
                const float gate = sigm(acc[j][(e >> 1) * 2 + (e & 1)]);
                v[e] = tok < m ? gate * R[(size_t)(t0 + tok) * RW + i * H + d] * rinv[tok][i] * (1.f + __bfloat162float(nw[i * H + d])) : 0.f;
            }
#pragma unroll
            for (int e = 0; e < 4; e++) {
                v[e] += __shfl_xor_sync(0xffffffffu, v[e], 4);
                v[e] += __shfl_xor_sync(0xffffffffu, v[e], 8);
            }
            if (i == 0) {
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int dd = (e >> 1) * 2 + (g >> 2), tok = 8 * j + 2 * t4 + (e & 1);
                    if (tok >= m) continue;
                    const int d = T * 4 + dd;
                    const float xv = v[e] * (1.f / HC);
                    x[(size_t)(t0 + tok) * H + d] = __float2bfloat16(xv);
                    if (xh) store_xh(xh + (size_t)(t0 + tok) * H, d, xv);
                }
            }
        }
    }
}
// MoE prefill jobs: per expert the rows routed to it (token list + weight), jobs = local groups of hit experts
// (+ the shared expert: all rows). One block of 512 threads.
__global__ void __launch_bounds__(NE) k_jobs_pf(int C, const int* __restrict__ gmap, const char* __restrict__ groups,
                                                 ColdTab ct, int ndev, const int* __restrict__ gsel,
                                                 const float* __restrict__ gw, const float* __restrict__ gsh,
                                                 PfJob* __restrict__ jobs, int* __restrict__ tl, float* __restrict__ wl,
                                                 int* __restrict__ njobs, int* __restrict__ inv = nullptr) { QE_IDLE_PROBE_SITE;
    __shared__ int cnt[NE + 1], off[NE + 1], fill[NE + 1], jbase[NE + 1], abase[NE + 1], nloc[NE];
    __shared__ int wtot[NWE], wtot2[NWE], wtot3[NWE];
    const int e = threadIdx.x, warp = e >> 5, lane = e & 31;
    cnt[e] = 0;
    fill[e] = 0;
    if (e == 0) { cnt[NE] = C; fill[NE] = 0; }
    __syncthreads();
    for (int i = e; i < C * TOPK; i += NE) atomicAdd(&cnt[gsel[i]], 1);
    __syncthreads();
    int ng = 0;
    int gm[NGRP];
#pragma unroll
    for (int g = 0; g < NGRP; g++) { gm[g] = gmap[e * NGRP + g]; ng += (gm[g] >= 0 && cnt[e] > 0); }
    nloc[e] = ng;
    // exclusive scans: token-list offsets (count) and job indices (local groups)
    const int ar = ng * cnt[e];  // activation rows of the expert's local groups
    const int nq = (cnt[e] + PF_SHJ - 1) / PF_SHJ;  // row chunks of the expert (jobs = chunks x local groups)
    int a = cnt[e], b = ng * nq, c3 = ar;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int na = __shfl_up_sync(0xffffffffu, a, o), nb = __shfl_up_sync(0xffffffffu, b, o), nc = __shfl_up_sync(0xffffffffu, c3, o);
        if (lane >= o) { a += na; b += nb; c3 += nc; }
    }
    if (lane == 31) { wtot[warp] = a; wtot2[warp] = b; wtot3[warp] = c3; }
    __syncthreads();
    int ba = 0, bb = 0, bc = 0, ta = 0, tb = 0, tc = 0;
    for (int w2 = 0; w2 < NWE; w2++) {
        if (w2 < warp) { ba += wtot[w2]; bb += wtot2[w2]; bc += wtot3[w2]; }
        ta += wtot[w2]; tb += wtot2[w2]; tc += wtot3[w2];
    }
    off[e] = ba + a - cnt[e];
    jbase[e] = bb + b - ng * nq;
    abase[e] = bc + c3 - ar;
    if (e == 0) { off[NE] = ta; jbase[NE] = tb; abase[NE] = tc; }
    __syncthreads();
    for (int i = e; i < C * TOPK; i += NE) {
        const int ex = gsel[i];
        const int slot = off[ex] + atomicAdd(&fill[ex], 1);
        tl[slot] = i / TOPK;
        wl[slot] = gw[i];
        // slot of (row, k) for the slot-buffer down's sums (k_moe_sum); -1: the expert has no group on this card (no
        // job writes the slot, it holds another expert's output from an earlier batch)
        if (inv) inv[i] = nloc[ex] > 0 ? slot : -1;
    }
    for (int i = e; i < C; i += NE) { tl[ta + i] = i; wl[ta + i] = gsh[i]; }
    __syncthreads();
    auto mk = [&](int li, int shg = -1) { return grp_job(groups, li, ndev, ct, nullptr, gmap, shg); };
    if (cnt[e] > 0) {
        int j = jbase[e];
        for (int q = 0; q < nq; q++) {
            int k = 0;
            for (int g = 0; g < NGRP; g++)
                if (gm[g] >= 0) {
                    PfJob pj; pj.w = mk(gm[g]); pj.off = off[e] + q * PF_SHJ; pj.n = min(PF_SHJ, cnt[e] - q * PF_SHJ);
                    pj.aoff = abase[e] + k * cnt[e] + q * PF_SHJ; pj.ng = k == 0 ? ng : 0;
                    jobs[j++] = pj; k++;
                }
        }
    }
    if (e == 0) {
        // shared expert: every row; jobs of PF_SHJ rows (many blocks instead of a few long ones at the end of the grid),
        // the local groups of one row chunk consecutive (k_moe_dn_pf merges them: ng on the chunk's first job)
        int nl = 0, lis[NGRP], lgs[NGRP];
        for (int g = 0; g < NGRP; g++) {
            const int li = gmap[NE * NGRP + g];
            if (li >= 0) { lgs[nl] = g; lis[nl++] = li; }
        }
        int j = tb;
        for (int q = 0; q * PF_SHJ < C; q++)
            for (int k = 0; k < nl; k++) {
                PfJob pj; pj.w = mk(lis[k], lgs[k]); pj.off = ta + q * PF_SHJ; pj.n = min(PF_SHJ, C - q * PF_SHJ);
                pj.aoff = tc + k * C + q * PF_SHJ; pj.ng = k == 0 ? nl : 0; jobs[j++] = pj;
            }
        *njobs = j;
    }
}
// fp16 gate_up of a prefill job (the engine runs W4A8 k_moe_gu_q<4>; INT4 reference, replaced for W8 by k_moe_gu_q<8>):
// act[off + i][128] = silu(g) * u * w. One block per job covers all 256 gate_up rows (8 warps x 2 16-row tiles) for
// 32-token tiles; the tokens' x K-slices (64 columns) are staged once per block in shared memory by cp.async (double
// buffer). Per element: 64-column fp16 chunks flushed with the group scale, the K order sequential.
__global__ void __launch_bounds__(256) k_moe_gu_pf2(const PfJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                    const int* __restrict__ tl, const float* __restrict__ wl,
                                                    const __half* __restrict__ x, __half* __restrict__ act) { QE_IDLE_PROBE_SITE;
    constexpr int NT = 4, TT = 8 * NT, XP = 72;  // tokens per tile, padded halves per staged row (64 + 8)
    constexpr int groups = H >> 7, chunks = H >> 6;
    __shared__ __align__(16) __half xs[2][TT][XP];
    const int nj = *njobs;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t4 = lane & 3;
    for (int job = blockIdx.x; job < nj; job += gridDim.x) {
        const PfJob pj = jobs[job];
        const uint4* qp0 = pj.w.gq + (size_t)(2 * warp) * chunks * 32 + lane;
        const uint4* qp1 = pj.w.gq + (size_t)(2 * warp + 1) * chunks * 32 + lane;
        const __half* sp0 = reinterpret_cast<const __half*>(pj.w.gs) + (size_t)(2 * warp) * groups * 16;
        const __half* sp1 = reinterpret_cast<const __half*>(pj.w.gs) + (size_t)(2 * warp + 1) * groups * 16;
        for (int t0 = 0; t0 < pj.n; t0 += TT) {
            const int m = min(TT, pj.n - t0), nt = (m + 7) >> 3;
            // staging: thread i -> token row i / 8, 16-byte piece i % 8 of the 64-column slice
            const int st_r = threadIdx.x >> 3, st_p = threadIdx.x & 7;
            const __half* xrow = x + (size_t)tl[pj.off + t0 + (st_r < m ? st_r : 0)] * H + st_p * 8;
            auto stage = [&](int ch, int b) {
                const unsigned dst = (unsigned)__cvta_generic_to_shared(&xs[b][st_r][st_p * 8]);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(xrow + (size_t)ch * 64));
                asm volatile("cp.async.commit_group;");
            };
            float acc[2][NT][4];
#pragma unroll
            for (int a = 0; a < 2; a++)
#pragma unroll
                for (int j = 0; j < NT; j++) acc[a][j][0] = acc[a][j][1] = acc[a][j][2] = acc[a][j][3] = 0.f;
            stage(0, 0);
            uint4 wn0 = __ldg(qp0), wn1 = __ldg(qp1);
            for (int ch = 0; ch < chunks; ch++) {
                const int b = ch & 1;
                const uint4 w0 = wn0, w1 = wn1;
                if (ch + 1 < chunks) {
                    stage(ch + 1, b ^ 1);
                    wn0 = __ldg(qp0 + (size_t)(ch + 1) * 32);
                    wn1 = __ldg(qp1 + (size_t)(ch + 1) * 32);
                    asm volatile("cp.async.wait_group 1;");
                } else {
                    asm volatile("cp.async.wait_group 0;");
                }
                __syncthreads();
                const int gi = ch >> 1;
                const float s00 = __half2float(sp0[gi * 16 + g]) * kXhScale, s08 = __half2float(sp0[gi * 16 + g + 8]) * kXhScale;
                const float s10 = __half2float(sp1[gi * 16 + g]) * kXhScale, s18 = __half2float(sp1[gi * 16 + g + 8]) * kXhScale;
                uint4 b0[NT], b1[NT];
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    if (j < nt) {
                        b0[j] = *reinterpret_cast<const uint4*>(&xs[b][8 * j + g][t4 * 16]);
                        b1[j] = *reinterpret_cast<const uint4*>(&xs[b][8 * j + g][t4 * 16 + 8]);
                    }
                }
                uint32_t h0[NT][2], h1[NT][2];
#pragma unroll
                for (int j = 0; j < NT; j++) h0[j][0] = h0[j][1] = h1[j][0] = h1[j][1] = 0u;
                const uint32_t wa[4] = {w0.x, w0.y, w0.z, w0.w}, wb[4] = {w1.x, w1.y, w1.z, w1.w};
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    uint32_t a0[4], a1[4];
                    xh_dequant(wa[q], a0);
                    xh_dequant(wb[q], a1);
#pragma unroll
                    for (int j = 0; j < NT; j++) {
                        if (j < nt) {
                            const uint4& bb = (q >> 1) ? b1[j] : b0[j];
                            const uint32_t x0 = (q & 1) ? bb.z : bb.x, x1 = (q & 1) ? bb.w : bb.y;
                            xh_mma(h0[j], a0, x0, x1);
                            xh_mma(h1[j], a1, x0, x1);
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    if (j < nt) {
                        xh_flush(acc[0][j], h0[j], s00, s08);
                        xh_flush(acc[1][j], h1[j], s10, s18);
                    }
                }
                __syncthreads();  // buffer b is restaged two chunks later
            }
#pragma unroll
            for (int a = 0; a < 2; a++) {
                const int col = (2 * warp + a) * 8 + g;
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    const int n0 = 8 * j + 2 * t4, n1 = n0 + 1;
                    if (n0 < m) store_xh(act + (size_t)(pj.aoff + t0 + n0) * GRP, col, silu(acc[a][j][0]) * acc[a][j][2] * wl[pj.off + t0 + n0]);
                    if (n1 < m) store_xh(act + (size_t)(pj.aoff + t0 + n1) * GRP, col, silu(acc[a][j][1]) * acc[a][j][3] * wl[pj.off + t0 + n1]);
                }
            }
        }
    }
}
// down of a prefill job: part[tok] += W_down(job) . act rows (atomics; 32-row groups). Block = 4 warps, warp = TT
// 16-row output tiles (TT * 16 output dims): the act fragments of a token group are loaded once for its TT tiles.
// debug (FLASH_DBGHASH=1): order-independent 64-bit hash of n 32-bit words added into *out
__global__ void k_dbg_hash(const unsigned* __restrict__ p, size_t n, unsigned long long* __restrict__ out) { QE_IDLE_PROBE_SITE;
    unsigned long long h = 0ull;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        h += (unsigned long long)(p[i] + 0x9e3779b9u) * (2654435761ull * (i + 1) | 1ull);
    for (int o = 16; o > 0; o >>= 1) h += __shfl_xor_sync(0xffffffffu, h, o);
    if ((threadIdx.x & 31) == 0) atomicAdd(out, h);
}
template <int TT, int WF = 0>
__global__ void __launch_bounds__(128) k_moe_dn_pf(const PfJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                   const int* __restrict__ tl, const __half* __restrict__ act,
                                                   float* __restrict__ part, unsigned long long* __restrict__ ipart = nullptr) { QE_IDLE_PROBE_SITE;
    // jobs of one expert are consecutive and share the token list: the first one (ng > 0) runs all its local groups
    // and adds the sum once per output (atomics / ng)
    constexpr int NT = 4, NW = Bits / 2;  // one job = one 128-k group: 2 INT4 / 4 W8 weight uint4
    const int job = blockIdx.y;
    if (job >= *njobs) return;
    const int ngj = jobs[job].ng;
    if (ngj == 0) return;
    const int pn = jobs[job].n, poff = jobs[job].off;
    const int rb = (blockIdx.x * 4 + (threadIdx.x >> 5)) * TT;  // first 16-row output tile of this warp
    const int lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    for (int t0 = 0; t0 < pn; t0 += 8 * NT) {
        const int m = min(8 * NT, pn - t0);
        float acc[TT][NT][4];
#pragma unroll
        for (int tt = 0; tt < TT; tt++)
#pragma unroll
            for (int j = 0; j < NT; j++) acc[tt][j][0] = acc[tt][j][1] = acc[tt][j][2] = acc[tt][j][3] = 0.f;
        for (int k = 0; k < ngj; k++) {
            const PfJob pj = jobs[job + k];
            uint4 b0[2][NT], b1[2][NT];
#pragma unroll
            for (int c = 0; c < 2; c++)
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    const int li = 8 * j + g < m ? 8 * j + g : 0;
                    const uint4* xr = reinterpret_cast<const uint4*>(act + (size_t)(pj.aoff + t0 + li) * GRP + t4 * 16);
                    b0[c][j] = xr[c * 8];
                    b1[c][j] = xr[c * 8 + 1];
                }
#pragma unroll
            for (int tt = 0; tt < TT; tt++) {
                const int r = rb + tt;
                if (job_s8<WF>(pj.w.gq)) {  // [q35-nf4] INT8 shared-expert record: W8 down tile r, bf16 scales x 16
                    const uint4* q8p = pj.w.dq + (size_t)r * 4 * 32 + lane;
                    const bf16* s8p = reinterpret_cast<const bf16*>(pj.w.ds);
                    const float tg = __bfloat162float(s8p[r * 16 + g]) * (16.f * kXhScale), tg8 = __bfloat162float(s8p[r * 16 + g + 8]) * (16.f * kXhScale);
#pragma unroll
                    for (int c = 0; c < 2; c++) {
                        const uint4 wa = __ldg(q8p + (size_t)(2 * c) * 32), wb = __ldg(q8p + (size_t)(2 * c + 1) * 32);
                        uint32_t hacc[NT][2];
#pragma unroll
                        for (int j = 0; j < NT; j++) hacc[j][0] = hacc[j][1] = 0u;
                        const uint32_t w8[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
                        for (int q = 0; q < 4; q++) {
                            uint32_t a[4];
                            xh_dequant_w8(w8[2 * q], w8[2 * q + 1], a);
#pragma unroll
                            for (int j = 0; j < NT; j++) {
                                if (8 * j >= m) break;
                                const uint4& bb = (q >> 1) ? b1[c][j] : b0[c][j];
                                xh_mma(hacc[j], a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                            }
                        }
#pragma unroll
                        for (int j = 0; j < NT; j++) xh_flush(acc[tt][j], hacc[j], tg, tg8);
                    }
                    continue;
                }
                const uint4* qp = pj.w.dq + (size_t)r * 2 * 32 + lane;
                const uint4 w0 = __ldg(qp), w1 = __ldg(qp + 32);
                uint2 h0 = make_uint2(0u, 0u), h1 = h0;  // [q35-int6] WF 4: high-bit words
                if constexpr (WF == 4) {
                    const uint2* hp = reinterpret_cast<const uint2*>(reinterpret_cast<const char*>(pj.w.dq) + I6_DH_OFF) + (size_t)r * 2 * 32 + lane;
                    h0 = __ldg(hp); h1 = __ldg(hp + 32);
                }
                const float sg = __half2float(pj.w.ds[r * 16 + g]) * (kXhScale * wf_scale<WF>()), sg8 = __half2float(pj.w.ds[r * 16 + g + 8]) * (kXhScale * wf_scale<WF>());
#pragma unroll
                for (int c = 0; c < 2; c++) {
                    const uint4 wc = c ? w1 : w0;
                    const uint2 hc = c ? h1 : h0;
                    uint32_t hacc[NT][2];
#pragma unroll
                    for (int c = 0; c < 2; c++) {
                        const uint4 wc = w[c];
                        uint32_t hacc[NT][2];
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        uint32_t a[4];
                        xh_dequant_wh<WF>(words[q], hc, a, nullptr, q);
#pragma unroll
                        for (int q = 0; q < 4; q++) {
                            uint32_t a[4];
                            xh_dequant(words[q], a);
#pragma unroll
                            for (int j = 0; j < NT; j++) {
                                if (8 * j >= m) break;
                                const uint4& bb = (q >> 1) ? b1[c][j] : b0[c][j];
                                xh_mma(hacc[j], a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                            }
                        }
#pragma unroll
                        for (int j = 0; j < NT; j++) xh_flush(acc[tt][j], hacc[j], sg, sg8);
                    }
                } else {
                    w8_group_acc<NT>(min(NT, (m + 7) >> 3), w, &b0[0][0], &b1[0][0], &acc[tt][0][0], sg, sg8);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NT; j++) {
            const int n0 = 8 * j + 2 * t4;
            const int tk0 = n0 < m ? tl[poff + t0 + n0] : -1, tk1 = n0 + 1 < m ? tl[poff + t0 + n0 + 1] : -1;
#pragma unroll
            for (int tt = 0; tt < TT; tt++) {
                const int row0 = (rb + tt) * 16;
#ifdef FLASH_DN_NOATOM  // bench only: atomics cost
                if (acc[tt][j][0] == 123.f) part[0] = acc[tt][j][1] + acc[tt][j][2] + acc[tt][j][3];
                continue;
#endif
                if (ipart) {  // deterministic mode: exact fixed-point sums (order independent), k_fx_to_f after
                    if (tk0 >= 0) {
                        atomicAdd(ipart + (size_t)tk0 * H + row0 + g, fx_of(acc[tt][j][0]));
                        atomicAdd(ipart + (size_t)tk0 * H + row0 + g + 8, fx_of(acc[tt][j][2]));
                    }
                    if (tk1 >= 0) {
                        atomicAdd(ipart + (size_t)tk1 * H + row0 + g, fx_of(acc[tt][j][1]));
                        atomicAdd(ipart + (size_t)tk1 * H + row0 + g + 8, fx_of(acc[tt][j][3]));
                    }
                    continue;
                }
                if (tk0 >= 0) {
                    atomicAdd(part + (size_t)tk0 * H + row0 + g, acc[tt][j][0]);
                    atomicAdd(part + (size_t)tk0 * H + row0 + g + 8, acc[tt][j][2]);
                }
                if (tk1 >= 0) {
                    atomicAdd(part + (size_t)tk1 * H + row0 + g, acc[tt][j][1]);
                    atomicAdd(part + (size_t)tk1 * H + row0 + g + 8, acc[tt][j][3]);
                }
            }
        }
    }
}
// down of a prefill job into the slot buffer (fp16 act; the engine runs W4A8 k_moe_dn_q<4>; INT4 reference, replaced
// for W8 by k_moe_dn_q<8>): the expert output of every (row, expert) slot of the
// token lists is stored (fp16, x 1/16) instead of added to the row's partial by fp32 atomics (the atomics bound the
// kernel: ~28K per row); k_moe_sum adds a row's 11 slots in a fixed order. Same tiles and arithmetic as k_moe_dn_pf.
constexpr float kSlotScale = 16.f;
struct SlotBuf {  // slot rows [0, n1) in a, the rest in b (the big-batch extension)
    __half* a; int n1; __half* b;
    // slot windows ([qfn-boot-det]): a batch whose m x 11 slots do not fit runs the down + sum once per window
    // [cut[p], cut[p + 1]) of the slot index space (cut at expert boundaries by k_slot_cuts); lo = cut[p] maps a
    // window's slots onto the buffer's rows. cut == nullptr: one window over everything
    int lo = 0; const int* cut = nullptr; int p = 0;
    __device__ __forceinline__ __half* row(int s) const { s -= lo; return s < n1 ? a + (size_t)s * H : b + (size_t)(s - n1) * H; }
};
// cut[0..np] of the slot windows for C rows (S buffer rows each): the routed slots of expert e are [off[e], off[e] +
// cnt[e]) in expert order (as k_jobs_pf lays them out), the shared expert's C slots follow; a window ends before the
// expert that would overflow it, so every job (one expert, one row chunk) lies in one window and a slot's window
// depends only on the routing counts (not on k_jobs_pf's atomic order inside an expert). Unused windows are empty.
__global__ void __launch_bounds__(NE) k_slot_cuts(int C, const int* __restrict__ gsel, int S, int np, int* __restrict__ cut) { QE_IDLE_PROBE_SITE;
    __shared__ int cnt[NE + 1], off[NE + 2], wt[NWE], lo;
    const int e = threadIdx.x, warp = e >> 5, lane = e & 31;
    cnt[e] = 0;
    if (e == 0) cnt[NE] = C;
    __syncthreads();
    for (int i = e; i < C * TOPK; i += NE) atomicAdd(&cnt[gsel[i]], 1);
    __syncthreads();
    int a = cnt[e];  // inclusive scan over experts 0..511 (the shared expert NE follows them)
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, a, o); if (lane >= o) a += v; }
    if (lane == 31) wt[warp] = a;
    __syncthreads();
    for (int w = 0; w < warp; w++) a += wt[w];
    off[e] = a - cnt[e];
    if (e == NE - 1) { off[NE] = a; off[NE + 1] = a + C; }
    if (e == 0) { lo = 0; cut[0] = 0; }
    __syncthreads();
    // greedy window ends: window p ends before the first expert x with off[x] + cnt[x] - lo > S (one x matches: the
    // offsets increase); same cuts as a serial greedy
    for (int p = 1; p <= np; p++) {
        const int l = lo;
        __syncthreads();
        if (off[NE + 1] - l <= S) { if (e == 0) for (int q = p; q <= np; q++) cut[q] = off[NE + 1]; return; }
        for (int x = e; x <= NE; x += NE)
            if (off[x + 1] - l > S && off[x] - l <= S) {
                if (p == np || off[x] == l) __trap();  // too few windows / an expert larger than a window: abort, never drop work
                cut[p] = off[x];
                lo = off[x];
            }
        __syncthreads();
    }
}
template <int TT>
__global__ void __launch_bounds__(128) k_moe_dn_slot(const PfJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                     const __half* __restrict__ act, SlotBuf slots) { QE_IDLE_PROBE_SITE;
    constexpr int NT = 4;
    const int job = blockIdx.y;
    if (job >= *njobs) return;
    const int ngj = jobs[job].ng;
    if (ngj == 0) return;
    const int pn = jobs[job].n, poff = jobs[job].off;
    const int rb = (blockIdx.x * 4 + (threadIdx.x >> 5)) * TT;
    const int lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    for (int t0 = 0; t0 < pn; t0 += 8 * NT) {
        const int m = min(8 * NT, pn - t0);
        float acc[TT][NT][4];
#pragma unroll
        for (int tt = 0; tt < TT; tt++)
#pragma unroll
            for (int j = 0; j < NT; j++) acc[tt][j][0] = acc[tt][j][1] = acc[tt][j][2] = acc[tt][j][3] = 0.f;
        for (int k = 0; k < ngj; k++) {
            const PfJob pj = jobs[job + k];
            uint4 b0[2][NT], b1[2][NT];
#pragma unroll
            for (int c = 0; c < 2; c++)
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    const int li = 8 * j + g < m ? 8 * j + g : 0;
                    const uint4* xr = reinterpret_cast<const uint4*>(act + (size_t)(pj.aoff + t0 + li) * GRP + t4 * 16);
                    b0[c][j] = xr[c * 8];
                    b1[c][j] = xr[c * 8 + 1];
                }
#pragma unroll
            for (int tt = 0; tt < TT; tt++) {
                const int r = rb + tt;
                const uint4* qp = pj.w.dq + (size_t)r * 2 * 32 + lane;
                const uint4 w0 = __ldg(qp), w1 = __ldg(qp + 32);
                const __half* ds = static_cast<const __half*>(pj.w.ds);  // INT4 reference kernel: fp16 scales
                const float sg = __half2float(ds[r * 16 + g]) * kXhScale, sg8 = __half2float(ds[r * 16 + g + 8]) * kXhScale;
#pragma unroll
                for (int c = 0; c < 2; c++) {
                    const uint4 wc = c ? w1 : w0;
                    uint32_t hacc[NT][2];
#pragma unroll
                    for (int j = 0; j < NT; j++) hacc[j][0] = hacc[j][1] = 0u;
                    const uint32_t words[4] = {wc.x, wc.y, wc.z, wc.w};
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        uint32_t a[4];
                        xh_dequant(words[q], a);
#pragma unroll
                        for (int j = 0; j < NT; j++) {
                            if (8 * j >= m) break;
                            const uint4& bb = (q >> 1) ? b1[c][j] : b0[c][j];
                            xh_mma(hacc[j], a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NT; j++) xh_flush(acc[tt][j], hacc[j], sg, sg8);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NT; j++) {
            const int n0 = 8 * j + 2 * t4;
#pragma unroll
            for (int tt = 0; tt < TT; tt++) {
                const int row0 = (rb + tt) * 16;
                if (n0 < m) {
                    __half* o = slots.row(poff + t0 + n0) + row0 + g;
                    o[0] = __float2half_rn(acc[tt][j][0] * (1.f / kSlotScale));
                    o[8] = __float2half_rn(acc[tt][j][2] * (1.f / kSlotScale));
                }
                if (n0 + 1 < m) {
                    __half* o = slots.row(poff + t0 + n0 + 1) + row0 + g;
                    o[0] = __float2half_rn(acc[tt][j][1] * (1.f / kSlotScale));
                    o[8] = __float2half_rn(acc[tt][j][3] * (1.f / kSlotScale));
                }
            }
        }
    }
}
// part[t] = shared slot + the row's TOPK routed slots (k order): every element written, no memset
// slot windows (slots.cut): only this window's slots, window 0 stores, later windows add (fixed order: windows, then
// shared + k order inside a window)
__global__ void __launch_bounds__(H / 8) k_moe_sum(SlotBuf slots, const int* __restrict__ inv, int shoff,
                                                 const int* __restrict__ gmap, float* __restrict__ part) { QE_IDLE_PROBE_SITE;
    const int t = blockIdx.x, i = threadIdx.x;  // 8 columns per thread (H = 2560 = 320 x 8)
    __shared__ int sl[TOPK + 1];
    int lo = 0, hi = 0x7fffffff;
    if (slots.cut) {
        lo = slots.cut[slots.p]; hi = slots.cut[slots.p + 1]; slots.lo = lo;
        if (lo == hi) return;  // empty window (the host's bound is loose)
    }
    if (i < TOPK) { const int v = inv[t * TOPK + i]; sl[i] = v >= lo && v < hi ? v : -1; }  // -1: no group of that expert on this card
    if (i == TOPK) {  // the shared expert's slot, if this card holds a group of it
        bool any = false;
        for (int g = 0; g < NGRP; g++) any |= gmap[NE * NGRP + g] >= 0;
        sl[TOPK] = any && shoff + t >= lo && shoff + t < hi ? shoff + t : -1;
    }
    __syncthreads();
    float a[8];
#pragma unroll
    for (int q = 0; q < 8; q++) a[q] = 0.f;
    if (sl[TOPK] >= 0) {
        const uint4 v = reinterpret_cast<const uint4*>(slots.row(sl[TOPK]))[i];
        const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
        for (int q = 0; q < 4; q++) { const float2 f = __half22float2(h[q]); a[2 * q] = f.x; a[2 * q + 1] = f.y; }
    }
#pragma unroll
    for (int k = 0; k < TOPK; k++) {
        if (sl[k] < 0) continue;
        const uint4 v = reinterpret_cast<const uint4*>(slots.row(sl[k]))[i];
        const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
        for (int q = 0; q < 4; q++) { const float2 f = __half22float2(h[q]); a[2 * q] += f.x; a[2 * q + 1] += f.y; }
    }
    float4* o = reinterpret_cast<float4*>(part + (size_t)t * H) + 2 * i;
    if (slots.cut && slots.p > 0) {
        bool any = false;  // a later window with none of this row's slots leaves the row as it is
#pragma unroll
        for (int k = 0; k <= TOPK; k++) any |= sl[k] >= 0;
        if (!any) return;
        const float4 o0 = o[0], o1 = o[1];
        o[0] = make_float4(o0.x + a[0] * kSlotScale, o0.y + a[1] * kSlotScale, o0.z + a[2] * kSlotScale, o0.w + a[3] * kSlotScale);
        o[1] = make_float4(o1.x + a[4] * kSlotScale, o1.y + a[5] * kSlotScale, o1.z + a[6] * kSlotScale, o1.w + a[7] * kSlotScale);
        return;
    }
    o[0] = make_float4(a[0] * kSlotScale, a[1] * kSlotScale, a[2] * kSlotScale, a[3] * kSlotScale);
    o[1] = make_float4(a[4] * kSlotScale, a[5] * kSlotScale, a[6] * kSlotScale, a[7] * kSlotScale);
}
// [q4pf-moe1w] k_moe_sum over all nwin slot windows in one launch (slots at their absolute rows, cut == nullptr in
// slots): window p's slots summed in k_moe_sum's order (shared expert first, then k), window 0 stored, later windows
// with any slot of the row added onto it: the same float operations in the same order as nwin k_moe_sum launches.
__global__ void __launch_bounds__(H / 8) k_moe_sum_w(SlotBuf slots, const int* __restrict__ cut, int nwin, const int* __restrict__ inv,
                                                   int shoff, const int* __restrict__ gmap, float* __restrict__ part) { QE_IDLE_PROBE_SITE;
    const int t = blockIdx.x, i = threadIdx.x;
    __shared__ int sv[TOPK + 1];
    if (i < TOPK) sv[i] = inv[t * TOPK + i];
    if (i == TOPK) {
        bool any = false;
        for (int g = 0; g < NGRP; g++) any |= gmap[NE * NGRP + g] >= 0;
        sv[TOPK] = any ? shoff + t : -1;
    }
    __syncthreads();
    // window 0 is stored, later ones added onto it: an empty window 0 would add them onto zero instead of onto part
    // (k_slot_cuts never makes one; review L11)
    if (t == 0 && i == 0 && nwin > 1 && cut[0] == cut[1]) __trap();
    float4 o0 = make_float4(0.f, 0.f, 0.f, 0.f), o1 = o0;
    for (int p = 0; p < nwin; p++) {
        const int lo = cut[p], hi = cut[p + 1];
        if (lo == hi) continue;  // empty window (k_moe_sum returns)
        float a[8];
#pragma unroll
        for (int q = 0; q < 8; q++) a[q] = 0.f;
        bool any = false;
        if (sv[TOPK] >= lo && sv[TOPK] < hi) {
            any = true;
            const uint4 v = reinterpret_cast<const uint4*>(slots.row(sv[TOPK]))[i];
            const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
            for (int q = 0; q < 4; q++) { const float2 f = __half22float2(h[q]); a[2 * q] = f.x; a[2 * q + 1] = f.y; }
        }
#pragma unroll
        for (int k = 0; k < TOPK; k++) {
            const int v0 = sv[k];
            if (!(v0 >= lo && v0 < hi)) continue;
            any = true;
            const uint4 v = reinterpret_cast<const uint4*>(slots.row(v0))[i];
            const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
            for (int q = 0; q < 4; q++) { const float2 f = __half22float2(h[q]); a[2 * q] += f.x; a[2 * q + 1] += f.y; }
        }
        if (p > 0) {
            if (!any) continue;
            o0 = make_float4(o0.x + a[0] * kSlotScale, o0.y + a[1] * kSlotScale, o0.z + a[2] * kSlotScale, o0.w + a[3] * kSlotScale);
            o1 = make_float4(o1.x + a[4] * kSlotScale, o1.y + a[5] * kSlotScale, o1.z + a[6] * kSlotScale, o1.w + a[7] * kSlotScale);
        } else {
            o0 = make_float4(a[0] * kSlotScale, a[1] * kSlotScale, a[2] * kSlotScale, a[3] * kSlotScale);
            o1 = make_float4(a[4] * kSlotScale, a[5] * kSlotScale, a[6] * kSlotScale, a[7] * kSlotScale);
        }
    }
    float4* o = reinterpret_cast<float4*>(part + (size_t)t * H) + 2 * i;
    o[0] = o0;
    o[1] = o1;
}
__global__ void k_spin(unsigned ns) { QE_IDLE_PROBE_SITE;  // debug: delay a stream (race stress tests)
    const unsigned long long t0 = clock64();
    while (clock64() - t0 < (unsigned long long)ns * 2ull) {}
}
__global__ void k_possub(int* __restrict__ out, const int* __restrict__ pos, int n) { QE_IDLE_PROBE_SITE;
    // strided: n = PFM / 32 = 64 entries at PFM 2048 (one 32-thread block wrote only 0..31: rows 1024-2047 of a chunk
    // ran the indexer / attention at positions 0..1023 of the chunk; review H2)
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = *pos + i * DECM;  // ([scale-m64] DECM-row sub-chunks)
}

}  // namespace flash
