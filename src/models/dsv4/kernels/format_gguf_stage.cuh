#pragma once
// [d14-200-i2a] I2a pool GEMV at its read floor: k_moe_ggs = k_moe_gg with the weight codes staged per warp through
// shared memory by 16-byte cp.async (LDGSTS, sm_80+), double-buffered in chunks of CH blocks per row. Hypothesis (R21
// gq2 skeleton: the load instructions, not the decode, set the time): GgRaw's per-lane 2-4 byte loads move 64-128 B
// per warp instruction; a 16-byte cp.async moves 512 B and keeps CH x RPW blocks in flight per warp without
// registers. Same per-lane decode (GgRaw::load reads the staged bytes from shared memory, d from global), same fp32
// sum order per row as k_moe_gg: bit-identical outputs. Rows whose byte offset is not 16-aligned (IQ3_S down, 972 B
// per row) are not staged: the caller keeps k_moe_gg for them (gg_stage_ok).
#include <cuda_pipeline.h>

#include "format_gguf.cuh"

namespace dsv4 {

__host__ __device__ constexpr int gg_cb(int mf) { return mf == XF_IQ2XXS ? 64 : mf == XF_IQ3XXS ? 96 : mf == XF_IQ2S ? 80 : 108; }
// staging needs every row (and chunk) of the matrix at a 16-byte offset
__host__ __device__ inline bool gg_stage_ok(int mf, int K, int CH) {
    return ((K / 256) * gg_cb(mf)) % 16 == 0 && (CH * gg_cb(mf)) % 16 == 0;
}

template <int MF, int RPW, int CH>
__global__ void __launch_bounds__(256) k_moe_ggs(const float* x, int which, const int* ids, const int* dslot,
                                                  const uint8_t* pool, int s0, size_t xbytes, uint8_t xfmt,
                                                  const uint8_t* grids, float* out) {
    static_assert(is_iq4(MF), "R16 i-quant formats only (review types L1: IQ1_S / IQ2_XS / Q2_K have their own kernels)");
    constexpr int CB = gg_cb(MF), SPAN = CH * CB;            // bytes of one row's chunk
    __shared__ __align__(16) uint32_t sgrid[gg_grid_bytes(MF) / 4];
    __shared__ __align__(16) uint8_t stage[8][2][RPW][SPAN];
    const int k = blockIdx.y % TOPK, r = blockIdx.y / TOPK;
    const int sl = dslot[ids[r * TOPK + k]];
    if (sl < 0) return;
    gg_load_grid<MF>(grids, sgrid);
    const int K = which ? INTER : D;
    const float* xr = which ? x + ((size_t)r * TOPK + k) * INTER : x + (size_t)r * D;
    const int NR = which ? D : 2 * INTER;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * 8 * RPW + warp * RPW;
    if (row0 >= NR) return;
    MatView mv[3];
    expert_views((XFmt)xfmt, pool + (size_t)(sl - s0) * xbytes, mv);
    const int nb = K / 256, nch = (nb + CH - 1) / CH;
    const uint8_t* q[RPW];
    const __half* ds[RPW];
#pragma unroll
    for (int j = 0; j < RPW; j++) {
        const int row = min(row0 + j, NR - 1);
        const int m = which ? 2 : (row < INTER ? 0 : 1), rr = which ? row : row % INTER;
        q[j] = mv[m].q + (size_t)rr * nb * CB;
        ds[j] = (const __half*)mv[m].s + (size_t)rr * nb;
    }
    auto issue = [&](int c, int buf) {
        const int b0 = c * CH, nbk = min(CH, nb - b0), n16 = nbk * CB / 16;
#pragma unroll
        for (int j = 0; j < RPW; j++)
            for (int i = lane; i < n16; i += 32)
                __pipeline_memcpy_async(&stage[warp][buf][j][16 * i], q[j] + (size_t)b0 * CB + 16 * i, 16);
        __pipeline_commit();
    };
    float acc[RPW] = {};
    issue(0, 0);
    for (int c = 0; c < nch; c++) {
        if (c + 1 < nch) {
            issue(c + 1, (c + 1) & 1);
            __pipeline_wait_prior(1);
        } else
            __pipeline_wait_prior(0);
        __syncwarp();
        const int b0 = c * CH, nbk = min(CH, nb - b0);
        for (int u = 0; u < nbk; u++) {
            const float4* xp = (const float4*)(xr + (b0 + u) * 256 + lane * 8);
            const float4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
#pragma unroll
            for (int j = 0; j < RPW; j++) {
                GgRaw<MF> raw;
                raw.load(&stage[warp][c & 1][j][u * CB], ds[j] + b0 + u, lane);
                float w[8];
                raw.decode(lane, sgrid, w);
                acc[j] += w[0] * x0.x + w[1] * x0.y + w[2] * x0.z + w[3] * x0.w + w[4] * x1.x + w[5] * x1.y + w[6] * x1.z +
                          w[7] * x1.w;
            }
        }
        __syncwarp();   // the buffer is reused by the issue two chunks later
    }
#pragma unroll
    for (int j = 0; j < RPW; j++) {
        float a = acc[j];
#pragma unroll
        for (int off = 16; off; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
        const int row = row0 + j;
        if (lane == 0 && row < NR) {
            float* o = which ? out + ((size_t)r * TOPK + k) * D + row : out + ((size_t)r * TOPK + k) * 2 * INTER + row;
            *o = a;
        }
    }
}

// staged launch; falls back to gg_moe_launch where the rows are not 16-aligned
template <int RPW, int CH>
inline void gg_moe_launch_s(int which, int mf, const float* x, const int* ids, const int* dslot, const uint8_t* pool, int s0,
                            size_t xbytes, uint8_t xf, const uint8_t* grids, float* out, int R, cudaStream_t st) {
    const int K = which ? INTER : D;
    if (!gg_stage_ok(mf, K, CH)) return gg_moe_launch<GG_RPW, GG_U>(which, mf, x, ids, dslot, pool, s0, xbytes, xf, grids, out, R, st);
    const int NR = which ? D : 2 * INTER;
    const dim3 g((NR + 8 * RPW - 1) / (8 * RPW), TOPK * R);
    if (!is_iq4(mf)) {   // review types L1: an R16-only dispatcher (the IQ3_S default would decode a new type wrongly)
        fprintf(stderr, "%s: matrix format %d is not an R16 i-quant\n", __func__, mf);
        abort();
    }
    switch (mf) {
        case XF_IQ2XXS: k_moe_ggs<XF_IQ2XXS, RPW, CH><<<g, 256, 0, st>>>(x, which, ids, dslot, pool, s0, xbytes, xf, grids, out); break;
        case XF_IQ3XXS: k_moe_ggs<XF_IQ3XXS, RPW, CH><<<g, 256, 0, st>>>(x, which, ids, dslot, pool, s0, xbytes, xf, grids, out); break;
        case XF_IQ2S: k_moe_ggs<XF_IQ2S, RPW, CH><<<g, 256, 0, st>>>(x, which, ids, dslot, pool, s0, xbytes, xf, grids, out); break;
        default: k_moe_ggs<XF_IQ3S, RPW, CH><<<g, 256, 0, st>>>(x, which, ids, dslot, pool, s0, xbytes, xf, grids, out); break;
    }
}

}  // namespace dsv4
