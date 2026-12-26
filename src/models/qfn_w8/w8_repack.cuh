#pragma once
// Offset-binary INT8 g128 weight repacking into QEngine's W8 MMA tile layout.
// Kept local to src/models/qfn_w8 so src/common/kernels/gemv.{cuh,cu} stays untouched
// (preserving upstream QE_GEMM_SRC_HASH across all engines).
#include "../../common/common.h"

namespace flash {

__global__ void tile_w8_ob_kernel(const int8_t* __restrict__ src, const bf16* __restrict__ ssrc, int N, int K,
                                  uint8_t* __restrict__ q, bf16* __restrict__ s) { QE_IDLE_PROBE_SITE;
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)N * K) return;
    const int row = (int)(i / K), k = (int)(i % K);
    const int rt = row >> 4, rr = row & 15;
    const int ks = k >> 4, col = k & 15;
    const int tq = (col & 7) >> 1, half = col >> 3, odd = col & 1;
    const int ln = (rr & 7) * 4 + tq;
    const int ai = (half * 2 + (rr >> 3)) * 2 + odd;
    const size_t base = (((size_t)rt * (K >> 5) + (ks >> 1)) * 32 + ln) * 16 + (ks & 1) * 8;
    q[base + ai] = (uint8_t)src[i] ^ 0x80;
    if ((k & 127) == 0) s[((size_t)rt * (K >> 7) + (k >> 7)) * 16 + rr] = ssrc[(size_t)row * (K >> 7) + (k >> 7)];
}

inline void repack_w8(const int32_t* src_q, const bf16* src_s, int n, int k, uint4* dst_q,
                      bf16* dst_s, cudaStream_t st) {
    CHECK(n % 16 == 0 && k % 128 == 0, "repack_w8 %d %d", n, k);
    const size_t count = (size_t)n * k;
    tile_w8_ob_kernel<<<(unsigned)((count + 255) / 256), 256, 0, st>>>(
        reinterpret_cast<const int8_t*>(src_q), src_s, n, k,
        reinterpret_cast<uint8_t*>(dst_q), dst_s);
}

}  // namespace flash
