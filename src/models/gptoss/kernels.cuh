// gpt-oss-120b kernels (M2): umbrella of the kernels/ pieces. Included by engine.cu (and tests/test_kbench.cu) only.
// Arithmetic: every weight product takes bf16 operands and accumulates in fp32; the residual stream is fp32.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace gptoss {

typedef __nv_bfloat16 bf16;
typedef __nv_bfloat162 bf162;

constexpr int NSPLIT = 128;      // key splits of a full-attention decode step (per KV head)
constexpr int SPLIT_MIN = 32;    // keys per split before a second split is used (a warp walks its keys one by one:
                                 // 32 keys = 4 dependent steps per warp; 128 keys in one block cost 12.7 us)
constexpr int ASC = 3;           // split classes of a decode step's full layers: grid of AS_GRID[class] key splits
constexpr int AS_GRID[ASC] = {8, 32, NSPLIT};
static_assert(NSPLIT % 16 == 0, "k_attn_comb reads the o words 16 splits at a time");
constexpr int SSPLIT = 4;        // splits of a sliding layer: 4 x 32 window rows
constexpr int APW = 66;          // attention partial: m, l, o[64]
constexpr int MAXR = 16;         // rows of one decode step (a token and its drafts, and / or rows of several sequences)
// Row table of a decode step (device ints, `posp` of the decode kernels): row r has
//   position rt[r], first full-layer K/V row of its sequence rt[MAXR + r], ring set rt[2 MAXR + r].
// A full-layer key at position k of that sequence is row base + k; a sliding-layer key is row
// ring * RING_ROWS + (k & 255) relative to the layer's ring set 0. Rows of one sequence with consecutive positions
// see each other's K/V inside the step (drafts); rows of different sequences are independent.
constexpr int RING_ROWS = 18 * 256;   // rows of one ring set over the 18 sliding layers (the stride between sets)
constexpr int AR_SLOTS = 4;
constexpr int ARW = 960;         // all-reduce words: 3 fp32 + tag each (H / 3)
constexpr float NEG_INF = -3.0e38f;

// Words of sender g for slot s sit at base + (s * ngpu + g) * words.
//   P2P:  nw = ngpu, wr[g] = rank g's receive words (16 B words in device memory, pushed by the senders), rd = own
//   host: nw = 1, sh = 1, wr[0] = rd = one pinned host buffer mapped on every card, written once by the sender and
//         read by the other ranks ([gptoss-rel2-hostar]: k_ar_t's 16 B words + trailers; GPTOSS_AR_TRAIL=0: k_ar_host's
//         8 B words, value + tag)
struct ArBuf {
    void* wr[4];
    void* rd;
    int nw;
    int sh;   // 1: wr[0] is shared by every rank (a sender stores its words once, also "to itself")
};
// Push target of a kernel that produces the partial of a collective (round 9): d[i] = this rank's words of row 0 in
// peer i's receive buffer for the collective's slot (row rr: + rr * 4 ARW floats; the payload of k_ar_t is the row
// itself, 4 fp32 per word). The producer stores its sums there as it finishes them, so the bytes cross the link while
// the kernel still runs; k_ar_t (pushed = 1) then sends only the trailers and checks every word against them.
struct ArPush {
    float* d[3];
    int n;
};

__device__ __forceinline__ float bf2f(bf16 v) { return __bfloat162float(v); }
// 16 B from global to shared memory without holding the warp (cp.async); groups are committed and waited for per warp
__device__ __forceinline__ void cp16(void* dst_shared, const void* src) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(dst_shared);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(a), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void cp_wait0() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }   // every group
__device__ __forceinline__ void cp_wait1() { asm volatile("cp.async.wait_group 1;" ::: "memory"); }   // all but the newest
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// 8 bf16 weights times 8 bf16 inputs (two bf16 per 32-bit word: the low one is the even element)
__device__ __forceinline__ float dot8(uint4 w, uint4 x) {
    const uint32_t ww[4] = {w.x, w.y, w.z, w.w}, xx[4] = {x.x, x.y, x.z, x.w};
    float d = 0.f;
#pragma unroll
    for (int j = 0; j < 4; j++)
        d += __uint_as_float(ww[j] << 16) * __uint_as_float(xx[j] << 16) +
             __uint_as_float(ww[j] & 0xffff0000u) * __uint_as_float(xx[j] & 0xffff0000u);
    return d;
}
// one warp walks a dense bf16 row of K weights (K % 8 == 0): each lane takes 16 B per 512 B step
__device__ __forceinline__ float row_dot(const bf16* wr, const bf16* xs, int K, int lane) {
    float acc = 0.f;
    int e0 = lane * 8;
    for (; e0 + 768 < K; e0 += 1024) {
        const uint4 a = *(const uint4*)(wr + e0), b = *(const uint4*)(wr + e0 + 256);
        const uint4 c = *(const uint4*)(wr + e0 + 512), d = *(const uint4*)(wr + e0 + 768);
        acc += dot8(a, *(const uint4*)(xs + e0)) + dot8(b, *(const uint4*)(xs + e0 + 256));
        acc += dot8(c, *(const uint4*)(xs + e0 + 512)) + dot8(d, *(const uint4*)(xs + e0 + 768));
    }
    for (; e0 < K; e0 += 256) acc += dot8(*(const uint4*)(wr + e0), *(const uint4*)(xs + e0));
    return warp_sum(acc);
}
// two rows at once (their loads are issued together)
__device__ __forceinline__ void row_dot2(const bf16* wa, const bf16* wb, const bf16* xs, int K, int lane, float& ra, float& rb) {
    float a = 0.f, b = 0.f;
    int e0 = lane * 8;
    for (; e0 + 256 < K; e0 += 512) {
        const uint4 a0 = *(const uint4*)(wa + e0), a1 = *(const uint4*)(wa + e0 + 256);
        const uint4 b0 = *(const uint4*)(wb + e0), b1 = *(const uint4*)(wb + e0 + 256);
        const uint4 x0 = *(const uint4*)(xs + e0), x1 = *(const uint4*)(xs + e0 + 256);
        a += dot8(a0, x0) + dot8(a1, x1);
        b += dot8(b0, x0) + dot8(b1, x1);
    }
    for (; e0 < K; e0 += 256) {
        const uint4 x0 = *(const uint4*)(xs + e0);
        a += dot8(*(const uint4*)(wa + e0), x0);
        b += dot8(*(const uint4*)(wb + e0), x0);
    }
    ra = warp_sum(a);
    rb = warp_sum(b);
}
__device__ __forceinline__ void stage_x(bf16* xs, const bf16* x, int K) {
    for (int i = threadIdx.x; i < K / 8; i += blockDim.x) ((uint4*)xs)[i] = ((const uint4*)x)[i];
}

// Device pieces (kernels/, role names), included here inside namespace gptoss in their original order.
#include "kernels/format.cuh"
#include "kernels/exchange_ar.cuh"
#include "kernels/step_gemv.cuh"
#include "kernels/router_gemv.cuh"
#include "kernels/exchange_ar_split.cuh"
#include "kernels/step_rows.cuh"
#include "kernels/attention.cuh"
#include "kernels/router.cuh"
#include "kernels/moe.cuh"
#include "kernels/moe_rows.cuh"
#include "kernels/moe_union.cuh"
#include "kernels/moe_tc.cuh"
#include "kernels/format_d12.cuh"
#include "kernels/head.cuh"
#include "kernels/prefill.cuh"
#include "kernels/kv_fp8.cuh"
#include "kernels/moe_prefill.cuh"
#include "kernels/attention_prefill.cuh"
#include "kernels/moe_prefill_gemm.cuh"
#include "kernels/router_prefill.cuh"
}  // namespace gptoss
