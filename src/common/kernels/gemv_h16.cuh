#pragma once
// fp16-accumulate INT4 GEMV for decoding (QE_GEMV_H16=1): one numeric scheme for every row count so
// that a sequence decoded in a batch gets bit-identical results to the same sequence decoded alone.
//
// Activations arrive in the "XH" layout written by their producer kernels (norm epilogues, attention /
// DeltaNet outputs, the GLU epilogue): row-major [m][ldx] fp16 holding x / 16 (an exact power-of-two
// scale; |x| is clamped to 2047 first so that a 64-k chunk partial sum, <= 64 * 8 * 128, stays below
// the fp16 maximum), with the columns of every 64-k chunk permuted into mma B-fragment order: lane t of
// the quad that holds token g reads halves [16t, 16t + 16) of the chunk, i.e. for k-step j = 0..3 the
// values at k = 16j + {2t, 2t+1, 2t+8, 2t+9}. Row offsets and any K that is a multiple of 64 work.
//
// Math (identical in every kernel - this header is the only definition): weights as exact integers
// (u - 8) in fp16, mma.m16n8k16 f16 x f16 -> f16 over the 4 k-steps of a chunk, then the chunk partial
// is added to fp32 accumulators scaled by (group scale * 16); the K slices (pick_warps, shape-only)
// are reduced in a fixed order exactly as in the bf16/fp32 kernels.
#include <cuda_fp16.h>

#include "../common.h"

constexpr float kXhScale = 16.f;
constexpr float kXhClamp = 2047.f;

// column of k within its row: inside the chunk, k bits (b0..b5) -> p = b0 | b3<<1 | b4<<2 | b5<<3 | b1<<4 | b2<<5
// (p = 16 t + 4 j + e with t = b2b1, j = b5b4, e = b3b0)
__device__ __forceinline__ int xh_pos(int k) {
    return (k & ~63) | (k & 1) | ((k >> 2) & 14) | ((k & 6) << 3);
}
__device__ __forceinline__ __half to_xh(float v) {
    return __float2half_rn(fminf(fmaxf(v, -kXhClamp), kXhClamp) * (1.f / kXhScale));
}
// value v of column k of token row `row` (row = xh + token * ldx)
__device__ __forceinline__ void store_xh(__half* row, int k, float v) { row[xh_pos(k)] = to_xh(v); }
// four consecutive columns k..k+3 (k % 4 == 0): two adjacent pairs in the XH layout
__device__ __forceinline__ void store_xh4(__half* row, int k, float a, float b, float c, float d) {
    const int p = xh_pos(k);
    *reinterpret_cast<__half2*>(row + p) = __halves2half2(to_xh(a), to_xh(b));
    *reinterpret_cast<__half2*>(row + p + 16) = __halves2half2(to_xh(c), to_xh(d));
}

__device__ __forceinline__ void xh_mma(uint32_t c[2], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, "
        "{%0,%1};"
        : "+r"(c[0]), "+r"(c[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// packed nibbles u = w + 8 -> four fp16x2 A-fragment registers holding the exact integers w
__device__ __forceinline__ void xh_dequant(uint32_t q, uint32_t a[4]) {
    const __half2 bias = __halves2half2(__float2half(1032.f), __float2half(1032.f));
#pragma unroll
    for (int j = 0; j < 4; j++) {
        uint32_t v = ((q >> (4 * j)) & 0x000F000Fu) | 0x64006400u;
        __half2 h = __hsub2(*reinterpret_cast<__half2*>(&v), bias);
        a[j] = *reinterpret_cast<uint32_t*>(&h);
    }
}
// [q35-nf4] NF4 weights (QE_Q35 checkpoint format "nf4"): 16 fixed normal-quantile levels x 8 as fp16 (|level| <= 8,
// the same H16 bound as the INT4 integers -8..7), group scale = the absmax-relative scale / 8. Codes 0..15 index the
// levels in ascending order. Word layout (the loader's NF4 order): byte j = (code of the INT4 word's nibble n_j) |
// (code of n_{j+4}) << 4, i.e. byte j holds the two weights of fragment register a[j] (xh_dequant's pairs).
// Two lookups (both bit-exact table lookups of the same 16 fp16 values):
//  - registers (PRMT): the levels as lo / hi byte planes of entries 0-7 / 8-15 (8 registers of immediates); PRMT on the
//    low 3 code bits per half-word, bit 3 selects (per-byte mask from the PRMT sign-replicate mode), two PRMTs
//    interleave the planes into fp16x2: ~21 instructions per word of 8 weights (INT4: ~12);
//  - shared memory: a 256-entry fp16x2 table indexed by the code byte: one address op pair + one LDS per 2 weights
//    (~12 instructions per word, but random-bank LDS traffic).
constexpr uint32_t kNf4Lo0 = 0x52339200u, kNf4Lo1 = 0x00d4ea8du, kNf4Lo2 = 0x68e02618u, kNf4Lo3 = 0x00c9800du;
constexpr uint32_t kNf4Hi0 = 0xc2c4c5c8u, kNf4Hi1 = 0x00b9bdc0u, kNf4Hi2 = 0x413f3d39u, kNf4Hi3 = 0x48454443u;
__device__ __forceinline__ uint32_t qe_prmt(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}
__device__ __forceinline__ void xh_dequant_nf4(uint32_t q, uint32_t a[4]) {
    const uint32_t i0 = q & 0x77777777u, i1 = i0 >> 16, q4 = q << 4;
    // 0xFF where the code's bit 3 is set: code k of a half-word is nibble k (msb of byte k / 2 of q4 for even k, of q
    // for odd k)
    const uint32_t m0 = qe_prmt(q4, q, 0xD9C8u), m1 = qe_prmt(q4, q, 0xFBEAu);
    const uint32_t lo0 = (qe_prmt(kNf4Lo0, kNf4Lo1, i0) & ~m0) | (qe_prmt(kNf4Lo2, kNf4Lo3, i0) & m0);
    const uint32_t hi0 = (qe_prmt(kNf4Hi0, kNf4Hi1, i0) & ~m0) | (qe_prmt(kNf4Hi2, kNf4Hi3, i0) & m0);
    const uint32_t lo1 = (qe_prmt(kNf4Lo0, kNf4Lo1, i1) & ~m1) | (qe_prmt(kNf4Lo2, kNf4Lo3, i1) & m1);
    const uint32_t hi1 = (qe_prmt(kNf4Hi0, kNf4Hi1, i1) & ~m1) | (qe_prmt(kNf4Hi2, kNf4Hi3, i1) & m1);
    a[0] = qe_prmt(lo0, hi0, 0x5140u);  // bytes 0, 1 of the low half-word = n0, n4
    a[1] = qe_prmt(lo0, hi0, 0x7362u);  // n1, n5
    a[2] = qe_prmt(lo1, hi1, 0x5140u);  // n2, n6
    a[3] = qe_prmt(lo1, hi1, 0x7362u);  // n3, n7
}
__constant__ uint16_t kNf4Half[16] = {0xc800, 0xc592, 0xc433, 0xc252, 0xc08d, 0xbdea, 0xb9d4, 0x0000,
                                      0x3918, 0x3d26, 0x3fe0, 0x4168, 0x430d, 0x4480, 0x45c9, 0x4800};
__device__ __forceinline__ void nf4_table_init(uint32_t* t) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) t[i] = (uint32_t)kNf4Half[i & 15] | ((uint32_t)kNf4Half[i >> 4] << 16);
}
__device__ __forceinline__ void xh_dequant_nf4s(uint32_t q, uint32_t a[4], const uint32_t* t) {
    a[0] = t[q & 0xFFu];
    a[1] = t[(q >> 8) & 0xFFu];
    a[2] = t[(q >> 16) & 0xFFu];
    a[3] = t[q >> 24];
}
// [q35-nf4] the INT8 shared-expert record (W8 layout: per k-step 8 bytes = words lo / hi, a0..a7) as fp16 w / 16:
// exact (1152 + w and its 1/16 are exact; |w| / 16 < 8 keeps the H16 bound), the group scale is taken x 16
__device__ __forceinline__ uint32_t s8x2_h16(uint32_t t) {
    uint32_t v = ((t ^ 0x00800080u) & 0x00FF00FFu) | 0x64006400u;
    const __half2 h = __hfma2(*reinterpret_cast<__half2*>(&v), __float2half2_rn(0.0625f), __float2half2_rn(-72.f));
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ void xh_dequant_w8(uint32_t lo, uint32_t hi, uint32_t a[4]) {
    a[0] = s8x2_h16(__byte_perm(lo, 0, 0x4140));
    a[1] = s8x2_h16(__byte_perm(lo, 0, 0x4342));
    a[2] = s8x2_h16(__byte_perm(hi, 0, 0x4140));
    a[3] = s8x2_h16(__byte_perm(hi, 0, 0x4342));
}
// a job of the WF 1 / 4 / 5 kernels whose gq carries bit 0: the INT8 shared-expert record (flash.h sh8_fix). WF 2 / 3 / 6
// (the shared-memory table variants and the companded INT4 grid, tools/mb only) have no record path: a tagged job there
// would be read through the odd pointer, so the engine launches only WF 0 / 1 / 4 / 5 (never feed records to WF 2 / 3 / 6)
__host__ __device__ constexpr bool wf_has_rec(int wf) { return wf == 1 || wf == 4 || wf == 5; }  // NF4, INT6 ([q35-int6]) and kf ([q35-kf]) layers carry INT8 records
template <int WF, typename P>
__device__ __forceinline__ bool job_s8(const P* gq) {
    if constexpr (wf_has_rec(WF)) return (reinterpret_cast<uintptr_t>(gq) & 1) != 0;
    else return false;
}
template <typename P>
__device__ __forceinline__ const P* job_untag(const P* p) {
    return reinterpret_cast<const P*>(reinterpret_cast<uintptr_t>(p) & ~(uintptr_t)1);
}
// [q35-fmt4b] WF 6 (was WF 4 on q35-fmt4b; 4 = INT6 since the q35-int6 merge): "companded INT4" (q35_fmt4.py grid qa<n>o<d>): the INT4 codes and nibble order, the magic value
// M = 1024 + c -> v = M sigma + beta = sigma (c - 8) (an HFMA2 in place of the HSUB2) -> level v (|v| + 1) (one HFMA2 with
// the free |.| operand modifier): INT4 + 1 HFMA2 per 2 weights. sigma / beta exact in fp16 (beta = -1032 sigma).
// Scratch only (tools/mb/mb_fmt4b.cu defines QE_FMT4B_MB); the engine never launches WF 6 (kf review nit).
#ifdef QE_FMT4B_MB
#ifndef QE_QA_SIGMA
#define QE_QA_SIGMA 0.125f
#endif
__device__ __forceinline__ void xh_dequant_qa(uint32_t q, uint32_t a[4]) {
    const __half2 sg = __float2half2_rn(QE_QA_SIGMA), bt = __float2half2_rn(-1032.f * QE_QA_SIGMA);
#pragma unroll
    for (int j = 0; j < 4; j++) {
        uint32_t v = ((q >> (4 * j)) & 0x000F000Fu) | 0x64006400u;
        const __half2 x = __hfma2(*reinterpret_cast<__half2*>(&v), sg, bt);
        const __half2 y = __hfma2(x, __habs2(x), x);
        a[j] = *reinterpret_cast<const uint32_t*>(&y);
    }
}
#endif  // QE_FMT4B_MB
// [q35-fmt4b / q35-kf] WF 5 (QE_Q35 checkpoint format "kf", tag mlp.experts.kf_levels): symmetric 16-level table "kf" (tools/q35_fmt4.py on master, kf grid: sign + 8 magnitudes, no 0; fp16(8 x level)). Word
// layout (offline repack): group 0 = the weights of a[0], a[1] (INT4 nibbles n0, n4, n1, n5 = k 0..3): magnitude index
// at bits 4k..4k+2, sign at bit 8k+7; group 1 = a[2], a[3] (n2, n6, n3, n7): index at bits 16+4k.., sign at bit 8k+3.
// Two byte-plane PRMTs per 4 weights (8 entries = one PRMT each), sign OR'd into the hi plane (one LOP3), two PRMTs
// interleave: ~14 instructions per word (INT4 ~12, NF4 PRMT ~21).
constexpr uint32_t kKfLo0 = 0x7a9978e3u, kKfLo1 = 0x0010bb54u, kKfHi0 = 0x413f3c35u, kKfHi1 = 0x48464443u;
__device__ __forceinline__ void xh_dequant_kf(uint32_t q, uint32_t a[4]) {
    const uint32_t s0 = q & 0x7777u, s1 = (q >> 16) & 0x7777u;
    const uint32_t lo0 = qe_prmt(kKfLo0, kKfLo1, s0), hi0 = qe_prmt(kKfHi0, kKfHi1, s0) | (q & 0x80808080u);
    const uint32_t lo1 = qe_prmt(kKfLo0, kKfLo1, s1), hi1 = qe_prmt(kKfHi0, kKfHi1, s1) | ((q << 4) & 0x80808080u);
    a[0] = qe_prmt(lo0, hi0, 0x5140u);
    a[1] = qe_prmt(lo0, hi0, 0x7362u);
    a[2] = qe_prmt(lo1, hi1, 0x5140u);
    a[3] = qe_prmt(lo1, hi1, 0x7362u);
}
// [q35-kf] INT4-order expert words (codes c = index into the ascending kf levels: c < 8 = -magnitude 7 - c, c >= 8 =
// +magnitude c - 8) -> the kf word of the WF 5 kernels (gemv_h16.cuh xh_dequant_kf, flash_pfq.cuh q_dequant_kf): slots
// n0 n4 n1 n5 = group 0 k 0..3, n2 n6 n3 n7 = group 1 k 0..3; magnitude index at bits 16 g + 4 k .. + 2, sign at bit 8 k + 7
// (group 0) / 8 k + 3 (group 1). Qwen4 builds only (the loader in flash.cu, tools/mb/kf_check.cu; kf review nit)
#ifdef QE_Q35
static __global__ void k_kf_order(uint32_t* __restrict__ w, size_t n) {
    constexpr int kg[8] = {0, 0, 1, 1, 0, 0, 1, 1}, kk[8] = {0, 2, 0, 2, 1, 3, 1, 3};  // slot j -> (group, k)
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const uint32_t v = w[i];
        uint32_t o = 0;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const uint32_t c = (v >> (4 * j)) & 15u, neg = c < 8, m = neg ? 7u - c : c - 8u;
            o |= m << (16 * kg[j] + 4 * kk[j]);
            o |= neg << (8 * kk[j] + (kg[j] ? 3 : 7));
        }
        w[i] = o;
    }
}
#endif  // QE_Q35
// [q35-int6] INT6 expert groups (QE_Q35 checkpoint format "int6", WF 4): code c = w + 32 (0..63) = low nibble (the INT4
// word, repack_w4 order) | high 2 bits << 4 from the group's high-bit plane. One 32-bit high word serves two low words
// (B = 0: the even word, B = 1: the odd one of a uint4); fragment register j's two high fields sit, for B = 0, at bits
// 4 + 2j / 20 + 2j, for B = 1 at bits {0, 2, 12, 14}[j] / + 16, so one shift puts them at bits 4-5 / 20-21 next to the
// low nibble (flash.cu k_i6_hi packs them). Weights as fp16 w / 4, exact: (1024 + c) x 0.25 - 264 in one HFMA2;
// |w / 4| <= 8 keeps the H16 bound of the INT4 integers, the group scale is taken x 4 (kI6Scale). (An INT4 layer stored
// as INT6 codes gives the INT4 kernel's results except where the 4x smaller fp16 partial sums go subnormal.)
constexpr float kI6Scale = 4.f;
template <int B>
__device__ __forceinline__ void xh_dequant_i6(uint32_t q, uint32_t h, uint32_t a[4]) {
    const __half2 k4 = __float2half2_rn(0.25f), b4 = __float2half2_rn(-264.f);
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const uint32_t hs = B == 0 ? h >> (2 * j) : j < 2 ? h << (4 - 2 * j) : h >> (2 * j + 4);
        uint32_t v = ((q >> (4 * j)) & 0x000F000Fu) | (hs & 0x00300030u) | 0x64006400u;
        const __half2 r = __hfma2(*reinterpret_cast<__half2*>(&v), k4, b4);
        a[j] = *reinterpret_cast<const uint32_t*>(&r);
    }
}
// weight format of the expert-group kernels (template WF): 0 = INT4 u = w + 8 (every checkpoint so far), 1 = NF4
// (register PRMT lookup), 2 = NF4 (shared-memory pair table t), 3 = NF4, words alternately by table and PRMT (the
// LSU and ALU pipes share the load; s = the word's index); 4 = INT6 (xh_dequant_i6: the kernels load the high-bit words
// themselves and call it through xh_dequant_wh, never through xh_dequant_w); 5 = kf (xh_dequant_kf); 6 = companded INT4
// (tools/mb scratch only)
template <int WF>
__device__ __forceinline__ void xh_dequant_w(uint32_t q, uint32_t a[4], const uint32_t* t, int s) {
    if constexpr (WF == 1) xh_dequant_nf4(q, a);
    else if constexpr (WF == 2) xh_dequant_nf4s(q, a, t);
    else if constexpr (WF == 3) { if (s & 1) xh_dequant_nf4(q, a); else xh_dequant_nf4s(q, a, t); }
    else if constexpr (WF == 4) static_assert(WF != 4, "WF 4 (INT6) goes through xh_dequant_wh (high-bit words)");
#ifdef QE_FMT4B_MB
    else if constexpr (WF == 6) xh_dequant_qa(q, a);
#else
    else if constexpr (WF == 6) static_assert(WF != 6, "WF 6 (companded INT4) is tools/mb scratch only (QE_FMT4B_MB)");
#endif
    else if constexpr (WF == 5) xh_dequant_kf(q, a);
    else xh_dequant(q, a);
}
// [q35-int6] one low word s (0..3 of its uint4, unrolled) of any format; WF 4: h = the uint4's high-bit uint2
template <int WF>
__device__ __forceinline__ void xh_dequant_wh(uint32_t q, uint2 h, uint32_t a[4], const uint32_t* t, int s) {
    if constexpr (WF == 4) {
        const uint32_t hw = s < 2 ? h.x : h.y;
        if (s & 1) xh_dequant_i6<1>(q, hw, a);
        else xh_dequant_i6<0>(q, hw, a);
    } else {
        (void)h;
        xh_dequant_w<WF>(q, a, t, s);
    }
}
// the group-scale factor of the format (INT6: weights are w / 4)
template <int WF>
__device__ __forceinline__ constexpr float wf_scale() { return WF == 4 ? kI6Scale : 1.f; }
// chunk partial h (fp16 C fragment) -> fp32 accumulators; sg / sg8 = group scale * kXhScale of rows
// g / g + 8 (exact: power of two)
__device__ __forceinline__ void xh_flush(float acc[4], uint32_t h[2], float sg, float sg8) {
    const float2 lo = __half22float2(*reinterpret_cast<__half2*>(&h[0]));
    const float2 hi = __half22float2(*reinterpret_cast<__half2*>(&h[1]));
    acc[0] = __fmaf_rn(lo.x, sg, acc[0]);
    acc[1] = __fmaf_rn(lo.y, sg, acc[1]);
    acc[2] = __fmaf_rn(hi.x, sg8, acc[2]);
    acc[3] = __fmaf_rn(hi.y, sg8, acc[3]);
    h[0] = h[1] = 0u;
}
__device__ __forceinline__ float xh_scale(bf16 s) { return __bfloat162float(s) * kXhScale; }
