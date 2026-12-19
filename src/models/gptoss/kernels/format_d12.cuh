// gpt-oss kernels: 12-bit dense weights (plan D6), lossless. Lines 1945-2035 of src/gptoss/gptoss_kernels.cuh before the split.
// Holds: D12, d12_16, d12_tail, row_dot12_2, k_gemv12, k_qkv12.
// A piece of kernels.cuh, included there inside namespace gptoss after moe_tc.cuh; not a standalone header.
// ---------------------------------------------------------------- 12-bit dense (plan D6), lossless
// byte plane: sign | exponent offset below the row's largest exponent (15 = patched) | top 3 mantissa bits;
// nibble plane: low 4 mantissa bits, two weights per byte. A weight is rebuilt as fp32 bits with exponent 127 - off
// and the row sum is scaled by 2^(base - 127) (exact); patched weights (zero, or 15+ exponents below the row's
// largest: 0.6-1.0 per row) count as 0 in the planes and are added from a per-row list by lane 0.
struct D12 {
    const uint8_t *bp, *np;      // [N][K], [N][K / 2]
    const float* sc;             // [N] 2^(base - 127)
    const int* pptr;             // [N + 1]
    const uint16_t *pcol, *pval; // patches: column, bf16 bits
};
__device__ __forceinline__ float d12_16(uint4 c, uint2 n, uint4 xa, uint4 xb) {
    const uint32_t cw[4] = {c.x, c.y, c.z, c.w}, nw[2] = {n.x, n.y};
    const uint32_t xw[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
    float d = 0.f;
#pragma unroll
    for (int j = 0; j < 16; j++) {
        const uint32_t b = (cw[j >> 2] >> (8 * (j & 3))) & 255u;
        const uint32_t eo = (b >> 3) & 15u;
        const uint32_t lo = (nw[j >> 3] >> (4 * (j & 7))) & 15u;
        const uint32_t bits = ((b & 128u) << 24) | ((127u - eo) << 23) | ((b & 7u) << 20) | (lo << 16);
        const float wv = eo == 15u ? 0.f : __uint_as_float(bits);
        d += wv * __uint_as_float((j & 1) ? (xw[j >> 1] & 0xffff0000u) : (xw[j >> 1] << 16));
    }
    return d;
}
__device__ __forceinline__ float d12_tail(const D12& w, int row, const bf16* xs, float acc) {   // lane 0
    acc *= w.sc[row];
    for (int p = w.pptr[row]; p < w.pptr[row + 1]; p++)
        acc += __uint_as_float((uint32_t)w.pval[p] << 16) * bf2f(xs[w.pcol[p]]);
    return acc;
}
// two rows at once (as row_dot2)
__device__ __forceinline__ void row_dot12_2(const D12& w, int ra, int rb, const bf16* xs, int K, int lane, float& oa, float& ob) {
    const uint8_t *ba = w.bp + (size_t)ra * K, *bb = w.bp + (size_t)rb * K;
    const uint8_t *na = w.np + (size_t)ra * (K / 2), *nb = w.np + (size_t)rb * (K / 2);
    float a = 0.f, b = 0.f;
    for (int e0 = lane * 16; e0 < K; e0 += 512) {
        const uint4 ca = *(const uint4*)(ba + e0), cb = *(const uint4*)(bb + e0);
        const uint2 qa = *(const uint2*)(na + e0 / 2), qb = *(const uint2*)(nb + e0 / 2);
        const uint4 xa = *(const uint4*)(xs + e0), xb = *(const uint4*)(xs + e0 + 8);
        a += d12_16(ca, qa, xa, xb);
        b += d12_16(cb, qb, xa, xb);
    }
    oa = warp_sum(a);
    ob = warp_sum(b);
}
// k_gemv on the 12-bit layout: 2 rows per warp at once, 16 rows per block
__global__ void __launch_bounds__(256) k_gemv12(const __grid_constant__ D12 w, int N, int K, const bf16* x, const bf16* bias, float* out) {
    const int r0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 2, lane = threadIdx.x & 31;
    if (r0 >= N) return;
    const int r1 = min(r0 + 1, N - 1);
    float a, b;
    row_dot12_2(w, r0, r1, x, K, lane, a, b);
    if (lane) return;
    out[r0] = d12_tail(w, r0, x, a) + (bias ? bf2f(bias[r0]) : 0.f);
    if (r0 + 1 < N) out[r0 + 1] = d12_tail(w, r0 + 1, x, b) + (bias ? bf2f(bias[r0 + 1]) : 0.f);
}
// k_qkv on the 12-bit layout (same pairing, RoPE and stores)
__global__ void __launch_bounds__(256) k_qkv12(const __grid_constant__ D12 w, const bf16* bias, const bf16* x, int nq, int kvn,
                                               const int* posp, const float* invf, float att, float* q, bf16* Kd,
                                               bf16* Vd, int ring) {
    const int pair = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int head = pair >> 5, d = pair & 31;
    if (head >= nq + 2 * kvn) return;
    const int r0 = head * 64 + d, r1 = r0 + 32;
    float a, b;
    row_dot12_2(w, r0, r1, x, 2880, lane, a, b);
    if (lane) return;
    a = d12_tail(w, r0, x, a) + bf2f(bias[r0]);
    b = d12_tail(w, r1, x, b) + bf2f(bias[r1]);
    const int pos = *posp;
    if (head < nq + kvn) {
        const float fr = (float)pos * invf[d];
        const float c = cosf(fr) * att, s = sinf(fr) * att;
        const float x1 = a * c - b * s, x2 = b * c + a * s;
        a = x1;
        b = x2;
    }
    if (head < nq) {
        q[r0] = a;
        q[r1] = b;
        return;
    }
    const size_t row = ring == 2 ? (size_t)0 : ring ? (size_t)(pos & 255) : (size_t)pos;
    const bool isk = head < nq + kvn;
    bf16* dst = (isk ? Kd : Vd) + (row * kvn + (head - nq - (isk ? 0 : kvn))) * 64;
    dst[d] = __float2bfloat16_rn(a);
    dst[d + 32] = __float2bfloat16_rn(b);
}

