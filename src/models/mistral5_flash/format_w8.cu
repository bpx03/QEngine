#include "format_w8.h"
#include <cuda_bf16.h>
#include <algorithm>

namespace m5 {
__global__ void __launch_bounds__(256) w8_quant_k(const bf16* __restrict__ w, int K, int8_t* __restrict__ q, bf16* __restrict__ s) {
    const int G = K / W8G;
    const int n = blockIdx.x, g = blockIdx.y * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (g >= G) return;
    const size_t o = (size_t)n * K + (size_t)g * W8G + lane * 4;
    float v[4], am = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) { v[i] = __bfloat162float(w[o + i]); am = fmaxf(am, fabsf(v[i])); }
#pragma unroll
    for (int k = 16; k > 0; k >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, k));
    const bf16 sbh = __float2bfloat16_ru(am / 127.f);  // rounded up: |w| / s <= 127
    const float sc = __bfloat162float(sbh);
    char4 c;
    signed char t[4];
#pragma unroll
    for (int i = 0; i < 4; i++) t[i] = am > 0.f ? (signed char)fminf(fmaxf(rintf(v[i] / sc), -127.f), 127.f) : (signed char)0;
    c.x = t[0]; c.y = t[1]; c.z = t[2]; c.w = t[3];
    *reinterpret_cast<char4*>(q + o) = c;
    if (lane == 0) s[(size_t)n * G + g] = sbh;
}
void k_w8_quant(const bf16* w, int N, int K, int8_t* q, bf16* s, cudaStream_t st) {
    w8_quant_k<<<dim3(N, (K / W8G + 7) / 8), 256, 0, st>>>(w, K, q, s);
}

__global__ void w8_deq_k(const int8_t* __restrict__ q, const bf16* __restrict__ s, int K, size_t total8, int part, bf16* __restrict__ out) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= total8) return;
    const size_t e0 = i * 8, n = e0 / K;
    const int k = (int)(e0 - n * K);
    const float sc = __bfloat162float(s[n * (K / W8G) + k / W8G]);
    const int2 v = *reinterpret_cast<const int2*>(q + e0);
    const signed char* b = reinterpret_cast<const signed char*>(&v);
    __align__(16) bf16 o[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const float f = (float)b[j] * sc;
        const bf16 hi = __float2bfloat16_rn(f);
        o[j] = part == 0 ? hi : __float2bfloat16_rn(f - __bfloat162float(hi));
    }
    *reinterpret_cast<uint4*>(out + e0) = *reinterpret_cast<const uint4*>(o);
}
void k_w8_dequant(const int8_t* q, const bf16* s, int N, int K, int part, bf16* out, cudaStream_t st) {
    const size_t t8 = (size_t)N * K / 8;
    w8_deq_k<<<(unsigned)((t8 + 255) / 256), 256, 0, st>>>(q, s, K, t8, part, out);
}

// 16 int8 -> exact floats: the byte (offset to unsigned) becomes the low mantissa byte of 2^23
__device__ __forceinline__ void dec16(uint4 v, float* f) {
    const unsigned u[4] = {v.x ^ 0x80808080u, v.y ^ 0x80808080u, v.z ^ 0x80808080u, v.w ^ 0x80808080u};
#pragma unroll
    for (int j = 0; j < 4; j++) {
        f[j * 4 + 0] = __uint_as_float(__byte_perm(u[j], 0x4B000000u, 0x7440)) - 8388736.f;
        f[j * 4 + 1] = __uint_as_float(__byte_perm(u[j], 0x4B000000u, 0x7441)) - 8388736.f;
        f[j * 4 + 2] = __uint_as_float(__byte_perm(u[j], 0x4B000000u, 0x7442)) - 8388736.f;
        f[j * 4 + 3] = __uint_as_float(__byte_perm(u[j], 0x4B000000u, 0x7443)) - 8388736.f;
    }
}
__device__ __forceinline__ float dot16(const float* w, uint4 a, uint4 b) {
    float d = w[0] * __uint_as_float(a.x << 16);
    d = fmaf(w[1], __uint_as_float(a.x & 0xffff0000u), d);
    d = fmaf(w[2], __uint_as_float(a.y << 16), d);
    d = fmaf(w[3], __uint_as_float(a.y & 0xffff0000u), d);
    d = fmaf(w[4], __uint_as_float(a.z << 16), d);
    d = fmaf(w[5], __uint_as_float(a.z & 0xffff0000u), d);
    d = fmaf(w[6], __uint_as_float(a.w << 16), d);
    d = fmaf(w[7], __uint_as_float(a.w & 0xffff0000u), d);
    d = fmaf(w[8], __uint_as_float(b.x << 16), d);
    d = fmaf(w[9], __uint_as_float(b.x & 0xffff0000u), d);
    d = fmaf(w[10], __uint_as_float(b.y << 16), d);
    d = fmaf(w[11], __uint_as_float(b.y & 0xffff0000u), d);
    d = fmaf(w[12], __uint_as_float(b.z << 16), d);
    d = fmaf(w[13], __uint_as_float(b.z & 0xffff0000u), d);
    d = fmaf(w[14], __uint_as_float(b.w << 16), d);
    d = fmaf(w[15], __uint_as_float(b.w & 0xffff0000u), d);
    return d;
}
// y[m][n] = x[m] . W[n] (+ beta y) for BF16 W [N][K], M <= 2 rows: a block per 2 rows, 4 warps per row over K quarters,
// x rows in shared memory
__global__ void __launch_bounds__(256) bf_gemv_k(const bf16* __restrict__ x, int ldx, const bf16* __restrict__ wt, int N, int K, float* __restrict__ y, int ldy,
                                                 int M, float beta) {
    extern __shared__ __align__(16) unsigned char smem[];
    bf16* xs = reinterpret_cast<bf16*>(smem);
    __shared__ float red[8][2];
    for (int i = threadIdx.x * 8; i < M * K; i += 256 * 8) {
        const int m = i / K, k = i - m * K;
        *reinterpret_cast<uint4*>(xs + i) = *reinterpret_cast<const uint4*>(x + (size_t)m * ldx + k);
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, rsub = wp >> 2, part = wp & 3;
    const int n = blockIdx.x * 2 + rsub;
    float acc[2] = {0.f, 0.f};
    if (n < N) {
        const bf16* wr = wt + (size_t)n * K;
        const int kq = K / 4, kb = part * kq;
#pragma unroll 4
        for (int k0 = kb + lane * 8; k0 < kb + kq; k0 += 256) {
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wr + k0));
            float f[8];
            f[0] = __uint_as_float(wv.x << 16); f[1] = __uint_as_float(wv.x & 0xffff0000u);
            f[2] = __uint_as_float(wv.y << 16); f[3] = __uint_as_float(wv.y & 0xffff0000u);
            f[4] = __uint_as_float(wv.z << 16); f[5] = __uint_as_float(wv.z & 0xffff0000u);
            f[6] = __uint_as_float(wv.w << 16); f[7] = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
            for (int m = 0; m < 2; m++) {
                if (m < M) {
                    const uint4 a = *reinterpret_cast<const uint4*>(xs + (size_t)m * K + k0);
                    float dd = f[0] * __uint_as_float(a.x << 16);
                    dd = fmaf(f[1], __uint_as_float(a.x & 0xffff0000u), dd);
                    dd = fmaf(f[2], __uint_as_float(a.y << 16), dd);
                    dd = fmaf(f[3], __uint_as_float(a.y & 0xffff0000u), dd);
                    dd = fmaf(f[4], __uint_as_float(a.z << 16), dd);
                    dd = fmaf(f[5], __uint_as_float(a.z & 0xffff0000u), dd);
                    dd = fmaf(f[6], __uint_as_float(a.w << 16), dd);
                    dd = fmaf(f[7], __uint_as_float(a.w & 0xffff0000u), dd);
                    acc[m] += dd;
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < 2; m++) {
        float v = acc[m];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
        if (lane == 0) red[wp][m] = v;
    }
    __syncthreads();
    if (threadIdx.x < 4) {
        const int rs = threadIdx.x >> 1, m = threadIdx.x & 1, nn = blockIdx.x * 2 + rs;
        if (m < M && nn < N) {
            const float v = red[rs * 4][m] + red[rs * 4 + 1][m] + red[rs * 4 + 2][m] + red[rs * 4 + 3][m];
            y[(size_t)m * ldy + nn] = beta != 0.f ? v + beta * y[(size_t)m * ldy + nn] : v;
        }
    }
}
void k_bf_gemv(const bf16* x, int ldx, const bf16* wt, int N, int K, float* y, int ldy, int M, float beta, cudaStream_t st) {
    bf_gemv_k<<<(N + 1) / 2, 256, (size_t)M * K * 2, st>>>(x, ldx, wt, N, K, y, ldy, M, beta);
}
// LPR lanes per row; every lane reads 16 weights (16 bytes) per step, so a step covers 16*LPR elements of K
template <int LPR>
__global__ void __launch_bounds__(256) w8_gemv_k(const bf16* __restrict__ x, int ldx, const int8_t* __restrict__ q, const bf16* __restrict__ s,
                                                 int N, int K, float* __restrict__ y, int ldy, int M, float beta) {
    constexpr int RPW = 32 / LPR;
    const int lane = threadIdx.x & 31, sub = lane % LPR, rw = lane / LPR;
    const int warp = (blockIdx.x * 256 + threadIdx.x) >> 5, nwarp = gridDim.x * 8;
    const int G = K / W8G;
    for (int n0 = warp * RPW; n0 < N; n0 += nwarp * RPW) {
        const int n = n0 + rw;
        const bool ok = n < N;
        float acc[8];
#pragma unroll
        for (int m = 0; m < 8; m++) acc[m] = 0.f;
        if (ok) {
            const int8_t* qr = q + (size_t)n * K;
            const bf16* sr = s + (size_t)n * G;
#pragma unroll 4
            for (int k0 = sub * 16; k0 < K; k0 += LPR * 16) {
                const uint4 wv = __ldg(reinterpret_cast<const uint4*>(qr + k0));
                const float sc = __bfloat162float(__ldg(sr + (k0 >> 7)));
                float w[16];
                dec16(wv, w);
#pragma unroll
                for (int m = 0; m < 8; m++) {
                    if (m < M) {
                        const bf16* xm = x + (size_t)m * ldx + k0;
                        const uint4 a = *reinterpret_cast<const uint4*>(xm);
                        const uint4 b = *reinterpret_cast<const uint4*>(xm + 8);
                        acc[m] = fmaf(dot16(w, a, b), sc, acc[m]);
                    }
                }
            }
        }
#pragma unroll
        for (int m = 0; m < 8; m++) {
            if (m < M) {
                float v = acc[m];
#pragma unroll
                for (int o = LPR / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
                if (ok && sub == 0) {
                    float* yp = y + (size_t)m * ldy + n;
                    *yp = beta != 0.f ? v + beta * *yp : v;
                }
            }
        }
    }
}
void k_w8_gemv(const bf16* x, int ldx, const int8_t* q, const bf16* s, int N, int K, float* y, int ldy, int M, float beta, cudaStream_t st) {
    auto blocks = [&](int rpw) { return (unsigned)std::min<long>(((long)N + 8L * rpw - 1) / (8L * rpw), 82L * 24); };
    if (K % (16 * 32) == 0) w8_gemv_k<32><<<blocks(1), 256, 0, st>>>(x, ldx, q, s, N, K, y, ldy, M, beta);
    else if (K % (16 * 16) == 0) w8_gemv_k<16><<<blocks(2), 256, 0, st>>>(x, ldx, q, s, N, K, y, ldy, M, beta);
    else w8_gemv_k<8><<<blocks(4), 256, 0, st>>>(x, ldx, q, s, N, K, y, ldy, M, beta);  // K % 128 == 0 always
}

// ---- fragment order: per 16-row tile R and 128-group G a 2048-byte block, 4 planes of 512 bytes (k-tiles 2p, 2p+1),
// lane l = 4g + t holds 16 bytes per plane: per k-tile [W[g][2t], W[g][2t+1], W[g+8][2t], W[g+8][2t+1],
// W[g][2t+8], W[g][2t+9], W[g+8][2t+8], W[g+8][2t+9]] (the m16n8k16 A fragment of that lane), rows padded to 16.
__host__ __device__ __forceinline__ size_t frag_off(int n, int k, int NG) {
    const int R = n >> 4, rr = n & 15, g = rr & 7, hi = rr >> 3;
    const int G = k >> 7, kk = k & 127, kt = kk >> 4, kin = kk & 15, t = (kin & 7) >> 1;
    return ((size_t)R * NG + G) * 2048 + (size_t)(kt >> 1) * 512 + (size_t)(g * 4 + t) * 16 + (kt & 1) * 8 + ((kin >> 3) << 2) + hi * 2 + (kin & 1);
}
__global__ void w8_frag_k(const int8_t* __restrict__ src, int N, int K, int8_t* __restrict__ dst, size_t total) {
    const int NG = K >> 7;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
        const int n = (int)(i / K), k = (int)(i - (size_t)n * K);
        dst[frag_off(n, k, NG)] = n < N ? src[(size_t)n * K + k] : (int8_t)0;
    }
}
void k_w8_to_frag(const int8_t* src, int N, int K, int8_t* dst, cudaStream_t st) {
    const size_t total = (size_t)((N + 15) / 16 * 16) * K;
    w8_frag_k<<<(unsigned)std::min<size_t>((total + 255) / 256, 82 * 64), 256, 0, st>>>(src, N, K, dst, total);
}
// signed byte sel (0..3) of w as an exact float (the byte, offset to unsigned, as the low mantissa byte of 2^23)
__device__ __forceinline__ float i8f(uint32_t u, uint32_t sel) { return __uint_as_float(__byte_perm(u, 0x4B000000u, sel)) - 8388736.f; }
__device__ __forceinline__ uint32_t bf2(float a, float b) {
    __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void mma_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// one 16-row tile per block, 4 warps split the 128-groups; token rows g < M are the MMA's n columns
__global__ void __launch_bounds__(128) w8mma_k(const bf16* __restrict__ x, int ldx, const uint8_t* __restrict__ qf, const bf16* __restrict__ s, int N, int K,
                                               float* __restrict__ y, int ldy, int M, float beta) {
    const int R = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int NG = K >> 7, na = R * 16 + g, nb = na + 8;
    const uint8_t* tb = qf + (size_t)R * NG * 2048 + lane * 16;
    const bool xok = g < M;
    const bf16* xg = x + (size_t)(xok ? g : 0) * ldx + 2 * t;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int G = warp; G < NG; G += 4) {
        const uint4* bp = reinterpret_cast<const uint4*>(tb + (size_t)G * 2048);
        uint4 wv[4];
#pragma unroll
        for (int p = 0; p < 4; p++) wv[p] = __ldg(bp + p * 32);
        const float sa = na < N ? __bfloat162float(__ldg(s + (size_t)na * NG + G)) : 0.f, sb = nb < N ? __bfloat162float(__ldg(s + (size_t)nb * NG + G)) : 0.f;
        const bf16* xk = xg + (size_t)G * 128;
        float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kt = 0; kt < 8; kt++) {
            const uint4 v = wv[kt >> 1];
            const uint32_t w0 = ((kt & 1) ? v.z : v.x) ^ 0x80808080u, w1 = ((kt & 1) ? v.w : v.y) ^ 0x80808080u;
            uint32_t a[4];
            a[0] = bf2(i8f(w0, 0x7440), i8f(w0, 0x7441));
            a[1] = bf2(i8f(w0, 0x7442), i8f(w0, 0x7443));
            a[2] = bf2(i8f(w1, 0x7440), i8f(w1, 0x7441));
            a[3] = bf2(i8f(w1, 0x7442), i8f(w1, 0x7443));
            const uint32_t b0 = xok ? *reinterpret_cast<const uint32_t*>(xk + kt * 16) : 0u;
            const uint32_t b1 = xok ? *reinterpret_cast<const uint32_t*>(xk + kt * 16 + 8) : 0u;
            mma_bf16(c, a, b0, b1);
        }
        acc[0] = fmaf(c[0], sa, acc[0]);
        acc[1] = fmaf(c[1], sa, acc[1]);
        acc[2] = fmaf(c[2], sb, acc[2]);
        acc[3] = fmaf(c[3], sb, acc[3]);
    }
    __shared__ float red[4][32][4];
#pragma unroll
    for (int q = 0; q < 4; q++) red[warp][lane][q] = acc[q];
    __syncthreads();
    if (warp == 0) {
        float r[4];
#pragma unroll
        for (int q = 0; q < 4; q++) r[q] = red[0][lane][q] + red[1][lane][q] + red[2][lane][q] + red[3][lane][q];
        const int m0 = 2 * t, m1 = 2 * t + 1;
        auto put = [&](int m, int n, float v) {
            float* yp = y + (size_t)m * ldy + n;
            *yp = beta != 0.f ? v + beta * *yp : v;
        };
        if (m0 < M) { if (na < N) put(m0, na, r[0]); if (nb < N) put(m0, nb, r[2]); }
        if (m1 < M) { if (na < N) put(m1, na, r[1]); if (nb < N) put(m1, nb, r[3]); }
    }
}
// v2: WARPS warps per 16-row tile split the 128-groups, and each warp keeps the next group's weights, scales and x
// operands in flight while it runs the current one (small N gets 8-16 warps per tile to fill the GPU)
static bool g_w8v2 = true;
constexpr int W8S = 4, W8T = 256;  // split-K: at most W8S blocks per tile, for at most W8T tiles
__device__ float g_w8part[W8T * W8S * 32 * 4];
__device__ int g_w8cnt[W8T];
static int g_w8split = 1;
void k_w8_set_v2(bool on) { g_w8v2 = on; }
void k_w8_set_split(int s) { g_w8split = std::max(1, std::min(W8S, s)); }
template <int WARPS>
__global__ void __launch_bounds__(WARPS * 32) w8mma2_k(const bf16* __restrict__ x, int ldx, const uint8_t* __restrict__ qf, const bf16* __restrict__ s, int N,
                                                       int K, float* __restrict__ y, int ldy, int M, float beta) {
    const int R = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int NG = K >> 7, na = R * 16 + g, nb = na + 8, S = gridDim.y, h = blockIdx.y;
    const int Gb = NG * h / S, Ge = NG * (h + 1) / S;
    const uint8_t* tb = qf + (size_t)R * NG * 2048 + lane * 16;
    const bool xok = g < M, aok = na < N, bok = nb < N;
    const bf16* xg = x + (size_t)(xok ? g : 0) * ldx + 2 * t;
    const bf16* sap = s + (size_t)(aok ? na : 0) * NG;
    const bf16* sbp = s + (size_t)(bok ? nb : 0) * NG;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    uint4 wv[4];
    uint32_t xv[16];
    float sa = 0.f, sb = 0.f;
    auto fetch = [&](int G, uint4* w, uint32_t* xs, float& a, float& b) {
        const uint4* bp = reinterpret_cast<const uint4*>(tb + (size_t)G * 2048);
#pragma unroll
        for (int p = 0; p < 4; p++) w[p] = __ldg(bp + p * 32);
        a = aok ? __bfloat162float(__ldg(sap + G)) : 0.f;
        b = bok ? __bfloat162float(__ldg(sbp + G)) : 0.f;
        const bf16* xk = xg + (size_t)G * 128;
#pragma unroll
        for (int kt = 0; kt < 8; kt++) {
            xs[2 * kt] = xok ? __ldg(reinterpret_cast<const unsigned int*>(xk + kt * 16)) : 0u;
            xs[2 * kt + 1] = xok ? __ldg(reinterpret_cast<const unsigned int*>(xk + kt * 16 + 8)) : 0u;
        }
    };
    int G = Gb + warp;
    if (G < Ge) fetch(G, wv, xv, sa, sb);
    for (; G < Ge; G += WARPS) {
        uint4 wn[4];
        uint32_t xn[16];
        float san = 0.f, sbn = 0.f;
        if (G + WARPS < Ge) fetch(G + WARPS, wn, xn, san, sbn);
        float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kt = 0; kt < 8; kt++) {
            const uint4 v = wv[kt >> 1];
            const uint32_t w0 = ((kt & 1) ? v.z : v.x) ^ 0x80808080u, w1 = ((kt & 1) ? v.w : v.y) ^ 0x80808080u;
            uint32_t a[4];
            a[0] = bf2(i8f(w0, 0x7440), i8f(w0, 0x7441));
            a[1] = bf2(i8f(w0, 0x7442), i8f(w0, 0x7443));
            a[2] = bf2(i8f(w1, 0x7440), i8f(w1, 0x7441));
            a[3] = bf2(i8f(w1, 0x7442), i8f(w1, 0x7443));
            mma_bf16(c, a, xv[2 * kt], xv[2 * kt + 1]);
        }
        acc[0] = fmaf(c[0], sa, acc[0]);
        acc[1] = fmaf(c[1], sa, acc[1]);
        acc[2] = fmaf(c[2], sb, acc[2]);
        acc[3] = fmaf(c[3], sb, acc[3]);
#pragma unroll
        for (int p = 0; p < 4; p++) wv[p] = wn[p];
#pragma unroll
        for (int p = 0; p < 16; p++) xv[p] = xn[p];
        sa = san;
        sb = sbn;
    }
    __shared__ float red[WARPS][32][4];
#pragma unroll
    for (int q = 0; q < 4; q++) red[warp][lane][q] = acc[q];
    __syncthreads();
    __shared__ int last;
    float r[4];
    if (warp == 0) {
#pragma unroll
        for (int q = 0; q < 4; q++) {
            float v = 0.f;
#pragma unroll
            for (int w = 0; w < WARPS; w++) v += red[w][lane][q];
            r[q] = v;
        }
        if (S > 1) {
            __stcg(reinterpret_cast<float4*>(g_w8part) + ((size_t)R * W8S + h) * 32 + lane, make_float4(r[0], r[1], r[2], r[3]));
            __threadfence();
        }
    }
    if (S > 1) {
        __syncthreads();
        if (threadIdx.x == 0) last = atomicAdd(g_w8cnt + R, 1) == S - 1;
        __syncthreads();
        if (!last) return;
        if (warp == 0) {
            __threadfence();
            float4 a = __ldcg(reinterpret_cast<const float4*>(g_w8part) + (size_t)R * W8S * 32 + lane);
            for (int j = 1; j < S; j++) {
                const float4 b = __ldcg(reinterpret_cast<const float4*>(g_w8part) + ((size_t)R * W8S + j) * 32 + lane);
                a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
            }
            r[0] = a.x; r[1] = a.y; r[2] = a.z; r[3] = a.w;
            if (lane == 0) g_w8cnt[R] = 0;
        }
    }
    if (warp == 0) {
        const int m0 = 2 * t, m1 = 2 * t + 1;
        auto put = [&](int m, int n, float v) {
            float* yp = y + (size_t)m * ldy + n;
            *yp = beta != 0.f ? v + beta * *yp : v;
        };
        if (m0 < M) { if (aok) put(m0, na, r[0]); if (bok) put(m0, nb, r[2]); }
        if (m1 < M) { if (aok) put(m1, na, r[1]); if (bok) put(m1, nb, r[3]); }
    }
}
void k_w8_mma(const bf16* x, int ldx, const int8_t* qf, const bf16* s, int N, int K, float* y, int ldy, int M, float beta, cudaStream_t st) {
    const int tiles = (N + 15) / 16, NG = K >> 7;
    const uint8_t* q = reinterpret_cast<const uint8_t*>(qf);
    if (!g_w8v2) w8mma_k<<<tiles, 128, 0, st>>>(x, ldx, q, s, N, K, y, ldy, M, beta);
    else if (tiles <= 128 && NG >= 32 && g_w8split > 1) w8mma2_k<16><<<dim3(tiles, g_w8split), 512, 0, st>>>(x, ldx, q, s, N, K, y, ldy, M, beta);
    else if (tiles <= 200 && NG >= 32) w8mma2_k<16><<<tiles, 512, 0, st>>>(x, ldx, q, s, N, K, y, ldy, M, beta);
    else if (tiles <= 320 && NG >= 16) w8mma2_k<8><<<tiles, 256, 0, st>>>(x, ldx, q, s, N, K, y, ldy, M, beta);
    else w8mma2_k<4><<<tiles, 128, 0, st>>>(x, ldx, q, s, N, K, y, ldy, M, beta);
}
// prefill: BF16 hi/lo of q*s from the fragment order (each thread one 16-byte lane chunk: 2 k-tiles, rows g and g+8)
__global__ void w8_deqf_k(const uint8_t* __restrict__ qf, const bf16* __restrict__ s, int N, int K, int part, bf16* __restrict__ out, size_t nchunk) {
    const int NG = K >> 7;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < nchunk; i += (size_t)gridDim.x * blockDim.x) {
        const size_t blk = i >> 7;
        const int p = (int)((i >> 5) & 3), lane = (int)(i & 31), g = lane >> 2, t = lane & 3;
        const int R = (int)(blk / NG), G = (int)(blk - (size_t)R * NG);
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(qf) + i);
        const int na = R * 16 + g, nb = na + 8;
        const float sa = na < N ? __bfloat162float(s[(size_t)na * NG + G]) : 0.f, sb = nb < N ? __bfloat162float(s[(size_t)nb * NG + G]) : 0.f;
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int kt = 2 * p + h, k0 = G * 128 + kt * 16 + 2 * t;
            const uint32_t w0 = (h ? v.z : v.x) ^ 0x80808080u, w1 = (h ? v.w : v.y) ^ 0x80808080u;
            const float f[8] = {i8f(w0, 0x7440) * sa, i8f(w0, 0x7441) * sa, i8f(w0, 0x7442) * sb, i8f(w0, 0x7443) * sb,
                                i8f(w1, 0x7440) * sa, i8f(w1, 0x7441) * sa, i8f(w1, 0x7442) * sb, i8f(w1, 0x7443) * sb};
            uint32_t o[4];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const __nv_bfloat162 hi = __floats2bfloat162_rn(f[2 * j], f[2 * j + 1]);
                if (part == 0) o[j] = *reinterpret_cast<const uint32_t*>(&hi);
                else {
                    const float2 hf = __bfloat1622float2(hi);
                    o[j] = bf2(f[2 * j] - hf.x, f[2 * j + 1] - hf.y);
                }
            }
            if (na < N) {
                *reinterpret_cast<uint32_t*>(out + (size_t)na * K + k0) = o[0];
                *reinterpret_cast<uint32_t*>(out + (size_t)na * K + k0 + 8) = o[2];
            }
            if (nb < N) {
                *reinterpret_cast<uint32_t*>(out + (size_t)nb * K + k0) = o[1];
                *reinterpret_cast<uint32_t*>(out + (size_t)nb * K + k0 + 8) = o[3];
            }
        }
    }
}
void k_w8_dequant_frag(const int8_t* qf, const bf16* s, int N, int K, int part, bf16* out, cudaStream_t st) {
    const size_t nchunk = (size_t)((N + 15) / 16) * (K / 128) * 128;
    w8_deqf_k<<<(unsigned)std::min<size_t>((nchunk + 255) / 256, 82 * 32), 256, 0, st>>>(reinterpret_cast<const uint8_t*>(qf), s, N, K, part, out, nchunk);
}
}  // namespace m5
