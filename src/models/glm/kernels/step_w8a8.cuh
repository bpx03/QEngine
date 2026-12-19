// GLM kernels: W8A8 (two-pass int8 activations) GEMV for decode rows. Lines 3066-3370 of src/glm/glm_kernels.cu before the split.
// Holds: k_qx, quant_x, bf2f_, k_gemv8q, k_gemv8qt, unpack4, gemv4q_body, k_gemv4q, k_gemv4q_mb, gemv4q, k_dq4, dequant4, gemv8q, k_untile and more (each top-level name is in the piece).
// A piece of kernels.cu, included there inside namespace glm after format_int8.cuh; not a standalone header.
// ---------------------------------------------------------------- W8A8 (two-pass int8 activations) GEMV for decode rows

// x [T][ldx] (fp32 or bf16) -> per 128-group: q1 = round(x / s), q2 = round((x - q1 s) / (s / 254)); xq [2][T][K], xs [2][T][K/128]
template <class XT>
__global__ void k_qx(const XT* x, int ldx, int K, int T, int8_t* xq, float* xs) {
    const int g = blockIdx.x, t = blockIdx.y, ln = threadIdx.x;  // one warp per (group, row), 4 values per lane
    float v[4], m = 0.f;
    for (int j = 0; j < 4; j++) {
        const XT a = x[(size_t)t * ldx + g * 128 + ln * 4 + j];
        v[j] = (float)a;
        m = fmaxf(m, fabsf(v[j]));
    }
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float s = m > 0.f ? m / 127.f : 1.f, s2 = s / 254.f;
    for (int j = 0; j < 4; j++) {
        const int q1 = max(-127, min(127, __float2int_rn(v[j] / s)));
        const int q2 = max(-127, min(127, __float2int_rn((v[j] - q1 * s) / s2)));
        xq[(size_t)t * K + g * 128 + ln * 4 + j] = (int8_t)q1;
        xq[(size_t)(T + t) * K + g * 128 + ln * 4 + j] = (int8_t)q2;
    }
    if (ln == 0) { xs[(size_t)t * (K / 128) + g] = s; xs[(size_t)(T + t) * (K / 128) + g] = s2; }
}
template <class XT>
void quant_x(const XT* x, int ldx, int K, int T, int8_t* xq, float* xs, cudaStream_t st) {
    k_qx<XT><<<dim3(K / 128, T), 32, 0, st>>>(x, ldx, K, T, xq, xs);
}
template void quant_x<float>(const float*, int, int, int, int8_t*, float*, cudaStream_t);
template void quant_x<bf16>(const bf16*, int, int, int, int8_t*, float*, cudaStream_t);
__device__ __forceinline__ float bf2f_(bf16 v) { return __bfloat162float(v); }

// y[t][n] (+)= sum_k W[n][k] x[t][k]; W int8 * s[n][k/128]; warp per row, lane = 16 k per step, dp4a
__global__ void __launch_bounds__(256) k_gemv8q(const int8_t* q, const float* s, int N, int K, const int8_t* xq,
                                                const float* xs, float* y, int ldy, int T, bool acc) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5), ln = threadIdx.x & 31;
    if (n >= N) return;
    const int8_t* r = q + (size_t)n * K;
    const int G = K / 128;
    float a[MAXR];
#pragma unroll
    for (int t = 0; t < MAXR; t++) a[t] = 0.f;
    constexpr int U = 4;
    for (int kb = ln * 16; kb < K; kb += 512 * U) {
        int4 w4[U];
        float ws[U];
#pragma unroll
        for (int u = 0; u < U; u++) {
            const int k = kb + u * 512;
            if (k < K) { w4[u] = __ldg(reinterpret_cast<const int4*>(r + k)); ws[u] = __ldg(s + (size_t)n * G + k / 128); }
        }
#pragma unroll
        for (int u = 0; u < U; u++) {
            const int k = kb + u * 512;
            if (k >= K) break;
            const int g = k / 128;
#pragma unroll
            for (int t = 0; t < MAXR; t++) {
                if (t >= T) break;
                const int4 x1 = *reinterpret_cast<const int4*>(xq + (size_t)t * K + k);
                const int4 x2 = *reinterpret_cast<const int4*>(xq + (size_t)(T + t) * K + k);
                int d1 = __dp4a(w4[u].x, x1.x, 0);
                d1 = __dp4a(w4[u].y, x1.y, d1); d1 = __dp4a(w4[u].z, x1.z, d1); d1 = __dp4a(w4[u].w, x1.w, d1);
                int d2 = __dp4a(w4[u].x, x2.x, 0);
                d2 = __dp4a(w4[u].y, x2.y, d2); d2 = __dp4a(w4[u].z, x2.z, d2); d2 = __dp4a(w4[u].w, x2.w, d2);
                a[t] += ((float)d1 * xs[(size_t)t * G + g] + (float)d2 * xs[(size_t)(T + t) * G + g]) * ws[u];
            }
        }
    }
#pragma unroll
    for (int t = 0; t < MAXR; t++) {
        if (t >= T) break;
        float v = a[t];
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (ln == 0) {
            float* yo = y + (size_t)t * ldy + n;
            *yo = acc ? *yo + v : v;
        }
    }
}
// decode row counts (T <= 4) with T known at compile time: same arithmetic and order as k_gemv8q, fewer registers and
// no runtime row loop (the generic kernel's 16-row accumulators cost occupancy)
template <int T, int U = 8>  // round 13: U = k steps loaded ahead (U = 4 tested: slower at T = 3, INT8 rows need one round)
__global__ void __launch_bounds__(256) k_gemv8qt(const int8_t* q, const float* s, int N, int K, const int8_t* xq,
                                                 const float* xs, float* y, int ldy, bool acc, const int* dp = nullptr,
                                                 int nskip = 0) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5), ln = threadIdx.x & 31;
    if (n >= N) return;
    // round 27 (D4 b): rows from nskip on (the MLA indexer's wq_b) are not needed while every row of the step attends
    // densely (position + 1 <= TOPB pools); whole blocks exit (nskip is a multiple of 8)
    if (dp && n >= nskip && (*dp + T) / POOL <= TOPB) return;
    const int8_t* r = q + (size_t)n * K;
    const int G = K / 128;
    float a[T];
#pragma unroll
    for (int t = 0; t < T; t++) a[t] = 0.f;
    for (int kb = ln * 16; kb < K; kb += 512 * U) {
        int4 w4[U];
        float ws[U];
#pragma unroll
        for (int u = 0; u < U; u++) {
            const int k = kb + u * 512;
            if (k < K) { w4[u] = __ldg(reinterpret_cast<const int4*>(r + k)); ws[u] = __ldg(s + (size_t)n * G + k / 128); }
        }
#pragma unroll
        for (int u = 0; u < U; u++) {
            const int k = kb + u * 512;
            if (k >= K) break;
            const int g = k / 128;
#pragma unroll
            for (int t = 0; t < T; t++) {
                const int4 x1 = *reinterpret_cast<const int4*>(xq + (size_t)t * K + k);
                const int4 x2 = *reinterpret_cast<const int4*>(xq + (size_t)(T + t) * K + k);
                int d1 = __dp4a(w4[u].x, x1.x, 0);
                d1 = __dp4a(w4[u].y, x1.y, d1); d1 = __dp4a(w4[u].z, x1.z, d1); d1 = __dp4a(w4[u].w, x1.w, d1);
                int d2 = __dp4a(w4[u].x, x2.x, 0);
                d2 = __dp4a(w4[u].y, x2.y, d2); d2 = __dp4a(w4[u].z, x2.z, d2); d2 = __dp4a(w4[u].w, x2.w, d2);
                a[t] += ((float)d1 * xs[(size_t)t * G + g] + (float)d2 * xs[(size_t)(T + t) * G + g]) * ws[u];
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; t++) {
        float v = a[t];
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (ln == 0) {
            float* yo = y + (size_t)t * ldy + n;
            *yo = acc ? *yo + v : v;
        }
    }
}
// round 9: INT4 weights (two's-complement nibbles, low nibble = even k, fp32 scale per 128 k) x two-pass int8 rows
__device__ __forceinline__ void unpack4(unsigned w, int& a, int& b) {
    const unsigned lo = w & 0x0F0F0F0Fu, hi = (w >> 4) & 0x0F0F0F0Fu;
    a = (int)__vsub4(__byte_perm(lo, hi, 0x5140) ^ 0x08080808u, 0x08080808u);
    b = (int)__vsub4(__byte_perm(lo, hi, 0x7362) ^ 0x08080808u, 0x08080808u);
}
// round 13: U = k steps loaded ahead per lane. It changes only how far the loads run ahead, not the k order, so any U is
// bit-identical. The body is shared by k_gemv4q (plain __launch_bounds__(256): the pre-round-13 register allocation)
// and k_gemv4q_mb (min blocks MB; review r13 M1 / L1: an explicit min-blocks value changes ptxas' register choice).
template <int TM, bool EX, int U>
__device__ __forceinline__ void gemv4q_body(const uint8_t* q, const float* s, int N, int K, const int8_t* xq,
                                            const float* xs, float* y, int ldy, int T, bool acc) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5), ln = threadIdx.x & 31;
    if (n >= N) return;
    const uint8_t* r = q + (size_t)n * (K / 2);
    const int G = K / 128;
    if (EX) T = TM;
    float a[TM];
#pragma unroll
    for (int t = 0; t < TM; t++) a[t] = 0.f;
    for (int kb = ln * 16; kb < K; kb += 512 * U) {
        uint2 w2[U];
        float ws[U];
#pragma unroll
        for (int u = 0; u < U; u++) {
            const int k = kb + u * 512;
            if (k < K) { w2[u] = __ldg(reinterpret_cast<const uint2*>(r + k / 2)); ws[u] = __ldg(s + (size_t)n * G + k / 128); }
        }
#pragma unroll
        for (int u = 0; u < U; u++) {
            const int k = kb + u * 512;
            if (k >= K) break;
            const int g = k / 128;
            int w0, w1, w2_, w3;
            unpack4(w2[u].x, w0, w1);
            unpack4(w2[u].y, w2_, w3);
#pragma unroll
            for (int t = 0; t < TM; t++) {
                if (t >= T) break;
                const int4 x1 = *reinterpret_cast<const int4*>(xq + (size_t)t * K + k);
                const int4 x2 = *reinterpret_cast<const int4*>(xq + (size_t)(T + t) * K + k);
                int d1 = __dp4a(w0, x1.x, 0);
                d1 = __dp4a(w1, x1.y, d1); d1 = __dp4a(w2_, x1.z, d1); d1 = __dp4a(w3, x1.w, d1);
                int d2 = __dp4a(w0, x2.x, 0);
                d2 = __dp4a(w1, x2.y, d2); d2 = __dp4a(w2_, x2.z, d2); d2 = __dp4a(w3, x2.w, d2);
                a[t] += ((float)d1 * xs[(size_t)t * G + g] + (float)d2 * xs[(size_t)(T + t) * G + g]) * ws[u];
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TM; t++) {
        if (t >= T) break;
        float v = a[t];
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (ln == 0) {
            float* yo = y + (size_t)t * ldy + n;
            *yo = acc ? *yo + v : v;
        }
    }
}
template <int TM, bool EX, int U = 8>
__global__ void __launch_bounds__(256) k_gemv4q(const uint8_t* q, const float* s, int N, int K, const int8_t* xq,
                                                const float* xs, float* y, int ldy, int T, bool acc) {
    gemv4q_body<TM, EX, U>(q, s, N, K, xq, xs, y, ldy, T, acc);
}
template <int TM, int U, int MB>
__global__ void __launch_bounds__(256, MB) k_gemv4q_mb(const uint8_t* q, const float* s, int N, int K, const int8_t* xq,
                                                       const float* xs, float* y, int ldy, int T, bool acc) {
    gemv4q_body<TM, true, U>(q, s, N, K, xq, xs, y, ldy, T, acc);
}
void gemv4q(const uint8_t* q, const float* s, int N, int K, const int8_t* xq, const float* xs, float* y, int ldy, int T,
            bool acc, cudaStream_t st) {
    const int nb = (N + 7) / 8;
    // round 13: U = 4 by default, capped at 128 registers (MB = 2). Bit-identical to U = 8. Verify T=3 (glm_kbench g4, vs
    // the old kernel): KDA in-proj 34.8 -> 31.9 us, o-proj 16.7 -> 14.9 us; at T = 2..4 both fit 2 blocks / SM, so the
    // gain is the shorter load-ahead chain, not occupancy (review r13 M1). GLM_G4_U8=1 = the old kernel (plain bounds).
    // U = 4 capped at 85 registers (MB = 3, 3 blocks / SM) was tried: slower (in-proj 32.6, o-proj 15.7 us; T=4 spills).
    static const bool u8 = getenv("GLM_G4_U8") && atoi(getenv("GLM_G4_U8")) != 0;
    if (!u8) {
        switch (T) {
            case 1: k_gemv4q_mb<1, 4, 2><<<nb, 256, 0, st>>>(q, s, N, K, xq, xs, y, ldy, T, acc); return;
            case 2: k_gemv4q_mb<2, 4, 2><<<nb, 256, 0, st>>>(q, s, N, K, xq, xs, y, ldy, T, acc); return;
            case 3: k_gemv4q_mb<3, 4, 2><<<nb, 256, 0, st>>>(q, s, N, K, xq, xs, y, ldy, T, acc); return;
            case 4: k_gemv4q_mb<4, 4, 2><<<nb, 256, 0, st>>>(q, s, N, K, xq, xs, y, ldy, T, acc); return;
            default: break;
        }
    }
    switch (T) {
        case 1: k_gemv4q<1, true><<<nb, 256, 0, st>>>(q, s, N, K, xq, xs, y, ldy, T, acc); break;
        case 2: k_gemv4q<2, true><<<nb, 256, 0, st>>>(q, s, N, K, xq, xs, y, ldy, T, acc); break;
        case 3: k_gemv4q<3, true><<<nb, 256, 0, st>>>(q, s, N, K, xq, xs, y, ldy, T, acc); break;
        case 4: k_gemv4q<4, true><<<nb, 256, 0, st>>>(q, s, N, K, xq, xs, y, ldy, T, acc); break;
        default: k_gemv4q<MAXR, false><<<nb, 256, 0, st>>>(q, s, N, K, xq, xs, y, ldy, T, acc);
    }
}
__global__ void k_dq4(const uint8_t* q, const float* s, int K, bf16* w) {
    const int n = blockIdx.x;
    for (int i = threadIdx.x; i < K / 2; i += blockDim.x) {
        const unsigned b = q[(size_t)n * (K / 2) + i];
        const float sc = s[(size_t)n * (K / 128) + (2 * i) / 128];
        w[(size_t)n * K + 2 * i] = __float2bfloat16((float)((int)((b & 15u) ^ 8u) - 8) * sc);
        w[(size_t)n * K + 2 * i + 1] = __float2bfloat16((float)((int)((b >> 4) ^ 8u) - 8) * sc);
    }
}
void dequant4(const uint8_t* q, const float* s, int N, int K, bf16* w, cudaStream_t st) { k_dq4<<<N, 256, 0, st>>>(q, s, K, w); }

void gemv8q(const int8_t* q, const float* s, int N, int K, const int8_t* xq, const float* xs, float* y, int ldy, int T,
            bool acc, cudaStream_t st, const int* dp, int nskip) {
    const int nb = (N + 7) / 8;
    if (nskip <= 0 || nskip % 8) dp = nullptr;  // (the skip is per block of 8 rows; review r27 L2)
    switch (T) {
        case 1: k_gemv8qt<1><<<nb, 256, 0, st>>>(q, s, N, K, xq, xs, y, ldy, acc, dp, nskip); break;
        case 2: k_gemv8qt<2><<<nb, 256, 0, st>>>(q, s, N, K, xq, xs, y, ldy, acc, dp, nskip); break;
        case 3: k_gemv8qt<3><<<nb, 256, 0, st>>>(q, s, N, K, xq, xs, y, ldy, acc, dp, nskip); break;
        case 4: k_gemv8qt<4><<<nb, 256, 0, st>>>(q, s, N, K, xq, xs, y, ldy, acc, dp, nskip); break;
        default: k_gemv8q<<<nb, 256, 0, st>>>(q, s, N, K, xq, xs, y, ldy, T, acc);
    }
}

// tile-major host slice (tier_lane.cpp hx_pack_expert, source layout ss) -> row-major SliceL slot (sl); 16-byte units;
// src may be host-mapped
__global__ void k_untile(const char* src, char* dst, SliceL sl, SliceL ss) {
    const int ni = sl.ni;
    const size_t ng = (size_t)512 * (ni / 4), ns = (size_t)32 * (ni / 8), nd = (size_t)(ni / 8) * (H / 4),
                 nds = (size_t)(ni / 64) * (H / 8);
    const size_t tot = 2 * ng + 2 * ns + nd + nds;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < tot; i += (size_t)gridDim.x * blockDim.x) {
        size_t j = i;
        size_t so, dof;
        if (j < 2 * ng) {  // gq / uq: dst [512][ni] i32, 16 B = 4 cols
            const bool up = j >= ng;
            j %= ng;
            const size_t r = j / (ni / 4), c4 = j % (ni / 4), c = c4 * 4;
            dof = (up ? sl.uq : sl.gq) + (r * ni + c) * 4;
            if (ss.gu3) {
                *reinterpret_cast<uint4*>(dst + dof) = gu3_expand(src + (up ? ss.uq : ss.gq), r, c);
                continue;
            }
            so = (up ? ss.uq : ss.gq) + (((c / 32) * 512 + r) * 32 + c % 32) * 4;
        } else if ((j -= 2 * ng) < 2 * ns) {  // gs / us: dst [32][ni] f16, 16 B = 8 cols
            const bool up = j >= ns;
            j %= ns;
            const size_t g = j / (ni / 8), c = (j % (ni / 8)) * 8;
            dof = (up ? sl.us : sl.gs) + (g * ni + c) * 2;
            so = (up ? ss.us : ss.gs) + (((c / 32) * 32 + g) * 32 + c % 32) * 2;
        } else if ((j -= 2 * ns) < nd) {  // dq: dst [ni/8][4096] i32
            const size_t r = j / (H / 4), c = (j % (H / 4)) * 4;
            dof = sl.dq + (r * H + c) * 4;
            so = ss.dq + (((c / 32) * (ni / 8) + r) * 32 + c % 32) * 4;
        } else {  // ds: dst [ni/64][4096] f16
            j -= nd;
            const size_t g = j / (H / 8), c = (j % (H / 8)) * 8;
            dof = sl.ds + (g * H + c) * 2;
            so = ss.ds + (((c / 32) * (ni / 64) + g) * 32 + c % 32) * 2;
        }
        *reinterpret_cast<uint4*>(dst + dof) = *reinterpret_cast<const uint4*>(src + so);
    }
}

// round 27 (P4 b): copy n words from pinned host memory with a kernel (zero-copy reads) instead of a copy-engine
// transfer, so a small upload does not queue behind the ring DMA on the H2D engine
__global__ void k_h2d_words(int* __restrict__ d0, const int* __restrict__ s0, int* __restrict__ d1,
                            const int* __restrict__ s1, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        d0[i] = s0[i];
        d1[i] = s1[i];
    }
}
void h2d_words2(int* d0, const int* hs0, int* d1, const int* hs1, int n, cudaStream_t st) {
    if (n <= 0) return;
    k_h2d_words<<<std::min(64, (n + 255) / 256), 256, 0, st>>>(d0, hs0, d1, hs1, n);
}
void untile(const char* src, char* dst, const SliceL& sl, int blocks, cudaStream_t st, const SliceL* ssl) {
    k_untile<<<blocks, 256, 0, st>>>(src, dst, sl, ssl ? *ssl : sl);
}

