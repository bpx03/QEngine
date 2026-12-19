// GLM kernels: INT8 weights. Lines 2872-3065 of src/glm/glm_kernels.cu before the split.
// Holds: k_q8, quant8, k_q4f, k_q4f32, k_8to4, int8_to4, quant4f, k_dq8, dequant8, k_b2h_rows, b2h_rows, ld8x and more (each top-level name is in the piece).
// A piece of kernels.cu, included there inside namespace glm after moe_gemv.cuh; not a standalone header.
// ---------------------------------------------------------------- INT8 weights

// symmetric INT8 with a scale per 128-group of a row: s[n][K / 128] (one block per row, warp per group)
__global__ void k_q8(const bf16* w, int K, int8_t* q, float* s) {
    const int n = blockIdx.x, ln = threadIdx.x & 31;
    const bf16* r = w + (size_t)n * K;
    for (int g = threadIdx.x >> 5; g < K / 128; g += blockDim.x >> 5) {
        float v[4], m = 0.f;
        for (int j = 0; j < 4; j++) { v[j] = __bfloat162float(r[g * 128 + ln * 4 + j]); m = fmaxf(m, fabsf(v[j])); }
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const float sc = m > 0.f ? m / 127.f : 1.f, inv = 1.f / sc;
        for (int j = 0; j < 4; j++) q[(size_t)n * K + g * 128 + ln * 4 + j] = (int8_t)__float2int_rn(v[j] * inv);
        if (ln == 0) s[(size_t)n * (K / 128) + g] = sc;
    }
}
void quant8(const bf16* w, int N, int K, int8_t* q, float* s, cudaStream_t st) { k_q8<<<N, 256, 0, st>>>(w, K, q, s); }
// INT4 values (|q| <= 7) in the INT8 container, scale per 128-group chosen from 8 clip ratios by squared error
// (fake quantization: the INT8 kernels run INT4 numerics; quality gate before an INT4 storage format)
__global__ void k_q4f(const bf16* w, int K, int8_t* q, float* s) {
    const int n = blockIdx.x, ln = threadIdx.x & 31;
    const bf16* r = w + (size_t)n * K;
    for (int g = threadIdx.x >> 5; g < K / 128; g += blockDim.x >> 5) {
        float v[4], m = 0.f;
        for (int j = 0; j < 4; j++) { v[j] = __bfloat162float(r[g * 128 + ln * 4 + j]); m = fmaxf(m, fabsf(v[j])); }
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        float best = 1e30f, bs = m > 0.f ? m / 7.f : 1.f;
        for (int c = 0; c < 8; c++) {
            const float sc = m > 0.f ? m * (1.f - 0.04f * c) / 7.f : 1.f;
            float e = 0.f;
            for (int j = 0; j < 4; j++) {
                const float qq = fminf(fmaxf(rintf(v[j] / sc), -7.f), 7.f);
                e += (v[j] - qq * sc) * (v[j] - qq * sc);
            }
            for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
            if (e < best) { best = e; bs = sc; }
        }
        for (int j = 0; j < 4; j++)
            q[(size_t)n * K + g * 128 + ln * 4 + j] = (int8_t)fminf(fmaxf(rintf(v[j] / bs), -7.f), 7.f);
        if (ln == 0) s[(size_t)n * (K / 128) + g] = bs;
    }
}
// INT4 g32 (scale search per 32) dequantized, then held as INT8 g128 (adds the INT8 rounding: a pessimistic gate)
__global__ void k_q4f32(const bf16* w, int K, int8_t* q, float* s) {
    const int n = blockIdx.x, ln = threadIdx.x & 31;
    const bf16* r = w + (size_t)n * K;
    for (int g = threadIdx.x >> 5; g < K / 128; g += blockDim.x >> 5) {
        float v[4], m = 0.f;
        for (int j = 0; j < 4; j++) { v[j] = __bfloat162float(r[g * 128 + ln * 4 + j]); m = fmaxf(m, fabsf(v[j])); }
        for (int o = 4; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));  // 8 lanes = 32 values
        float best = 1e30f, bs = m > 0.f ? m / 7.f : 1.f;
        for (int c = 0; c < 8; c++) {
            const float sc = m > 0.f ? m * (1.f - 0.04f * c) / 7.f : 1.f;
            float e = 0.f;
            for (int j = 0; j < 4; j++) {
                const float qq = fminf(fmaxf(rintf(v[j] / sc), -7.f), 7.f);
                e += (v[j] - qq * sc) * (v[j] - qq * sc);
            }
            for (int o = 4; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
            if (e < best) { best = e; bs = sc; }
        }
        float d[4], m8 = 0.f;
        for (int j = 0; j < 4; j++) { d[j] = fminf(fmaxf(rintf(v[j] / bs), -7.f), 7.f) * bs; m8 = fmaxf(m8, fabsf(d[j])); }
        for (int o = 16; o; o >>= 1) m8 = fmaxf(m8, __shfl_xor_sync(0xffffffffu, m8, o));
        const float s8 = m8 > 0.f ? m8 / 127.f : 1.f;
        for (int j = 0; j < 4; j++) q[(size_t)n * K + g * 128 + ln * 4 + j] = (int8_t)__float2int_rn(d[j] / s8);
        if (ln == 0) s[(size_t)n * (K / 128) + g] = s8;
    }
}
// round 11: INT8 g128 weights -> RTN INT4 nibbles (two's complement, low = even k) + fp32 scale per 128 (draft-only copies)
__global__ void k_8to4(const int8_t* q8, const float* s8, int K, uint8_t* q4, float* s4) {
    const int n = blockIdx.x, G = K / 128;
    for (int g = threadIdx.x >> 5; g < G; g += blockDim.x >> 5) {
        const int ln = threadIdx.x & 31;
        const float sc = s8[(size_t)n * G + g];
        float v[4], m = 0.f;
        for (int j = 0; j < 4; j++) { v[j] = q8[(size_t)n * K + g * 128 + ln * 4 + j] * sc; m = fmaxf(m, fabsf(v[j])); }
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const float s = m > 0.f ? m / 7.f : 1.f;
        int c[4];
        for (int j = 0; j < 4; j++) c[j] = max(-8, min(7, __float2int_rn(v[j] / s)));
        q4[((size_t)n * K + g * 128 + ln * 4) / 2] = (uint8_t)((c[0] & 15) | ((c[1] & 15) << 4));
        q4[((size_t)n * K + g * 128 + ln * 4) / 2 + 1] = (uint8_t)((c[2] & 15) | ((c[3] & 15) << 4));
        if (ln == 0) s4[(size_t)n * G + g] = s;
    }
}
void int8_to4(const int8_t* q8, const float* s8, int N, int K, uint8_t* q4, float* s4, cudaStream_t st) {
    k_8to4<<<N, 256, 0, st>>>(q8, s8, K, q4, s4);
}
void quant4f(const bf16* w, int N, int K, int8_t* q, float* s, cudaStream_t st) {
    static const int g = [] { const char* e = getenv("GLM_KDA_W4F"); return e ? atoi(e) : 1; }();
    if (g == 32) k_q4f32<<<N, 256, 0, st>>>(w, K, q, s);
    else k_q4f<<<N, 256, 0, st>>>(w, K, q, s);
}

__global__ void k_dq8(const int8_t* q, const float* s, int K, bf16* w) {
    const int n = blockIdx.x;
    for (int i = threadIdx.x; i < K; i += blockDim.x)
        w[(size_t)n * K + i] = __float2bfloat16((float)q[(size_t)n * K + i] * s[(size_t)n * (K / 128) + i / 128]);
}
void dequant8(const int8_t* q, const float* s, int N, int K, bf16* w, cudaStream_t st) { k_dq8<<<N, 256, 0, st>>>(q, s, K, w); }
__global__ void k_b2h_rows(const bf16* x, int ldx, int K, __half* y) {
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < K; i += blockDim.x) y[(size_t)t * K + i] = __float2half(__bfloat162float(x[(size_t)t * ldx + i]));
}
void b2h_rows(const bf16* x, int ldx, int K, int T, __half* y, cudaStream_t st) { k_b2h_rows<<<T, 256, 0, st>>>(x, ldx, K, y); }

__device__ __forceinline__ void ld8x(const float* p, float* v) {
    const float4 a = *reinterpret_cast<const float4*>(p), b = *reinterpret_cast<const float4*>(p + 4);
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}
__device__ __forceinline__ void ld8x(const bf16* p, float* v) {
    const uint4 u = *reinterpret_cast<const uint4*>(p);
    const bf16* b = reinterpret_cast<const bf16*>(&u);
#pragma unroll
    for (int j = 0; j < 8; j++) v[j] = __bfloat162float(b[j]);
}
// y[t][n] (+)= sum_k q[n][k] s[n][k / 128] x[t][k] ; warp per row, lane reads 16 int8 per step; K % 512 == 0
template <class XT>
__global__ void __launch_bounds__(256) k_gemv8(const int8_t* q, const float* s, int N, int K, const XT* x, int ldx,
                                               float* y, int ldy, int T, bool acc) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5), ln = threadIdx.x & 31;
    if (n >= N) return;
    const int8_t* r = q + (size_t)n * K;
    float a[MAXR];
#pragma unroll
    for (int t = 0; t < MAXR; t++) a[t] = 0.f;
    constexpr int U = 4;  // 4 independent 16-byte loads per lane in flight
    for (int kb = ln * 16; kb < K; kb += 512 * U) {
        int4 w4[U];
        float gs[U];
#pragma unroll
        for (int u = 0; u < U; u++) {
            const int k = kb + u * 512;
            if (k < K) {
                w4[u] = __ldg(reinterpret_cast<const int4*>(r + k));
                gs[u] = __ldg(s + (size_t)n * (K / 128) + k / 128);
            }
        }
#pragma unroll
        for (int u = 0; u < U; u++) {
            const int k = kb + u * 512;
            if (k >= K) break;
            const int8_t* wb = reinterpret_cast<const int8_t*>(&w4[u]);
            float w[16];
#pragma unroll
            for (int j = 0; j < 16; j++) w[j] = (float)wb[j] * gs[u];
#pragma unroll
            for (int t = 0; t < MAXR; t++) {
                if (t >= T) break;
                float xv[16];
                ld8x(x + (size_t)t * ldx + k, xv);
                ld8x(x + (size_t)t * ldx + k + 8, xv + 8);
                float d = 0.f;
#pragma unroll
                for (int j = 0; j < 16; j++) d += w[j] * xv[j];
                a[t] += d;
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
void gemv8(const int8_t* q, const float* s, int N, int K, const float* xf, const bf16* xb, int ldx, float* y, int ldy,
           int T, bool acc, cudaStream_t st) {
    if (xf) k_gemv8<float><<<(N + 7) / 8, 256, 0, st>>>(q, s, N, K, xf, ldx, y, ldy, T, acc);
    else k_gemv8<bf16><<<(N + 7) / 8, 256, 0, st>>>(q, s, N, K, xb, ldx, y, ldy, T, acc);
}

