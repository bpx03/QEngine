// DSV4 kernels: dequant to bf16 (prefill GEMM path).
// Holds: k_deq_f8, k_deq_q8, k_to_bf16s, k_eg_decode_q6k / _h (engram rows), k_deq_fp4 / _fp4v, k_deq_cb / _cb8.
// Piece of kernels.cuh (R5 split), included in namespace dsv4 after kernels/format_gemv.cuh; not standalone.
// ---------------------------------------------------------------- dequant to bf16 (prefill GEMM path)

// FP8 [N][K] rows [r0, r0 + nr) -> bf16 [nr][K]
__global__ void k_deq_f8(const uint8_t* W, const uint8_t* S, int K, int r0, int nr, bf16* out) {
    size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i >= (size_t)nr * K) return;
    int r = (int)(i / K) + r0, k = (int)(i % K);
    __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(*(const __nv_fp8x2_storage_t*)(W + (size_t)r * K + k), __NV_E4M3);
    float2 f = __half22float2(__half2(h2));
    float sc = e8m0f(S[(size_t)(r / 32) * (K / 32) + k / 32]);
    out[i] = __float2bfloat16(f.x * sc);
    out[i + 1] = __float2bfloat16(f.y * sc);
}
// release prep [dsv4-rel-q8]: Q8_0 matrix (int8 [N][K] + fp16 scale per row and 32 columns, split from the GGUF
// blocks at load) rows [r0, r0 + nr) -> bf16 for the prefill GEMM (int8 x fp16 rounded once to bf16, relative 2^-9)
__global__ void k_deq_q8(const int8_t* W, const __half* S, int K, int r0, int nr, bf16* out) {
    size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i >= (size_t)nr * K) return;
    const int r = (int)(i / K) + r0, k = (int)(i % K);
    const float sc = __half2float(S[(size_t)r * (K / 32) + k / 32]);
    const char2 w = *(const char2*)(W + (size_t)r * K + k);
    out[i] = __float2bfloat16(sc * (float)w.x);
    out[i + 1] = __float2bfloat16(sc * (float)w.y);
}
// [dsv4-rel-q8]: x [n] rows at stride ldx -> bf16 [n][K] at stride ldy
__global__ void k_to_bf16s(const float* x, int ldx, int n, int K, bf16* y, int ldy) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)n * K) return;
    int i = (int)(t / K), k = (int)(t % K);
    y[(size_t)i * ldy + k] = __float2bfloat16(x[(size_t)i * ldx + k]);
}
// release prep [dsv4-rel-q6k]: Engram rows in Q6_K (the GGUF's tables: one 210 B super-block of 256 values per row:
// ql[128] | qh[64] | scales int8[16] | d fp16), each row in its 264 B staging slot -> fp32 [nrows][256]; the value
// order and the fp32 arithmetic of ggml / gguf-py dequantize ((d * scale) * q): bitwise equal
__global__ void k_eg_decode_q6k(const uint8_t* rows, int nrows, float* emb) {
    const int r = blockIdx.x, t = threadIdx.x;   // 256 threads: one output value each
    const uint8_t* p = rows + (size_t)r * 264;
    const int half = t >> 7, j = t & 127, quad = j >> 5, l = j & 31;   // y[half * 128 + quad * 32 + l]
    const uint8_t* ql = p + half * 64;
    const uint8_t* qh = p + 128 + half * 32;
    const int8_t* sc = (const int8_t*)(p + 192) + half * 8;
    const float d = __half2float(*(const __half*)(p + 208));
    const int lo = quad & 1 ? ql[l + 32] : ql[l];
    const int q = ((quad >> 1 ? lo >> 4 : lo & 15) | (((qh[l] >> (2 * quad)) & 3) << 4)) - 32;
    emb[(size_t)r * EG_HD + t] = (d * (float)sc[l / 16 + 2 * quad]) * (float)q;
}
// [dsv4-dec5-egz] the same decode with the rows read in place from mapped pinned host memory (decode batches: no H2D
// copy, which queued behind the tier's admission copies on the copy engine): each block stages its 264 B slot in
// shared memory with 4 B loads first; values and arithmetic = k_eg_decode_q6k (bitwise)
__global__ void k_eg_decode_q6k_h(const uint8_t* rows, int nrows, float* emb) {
    __shared__ uint32_t sm[66];
    const int r = blockIdx.x, t = threadIdx.x;
    if (t < 66) sm[t] = ((const volatile uint32_t*)(rows + (size_t)r * 264))[t];
    __syncthreads();
    const uint8_t* p = (const uint8_t*)sm;
    const int half = t >> 7, j = t & 127, quad = j >> 5, l = j & 31;
    const uint8_t* ql = p + half * 64;
    const uint8_t* qh = p + 128 + half * 32;
    const int8_t* sc = (const int8_t*)(p + 192) + half * 8;
    const float d = __half2float(*(const __half*)(p + 208));
    const int lo = quad & 1 ? ql[l + 32] : ql[l];
    const int q = ((quad >> 1 ? lo >> 4 : lo & 15) | (((qh[l] >> (2 * quad)) & 3) << 4)) - 32;
    emb[(size_t)r * EG_HD + t] = (d * (float)sc[l / 16 + 2 * quad]) * (float)q;
}
__constant__ float c_fp4[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
// FP4 matrix [N][K] (bytes K/2 per row, lo nibble = even element; e8m0 per 32) -> bf16 [N][K]; one thread per byte
__global__ void k_deq_fp4(const uint8_t* q, const uint8_t* s, int N, int K, bf16* out) {
    __shared__ float lut[16];
    if (threadIdx.x < 16) lut[threadIdx.x] = c_fp4[threadIdx.x];
    __syncthreads();
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)N * K / 2) return;
    int r = (int)(i / (K / 2)), j = (int)(i % (K / 2));
    uint8_t b = q[i];
    float sc = e8m0f(s[(size_t)r * (K / 32) + (2 * j) / 32]);
    out[(size_t)r * K + 2 * j] = __float2bfloat16(lut[b & 15] * sc);
    out[(size_t)r * K + 2 * j + 1] = __float2bfloat16(lut[b >> 4] * sc);
}
// codebook matrix (cb3g128: 48 B per 128 group = 32 B of 2-bit fields + 16 B high bits; cb2g128: 32 B), fp16 scale
// per 128 -> bf16. Element k of a group: field byte k & 31, bits 2 (k >> 5); high bit = bit k of bytes 32..47.
// codebook values in cb[] (float, as dsv4_quant.py)
__global__ void k_deq_cb(const uint8_t* q, const __half* s, int N, int K, int bits, const float* cb, bf16* out) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)N * K) return;
    int r = (int)(i / K), k = (int)(i % K);
    int g = k >> 7, kk = k & 127;
    int gb = bits == 3 ? 48 : 32;
    const uint8_t* p = q + ((size_t)r * (K / 128) + g) * gb;
    int code = (p[kk & 31] >> (2 * (kk >> 5))) & 3;
    if (bits == 3) code |= ((p[32 + (kk >> 3)] >> (kk & 7)) & 1) << 2;
    float sc = __half2float(s[(size_t)r * (K / 128) + g]);
    out[i] = __float2bfloat16(cb[code] * sc);
}


// vectorized prefill dequant: one thread per 8 consecutive elements of a row (one 16 B bf16 store)
__global__ void k_deq_cb8(const uint8_t* q, const __half* s, int N, int K, int bits, const float* cb, bf16* out) {
    __shared__ float c[8];
    if (threadIdx.x < 8) c[threadIdx.x] = cb[threadIdx.x < (1 << bits) ? threadIdx.x : 0];
    __syncthreads();
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)N * K / 8) return;
    size_t e0 = t * 8;
    int r = (int)(e0 / K), k = (int)(e0 % K);
    int g = k >> 7, kk = k & 127;
    int gb = bits == 3 ? 48 : 32;
    const uint8_t* p = q + ((size_t)r * (K / 128) + g) * gb;
    uint2 f = *(const uint2*)(p + (kk & 31));          // 8 field bytes (kk & 31 is a multiple of 8)
    const uint8_t* fb = (const uint8_t*)&f;
    int sh = 2 * (kk >> 5);
    uint32_t hb = bits == 3 ? p[32 + (kk >> 3)] : 0;
    float sc = __half2float(s[(size_t)r * (K / 128) + g]);
    __align__(16) bf16 o[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        int code = ((fb[j] >> sh) & 3) | (((hb >> j) & 1) << 2);
        o[j] = __float2bfloat16(c[code] * sc);
    }
    *(uint4*)(out + e0) = *(const uint4*)o;
}
// FP4: one thread per 8 bytes (16 elements, two 16 B stores)
__global__ void k_deq_fp4v(const uint8_t* q, const uint8_t* s, int N, int K, bf16* out) {
    __shared__ float lut[16];
    if (threadIdx.x < 16) lut[threadIdx.x] = c_fp4[threadIdx.x];
    __syncthreads();
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)N * K / 16) return;
    size_t e0 = t * 16;
    int r = (int)(e0 / K), k = (int)(e0 % K);
    uint2 b = *(const uint2*)(q + e0 / 2);
    const uint8_t* bb = (const uint8_t*)&b;
    float sc = e8m0f(s[(size_t)r * (K / 32) + k / 32]);
    __align__(16) bf16 o[16];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        o[2 * j] = __float2bfloat16(lut[bb[j] & 15] * sc);
        o[2 * j + 1] = __float2bfloat16(lut[bb[j] >> 4] * sc);
    }
    *(uint4*)(out + e0) = *(const uint4*)o;
    *(uint4*)(out + e0 + 8) = *(const uint4*)(o + 8);
}

