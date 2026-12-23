// DSV4 kernels: formats: scalar helpers, activation quantizers; also norms / RoPE (by the order).
// Holds: pow2ceil_f, e4m3_rne, e8m0f, rne_fp4_mag, warp_*, sigmoidf_ etc., k_q_fp8*, k_q_fp4, k_fp8_unpk, k_rms, k_rope.
// Piece of kernels.cuh (R5 split), included in namespace dsv4, first; not standalone.
// ---------------------------------------------------------------- scalar helpers

__device__ __forceinline__ float pow2ceil_f(float v) {   // 2^ceil(log2 v), v > 0 (torch.frexp semantics)
    int e;
    float m = frexpf(v, &e);
    if (m == 0.5f) e -= 1;
    return ldexpf(1.f, e);
}
__device__ __forceinline__ float e4m3_rne(float v) {     // v within +-448
    __nv_fp8_storage_t q = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    __half_raw h = __nv_cvt_fp8_to_halfraw(q, __NV_E4M3);
    return __half2float(__half(h));
}
__device__ __forceinline__ float e8m0f(uint8_t e) { return e ? __int_as_float((int)e << 23) : ldexpf(1.f, -127); }
__device__ __forceinline__ float rne_fp4_mag(float m) {  // |x| in [0, 6] to the e2m1 grid, ties to even
    return m < 2.f ? rintf(m * 2.f) * 0.5f : m < 4.f ? rintf(m) : rintf(m * 0.5f) * 2.f;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float sigmoidf_(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float siluf_(float x) { return x / (1.f + expf(-x)); }
__device__ __forceinline__ float softplusf_(float x) { return x > 20.f ? x : log1pf(expf(x)); }

// ---------------------------------------------------------------- activation quantizers (one warp per 32 values)

// q_fp8: x [n][K] (row stride ldx) -> FP8-rounded values; fp32 out (ldo) and/or bf16 out (ldb), in place allowed
// [dsv4-rel2-p1] ob row of input row r = (brow + r) & bmask (a ring of window rows; defaults: row r)
__global__ void k_q_fp8(const float* x, int ldx, int n, int K, float* o, int ldo, bf16* ob, int ldb, int brow = 0,
                        int bmask = -1) {
    int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    int nb = K / 32;
    if (gw >= n * nb) return;
    int r = gw / nb, b = gw % nb;
    float v = x[(size_t)r * ldx + b * 32 + lane];
    float am = fmaxf(warp_max(fabsf(v)), 1e-4f);
    float s = pow2ceil_f(am * (1.f / 448.f));
    float y = e4m3_rne(fminf(fmaxf(v / s, -448.f), 448.f)) * s;
    if (o) o[(size_t)r * ldo + b * 32 + lane] = y;
    if (ob) ob[(size_t)((brow + r) & bmask) * ldb + b * 32 + lane] = __float2bfloat16(y);   // exact (3-bit mantissa)
}
// [dsv4-pf8-xqh] k_q_fp8 (bf16 out, the same expressions) + the packed form of the same values: pc [n][K] E4M3 codes,
// pe [n][K / 32] the power-of-2 block scale's exponent (s = 2^pe). k_fp8_unpk rebuilds the bf16 rows bit-exactly.
__global__ void k_q_fp8_pk(const float* x, int ldx, int n, int K, bf16* ob, int ldb, uint8_t* pc, int8_t* pe) {
    int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    int nb = K / 32;
    if (gw >= n * nb) return;
    int r = gw / nb, b = gw % nb;
    float v = x[(size_t)r * ldx + b * 32 + lane];
    float am = fmaxf(warp_max(fabsf(v)), 1e-4f);
    float s = pow2ceil_f(am * (1.f / 448.f));
    __nv_fp8_storage_t q = __nv_cvt_float_to_fp8(fminf(fmaxf(v / s, -448.f), 448.f), __NV_SATFINITE, __NV_E4M3);
    __half_raw h = __nv_cvt_fp8_to_halfraw(q, __NV_E4M3);
    float y = __half2float(__half(h)) * s;   // = e4m3_rne(..) * s
    ob[(size_t)r * ldb + b * 32 + lane] = __float2bfloat16(y);
    pc[(size_t)r * K + b * 32 + lane] = (uint8_t)q;
    if (lane == 0) {
        int e;
        frexpf(s, &e);   // s = 2^(e - 1) exactly
        pe[(size_t)r * nb + b] = (int8_t)(e - 1);
    }
}
// [dsv4-pf8-xqh] packed (pc, pe) -> bf16 [n][K] (8 values per thread; the k_q_fp8_pk value expression)
__global__ void k_fp8_unpk(const uint8_t* pc, const int8_t* pe, int n, int K, bf16* ob) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t * 8 >= (size_t)n * K) return;
    const size_t i0 = t * 8;
    const size_t r = i0 / K, col = i0 % K;
    const float s = ldexpf(1.f, (int)pe[r * (K / 32) + col / 32]);
    const uint2 c8 = *(const uint2*)(pc + i0);
    const uint8_t* cb = (const uint8_t*)&c8;
    __align__(16) bf16 o[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        __half_raw h = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)cb[j], __NV_E4M3);
        o[j] = __float2bfloat16(__half2float(__half(h)) * s);
    }
    *(uint4*)(ob + i0) = *(const uint4*)o;
}
// [dsv4-kvpack] packed-row helpers: an E2M1 code is sign bit 8 | magnitude index 0..7 over {0,.5,1,1.5,2,3,4,6};
// a compressed K/V row is codes [0, HD/2) then one E4M3 scale byte per 16 dims; an index-key row is codes [0, IDIM/2)
// then one UE8M0 scale byte (exponent + 127) per 32 dims.
__device__ __forceinline__ float e2m1_val(int code) {
    const int m = code & 7;
    const float v = m < 4 ? 0.5f * m : m < 6 ? (float)(m - 2) : m == 6 ? 4.f : 6.f;
    return (code & 8) ? -v : v;
}
__device__ __forceinline__ float kvpk_e4m3(uint8_t b) {
    __half_raw h = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b, __NV_E4M3);
    return __half2float(__half(h));
}
__device__ __forceinline__ float ikpk_e8m0(uint8_t b) { return b ? __int_as_float((int)b << 23) : ldexpf(1.f, -127); }
// unpack n (multiple of 8) compressed-K/V dims from d0 into bf16 out[] (exact: e2m1 * e4m3 has <= 6 mantissa bits)
__device__ __forceinline__ void kvpk_row_unpack(const uint8_t* row, int d0, int n, bf16* out) {
    const uint8_t* cb = row + (d0 >> 1);
    const uint8_t* sb = row + (HD / 2);
    for (int i = 0; i < n; i += 2) {
        const int d = d0 + i;
        const float sc = kvpk_e4m3(sb[d >> 4]);
        const uint8_t by = cb[i >> 1];
        out[i] = __float2bfloat16(e2m1_val(by & 15) * sc);
        out[i + 1] = __float2bfloat16(e2m1_val(by >> 4) * sc);
    }
}
// unpack index-key dims (n multiple of 8) from d0 into fp32 out[]; the float equals the bf16 value's float exactly
__device__ __forceinline__ void ikpk_row_unpack(const uint8_t* row, int d0, int n, float* out) {
    const uint8_t* cb = row + (d0 >> 1);
    const uint8_t* sb = row + (IDIM / 2);
    for (int i = 0; i < n; i += 2) {
        const int d = d0 + i;
        const float sc = ikpk_e8m0(sb[d >> 5]);
        const uint8_t by = cb[i >> 1];
        out[i] = e2m1_val(by & 15) * sc;
        out[i + 1] = e2m1_val(by >> 4) * sc;
    }
}
__device__ __forceinline__ void ikpk_row_unpack_bf16(const uint8_t* row, int d0, int n, bf16* out) {
    float f[8];
    for (int i0 = 0; i0 < n; i0 += 8) {
        ikpk_row_unpack(row, d0 + i0, 8, f);
        for (int j = 0; j < 8; j++) out[i0 + j] = __float2bfloat16(f[j]);
    }
}
// k_q_fp4's arithmetic (in place on x; the same rounding) into a PACKED row: codim pairs (even dim in the low nibble)
// + scale bytes at K / 2. ob: packed rows, ob_rb bytes each.
__global__ void k_q_fp4_pk(float* x, int ldx, int n, int K, int blk, int e4m3s, uint8_t* ob, int ob_rb) {
    int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    int nb = K / 32;
    if (gw >= n * nb) return;
    int r = gw / nb, b = gw % nb;
    float* p = x + (size_t)r * ldx + b * 32;
    float v = p[lane];
    float am = fabsf(v);
    for (int o = blk / 2; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    float s;
    uint8_t sb = 0;
    if (e4m3s) {
        am = fmaxf(am, 6.f * 0.001953125f);
        __nv_fp8_storage_t qs = __nv_cvt_float_to_fp8(am / 6.0f, __NV_SATFINITE, __NV_E4M3);
        s = __half2float(__half(__nv_cvt_fp8_to_halfraw(qs, __NV_E4M3)));
        sb = (uint8_t)qs;
    } else {
        am = fmaxf(am, 6.f * 1.1754943508222875e-38f);
        s = pow2ceil_f(am * (1.f / 6.f));
        int e;
        frexpf(s, &e);                 // s = 0.5 * 2^e = 2^(e-1)
        int eb = (e - 1) + 127;
        sb = (uint8_t)(eb < 1 ? 1 : eb > 254 ? 254 : eb);
    }
    float q = fminf(fmaxf(v / s, -6.f), 6.f);
    float mq = rne_fp4_mag(fabsf(q));
    float y = (q > 0.f ? 1.f : q < 0.f ? -1.f : 0.f) * mq * s;
    p[lane] = y;
    int idx = mq == 0.f ? 0 : mq < 2.f ? (int)rintf(mq * 2.f) : mq < 4.f ? 2 + (int)rintf(mq) : mq < 6.f ? 6 : 7;
    int code = idx | (y < 0.f ? 8 : 0);
    int c2 = __shfl_down_sync(0xffffffffu, code, 1);
    uint8_t* row = ob + (size_t)r * ob_rb;
    if ((lane & 1) == 0) row[((size_t)b * 32 + lane) >> 1] = (uint8_t)(code | (c2 << 4));
    const int per32 = 32 / blk;   // scale byte index within this warp's 32 dims
    if (lane % blk == 0) row[K / 2 + b * per32 + lane / blk] = sb;
}
// q_fp4 per blk (16 or 32) along K, UE8M0 scale (e4m3s = 0) or E4M3 scale (compressed KV); in place on x;
// optional bf16 copy
__global__ void k_q_fp4(float* x, int ldx, int n, int K, int blk, int e4m3s, bf16* ob, int ldb) {
    int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    int per = 32 / blk;                       // groups per warp
    int nb = K / 32;
    if (gw >= n * nb) return;
    int r = gw / nb, b = gw % nb;
    float* p = x + (size_t)r * ldx + b * 32;
    float v = p[lane];
    float am = fabsf(v);
    for (int o = blk / 2; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));   // within blk lanes
    (void)per;
    float s;
    if (e4m3s) {
        am = fmaxf(am, 6.f * 0.001953125f);   // 6 * 2^-9
        s = e4m3_rne(am / 6.0f);
    } else {
        am = fmaxf(am, 6.f * 1.1754943508222875e-38f);
        s = pow2ceil_f(am * (1.f / 6.f));
    }
    float q = fminf(fmaxf(v / s, -6.f), 6.f);
    float y = (q > 0.f ? 1.f : q < 0.f ? -1.f : 0.f) * rne_fp4_mag(fabsf(q)) * s;
    p[lane] = y;
    if (ob) ob[(size_t)r * ldb + b * 32 + lane] = __float2bfloat16(y);
}

// ---------------------------------------------------------------- norms / rope / elementwise

// y = x * rsqrt(mean(x^2) + eps) * w, rows of length K (block per row)
__global__ void k_rms(const float* x, int ldx, const float* w, float* y, int ldy, int K) {
    __shared__ float red[32];
    const float* xr = x + (size_t)blockIdx.x * ldx;
    float s = 0.f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) s += xr[k] * xr[k];
    s = warp_sum(s);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
        t = warp_sum(t);
        if (threadIdx.x == 0) red[0] = rsqrtf(t / (float)K + EPS);
    }
    __syncthreads();
    float r = red[0];
    float* yr = y + (size_t)blockIdx.x * ldy;
    for (int k = threadIdx.x; k < K; k += blockDim.x) yr[k] = xr[k] * r * w[k];
}
// rope on the last 64 dims of each head: x [n][nh][hd] (row stride ldx per token), positions pos0 + i or pos[i]
// (pos != nullptr); tables cos/sin [maxpos][32]; inverse = conjugate
__global__ void k_rope(float* x, int ldx, int n, int nh, int hd, const float* cosv, const float* sinv, int pos0,
                       int pstride, int inverse) {
    int i = blockIdx.x;
    int p = pos0 + i * pstride;
    for (int t = threadIdx.x; t < nh * 32; t += blockDim.x) {
        int h = t >> 5, j = t & 31;
        float* q = x + (size_t)i * ldx + (size_t)h * hd + (hd - RD) + 2 * j;
        float c = cosv[(size_t)p * 32 + j], s = sinv[(size_t)p * 32 + j];
        if (inverse) s = -s;
        float a = q[0], b = q[1];
        q[0] = a * c - b * s;
        q[1] = a * s + b * c;
    }
}

