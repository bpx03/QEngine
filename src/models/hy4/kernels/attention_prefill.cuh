// ---------------------------------------------------------------- prefill attention on tensor cores (MQA: the 64
// heads of one query are the M dimension). fp16 mma.sync m16n8k16, fp32 accumulate. Keys / values are FP8- or
// FP4-derived (exact in fp16); q and P are rounded to fp16 (2^-11 relative). Block = one query, 8 warps:
// S: warp (mt = w & 3, kh = w >> 2) -> heads 16 mt .. +15, keys 16 kh .. +15 of the 32-key tile;
// O: warp (mt, dh) -> heads 16 mt .. +15, dims 256 dh .. +255 (32 n8 tiles, 128 fp32 accumulators per thread).
constexpr int TK = 16;   // keys per tile (smem: Q 64 KB + K 16 KB + P 2 KB)
constexpr int TC_SMEM = NH * HD * 2 + TK * HD * 2 + NH * TK * 2;
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__global__ void __launch_bounds__(256, 1) k_attn_tc(const float* q, int pos0, const bf16* kvw, const bf16* ckv,
                                                    const int* sel, int nsel, int ldsel, const float* sink, float* o) {
    extern __shared__ __align__(16) char tsm[];
    __half* Qs = (__half*)tsm;                                  // [64][512]
    __half* Ks = Qs + NH * HD;                                  // [16][512]
    __half* Ps = Ks + TK * HD;                                  // [64][16]
    __shared__ float mrow[NH], lrow[NH];
    __shared__ float red[2][NH];                                // per key-half: tile max, then tile sum
    __shared__ float alpha_s[NH];
    const int i = blockIdx.x, t = threadIdx.x, w = t >> 5, lane = t & 31;
    const int p = pos0 + i;
    const int nw = min(WIN, p + 1);
    const int* si = sel ? sel + (size_t)i * ldsel : nullptr;
    const int nk = nw + (si ? nsel : 0);
    const int ntile = (nk + TK - 1) / TK;
    for (int k = t; k < NH * HD / 2; k += 256) {
        float2 v = ((const float2*)(q + (size_t)i * NH * HD))[k];
        ((__half2*)Qs)[k] = __floats2half2_rn(v.x, v.y);
    }
    if (t < NH) {
        mrow[t] = -INFINITY;
        lrow[t] = 0.f;
    }
    const float scale = AT_SCALE;
    const int mt = w & 3, kh = w >> 2, dh = w >> 2;
    const int r0 = 16 * mt + (lane >> 2);                       // fragment rows r0, r0 + 8
    float acc[32][4];
#pragma unroll
    for (int a = 0; a < 32; a++) acc[a][0] = acc[a][1] = acc[a][2] = acc[a][3] = 0.f;
    for (int tile = 0; tile < ntile; tile++) {
        __syncthreads();
        {   // keys -> fp16 smem: thread t -> key t / 16, 32 dims
            int kk = t >> 4, part = t & 15;
            int j = tile * TK + kk;
            const bf16* src = nullptr;
            if (j < nw) src = kvw + (size_t)(p - nw + 1 + j) * HD;
            else if (j < nk) {
                int c = si[j - nw];
                if (c >= 0) src = ckv + (size_t)c * HD;
            }
            __half2* dst = (__half2*)(Ks + kk * HD + part * 32);
            if (src) {
                const bf162* s2 = (const bf162*)(src + part * 32);
#pragma unroll 8
                for (int u = 0; u < 16; u++) {
                    float2 f = __bfloat1622float2(s2[u]);
                    dst[u] = __floats2half2_rn(f.x, f.y);
                }
            } else {
#pragma unroll 8
                for (int u = 0; u < 16; u++) dst[u] = __floats2half2_rn(0.f, 0.f);
            }
        }
        __syncthreads();
        // S = Q K^T for heads 16 mt.., keys 8 kh .. 8 kh + 7
        float sc[1][4] = {{0, 0, 0, 0}};
        for (int ks = 0; ks < HD / 16; ks++) {
            int kc = ks * 16 + (lane & 3) * 2;
            uint32_t a[4];
            a[0] = *(const uint32_t*)(Qs + r0 * HD + kc);
            a[1] = *(const uint32_t*)(Qs + (r0 + 8) * HD + kc);
            a[2] = *(const uint32_t*)(Qs + r0 * HD + kc + 8);
            a[3] = *(const uint32_t*)(Qs + (r0 + 8) * HD + kc + 8);
#pragma unroll
            for (int nt = 0; nt < 1; nt++) {
                int key = 8 * kh + (lane >> 2);
                uint32_t b[2];
                b[0] = *(const uint32_t*)(Ks + key * HD + kc);
                b[1] = *(const uint32_t*)(Ks + key * HD + kc + 8);
                mma16816(sc[nt], a, b);
            }
        }
        // scale + mask; fragment (row r0 / r0 + 8, key 8 kh + 2 (lane & 3) + {0, 1})
        float rmax[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int nt = 0; nt < 1; nt++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                int key = tile * TK + 8 * kh + 2 * (lane & 3) + (e & 1);
                bool ok = key < nk && (key < nw || si[key - nw] >= 0);
                float v = ok ? sc[nt][e] * scale : -INFINITY;
                sc[nt][e] = v;
                rmax[e >> 1] = fmaxf(rmax[e >> 1], v);
            }
        for (int h = 0; h < 2; h++) {
            rmax[h] = fmaxf(rmax[h], __shfl_xor_sync(0xffffffffu, rmax[h], 1));
            rmax[h] = fmaxf(rmax[h], __shfl_xor_sync(0xffffffffu, rmax[h], 2));
        }
        if ((lane & 3) == 0) {
            red[kh][r0] = rmax[0];
            red[kh][r0 + 8] = rmax[1];
        }
        __syncthreads();
        float mnew[2], rsum[2] = {0.f, 0.f};
        for (int h = 0; h < 2; h++) {
            int r = r0 + 8 * h;
            float mo = mrow[r];
            mnew[h] = fmaxf(mo, fmaxf(red[0][r], red[1][r]));
        }
#pragma unroll
        for (int nt = 0; nt < 1; nt++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                int h = e >> 1;
                float pv = mnew[h] == -INFINITY ? 0.f : expf(sc[nt][e] - mnew[h]);
                rsum[h] += pv;
                int key = 8 * kh + 2 * (lane & 3) + (e & 1);
                Ps[(r0 + 8 * h) * TK + key] = __float2half_rn(pv);
            }
        for (int h = 0; h < 2; h++) {
            rsum[h] += __shfl_xor_sync(0xffffffffu, rsum[h], 1);
            rsum[h] += __shfl_xor_sync(0xffffffffu, rsum[h], 2);
        }
        __syncthreads();   // all reads of red (max) done
        if ((lane & 3) == 0) {
            red[kh][r0] = rsum[0];
            red[kh][r0 + 8] = rsum[1];
        }
        __syncthreads();
        if (kh == 0 && (lane & 3) == 0) {   // warps 0..3 own the row stats of their 16 rows
            for (int h = 0; h < 2; h++) {
                int r = r0 + 8 * h;
                float mo = mrow[r];
                float al = mnew[h] == -INFINITY ? 1.f : expf(mo - mnew[h]);
                lrow[r] = lrow[r] * al + red[0][r] + red[1][r];
                mrow[r] = mnew[h];
                alpha_s[r] = al;
            }
        }
        __syncthreads();
        // O = alpha O + P V: rows 16 mt.., dims 256 dh + 8 n + ...
        {
            float al0 = alpha_s[r0], al1 = alpha_s[r0 + 8];
#pragma unroll
            for (int a = 0; a < 32; a++) {
                acc[a][0] *= al0;
                acc[a][1] *= al0;
                acc[a][2] *= al1;
                acc[a][3] *= al1;
            }
#pragma unroll
            for (int ks = 0; ks < TK / 16; ks++) {
                int kc = ks * 16 + (lane & 3) * 2;
                uint32_t a[4];
                a[0] = *(const uint32_t*)(Ps + r0 * TK + kc);
                a[1] = *(const uint32_t*)(Ps + (r0 + 8) * TK + kc);
                a[2] = *(const uint32_t*)(Ps + r0 * TK + kc + 8);
                a[3] = *(const uint32_t*)(Ps + (r0 + 8) * TK + kc + 8);
#pragma unroll
                for (int nt = 0; nt < 32; nt++) {
                    int dim = 256 * dh + 8 * nt + (lane >> 2);
                    __half2 b0 = __halves2half2(Ks[kc * HD + dim], Ks[(kc + 1) * HD + dim]);
                    __half2 b1 = __halves2half2(Ks[(kc + 8) * HD + dim], Ks[(kc + 9) * HD + dim]);
                    uint32_t b[2] = {*(uint32_t*)&b0, *(uint32_t*)&b1};
                    mma16816(acc[nt], a, b);
                }
            }
        }
    }
    __syncthreads();
    for (int h = 0; h < 2; h++) {
        int r = r0 + 8 * h;
        float den = lrow[r] + expf(sink[r] - mrow[r]);
        float* op = o + ((size_t)i * NH + r) * HD + 256 * dh;
#pragma unroll
        for (int nt = 0; nt < 32; nt++) {
            int c = 8 * nt + 2 * (lane & 3);
            op[c] = acc[nt][2 * h] / den;
            op[c + 1] = acc[nt][2 * h + 1] / den;
        }
    }
}

// [hy4-pf-attn2] k_attn_tc with padded shared rows (no 8-way bank conflicts on the fragment loads), V fragments by
// ldmatrix.trans and 16 B key loads; the same tiles, mma sequence and softmax order: bit-identical output
constexpr int QS2 = HD + 8, PS2 = TK + 8;
constexpr int TC2_SMEM = NH * QS2 * 2 + TK * QS2 * 2 + NH * PS2 * 2;
__global__ void __launch_bounds__(256, 1) k_attn_tc2(const float* q, int pos0, const bf16* kvw, const bf16* ckv,
                                                    const int* sel, int nsel, int ldsel, const float* sink, float* o) {
    extern __shared__ __align__(16) char tsm[];
    __half* Qs = (__half*)tsm;                                  // [64][QS2]
    __half* Ks = Qs + NH * QS2;                                 // [16][QS2]
    __half* Ps = Ks + TK * QS2;                                 // [64][PS2]
    __shared__ float mrow[NH], lrow[NH];
    __shared__ float red[2][NH];                                // per key-half: tile max, then tile sum
    __shared__ float alpha_s[NH];
    const int i = blockIdx.x, t = threadIdx.x, w = t >> 5, lane = t & 31;
    const int p = pos0 + i;
    const int nw = min(WIN, p + 1);
    const int* si = sel ? sel + (size_t)i * ldsel : nullptr;
    const int nk = nw + (si ? nsel : 0);
    const int ntile = (nk + TK - 1) / TK;
    for (int k = t; k < NH * HD / 2; k += 256) {
        float2 v = ((const float2*)(q + (size_t)i * NH * HD))[k];
        *(__half2*)(Qs + (k / (HD / 2)) * QS2 + 2 * (k % (HD / 2))) = __floats2half2_rn(v.x, v.y);
    }
    if (t < NH) {
        mrow[t] = -INFINITY;
        lrow[t] = 0.f;
    }
    const float scale = AT_SCALE;
    const int mt = w & 3, kh = w >> 2, dh = w >> 2;
    const int r0 = 16 * mt + (lane >> 2);                       // fragment rows r0, r0 + 8
    float acc[32][4];
#pragma unroll
    for (int a = 0; a < 32; a++) acc[a][0] = acc[a][1] = acc[a][2] = acc[a][3] = 0.f;
    for (int tile = 0; tile < ntile; tile++) {
        __syncthreads();
        {   // keys -> fp16 smem: thread t -> key t / 16, 32 dims
            int kk = t >> 4, part = t & 15;
            int j = tile * TK + kk;
            const bf16* src = nullptr;
            if (j < nw) src = kvw + (size_t)(p - nw + 1 + j) * HD;
            else if (j < nk) {
                int c = si[j - nw];
                if (c >= 0) src = ckv + (size_t)c * HD;
            }
            uint4* dst = (uint4*)(Ks + kk * QS2 + part * 32);
            if (src) {
                const uint4* s4 = (const uint4*)(src + part * 32);
#pragma unroll
                for (int u = 0; u < 4; u++) {
                    uint4 v = s4[u], o4;
                    const bf162* b2 = (const bf162*)&v;
                    __half2* h2 = (__half2*)&o4;
#pragma unroll
                    for (int z = 0; z < 4; z++) {
                        float2 f = __bfloat1622float2(b2[z]);
                        h2[z] = __floats2half2_rn(f.x, f.y);
                    }
                    dst[u] = o4;
                }
            } else {
#pragma unroll
                for (int u = 0; u < 4; u++) dst[u] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();
        // S = Q K^T for heads 16 mt.., keys 8 kh .. 8 kh + 7
        float sc[1][4] = {{0, 0, 0, 0}};
        for (int ks = 0; ks < HD / 16; ks++) {
            int kc = ks * 16 + (lane & 3) * 2;
            uint32_t a[4];
            a[0] = *(const uint32_t*)(Qs + r0 * QS2 + kc);
            a[1] = *(const uint32_t*)(Qs + (r0 + 8) * QS2 + kc);
            a[2] = *(const uint32_t*)(Qs + r0 * QS2 + kc + 8);
            a[3] = *(const uint32_t*)(Qs + (r0 + 8) * QS2 + kc + 8);
#pragma unroll
            for (int nt = 0; nt < 1; nt++) {
                int key = 8 * kh + (lane >> 2);
                uint32_t b[2];
                b[0] = *(const uint32_t*)(Ks + key * QS2 + kc);
                b[1] = *(const uint32_t*)(Ks + key * QS2 + kc + 8);
                mma16816(sc[nt], a, b);
            }
        }
        // scale + mask; fragment (row r0 / r0 + 8, key 8 kh + 2 (lane & 3) + {0, 1})
        float rmax[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int nt = 0; nt < 1; nt++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                int key = tile * TK + 8 * kh + 2 * (lane & 3) + (e & 1);
                bool ok = key < nk && (key < nw || si[key - nw] >= 0);
                float v = ok ? sc[nt][e] * scale : -INFINITY;
                sc[nt][e] = v;
                rmax[e >> 1] = fmaxf(rmax[e >> 1], v);
            }
        for (int h = 0; h < 2; h++) {
            rmax[h] = fmaxf(rmax[h], __shfl_xor_sync(0xffffffffu, rmax[h], 1));
            rmax[h] = fmaxf(rmax[h], __shfl_xor_sync(0xffffffffu, rmax[h], 2));
        }
        if ((lane & 3) == 0) {
            red[kh][r0] = rmax[0];
            red[kh][r0 + 8] = rmax[1];
        }
        __syncthreads();
        float mnew[2], rsum[2] = {0.f, 0.f};
        for (int h = 0; h < 2; h++) {
            int r = r0 + 8 * h;
            float mo = mrow[r];
            mnew[h] = fmaxf(mo, fmaxf(red[0][r], red[1][r]));
        }
#pragma unroll
        for (int nt = 0; nt < 1; nt++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                int h = e >> 1;
                float pv = mnew[h] == -INFINITY ? 0.f : expf(sc[nt][e] - mnew[h]);
                rsum[h] += pv;
                int key = 8 * kh + 2 * (lane & 3) + (e & 1);
                Ps[(r0 + 8 * h) * PS2 + key] = __float2half_rn(pv);
            }
        for (int h = 0; h < 2; h++) {
            rsum[h] += __shfl_xor_sync(0xffffffffu, rsum[h], 1);
            rsum[h] += __shfl_xor_sync(0xffffffffu, rsum[h], 2);
        }
        __syncthreads();   // all reads of red (max) done
        if ((lane & 3) == 0) {
            red[kh][r0] = rsum[0];
            red[kh][r0 + 8] = rsum[1];
        }
        __syncthreads();
        if (kh == 0 && (lane & 3) == 0) {   // warps 0..3 own the row stats of their 16 rows
            for (int h = 0; h < 2; h++) {
                int r = r0 + 8 * h;
                float mo = mrow[r];
                float al = mnew[h] == -INFINITY ? 1.f : expf(mo - mnew[h]);
                lrow[r] = lrow[r] * al + red[0][r] + red[1][r];
                mrow[r] = mnew[h];
                alpha_s[r] = al;
            }
        }
        __syncthreads();
        // O = alpha O + P V: rows 16 mt.., dims 256 dh + 8 n + ...
        {
            float al0 = alpha_s[r0], al1 = alpha_s[r0 + 8];
#pragma unroll
            for (int a = 0; a < 32; a++) {
                acc[a][0] *= al0;
                acc[a][1] *= al0;
                acc[a][2] *= al1;
                acc[a][3] *= al1;
            }
#pragma unroll
            for (int ks = 0; ks < TK / 16; ks++) {
                int kc = ks * 16 + (lane & 3) * 2;
                uint32_t a[4];
                a[0] = *(const uint32_t*)(Ps + r0 * PS2 + kc);
                a[1] = *(const uint32_t*)(Ps + (r0 + 8) * PS2 + kc);
                a[2] = *(const uint32_t*)(Ps + r0 * PS2 + kc + 8);
                a[3] = *(const uint32_t*)(Ps + (r0 + 8) * PS2 + kc + 8);
                // V fragments by ldmatrix.trans (the same values as the scalar half pairs of k_attn_tc): matrices
                // (keys 0-7 | 8-15) x (dims d .. d + 7 | d + 8 .. d + 15) of two n8 tiles
                const int lk = ks * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), ld8 = (lane >> 4) * 8;
#pragma unroll
                for (int nt = 0; nt < 32; nt += 2) {
                    const uint32_t ad = (uint32_t)__cvta_generic_to_shared(Ks + lk * QS2 + 256 * dh + 8 * nt + ld8);
                    uint32_t b[4];
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(ad));
                    mma16816(acc[nt], a, b);
                    mma16816(acc[nt + 1], a, b + 2);
                }
            }
        }
    }
    __syncthreads();
    for (int h = 0; h < 2; h++) {
        int r = r0 + 8 * h;
        float den = lrow[r] + expf(sink[r] - mrow[r]);
        float* op = o + ((size_t)i * NH + r) * HD + 256 * dh;
#pragma unroll
        for (int nt = 0; nt < 32; nt++) {
            int c = 8 * nt + 2 * (lane & 3);
            op[c] = acc[nt][2 * h] / den;
            op[c + 1] = acc[nt][2 * h + 1] / den;
        }
    }
}

// [hy4-p2c] Hy4-flash BF16 tensor-core prefill attention for KVW = 576 (512 nope + 64 rope) cache
// rows and arbitrary head count anh (multiple of 32: 1 block/query for DSA NH=32, 2 blocks/query
// for SWA SWA_NH=64). Native sm_86 BF16 MMA (fp32 accumulate): raw 16-B copy of BF16 K/V (zero
// conversion, exact K/V values) and full FP32 exponent range on Q/K/P (no FP16 overflow/underflow).
constexpr int HY4_TC_NH = 32;
constexpr int HY4_TC_TK = 32;
constexpr int HY4_TC_QS = KVW + 8;            // 584 bf16 (1168 B, 16-B aligned)
constexpr int HY4_TC_PS = HY4_TC_TK + 8;      // 40 bf16
constexpr int HY4_TC_SMEM = HY4_TC_NH * HY4_TC_QS * 2 + HY4_TC_TK * HY4_TC_QS * 2 + HY4_TC_NH * HY4_TC_PS * 2;
static_assert(KVW == 576 && HD == 512, "k_attn_tc2_hy4 assumes Hy4 KVW=576, HD=512");
__device__ __forceinline__ void mma16816_bf16(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__global__ void __launch_bounds__(256, 1) k_attn_tc2_hy4(
    const float* q, int pos0, const bf16* kvw, const bf16* ckv,
    const int* sel, int nsel, int ldsel, const float* sink, float* o,
    int wlen, int anh) {
    extern __shared__ __align__(16) char tsm[];
    bf16* Qs = (bf16*)tsm;                                          // [32][584]
    bf16* Ks = Qs + HY4_TC_NH * HY4_TC_QS;                          // [32][584]
    bf16* Ps = Ks + HY4_TC_TK * HY4_TC_QS;                          // [32][40]
    __shared__ float mrow[HY4_TC_NH], lrow[HY4_TC_NH];
    __shared__ float red[4][HY4_TC_NH];
    __shared__ float alpha_s[HY4_TC_NH];

    const int i = blockIdx.x, h0 = blockIdx.y * HY4_TC_NH;
    const int t = threadIdx.x, w = t >> 5, lane = t & 31;
    const int p = pos0 + i;
    const int nw = min(wlen, p + 1);
    const int* si = sel ? sel + (size_t)i * ldsel : nullptr;
    const int nk = nw + (si ? (nw == 0 ? min(nsel, p + 1) : nsel) : 0);
    const int ntile = (nk + HY4_TC_TK - 1) / HY4_TC_TK;

    for (int k = t; k < HY4_TC_NH * (KVW / 2); k += 256) {
        const int h = k / (KVW / 2), c2 = k % (KVW / 2);
        const float2 v = (h0 + h < anh) ? ((const float2*)(q + ((size_t)i * anh + h0 + h) * KVW))[c2]
                                        : make_float2(0.f, 0.f);
        *(bf162*)(Qs + h * HY4_TC_QS + 2 * c2) = __float22bfloat162_rn(v);
    }
    if (t < HY4_TC_NH) {
        mrow[t] = -INFINITY;
        lrow[t] = 0.f;
    }

    const float scale = AT_SCALE;
    const int mt = w & 1, kh = w >> 1, dh = w >> 1;
    const int r0 = 16 * mt + (lane >> 2);
    float acc[16][4];
#pragma unroll
    for (int a = 0; a < 16; a++) acc[a][0] = acc[a][1] = acc[a][2] = acc[a][3] = 0.f;

    for (int tile = 0; tile < ntile; tile++) {
        __syncthreads();
        {   // 32 keys x 576 bf16 raw 16-B copy: 8 threads/key x 9 uint4 (72 bf16) each
            const int kk = t >> 3, part = t & 7;
            const int j = tile * HY4_TC_TK + kk;
            const bf16* src = nullptr;
            if (j < nw) src = kvw + (size_t)(p - nw + 1 + j) * KVW;
            else if (j < nk) {
                int c = si[j - nw];
                if (c >= 0) src = ckv + (size_t)c * KVW;
            }
            uint4* dst = (uint4*)(Ks + kk * HY4_TC_QS + part * 72);
            if (src) {
                const uint4* s4 = (const uint4*)(src + part * 72);
#pragma unroll
                for (int u = 0; u < 9; u++) dst[u] = s4[u];
            } else {
#pragma unroll
                for (int u = 0; u < 9; u++) dst[u] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();
        // S = Q K^T over full KVW = 576 (512 nope + 64 rope)
        float sc[4] = {0.f, 0.f, 0.f, 0.f};
        for (int ks = 0; ks < KVW / 16; ks++) {
            const int kc = ks * 16 + (lane & 3) * 2;
            uint32_t a[4];
            a[0] = *(const uint32_t*)(Qs + r0 * HY4_TC_QS + kc);
            a[1] = *(const uint32_t*)(Qs + (r0 + 8) * HY4_TC_QS + kc);
            a[2] = *(const uint32_t*)(Qs + r0 * HY4_TC_QS + kc + 8);
            a[3] = *(const uint32_t*)(Qs + (r0 + 8) * HY4_TC_QS + kc + 8);
            const int key = 8 * kh + (lane >> 2);
            uint32_t b[2];
            b[0] = *(const uint32_t*)(Ks + key * HY4_TC_QS + kc);
            b[1] = *(const uint32_t*)(Ks + key * HY4_TC_QS + kc + 8);
            mma16816_bf16(sc, a, b);
        }
        float rmax[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int key = tile * HY4_TC_TK + 8 * kh + 2 * (lane & 3) + (e & 1);
            const bool ok = key < nk && (key < nw || si[key - nw] >= 0);
            const float v = ok ? sc[e] * scale : -INFINITY;
            sc[e] = v;
            rmax[e >> 1] = fmaxf(rmax[e >> 1], v);
        }
        for (int h = 0; h < 2; h++) {
            rmax[h] = fmaxf(rmax[h], __shfl_xor_sync(0xffffffffu, rmax[h], 1));
            rmax[h] = fmaxf(rmax[h], __shfl_xor_sync(0xffffffffu, rmax[h], 2));
        }
        if ((lane & 3) == 0) {
            red[kh][r0] = rmax[0];
            red[kh][r0 + 8] = rmax[1];
        }
        __syncthreads();
        float mnew[2], rsum[2] = {0.f, 0.f};
        for (int h = 0; h < 2; h++) {
            const int r = r0 + 8 * h;
            const float mo = mrow[r];
            mnew[h] = fmaxf(mo, fmaxf(fmaxf(red[0][r], red[1][r]), fmaxf(red[2][r], red[3][r])));
        }
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int h = e >> 1;
            const float pv = mnew[h] == -INFINITY ? 0.f : expf(sc[e] - mnew[h]);
            rsum[h] += pv;
            const int key = 8 * kh + 2 * (lane & 3) + (e & 1);
            Ps[(r0 + 8 * h) * HY4_TC_PS + key] = __float2bfloat16_rn(pv);
        }
        for (int h = 0; h < 2; h++) {
            rsum[h] += __shfl_xor_sync(0xffffffffu, rsum[h], 1);
            rsum[h] += __shfl_xor_sync(0xffffffffu, rsum[h], 2);
        }
        __syncthreads();
        if ((lane & 3) == 0) {
            red[kh][r0] = rsum[0];
            red[kh][r0 + 8] = rsum[1];
        }
        __syncthreads();
        if (kh == 0 && (lane & 3) == 0) {
            for (int h = 0; h < 2; h++) {
                const int r = r0 + 8 * h;
                const float mo = mrow[r];
                const float al = mnew[h] == -INFINITY ? 1.f : expf(mo - mnew[h]);
                lrow[r] = lrow[r] * al + red[0][r] + red[1][r] + red[2][r] + red[3][r];
                mrow[r] = mnew[h];
                alpha_s[r] = al;
            }
        }
        __syncthreads();
        // O = alpha O + P V over V = first HD = 512 dims (4 warps x 128 dims)
        {
            const float al0 = alpha_s[r0], al1 = alpha_s[r0 + 8];
#pragma unroll
            for (int a = 0; a < 16; a++) {
                acc[a][0] *= al0;
                acc[a][1] *= al0;
                acc[a][2] *= al1;
                acc[a][3] *= al1;
            }
#pragma unroll
            for (int ks = 0; ks < HY4_TC_TK / 16; ks++) {
                const int kc = ks * 16 + (lane & 3) * 2;
                uint32_t a[4];
                a[0] = *(const uint32_t*)(Ps + r0 * HY4_TC_PS + kc);
                a[1] = *(const uint32_t*)(Ps + (r0 + 8) * HY4_TC_PS + kc);
                a[2] = *(const uint32_t*)(Ps + r0 * HY4_TC_PS + kc + 8);
                a[3] = *(const uint32_t*)(Ps + (r0 + 8) * HY4_TC_PS + kc + 8);
                const int lk = ks * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), ld8 = (lane >> 4) * 8;
#pragma unroll
                for (int nt = 0; nt < 16; nt += 2) {
                    const uint32_t ad = (uint32_t)__cvta_generic_to_shared(Ks + lk * HY4_TC_QS + 128 * dh + 8 * nt + ld8);
                    uint32_t b[4];
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(ad));
                    mma16816_bf16(acc[nt], a, b);
                    mma16816_bf16(acc[nt + 1], a, b + 2);
                }
            }
        }
    }
    __syncthreads();
    for (int h = 0; h < 2; h++) {
        const int r = r0 + 8 * h;
        if (h0 + r >= anh) continue;
        const float den = lrow[r] + expf(sink[h0 + r] - mrow[r]);
        float* op = o + ((size_t)i * anh + h0 + r) * HD + 128 * dh;
#pragma unroll
        for (int nt = 0; nt < 16; nt++) {
            const int c = 8 * nt + 2 * (lane & 3);
            op[c] = acc[nt][2 * h] / den;
            op[c + 1] = acc[nt][2 * h + 1] / den;
        }
    }
}

// [hy4-pf4-asplit] k_attn_tc2 on a head range [h0, h0 + NHR) of every query (prefill attention split over the cards):
// MT = row tiles of 16 (rows >= NHR are zero Q, never stored). S = Q K^T and the row statistics on 2 MT warps (mt, kh)
// exactly as k_attn_tc2's warps (the same 8-key halves, the same max / sum order); O = alpha O + P V on all 8 warps
// (mt, dim part of 512 / (8 / MT)). Every stored element has k_attn_tc2's arithmetic: bit-identical per head.
template <int MT, int NHR>
constexpr int tc3_smem() { return NHR * QS2 * 2 + TK * QS2 * 2 + 16 * MT * PS2 * 2 + ITOPK * 4; }
// [hy4-pf13-attnsrc] S fragments by ldmatrix (the same registers as the 32-bit loads): A x4 (x2 + zero registers for
// a row tile whose upper 8 rows are >= NHR), B x4 = two k-steps of one 8-key half
__device__ __forceinline__ void ldsm_x4(uint32_t* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((uint32_t)__cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void ldsm_x2(uint32_t* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1]) : "r"((uint32_t)__cvta_generic_to_shared(p)));
}
template <int MT, int NHR>
__global__ void __launch_bounds__(256, 2) k_attn_tc3(const float* q, int pos0, const bf16* kvw, const bf16* ckv,
                                                    const int* sel, int nsel, int ldsel, const float* sink, float* o,
                                                    int h0) {
    constexpr int R = 16 * MT, ND = 8 / MT, DW = HD / ND, NT = DW / 8;
    static_assert(NHR <= R && NHR > R - 16 && NHR % 8 == 0, "rows");
    extern __shared__ __align__(16) char tsm[];
    __half* Qs = (__half*)tsm;                                  // [NHR][QS2]
    __half* Ks = Qs + NHR * QS2;                                // [16][QS2]
    __half* Ps = Ks + TK * QS2;                                 // [R][PS2]
    int* Ss = (int*)(Ps + R * PS2);                             // [nsel] the query's selection row
    __shared__ float mrow[R], lrow[R];
    __shared__ float red[2][R];
    __shared__ float alpha_s[R];
    const int i = blockIdx.x, t = threadIdx.x, w = t >> 5, lane = t & 31;
    const int p = pos0 + i;
    const int nw = min(WIN, p + 1);
    const int* sg = sel ? sel + (size_t)i * ldsel : nullptr;
    const int nk = nw + (sg ? nsel : 0);
    const int* si = Ss;
    if (sg)
        for (int k = t; k < nsel; k += 256) Ss[k] = sg[k];
    const int ntile = (nk + TK - 1) / TK;
    for (int k = t; k < NHR * HD / 2; k += 256) {
        float2 v = ((const float2*)(q + ((size_t)i * NH + h0) * HD))[k];
        *(__half2*)(Qs + (k / (HD / 2)) * QS2 + 2 * (k % (HD / 2))) = __floats2half2_rn(v.x, v.y);
    }
    if (t < R) {
        mrow[t] = -INFINITY;
        lrow[t] = 0.f;
    }
    const float scale = AT_SCALE;
    const bool sw = w < 2 * MT;                                 // S warps
    const int mt = w % MT, kh = w / MT;                         // S role (kh valid for sw)
    const int r0 = 16 * mt + (lane >> 2);                       // fragment rows r0, r0 + 8 (both roles: mt = w % MT)
    const int dq = w / MT;                                      // PV dim part
    // ldmatrix row addresses: A rows 16 mt + (lane & 7) + 8 ((lane >> 3) & 1), dims + 8 (lane >> 4); B keys 8 kh +
    // (lane & 7), dims + 8 ((lane >> 3) & 1) + 16 (lane >> 4)
    const bool a_hi = 16 * mt + 8 < NHR;                        // the tile's upper 8 rows are real heads
    const __half* qrow = Qs + (16 * mt + (lane & 7) + (a_hi ? 8 * ((lane >> 3) & 1) : 0)) * QS2 +
                         (a_hi ? 8 * (lane >> 4) : 8 * ((lane >> 3) & 1));
    const __half* krow = Ks + (8 * kh + (lane & 7)) * QS2 + 8 * ((lane >> 3) & 1) + 16 * (lane >> 4);
    float acc[NT][4];
#pragma unroll
    for (int a = 0; a < NT; a++) acc[a][0] = acc[a][1] = acc[a][2] = acc[a][3] = 0.f;
    float mnew[2] = {0.f, 0.f};
    // [hy4-pf13-attnsrc] each thread's 64 B of the next tile's key rows are loaded into registers while this tile
    // computes (raw bf16; zero rows for masked keys), converted to fp16 and stored at the top of the next tile
    const int kk = t >> 4, part = t & 15;
    uint4 kr[4];
    auto kload = [&](int tile) {
        int j = tile * TK + kk;
        const bf16* src = nullptr;
        if (j < nw) src = kvw + (size_t)(p - nw + 1 + j) * HD;
        else if (j < nk) {
            int c = si[j - nw];
            if (c >= 0) src = ckv + (size_t)c * HD;
        }
        if (src) {
            const uint4* s4 = (const uint4*)(src + part * 32);
#pragma unroll
            for (int u = 0; u < 4; u++) kr[u] = s4[u];
        } else {
#pragma unroll
            for (int u = 0; u < 4; u++) kr[u] = make_uint4(0, 0, 0, 0);
        }
    };
    __syncthreads();                                            // Ss
    kload(0);
    for (int tile = 0; tile < ntile; tile++) {
        __syncthreads();
        {
            uint4* dst = (uint4*)(Ks + kk * QS2 + part * 32);
#pragma unroll
            for (int u = 0; u < 4; u++) {
                uint4 o4;
                const bf162* b2 = (const bf162*)&kr[u];
                __half2* h2 = (__half2*)&o4;
#pragma unroll
                for (int z = 0; z < 4; z++) {
                    float2 f = __bfloat1622float2(b2[z]);
                    h2[z] = __floats2half2_rn(f.x, f.y);
                }
                dst[u] = o4;
            }
            if (tile + 1 < ntile) kload(tile + 1);
        }
        __syncthreads();
        float sc[4] = {0, 0, 0, 0};
        float rsum[2] = {0.f, 0.f};
        if (sw) {
#pragma unroll 4
            for (int ks = 0; ks < HD / 16; ks += 2) {
                uint32_t a0[4], a1[4], b[4];
                if (a_hi) {
                    ldsm_x4(a0, qrow + ks * 16);
                    ldsm_x4(a1, qrow + ks * 16 + 16);
                } else {
                    uint32_t x[2];
                    ldsm_x2(x, qrow + ks * 16);
                    a0[0] = x[0], a0[2] = x[1], a0[1] = a0[3] = 0u;
                    ldsm_x2(x, qrow + ks * 16 + 16);
                    a1[0] = x[0], a1[2] = x[1], a1[1] = a1[3] = 0u;
                }
                ldsm_x4(b, krow + ks * 16);
                mma16816(sc, a0, b);
                mma16816(sc, a1, b + 2);
            }
            float rmax[2] = {-INFINITY, -INFINITY};
#pragma unroll
            for (int e = 0; e < 4; e++) {
                int key = tile * TK + 8 * kh + 2 * (lane & 3) + (e & 1);
                bool ok = key < nk && (key < nw || si[key - nw] >= 0);
                float v = ok ? sc[e] * scale : -INFINITY;
                sc[e] = v;
                rmax[e >> 1] = fmaxf(rmax[e >> 1], v);
            }
            for (int h = 0; h < 2; h++) {
                rmax[h] = fmaxf(rmax[h], __shfl_xor_sync(0xffffffffu, rmax[h], 1));
                rmax[h] = fmaxf(rmax[h], __shfl_xor_sync(0xffffffffu, rmax[h], 2));
            }
            if ((lane & 3) == 0) {
                red[kh][r0] = rmax[0];
                red[kh][r0 + 8] = rmax[1];
            }
        }
        __syncthreads();
        if (sw) {
            for (int h = 0; h < 2; h++) {
                int r = r0 + 8 * h;
                float mo = mrow[r];
                mnew[h] = fmaxf(mo, fmaxf(red[0][r], red[1][r]));
            }
#pragma unroll
            for (int e = 0; e < 4; e++) {
                int h = e >> 1;
                float pv = mnew[h] == -INFINITY ? 0.f : expf(sc[e] - mnew[h]);
                rsum[h] += pv;
                int key = 8 * kh + 2 * (lane & 3) + (e & 1);
                Ps[(r0 + 8 * h) * PS2 + key] = __float2half_rn(pv);
            }
            for (int h = 0; h < 2; h++) {
                rsum[h] += __shfl_xor_sync(0xffffffffu, rsum[h], 1);
                rsum[h] += __shfl_xor_sync(0xffffffffu, rsum[h], 2);
            }
        }
        __syncthreads();
        if (sw && (lane & 3) == 0) {
            red[kh][r0] = rsum[0];
            red[kh][r0 + 8] = rsum[1];
        }
        __syncthreads();
        if (sw && kh == 0 && (lane & 3) == 0) {
            for (int h = 0; h < 2; h++) {
                int r = r0 + 8 * h;
                float mo = mrow[r];
                float al = mnew[h] == -INFINITY ? 1.f : expf(mo - mnew[h]);
                lrow[r] = lrow[r] * al + red[0][r] + red[1][r];
                mrow[r] = mnew[h];
                alpha_s[r] = al;
            }
        }
        __syncthreads();
        {
            float al0 = alpha_s[r0], al1 = alpha_s[r0 + 8];
#pragma unroll
            for (int a = 0; a < NT; a++) {
                acc[a][0] *= al0;
                acc[a][1] *= al0;
                acc[a][2] *= al1;
                acc[a][3] *= al1;
            }
            int kc = (lane & 3) * 2;
            uint32_t a[4];
            a[0] = *(const uint32_t*)(Ps + r0 * PS2 + kc);
            a[1] = *(const uint32_t*)(Ps + (r0 + 8) * PS2 + kc);
            a[2] = *(const uint32_t*)(Ps + r0 * PS2 + kc + 8);
            a[3] = *(const uint32_t*)(Ps + (r0 + 8) * PS2 + kc + 8);
            const int lk = ((lane >> 3) & 1) * 8 + (lane & 7), ld8 = (lane >> 4) * 8;
#pragma unroll
            for (int nt = 0; nt < NT; nt += 2) {
                const uint32_t ad = (uint32_t)__cvta_generic_to_shared(Ks + lk * QS2 + DW * dq + 8 * nt + ld8);
                uint32_t b[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(ad));
                mma16816(acc[nt], a, b);
                mma16816(acc[nt + 1], a, b + 2);
            }
        }
    }
    __syncthreads();
    for (int h = 0; h < 2; h++) {
        int r = r0 + 8 * h;
        if (r >= NHR) continue;
        float den = lrow[r] + expf(sink[h0 + r] - mrow[r]);
        float* op = o + ((size_t)i * NH + h0 + r) * HD + DW * dq;
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            int c = 8 * nt + 2 * (lane & 3);
            op[c] = acc[nt][2 * h] / den;
            op[c + 1] = acc[nt][2 * h + 1] / den;
        }
    }
}

// [hy4-pf13-attnsrc] k_attn_tc3 transposed, bitwise equal per element: the mma runs with keys / dims as M and the
// share's heads as N (m16n8k16 is symmetric per element: same products, same order; tests/mmat_test.cu), so a share of
// NHR = 8 NN heads needs no padded rows (96 instead of 128 + 128 mma per 16-key tile at 24 heads). S^T = K Q^T on NN
// warps (one 8-head column each, the 32-step chain as before); the row statistics stay in that warp (max: any order;
// the per-half sums by xor 4 / 8 / 16 = k_attn_tc3's xor 1 / 2 tree over the key pairs; l * al + sum0 + sum1), so one
// barrier passes P and alpha to the PV step: O^T = V^T P^T on all 8 warps (64 dims x NHR heads each).
template <int NHR>
constexpr int tc5_smem() { return NHR * QS2 * 2 + TK * QS2 * 2 + NHR * PS2 * 2 + ITOPK * 4; }
template <int NHR>
__global__ void __launch_bounds__(256, 2) k_attn_tc5(const float* q, int pos0, const bf16* kvw, const bf16* ckv,
                                                    const int* sel, int nsel, int ldsel, const float* sink, float* o,
                                                    int h0) {
    constexpr int NN = NHR / 8, MW = HD / 8 / 16;               // head columns; m16 dim tiles per PV warp
    static_assert(NHR % 8 == 0 && NN <= 8, "heads");
    extern __shared__ __align__(16) char tsm[];
    __half* Qs = (__half*)tsm;                                  // [NHR][QS2]
    __half* Ks = Qs + NHR * QS2;                                // [16][QS2]
    __half* Ps = Ks + TK * QS2;                                 // [NHR][PS2] (head-major, as k_attn_tc3)
    int* Ss = (int*)(Ps + NHR * PS2);                           // [nsel]
    __shared__ float alpha_s[NHR], den_s[NHR];
    const int i = blockIdx.x, t = threadIdx.x, w = t >> 5, lane = t & 31, g = lane >> 2, qd = lane & 3;
    const int p = pos0 + i;
    const int nw = min(WIN, p + 1);
    const int* sg = sel ? sel + (size_t)i * ldsel : nullptr;
    const int nk = nw + (sg ? nsel : 0);
    const int* si = Ss;
    const int ntile = (nk + TK - 1) / TK;
    for (int k = t; k < NHR * HD / 2; k += 256) {
        float2 v = ((const float2*)(q + ((size_t)i * NH + h0) * HD))[k];
        *(__half2*)(Qs + (k / (HD / 2)) * QS2 + 2 * (k % (HD / 2))) = __floats2half2_rn(v.x, v.y);
    }
    if (sg)
        for (int k = t; k < nsel; k += 256) Ss[k] = sg[k];
    const float scale = AT_SCALE;
    // S role (w < NN): heads 8 w + 2 qd + c (c = e & 1), keys g + 8 (e >> 1); running statistics per head column
    float mrun[2] = {-INFINITY, -INFINITY}, lrun[2] = {0.f, 0.f};
    const __half* qb = Qs + (8 * w + (lane & 7)) * QS2 + 8 * ((lane >> 3) & 1) + 16 * (lane >> 4);   // B = Q^T, x4 = 2 k-steps
    const __half* ka = Ks + ((lane & 7) + 8 * ((lane >> 3) & 1)) * QS2 + 8 * (lane >> 4);         // A = K, x4 = 1 k-step
    // PV role: dims 64 w + 16 m + g (+ 8), heads 8 n + 2 qd (+ 1)
    const __half* va = Ks + ((lane & 7) + 8 * (lane >> 4)) * QS2 + 64 * w + 8 * ((lane >> 3) & 1);  // A = V^T (.trans)
    float acc[MW][NN][4];
#pragma unroll
    for (int m = 0; m < MW; m++)
#pragma unroll
        for (int n = 0; n < NN; n++) acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.f;
    const int kk = t >> 4, part = t & 15;
    uint4 kr[4];
    auto kload = [&](int tile) {
        int j = tile * TK + kk;
        const bf16* src = nullptr;
        if (j < nw) src = kvw + (size_t)(p - nw + 1 + j) * HD;
        else if (j < nk) {
            int c = si[j - nw];
            if (c >= 0) src = ckv + (size_t)c * HD;
        }
        if (src) {
            const uint4* s4 = (const uint4*)src;                // 16 B pieces u * 16 + part: 256 B runs per u
#pragma unroll
            for (int u = 0; u < 4; u++) kr[u] = s4[u * 16 + part];
        } else {
#pragma unroll
            for (int u = 0; u < 4; u++) kr[u] = make_uint4(0, 0, 0, 0);
        }
    };
    __syncthreads();                                            // Ss, Qs
    kload(0);
    for (int tile = 0; tile < ntile; tile++) {
        __syncthreads();                                        // the previous tile's PV reads of Ks / Ps / alpha_s
        {
            uint4* dst = (uint4*)(Ks + kk * QS2);
#pragma unroll
            for (int u = 0; u < 4; u++) {
                uint4 o4;
                const bf162* b2 = (const bf162*)&kr[u];
                __half2* h2 = (__half2*)&o4;
#pragma unroll
                for (int z = 0; z < 4; z++) {
                    float2 f = __bfloat1622float2(b2[z]);
                    h2[z] = __floats2half2_rn(f.x, f.y);
                }
                dst[u * 16 + part] = o4;
            }
            if (tile + 1 < ntile) kload(tile + 1);
        }
        __syncthreads();
        if (w < NN) {
            float sc[4] = {0, 0, 0, 0};
#pragma unroll 4
            for (int ks = 0; ks < HD / 16; ks += 2) {
                uint32_t a0[4], a1[4], b[4];
                ldsm_x4(b, qb + ks * 16);
                ldsm_x4(a0, ka + ks * 16);
                ldsm_x4(a1, ka + ks * 16 + 16);
                mma16816(sc, a0, b);
                mma16816(sc, a1, b + 2);
            }
            float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
            for (int e = 0; e < 4; e++) {
                int key = tile * TK + g + 8 * (e >> 1);
                bool ok = key < nk && (key < nw || si[key - nw] >= 0);
                float v = ok ? sc[e] * scale : -INFINITY;
                sc[e] = v;
                mx[e & 1] = fmaxf(mx[e & 1], v);
            }
#pragma unroll
            for (int c = 0; c < 2; c++) {
                mx[c] = fmaxf(mx[c], __shfl_xor_sync(0xffffffffu, mx[c], 4));
                mx[c] = fmaxf(mx[c], __shfl_xor_sync(0xffffffffu, mx[c], 8));
                mx[c] = fmaxf(mx[c], __shfl_xor_sync(0xffffffffu, mx[c], 16));
            }
            // branch-free (k_attn_tc3's values): expf is computed for every element and selected after (mnew = -inf:
            // pv 0); expf(mrun - 0) = 0 there -> al = 0 + 1 = 1; otherwise x + 0 = x
            float mnew[2], mz[2], pv[4], hs[2][2];
#pragma unroll
            for (int c = 0; c < 2; c++) {
                mnew[c] = fmaxf(mrun[c], mx[c]);
                mz[c] = mnew[c] == -INFINITY ? 0.f : mnew[c];
            }
#pragma unroll
            for (int e = 0; e < 4; e++) {
                pv[e] = expf(sc[e] - mz[e & 1]);
                pv[e] = mnew[e & 1] == -INFINITY ? 0.f : pv[e];   // review pf13 L1: a NaN score gives 0 there, as tc2
                Ps[(8 * w + 2 * qd + (e & 1)) * PS2 + g + 8 * (e >> 1)] = __float2half_rn(pv[e]);
            }
#pragma unroll
            for (int e = 0; e < 4; e++) pv[e] += __shfl_xor_sync(0xffffffffu, pv[e], 4);
#pragma unroll
            for (int e = 0; e < 4; e++) pv[e] += __shfl_xor_sync(0xffffffffu, pv[e], 8);
#pragma unroll
            for (int e = 0; e < 4; e++) {
                pv[e] += __shfl_xor_sync(0xffffffffu, pv[e], 16);
                hs[e >> 1][e & 1] = pv[e];
            }
#pragma unroll
            for (int c = 0; c < 2; c++) {
                float al = expf(mrun[c] - mz[c]) + (mnew[c] == -INFINITY ? 1.f : 0.f);
                lrun[c] = lrun[c] * al + hs[0][c] + hs[1][c];
                mrun[c] = mnew[c];
                if (g == 0) alpha_s[8 * w + 2 * qd + c] = al;
            }
        }
        __syncthreads();
        {
            uint32_t b[NN][2];
            float al[NN][2];
#pragma unroll
            for (int n = 0; n < NN; n++) {
                b[n][0] = *(const uint32_t*)(Ps + (8 * n + g) * PS2 + 2 * qd);
                b[n][1] = *(const uint32_t*)(Ps + (8 * n + g) * PS2 + 2 * qd + 8);
                al[n][0] = alpha_s[8 * n + 2 * qd];
                al[n][1] = alpha_s[8 * n + 2 * qd + 1];
            }
#pragma unroll
            for (int m = 0; m < MW; m++) {
                uint32_t a[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                             : "r"((uint32_t)__cvta_generic_to_shared(va + 16 * m)));
#pragma unroll
                for (int n = 0; n < NN; n++) {
                    acc[m][n][0] *= al[n][0];
                    acc[m][n][1] *= al[n][1];
                    acc[m][n][2] *= al[n][0];
                    acc[m][n][3] *= al[n][1];
                    mma16816(acc[m][n], a, b[n]);
                }
            }
        }
    }
    if (w < NN && g == 0)
#pragma unroll
        for (int c = 0; c < 2; c++) {
            const int hh = 8 * w + 2 * qd + c;
            den_s[hh] = lrun[c] + expf(sink[h0 + hh] - mrun[c]);
        }
    __syncthreads();
#pragma unroll
    for (int m = 0; m < MW; m++)
#pragma unroll
        for (int n = 0; n < NN; n++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int hh = 8 * n + 2 * qd + (e & 1), d = 64 * w + 16 * m + g + 8 * (e >> 1);
                o[((size_t)i * NH + h0 + hh) * HD + d] = acc[m][n][e] / den_s[hh];
            }
}

// combine split partials: block per (query, head), 256 threads (2 dims each)
__global__ void k_attn_comb(const float* part, int nsplit, const float* sink, float* o, int h0 = 0, int pos0 = 0,
                            const float* rcos = nullptr, const float* rsin = nullptr, bf16* oq = nullptr,
                            int nh = NH) {
    int i = blockIdx.x, hh = blockIdx.y + h0, t = threadIdx.x;
    const float* pp = part + ((size_t)i * nh + hh) * nsplit * (HD + 2);
    float m = -INFINITY;
    for (int s = 0; s < nsplit; s++) m = fmaxf(m, pp[s * (HD + 2)]);
    float l = 0.f, a0 = 0.f, a1 = 0.f;
    for (int s = 0; s < nsplit; s++) {
        float ms = pp[s * (HD + 2)];
        float f = ms == -INFINITY ? 0.f : expf(ms - m);
        l += pp[s * (HD + 2) + 1] * f;
        a0 += pp[s * (HD + 2) + 2 + 2 * t] * f;
        a1 += pp[s * (HD + 2) + 2 + 2 * t + 1] * f;
    }
    float den = l + expf(sink[hh] - m);
    float* op = o + ((size_t)i * nh + hh) * HD + 2 * t;
    float a = a0 / den, b = a1 / den;
    if (rcos && 2 * t >= HD - RD) {   // R10: inverse rope (k_rope, inverse = 1)
        const int jj = t - (HD - RD) / 2, p = pos0 + i;
        const float c = rcos[(size_t)p * 32 + jj], sn = -rsin[(size_t)p * 32 + jj];
        const float a2 = a * c - b * sn, b2 = a * sn + b * c;
        a = a2;
        b = b2;
    }
    op[0] = a;
    op[1] = b;
    if (oq) q8_pair(a, b, oq + ((size_t)i * nh + hh) * HD + 2 * t);   // R10: the wo_a input, FP8-rounded bf16
}

// fp32 [n][K] -> bf16 rows into a strided buffer (window cache store)
__global__ void k_to_bf16(const float* x, int n, int K, bf16* y, int ldy) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)n * K) return;
    int i = (int)(t / K), k = (int)(t % K);
    y[(size_t)i * ldy + k] = __float2bfloat16(x[t]);
}

