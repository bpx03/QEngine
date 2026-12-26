// Flash-Next / Qwen4 kernels: QSA attention, prefill forms and the split merge. Lines 3672-4371 of flash_kernels.cuh before the R4 split.
// Holds: k_qsa_attn_b, k_qsa_attn_rows, k_qsa_attn_tc, k_qsa_attn_tc2, AttnDst, PllSend, k_attn_merge, k_attn_mcomb1.
// A piece of kernels.cuh, included there inside namespace flash after kernels/exchange_h16.cuh; not a standalone header.
// as k_qsa_attn, q of a peer's head from the receive buffer (after its flag); the last block bumps the q exchange
template <bool K8I = false>
__global__ void k_qsa_attn_b(const float* __restrict__ qb, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
                             const float* __restrict__ ks, const float* __restrict__ vs, const int* __restrict__ pos0,
                             float* __restrict__ out, Plan p, const __grid_constant__ Xchg xq, const int* __restrict__ sel,
                             const int* __restrict__ nsel, int lbmax, const int* __restrict__ kvb0 = nullptr) { QE_IDLE_PROBE_SITE;
    __shared__ float qs[HD];
    __shared__ float wm[8], wl[8];
    __shared__ float wacc[8][HD];
    __shared__ unsigned s_s;
    if (kvb0) { const size_t rb = *kvb0; kc += rb * NKV * HD; vc += rb * NKV * HD; ks += rb * NKV; vs += rb * NKV; }  // slot region
    const int h = blockIdx.x, t = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int owner = qown(p, h);
    if (threadIdx.x == 0) {
        const unsigned s = *xq.seq + 1;
        if (owner != p.rank)
            for (unsigned ws_ = 0; (int)(qe_ld_acquire_sys(xq.flags[p.rank] + owner) - s) < 0;) { qe_wsleep(20); QE_WD_POLL(ws_, kWdQsaX, owner, s, qe_ld_acquire_sys(xq.flags[p.rank] + owner)); }
        s_s = s;
    }
    __syncthreads();
    const float* qsrc = owner == p.rank ? qb + ((size_t)t * (NQ + 4) + h) * HD
                                        : xq.recv[p.rank] + (((size_t)(s_s & (XSLOT - 1)) * p.ngpu + owner) * XROWS + t) * qper(p) + (h - qbeg(p, owner)) * HD;
    qs[threadIdx.x] = __ldcg(qsrc + threadIdx.x) * (1.f / 16.f);
    __syncthreads();
    const int kvh = h / (NQ / NKV);
    const int pos = *pos0 + t;
    float q8[8];
#pragma unroll
    for (int e = 0; e < 8; e++) q8[e] = qs[lane * 8 + e];
    float mx = -INFINITY, l = 0.f, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    // keys: all owned rows <= pos (no selection), else the rows of the selected blocks + the owned tail rows
    const int ns = sel ? nsel[t] : -1;
    const int nrows_all = owned_upto(p, pos);
    const int rc = ns < 0 ? nrows_all : owned_upto(p, IDX_R * ((pos + 1) / IDX_R) - 1);  // rows of complete blocks
    const int nit = ns < 0 ? nrows_all : ns * IDX_R + (nrows_all - rc);
    for (int it = warp; it < nit; it += 8) {
        const int r = ns < 0 ? it : (it < ns * IDX_R ? sel[(size_t)t * lbmax + it / IDX_R] * IDX_R + it % IDX_R : rc + it - ns * IDX_R);
        const uint2 kw = *reinterpret_cast<const uint2*>(kc + ((size_t)r * NKV + kvh) * HD + lane * 8);
        const uint8_t* kb = reinterpret_cast<const uint8_t*>(&kw);
        float sc = 0.f;
#pragma unroll
        for (int e = 0; e < 8; e++) sc += q8[e] * kv8_f<K8I>(kb + e);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sc += __shfl_xor_sync(0xffffffffu, sc, o);
        sc *= ks[r * NKV + kvh];
        const float nm = fmaxf(mx, sc);
        const float c = __expf(mx - nm), e1 = __expf(sc - nm);
        l = l * c + e1;
        const uint2 vw = *reinterpret_cast<const uint2*>(vc + ((size_t)r * NKV + kvh) * HD + lane * 8);
        const uint8_t* vb = reinterpret_cast<const uint8_t*>(&vw);
        const float vsc = vs[r * NKV + kvh] * e1;
#pragma unroll
        for (int e = 0; e < 8; e++) acc[e] = acc[e] * c + vsc * kv8_f<K8I>(vb + e);
        mx = nm;
    }
    if (lane == 0) { wm[warp] = mx; wl[warp] = l; }
#pragma unroll
    for (int e = 0; e < 8; e++) wacc[warp][lane * 8 + e] = acc[e];
    __syncthreads();
    float M = -INFINITY;
    for (int w = 0; w < 8; w++) M = fmaxf(M, wm[w]);
    float* o = out + ((size_t)t * NQ + h) * (HD + 2);
    float a = 0.f, L = 0.f;
    for (int w = 0; w < 8; w++) {
        const float c = wm[w] == -INFINITY ? 0.f : __expf(wm[w] - M);
        a += c * wacc[w][threadIdx.x];
        L += c * wl[w];
    }
    o[threadIdx.x] = a;
    if (threadIdx.x == 0) { o[HD] = M; o[HD + 1] = L; }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(xq.done, 1u) == gridDim.x * gridDim.y - 1) {
            *xq.done = 0;
            *xq.seq = s_s;
            __threadfence();
        }
    }
}
// Prefill attention: block = (q head, 8 query rows), one warp per row walks all its keys (K/V of the block's rows are
// shared through L1); 2 keys per iteration. Same outputs as k_qsa_attn_b (unnormalized sum, max, sum of exp).
template <bool K8I = false>
__global__ void __launch_bounds__(256) k_qsa_attn_rows(const float* __restrict__ qb, const uint8_t* __restrict__ kc,
                                                       const uint8_t* __restrict__ vc, const float* __restrict__ ks,
                                                       const float* __restrict__ vs, const int* __restrict__ pos0,
                                                       float* __restrict__ out, Plan p, const __grid_constant__ Xchg xq, const int* __restrict__ sel,
                                                       const int* __restrict__ nsel, int lbmax, int m,
                                                       const int* __restrict__ kvb0 = nullptr) { QE_IDLE_PROBE_SITE;
    __shared__ unsigned s_s;
    if (kvb0) { const size_t rb = *kvb0; kc += rb * NKV * HD; vc += rb * NKV * HD; ks += rb * NKV; vs += rb * NKV; }  // slot region
    const int h = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int t = blockIdx.y * 8 + warp;
    const int owner = qown(p, h);
    if (threadIdx.x == 0) {
        const unsigned s = *xq.seq + 1;
        if (owner != p.rank)
            for (unsigned ws_ = 0; (int)(qe_ld_acquire_sys(xq.flags[p.rank] + owner) - s) < 0;) { qe_wsleep(20); QE_WD_POLL(ws_, kWdQsaX, owner, s, qe_ld_acquire_sys(xq.flags[p.rank] + owner)); }
        s_s = s;
    }
    __syncthreads();
    if (t < m) {
        const float* qsrc = owner == p.rank ? qb + ((size_t)t * (NQ + 4) + h) * HD
                                            : xq.recv[p.rank] + (((size_t)(s_s & (XSLOT - 1)) * p.ngpu + owner) * XROWS + t) * qper(p) + (h - qbeg(p, owner)) * HD;
        float q8[8];
#pragma unroll
        for (int e = 0; e < 8; e++) q8[e] = __ldcg(qsrc + lane * 8 + e) * (1.f / 16.f);
        const int kvh = h / (NQ / NKV);
        const int pos = *pos0 + t;
        const int ns = sel ? nsel[t] : -1;
        const int nrows_all = owned_upto(p, pos);
        const int rc = ns < 0 ? nrows_all : owned_upto(p, IDX_R * ((pos + 1) / IDX_R) - 1);
        const int nit = ns < 0 ? nrows_all : ns * IDX_R + (nrows_all - rc);
        float mx = -INFINITY, l = 0.f, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int it = 0; it < nit; it++) {
            const int r = ns < 0 ? it : (it < ns * IDX_R ? sel[(size_t)t * lbmax + it / IDX_R] * IDX_R + it % IDX_R : rc + it - ns * IDX_R);
            const uint2 kw = *reinterpret_cast<const uint2*>(kc + ((size_t)r * NKV + kvh) * HD + lane * 8);
            const uint2 vw = *reinterpret_cast<const uint2*>(vc + ((size_t)r * NKV + kvh) * HD + lane * 8);
            const float ksc = ks[r * NKV + kvh], vsc0 = vs[r * NKV + kvh];
            const uint8_t* kb = reinterpret_cast<const uint8_t*>(&kw);
            float sc = 0.f;
#pragma unroll
            for (int e = 0; e < 8; e++) sc += q8[e] * kv8_f<K8I>(kb + e);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sc += __shfl_xor_sync(0xffffffffu, sc, o);
            sc *= ksc;
            const float nm = fmaxf(mx, sc);
            const float c = __expf(mx - nm), e1 = __expf(sc - nm);
            l = l * c + e1;
            const uint8_t* vb = reinterpret_cast<const uint8_t*>(&vw);
            const float vsc = vsc0 * e1;
#pragma unroll
            for (int e = 0; e < 8; e++) acc[e] = acc[e] * c + vsc * kv8_f<K8I>(vb + e);
            mx = nm;
        }
        float* o = out + ((size_t)t * NQ + h) * (HD + 2);
#pragma unroll
        for (int e = 0; e < 8; e++) o[lane * 8 + e] = acc[e];
        if (lane == 0) { o[HD] = mx; o[HD + 1] = l; }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(xq.done, 1u) == gridDim.x * gridDim.y - 1) {
            *xq.done = 0;
            *xq.seq = s_s;
            __threadfence();
        }
    }
}
// Prefill attention on tensor cores (no block selection: all owned rows <= pos). Block = (q head, 64 query rows),
// 4 warps x 16 rows; key tiles of 32 owned rows. K stays raw fp8 widened exactly to fp16 (its per-row scale applied to
// the scores), V widened with its per-row scale; fp16 mma, fp32 online softmax. Same outputs as k_qsa_attn_rows.
constexpr int TA_ROWS = 64, TA_KEYS = 32, TA_SROW = HD + 8;
constexpr size_t TA_SMEM = (size_t)(TA_ROWS + 2 * TA_KEYS) * TA_SROW * 2 + TA_KEYS * 4;
__device__ __forceinline__ void ta_ldsm4(uint32_t r[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((unsigned)__cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void ta_ldsm4t(uint32_t r[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((unsigned)__cvta_generic_to_shared(p)));
}
__device__ __forceinline__ uint32_t ta_f8x2(unsigned short v) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)v, __NV_E4M3);
    return (uint32_t)h.x | ((uint32_t)h.y << 16);
}
// 2 signed int8 bytes -> 2 exact fp16 integers q in [-128, 127]: (1024 + (q + 128)) - 1152 = q
__device__ __forceinline__ uint32_t ta_i8x2(unsigned short v) {
    const uint32_t u = (uint32_t)v ^ 0x00008080u;
    const uint32_t a = __byte_perm(u, 0x6400u, 0x5150);
    const uint32_t c = 0x64806480u;
    const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&c));
    return *reinterpret_cast<const uint32_t*>(&h);
}
template <bool K8I>
__device__ __forceinline__ uint32_t ta_kv8x2(unsigned short v) {
    if constexpr (K8I) return ta_i8x2(v);
    else return ta_f8x2(v);
}
template <bool K8I = false>
__global__ void __launch_bounds__(128) k_qsa_attn_tc(const float* __restrict__ qb, const uint8_t* __restrict__ kc,
                                                     const uint8_t* __restrict__ vc, const float* __restrict__ ks,
                                                     const float* __restrict__ vs, const int* __restrict__ pos0,
                                                     float* __restrict__ out, Plan p, const __grid_constant__ Xchg xq, int m,
                                                     const int* __restrict__ kvb0 = nullptr) { QE_IDLE_PROBE_SITE;
    extern __shared__ __align__(16) unsigned char ta_sm[];
    if (kvb0) { const size_t rb = *kvb0; kc += rb * NKV * HD; vc += rb * NKV * HD; ks += rb * NKV; vs += rb * NKV; }  // slot region
    __half* Qs = reinterpret_cast<__half*>(ta_sm);
    __half* Ks = Qs + TA_ROWS * TA_SROW;
    __half* Vs = Ks + TA_KEYS * TA_SROW;
    float* kss = reinterpret_cast<float*>(Vs + TA_KEYS * TA_SROW);
    __shared__ unsigned s_s;
    const int h = blockIdx.x, tb = blockIdx.y * TA_ROWS, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int owner = qown(p, h), kvh = h / (NQ / NKV);
    if (threadIdx.x == 0) {
        const unsigned s = *xq.seq + 1;
        if (owner != p.rank)
            for (unsigned ws_ = 0; (int)(qe_ld_acquire_sys(xq.flags[p.rank] + owner) - s) < 0;) { qe_wsleep(20); QE_WD_POLL(ws_, kWdQsaX, owner, s, qe_ld_acquire_sys(xq.flags[p.rank] + owner)); }
        s_s = s;
    }
    __syncthreads();
    const int pos = *pos0;
    for (int idx = threadIdx.x; idx < TA_ROWS * (HD / 4); idx += blockDim.x) {
        const int r = idx / (HD / 4), c4 = idx % (HD / 4), t = tb + r;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (t < m) {
            const float* qsrc = owner == p.rank ? qb + ((size_t)t * (NQ + 4) + h) * HD
                                                : xq.recv[p.rank] + (((size_t)(s_s & (XSLOT - 1)) * p.ngpu + owner) * XROWS + t) * qper(p) + (h - qbeg(p, owner)) * HD;
            v = __ldcg(reinterpret_cast<const float4*>(qsrc) + c4);
        }
        __half2* d = reinterpret_cast<__half2*>(Qs + r * TA_SROW + c4 * 4);
        d[0] = __floats2half2_rn(v.x * (1.f / 16.f), v.y * (1.f / 16.f));
        d[1] = __floats2half2_rn(v.z * (1.f / 16.f), v.w * (1.f / 16.f));
    }
    const int kend = owned_upto(p, pos + min(tb + TA_ROWS, m) - 1);
    const int r0 = warp * 16 + (lane >> 2), r1 = r0 + 8;
    const int nr0 = tb + r0 < m ? owned_upto(p, pos + tb + r0) : 0;
    const int nr1 = tb + r1 < m ? owned_upto(p, pos + tb + r1) : 0;
    const int wmax = __reduce_max_sync(0xffffffffu, max(nr0, nr1));
    float o[HD / 8][4];
#pragma unroll
    for (int j = 0; j < HD / 8; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    for (int k0 = 0; k0 < kend; k0 += TA_KEYS) {
        __syncthreads();
        for (int c = threadIdx.x; c < TA_KEYS * (HD / 16); c += blockDim.x) {
            const int key = c / (HD / 16), ch = c % (HD / 16), r = k0 + key;
            uint4 kw = make_uint4(0, 0, 0, 0), vw = make_uint4(0, 0, 0, 0);
            float vsc = 0.f;
            if (r < kend) {
                kw = *reinterpret_cast<const uint4*>(kc + ((size_t)r * NKV + kvh) * HD + ch * 16);
                vw = *reinterpret_cast<const uint4*>(vc + ((size_t)r * NKV + kvh) * HD + ch * 16);
                vsc = vs[r * NKV + kvh];
            }
            const unsigned short* kb = reinterpret_cast<const unsigned short*>(&kw);
            const unsigned short* vb = reinterpret_cast<const unsigned short*>(&vw);
            uint32_t kh[8], vh[8];
#pragma unroll
            for (int e = 0; e < 8; e++) {
                kh[e] = ta_kv8x2<K8I>(kb[e]);
                const uint32_t v2 = ta_kv8x2<K8I>(vb[e]);
                const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&v2));
                const __half2 hv = __floats2half2_rn(f.x * vsc, f.y * vsc);
                vh[e] = *reinterpret_cast<const uint32_t*>(&hv);
            }
            uint4* kd = reinterpret_cast<uint4*>(Ks + key * TA_SROW + ch * 16);
            uint4* vd = reinterpret_cast<uint4*>(Vs + key * TA_SROW + ch * 16);
            kd[0] = make_uint4(kh[0], kh[1], kh[2], kh[3]);
            kd[1] = make_uint4(kh[4], kh[5], kh[6], kh[7]);
            vd[0] = make_uint4(vh[0], vh[1], vh[2], vh[3]);
            vd[1] = make_uint4(vh[4], vh[5], vh[6], vh[7]);
        }
        if (threadIdx.x < TA_KEYS) kss[threadIdx.x] = k0 + threadIdx.x < kend ? ks[(k0 + threadIdx.x) * NKV + kvh] : 0.f;
        __syncthreads();
        if (wmax <= k0) continue;  // all rows of this warp end before this tile
        float s[4][4];
#pragma unroll
        for (int j = 0; j < 4; j++) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
        for (int kk = 0; kk < HD / 16; kk++) {
            uint32_t a[4];
            ta_ldsm4(a, Qs + (warp * 16 + (lane & 15)) * TA_SROW + kk * 16 + (lane >> 4) * 8);
#pragma unroll
            for (int np = 0; np < 2; np++) {
                uint32_t b[4];
                ta_ldsm4(b, Ks + (np * 16 + (lane & 7) + ((lane >> 4) << 3)) * TA_SROW + kk * 16 + ((lane >> 3) & 1) * 8);
                mma16(s[2 * np], a, b[0], b[1]);
                mma16(s[2 * np + 1], a, b[2], b[3]);
            }
        }
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const int key = j * 8 + (lane & 3) * 2 + e, kg = k0 + key;
                const float sc = kss[key];
                s[j][e] = kg < nr0 ? s[j][e] * sc : -INFINITY;
                s[j][2 + e] = kg < nr1 ? s[j][2 + e] * sc : -INFINITY;
                mx0 = fmaxf(mx0, s[j][e]);
                mx1 = fmaxf(mx1, s[j][2 + e]);
            }
#pragma unroll
        for (int x = 1; x <= 2; x <<= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, x));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, x));
        }
        const float nm0 = fmaxf(m0, mx0), nm1 = fmaxf(m1, mx1);
        const float c0 = nm0 == -INFINITY ? 1.f : __expf(m0 - nm0), c1 = nm1 == -INFINITY ? 1.f : __expf(m1 - nm1);
        float ls0 = 0.f, ls1 = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                s[j][e] = nm0 == -INFINITY ? 0.f : __expf(s[j][e] - nm0);
                s[j][2 + e] = nm1 == -INFINITY ? 0.f : __expf(s[j][2 + e] - nm1);
                ls0 += s[j][e];
                ls1 += s[j][2 + e];
            }
        l0 = l0 * c0 + ls0;
        l1 = l1 * c1 + ls1;
        m0 = nm0;
        m1 = nm1;
#pragma unroll
        for (int j = 0; j < HD / 8; j++) { o[j][0] *= c0; o[j][1] *= c0; o[j][2] *= c1; o[j][3] *= c1; }
#pragma unroll
        for (int s2 = 0; s2 < 2; s2++) {
            uint32_t a[4];
            a[0] = f2h2(s[2 * s2][0], s[2 * s2][1]);
            a[1] = f2h2(s[2 * s2][2], s[2 * s2][3]);
            a[2] = f2h2(s[2 * s2 + 1][0], s[2 * s2 + 1][1]);
            a[3] = f2h2(s[2 * s2 + 1][2], s[2 * s2 + 1][3]);
#pragma unroll
            for (int dp = 0; dp < HD / 16; dp++) {
                uint32_t b[4];
                ta_ldsm4t(b, Vs + (s2 * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * TA_SROW + dp * 16 + (lane >> 4) * 8);
                mma16(o[2 * dp], a, b[0], b[1]);
                mma16(o[2 * dp + 1], a, b[2], b[3]);
            }
        }
    }
#pragma unroll
    for (int x = 1; x <= 2; x <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, x);
        l1 += __shfl_xor_sync(0xffffffffu, l1, x);
    }
    if (tb + r0 < m) {
        float* ob = out + ((size_t)(tb + r0) * NQ + h) * (HD + 2);
#pragma unroll
        for (int j = 0; j < HD / 8; j++) *reinterpret_cast<float2*>(ob + j * 8 + (lane & 3) * 2) = make_float2(o[j][0], o[j][1]);
        if ((lane & 3) == 0) { ob[HD] = m0; ob[HD + 1] = l0; }
    }
    if (tb + r1 < m) {
        float* ob = out + ((size_t)(tb + r1) * NQ + h) * (HD + 2);
#pragma unroll
        for (int j = 0; j < HD / 8; j++) *reinterpret_cast<float2*>(ob + j * 8 + (lane & 3) * 2) = make_float2(o[j][2], o[j][3]);
        if ((lane & 3) == 0) { ob[HD] = m1; ob[HD + 1] = l1; }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(xq.done, 1u) == gridDim.x * gridDim.y - 1) {
            *xq.done = 0;
            *xq.seq = s_s;
            __threadfence();
        }
    }
}
// v2: block = 4 warps = 2 q heads of one kv head x 2 groups of 16 rows (32 rows), Q fragments in registers, K / V tiles
// of 32 owned rows widened once for both heads; the keys are split into gridDim.z ranges (more blocks for short
// prefill chunks), split z writes its partial to dst.o[z]; k_attn_merge combines the splits (z > 1).
struct AttnDst { float* o[8]; };
// 4 e4m3 bytes -> 4 fp16 values / 256 (exact, subnormals included): the e4m3 bits shifted into an fp16 word are the value
// times 2^-8 (exponent bias 7 vs 15); the 2^8 goes into the scales
__device__ __forceinline__ void f8x4_h(uint32_t w, uint32_t& lo, uint32_t& hi) {
    const uint32_t a = __byte_perm(w, 0, 0x4140), b = __byte_perm(w, 0, 0x4342);
    lo = ((a & 0x007F007Fu) << 7) | ((a & 0x00800080u) << 8);
    hi = ((b & 0x007F007Fu) << 7) | ((b & 0x00800080u) << 8);
}
// 4 signed int8 bytes -> 4 fp16 values / 128 (exact for every q in [-128, 127]; zero bytes -> +0.0):
// u = q ^ 0x80 = q + 128 in [0, 255]; 0x4800 | u = 8.0 + u / 128 = 9.0 + q / 128; minus 9.0 (0x4880) = q / 128.
// The factor 128 goes into the scales (kKv8Scale<true>).
__device__ __forceinline__ void i8x4_h(uint32_t w, uint32_t& lo, uint32_t& hi) {
    const uint32_t u = w ^ 0x80808080u;
    const uint32_t a = __byte_perm(u, 0x4800u, 0x5150), b = __byte_perm(u, 0x4800u, 0x5352);
    const uint32_t c9 = 0x48804880u;
    const __half2 h0 = __hsub2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&c9));
    const __half2 h1 = __hsub2(*reinterpret_cast<const __half2*>(&b), *reinterpret_cast<const __half2*>(&c9));
    lo = *reinterpret_cast<const uint32_t*>(&h0);
    hi = *reinterpret_cast<const uint32_t*>(&h1);
}
template <bool K8I> constexpr float kKv8Scale = K8I ? 128.f : 256.f;
template <bool K8I>
__device__ __forceinline__ void kv8x4_h(uint32_t w, uint32_t& lo, uint32_t& hi) {
    if constexpr (K8I) i8x4_h(w, lo, hi);
    else f8x4_h(w, lo, hi);
}
constexpr int TB_KEYS = 32;
constexpr size_t TB_SMEM = (size_t)2 * TB_KEYS * TA_SROW * 2 + TB_KEYS * 4 + 2 * TB_KEYS * HD + 3 * TB_KEYS * 4;
// K4: 4-bit rows (kv4_mode): 128 nibble bytes + 8 fp16 group scales per (key, kv head) staged, widened to fp16
// (code - 7.5) s with one rounding (n4x8_h; the scales go into the values: key / value scales 1)
template <int RG, bool Q16 = false, bool K4 = false, bool K8I = false>  // 16-row groups per block (block = 2 heads x RG warps); Q16: peers' q in fp16
__global__ void __launch_bounds__(64 * RG) k_qsa_attn_tc2(const float* __restrict__ qb, const uint8_t* __restrict__ kc,
                                                      const uint8_t* __restrict__ vc, const float* __restrict__ ks,
                                                      const float* __restrict__ vs, const int* __restrict__ pos0,
                                                      const __grid_constant__ AttnDst dst, Plan p, const __grid_constant__ Xchg xq, int m,
                                                      const int* __restrict__ kvb0 = nullptr, KvMap km = KvMap()) { QE_IDLE_PROBE_SITE;
    static_assert(!(K4 && K8I), "k_qsa_attn_tc2: K4 and K8I are mutually exclusive");
    extern __shared__ __align__(16) unsigned char ta_sm[];
    const size_t rb0 = kvb0 ? (size_t)*kvb0 : 0;
    if (kvb0 && !km.pt) kv_region<K4>(rb0, kc, vc, ks, vs);  // slot region
    __half* Ks = reinterpret_cast<__half*>(ta_sm);
    __half* Vs = Ks + TB_KEYS * TA_SROW;
    float* kss = reinterpret_cast<float*>(Vs + TB_KEYS * TA_SROW);
    __shared__ unsigned s_s;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = blockIdx.x * 2 + warp / RG, tb = blockIdx.y * 16 * RG, rg = warp % RG;
    const int kvh = (blockIdx.x * 2) / (NQ / NKV);
    if (threadIdx.x == 0) {
        const unsigned s = *xq.seq + 1;
        for (int hh = blockIdx.x * 2; hh < blockIdx.x * 2 + 2; hh++) {
            const int ow = qown(p, hh);
            if (ow != p.rank)
                for (unsigned ws_ = 0; (int)(qe_ld_acquire_sys(xq.flags[p.rank] + ow) - s) < 0;) { qe_wsleep(20); QE_WD_POLL(ws_, kWdQsaX, ow, s, qe_ld_acquire_sys(xq.flags[p.rank] + ow)); }
        }
        s_s = s;
    }
    __syncthreads();
    const int owner = qown(p, h);
    const int pos = *pos0;
    const int g = lane >> 2, t4 = lane & 3;
    const int r0 = rg * 16 + g, r1 = r0 + 8;  // rows of this lane within the block
    // Q fragments (fp16, * 1/16) of rows r0 / r1
    uint32_t qa[HD / 16][4];
    {
        auto qrow = [&](int t) -> const float* {
            if (tb + t >= m) return nullptr;
            const int tt = tb + t;
            return owner == p.rank ? qb + ((size_t)tt * (NQ + 4) + h) * HD
                                   : xq.recv[p.rank] + (((size_t)(s_s & (XSLOT - 1)) * p.ngpu + owner) * XROWS + tt) * qper(p) + (h - qbeg(p, owner)) * HD;
        };
        if (Q16 && owner != p.rank) {
            auto qrow16 = [&](int t) -> const __half* {
                if (tb + t >= m) return nullptr;
                return reinterpret_cast<const __half*>(xq.recv[p.rank] + ((size_t)(s_s & (XSLOT - 1)) * p.ngpu + owner) * XROWS * qper(p)) +
                       (size_t)(tb + t) * qper(p) + (h - qbeg(p, owner)) * HD;
            };
            const __half* h0 = qrow16(r0);
            const __half* h1 = qrow16(r1);
#pragma unroll
            for (int kk = 0; kk < HD / 16; kk++) {
                const int c = kk * 16 + 2 * t4;
                qa[kk][0] = h0 ? __ldcg(reinterpret_cast<const unsigned*>(h0 + c)) : 0u;
                qa[kk][1] = h1 ? __ldcg(reinterpret_cast<const unsigned*>(h1 + c)) : 0u;
                qa[kk][2] = h0 ? __ldcg(reinterpret_cast<const unsigned*>(h0 + c + 8)) : 0u;
                qa[kk][3] = h1 ? __ldcg(reinterpret_cast<const unsigned*>(h1 + c + 8)) : 0u;
            }
        } else {
        const float* q0 = qrow(r0);
        const float* q1 = qrow(r1);
#pragma unroll
        for (int kk = 0; kk < HD / 16; kk++) {
            const int c = kk * 16 + 2 * t4;
            float2 a = q0 ? __ldcg(reinterpret_cast<const float2*>(q0 + c)) : make_float2(0.f, 0.f);
            float2 b = q1 ? __ldcg(reinterpret_cast<const float2*>(q1 + c)) : make_float2(0.f, 0.f);
            float2 a8 = q0 ? __ldcg(reinterpret_cast<const float2*>(q0 + c + 8)) : make_float2(0.f, 0.f);
            float2 b8 = q1 ? __ldcg(reinterpret_cast<const float2*>(q1 + c + 8)) : make_float2(0.f, 0.f);
            qa[kk][0] = f2h2(a.x * (1.f / 16.f), a.y * (1.f / 16.f));
            qa[kk][1] = f2h2(b.x * (1.f / 16.f), b.y * (1.f / 16.f));
            qa[kk][2] = f2h2(a8.x * (1.f / 16.f), a8.y * (1.f / 16.f));
            qa[kk][3] = f2h2(b8.x * (1.f / 16.f), b8.y * (1.f / 16.f));
        }
        }
    }
    const int kend = owned_upto(p, pos + min(tb + 16 * RG, m) - 1);
    const int nr0 = tb + r0 < m ? owned_upto(p, pos + tb + r0) : 0;
    const int nr1 = tb + r1 < m ? owned_upto(p, pos + tb + r1) : 0;
    const int wmax = __reduce_max_sync(0xffffffffu, max(nr0, nr1));
    const int ntile = (kend + TB_KEYS - 1) / TB_KEYS, S = gridDim.z, z = blockIdx.z;
    const int tile0 = z * ntile / S, tile1 = (z + 1) * ntile / S;
    float o[HD / 8][4];
#pragma unroll
    for (int j = 0; j < HD / 8; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    // raw fp8 tiles + scales staged by cp.async one tile ahead
    uint8_t* Kr = reinterpret_cast<uint8_t*>(kss + TB_KEYS);
    uint8_t* Vr = Kr + TB_KEYS * HD;
    float* ksr = reinterpret_cast<float*>(Vr + TB_KEYS * HD);
    float* vsr = ksr + TB_KEYS;
    float* vss = vsr + TB_KEYS;  // V scales * 256 of the current tile (applied to P)
    // K4 staging (inside the fp8 raw area): K nibbles [32][128], V nibbles [32][128], K scales [32][8], V scales [32][8]
    uint8_t* Kr4 = Kr;
    uint8_t* Vr4 = Kr + TB_KEYS * (HD / 2);
    unsigned short* Ks4 = reinterpret_cast<unsigned short*>(Vr4 + TB_KEYS * (HD / 2));
    unsigned short* Vs4 = Ks4 + TB_KEYS * 8;
    auto issue = [&](int tile) {
        const int k0 = tile * TB_KEYS;
        if constexpr (K4) {
            for (int c = threadIdx.x; c < TB_KEYS * 8; c += blockDim.x) {
                const int key = c >> 3, ch = c & 7, r = k0 + key;
                const bool ok = r < kend;
                const uint8_t *k8, *v8;
                const float *s0, *s1;
                kv_rowp<true>(km, kc, vc, ks, vs, rb0, ok ? r : 0, kvh, k8, v8, s0, s1);
                const unsigned sk = (unsigned)__cvta_generic_to_shared(Kr4 + key * (HD / 2) + ch * 16);
                const unsigned sv = (unsigned)__cvta_generic_to_shared(Vr4 + key * (HD / 2) + ch * 16);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sk), "l"(k8 + ch * 16), "r"(ok ? 16 : 0));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sv), "l"(v8 + ch * 16), "r"(ok ? 16 : 0));
                if (ch == 0) {
                    const unsigned a = (unsigned)__cvta_generic_to_shared(Ks4 + key * 8);
                    const unsigned b = (unsigned)__cvta_generic_to_shared(Vs4 + key * 8);
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(a), "l"(s0), "r"(ok ? 16 : 0));
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(b), "l"(s1), "r"(ok ? 16 : 0));
                }
            }
            asm volatile("cp.async.commit_group;");
            return;
        }
        for (int c = threadIdx.x; c < TB_KEYS * (HD / 16); c += blockDim.x) {
            const int key = c / (HD / 16), ch = c % (HD / 16), r = k0 + key;
            const bool ok = r < kend;
            const uint8_t *k8, *v8;
            const float *s0, *s1;
            kv_rowp(km, kc, vc, ks, vs, rb0, ok ? r : 0, kvh, k8, v8, s0, s1);
            const unsigned sk = (unsigned)__cvta_generic_to_shared(Kr + key * HD + ch * 16);
            const unsigned sv = (unsigned)__cvta_generic_to_shared(Vr + key * HD + ch * 16);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sk), "l"(k8 + ch * 16), "r"(ok ? 16 : 0));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sv), "l"(v8 + ch * 16), "r"(ok ? 16 : 0));
        }
        if (threadIdx.x < TB_KEYS) {
            const int r = k0 + threadIdx.x;
            const bool ok = r < kend;
            const uint8_t *k8, *v8;
            const float *s0, *s1;
            kv_rowp(km, kc, vc, ks, vs, rb0, ok ? r : 0, kvh, k8, v8, s0, s1);
            const unsigned a = (unsigned)__cvta_generic_to_shared(ksr + threadIdx.x);
            const unsigned b = (unsigned)__cvta_generic_to_shared(vsr + threadIdx.x);
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(a), "l"(s0), "r"(ok ? 4 : 0));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(b), "l"(s1), "r"(ok ? 4 : 0));
        }
        asm volatile("cp.async.commit_group;");
    };
    if (tile0 < tile1) issue(tile0);
    for (int tile = tile0; tile < tile1; tile++) {
        const int k0 = tile * TB_KEYS;
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();  // staging complete; every warp is done with the previous fp16 tile
        if constexpr (K4) {
            for (int c = threadIdx.x; c < TB_KEYS * 8; c += blockDim.x) {  // (key, group of 32 dims)
                const int key = c >> 3, ch = c & 7;
                n4x32_st(*reinterpret_cast<const uint4*>(Kr4 + key * (HD / 2) + ch * 16), Ks4[key * 8 + ch], Ks + key * TA_SROW + ch * 32);
                n4x32_st(*reinterpret_cast<const uint4*>(Vr4 + key * (HD / 2) + ch * 16), Vs4[key * 8 + ch], Vs + key * TA_SROW + ch * 32);
            }
            if (threadIdx.x < TB_KEYS) { kss[threadIdx.x] = 1.f; vss[threadIdx.x] = 1.f; }
        } else {
        for (int c = threadIdx.x; c < TB_KEYS * (HD / 16); c += blockDim.x) {
            const int key = c / (HD / 16), ch = c % (HD / 16);
            const uint4 kw = *reinterpret_cast<const uint4*>(Kr + key * HD + ch * 16);
            const uint4 vw = *reinterpret_cast<const uint4*>(Vr + key * HD + ch * 16);
            uint32_t kh[8], vh[8];
            kv8x4_h<K8I>(kw.x, kh[0], kh[1]); kv8x4_h<K8I>(kw.y, kh[2], kh[3]); kv8x4_h<K8I>(kw.z, kh[4], kh[5]); kv8x4_h<K8I>(kw.w, kh[6], kh[7]);
            kv8x4_h<K8I>(vw.x, vh[0], vh[1]); kv8x4_h<K8I>(vw.y, vh[2], vh[3]); kv8x4_h<K8I>(vw.z, vh[4], vh[5]); kv8x4_h<K8I>(vw.w, vh[6], vh[7]);
            uint4* kd = reinterpret_cast<uint4*>(Ks + key * TA_SROW + ch * 16);
            uint4* vd = reinterpret_cast<uint4*>(Vs + key * TA_SROW + ch * 16);
            kd[0] = make_uint4(kh[0], kh[1], kh[2], kh[3]);
            kd[1] = make_uint4(kh[4], kh[5], kh[6], kh[7]);
            vd[0] = make_uint4(vh[0], vh[1], vh[2], vh[3]);
            vd[1] = make_uint4(vh[4], vh[5], vh[6], vh[7]);
        }
        if (threadIdx.x < TB_KEYS) { kss[threadIdx.x] = ksr[threadIdx.x] * kKv8Scale<K8I>; vss[threadIdx.x] = vsr[threadIdx.x] * kKv8Scale<K8I>; }
        }
        __syncthreads();  // fp16 tile ready, staging free
        if (tile + 1 < tile1) issue(tile + 1);
        if (wmax <= k0) continue;
        float s[4][4];
#pragma unroll
        for (int j = 0; j < 4; j++) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
        for (int kk = 0; kk < HD / 16; kk++) {
#pragma unroll
            for (int np = 0; np < 2; np++) {
                uint32_t b[4];
                ta_ldsm4(b, Ks + (np * 16 + (lane & 7) + ((lane >> 4) << 3)) * TA_SROW + kk * 16 + ((lane >> 3) & 1) * 8);
                mma16(s[2 * np], qa[kk], b[0], b[1]);
                mma16(s[2 * np + 1], qa[kk], b[2], b[3]);
            }
        }
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const int key = j * 8 + t4 * 2 + e, kg = k0 + key;
                const float sc = kss[key];
                s[j][e] = kg < nr0 ? s[j][e] * sc : -INFINITY;
                s[j][2 + e] = kg < nr1 ? s[j][2 + e] * sc : -INFINITY;
                mx0 = fmaxf(mx0, s[j][e]);
                mx1 = fmaxf(mx1, s[j][2 + e]);
            }
#pragma unroll
        for (int x = 1; x <= 2; x <<= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, x));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, x));
        }
        const float nm0 = fmaxf(m0, mx0), nm1 = fmaxf(m1, mx1);
        const float c0 = nm0 == -INFINITY ? 1.f : __expf(m0 - nm0), c1 = nm1 == -INFINITY ? 1.f : __expf(m1 - nm1);
        float ls0 = 0.f, ls1 = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                s[j][e] = nm0 == -INFINITY ? 0.f : __expf(s[j][e] - nm0);
                s[j][2 + e] = nm1 == -INFINITY ? 0.f : __expf(s[j][2 + e] - nm1);
                ls0 += s[j][e];
                ls1 += s[j][2 + e];
            }
        l0 = l0 * c0 + ls0;
        l1 = l1 * c1 + ls1;
        m0 = nm0;
        m1 = nm1;
#pragma unroll
        for (int j = 0; j < HD / 8; j++) { o[j][0] *= c0; o[j][1] *= c0; o[j][2] *= c1; o[j][3] *= c1; }
#pragma unroll
        for (int j = 0; j < 4; j++) {  // P * V scale of its key (V is widened unscaled)
            const float va = vss[j * 8 + t4 * 2], vb = vss[j * 8 + t4 * 2 + 1];
            s[j][0] *= va; s[j][1] *= vb; s[j][2] *= va; s[j][3] *= vb;
        }
#pragma unroll
        for (int s2 = 0; s2 < 2; s2++) {
            uint32_t a[4];
            a[0] = f2h2(s[2 * s2][0], s[2 * s2][1]);
            a[1] = f2h2(s[2 * s2][2], s[2 * s2][3]);
            a[2] = f2h2(s[2 * s2 + 1][0], s[2 * s2 + 1][1]);
            a[3] = f2h2(s[2 * s2 + 1][2], s[2 * s2 + 1][3]);
#pragma unroll
            for (int dp = 0; dp < HD / 16; dp++) {
                uint32_t b[4];
                ta_ldsm4t(b, Vs + (s2 * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * TA_SROW + dp * 16 + (lane >> 4) * 8);
                mma16(o[2 * dp], a, b[0], b[1]);
                mma16(o[2 * dp + 1], a, b[2], b[3]);
            }
        }
    }
#pragma unroll
    for (int x = 1; x <= 2; x <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, x);
        l1 += __shfl_xor_sync(0xffffffffu, l1, x);
    }
    float* out = dst.o[z];
    if (tb + r0 < m) {
        float* ob = out + ((size_t)(tb + r0) * NQ + h) * (HD + 2);
#pragma unroll
        for (int j = 0; j < HD / 8; j++) *reinterpret_cast<float2*>(ob + j * 8 + t4 * 2) = make_float2(o[j][0], o[j][1]);
        if (t4 == 0) { ob[HD] = m0; ob[HD + 1] = l0; }
    }
    if (tb + r1 < m) {
        float* ob = out + ((size_t)(tb + r1) * NQ + h) * (HD + 2);
#pragma unroll
        for (int j = 0; j < HD / 8; j++) *reinterpret_cast<float2*>(ob + j * 8 + t4 * 2) = make_float2(o[j][2], o[j][3]);
        if (t4 == 0) { ob[HD] = m1; ob[HD + 1] = l1; }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(xq.done, 1u) == gridDim.x * gridDim.y * gridDim.z - 1) {
            *xq.done = 0;
            *xq.seq = s_s;
            __threadfence();
        }
    }
}
// fused partial send of k_attn_merge (2 ranks, decode): the blocks of the peer's heads also store their merged record's
// tagged words into the peer's slot (the words k_xsend_ll would store)
// [qfn4-xllf3] fused partial send of k_attn_merge (the ranks of xll_ranks_ok): xd[g] = owner g's receive buffer
// (nullptr: this card / no send); heads split evenly, nh = QPC per owner
struct PllSend { float* xd[kXchgRanks] = {}; const unsigned* xseq = nullptr; size_t rank_off = 0, slot_floats = 0; unsigned slot_mask = 0; int nh = 0; };
// merge the key splits 1..S-1 into split 0 (dst.o[0]): grid (NQ, m), HD threads
__global__ void k_attn_merge(const __grid_constant__ AttnDst dst, int S, const PllSend ps = PllSend()) { QE_IDLE_PROBE_SITE;
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const size_t off = ((size_t)t * NQ + h) * (HD + 2);
    float M = -INFINITY;
#pragma unroll
    for (int z = 0; z < 8; z++) if (z < S) M = fmaxf(M, dst.o[z][off + HD]);
    float a = 0.f, L = 0.f;
#pragma unroll
    for (int z = 0; z < 8; z++) {
        if (z >= S) break;
        const float mz = dst.o[z][off + HD];
        if (mz == -INFINITY) continue;
        const float c = __expf(mz - M);
        a += c * dst.o[z][off + d];
        L += c * dst.o[z][off + HD + 1];
    }
    __syncthreads();
    dst.o[0][off + d] = a;
    if (d == 0) { dst.o[0][off + HD] = M; dst.o[0][off + HD + 1] = L; }
    const int pow_ = ps.nh > 0 ? min(h / ps.nh, 3) : 0;  // the head's owner (even split)
    if (ps.xseq && ps.xd[pow_]) {  // [q35-xll] (block-uniform)
        __shared__ float rec[HD + 4];
        rec[d] = a;
        if (d == 0) { rec[HD] = M; rec[HD + 1] = L; rec[HD + 2] = 0.f; rec[HD + 3] = 0.f; }
        __syncthreads();
        if (d < kPllHW) {
            const unsigned sq = *ps.xseq + 1;
            uint4* w = reinterpret_cast<uint4*>(ps.xd[pow_] + (size_t)(sq & ps.slot_mask) * ps.slot_floats + ps.rank_off) +
                       ((size_t)t * ps.nh + (h - pow_ * ps.nh)) * kPllHW + d;
            const uint4 v = make_uint4(__float_as_uint(rec[3 * d]), __float_as_uint(rec[3 * d + 1]),
                                       __float_as_uint(3 * d + 2 < HD + 2 ? rec[3 * d + 2] : 0.f), xll_tag(sq));
            asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(w), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
        }
    }
}
// [q35-qtail] one card: k_attn_merge + k_qsa_comb2 in one kernel (grid (NQ, m), HD threads). The merge's sums as
// k_attn_merge (same order); then the combine of the single (own) partial exactly as k_qsa_comb2 does it (c = exp(0)
// applied, the same division, rotation, gate and the exchange counters' bump): bit-identical outputs
__global__ void k_attn_mcomb1(const __grid_constant__ AttnDst dst, int S, int m, const float* __restrict__ proj, int ld,
                              bf16* __restrict__ out, int ldo, const __grid_constant__ Xchg xc, Plan p, int gate_off, bool rot = false) { QE_IDLE_PROBE_SITE;
    __shared__ float xs[HD];
    const int hl = blockIdx.x, t = blockIdx.y, d = threadIdx.x, h = p.q0 + hl;
    const size_t off = ((size_t)t * NQ + h) * (HD + 2);
    float M = -INFINITY;
#pragma unroll
    for (int z = 0; z < 8; z++) if (z < S) M = fmaxf(M, dst.o[z][off + HD]);
    float a = 0.f, L = 0.f;
#pragma unroll
    for (int z = 0; z < 8; z++) {
        if (z >= S) break;
        const float mz = dst.o[z][off + HD];
        if (mz == -INFINITY) continue;
        const float c = __expf(mz - M);
        a += c * dst.o[z][off + d];
        L += c * dst.o[z][off + HD + 1];
    }
    // k_qsa_comb2 over the one partial (a, M, L)
    float a2 = 0.f, L2 = 0.f;
    if (M != -INFINITY) {
        const float c = __expf(M - M);
        a2 += c * a;
        L2 += c * L;
    }
    float v = a2 / L2;
    if (rot) v = kv4_fwht(v, d, xs) * kv4_sign(d);
    const float gate = proj[(size_t)t * ld + gate_off + hl * HD + d];
    out[(size_t)t * ldo + hl * HD + d] = __float2bfloat16(v * sigm(gate));
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(xc.done, 1u) == gridDim.x * gridDim.y - 1) {
            *xc.done = 0;
            *xc.seq = *xc.seq + 1;
            __threadfence();
        }
    }
}
