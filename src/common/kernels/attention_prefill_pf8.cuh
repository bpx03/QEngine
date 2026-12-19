// 27B tensor-core attention: fp8 prefill attention, 8 warps. Lines 570-1228 of attn_prefill.cu before the q27 split.
// Holds: attn_pf8_kernel (Q prep, tile widening, phase A / softmax / phase B, output).
// Piece of attn_prefill.cu, included there inside the anonymous namespace; not a standalone file.
// ---------------------------------------------------------------- fp8 prefill attention, 8 warps
// attn_pf8_kernel (default for fp8 prefill; QE_PATTN_V2=0 -> attn_tc_kernel). Block = 128 query rows of
// one q head (8 warps x 16 rows), one block per SM, 64-key tiles, 96 KB of shared memory:
//   K fp16 [64][256] | V fp16 [64][256] | K fp8 [64][256] | V fp8 [64][256]
// The fp8 -> fp16 widening of a tile is done once for 8 warps and overlapped with the MMAs: while the
// warps compute Q K^T of tile t they widen V(t) (its buffer was released by P V of tile t-1), while they
// compute P V(t) they widen K(t+1) (released by Q K^T(t)). Every thread widens exactly the 16-byte chunks
// it copied itself, so the fp8 stages need only cp.async.wait_group of its own copies; two barriers per
// tile. fp8 -> fp16 in 7 integer ops per 4 bytes (sign | magnitude >> 1 of a byte in the high half of a
// 16-bit lane), which yields dims (0,2),(1,3) of each group of four: Q is staged with the same dim
// permutation (and pre-scaled by the softmax scale) and the output is permuted back. Softmax in fp16
// (the scores are fp16 MMA results already): P = 2^(S - m) as half2 are directly the A fragments of P V,
// and the row sums come from the same fp16 P through an extra MMA against a ones column (numerator and
// denominator see identical P). P V accumulates the whole 64-key tile in fp16, then o = o * alpha + c.
#ifndef QE_PF8_DBG  // 1: fp32 softmax + fp32 row sums (precision comparisons)
#define QE_PF8_DBG 0
#endif
#ifndef QE_PF8_EARLY  // 1: widen a whole tile at the start of its phase and issue the next copy right after
#define QE_PF8_EARLY 0
#endif
#ifndef QE_PF8_ABL  // ablation bits (bench only): 1 no widen, 2 no Q K^T mma, 4 no P V mma, 8 no tile copies
#define QE_PF8_ABL 0
#endif
constexpr int kP8Rows = 128, kP8Keys = 64, kP8Threads = 256;
// uint4 offsets; QK8 (int8 Q K^T): K int8 [64][256] instead of fp16, + per-key score scales [64] float2
template <bool QK8, int BK> constexpr int p8_v16() { return QK8 ? BK * 16 : BK * 32; }
template <bool QK8, int BK> constexpr int p8_k8() { return p8_v16<QK8, BK>() + BK * 32; }
template <bool QK8, int BK> constexpr int p8_v8() { return p8_k8<QK8, BK>() + BK * 16; }
template <bool QK8, int BK> constexpr int p8_sk() { return p8_v8<QK8, BK>() + BK * 16; }
template <bool QK8, int BK> constexpr size_t p8_smem() { return (size_t)(p8_sk<QK8, BK>() + (QK8 ? BK / 2 : 0)) * 16; }
constexpr int kP8K16 = 0;
__device__ __forceinline__ void imma(uint32_t c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// fp16 x -> int8 round(x * inv) in the low byte of each half (x * inv + 1536 rounds to an integer:
// fp16's ulp in [1024, 2048) is 1, and |x * inv| <= 127)
__device__ __forceinline__ uint32_t h2_q8(uint32_t x, uint32_t inv2) {
    const __half2 r = __hfma2(*reinterpret_cast<__half2*>(&x), *reinterpret_cast<__half2*>(&inv2), __float2half2_rn(1536.f));
    return *reinterpret_cast<const uint32_t*>(&r);
}

// four e4m3 bytes b0..b3 -> e = (b0, b2), o = (b1, b3) as fp16 (value * 2^-8, subnormals included)
__device__ __forceinline__ void f8x4_to_f16(uint32_t q, uint32_t& e, uint32_t& o) {
    o = (q & 0x80008000u) | ((q & 0x7F007F00u) >> 1);
    const uint32_t s = q << 8;
    e = (s & 0x80008000u) | ((s & 0x7F007F00u) >> 1);
}
// cp.async with a memory clobber: the widening reads the fp8 stage with plain loads that must not
// sink below the copy of the next tile into the same stage (no barrier in between)
__device__ __forceinline__ void cp_async16m(void* smem, const void* gmem, bool pred) {
    const unsigned sa = __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sa), "l"(gmem), "r"(pred ? 16 : 0) : "memory");
}
__device__ __forceinline__ void ldsm_x4a(uint32_t r[4], unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4ta(uint32_t r[4], unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ uint32_t h2_exp2(uint32_t x) {
    uint32_t y;
    asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x));
    return y;
}
__device__ __forceinline__ uint32_t h2_sub(uint32_t a, uint32_t b) {
    __half2 r = __hsub2(*reinterpret_cast<__half2*>(&a), *reinterpret_cast<__half2*>(&b));
    return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t h2_max(uint32_t a, uint32_t b) {
    __half2 r = __hmax2(*reinterpret_cast<__half2*>(&a), *reinterpret_cast<__half2*>(&b));
    return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ float h2_maxf(uint32_t a) {
    const float2 f = __half22float2(*reinterpret_cast<__half2*>(&a));
    return fmaxf(f.x, f.y);
}

template <bool QK8, int NW>
__global__ void __launch_bounds__(NW * 32, NW == 8 ? 1 : 2) attn_pf8_kernel(
    const bf16* __restrict__ q, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
    AttnShape s, const float* __restrict__ proj, int ld, const int* __restrict__ pos, int m,
    bf16* __restrict__ out, float* __restrict__ work) {
    extern __shared__ __align__(128) uint4 sm[];
    // NW = 8: 128 rows, 64-key tiles, one block per SM; NW = 4: 64 rows, 32-key tiles, two blocks per SM
    constexpr int kP8Rows = NW * 16, kP8Keys = NW * 8, kP8Threads = NW * 32, KS = kP8Threads / 16, NJ = kP8Keys / 8;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int p0 = pos[0];
    // 1-D grid, longest blocks first: q heads in order of decreasing key share (kv-pos-split: whole
    // heads before the position-split ones), then split, then query tile
    const int QT = (m + kP8Rows - 1) / kP8Rows, S = s.pf_splits;
    const int qt = blockIdx.x % QT, sp = (blockIdx.x / QT) % S, hh = blockIdx.x / (QT * S);
    int h = 0;
    {
        int kvo[kMaxLocalKv];
        for (int j = 0; j < s.nkv; j++) kvo[j] = j;
        for (int a = 1; a < s.nkv; a++)  // insertion sort by A / P (descending), stable
            for (int b = a; b > 0; b--) {
                const PosMap& x = s.kv_pm[kvo[b]];
                const PosMap& y = s.kv_pm[kvo[b - 1]];
                if ((long long)x.A * y.P > (long long)y.A * x.P) { const int tt = kvo[b]; kvo[b] = kvo[b - 1]; kvo[b - 1] = tt; }
                else break;
            }
        int rem = hh;
        for (int j = 0; j < s.nkv; j++) {
            const int kj = kvo[j], n = s.kv_qe[kj] - s.kv_qb[kj];
            if (rem < n) { h = s.kv_qb[kj] + rem; break; }
            rem -= n;
        }
    }
    const int q0 = qt * kP8Rows, kv = s.q2kv[h];
    const int G = min(kP8Rows, m - q0);
    const PosMap pm = s.kv_pm[kv];
    const int p0l = pm_rank(pm, p0), splitl = pm_rank(pm, s.split);
    int kbeg = 0, kend = pm_rank(pm, p0 + min(q0 + kP8Rows, m));
    const int split = sp;
    if (S > 1) {
        int chunk = (kend + S - 1) / S;
        chunk = (chunk + kP8Keys - 1) / kP8Keys * kP8Keys;
        kbeg = split * chunk;
        kend = min(kend, kbeg + chunk);
    }
    const bool part = S > 1 || s.kv_x[kv] != 0;
    auto pacc = [&](int row) { return work + (((size_t)split * m + q0 + row) * s.nq + h) * 256; };
    auto pml = [&](int row) {
        return work + (size_t)S * m * s.nq * 256 + (((size_t)split * m + q0 + row) * s.nq + h) * 2;
    };
    if (part && kbeg >= kend) {
        for (int r = tid; r < G; r += kP8Threads) {
            pml(r)[0] = -FLT_MAX;
            pml(r)[1] = 0.f;
        }
        return;
    }
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(sm);
    constexpr int kP8V16 = p8_v16<QK8, kP8Keys>(), kP8K8 = p8_k8<QK8, kP8Keys>(), kP8V8 = p8_v8<QK8, kP8Keys>(), kP8SK = p8_sk<QK8, kP8Keys>();
    __shared__ float s_sq[QK8 ? kP8Rows : 1];  // QK8: per-row Q scale (q_scaled = int8 * sq)
    __shared__ float s_cq[QK8 ? kP8Rows : 1];  // QK8 + K smoothing: q_scaled . mu (exact fp32, added to the scores)
    // QK8 + K smoothing: K is quantized as k - mu (mu = per-channel mean of the call's keys, fp16, from
    // s.kmu sums); score = int8 (q, k - mu) + q . mu, the second term per row in fp32
    const bool smooth = QK8 && s.kmu != nullptr;
    const float* kmu = smooth ? s.kmu + (size_t)kv * D : nullptr;
    const float kmu_inv = smooth ? 1.f / (float)max(1, pm_rank(pm, p0 + m)) : 0.f;

    // ---- Q: permuted dims, fp16, pre-scaled by 1/sqrt(256) * log2(e) * k scale -> registers
    // (QK8: int8 in natural dim order with one scale per block: amax / 127)
    if (QK8) {
        const float sc = 0.0625f * 1.4426950408889634f * s.ks * 256.f;
        for (int i = tid; i < kP8Rows * 16; i += kP8Threads) {  // 16 dims -> one 16-byte chunk; a row = 16 lanes
            const int r = i >> 4, ch = i & 15;
            const int qi = q0 + min(r, G - 1);
            const uint4* src = reinterpret_cast<const uint4*>(q + ((size_t)qi * s.nq + h) * D) + 2 * ch;
            const uint4 v0 = __ldg(src), v1 = __ldg(src + 1);
            const uint32_t w[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
            float am = 0.f;
#pragma unroll
            for (int j = 0; j < 8; j++) {  // words
                const float2 f = __bfloat1622float2(*reinterpret_cast<const bf162*>(&w[j]));
                am = fmaxf(am, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
#pragma unroll
            for (int o2 = 1; o2 < 16; o2 <<= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o2));
            const float qa = am * fabsf(sc);
            const float sq = qa > 0.f ? qa / 127.f : 1.f;
            const float qinv = sc / sq;
            if (ch == 0) s_sq[r] = sq;
            if (smooth) {
                float cq = 0.f;
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const float2 f = __bfloat1622float2(*reinterpret_cast<const bf162*>(&w[j]));
                    const int d = ch * 16 + 2 * j;
                    cq += f.x * __half2float(__float2half_rn(kmu[d] * kmu_inv)) +
                          f.y * __half2float(__float2half_rn(kmu[d + 1] * kmu_inv));
                }
#pragma unroll
                for (int o2 = 1; o2 < 16; o2 <<= 1) cq += __shfl_xor_sync(0xffffffffu, cq, o2);
                if (ch == 0) s_cq[r] = cq * sc;
            }
            uint32_t o4[4];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&w[2 * j]));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&w[2 * j + 1]));
                const int b0 = __float2int_rn(f0.x * qinv), b1 = __float2int_rn(f0.y * qinv);
                const int b2 = __float2int_rn(f1.x * qinv), b3 = __float2int_rn(f1.y * qinv);
                o4[j] = (b0 & 0xFF) | ((b1 & 0xFF) << 8) | ((b2 & 0xFF) << 16) | ((uint32_t)(b3 & 0xFF) << 24);
            }
            sm[r * 16 + (ch ^ (r & 7))] = make_uint4(o4[0], o4[1], o4[2], o4[3]);
        }
    } else {
        const float sc = 0.0625f * 1.4426950408889634f * s.ks * 256.f;
        for (int i = tid; i < kP8Rows * 32; i += kP8Threads) {
            const int r = i >> 5, ch = i & 31;
            const int qi = q0 + min(r, G - 1);
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(q + ((size_t)qi * s.nq + h) * D) + ch);
            const float2 a0 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&v.x));
            const float2 a1 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&v.y));
            const float2 a2 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&v.z));
            const float2 a3 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&v.w));
            sm[sw(r, ch)] = make_uint4(pack_f16(a0.x * sc, a1.x * sc), pack_f16(a0.y * sc, a1.y * sc),
                                       pack_f16(a2.x * sc, a3.x * sc), pack_f16(a2.y * sc, a3.y * sc));
        }
    }
    __syncthreads();
    constexpr int QKK = QK8 ? D / 32 : D / 16;  // Q K^T k-steps
    uint32_t qf[QKK][4];
#pragma unroll
    for (int kk = 0; kk < QKK; kk++) {
        const int r = warp * 16 + (lane & 15), ch = kk * 2 + (lane >> 4);
        ldsm_x4(qf[kk], QK8 ? &sm[r * 16 + (ch ^ (r & 7))] : &sm[sw(r, ch)]);
    }
    __syncthreads();

    // ---- tile copies / widening: thread owns chunk (key cr + 16 u, 16-byte column cc), u = 0..3
    const int cr = tid >> 4, cc = tid & 15;
    const uint8_t* kb = kc + head_rows(s, kv, s.max_t) * D;
    const uint8_t* vb = vc + head_rows(s, kv, s.max_t) * D;
    const uint8_t* kb2 = (const uint8_t*)s.kc2 + head_rows(s, kv, s.split) * D;
    const uint8_t* vb2 = (const uint8_t*)s.vc2 + head_rows(s, kv, s.split) * D;
    const int ntiles = (kend - kbeg + kP8Keys - 1) / kP8Keys;
    auto load = [&](bool isv, int tile) {
        if ((QE_PF8_ABL & 8) && tile > 0) return;
        const int k0 = kbeg + tile * kP8Keys;
        if ((QE_PF8_ABL & 256) && !isv) {  // gate for precomputed K only: K int8 straight into its compute buffer
#pragma unroll
            for (int u = 0; u < 4; u++) {
                const int key = min(k0 + cr + KS * u, kend - 1);
                cp_async16m(sm + (QK8 ? 0 : kP8K16) + tid + kP8Threads * u, kb + (size_t)max(0, key - splitl) * D + cc * 16, true);
            }
            return;
        }
        if (QE_PF8_ABL & 128) {  // gate for precomputed tiles: K 1 B/elem, V 2 B/elem straight into the compute buffers
            const uint8_t* own = isv ? vb : kb;
#pragma unroll
            for (int u = 0; u < 4; u++) {
                const int key = min(k0 + cr + KS * u, kend - 1);
                const uint8_t* src = own + (size_t)max(0, key - splitl) * D + cc * 16;
                if (!isv) {
                    cp_async16m(sm + (QK8 ? 0 : kP8K16) + tid + kP8Threads * u, src, true);
                } else {
                    cp_async16m(sm + kP8V16 + tid + 2 * kP8Threads * u, src, true);
                    cp_async16m(sm + kP8V16 + tid + 2 * kP8Threads * u + kP8Threads, src, true);
                }
            }
            return;
        }
        uint4* dst = sm + (isv ? kP8V8 : kP8K8) + tid;
        const uint8_t* own = isv ? vb : kb;
        const uint8_t* pre = isv ? vb2 : kb2;
        if (k0 + kP8Keys <= kend && (k0 >= splitl || k0 + kP8Keys <= splitl)) {
            const uint8_t* src = (k0 >= splitl ? own + (size_t)(k0 - splitl) * D : pre + (size_t)k0 * D) +
                                 (size_t)cr * D + cc * 16;
#pragma unroll
            for (int u = 0; u < 4; u++) cp_async16m(dst + kP8Threads * u, src + (size_t)u * KS * D, true);
        } else {
#pragma unroll
            for (int u = 0; u < 4; u++) {
                const int key = k0 + cr + KS * u;
                const int kk = min(key, kend - 1);
                const uint8_t* src = (kk < splitl ? pre + (size_t)kk * D : own + (size_t)(kk - splitl) * D) + cc * 16;
                cp_async16m(dst + kP8Threads * u, src, key < kend);
            }
        }
    };
    const int wsw0 = cr * 32 + ((2 * cc) ^ (cr & 7)), wsw1 = cr * 32 + ((2 * cc + 1) ^ (cr & 7));
    const int wsw8 = cr * 16 + (cc ^ (cr & 7));
    // QK8: per-key int8 scales of the K tile in the fp8 stage, all 4 units at once (independent shuffle
    // chains): max |k| from the raw e4m3 bytes (magnitude order = integer order of b & 0x7F; two bytes per
    // half2 as fp16 subnormals, which HMNMX2 orders like integers), inv = 127 / max as half2 per unit
    uint32_t kinv[QK8 ? 4 : 1];
    uint32_t mue[QK8 ? 4 : 1], muo[QK8 ? 4 : 1];  // mu of this thread's 16 dims as (d0, d2), (d1, d3) half2 per word
    if (QK8) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int d = (tid & 15) * 16 + 4 * j;
            auto mu = [&](int dd) { return smooth ? __float2half_rn(kmu[dd] * kmu_inv) : __float2half_rn(0.f); };
            const __half2 a2 = __halves2half2(mu(d), mu(d + 2)), b2 = __halves2half2(mu(d + 1), mu(d + 3));
            mue[j] = *reinterpret_cast<const uint32_t*>(&a2);
            muo[j] = *reinterpret_cast<const uint32_t*>(&b2);
        }
    }
    auto kscales = [&](int tile) {
        if (s.ksc) {  // precomputed by pattn_kscale_kernel: (inv as half2, scale) per local key row
            const uint2* kr = s.ksc + (size_t)kv * s.ksc_ld;
            const int k0 = kbeg + tile * kP8Keys;
#pragma unroll
            for (int u = 0; u < 4; u++) {
                const uint2 v = __ldg(kr + min(k0 + cr + KS * u, kend - 1));
                kinv[u] = v.x;
                if (cc == 0) {
                    const float skq = __uint_as_float(v.y);
                    reinterpret_cast<float2*>(sm + kP8SK)[cr + KS * u] = make_float2(skq, -(12582912.f * skq));
                }
            }
            return;
        }
        int km[4];
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const uint4 a = sm[kP8K8 + tid + kP8Threads * u];
            const uint32_t w[4] = {a.x, a.y, a.z, a.w};
            uint32_t hm = 0u;
#pragma unroll
            for (int j = 0; j < 4; j++) hm = h2_max(hm, h2_max(w[j] & 0x007F007Fu, (w[j] >> 8) & 0x007F007Fu));
            km[u] = max((int)(hm & 0xFFFF), (int)(hm >> 16));
        }
#pragma unroll
        for (int o2 = 1; o2 < 16; o2 <<= 1)
#pragma unroll
            for (int u = 0; u < 4; u++) km[u] = max(km[u], __shfl_xor_sync(0xffffffffu, km[u], o2));
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const float kmax = __half2float(__ushort_as_half((unsigned short)(km[u] << 7)));  // the byte as fp16 * 2^-8
            const __half ih = __float2half_rn(kmax > 0.f ? fminf(127.f / kmax, 65504.f) : 0.f);
            const __half2 ih2 = __halves2half2(ih, ih);
            kinv[u] = *reinterpret_cast<const uint32_t*>(&ih2);
            if (cc == 0) {
                const float fi = __half2float(ih);
                const float skq = fi > 0.f ? 1.f / fi : 0.f;
                reinterpret_cast<float2*>(sm + kP8SK)[cr + KS * u] = make_float2(skq, -(12582912.f * skq));
            }
        }
    };
    auto widen = [&](bool isv, int u) {
        if (QE_PF8_ABL & 1) return;
        if ((QE_PF8_ABL & 256) && !isv) return;
        if (QK8 && !isv) {  // K -> int8 with the per-key scale of kscales()
            const uint4 a = sm[kP8K8 + tid + kP8Threads * u];
            uint32_t e[4], o[4];
            f8x4_to_f16(a.x, e[0], o[0]);
            f8x4_to_f16(a.y, e[1], o[1]);
            f8x4_to_f16(a.z, e[2], o[2]);
            f8x4_to_f16(a.w, e[3], o[3]);
            uint32_t w[4];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                if (smooth) { e[j] = h2_sub(e[j], mue[j]); o[j] = h2_sub(o[j], muo[j]); }
                w[j] = __byte_perm(h2_q8(e[j], kinv[u]), h2_q8(o[j], kinv[u]), 0x6240);
            }
            sm[wsw8 + kP8Threads * u] = make_uint4(w[0], w[1], w[2], w[3]);
            return;
        }
        const uint4 a = sm[(isv ? kP8V8 : kP8K8) + tid + kP8Threads * u];
        uint4* d = sm + (isv ? kP8V16 : kP8K16) + 32 * KS * u;
        uint32_t e0, o0, e1, o1, e2, o2, e3, o3;
        f8x4_to_f16(a.x, e0, o0);
        f8x4_to_f16(a.y, e1, o1);
        f8x4_to_f16(a.z, e2, o2);
        f8x4_to_f16(a.w, e3, o3);
        d[wsw0] = make_uint4(e0, o0, e1, o1);
        d[wsw1] = make_uint4(e2, o2, e3, o3);
    };
    // ldmatrix addresses (bytes): Q K^T B fragments of key pair-tile jp, k-step kk at
    // kq[kk & 3] + jp * 8192 + (kk >> 2) * 128; P V fragments of dim pair-tile jp, key step ks at
    // vq[jp & 3] + ks * 8192 + (jp >> 2) * 128
    const int mi = lane >> 3, L7 = lane & 7;
    unsigned kq[4], vq[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        kq[i] = QK8 ? sbase + 16u * (((mi >> 1) * 8 + L7) * 16 + ((2 * i + (mi & 1)) ^ L7))
                    : sbase + 16u * (kP8K16 + ((mi >> 1) * 8 + L7) * 32 + ((2 * i + (mi & 1)) ^ L7));
        vq[i] = sbase + 16u * (kP8V16 + ((mi & 1) * 8 + L7) * 32 + ((2 * i + (mi >> 1)) ^ L7));
    }

    load(false, 0);
    load(true, 0);
    cp_commit();
    cp_wait<0>();
    if (QK8) kscales(0);
#pragma unroll
    for (int u = 0; u < 4; u++) widen(false, u);
    if (ntiles > 1) load(false, 1);  // the K stage is free once K(0) is widened (own chunks)
    cp_commit();
    __syncthreads();

    float o[32][4];
#pragma unroll
    for (int j = 0; j < 32; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float mx[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    const int r0 = warp * 16 + g;
    const int qpos0 = p0 + q0 + min(r0, G - 1), qpos1 = p0 + q0 + min(r0 + 8, G - 1);
    const int rl0 = pm_rank(pm, p0 + q0);  // keys below are visible to every row of the block
    const float sq0 = QK8 ? s_sq[r0] : 1.f, sq1 = QK8 ? s_sq[r0 + 8] : 1.f;
    const float cq0 = smooth ? s_cq[r0] : 0.f, cq1 = smooth ? s_cq[r0 + 8] : 0.f;
    const float vscale = s.vs * 256.f;
    constexpr uint32_t kOnes = 0x3C003C00u;

    for (int tile = 0; tile < ntiles; tile++) {
        const int k0 = kbeg + tile * kP8Keys;
        // ---- phase A: S = Q K^T (fp16 accumulate) + widen V(tile), copy V(tile + 1)
        cp_wait<1>();
        uint32_t sc[NJ][2];
        float sf[QK8 ? NJ : 1][4];  // QK8: fp32 scores
        if (QK8) {
            uint32_t si[NJ][4];  // int32 accumulators, initialized to the bits of 1.5 * 2^23 (int -> float for free)
#pragma unroll
            for (int j = 0; j < NJ; j++) si[j][0] = si[j][1] = si[j][2] = si[j][3] = 0x4B400000u;
#pragma unroll
            for (int kk = 0; kk < D / 32; kk++) {
                if ((kk & 1) == 0) widen(true, kk >> 1);
#pragma unroll
                for (int jp = 0; jp < kP8Keys / 16; jp++) {
                    uint32_t b[4];
                    ldsm_x4a(b, kq[kk & 3] + jp * 4096 + (kk >> 2) * 128);
                    imma(si[jp * 2], qf[kk], b[0], b[1]);
                    imma(si[jp * 2 + 1], qf[kk], b[2], b[3]);
                }
            }
            const float4* skp = reinterpret_cast<const float4*>(sm + kP8SK);
#pragma unroll
            for (int j = 0; j < NJ; j++) {
                const float4 k4 = skp[j * 4 + t];  // keys 8j + 2t, 8j + 2t + 1: (scale, -1.5 * 2^23 * scale)
                sf[j][0] = fmaf(__uint_as_float(si[j][0]), k4.x, k4.y);
                sf[j][1] = fmaf(__uint_as_float(si[j][1]), k4.z, k4.w);
                sf[j][2] = fmaf(__uint_as_float(si[j][2]), k4.x, k4.y);
                sf[j][3] = fmaf(__uint_as_float(si[j][3]), k4.z, k4.w);
            }
        } else {
#pragma unroll
        for (int j = 0; j < NJ; j++) sc[j][0] = sc[j][1] = 0u;
#pragma unroll
        for (int kk = 0; kk < D / 16; kk++) {
            if (!QE_PF8_EARLY && (kk & 3) == 0) widen(true, kk >> 2);
            if (QE_PF8_EARLY && kk == 0) {
#pragma unroll
                for (int u = 0; u < 4; u++) widen(true, u);
                if (tile + 1 < ntiles) load(true, tile + 1);
            }
#pragma unroll
            for (int jp = 0; jp < kP8Keys / 16; jp++) {
                uint32_t b[4];
                ldsm_x4a(b, kq[kk & 3] + jp * 8192 + (kk >> 2) * 128);
                if (QE_PF8_ABL & 2) { sc[jp * 2][0] ^= b[0] ^ qf[kk][0]; sc[jp * 2 + 1][1] ^= b[3] ^ qf[kk][1]; continue; }
                mma_hacc(sc[jp * 2], qf[kk], b[0], b[1]);
                mma_hacc(sc[jp * 2 + 1], qf[kk], b[2], b[3]);
            }
        }
        }
        if (!QE_PF8_EARLY && tile + 1 < ntiles) load(true, tile + 1);
        cp_commit();
        float alpha[2];
        float rsum[2] = {0.f, 0.f};
        if (QK8 && (QE_PF8_ABL & 64)) {  // ablation: no softmax
            alpha[0] = alpha[1] = 1.f;
#pragma unroll
            for (int j = 0; j < NJ; j++) { sc[j][0] = pack_f16(sf[j][0], sf[j][1]); sc[j][1] = pack_f16(sf[j][2], sf[j][3]); }
        } else if (QK8) {  // fp32 softmax of the exact int8 scores; P -> fp16 A fragments in sc
            if (k0 + kP8Keys > min(kend, rl0)) {
#pragma unroll
                for (int j = 0; j < NJ; j++)
#pragma unroll
                    for (int e = 0; e < 4; e++) {
                        const int key = k0 + j * 8 + 2 * t + (e & 1);
                        if (key >= kend || pm_unrank(pm, key) > ((e < 2) ? qpos0 : qpos1)) sf[j][e] = -INFINITY;
                    }
            }
#pragma unroll
            for (int r = 0; r < 2; r++) {
                float tmax = -INFINITY;  // of the scores without the row's Q scale (> 0)
#pragma unroll
                for (int j = 0; j < NJ; j++) tmax = fmaxf(tmax, fmaxf(sf[j][2 * r], sf[j][2 * r + 1]));
                tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
                tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
                const float qs = r ? sq1 : sq0, cq = r ? cq1 : cq0;
                const float nm = fmaxf(mx[r], fmaf(tmax, qs, cq));
                alpha[r] = mx[r] == -INFINITY ? 0.f : exp2f(mx[r] - nm);
                mx[r] = nm;
                const float mm = nm == -INFINITY ? 0.f : nm;
#pragma unroll
                for (int j = 0; j < NJ; j++)
                    sc[j][r] = pack_f16(exp2f(fmaf(sf[j][2 * r], qs, cq - mm)), exp2f(fmaf(sf[j][2 * r + 1], qs, cq - mm)));
            }
        } else {
        // ---- softmax (fp16): mask only the tiles reaching the block's own queries / the range end
        if (k0 + kP8Keys > min(kend, rl0)) {
#pragma unroll
            for (int j = 0; j < NJ; j++)
#pragma unroll
                for (int r = 0; r < 2; r++) {
                    const int qp = r ? qpos1 : qpos0;
                    const int key = k0 + j * 8 + 2 * t;
                    const bool m0 = key >= kend || pm_unrank(pm, key) > qp;
                    const bool m1 = key + 1 >= kend || pm_unrank(pm, key + 1) > qp;
                    sc[j][r] = (m0 ? 0xFC00u : (sc[j][r] & 0xFFFFu)) | (m1 ? 0xFC000000u : (sc[j][r] & 0xFFFF0000u));
                }
        }
        uint32_t mh2[2];
        if (QE_PF8_ABL & 16) { alpha[0] = alpha[1] = 1.f; mx[0] = mx[1] = 0.f; } else
#pragma unroll
        for (int r = 0; r < 2; r++) {
            uint32_t hm = sc[0][r];
#pragma unroll
            for (int j = 1; j < NJ; j++) hm = h2_max(hm, sc[j][r]);
            float tmax = h2_maxf(hm);
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
            const float nm = fmaxf(mx[r], tmax);
            alpha[r] = mx[r] == -INFINITY ? 0.f : exp2f(mx[r] - nm);
            mx[r] = nm;
            const __half mh = __float2half_rn(nm == -INFINITY ? 0.f : nm);  // exact: an fp16 score
            const __half2 m2 = __halves2half2(mh, mh);
            mh2[r] = *reinterpret_cast<const uint32_t*>(&m2);
        }
        if (QE_PF8_DBG & 1) {
#pragma unroll
            for (int j = 0; j < NJ; j++)
#pragma unroll
                for (int r = 0; r < 2; r++) {
                    const float2 f = __half22float2(*reinterpret_cast<__half2*>(&sc[j][r]));
                    const float mm = mx[r] == -INFINITY ? 0.f : mx[r];
                    const float pa = exp2f(f.x - mm), pb = exp2f(f.y - mm);
                    rsum[r] += pa + pb;
                    sc[j][r] = pack_f16(pa, pb);
                }
#pragma unroll
            for (int r = 0; r < 2; r++) {
                rsum[r] += __shfl_xor_sync(0xffffffffu, rsum[r], 1);
                rsum[r] += __shfl_xor_sync(0xffffffffu, rsum[r], 2);
            }
        } else if (!(QE_PF8_ABL & 16)) {
#pragma unroll
        for (int j = 0; j < NJ; j++) {
            sc[j][0] = h2_exp2(h2_sub(sc[j][0], mh2[0]));
            sc[j][1] = h2_exp2(h2_sub(sc[j][1], mh2[1]));
        }
        }
        }  // !QK8
        __syncthreads();  // V(tile) widened by all; Q K^T(tile) done everywhere -> K buffer free

        // ---- phase B: O = O * alpha + P V (fp16 accumulate over the tile) + widen K(tile + 1)
        cp_wait<1>();
        {
            uint32_t cl[2] = {0u, 0u};
#pragma unroll
            for (int ks = 0; ks < kP8Keys / 16; ks++) {
                const uint32_t a[4] = {sc[2 * ks][0], sc[2 * ks][1], sc[2 * ks + 1][0], sc[2 * ks + 1][1]};
                mma_hacc(cl, a, kOnes, kOnes);
            }
            if ((QE_PF8_DBG & 1) && !QK8) {
                l[0] = l[0] * alpha[0] + rsum[0];
                l[1] = l[1] * alpha[1] + rsum[1];
            } else {
            l[0] = l[0] * alpha[0] + __low2float(*reinterpret_cast<__half2*>(&cl[0]));
            l[1] = l[1] * alpha[1] + __low2float(*reinterpret_cast<__half2*>(&cl[1]));
            }
        }
        const bool wk = tile + 1 < ntiles;
        if (QK8 && wk && !(QE_PF8_ABL & 1)) kscales(tile + 1);
#pragma unroll
        for (int jp = 0; jp < 16; jp++) {
            if (!QE_PF8_EARLY && (jp & 3) == 0 && wk) widen(false, jp >> 2);
            if (QE_PF8_EARLY && jp == 0) {
                if (wk) {
#pragma unroll
                    for (int u = 0; u < 4; u++) widen(false, u);
                }
                if (tile + 2 < ntiles) load(false, tile + 2);
            }
            uint32_t c0[2] = {0u, 0u}, c1[2] = {0u, 0u};
#ifndef QE_PF8_PV32  // 1 (default): P V accumulated in fp16 over 32 keys (two halves added in fp32); 0: over the whole 64-key tile (2-4 % faster, ~15-25 % higher KL vs fp32 attention)
#define QE_PF8_PV32 1
#endif
            uint32_t d0[2] = {0u, 0u}, d1[2] = {0u, 0u};
#pragma unroll
            for (int ks = 0; ks < kP8Keys / 16; ks++) {
                const uint32_t a[4] = {sc[2 * ks][0], sc[2 * ks][1], sc[2 * ks + 1][0], sc[2 * ks + 1][1]};
                uint32_t b[4];
                ldsm_x4ta(b, vq[jp & 3] + ks * 8192 + (jp >> 2) * 128);
                if (QE_PF8_ABL & 4) { c0[0] ^= b[0] ^ a[0]; c1[1] ^= b[3] ^ a[1]; continue; }
                if (QE_PF8_PV32 && ks >= 2) {
                    mma_hacc(d0, a, b[0], b[1]);
                    mma_hacc(d1, a, b[2], b[3]);
                } else {
                    mma_hacc(c0, a, b[0], b[1]);
                    mma_hacc(c1, a, b[2], b[3]);
                }
            }
            if (QE_PF8_PV32) {  // c += d in fp32, written back as the fp32 sums below
                const float2 a0 = __half22float2(*reinterpret_cast<__half2*>(&c0[0])), b0 = __half22float2(*reinterpret_cast<__half2*>(&d0[0]));
                const float2 a1 = __half22float2(*reinterpret_cast<__half2*>(&c0[1])), b1 = __half22float2(*reinterpret_cast<__half2*>(&d0[1]));
                const float2 a2 = __half22float2(*reinterpret_cast<__half2*>(&c1[0])), b2 = __half22float2(*reinterpret_cast<__half2*>(&d1[0]));
                const float2 a3 = __half22float2(*reinterpret_cast<__half2*>(&c1[1])), b3 = __half22float2(*reinterpret_cast<__half2*>(&d1[1]));
                float* pa = o[jp * 2];
                float* pb = o[jp * 2 + 1];
                pa[0] = pa[0] * alpha[0] + (a0.x + b0.x); pa[1] = pa[1] * alpha[0] + (a0.y + b0.y);
                pa[2] = pa[2] * alpha[1] + (a1.x + b1.x); pa[3] = pa[3] * alpha[1] + (a1.y + b1.y);
                pb[0] = pb[0] * alpha[0] + (a2.x + b2.x); pb[1] = pb[1] * alpha[0] + (a2.y + b2.y);
                pb[2] = pb[2] * alpha[1] + (a3.x + b3.x); pb[3] = pb[3] * alpha[1] + (a3.y + b3.y);
                continue;
            }
            if (QE_PF8_ABL & 32) {
                o[jp * 2][0] += __int_as_float(c0[0]); o[jp * 2][2] += __int_as_float(c0[1]);
                o[jp * 2 + 1][0] += __int_as_float(c1[0]); o[jp * 2 + 1][2] += __int_as_float(c1[1]);
                continue;
            }
            const float2 x0 = __half22float2(*reinterpret_cast<__half2*>(&c0[0]));
            const float2 x1 = __half22float2(*reinterpret_cast<__half2*>(&c0[1]));
            const float2 y0 = __half22float2(*reinterpret_cast<__half2*>(&c1[0]));
            const float2 y1 = __half22float2(*reinterpret_cast<__half2*>(&c1[1]));
            float* pa = o[jp * 2];
            float* pb = o[jp * 2 + 1];
            pa[0] = pa[0] * alpha[0] + x0.x; pa[1] = pa[1] * alpha[0] + x0.y;
            pa[2] = pa[2] * alpha[1] + x1.x; pa[3] = pa[3] * alpha[1] + x1.y;
            pb[0] = pb[0] * alpha[0] + y0.x; pb[1] = pb[1] * alpha[0] + y0.y;
            pb[2] = pb[2] * alpha[1] + y1.x; pb[3] = pb[3] * alpha[1] + y1.y;
        }
        if (!QE_PF8_EARLY && tile + 2 < ntiles) load(false, tile + 2);
        cp_commit();
        __syncthreads();  // K(tile + 1) widened by all; P V(tile) done everywhere -> V buffer free
    }
    cp_wait<0>();

    // ---- output: positions 8j + 2t + {0,1} hold dims (t even) 8j + 2t + {0, 2} / (t odd) 8j + 2t - 1 + {0, 2};
    // a lane-pair exchange restores consecutive pairs: even lane -> dims base + {0,1}, odd -> base + {2,3}
    const bool odd = t & 1;
    const int dbase = 4 * (t >> 1) + (odd ? 2 : 0);
#pragma unroll
    for (int r = 0; r < 2; r++) {
        const int row = r0 + 8 * r;
        float v[32][2];
#pragma unroll
        for (int j = 0; j < 32; j++) {
            const float x0 = o[j][2 * r], x1 = o[j][2 * r + 1];
            const float rcv = __shfl_xor_sync(0xffffffffu, odd ? x0 : x1, 1);
            v[j][0] = odd ? rcv : x0;
            v[j][1] = odd ? x1 : rcv;
        }
        if (row >= G) continue;
        if (part) {
#pragma unroll
            for (int j = 0; j < 32; j++)
                *reinterpret_cast<float2*>(pacc(row) + j * 8 + dbase) = make_float2(v[j][0] * vscale, v[j][1] * vscale);
            if (t == 0) {
                pml(row)[0] = mx[r] == -INFINITY ? -FLT_MAX : mx[r] * 0.6931471805599453f;
                pml(row)[1] = l[r];
            }
        } else {
            const int qi = q0 + row;
            const int no = s.no ? s.no : s.nq;
            if (h < s.ob || h >= s.ob + no) continue;
            const float inv = vscale / l[r];
            const float* gate = proj + (size_t)qi * ld + h * 512 + 256;
            bf16* op = out + ((size_t)qi * no + (h - s.ob)) * D;
#pragma unroll
            for (int j = 0; j < 32; j++) {
                const int d = j * 8 + dbase;
                const float g0 = 1.f / (1.f + __expf(-gate[d]));
                const float g1 = 1.f / (1.f + __expf(-gate[d + 1]));
                *reinterpret_cast<bf162*>(op + d) = __floats2bfloat162_rn(v[j][0] * inv * g0, v[j][1] * inv * g1);
            }
        }
    }
}

