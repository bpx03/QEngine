// 27B tensor-core attention: shared tile code and the tc kernel. Lines 24-569 of attn_prefill.cu before the q27 split.
// Holds: the anonymous namespace opens here; row / key ranges, kv tile pipeline, attn_tc_kernel (prefill + decode).
// Piece of attn_prefill.cu, included there first, at file scope; not a standalone file.
namespace {

#ifndef QE_PBKV
#define QE_PBKV 32
#endif
#ifndef QE_PABL  // ablation bits (bench only): 1 no widen, 2 no tile loads, 4 no exp, 8 no QK mma, 16 no PV mma
#define QE_PABL 0
#endif
constexpr int D = 256;
constexpr int ROWCH = D / 8;   // 16-byte chunks per bf16 row
constexpr int ROWCH8 = D / 16; // 16-byte chunks per fp8 row

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool pred) {
    const unsigned s = __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(s), "l"(gmem),
                 "r"(pred ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N)); }

__device__ __forceinline__ void ldsm_x4(uint32_t r[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned)__cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t r[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned)__cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void mma(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_f16(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_hacc(uint32_t c[2], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, "
        "{%0,%1};"
        : "+r"(c[0]), "+r"(c[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
template <bool H>
__device__ __forceinline__ void mma_t(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    if (H) mma_f16(c, a, b0, b1);
    else mma(c, a, b0, b1);
}
__device__ __forceinline__ uint32_t pack_bf16(float a, float b) {
    bf162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t pack_f16(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}
template <bool H>
__device__ __forceinline__ uint32_t pack_t(float a, float b) {
    return H ? pack_f16(a, b) : pack_bf16(a, b);
}

// 512-byte bf16 rows: swizzle the low 3 bits of the 16-byte chunk index with the row
__device__ __forceinline__ int sw(int row, int ch) { return row * ROWCH + (ch ^ (row & 7)); }

// Two e4m3 bytes (in the low byte of each 16-bit lane of t) -> two fp16 equal to x * 2^-8:
// fp16's exponent bias is 8 larger, so placing the bits is enough, subnormals included.
// The 2^8 is folded into the k / v scales.
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t t) {
    return ((t & 0x007F007Fu) << 7) | ((t & 0x00800080u) << 8);
}
// 4-bit cache: nibbles n in bits 0-3 and 16-19 -> half2 (n - 8 + kKv4Off), exact
__device__ __forceinline__ uint32_t kv4_vpair(uint32_t x) {
    x = (x & 0x000F000Fu) | 0x64006400u;
    __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&x), __float2half2_rn(1032.f));
    if (kKv4Off != 0.f) h = __hadd2(h, __float2half2_rn(kKv4Off));
    return *reinterpret_cast<uint32_t*>(&h);
}
// K fragment of a 4-dim unit: x = w | w << 8 of its 2 bytes -> b0 = dims (0, 1), b1 = dims (2, 3), times the scale
__device__ __forceinline__ void kv4_frag(uint32_t x, __half2 sc, uint32_t& b0, uint32_t& b1) {
    const uint32_t a = kv4_vpair(x), b = kv4_vpair(x >> 4);
    __half2 ha = __hmul2(*reinterpret_cast<const __half2*>(&a), sc), hb = __hmul2(*reinterpret_cast<const __half2*>(&b), sc);
    b0 = *reinterpret_cast<uint32_t*>(&ha);
    b1 = *reinterpret_cast<uint32_t*>(&hb);
}
__device__ __forceinline__ uint32_t hmul2u(uint32_t a, __half2 b) {
    __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&a), b);
    return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint4 widen8(uint32_t w0, uint32_t w1) {  // 8 fp8 -> 8 fp16
    return make_uint4(e4m3x2_to_f16x2(__byte_perm(w0, 0, 0x4140)),
                      e4m3x2_to_f16x2(__byte_perm(w0, 0, 0x4342)),
                      e4m3x2_to_f16x2(__byte_perm(w1, 0, 0x4140)),
                      e4m3x2_to_f16x2(__byte_perm(w1, 0, 0x4342)));
}

// Prefill keeps Q in registers (QR): its shared-memory staging area is reused for the K/V tiles,
// so with 16-key tiles a block needs 32 KB and two blocks share an SM.
// BKV keys per tile: 16 for prefill and fp8 decode (two blocks per SM), else 32.
// fp8 prefill: 32-key tiles with a single fp8 staging buffer (the next tile's copy starts once
// the current one is widened), 48 KB per block -> still two blocks per SM.
template <bool F8, bool DEC>
constexpr int bkv_for() { return (F8 && !DEC) ? QE_PBKV : (F8 || !DEC) ? 16 : 32; }
template <bool F8, int BKV>
constexpr bool single_stage() { return F8 && BKV >= 32; }

template <int NW, bool F8, int BKV>
constexpr size_t kv_bytes() {  // 16-bit K/V (two stages; fp8: one widened tile + two fp8 stages)
    return F8 ? 2 * BKV * D * 2 + (single_stage<F8, BKV>() ? 1 : 2) * 2 * BKV * D : 2 * 2 * BKV * D * 2;
}
template <int NW, bool F8, int BKV, bool QR = false>
constexpr size_t smem_bytes() {
    const size_t q = (size_t)NW * 16 * D * 2;
    return QR ? (q > kv_bytes<NW, F8, BKV>() ? q : kv_bytes<NW, F8, BKV>())
              : q + kv_bytes<NW, F8, BKV>();
}

// DECODE = false: prefill. NW compute warps of 16 rows each; blocks have at least 4 warps so
// tile loads and fp8 widening are spread over enough threads. With fp8 the math runs in fp16
// (tiles widen to fp16 cheaply; Q is converted once).
template <int NW>
constexpr int threads_for() { return (NW < 4 ? 4 : NW) * 32; }

template <int NW, bool F8, bool DECODE, int BKV = bkv_for<F8, DECODE>(), bool QR = !DECODE>
__global__ void __launch_bounds__(threads_for<NW>(), QR ? 2 : 1) attn_tc_kernel(
    const bf16* __restrict__ q, const void* __restrict__ kc_, const void* __restrict__ vc_,
    AttnShape s, const float* __restrict__ proj, int ld, const int* __restrict__ pos, int m,
    bf16* __restrict__ out, float* __restrict__ work) {
    extern __shared__ __align__(128) uint4 sm[];
    constexpr int ROWS = NW * 16, NT = threads_for<NW>();
    constexpr bool H = F8;  // fp16 math
    uint4* qs = sm;                    // [ROWS][D] bf16 (QR: only until Q is in registers)
    uint4* kb16 = QR ? sm : qs + ROWS * ROWCH;   // 16-bit K tile(s)
    uint4* vb16 = kb16 + (F8 ? 1 : 2) * BKV * ROWCH;
    uint4* k8 = vb16 + (F8 ? 1 : 2) * BKV * ROWCH;  // fp8 staging [2][BKV][D]
    constexpr bool ONE = single_stage<F8, BKV>();
    uint4* v8 = k8 + (ONE ? 1 : 2) * BKV * ROWCH8;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int p0 = pos[0];

    // ---- rows, key range (local key space of this GPU's share of the kv head: kv-pos-split) ----
    int kv, h = 0, q0 = 0, split = 0, G, kbeg, kend;
    if (DECODE) {
        kv = blockIdx.x;
        split = blockIdx.y;
        G = (s.kv_qe[kv] - s.kv_qb[kv]) * m;
    } else {
        h = blockIdx.y;
        q0 = blockIdx.x * ROWS;
        kv = s.q2kv[h];
        G = min(ROWS, m - q0);
    }
    const PosMap pm = s.kv_pm[kv];
    const int p0l = pm_rank(pm, p0), splitl = pm_rank(pm, s.split);
    if (DECODE) {
        // split boundaries depend only on the position (not on m), so a token's attention is
        // computed identically however many draft tokens are verified with it
        const int L = pm_rank(pm, p0 + m);
        int chunk = (p0l + kMaxGemvTokens + kAttnSplits - 1) / kAttnSplits;
        chunk = (chunk + BKV - 1) / BKV * BKV;
        kbeg = split * chunk;
        kend = min(L, kbeg + chunk);
    } else {
        kbeg = 0;
        kend = pm_rank(pm, p0 + min(q0 + ROWS, m));
        if (gridDim.z > 1) {  // split-K over the key range (few query tiles): partial outputs
            split = blockIdx.z;
            int chunk = (kend + gridDim.z - 1) / gridDim.z;
            chunk = (chunk + BKV - 1) / BKV * BKV;
            kbeg = split * chunk;
            kend = min(kend, kbeg + chunk);
        }
    }
    // partial outputs: split-K, or a head whose keys are split with a peer (exchange + combine)
    const bool part = !DECODE && (gridDim.z > 1 || s.kv_x[kv] != 0);
    // prefill partials: work = [split][m][nq][256] then ml [split][m][nq][2]
    auto pacc = [&](int row) {
        return work + (((size_t)split * m + q0 + row) * s.nq + h) * 256;
    };
    auto pml = [&](int row) {
        return work + (size_t)gridDim.z * m * s.nq * 256 + (((size_t)split * m + q0 + row) * s.nq + h) * 2;
    };
    if (part && kbeg >= kend) {
        for (int r = tid; r < G; r += NT) {
            pml(r)[0] = -FLT_MAX;
            pml(r)[1] = 0.f;
        }
        return;
    }
    float* wacc = nullptr;
    float* wml = nullptr;
    if (DECODE) {
        wacc = work + ((size_t)(kv * kAttnSplits + split) * kMaxGroup) * 256;
        wml = work + (size_t)s.nkv * kAttnSplits * kMaxGroup * 256 +
              ((size_t)(kv * kAttnSplits + split) * kMaxGroup) * 2;
        if (kbeg >= kend) {
            for (int r = tid; r < G; r += NT) {
                wml[r * 2] = -FLT_MAX;
                wml[r * 2 + 1] = 0.f;
            }
            return;
        }
    }
    // row r -> (q row in qbuf, query position)
    auto row_q = [&](int r, int& qrow, int& qpos) {
        if (DECODE) {
            const int rr = min(r, G - 1);
            const int hl = rr / m, mi = rr % m;
            qrow = mi * s.nq + s.kv_qb[kv] + hl;
            qpos = p0 + mi;
        } else {
            const int qi = q0 + min(r, G - 1);
            qrow = qi * s.nq + h;
            qpos = p0 + qi;
        }
    };
    for (int i = tid; i < ROWS * ROWCH; i += NT) {
        const int r = i / ROWCH, ch = i % ROWCH;
        int qrow, qp;
        row_q(r, qrow, qp);
        cp_async16(&qs[sw(r, ch)], q + (size_t)qrow * D + ch * 8, r < G);
    }

    // ---- kv tile pipeline ----
    const size_t esz = F8 ? 1 : 2;
    // keys [0, split) in the shared prefix region, the rest in the own region at key - split
    // (local rows of this GPU's share of the head)
    const char* kb = (const char*)kc_ + head_rows(s, kv, s.max_t) * D * esz;
    const char* vb = (const char*)vc_ + head_rows(s, kv, s.max_t) * D * esz;
    const char* kb2 = (const char*)s.kc2 + head_rows(s, kv, s.split) * D * esz;
    const char* vb2 = (const char*)s.vc2 + head_rows(s, kv, s.split) * D * esz;
    const int ntiles = (kend - kbeg + BKV - 1) / BKV;
    auto load_tile = [&](int buf, int tile) {
        const int k0 = kbeg + tile * BKV;
        constexpr int CH = F8 ? ROWCH8 : ROWCH;
        for (int i = tid; i < BKV * CH; i += NT) {
            const int r = i / CH, ch = i % CH;
            const int key = k0 + r;
            const bool ok = key < kend;
            const int kk = min(key, kend - 1);
            const bool pre = kk < splitl;
            const size_t off = ((size_t)(pre ? kk : kk - splitl) * D) * esz + ch * 16;
            const char* kp = (pre ? kb2 : kb) + off;
            const char* vp = (pre ? vb2 : vb) + off;
            if (F8) {
                cp_async16(&k8[buf * BKV * ROWCH8 + i], kp, ok);
                cp_async16(&v8[buf * BKV * ROWCH8 + i], vp, ok);
            } else {
                cp_async16(&kb16[buf * BKV * ROWCH + sw(r, ch)], kp, ok);
                cp_async16(&vb16[buf * BKV * ROWCH + sw(r, ch)], vp, ok);
            }
        }
    };
    // QR: Q -> registers once (fp16 for the fp8 path), then the area is free for K/V tiles
    uint32_t qf[QR ? D / 16 : 1][4];
    if (QR) {
        cp_commit();
        cp_wait<0>();
        __syncthreads();
        if (warp < NW) {
#pragma unroll
            for (int kk = 0; kk < D / 16; kk++) {
                ldsm_x4(qf[kk], &qs[sw(warp * 16 + (lane & 15), kk * 2 + (lane >> 4))]);
                if (F8)
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const float2 f = __bfloat1622float2(*reinterpret_cast<bf162*>(&qf[kk][j]));
                        qf[kk][j] = pack_f16(f.x, f.y);
                    }
            }
        }
        __syncthreads();
    }
    load_tile(0, 0);
    cp_commit();

    float o[32][4];
#pragma unroll
    for (int j = 0; j < 32; j++)
#pragma unroll
        for (int e = 0; e < 4; e++) o[j][e] = 0.f;
    float mx[2] = {-FLT_MAX, -FLT_MAX}, l[2] = {0.f, 0.f};
    const int r0 = warp * 16 + g, r1 = r0 + 8;
    int qpos0, qpos1, tmp;
    row_q(r0, tmp, qpos0);
    row_q(r1, tmp, qpos1);
    const float kscale = F8 ? s.ks * 256.f : 1.f, vscale = F8 ? s.vs * 256.f : 1.f;
    const float scale = 0.0625f * 1.4426950408889634f * kscale;  // 1/sqrt(256) * log2(e) * ks

    for (int tile = 0; tile < ntiles; tile++) {
        if (ONE) {
            cp_wait<0>();
        } else {
            if (tile + 1 < ntiles) load_tile((tile + 1) & 1, tile + 1);
            cp_commit();
            cp_wait<1>();
        }
        __syncthreads();
        if (F8 && !QR && tile == 0) {  // Q bf16 -> fp16 in place, once
            for (int i = tid; i < ROWS * ROWCH; i += NT) {
                uint4 v = qs[i];
                uint32_t* w = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const float2 f = __bfloat1622float2(*reinterpret_cast<bf162*>(&w[j]));
                    w[j] = pack_f16(f.x, f.y);
                }
                qs[i] = v;
            }
        }
        const uint4* kt;
        const uint4* vt;
        if (F8) {  // widen this tile's fp8 stage into the bf16 tile
            const uint4* ks8 = k8 + (ONE ? 0 : (tile & 1)) * BKV * ROWCH8;
            const uint4* vs8 = v8 + (ONE ? 0 : (tile & 1)) * BKV * ROWCH8;
            for (int i = tid; i < BKV * ROWCH8 && !(!DECODE && (QE_PABL & 1)); i += NT) {
                const int r = i / ROWCH8, c = i % ROWCH8;
                const uint4 a = ks8[i], b = vs8[i];
                kb16[sw(r, 2 * c)] = widen8(a.x, a.y);
                kb16[sw(r, 2 * c + 1)] = widen8(a.z, a.w);
                vb16[sw(r, 2 * c)] = widen8(b.x, b.y);
                vb16[sw(r, 2 * c + 1)] = widen8(b.z, b.w);
            }
            __syncthreads();
            if (ONE) {  // staging is free: copy the next tile while this one is computed
                if (tile + 1 < ntiles && !(!DECODE && (QE_PABL & 2))) load_tile(0, tile + 1);
                cp_commit();
            }
            kt = kb16;
            vt = vb16;
        } else {
            kt = kb16 + (tile & 1) * BKV * ROWCH;
            vt = vb16 + (tile & 1) * BKV * ROWCH;
        }

        if (warp < NW) {
        // S = Q K^T : 16 rows x BKV keys per warp
        constexpr int NJ = BKV / 8;
        float sc[NJ][4];
        // fp16 prefill over an fp8 cache: P V uses fp16-accumulate MMA (twice the fp32-accumulate
        // rate on GA102) per 16-key tile, added to fp32; Q K^T stays fp32-accumulate (raw scores
        // have a large range: fp16 accumulation there measurably changed the logits)
#ifndef QE_HACC
#define QE_HACC 1
#endif
#ifndef QE_HACC_S
#define QE_HACC_S 1
#endif
        constexpr bool HACC = QE_HACC && F8 && !DECODE;
        constexpr bool HACC_S = QE_HACC_S && F8 && !DECODE;
        uint32_t sch[NJ][2];
#pragma unroll
        for (int j = 0; j < NJ; j++) {
            sch[j][0] = sch[j][1] = 0u;
#pragma unroll
            for (int e = 0; e < 4; e++) sc[j][e] = 0.f;
        }
#pragma unroll
        for (int kk = 0; kk < D / 16; kk++) {
            uint32_t a[4];
            if (QR) {
                a[0] = qf[kk][0]; a[1] = qf[kk][1]; a[2] = qf[kk][2]; a[3] = qf[kk][3];
            } else {
                ldsm_x4(a, &qs[sw(warp * 16 + (lane & 15), kk * 2 + (lane >> 4))]);
            }
#pragma unroll
            for (int jp = 0; jp < NJ / 2; jp++) {
                const int mi = lane >> 3;
                uint32_t b[4];
                ldsm_x4(b, &kt[sw((jp * 2 + (mi >> 1)) * 8 + (lane & 7), kk * 2 + (mi & 1))]);
                if (HACC_S && (QE_PABL & 8)) {
                    sch[jp * 2][0] ^= b[0] ^ a[0]; sch[jp * 2 + 1][1] ^= b[3] ^ a[1];
                } else if (HACC_S) {
                    mma_hacc(sch[jp * 2], a, b[0], b[1]);
                    mma_hacc(sch[jp * 2 + 1], a, b[2], b[3]);
                } else {
                    mma_t<H>(sc[jp * 2], a, b[0], b[1]);
                    mma_t<H>(sc[jp * 2 + 1], a, b[2], b[3]);
                }
            }
        }
        if (HACC_S)
#pragma unroll
            for (int j = 0; j < NJ; j++) {
                const float2 lo = __half22float2(*reinterpret_cast<__half2*>(&sch[j][0]));
                const float2 hi = __half22float2(*reinterpret_cast<__half2*>(&sch[j][1]));
                sc[j][0] = lo.x; sc[j][1] = lo.y; sc[j][2] = hi.x; sc[j][3] = hi.y;
            }
        // causal mask + online softmax (rows g and g+8; a quad of lanes shares a row); only
        // tiles reaching the new tokens (local row >= p0l) need the absolute position
        const int k0 = kbeg + tile * BKV;
        const bool tail = k0 + BKV > p0l;
        float tmax[2] = {-FLT_MAX, -FLT_MAX};
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int key = k0 + j * 8 + 2 * t + (e & 1);
                const int qp = (e < 2) ? qpos0 : qpos1;
                float v = sc[j][e] * scale;
                if (key >= kend || (tail && pm_unrank(pm, key) > qp)) v = -FLT_MAX;
                sc[j][e] = v;
                tmax[e >> 1] = fmaxf(tmax[e >> 1], v);
            }
        float alpha[2];
#pragma unroll
        for (int r = 0; r < 2; r++) {
            tmax[r] = fmaxf(tmax[r], __shfl_xor_sync(0xffffffffu, tmax[r], 1));
            tmax[r] = fmaxf(tmax[r], __shfl_xor_sync(0xffffffffu, tmax[r], 2));
            const float nm = fmaxf(mx[r], tmax[r]);
            alpha[r] = (mx[r] == -FLT_MAX) ? 0.f : exp2f(mx[r] - nm);
            mx[r] = nm;
        }
        float rs[2] = {0.f, 0.f};
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const float v = sc[j][e];
                const float p = (v == -FLT_MAX) ? 0.f : ((QE_PABL & 4) && !DECODE) ? (v - mx[e >> 1]) : exp2f(v - mx[e >> 1]);
                sc[j][e] = p;
                rs[e >> 1] += p;
            }
#pragma unroll
        for (int r = 0; r < 2; r++) {
            rs[r] += __shfl_xor_sync(0xffffffffu, rs[r], 1);
            rs[r] += __shfl_xor_sync(0xffffffffu, rs[r], 2);
            l[r] = l[r] * alpha[r] + rs[r];
        }
        if (HACC) {  // o = o * alpha + (P V of the whole tile in fp16)
            uint32_t a[BKV / 16][4];
#pragma unroll
            for (int ks16 = 0; ks16 < BKV / 16; ks16++) {
                a[ks16][0] = pack_f16(sc[ks16 * 2][0], sc[ks16 * 2][1]);
                a[ks16][1] = pack_f16(sc[ks16 * 2][2], sc[ks16 * 2][3]);
                a[ks16][2] = pack_f16(sc[ks16 * 2 + 1][0], sc[ks16 * 2 + 1][1]);
                a[ks16][3] = pack_f16(sc[ks16 * 2 + 1][2], sc[ks16 * 2 + 1][3]);
            }
#pragma unroll
            for (int jp = 0; jp < 16; jp++) {
                const int mi = lane >> 3;
                uint32_t c0[2] = {0u, 0u}, c1[2] = {0u, 0u};
#pragma unroll
                for (int ks16 = 0; ks16 < BKV / 16; ks16++) {
                    uint32_t b[4];
                    ldsm_x4_t(b, &vt[sw(ks16 * 16 + (mi & 1) * 8 + (lane & 7), jp * 2 + (mi >> 1))]);
                    if (QE_PABL & 16) { c0[0] ^= b[0] ^ a[ks16][0]; c1[1] ^= b[3] ^ a[ks16][1]; continue; }
                    mma_hacc(c0, a[ks16], b[0], b[1]);
                    mma_hacc(c1, a[ks16], b[2], b[3]);
                }
                const float2 x0 = __half22float2(*reinterpret_cast<__half2*>(&c0[0]));
                const float2 x1 = __half22float2(*reinterpret_cast<__half2*>(&c0[1]));
                const float2 y0 = __half22float2(*reinterpret_cast<__half2*>(&c1[0]));
                const float2 y1 = __half22float2(*reinterpret_cast<__half2*>(&c1[1]));
                float* p0 = o[jp * 2];
                float* p1 = o[jp * 2 + 1];
                p0[0] = p0[0] * alpha[0] + x0.x; p0[1] = p0[1] * alpha[0] + x0.y;
                p0[2] = p0[2] * alpha[1] + x1.x; p0[3] = p0[3] * alpha[1] + x1.y;
                p1[0] = p1[0] * alpha[0] + y0.x; p1[1] = p1[1] * alpha[0] + y0.y;
                p1[2] = p1[2] * alpha[1] + y1.x; p1[3] = p1[3] * alpha[1] + y1.y;
            }
        } else {
#pragma unroll
        for (int j = 0; j < 32; j++) {
            o[j][0] *= alpha[0]; o[j][1] *= alpha[0];
            o[j][2] *= alpha[1]; o[j][3] *= alpha[1];
        }
        // O += P V : P from registers (A layout), V via ldmatrix.trans
#pragma unroll
        for (int ks16 = 0; ks16 < BKV / 16; ks16++) {
            uint32_t a[4];
            a[0] = pack_t<H>(sc[ks16 * 2][0], sc[ks16 * 2][1]);
            a[1] = pack_t<H>(sc[ks16 * 2][2], sc[ks16 * 2][3]);
            a[2] = pack_t<H>(sc[ks16 * 2 + 1][0], sc[ks16 * 2 + 1][1]);
            a[3] = pack_t<H>(sc[ks16 * 2 + 1][2], sc[ks16 * 2 + 1][3]);
#pragma unroll
            for (int jp = 0; jp < 16; jp++) {
                const int mi = lane >> 3;
                uint32_t b[4];
                ldsm_x4_t(b, &vt[sw(ks16 * 16 + (mi & 1) * 8 + (lane & 7), jp * 2 + (mi >> 1))]);
                mma_t<H>(o[jp * 2], a, b[0], b[1]);
                mma_t<H>(o[jp * 2 + 1], a, b[2], b[3]);
            }
        }
        }
        }  // warp < NW
        __syncthreads();
    }
    cp_wait<0>();
    if (warp >= NW) return;

#pragma unroll
    for (int r = 0; r < 2; r++) {
        const int row = r == 0 ? r0 : r1;
        if (row >= G) continue;
        if (part) {
#pragma unroll
            for (int j = 0; j < 32; j++) {
                const int d = j * 8 + 2 * t;
                *reinterpret_cast<float2*>(pacc(row) + d) =
                    make_float2(o[j][r * 2] * vscale, o[j][r * 2 + 1] * vscale);
            }
            if (t == 0) {
                pml(row)[0] = mx[r] == -FLT_MAX ? -FLT_MAX : mx[r] * 0.6931471805599453f;
                pml(row)[1] = l[r];
            }
        } else if (DECODE) {  // unnormalized partials, natural-log max for attn_combine
#pragma unroll
            for (int j = 0; j < 32; j++) {
                const int d = j * 8 + 2 * t;
                *reinterpret_cast<float2*>(wacc + (size_t)row * 256 + d) =
                    make_float2(o[j][r * 2] * vscale, o[j][r * 2 + 1] * vscale);
            }
            if (t == 0) {
                wml[row * 2] = mx[r] == -FLT_MAX ? -FLT_MAX : mx[r] * 0.6931471805599453f;
                wml[row * 2 + 1] = l[r];
            }
        } else {  // normalize, gate, store bf16 (an o_proj head; the others are sent as partials)
            const int qi = q0 + row;
            const int no = s.no ? s.no : s.nq;
            if (h < s.ob || h >= s.ob + no) continue;
            const float inv = vscale / l[r];
            const float* gate = proj + (size_t)qi * ld + h * 512 + 256;
            bf16* op = out + ((size_t)qi * no + (h - s.ob)) * D;
#pragma unroll
            for (int j = 0; j < 32; j++) {
                const int d = j * 8 + 2 * t;
                const float g0 = 1.f / (1.f + __expf(-gate[d]));
                const float g1 = 1.f / (1.f + __expf(-gate[d + 1]));
                *reinterpret_cast<bf162*>(op + d) =
                    __floats2bfloat162_rn(o[j][r * 2] * inv * g0, o[j][r * 2 + 1] * inv * g1);
            }
        }
    }
}

