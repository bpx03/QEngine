// Inkling engine: decode attention: split keys, tensor-core form (T = 1), split merge. Lines 1454-1976 of src/inkling/ink.cu before the split.
// Holds: A_attn_part, b_attn_part, k_attn_part, pack_bf2, mma_bf16, pack_h2, mma_f16, A_attn_tc, k_projT, k_attn_tc, A_attn_comb, b_attn_comb and more (each top-level name is in the piece).
// A piece of engine.cu, included there inside namespace ink after steer_write.cuh; not a standalone header.
// attention, split over the keys: grid (T, NQ, NS), 4 warps per block, a warp per key; online softmax per split.
// rel bias = R[t][h] . proj[:, d] for d = q - k < 1024 (0 beyond). Partials: pm / pl [T][NQ][NS], pa [..][HD].
struct A_attn_part {
    const float* Q;
    const float* R;
    const float* proj;
    const bf16* Kc;
    const bf16* Vc;
    int cap;
    int ring;
    int local;
    const int* posp;
    float* pm;
    float* pl;
    float* pa;
    // optional (T = 1): the last split block of a head merges (lane per split) and writes AO; counter per head
    int* cnt;
    const float* S;
    const float* P;
    int ldp;
    bf16* AO;
    int two;   // two keys per warp iteration
    float* AOf;   // optional fp32 copy of the gated output (precision checks)
};
__device__ __forceinline__ void b_attn_part(const A_attn_part& A_, const dim3 bid_, const dim3 gdim_) {
    const bool two_keys_ = A_.two;
    const auto& Q = A_.Q;
    const auto& R = A_.R;
    const auto& proj = A_.proj;
    const auto& Kc = A_.Kc;
    const auto& Vc = A_.Vc;
    const auto& cap = A_.cap;
    const auto& ring = A_.ring;
    const auto& local = A_.local;
    const auto& posp = A_.posp;
    const auto& pm = A_.pm;
    const auto& pl = A_.pl;
    const auto& pa = A_.pa;

    __shared__ float sm[4], sl[4], sacc[4][HD];
    const int t = bid_.x, h = bid_.y, z = bid_.z, NS = gdim_.z, kvh = h / (NQ / NKV);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int qp = *posp + t;
    const int lo = local ? max(0, qp - (WIN - 1)) : 0;
    const int n = qp - lo + 1, ks = (n + NS - 1) / NS;
    const int k0 = lo + z * ks, k1 = min(qp, k0 + ks - 1);
    const float* qv = Q + ((size_t)t * NQ + h) * HD;
    const float4 q = *(const float4*)(qv + lane * 4);
    float r[DREL];
#pragma unroll
    for (int i = 0; i < DREL; i++) r[i] = R[((size_t)t * NQ + h) * DREL + i];
    const float scale = 1.f / sqrtf((float)HD);
    float m = -INFINITY, l = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
    if (two_keys_) {   // two keys per warp iteration: both dots and V loads in flight, one softmax update
        for (int k = k0 + w; k <= k1; k += 8) {
            const int kb = k + 4;
            const bool hb = kb <= k1;
            const int sa = ring ? k % cap : k, sb = ring ? (hb ? kb : k) % cap : (hb ? kb : k);
            const uint2 ka = *(const uint2*)(Kc + ((size_t)kvh * cap + sa) * HD + lane * 4);
            const uint2 va = *(const uint2*)(Vc + ((size_t)kvh * cap + sa) * HD + lane * 4);
            const uint2 kb2 = *(const uint2*)(Kc + ((size_t)kvh * cap + sb) * HD + lane * 4);
            const uint2 vb = *(const uint2*)(Vc + ((size_t)kvh * cap + sb) * HD + lane * 4);
            float da = q.x * __uint_as_float(ka.x << 16) + q.y * __uint_as_float(ka.x & 0xffff0000u) +
                       q.z * __uint_as_float(ka.y << 16) + q.w * __uint_as_float(ka.y & 0xffff0000u);
            float db = q.x * __uint_as_float(kb2.x << 16) + q.y * __uint_as_float(kb2.x & 0xffff0000u) +
                       q.z * __uint_as_float(kb2.y << 16) + q.w * __uint_as_float(kb2.y & 0xffff0000u);
            for (int o = 16; o; o >>= 1) {
                da += __shfl_xor_sync(0xffffffffu, da, o);
                db += __shfl_xor_sync(0xffffffffu, db, o);
            }
            da *= scale;
            db *= scale;
            const int ta = qp - k, tb = qp - kb;
            if (ta < REL) {
                float b = 0.f;
#pragma unroll
                for (int i = 0; i < DREL; i++) b += r[i] * __ldg(proj + i * REL + ta);
                da += b;
            }
            if (hb && tb < REL) {
                float b = 0.f;
#pragma unroll
                for (int i = 0; i < DREL; i++) b += r[i] * __ldg(proj + i * REL + tb);
                db += b;
            }
            if (!hb) db = -INFINITY;
            const float mn = fmaxf(m, fmaxf(da, db));
            const float cf = expf(m - mn), pa_ = expf(da - mn), pb = hb ? expf(db - mn) : 0.f;
            l = l * cf + pa_ + pb;
            acc[0] = acc[0] * cf + pa_ * __uint_as_float(va.x << 16) + pb * __uint_as_float(vb.x << 16);
            acc[1] = acc[1] * cf + pa_ * __uint_as_float(va.x & 0xffff0000u) + pb * __uint_as_float(vb.x & 0xffff0000u);
            acc[2] = acc[2] * cf + pa_ * __uint_as_float(va.y << 16) + pb * __uint_as_float(vb.y << 16);
            acc[3] = acc[3] * cf + pa_ * __uint_as_float(va.y & 0xffff0000u) + pb * __uint_as_float(vb.y & 0xffff0000u);
            m = mn;
        }
    } else
    for (int k = k0 + w; k <= k1; k += 4) {
        const int slot = ring ? k % cap : k;
        const uint2 kr = *(const uint2*)(Kc + ((size_t)kvh * cap + slot) * HD + lane * 4);
        const uint2 vr = *(const uint2*)(Vc + ((size_t)kvh * cap + slot) * HD + lane * 4);
        float d = q.x * __uint_as_float(kr.x << 16) + q.y * __uint_as_float(kr.x & 0xffff0000u) +
                  q.z * __uint_as_float(kr.y << 16) + q.w * __uint_as_float(kr.y & 0xffff0000u);
        d = warp_sum(d) * scale;
        const int dist = qp - k;
        if (dist < REL) {
            float b = 0.f;
#pragma unroll
            for (int i = 0; i < DREL; i++) b += r[i] * __ldg(proj + i * REL + dist);
            d += b;
        }
        const float mn = fmaxf(m, d);
        const float cf = expf(m - mn), p = expf(d - mn);
        l = l * cf + p;
        acc[0] = acc[0] * cf + p * __uint_as_float(vr.x << 16);
        acc[1] = acc[1] * cf + p * __uint_as_float(vr.x & 0xffff0000u);
        acc[2] = acc[2] * cf + p * __uint_as_float(vr.y << 16);
        acc[3] = acc[3] * cf + p * __uint_as_float(vr.y & 0xffff0000u);
        m = mn;
    }
    if (lane == 0) {
        sm[w] = m;
        sl[w] = l;
    }
#pragma unroll
    for (int i = 0; i < 4; i++) sacc[w][lane * 4 + i] = acc[i];
    BSYNC(128);
    float M = -INFINITY;
    for (int j = 0; j < 4; j++) M = fmaxf(M, sm[j]);
    const size_t pi = ((size_t)t * NQ + h) * NS + z;
    const int dd = threadIdx.x;
    float L = 0.f, o = 0.f;
    if (M != -INFINITY)
        for (int j = 0; j < 4; j++)
            if (sm[j] != -INFINITY) {
                const float e = expf(sm[j] - M);
                L += sl[j] * e;
                o += sacc[j][dd] * e;
            }
    pa[pi * HD + dd] = o;
    if (dd == 0) {
        pm[pi] = M;
        pl[pi] = L;
    }
    if (!A_.cnt) return;
    __shared__ int last;
    __shared__ float we[128];
    __threadfence();
    BSYNC(128);
    if (threadIdx.x == 0) last = atomicAdd(A_.cnt + h, 1) == NS - 1;
    BSYNC(128);
    if (!last) return;
    __threadfence();
    const size_t b0 = (size_t)h * NS;
    if (threadIdx.x < 32) {   // merge weights: a lane per split (NS <= 128)
        const float sink = A_.S[h];
        float mz[4], lz[4], M = sink;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int zz = threadIdx.x + 32 * j;
            mz[j] = zz < NS ? __ldcg(pm + b0 + zz) : -INFINITY;
            lz[j] = zz < NS ? __ldcg(pl + b0 + zz) : 0.f;
            M = fmaxf(M, mz[j]);
        }
        M = warp_max(M);
        float L = 0.f, e[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            e[j] = mz[j] == -INFINITY ? 0.f : expf(mz[j] - M);
            L += lz[j] * e[j];
        }
        L = warp_sum(L) + expf(sink - M);
#pragma unroll
        for (int j = 0; j < 4; j++)
            if (threadIdx.x + 32 * j < NS) we[threadIdx.x + 32 * j] = e[j] / L;
    }
    BSYNC(128);
    float oo = 0.f;
#pragma unroll 8
    for (int zz = 0; zz < NS; zz++) oo += we[zz] * __ldcg(pa + (b0 + zz) * HD + threadIdx.x);
    const float g = A_.P[OFF_G + h * HD + threadIdx.x];
    A_.AO[h * HD + threadIdx.x] = __float2bfloat16(oo * (1.f / (1.f + expf(-g))));
    if (A_.AOf) A_.AOf[h * HD + threadIdx.x] = oo * (1.f / (1.f + expf(-g)));
    if (threadIdx.x == 0) A_.cnt[h] = 0;
}
__global__ void __launch_bounds__(128) k_attn_part(const __grid_constant__ A_attn_part A_) { b_attn_part(A_, blockIdx, gridDim); }

constexpr int GQ = NQ / NKV;
// ---- tensor-core decode attention (T = 1): grid (NKV, NS), 4 warps. A block serves the 3 q heads of one KV head
// over one key split; a warp takes 16-key chunks (K / V rows staged in its own shared memory): S = Q K^T with
// mma.sync m16n8k16 (q heads = rows 0-2 of the 16-row A tile, bf16), rel bias + online softmax on the C fragments,
// P (bf16) reused as the A fragment of O += P V (V via ldmatrix.trans). Partials as k_attn_part (per q head), the
// last split block of the KV head merges (lane per split) and writes AO.
__device__ __forceinline__ uint32_t pack_bf2(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *(const uint32_t*)&v;
}
__device__ __forceinline__ void mma_bf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    const __half2 v = __floats2half2_rn(lo, hi);
    return *(const uint32_t*)&v;
}
__device__ __forceinline__ void mma_f16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                        uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
struct A_attn_tc {
    const float* Q;
    const float* R;
    const float* proj;
    const bf16* Kc;
    const bf16* Vc;
    int cap, ring, local;
    const int* posp;
    float *pm, *pl, *pa;
    int* cnt;   // per KV head
    const float* S;
    const float* P;
    bf16* AO;
    float* AOf;   // optional fp32 copy of the gated output (precision checks)
    int merge3;   // A/B: merge the 3 q heads in one pass
    int ldp;          // verify rows: P row stride
    int nsv[MROW];      // verify rows: splits of row blockIdx.z (0: gridDim.y for every row)
    const float* projT = nullptr;   // [REL][DREL] (k_attn_tc3)
    const int* sko = nullptr;   // [ink-srv-pool] row steps: K / V offset of a slot in HD-rows (null: slot x NKV x cap)
    int kv0 = 0;   // [ink-tp-dec1] KV head of blockIdx.x 0
};
__global__ void k_projT(const float* p, float* t) {   // same values, transposed: t[d][i] = p[i][d]
    const int x = blockIdx.x * 256 + threadIdx.x;
    if (x < REL * DREL) t[x] = p[(x % DREL) * REL + x / DREL];
}
constexpr int TC_LD = HD + 8;   // padded smem row (bf16): conflict-free ldmatrix / 32-bit loads
// HL: hi / lo split in the unused mma rows 8-15 (Q and P as bf16 hi + bf16 lo: ~16-bit operands, V exact bf16)
template <bool PH, bool HL = false>
__global__ void __launch_bounds__(128) k_attn_tc(const __grid_constant__ A_attn_tc A) {
    const bool ab_merge3 = A.merge3;
    __shared__ __align__(16) bf16 ks[4][16][TC_LD], vs[4][16][TC_LD];
    __shared__ float sm[4][GQ], sl[4][GQ], sacc[4][GQ][HD];
    __shared__ float rsh[GQ][DREL];
    __shared__ int last;
    __shared__ float we[GQ][128];
    const int kvh = blockIdx.x, z = blockIdx.y, jr = blockIdx.z, NSX = gridDim.y;
    const int NS = A.nsv[0] ? A.nsv[jr] : NSX;
    if (z >= NS) return;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, tq = lane & 3;
    const int qp = A.posp[jr];   // row table (RT_*)
    const size_t sqo = A.sko ? (size_t)A.sko[A.posp[RT_SLOT + jr]] * HD : (size_t)A.posp[RT_SLOT + jr] * NKV * A.cap * HD;
    const int lo = A.local ? max(0, qp - (WIN - 1)) : 0;
    const int n = qp - lo + 1, kspl = (n + NS - 1) / NS;
    const int k0 = lo + z * kspl, k1 = min(qp, k0 + kspl - 1);
    if (threadIdx.x < GQ * DREL) rsh[threadIdx.x / DREL][threadIdx.x % DREL] = A.R[(size_t)jr * NQ * DREL + (kvh * GQ) * DREL + threadIdx.x];
    // Q A-fragments (rows g < 3 real), 8 k-steps over the 128 dims
    uint32_t qa0[8], qa2[8], qa1[8], qa3[8];
    {
        const float* qr = A.Q + (size_t)jr * QD + (size_t)(kvh * GQ + (g < GQ ? g : 0)) * HD;
#pragma unroll
        for (int s = 0; s < 8; s++) {
            const int c = s * 16 + 2 * tq;
            qa0[s] = g < GQ ? pack_bf2(qr[c], qr[c + 1]) : 0u;
            qa2[s] = g < GQ ? pack_bf2(qr[c + 8], qr[c + 9]) : 0u;
            qa1[s] = qa3[s] = 0u;
            if (HL && g < GQ) {   // the residuals q - bf16(q) as rows g + 8
                auto lo = [](float x) { return x - __bfloat162float(__float2bfloat16(x)); };
                qa1[s] = pack_bf2(lo(qr[c]), lo(qr[c + 1]));
                qa3[s] = pack_bf2(lo(qr[c + 8]), lo(qr[c + 9]));
            }
        }
    }
    __syncthreads();
    float rr[DREL];
#pragma unroll
    for (int i = 0; i < DREL; i++) rr[i] = g < GQ ? rsh[g][i] : 0.f;
    const float scale = 1.f / sqrtf((float)HD);
    float m = -INFINITY, l = 0.f;
    float o[16][4];
#pragma unroll
    for (int j = 0; j < 16; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    for (int base = k0 + w * 16; base <= k1; base += 64) {
        // stage 16 K / V rows of this warp (lane: row lane / 2, half lane % 2)
        {
            const int rI = lane >> 1, hh = lane & 1, kk = min(base + rI, k1);
            const int slot = A.ring ? kk % A.cap : kk;
            const uint4* kp = (const uint4*)(A.Kc + sqo + ((size_t)kvh * A.cap + slot) * HD + hh * 64);
            const uint4* vp = (const uint4*)(A.Vc + sqo + ((size_t)kvh * A.cap + slot) * HD + hh * 64);
            uint4* kd = (uint4*)&ks[w][rI][hh * 64];
            uint4* vd = (uint4*)&vs[w][rI][hh * 64];
#pragma unroll
            for (int i = 0; i < 8; i++) {
                kd[i] = kp[i];
                uint4 v = vp[i];
                if (PH && !HL) {
                    uint32_t* u = (uint32_t*)&v;
#pragma unroll
                    for (int q = 0; q < 4; q++) u[q] = pack_h2(__uint_as_float(u[q] << 16), __uint_as_float(u[q] & 0xffff0000u));
                }
                vd[i] = v;
            }
        }
        __syncwarp();
        // S = Q K^T: 2 n-tiles of 8 keys
        float s[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
        for (int nt = 0; nt < 2; nt++)
#pragma unroll
            for (int st = 0; st < 8; st++) {
                const bf16* kr = &ks[w][nt * 8 + g][st * 16 + 2 * tq];
                mma_bf16(s[nt], qa0[st], qa1[st], qa2[st], qa3[st], *(const uint32_t*)kr, *(const uint32_t*)(kr + 8));
            }
        if (HL)
#pragma unroll
            for (int nt = 0; nt < 2; nt++) {   // rows g + 8 hold the lo part of the same dot products
                s[nt][0] += s[nt][2];
                s[nt][1] += s[nt][3];
            }
        // scale, rel bias, mask (rows g < 3 in c0 / c1)
        float mx = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 2; nt++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const int key = base + nt * 8 + 2 * tq + e;
                float v = s[nt][e] * scale;
                const int dist = qp - key;
                if (g < GQ && dist < REL && key <= k1) {
                    float b = 0.f;
#pragma unroll
                    for (int i = 0; i < DREL; i++) b += rr[i] * __ldg(A.proj + i * REL + dist);
                    v += b;
                }
                if (key > k1 || g >= GQ) v = -INFINITY;
                s[nt][e] = v;
                mx = fmaxf(mx, v);
            }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float mn = fmaxf(m, mx);
        const float cf = (m == -INFINITY) ? 0.f : expf(m - mn);
        float ps = 0.f, p[2][2];
#pragma unroll
        for (int nt = 0; nt < 2; nt++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                p[nt][e] = (s[nt][e] == -INFINITY) ? 0.f : expf(s[nt][e] - mn);
                ps += p[nt][e];
            }
        ps += __shfl_xor_sync(0xffffffffu, ps, 1);
        ps += __shfl_xor_sync(0xffffffffu, ps, 2);
        if (mn != -INFINITY) {
            l = l * cf + ps;
            m = mn;
#pragma unroll
            for (int j = 0; j < 16; j++) {
                o[j][0] *= cf;
                o[j][1] *= cf;
                if (HL) {
                    o[j][2] *= cf;
                    o[j][3] *= cf;
                }
            }
        }
        // O += P V: P rows g (keys 0-7 | 8-15) as the A fragment, V by ldmatrix.trans (2 n-tiles per load)
        const bool ph = PH && !HL;
        const uint32_t pa0 = ph ? pack_h2(p[0][0], p[0][1]) : pack_bf2(p[0][0], p[0][1]);
        const uint32_t pa2 = ph ? pack_h2(p[1][0], p[1][1]) : pack_bf2(p[1][0], p[1][1]);
        uint32_t pa1 = 0u, pa3 = 0u;
        if (HL) {
            auto lo = [](float x) { return x - __bfloat162float(__float2bfloat16(x)); };
            pa1 = pack_bf2(lo(p[0][0]), lo(p[0][1]));
            pa3 = pack_bf2(lo(p[1][0]), lo(p[1][1]));
        }
#pragma unroll
        for (int j = 0; j < 16; j += 2) {
            uint32_t b0, b1, b2, b3;
            const int mrow = (lane & 7) + ((lane >> 3) & 1) * 8, mcol = j * 8 + (lane >> 4) * 8;
            const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&vs[w][mrow][mcol]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                         : "r"(addr));
            if (ph) {
                mma_f16(o[j], pa0, 0u, pa2, 0u, b0, b1);
                mma_f16(o[j + 1], pa0, 0u, pa2, 0u, b2, b3);
            } else {
                mma_bf16(o[j], pa0, pa1, pa2, pa3, b0, b1);
                mma_bf16(o[j + 1], pa0, pa1, pa2, pa3, b2, b3);
            }
        }
        __syncwarp();
    }
    // per-warp partials (rows g < 3: lanes 0-11) -> smem, merge the 4 warps per q head
    if (g < GQ) {
        if (tq == 0) {
            sm[w][g] = m;
            sl[w][g] = l;
        }
#pragma unroll
        for (int j = 0; j < 16; j++) {   // HL: rows g + 8 carry the lo-part products
            sacc[w][g][j * 8 + 2 * tq] = o[j][0] + (HL ? o[j][2] : 0.f);
            sacc[w][g][j * 8 + 2 * tq + 1] = o[j][1] + (HL ? o[j][3] : 0.f);
        }
    }
    __syncthreads();
    const int dd = threadIdx.x;
#pragma unroll
    for (int q = 0; q < GQ; q++) {
        float M = -INFINITY;
        for (int j = 0; j < 4; j++) M = fmaxf(M, sm[j][q]);
        float L = 0.f, oo = 0.f;
        if (M != -INFINITY)
            for (int j = 0; j < 4; j++)
                if (sm[j][q] != -INFINITY) {
                    const float e = expf(sm[j][q] - M);
                    L += sl[j][q] * e;
                    oo += sacc[j][q][dd] * e;
                }
        const size_t pi = ((size_t)jr * NQ + kvh * GQ + q) * NSX + z;
        A.pa[pi * HD + dd] = oo;
        if (dd == 0) {
            A.pm[pi] = M;
            A.pl[pi] = L;
        }
    }
    // the last split block of this KV head merges its 3 q heads
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(A.cnt + jr * NKV + kvh, 1) == NS - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (w < GQ) {   // warp q: merge weights of q head kvh * 3 + q, a lane per split (NS <= 128)
        const int h = kvh * GQ + w;
        const size_t b0 = ((size_t)jr * NQ + h) * NSX;
        const float sink = A.S[(size_t)jr * NQ + h];
        float mz[4], lz[4], M = sink;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int zz = lane + 32 * j;
            mz[j] = zz < NS ? __ldcg(A.pm + b0 + zz) : -INFINITY;
            lz[j] = zz < NS ? __ldcg(A.pl + b0 + zz) : 0.f;
            M = fmaxf(M, mz[j]);
        }
        M = warp_max(M);
        float L = 0.f, e[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            e[j] = mz[j] == -INFINITY ? 0.f : expf(mz[j] - M);
            L += lz[j] * e[j];
        }
        L = warp_sum(L) + expf(sink - M);
#pragma unroll
        for (int j = 0; j < 4; j++)
            if (lane + 32 * j < NS) we[w][lane + 32 * j] = e[j] / L;
    }
    __syncthreads();
    float o3[GQ] = {0.f, 0.f, 0.f};
    if (ab_merge3) {   // the 3 q heads in one pass (3 independent load chains)
#pragma unroll 4
        for (int zz = 0; zz < NS; zz++)
#pragma unroll
            for (int q = 0; q < GQ; q++) o3[q] += we[q][zz] * __ldcg(A.pa + (((size_t)jr * NQ + kvh * GQ + q) * NSX + zz) * HD + dd);
    } else
#pragma unroll
        for (int q = 0; q < GQ; q++) {
            const size_t b0 = ((size_t)jr * NQ + kvh * GQ + q) * NSX;
#pragma unroll 8
            for (int zz = 0; zz < NS; zz++) o3[q] += we[q][zz] * __ldcg(A.pa + (b0 + zz) * HD + dd);
        }
#pragma unroll
    for (int q = 0; q < GQ; q++) {
        const int h = kvh * GQ + q;
        const float oo = o3[q];
        const float gt = A.P[(size_t)jr * A.ldp + OFF_G + h * HD + dd];
        A.AO[(size_t)jr * QD + h * HD + dd] = __float2bfloat16(oo * (1.f / (1.f + expf(-gt))));
        if (A.AOf) A.AOf[h * HD + dd] = oo * (1.f / (1.f + expf(-gt)));
    }
    if (threadIdx.x == 0) A.cnt[jr * NKV + kvh] = 0;
}

// merge the splits with the sink logit, times sigmoid(gate) -> bf16 AO. grid (T, NQ), 128 threads.
struct A_attn_comb {
    const float* pm;
    const float* pl;
    const float* pa;
    int NS;
    const float* S;
    const float* P;
    int ldp;
    bf16* AO;
};
__device__ __forceinline__ void b_attn_comb(const A_attn_comb& A_, const dim3 bid_, const dim3 gdim_) {
    const auto& pm = A_.pm;
    const auto& pl = A_.pl;
    const auto& pa = A_.pa;
    const auto& NS = A_.NS;
    const auto& S = A_.S;
    const auto& P = A_.P;
    const auto& ldp = A_.ldp;
    const auto& AO = A_.AO;

    const int t = bid_.x, h = bid_.y, dd = threadIdx.x;
    const size_t b = ((size_t)t * NQ + h) * NS;
    const float sink = S[(size_t)t * NQ + h];
    float M = sink;
    for (int z = 0; z < NS; z++) M = fmaxf(M, pm[b + z]);
    float L = expf(sink - M), o = 0.f;
    for (int z = 0; z < NS; z++)
        if (pm[b + z] != -INFINITY) {
            const float e = expf(pm[b + z] - M);
            L += pl[b + z] * e;
            o += pa[(b + z) * HD + dd] * e;
        }
    o /= L;
    const float g = P[(size_t)t * ldp + OFF_G + h * HD + dd];
    AO[(size_t)t * QD + h * HD + dd] = __float2bfloat16(o * (1.f / (1.f + expf(-g))));
}
__global__ void __launch_bounds__(128) k_attn_comb(const __grid_constant__ A_attn_comb A_) { b_attn_comb(A_, blockIdx, gridDim); }


