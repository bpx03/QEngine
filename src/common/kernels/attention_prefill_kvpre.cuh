// 27B tensor-core attention: windowed precomputed K / V. Lines 2289-2606 of attn_prefill.cu before the q27 split.
// Holds: pattn_kscale / pattn_kvpre / attn_pkv kernels (QE_PATTN_KVPRE).
// Piece of attn_prefill.cu, included there inside the anonymous namespace; not a standalone file.
// ---------------------------------------------------------------- windowed precomputed K / V (QE_PATTN_KVPRE)
// The call's local key rows are processed in windows of s.kvw rows: pattn_kvpre_kernel converts the window
// once (K -> int8 with the per-key scales of pattn_kscale_kernel, V -> fp16 in attn_pf8_kernel's dim
// permutation, both bit for bit what the in-kernel widening produces) into scratch, then attn_pkv_kernel
// (= attn_pf8_kernel<QK8> without the widening: 64-key tiles copied by cp.async straight into a double
// buffer, one barrier per tile) runs on the window. Each block keeps its split slot of the prefill
// partials and merges the windows into it (window 0 writes), so the stats exchange / combine are unchanged.
constexpr int kPKBuf = 3072;                                // uint4 per buffer: K int8 [64][16] | V fp16 [64][32]
constexpr int kPKSK = 2 * kPKBuf;                           // scales [2][64] float2
constexpr size_t kPKSmem = (size_t)(kPKSK + 64) * 16;       // 99328 B

__global__ void pattn_kvpre_kernel(const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc, AttnShape s,
                                   const int* __restrict__ pos, int m, int w0, uint8_t* __restrict__ kq,
                                   uint4* __restrict__ vh) {
    const int kv = blockIdx.y, lane = threadIdx.x & 31, W = s.kvw;
    const PosMap pm = s.kv_pm[kv];
    const int rows = min(pm_rank(pm, pos[0] + m), w0 + W), splitl = pm_rank(pm, s.split);
    const int r = w0 + blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    if (r >= rows) return;
    const size_t ho = head_rows(s, kv, s.max_t) * D, ho2 = head_rows(s, kv, s.split) * D;
    const uint8_t* kr = r < splitl ? (const uint8_t*)s.kc2 + ho2 + (size_t)r * D : kc + ho + (size_t)(r - splitl) * D;
    const uint8_t* vr = r < splitl ? (const uint8_t*)s.vc2 + ho2 + (size_t)r * D : vc + ho + (size_t)(r - splitl) * D;
    const uint2 kw = __ldg(reinterpret_cast<const uint2*>(kr) + lane);
    const uint2 vw = __ldg(reinterpret_cast<const uint2*>(vr) + lane);
    const uint32_t inv2 = s.ksc[(size_t)kv * s.ksc_ld + r].x;
    uint32_t e0, o0, e1, o1;
    f8x4_to_f16(kw.x, e0, o0);
    f8x4_to_f16(kw.y, e1, o1);
    reinterpret_cast<uint2*>(kq + ((size_t)kv * W + (r - w0)) * D)[lane] =
        make_uint2(__byte_perm(h2_q8(e0, inv2), h2_q8(o0, inv2), 0x6240), __byte_perm(h2_q8(e1, inv2), h2_q8(o1, inv2), 0x6240));
    f8x4_to_f16(vw.x, e0, o0);
    f8x4_to_f16(vw.y, e1, o1);
    vh[((size_t)kv * W + (r - w0)) * 32 + lane] = make_uint4(e0, o0, e1, o1);
}

__global__ void __launch_bounds__(256, 1) attn_pkv_kernel(
    const bf16* __restrict__ q, const uint8_t* __restrict__ kq, const uint4* __restrict__ vh, AttnShape s,
    const int* __restrict__ pos, int m, float* __restrict__ work, int w0, int wi) {
    extern __shared__ __align__(128) uint4 sm[];
    constexpr int kRows = 128, kKeys = 64, NT = 256, NJ = 8;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int p0 = pos[0], W = s.kvw;
    const int QT = (m + kRows - 1) / kRows, S = s.pf_splits;
    const int qt = blockIdx.x % QT, sp = (blockIdx.x / QT) % S, hh = blockIdx.x / (QT * S);
    int h = 0;
    {
        int kvo[kMaxLocalKv];
        for (int j = 0; j < s.nkv; j++) kvo[j] = j;
        for (int a = 1; a < s.nkv; a++)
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
    const int q0 = qt * kRows, kv = s.q2kv[h];
    const int G = min(kRows, m - q0);
    const PosMap pm = s.kv_pm[kv];
    const int kendb = pm_rank(pm, p0 + min(q0 + kRows, m));
    const int wend = min(w0 + W, kendb);
    int chunk = (W + S - 1) / S;
    chunk = (chunk + kKeys - 1) / kKeys * kKeys;
    const int kbeg = w0 + sp * chunk, kend = min(wend, kbeg + chunk);
    const int split = sp;
    auto pacc = [&](int row) { return work + (((size_t)split * m + q0 + row) * s.nq + h) * 256; };
    auto pml = [&](int row) {
        return work + (size_t)S * m * s.nq * 256 + (((size_t)split * m + q0 + row) * s.nq + h) * 2;
    };
    if (kbeg >= kend) {
        if (wi == 0)
            for (int r = tid; r < G; r += NT) {
                pml(r)[0] = -FLT_MAX;
                pml(r)[1] = 0.f;
            }
        return;
    }
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(sm);
    __shared__ float s_sq[kRows];
    {  // Q -> int8 per row (as attn_pf8_kernel<true>)
        const float sc = 0.0625f * 1.4426950408889634f * s.ks * 256.f;
        for (int i = tid; i < kRows * 16; i += NT) {
            const int r = i >> 4, ch = i & 15;
            const int qi = q0 + min(r, G - 1);
            const uint4* src = reinterpret_cast<const uint4*>(q + ((size_t)qi * s.nq + h) * D) + 2 * ch;
            const uint4 v0 = __ldg(src), v1 = __ldg(src + 1);
            const uint32_t w[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
            float am = 0.f;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const float2 f = __bfloat1622float2(*reinterpret_cast<const bf162*>(&w[j]));
                am = fmaxf(am, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
#pragma unroll
            for (int o2 = 1; o2 < 16; o2 <<= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o2));
            const float qa = am * fabsf(sc);
            const float sq = qa > 0.f ? qa / 127.f : 1.f;
            const float qinv = sc / sq;
            if (ch == 0) s_sq[r] = sq;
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
    }
    __syncthreads();
    uint32_t qf[D / 32][4];
#pragma unroll
    for (int kk = 0; kk < D / 32; kk++) {
        const int r = warp * 16 + (lane & 15), ch = kk * 2 + (lane >> 4);
        ldsm_x4(qf[kk], &sm[r * 16 + (ch ^ (r & 7))]);
    }
    __syncthreads();

    const uint8_t* kqb = kq + (size_t)kv * W * D;
    const uint4* vhb = vh + (size_t)kv * W * 32;
    const uint2* kscr = s.ksc + (size_t)kv * s.ksc_ld;
    const int cr = tid >> 4, cc = tid & 15, vr = tid >> 5, vc = tid & 31;
    const int wsw8 = cr * 16 + (cc ^ (cr & 7));
    const int ntiles = (kend - kbeg + kKeys - 1) / kKeys;
    auto load = [&](int tile, int buf) {
        const int k0 = kbeg + tile * kKeys;
        uint4* kb = sm + buf * kPKBuf;
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const int key = k0 + cr + 16 * u;
            cp_async16m(kb + wsw8 + 256 * u, kqb + (size_t)(min(key, kend - 1) - w0) * D + cc * 16, key < kend);
        }
#pragma unroll
        for (int u = 0; u < 8; u++) {
            const int r = vr + 8 * u, key = k0 + r;
            cp_async16m(kb + 1024 + sw(r, vc), vhb + (size_t)(min(key, kend - 1) - w0) * 32 + vc, key < kend);
        }
        if (tid < kKeys) {
            const float skq = __uint_as_float(kscr[min(k0 + tid, kend - 1)].y);
            reinterpret_cast<float2*>(sm + kPKSK)[buf * kKeys + tid] = make_float2(skq, -(12582912.f * skq));
        }
    };
    const int mi = lane >> 3, L7 = lane & 7;
    unsigned kq4[4], vq4[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        kq4[i] = sbase + 16u * (((mi >> 1) * 8 + L7) * 16 + ((2 * i + (mi & 1)) ^ L7));
        vq4[i] = sbase + 16u * (1024 + ((mi & 1) * 8 + L7) * 32 + ((2 * i + (mi >> 1)) ^ L7));
    }
    load(0, 0);
    cp_commit();

    float o[32][4];
#pragma unroll
    for (int j = 0; j < 32; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float mx[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    const int r0 = warp * 16 + g;
    const int qpos0 = p0 + q0 + min(r0, G - 1), qpos1 = p0 + q0 + min(r0 + 8, G - 1);
    const int rl0 = pm_rank(pm, p0 + q0);
    const float vscale = s.vs * 256.f;
    const float sq0 = s_sq[r0], sq1 = s_sq[r0 + 8];
    constexpr uint32_t kOnes = 0x3C003C00u;

    for (int tile = 0; tile < ntiles; tile++) {
        const int k0 = kbeg + tile * kKeys, b = tile & 1;
        cp_wait<0>();
        __syncthreads();  // tile ready everywhere; tile - 1's buffer free
        if (tile + 1 < ntiles) load(tile + 1, b ^ 1);
        cp_commit();
        const unsigned bo = (unsigned)(b * kPKBuf * 16);
        uint32_t si[NJ][4];
#pragma unroll
        for (int j = 0; j < NJ; j++) si[j][0] = si[j][1] = si[j][2] = si[j][3] = 0x4B400000u;
#pragma unroll
        for (int kk = 0; kk < D / 32; kk++)
#pragma unroll
            for (int jp = 0; jp < 4; jp++) {
                uint32_t bb[4];
                ldsm_x4a(bb, kq4[kk & 3] + bo + jp * 4096 + (kk >> 2) * 128);
                imma(si[jp * 2], qf[kk], bb[0], bb[1]);
                imma(si[jp * 2 + 1], qf[kk], bb[2], bb[3]);
            }
        float sf[NJ][4];
        const float4* skp = reinterpret_cast<const float4*>(sm + kPKSK) + b * (kKeys / 2);
#pragma unroll
        for (int j = 0; j < NJ; j++) {
            const float4 k4 = skp[j * 4 + t];
            sf[j][0] = fmaf(__uint_as_float(si[j][0]), k4.x, k4.y);
            sf[j][1] = fmaf(__uint_as_float(si[j][1]), k4.z, k4.w);
            sf[j][2] = fmaf(__uint_as_float(si[j][2]), k4.x, k4.y);
            sf[j][3] = fmaf(__uint_as_float(si[j][3]), k4.z, k4.w);
        }
        if (k0 + kKeys > min(kend, rl0)) {
#pragma unroll
            for (int j = 0; j < NJ; j++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int key = k0 + j * 8 + 2 * t + (e & 1);
                    if (key >= kend || pm_unrank(pm, key) > ((e < 2) ? qpos0 : qpos1)) sf[j][e] = -INFINITY;
                }
        }
        uint32_t sc[NJ][2];
        float alpha[2];
#pragma unroll
        for (int r = 0; r < 2; r++) {
            float tmax = -INFINITY;
#pragma unroll
            for (int j = 0; j < NJ; j++) tmax = fmaxf(tmax, fmaxf(sf[j][2 * r], sf[j][2 * r + 1]));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
            const float qs = r ? sq1 : sq0;
            const float nm = fmaxf(mx[r], tmax * qs);
            alpha[r] = mx[r] == -INFINITY ? 0.f : exp2f(mx[r] - nm);
            mx[r] = nm;
            const float mm = nm == -INFINITY ? 0.f : nm;
#pragma unroll
            for (int j = 0; j < NJ; j++)
                sc[j][r] = pack_f16(exp2f(fmaf(sf[j][2 * r], qs, -mm)), exp2f(fmaf(sf[j][2 * r + 1], qs, -mm)));
        }
        {
            uint32_t cl[2] = {0u, 0u};
#pragma unroll
            for (int ks = 0; ks < 4; ks++) {
                const uint32_t a[4] = {sc[2 * ks][0], sc[2 * ks][1], sc[2 * ks + 1][0], sc[2 * ks + 1][1]};
                mma_hacc(cl, a, kOnes, kOnes);
            }
            l[0] = l[0] * alpha[0] + __low2float(*reinterpret_cast<__half2*>(&cl[0]));
            l[1] = l[1] * alpha[1] + __low2float(*reinterpret_cast<__half2*>(&cl[1]));
        }
#pragma unroll
        for (int jp = 0; jp < 16; jp++) {
            uint32_t c0[2] = {0u, 0u}, c1[2] = {0u, 0u}, d0[2] = {0u, 0u}, d1[2] = {0u, 0u};
#pragma unroll
            for (int ks = 0; ks < 4; ks++) {
                const uint32_t a[4] = {sc[2 * ks][0], sc[2 * ks][1], sc[2 * ks + 1][0], sc[2 * ks + 1][1]};
                uint32_t bb[4];
                ldsm_x4ta(bb, vq4[jp & 3] + bo + ks * 8192 + (jp >> 2) * 128);
                if (ks >= 2) {
                    mma_hacc(d0, a, bb[0], bb[1]);
                    mma_hacc(d1, a, bb[2], bb[3]);
                } else {
                    mma_hacc(c0, a, bb[0], bb[1]);
                    mma_hacc(c1, a, bb[2], bb[3]);
                }
            }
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
        }
    }
    cp_wait<0>();

    // ---- partial of this window: window 0 writes, later windows merge into the slot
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
        const unsigned live = __ballot_sync(0xffffffffu, row < G);
        if (row >= G) continue;
        const float mn = mx[r] == -INFINITY ? -FLT_MAX : mx[r] * 0.6931471805599453f, ln = l[r];
        float fo = 0.f, fn = 1.f, mo = -FLT_MAX, lo = 0.f;
        if (wi > 0) {
            mo = pml(row)[0];
            lo = pml(row)[1];
            const float M = fmaxf(mo, mn);
            fo = (mo == -FLT_MAX || lo == 0.f) ? 0.f : __expf(mo - M);
            fn = (mn == -FLT_MAX || ln == 0.f) ? 0.f : __expf(mn - M);
        }
        float* pr = pacc(row);
#pragma unroll
        for (int j = 0; j < 32; j++) {
            float2 nv = make_float2(v[j][0] * vscale * fn, v[j][1] * vscale * fn);
            if (wi > 0 && fo != 0.f) {
                const float2 ov = *reinterpret_cast<const float2*>(pr + j * 8 + dbase);
                nv.x += ov.x * fo;
                nv.y += ov.y * fo;
            }
            *reinterpret_cast<float2*>(pr + j * 8 + dbase) = nv;
        }
        __syncwarp(live);
        if (t == 0) {
            if (wi == 0) {
                pml(row)[0] = mn;
                pml(row)[1] = ln;
            } else {
                const float M = fmaxf(mo, mn);
                pml(row)[0] = (fo == 0.f && fn == 0.f) ? -FLT_MAX : M;
                pml(row)[1] = lo * fo + ln * fn;
            }
        }
    }
}

