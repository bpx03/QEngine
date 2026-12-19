// 27B tensor-core attention: fp8 prefill attention, ping-pong. Lines 1229-1518 of attn_prefill.cu before the q27 split.
// Holds: attn_pp8_kernel (QE_PATTN_PP=1).
// Piece of attn_prefill.cu, included there inside the anonymous namespace; not a standalone file.
// ---------------------------------------------------------------- fp8 prefill attention, ping-pong
// attn_pp8_kernel (QE_PATTN_PP=1): like attn_pf8_kernel<false, 8> (128 rows, 8 warps, fp8 tiles widened once
// for all warps), but 32-key tiles with double-buffered fp16 K and V (80 KB) and two warp groups (warps 0-3:
// rows 0-63, warps 4-7: rows 64-127) one slot apart: in slot 2t + g the group g computes Q K^T + softmax of
// tile t, in slot 2t + g + 1 its P V. The two warps of a scheduler are then always in different phases, so
// one group's softmax / epilogue overlaps the other's MMAs instead of every warp idling the tensor pipe at
// the same time. All threads widen in every slot (even slots K(t+1), odd slots V(t+1)), one barrier per slot.
constexpr int kPPRows = 128, kPPKeys = 32, kPPThreads = 256;
constexpr int kPPK16 = 0, kPPV16 = 2048, kPPK8 = 4096, kPPV8 = 4608;  // uint4 offsets; K16 / V16: 2 buffers of 1024
constexpr size_t kPPSmem = (size_t)5120 * 16;                       // 80 KB

__global__ void __launch_bounds__(kPPThreads, 1) attn_pp8_kernel(
    const bf16* __restrict__ q, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
    AttnShape s, const float* __restrict__ proj, int ld, const int* __restrict__ pos, int m,
    bf16* __restrict__ out, float* __restrict__ work) {
    extern __shared__ __align__(128) uint4 sm[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int p0 = pos[0];
    const int QT = (m + kPPRows - 1) / kPPRows, S = s.pf_splits;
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
    const int q0 = qt * kPPRows, kv = s.q2kv[h];
    const int G = min(kPPRows, m - q0);
    const PosMap pm = s.kv_pm[kv];
    const int splitl = pm_rank(pm, s.split);
    int kbeg = 0, kend = pm_rank(pm, p0 + min(q0 + kPPRows, m));
    const int split = sp;
    if (S > 1) {
        int chunk = (kend + S - 1) / S;
        chunk = (chunk + kPPKeys - 1) / kPPKeys * kPPKeys;
        kbeg = split * chunk;
        kend = min(kend, kbeg + chunk);
    }
    const bool part = S > 1 || s.kv_x[kv] != 0;
    auto pacc = [&](int row) { return work + (((size_t)split * m + q0 + row) * s.nq + h) * 256; };
    auto pml = [&](int row) {
        return work + (size_t)S * m * s.nq * 256 + (((size_t)split * m + q0 + row) * s.nq + h) * 2;
    };
    if (part && kbeg >= kend) {
        for (int r = tid; r < G; r += kPPThreads) {
            pml(r)[0] = -FLT_MAX;
            pml(r)[1] = 0.f;
        }
        return;
    }
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(sm);
    {
        const float sc = 0.0625f * 1.4426950408889634f * s.ks * 256.f;
        for (int i = tid; i < kPPRows * 32; i += kPPThreads) {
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
    uint32_t qf[D / 16][4];
#pragma unroll
    for (int kk = 0; kk < D / 16; kk++) ldsm_x4(qf[kk], &sm[sw(warp * 16 + (lane & 15), kk * 2 + (lane >> 4))]);
    __syncthreads();

    const int cr = tid >> 4, cc = tid & 15;  // chunk (key cr + 16 u, column cc), u = 0, 1
    const uint8_t* kb = kc + head_rows(s, kv, s.max_t) * D;
    const uint8_t* vb = vc + head_rows(s, kv, s.max_t) * D;
    const uint8_t* kb2 = (const uint8_t*)s.kc2 + head_rows(s, kv, s.split) * D;
    const uint8_t* vb2 = (const uint8_t*)s.vc2 + head_rows(s, kv, s.split) * D;
    const int ntiles = (kend - kbeg + kPPKeys - 1) / kPPKeys;
    auto load = [&](bool isv, int tile) {
        const int k0 = kbeg + tile * kPPKeys;
        uint4* dst = sm + (isv ? kPPV8 : kPPK8) + tid;
        const uint8_t* own = isv ? vb : kb;
        const uint8_t* pre = isv ? vb2 : kb2;
        if (k0 + kPPKeys <= kend && (k0 >= splitl || k0 + kPPKeys <= splitl)) {
            const uint8_t* src = (k0 >= splitl ? own + (size_t)(k0 - splitl) * D : pre + (size_t)k0 * D) +
                                 (size_t)cr * D + cc * 16;
#pragma unroll
            for (int u = 0; u < 2; u++) cp_async16m(dst + 256 * u, src + (size_t)u * 16 * D, true);
        } else {
#pragma unroll
            for (int u = 0; u < 2; u++) {
                const int key = k0 + cr + 16 * u;
                const int kk = min(key, kend - 1);
                const uint8_t* src = (kk < splitl ? pre + (size_t)kk * D : own + (size_t)(kk - splitl) * D) + cc * 16;
                cp_async16m(dst + 256 * u, src, key < kend);
            }
        }
    };
    const int wsw0 = cr * 32 + ((2 * cc) ^ (cr & 7)), wsw1 = cr * 32 + ((2 * cc + 1) ^ (cr & 7));
    auto widen = [&](bool isv, int buf) {
#pragma unroll
        for (int u = 0; u < 2; u++) {
            const uint4 a = sm[(isv ? kPPV8 : kPPK8) + tid + 256 * u];
            uint4* d = sm + (isv ? kPPV16 : kPPK16) + buf * 1024 + 512 * u;
            uint32_t e0, o0, e1, o1, e2, o2, e3, o3;
            f8x4_to_f16(a.x, e0, o0);
            f8x4_to_f16(a.y, e1, o1);
            f8x4_to_f16(a.z, e2, o2);
            f8x4_to_f16(a.w, e3, o3);
            d[wsw0] = make_uint4(e0, o0, e1, o1);
            d[wsw1] = make_uint4(e2, o2, e3, o3);
        }
    };
    const int mi = lane >> 3, L7 = lane & 7;
    unsigned kq[4], vq[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        kq[i] = sbase + 16u * (kPPK16 + ((mi >> 1) * 8 + L7) * 32 + ((2 * i + (mi & 1)) ^ L7));
        vq[i] = sbase + 16u * (kPPV16 + ((mi & 1) * 8 + L7) * 32 + ((2 * i + (mi >> 1)) ^ L7));
    }

    load(false, 0);
    load(true, 0);
    cp_commit();
    cp_wait<0>();
    widen(false, 0);
    widen(true, 0);
    if (ntiles > 1) load(false, 1);
    cp_commit();
    if (ntiles > 1) load(true, 1);
    cp_commit();
    __syncthreads();

    float o[32][4];
#pragma unroll
    for (int j = 0; j < 32; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float mx[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    const int r0 = warp * 16 + g;
    const int qpos0 = p0 + q0 + min(r0, G - 1), qpos1 = p0 + q0 + min(r0 + 8, G - 1);
    const int rl0 = pm_rank(pm, p0 + q0);
    const float vscale = s.vs * 256.f;
    constexpr uint32_t kOnes = 0x3C003C00u;
    const int grp = warp >> 2;
    uint32_t sc[4][2];  // S, then P of the group's current tile (carried from its Q K^T slot to its P V slot)
    float alpha[2] = {1.f, 1.f};

    for (int sl = 0; sl < 2 * ntiles + 1; sl++) {
        // ---- shared pipeline work: even slot 2t widens K(t+1), odd slot 2t+1 widens V(t+1); copies 2 slots ahead
        cp_wait<1>();
        {
            const int tw = (sl >> 1) + 1;
            const bool isv = sl & 1;
            if (tw < ntiles) widen(isv, tw & 1);
            if (tw + 1 < ntiles) load(isv, tw + 1);
            cp_commit();
        }
        const int ls = sl - grp;
        if (ls >= 0 && ls < 2 * ntiles) {
            const int tile = ls >> 1, b = tile & 1;
            const int k0 = kbeg + tile * kPPKeys;
            if (!(ls & 1)) {  // Q K^T + softmax of tile
#pragma unroll
                for (int j = 0; j < 4; j++) sc[j][0] = sc[j][1] = 0u;
#pragma unroll
                for (int kk = 0; kk < D / 16; kk++)
#pragma unroll
                    for (int jp = 0; jp < 2; jp++) {
                        uint32_t bb[4];
                        ldsm_x4a(bb, kq[kk & 3] + b * 16384 + jp * 8192 + (kk >> 2) * 128);
                        mma_hacc(sc[jp * 2], qf[kk], bb[0], bb[1]);
                        mma_hacc(sc[jp * 2 + 1], qf[kk], bb[2], bb[3]);
                    }
                if (k0 + kPPKeys > min(kend, rl0)) {
#pragma unroll
                    for (int j = 0; j < 4; j++)
#pragma unroll
                        for (int r = 0; r < 2; r++) {
                            const int qp = r ? qpos1 : qpos0;
                            const int key = k0 + j * 8 + 2 * t;
                            const bool m0 = key >= kend || pm_unrank(pm, key) > qp;
                            const bool m1 = key + 1 >= kend || pm_unrank(pm, key + 1) > qp;
                            sc[j][r] = (m0 ? 0xFC00u : (sc[j][r] & 0xFFFFu)) | (m1 ? 0xFC000000u : (sc[j][r] & 0xFFFF0000u));
                        }
                }
#pragma unroll
                for (int r = 0; r < 2; r++) {
                    uint32_t hm = h2_max(h2_max(sc[0][r], sc[1][r]), h2_max(sc[2][r], sc[3][r]));
                    float tmax = h2_maxf(hm);
                    tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
                    tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
                    const float nm = fmaxf(mx[r], tmax);
                    alpha[r] = mx[r] == -INFINITY ? 0.f : exp2f(mx[r] - nm);
                    mx[r] = nm;
                    const __half mh = __float2half_rn(nm == -INFINITY ? 0.f : nm);
                    const __half2 m2 = __halves2half2(mh, mh);
                    const uint32_t mh2 = *reinterpret_cast<const uint32_t*>(&m2);
#pragma unroll
                    for (int j = 0; j < 4; j++) sc[j][r] = h2_exp2(h2_sub(sc[j][r], mh2));
                }
            } else {  // O = O * alpha + P V of tile
                {
                    uint32_t cl[2] = {0u, 0u};
#pragma unroll
                    for (int ks = 0; ks < 2; ks++) {
                        const uint32_t a[4] = {sc[2 * ks][0], sc[2 * ks][1], sc[2 * ks + 1][0], sc[2 * ks + 1][1]};
                        mma_hacc(cl, a, kOnes, kOnes);
                    }
                    l[0] = l[0] * alpha[0] + __low2float(*reinterpret_cast<__half2*>(&cl[0]));
                    l[1] = l[1] * alpha[1] + __low2float(*reinterpret_cast<__half2*>(&cl[1]));
                }
#pragma unroll
                for (int jp = 0; jp < 16; jp++) {
                    uint32_t c0[2] = {0u, 0u}, c1[2] = {0u, 0u};
#pragma unroll
                    for (int ks = 0; ks < 2; ks++) {
                        const uint32_t a[4] = {sc[2 * ks][0], sc[2 * ks][1], sc[2 * ks + 1][0], sc[2 * ks + 1][1]};
                        uint32_t bb[4];
                        ldsm_x4ta(bb, vq[jp & 3] + b * 16384 + ks * 8192 + (jp >> 2) * 128);
                        mma_hacc(c0, a, bb[0], bb[1]);
                        mma_hacc(c1, a, bb[2], bb[3]);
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
            }
        }
        __syncthreads();
    }
    cp_wait<0>();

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

