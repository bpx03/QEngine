// 27B tensor-core attention: persistent windowed prefill attention. Lines 2607-3208 of attn_prefill.cu before the q27 split.
// Holds: the work-queue kernel (QPREP / CONV / ATTN items); the anonymous namespace closes here; qe_mhz_kernel, qe_sm_mhz_dev, qe_pkp_trace.
// Piece of attn_prefill.cu, included there inside the anonymous namespace (it closes it); not a standalone file.
// ---------------------------------------------------------------- persistent windowed prefill attention
// One launch of gridDim.x = #SM blocks (1 per SM) pulls items from a work queue (atomic counter) in the order
//   QPREP(qt, h) x QT*nq | CONV(0) | ATTN(0) | CONV(1) | ATTN(1) | ... | CONV(nwin-1) | ATTN(nwin-1)
// QPREP: Q -> int8 MMA fragments + row scales into scratch (once per call instead of once per item).
// CONV(w): 128 key rows of one kv head of window w -> K int8 (per-key scale computed here, as
//   pattn_kscale_kernel) + V fp16 into window buffer w & 1. Waits until all ATTN(w - 2) items released
//   that buffer.
// ATTN(w): attn_pkv_kernel's work for (q tile, head, split) on window w; waits for CONV(w). Its partial is
//   merged into the split slot in window order (slot flag = windows merged), so the result is deterministic.
// Every wait is on items earlier in the queue, which were taken by running blocks: no deadlock even if not
// all blocks are resident. The conversion of window w + 1 runs on the SMs that free up in the tail of
// window w's attention; no per-window launch tails.
constexpr int kPkpConvRows = 128;
constexpr int kPkpMaxWin = 64;
constexpr int kPkpCtrNext = 0, kPkpCtrQ = 1, kPkpCtrConv = 2, kPkpCtrAttn = 2 + kPkpMaxWin, kPkpCtrSlot = 2 + 2 * kPkpMaxWin;

__device__ __forceinline__ int pkp_ld_acq(const int* p) {
    int v;
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void pkp_st_rel(int* p, int v) {
    asm volatile("st.release.gpu.global.b32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ volatile int* g_pkp_diag;  // QE_PKP_DIAG: host-mapped per-block wait state, dumped by a host watchdog
__device__ __forceinline__ void pkp_wait_ge(const int* p, int target, int tag = 0) {
    long long spins = 0;
    unsigned ws = 0;
    while (pkp_ld_acq(p) < target) {
        __nanosleep(64);
        QE_WD_POLL(ws, kWdPkp, -1, (unsigned)target, (unsigned)pkp_ld_acq(p));
        if (++spins == (1ll << 20) && g_pkp_diag) {
            volatile int* d = g_pkp_diag + blockIdx.x * 8;
            d[0] = tag; d[1] = target; d[2] = pkp_ld_acq(p); d[3] = (int)((size_t)p & 0xFFFFF); d[4] = 1;
            __threadfence_system();
        }
    }
    if (spins >= (1ll << 20) && g_pkp_diag) g_pkp_diag[blockIdx.x * 8 + 4] = 0;
}

#ifndef QE_PKP_L32
#define QE_PKP_L32 1
#endif
__constant__ int s_pkp_cpos;  // QE_PKP_CPOS: % of ATTN(w) items queued before CONV(w + 1)
__device__ unsigned long long* g_pkp_trace;  // bench only (qe_pkp_trace): per item [it, sm, t0, t1, t2, t3, t4, kind]
__device__ __forceinline__ unsigned long long pkp_now() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
    return t;
}
__device__ __forceinline__ unsigned pkp_smid() {
    unsigned r;
    asm volatile("mov.u32 %0, %smid;" : "=r"(r));
    return r;
}

__global__ void __launch_bounds__(256, 1) attn_pkp_kernel(
    const bf16* __restrict__ q, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc, AttnShape s,
    PattnScratch ps, const int* __restrict__ pos, int m, float* __restrict__ work, int nwin) {
    extern __shared__ __align__(128) uint4 sm[];
    constexpr int kRows = 128, kKeys = 64, NT = 256, NJ = 8;
    __shared__ float s_sq[kRows];
    __shared__ int s_item;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int p0 = pos[0], W = ps.w;
    const int QT = (m + kRows - 1) / kRows, S = s.pf_splits;
    const int nQ = ps.qf ? QT * s.nq : 0, nC = s.nkv * (W / kPkpConvRows), nA = QT * s.nq * S;
    // CONV(w + 1) sits after the first cpos of ATTN(w)'s items, so it runs beside window w's attention
    const int cpos = min(nA, max(0, (int)((long long)nA * s_pkp_cpos / 100)));
    const int total = nQ + nC + (nwin - 1) * (nA + nC) + nA;
    int* ctr = ps.ctr;
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(sm);

    // Q of (tile qt, head h) -> int8 fragments qf (as attn_pf8_kernel<true>), row scales in s_sq
    auto quant_q = [&](int qt, int h, uint32_t (&qf)[D / 32][4]) {
        const int q0 = qt * kRows, G = min(kRows, m - q0);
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
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < D / 32; kk++) {
            const int r = warp * 16 + (lane & 15), ch = kk * 2 + (lane >> 4);
            ldsm_x4(qf[kk], &sm[r * 16 + (ch ^ (r & 7))]);
        }
        __syncthreads();
    };

    if (tid == 0) s_item = atomicAdd(ctr + kPkpCtrNext, 1);
    if (g_pkp_diag && tid == 0) atomicAdd((int*)g_pkp_diag + 2000, 1), g_pkp_diag[2002 + blockIdx.x] = 1;
    if (g_pkp_diag && tid == 0 && blockIdx.x == 0)
        g_pkp_diag[1990] = m, g_pkp_diag[1991] = p0, g_pkp_diag[1992] = nwin, g_pkp_diag[1993] = S, g_pkp_diag[1994] = W,
        g_pkp_diag[1995] = total, g_pkp_diag[1996] = nQ, g_pkp_diag[1997] = nC, g_pkp_diag[1998] = nA;
    // (thread 0) deferred slot release: the flag store of the last ATTN item waits for its partial's stores to
    // drain (fence) - done later (in the next item, before any wait that could depend on it) so the drain
    // overlaps work
    int* rel_p = nullptr;
    int rel_v = 0;
    auto release = [&]() {
        if (rel_p) {
            __threadfence();
            pkp_st_rel(rel_p, rel_v);
            rel_p = nullptr;
        }
    };
    int conv_ok = -1;     // (thread 0) window whose CONV items are known complete
    bool q_ok = nQ == 0;  // (thread 0) QPREP items known complete
    for (;;) {
        __syncthreads();
        const int it = s_item;
        __syncthreads();
        if (it >= total) {
            if (tid == 0) release();
            if (g_pkp_diag && tid == 0) atomicAdd((int*)g_pkp_diag + 2001, 1), g_pkp_diag[2002 + blockIdx.x] = 0;
            break;
        }
        if (g_pkp_diag && tid == 0) g_pkp_diag[3000 + blockIdx.x] = it;
#ifndef QE_PKP_PREGRAB
#define QE_PKP_PREGRAB 0
#endif
        int nxt = 0;  // (thread 0) the next item (QE_PKP_PREGRAB: taken now, the atomic's latency under this item)
        if (QE_PKP_PREGRAB && tid == 0) nxt = atomicAdd(ctr + kPkpCtrNext, 1);
        unsigned long long* tr = (g_pkp_trace && tid == 0 && it < 65536) ? g_pkp_trace + (size_t)it * 16 : nullptr;
        if (tr) { for (int z = 0; z < 16; z++) tr[z] = 0; tr[0] = it, tr[1] = pkp_smid(), tr[2] = pkp_now(); }
        if (it < nQ) {  // ---- QPREP
            const int qt = it % QT, h = it / QT;
            uint32_t qf[D / 32][4];
            quant_q(qt, h, qf);
            uint4* dst = ps.qf + ((size_t)(qt * s.nq + h) * 8 + warp) * (D / 32) * 32;
#pragma unroll
            for (int kk = 0; kk < D / 32; kk++) dst[kk * 32 + lane] = make_uint4(qf[kk][0], qf[kk][1], qf[kk][2], qf[kk][3]);
            if (tid < kRows) ps.qsq[(size_t)(qt * s.nq + h) * kRows + tid] = s_sq[tid];
            __syncthreads();
            if (tid == 0) {
                __threadfence();
                atomicAdd(ctr + kPkpCtrQ, 1);
            }
            if (tr) tr[6] = pkp_now(), tr[7] = 1;
            if (tid == 0) {
                release();
                s_item = QE_PKP_PREGRAB ? nxt : atomicAdd(ctr + kPkpCtrNext, 1);
            }
            continue;
        }
        int wi, j;  // j < nC: CONV(wi, j), else ATTN(wi, j - nC)
        {
            const int rr = it - nQ;
            if (rr < nC) {
                wi = 0, j = rr;
            } else {
                const int r2 = rr - nC, wa = r2 / (nA + nC), ja = r2 % (nA + nC);
                if (wa >= nwin - 1) wi = nwin - 1, j = nC + (r2 - (nwin - 1) * (nA + nC));
                else if (ja < cpos) wi = wa, j = nC + ja;
                else if (ja < cpos + nC) wi = wa + 1, j = ja - cpos;
                else wi = wa, j = ja;
            }
        }
        const int b = wi & 1, w0 = wi * W;
        if (j < nC) {  // ---- CONV(wi): 128 rows of kv head j % nkv
            const int kv = j % s.nkv, rb = w0 + (j / s.nkv) * kPkpConvRows;
            const PosMap pm = s.kv_pm[kv];
            const int rows = min(pm_rank(pm, p0 + m), w0 + W), splitl = pm_rank(pm, s.split);
            if (rb < rows) {
                if (wi >= 2) {
                    if (tid == 0) pkp_wait_ge(ctr + kPkpCtrAttn + wi - 2, nA, 1000 + wi);
                    if (tr) tr[3] = pkp_now();
                    __syncthreads();
                }
                const size_t ho = head_rows(s, kv, s.max_t) * D, ho2 = head_rows(s, kv, s.split) * D;
                uint8_t* kq = ps.kq[b][kv];
                uint4* vh = ps.vh[b][kv];
                uint2* ksc = s.ksc + (size_t)kv * s.ksc_ld;
                constexpr int RW = kPkpConvRows / 8;  // rows per warp, all loads in flight at once
                uint2 kwa[RW], vwa[RW];
#pragma unroll
                for (int i = 0; i < RW; i++) {
                    const int r = min(rb + warp * RW + i, rows - 1);
                    const uint8_t* kr = r < splitl ? (const uint8_t*)s.kc2 + ho2 + (size_t)r * D : kc + ho + (size_t)(r - splitl) * D;
                    const uint8_t* vr = r < splitl ? (const uint8_t*)s.vc2 + ho2 + (size_t)r * D : vc + ho + (size_t)(r - splitl) * D;
                    kwa[i] = __ldg(reinterpret_cast<const uint2*>(kr) + lane);
                    vwa[i] = __ldg(reinterpret_cast<const uint2*>(vr) + lane);
                }
#pragma unroll
                for (int i = 0; i < RW; i++) {
                    const int r = rb + warp * RW + i;
                    if (r >= rows) break;
                    const uint2 kw = kwa[i], vw = vwa[i];
                    // per-key scale exactly as pattn_kscale_kernel
                    const uint32_t hm = h2_max(h2_max(kw.x & 0x007F007Fu, (kw.x >> 8) & 0x007F007Fu),
                                               h2_max(kw.y & 0x007F007Fu, (kw.y >> 8) & 0x007F007Fu));
                    int km = max((int)(hm & 0xFFFF), (int)(hm >> 16)) << 7;
#pragma unroll
                    for (int o2 = 1; o2 < 32; o2 <<= 1) km = max(km, __shfl_xor_sync(0xffffffffu, km, o2));
                    const float kmax = __half2float(__ushort_as_half((unsigned short)km));
                    const __half ih = __float2half_rn(kmax > 0.f ? fminf(127.f / kmax, 65504.f) : 0.f);
                    const __half2 ih2 = __halves2half2(ih, ih);
                    const uint32_t inv2 = *reinterpret_cast<const uint32_t*>(&ih2);
                    if (lane == 0) {
                        const float fi = __half2float(ih);
                        ksc[r] = make_uint2(inv2, __float_as_uint(fi > 0.f ? 1.f / fi : 0.f));
                    }
                    uint32_t e0, o0, e1, o1;
                    f8x4_to_f16(kw.x, e0, o0);
                    f8x4_to_f16(kw.y, e1, o1);
                    reinterpret_cast<uint2*>(kq + (size_t)(r - w0) * D)[lane] =
                        make_uint2(__byte_perm(h2_q8(e0, inv2), h2_q8(o0, inv2), 0x6240), __byte_perm(h2_q8(e1, inv2), h2_q8(o1, inv2), 0x6240));
                    f8x4_to_f16(vw.x, e0, o0);
                    f8x4_to_f16(vw.y, e1, o1);
                    vh[(size_t)(r - w0) * 32 + lane] = make_uint4(e0, o0, e1, o1);
                }
                __syncthreads();
            }
            if (tid == 0) {
                __threadfence();
                atomicAdd(ctr + kPkpCtrConv + wi, 1);
            }
            if (tr) tr[6] = pkp_now(), tr[7] = 2 | (wi << 8);
            if (tid == 0) {
                release();
                s_item = QE_PKP_PREGRAB ? nxt : atomicAdd(ctr + kPkpCtrNext, 1);
            }
            continue;
        }
        // ---- ATTN(wi)
        const int a = j - nC;
        const int qt = a % QT, sp = (a / QT) % S, hh = a / (QT * S);
        int h = 0;
        {
            int kvo[kMaxLocalKv];
            for (int jj = 0; jj < s.nkv; jj++) kvo[jj] = jj;
            for (int x = 1; x < s.nkv; x++)
                for (int y = x; y > 0; y--) {
                    const PosMap& px = s.kv_pm[kvo[y]];
                    const PosMap& py = s.kv_pm[kvo[y - 1]];
                    if ((long long)px.A * py.P > (long long)py.A * px.P) { const int tt = kvo[y]; kvo[y] = kvo[y - 1]; kvo[y - 1] = tt; }
                    else break;
                }
            int rem = hh;
            for (int jj = 0; jj < s.nkv; jj++) {
                const int kj = kvo[jj], n = s.kv_qe[kj] - s.kv_qb[kj];
                if (rem < n) { h = s.kv_qb[kj] + rem; break; }
                rem -= n;
            }
        }
        const int q0 = qt * kRows, kv = s.q2kv[h];
        const int G = min(kRows, m - q0);
        const PosMap pm = s.kv_pm[kv];
        const int kendb = pm_rank(pm, p0 + min(q0 + kRows, m));
        // split sp of window v: an even share of the window's rows of this kv head (64-key multiples);
        // midx = merges into the slot before this item (its non-empty items of earlier windows)
        const int krows = pm_rank(pm, p0 + m);
        auto wrange = [&](int v, int& b0, int& b1) {
            const int vr = min(W, krows - v * W);
            int ch = (max(vr, 0) + S - 1) / S;
            ch = (ch + kKeys - 1) / kKeys * kKeys;
            b0 = v * W + sp * ch;
            b1 = min(min(v * W + W, kendb), b0 + ch);
        };
        int kbeg, kend;
        wrange(wi, kbeg, kend);
        int midx = 0;
        for (int v = 0; v < wi; v++) {
            int b0, b1;
            wrange(v, b0, b1);
            midx += b0 < b1;
        }
        int* sflag = ctr + kPkpCtrSlot + (sp * s.nq + h) * QT + qt;
        auto pacc = [&](int row) { return work + (((size_t)sp * m + q0 + row) * s.nq + h) * 256; };
        auto pml = [&](int row) {
            return work + (size_t)S * m * s.nq * 256 + (((size_t)sp * m + q0 + row) * s.nq + h) * 2;
        };
        if (kbeg >= kend) {  // no keys here: window 0 marks the slot empty if no window has keys for it
            bool any = false;
            if (wi == 0)
                for (int v = 1; v < nwin && !any; v++) {
                    int b0, b1;
                    wrange(v, b0, b1);
                    any = b0 < b1;
                }
            if (wi == 0 && !any)
                for (int r = tid; r < G; r += NT) {
                    pml(r)[0] = -FLT_MAX;
                    pml(r)[1] = 0.f;
                }
            if (tid == 0) atomicAdd(ctr + kPkpCtrAttn + wi, 1);
            if (tr) tr[6] = pkp_now(), tr[7] = 4 | (wi << 8);
            if (tid == 0) {
                release();
                s_item = QE_PKP_PREGRAB ? nxt : atomicAdd(ctr + kPkpCtrNext, 1);
            }
            continue;
        }
        if (tid == 0) {
            if (conv_ok != wi) pkp_wait_ge(ctr + kPkpCtrConv + wi, nC, 2000 + wi), conv_ok = wi;
            if (!q_ok) pkp_wait_ge(ctr + kPkpCtrQ, nQ, 3000), q_ok = true;
        }
        if (tr) tr[3] = pkp_now();
        __syncthreads();
        uint32_t qf[D / 32][4];
        float sq0, sq1;
        const int r0 = warp * 16 + g;
        if (nQ) {
            const uint4* src = ps.qf + ((size_t)(qt * s.nq + h) * 8 + warp) * (D / 32) * 32;
#pragma unroll
            for (int kk = 0; kk < D / 32; kk++) {
                const uint4 v = __ldcg(src + kk * 32 + lane);
                qf[kk][0] = v.x; qf[kk][1] = v.y; qf[kk][2] = v.z; qf[kk][3] = v.w;
            }
            const float* qs = ps.qsq + (size_t)(qt * s.nq + h) * kRows;
            sq0 = __ldcg(qs + r0);
            sq1 = __ldcg(qs + r0 + 8);
        } else {
            quant_q(qt, h, qf);
            sq0 = s_sq[r0];
            sq1 = s_sq[r0 + 8];
        }

        const uint8_t* kqb = ps.kq[b][kv];
        const uint4* vhb = ps.vh[b][kv];
        const uint2* kscr = s.ksc + (size_t)kv * s.ksc_ld;
        const int cr = tid >> 4, cc = tid & 15, vr = tid >> 5, vcl = tid & 31;
        const int wsw8 = cr * 16 + (cc ^ (cr & 7));
        const int ntiles = (kend - kbeg + kKeys - 1) / kKeys;
        if (g_pkp_diag && tid == 0) g_pkp_diag[3100 + blockIdx.x] = kbeg, g_pkp_diag[3200 + blockIdx.x] = kend, g_pkp_diag[3300 + blockIdx.x] = midx;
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
                cp_async16m(kb + 1024 + sw(r, vcl), vhb + (size_t)(min(key, kend - 1) - w0) * 32 + vcl, key < kend);
            }
            if (tid < kKeys) {
                const float skq = __uint_as_float(__ldcg(&kscr[min(k0 + tid, kend - 1)].y));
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
        for (int jj = 0; jj < 32; jj++) o[jj][0] = o[jj][1] = o[jj][2] = o[jj][3] = 0.f;
        float mx[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
        const int qpos0 = p0 + q0 + min(r0, G - 1), qpos1 = p0 + q0 + min(r0 + 8, G - 1);
        const int rl0 = pm_rank(pm, p0 + q0);
        const float vscale = s.vs * 256.f;
        constexpr uint32_t kOnes = 0x3C003C00u;

        for (int tile = 0; tile < ntiles; tile++) {
            const int k0 = kbeg + tile * kKeys, bb2 = tile & 1;
            cp_wait<0>();
            __syncthreads();  // tile ready everywhere; tile - 1's buffer free
            if (tile + 1 < ntiles) load(tile + 1, bb2 ^ 1);
            cp_commit();
            if (tile == 1 && tid == 0) release();
            const unsigned bo = (unsigned)(bb2 * kPKBuf * 16);
            uint32_t si[NJ][4];
#pragma unroll
            for (int jj = 0; jj < NJ; jj++) si[jj][0] = si[jj][1] = si[jj][2] = si[jj][3] = 0x4B400000u;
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
            const float4* skp = reinterpret_cast<const float4*>(sm + kPKSK) + bb2 * (kKeys / 2);
#pragma unroll
            for (int jj = 0; jj < NJ; jj++) {
                const float4 k4 = skp[jj * 4 + t];
                sf[jj][0] = fmaf(__uint_as_float(si[jj][0]), k4.x, k4.y);
                sf[jj][1] = fmaf(__uint_as_float(si[jj][1]), k4.z, k4.w);
                sf[jj][2] = fmaf(__uint_as_float(si[jj][2]), k4.x, k4.y);
                sf[jj][3] = fmaf(__uint_as_float(si[jj][3]), k4.z, k4.w);
            }
            if (k0 + kKeys > min(kend, rl0)) {
#pragma unroll
                for (int jj = 0; jj < NJ; jj++)
#pragma unroll
                    for (int e = 0; e < 4; e++) {
                        const int key = k0 + jj * 8 + 2 * t + (e & 1);
                        if (key >= kend || pm_unrank(pm, key) > ((e < 2) ? qpos0 : qpos1)) sf[jj][e] = -INFINITY;
                    }
            }
            uint32_t sc[NJ][2];
            float alpha[2];
#pragma unroll
            for (int r = 0; r < 2; r++) {
                float tmax = -INFINITY;
#pragma unroll
                for (int jj = 0; jj < NJ; jj++) tmax = fmaxf(tmax, fmaxf(sf[jj][2 * r], sf[jj][2 * r + 1]));
                tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
                tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
                const float qs = r ? sq1 : sq0;
                const float nm = fmaxf(mx[r], tmax * qs);
                alpha[r] = mx[r] == -INFINITY ? 0.f : exp2f(mx[r] - nm);
                mx[r] = nm;
                const float mm = nm == -INFINITY ? 0.f : nm;
#pragma unroll
                for (int jj = 0; jj < NJ; jj++)
                    sc[jj][r] = pack_f16(exp2f(fmaf(sf[jj][2 * r], qs, -mm)), exp2f(fmaf(sf[jj][2 * r + 1], qs, -mm)));
            }
            {  // row sums of P in fp16 over 32 keys (as P V), the halves added in fp32 (QE_PKP_L32=0: over 64 keys)
                uint32_t cl[2] = {0u, 0u}, dl[2] = {0u, 0u};
#pragma unroll
                for (int ks = 0; ks < 4; ks++) {
                    const uint32_t af[4] = {sc[2 * ks][0], sc[2 * ks][1], sc[2 * ks + 1][0], sc[2 * ks + 1][1]};
                    if (QE_PKP_L32 && ks >= 2) mma_hacc(dl, af, kOnes, kOnes);
                    else mma_hacc(cl, af, kOnes, kOnes);
                }
                l[0] = l[0] * alpha[0] + (__low2float(*reinterpret_cast<__half2*>(&cl[0])) + __low2float(*reinterpret_cast<__half2*>(&dl[0])));
                l[1] = l[1] * alpha[1] + (__low2float(*reinterpret_cast<__half2*>(&cl[1])) + __low2float(*reinterpret_cast<__half2*>(&dl[1])));
            }
#pragma unroll
            for (int jp = 0; jp < 16; jp++) {
                uint32_t c0[2] = {0u, 0u}, c1[2] = {0u, 0u}, d0[2] = {0u, 0u}, d1[2] = {0u, 0u};
#pragma unroll
                for (int ks = 0; ks < 4; ks++) {
                    const uint32_t af[4] = {sc[2 * ks][0], sc[2 * ks][1], sc[2 * ks + 1][0], sc[2 * ks + 1][1]};
                    uint32_t bb[4];
                    ldsm_x4ta(bb, vq4[jp & 3] + bo + ks * 8192 + (jp >> 2) * 128);
                    if (ks >= 2) {
                        mma_hacc(d0, af, bb[0], bb[1]);
                        mma_hacc(d1, af, bb[2], bb[3]);
                    } else {
                        mma_hacc(c0, af, bb[0], bb[1]);
                        mma_hacc(c1, af, bb[2], bb[3]);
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
        __syncthreads();  // every read of the window buffer done (and smem free for the next item)
        if (tid == 0) {
            release();  // (ntiles == 1)
            if (tr) tr[4] = pkp_now();
            atomicAdd(ctr + kPkpCtrAttn + wi, 1);
            if (midx > 0) pkp_wait_ge(sflag, midx, 4000 + wi);  // the slot holds the earlier windows' merges
            if (tr) tr[5] = pkp_now();
        }
        __syncthreads();

        // ---- partial of this window: window 0 writes, later windows merge into the slot (in window order).
        // The slot's old rows are staged in smem with cp.async (64 rows per phase, all copies in flight):
        // register loads of them were latency-bound (~40 us per item at 16K windows).
        const bool odd = t & 1;
        const int dbase = 4 * (t >> 1) + (odd ? 2 : 0);
        constexpr int kStLd = 264;  // staged row stride in floats (1 KB + 32 B: rows on different banks)
        float* stage = reinterpret_cast<float*>(sm);
        for (int ph = 0; ph < 2; ph++) {
            if (midx > 0) {
#pragma unroll
                for (int i = 0; i < 16; i++) {
                    const int c = tid + NT * i, row = c >> 6, col = c & 63, gr = 64 * ph + row;
                    cp_async16m(stage + row * kStLd + col * 4, pacc(min(gr, G - 1)) + col * 4, gr < G);
                }
                cp_commit();
                cp_wait<0>();
            }
            __syncthreads();  // staged rows ready (and the previous phase's stores read out of smem)
            if (tr) tr[8 + 3 * ph] = pkp_now();
            if ((warp >> 2) == ph) {
#pragma unroll
                for (int r = 0; r < 2; r++) {
                    const int row = r0 + 8 * r;
                    float v[32][2];
#pragma unroll
                    for (int jj = 0; jj < 32; jj++) {
                        const float x0 = o[jj][2 * r], x1 = o[jj][2 * r + 1];
                        const float rcv = __shfl_xor_sync(0xffffffffu, odd ? x0 : x1, 1);
                        v[jj][0] = odd ? rcv : x0;
                        v[jj][1] = odd ? x1 : rcv;
                    }
                    // lanes of rows >= G (G % 8 != 0) skip: the warp sync below names only the others
                    const unsigned live = __ballot_sync(0xffffffffu, row < G);
                    if (row >= G) continue;
                    const float mn = mx[r] == -INFINITY ? -FLT_MAX : mx[r] * 0.6931471805599453f, ln = l[r];
                    float fo = 0.f, fn = 1.f, mo = -FLT_MAX, lo = 0.f;
                    if (midx > 0) {
                        mo = __ldcg(pml(row));
                        lo = __ldcg(pml(row) + 1);
                        const float M = fmaxf(mo, mn);
                        fo = (mo == -FLT_MAX || lo == 0.f) ? 0.f : __expf(mo - M);
                        fn = (mn == -FLT_MAX || ln == 0.f) ? 0.f : __expf(mn - M);
                    }
                    float* so = stage + (row - 64 * ph) * kStLd + dbase;
#pragma unroll
                    for (int jj = 0; jj < 32; jj++) {
                        float2 nv = make_float2(v[jj][0] * vscale * fn, v[jj][1] * vscale * fn);
                        if (midx > 0 && fo != 0.f) {
                            const float2 ov = *reinterpret_cast<const float2*>(so + jj * 8);
                            nv.x += ov.x * fo;
                            nv.y += ov.y * fo;
                        }
                        *reinterpret_cast<float2*>(so + jj * 8) = nv;
                    }
                    __syncwarp(live);  // the row's lanes read the old (m, l) before lane t == 0 overwrites it
                    if (t == 0) {
                        if (midx == 0) {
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
            __syncthreads();  // merged rows in smem -> coalesced 16-byte stores
            if (tr) tr[9 + 3 * ph] = pkp_now();
#pragma unroll
            for (int i = 0; i < 16; i++) {
                const int c = tid + NT * i, row = c >> 6, col = c & 63, gr = 64 * ph + row;
                if (gr < G) *reinterpret_cast<uint4*>(pacc(gr) + col * 4) = *reinterpret_cast<const uint4*>(stage + row * kStLd + col * 4);
            }
            if (tr) tr[10 + 3 * ph] = pkp_now();
        }
        __syncthreads();
        if (tid == 0) rel_p = sflag, rel_v = midx + 1;
        if (tr) tr[6] = pkp_now(), tr[7] = 3 | (wi << 8) | (ntiles << 16);
        if (tid == 0) s_item = QE_PKP_PREGRAB ? nxt : atomicAdd(ctr + kPkpCtrNext, 1);
    }
}

}  // namespace
__global__ void qe_mhz_kernel(unsigned long long* out) {
    unsigned long long t0, t1;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t0));
    const long long c0 = clock64();
    while (clock64() - c0 < 2000000) {}
    const long long c1 = clock64();
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t1));
    out[0] = (unsigned long long)(c1 - c0);
    out[1] = t1 - t0;
}
// bench: SM clock (MHz) over ~1 ms of spinning
double qe_sm_mhz_dev() {
    unsigned long long* d;
    unsigned long long h[2];
    CUDA_CHECK(cudaMalloc(&d, 16));
    qe_mhz_kernel<<<1, 1>>>(d);
    CUDA_CHECK(cudaMemcpy(h, d, 16, cudaMemcpyDeviceToHost));
    cudaFree(d);
    return (double)h[0] / (double)h[1] * 1e3;
}
// bench only: per-item trace of attn_pkp_kernel into buf (8 x u64 per queue item, null: off)
void qe_pkp_trace(unsigned long long* buf) { CUDA_CHECK(cudaMemcpyToSymbol(g_pkp_trace, &buf, sizeof(buf))); }
