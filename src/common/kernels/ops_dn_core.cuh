// Shared ops kernels (27B, Flash-Next / Qwen4, GLM): DeltaNet decode recurrence. Lines 1488-2194 of ops.cu before the shared-kernels split.
// Holds: dn_core2 / dn_core3 / dn_core4 kernels and launches, their seg forms.
// Piece of ops.cu, included there at file scope in the old order; not a standalone file.
// ---- dn_core2: decode recurrence (m <= kPendRows rows, optional deferred-commit rows) with the
// row inputs staged in shared memory and L lanes per value column (128 / L k entries per lane in
// 128 / L / 16 chains of 16). Every chain is one old 16-entry lane of dn_core_dev; chains combine
// in the old butterfly order (distance 1, 2, 4 over the old lanes: in-lane first, then shuffles),
// so the arithmetic is bit identical to dn_core_dev / dn_replay_kernel. Block 128 threads =
// 128 / L value columns; grid (nv, L[, nseg]).
template <int L>
struct DnCore2 {
    static constexpr int KPL = 128 / L, NC = KPL / 16, COLS = 128 / L;
    // shared layout: own rows [m][k 128 | q 128 | v COLS | dec | beta], pending [kPendRows][k | v | dec | beta]
    static constexpr int OWN = 256 + COLS + 4, PND = 128 + COLS + 4;  // (16-B aligned rows)
    static size_t smem(int m, int pcap) { return (size_t)(m * OWN + pcap * PND) * 4; }
};

template <int NC>
__device__ __forceinline__ float dn_tree(float (&p)[NC]) {
#pragma unroll
    for (int w = 1; w < NC; w *= 2)
#pragma unroll
        for (int c = 0; c < NC; c += 2 * w) p[c] = p[c] + p[c + w];
    return p[0];
}

template <int L>
__device__ __forceinline__ float dn_lanes(float x) {
#pragma unroll
    for (int d = 1; d < L; d *= 2) x += __shfl_xor_sync(0xffffffffu, x, d);
    return x;
}

template <int L>
__device__ __forceinline__ void dn_core2_dev(const float* __restrict__ cv, int ch, const DeltaShape& s,
                                             const float* __restrict__ qk, const float* __restrict__ gb,
                                             float* __restrict__ S, size_t slot_floats,
                                             const int* __restrict__ curp, int m, bool write_all,
                                             float* __restrict__ o, int slot_off,
                                             const int* __restrict__ pendp, const float* __restrict__ pend) {
    using C = DnCore2<L>;
    constexpr int KPL = C::KPL, NC = C::NC, COLS = C::COLS;
    extern __shared__ float dsm[];
    float* own = dsm;
    float* pnd = dsm + m * C::OWN;
    const int h = blockIdx.x, vb = blockIdx.y, t = threadIdx.x;
    const int col = t / L, j = t % L;
    const int vcol = vb * COLS + col;
    const int kh = s.v2k[h];
    const int cur = (*curp + slot_off) % kStateSlots;
    const size_t off = ((size_t)h * 128 + vcol) * 128 + j * KPL;
    const float* sp = S + (size_t)cur * slot_floats + off;
    float st[KPL];
#pragma unroll
    for (int i = 0; i < KPL; i += 4) {
        const float4 v = *reinterpret_cast<const float4*>(sp + i);
        st[i] = v.x; st[i + 1] = v.y; st[i + 2] = v.z; st[i + 3] = v.w;
    }
    const int np = pendp ? *pendp : 0;
    const size_t qk_row = (size_t)2 * s.nk * 128;
    // stage the rows: every load of a batch of 8 rows is issued before the shared stores
    // (128 threads: one k and one q entry each; threads < COLS + 2 one of v / decay / beta)
    const int xo = t < COLS ? 2 * s.nk * 128 + h * 128 + vb * COLS + t : t == COLS ? h : s.nv + h;
    const bool xs = t < COLS + 2;
    const float* xb = t < COLS ? cv : gb;
    const size_t xr = t < COLS ? (size_t)ch : (size_t)2 * s.nv;
    {
        float a[kPendRows], b[kPendRows], c[kPendRows];
#pragma unroll
        for (int mi = 0; mi < kPendRows; mi++)
            if (mi < m) {
                const float* qr = qk + mi * qk_row + kh * 128;
                a[mi] = qr[s.nk * 128 + t];
                b[mi] = qr[t];
                c[mi] = xs ? xb[mi * xr + xo] : 0.f;
            }
#pragma unroll
        for (int mi = 0; mi < kPendRows; mi++)
            if (mi < m) {
                float* r = own + mi * C::OWN;
                r[t] = a[mi];
                r[128 + t] = b[mi];
                if (xs) r[256 + (t < COLS ? t : t == COLS ? COLS : COLS + 1)] = c[mi];
            }
    }
    const int prf = dn_pend_row_floats(s);
    const int po_ = t < COLS ? s.nk * 128 + h * 128 + vb * COLS + t
                  : t == COLS ? s.nk * 128 + s.nv * 128 + h : s.nk * 128 + s.nv * 128 + s.nv + h;
    for (int m0 = 0; m0 < np; m0 += kPendRows) {
        float a[kPendRows], c[kPendRows];
#pragma unroll
        for (int i = 0; i < kPendRows; i++)
            if (m0 + i < np) {
                const float* pr = pend + (size_t)(m0 + i) * prf;
                a[i] = pr[kh * 128 + t];
                c[i] = xs ? pr[po_] : 0.f;
            }
#pragma unroll
        for (int i = 0; i < kPendRows; i++)
            if (m0 + i < np) {
                float* r = pnd + (m0 + i) * C::PND;
                r[t] = a[i];
                if (xs) r[128 + (t < COLS ? t : t == COLS ? COLS : COLS + 1)] = c[i];
            }
    }
    __syncthreads();
    // one token: st = dec * st; delta = (v - st.k) * beta; st += k delta; returns st.q (if q)
    auto step = [&](const float* kr, float v, float dec, float beta, const float* qr) {
        float p[NC];
#pragma unroll
        for (int c = 0; c < NC; c++) {
            p[c] = 0.f;
#pragma unroll
            for (int i = 0; i < 16; i += 4) {
                const float4 k4 = *reinterpret_cast<const float4*>(kr + j * KPL + c * 16 + i);
                const float kk[4] = {k4.x, k4.y, k4.z, k4.w};
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    st[c * 16 + i + e] *= dec;
                    p[c] += st[c * 16 + i + e] * kk[e];
                }
            }
        }
        const float part = dn_lanes<L>(dn_tree<NC>(p));
        const float delta = (v - part) * beta;
        float po[NC];
#pragma unroll
        for (int c = 0; c < NC; c++) {
            po[c] = 0.f;
#pragma unroll
            for (int i = 0; i < 16; i += 4) {
                const float4 k4 = *reinterpret_cast<const float4*>(kr + j * KPL + c * 16 + i);
                const float kk[4] = {k4.x, k4.y, k4.z, k4.w};
                float qq[4] = {0.f, 0.f, 0.f, 0.f};
                if (qr) {
                    const float4 q4 = *reinterpret_cast<const float4*>(qr + j * KPL + c * 16 + i);
                    qq[0] = q4.x; qq[1] = q4.y; qq[2] = q4.z; qq[3] = q4.w;
                }
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    st[c * 16 + i + e] += kk[e] * delta;
                    if (qr) po[c] += st[c * 16 + i + e] * qq[e];
                }
            }
        }
        if (!qr) return 0.f;
        return dn_lanes<L>(dn_tree<NC>(po));
    };
    if (np > 0) {  // deferred commit: the previous step's accepted rows, then the state is written
        for (int mi = 0; mi < np; mi++) {
            const float* r = pnd + mi * C::PND;
            step(r, r[128 + col], r[128 + COLS], r[129 + COLS], nullptr);
        }
        if (write_all && np >= dn_lazy_of(s, m)) {
            float* dp = S + (size_t)(cur ^ 1) * slot_floats + off;
#pragma unroll
            for (int i = 0; i < KPL; i += 4)
                *reinterpret_cast<float4*>(dp + i) = make_float4(st[i], st[i + 1], st[i + 2], st[i + 3]);
        }
    }
    for (int mi = 0; mi < m; mi++) {
        const float* r = own + mi * C::OWN;
        const float po = step(r, r[256 + col], r[256 + COLS], r[257 + COLS], r + 128);
        if (j == 0) o[((size_t)mi * s.nv + h) * 128 + vcol] = po;
    }
    if (!write_all) {
        float* dp = S + (size_t)((cur + m) % kStateSlots) * slot_floats + off;
#pragma unroll
        for (int i = 0; i < KPL; i += 4)
            *reinterpret_cast<float4*>(dp + i) = make_float4(st[i], st[i + 1], st[i + 2], st[i + 3]);
    }
}

template <int L>
__global__ void __launch_bounds__(128) dn_core2_kernel(const float* __restrict__ cv, int ch, DeltaShape s,
                                                       const float* __restrict__ qk, const float* __restrict__ gb,
                                                       float* __restrict__ S, size_t slot_floats,
                                                       const int* __restrict__ curp, int m, bool write_all,
                                                       float* __restrict__ o, int slot_off,
                                                       const int* __restrict__ pendp, const float* __restrict__ pend) { QE_IDLE_PROBE_SITE;
    dn_core2_dev<L>(cv, ch, s, qk, gb, S, slot_floats, curp, m, write_all, o, slot_off, pendp, pend);
}

template <int L>
__global__ void __launch_bounds__(128) dn_core2_seg_kernel(DnSegs g, const float* __restrict__ cv, int ch,
                                                           DeltaShape s, const float* __restrict__ qk,
                                                           const float* __restrict__ gb, size_t slot_floats,
                                                           float* __restrict__ o) { QE_IDLE_PROBE_SITE;
    const int z = blockIdx.z, r0 = g.r0[z];
    dn_core2_dev<L>(cv + (size_t)r0 * ch, ch, s, qk + (size_t)r0 * 2 * s.nk * 128, gb + (size_t)r0 * 2 * s.nv,
                    g.S[z], slot_floats, g.cur[z], g.m[z], !g.fin[z], o + (size_t)r0 * s.nv * 128, 0,
                    g.pn[z], g.pend[z]);
}
// QE_DN_CORE2 = lanes per value column (8, 4, 2; 1 = auto: 2 lanes for one sequence, 8 + the
// pipelined dn_core3 for a batch; 0 = dn_core_dev: neither won). All bit identical.
// Batched steps take dn_core4_seg first since [q27-dn-core3-pad] (QE_DN_CPT=0: this chain).
static int g_dn_core2 = -1;
void dn_core2_set(int lanes) { g_dn_core2 = lanes; }
// (tests, rel136_fixes_review L2) the core variant the last dn_core_only / dn_core_seg call launched: 0 the reference kernel
// (dn_core_kernel / dn_core_seg_kernel), 1 / 2 dn_core3 dense / padded, 2..6 the single-sequence dn_core4 CPT variant,
// 12..15 the batched dn_core4_seg variant (10 + CPT code), 100 + lanes dn_core2. Host-side, set at launch (capture) time.
static std::atomic<int> g_dn_ran{-1};
int dn_core_ran() { return g_dn_ran.load(std::memory_order_relaxed); }
static int g_dn_single_cpt = -1;  // [q27-dn-core4-1card] test override of the single-sequence CPT (-1: env / rule)
void dn_single_cpt_set(int cpt) { g_dn_single_cpt = cpt; }
static bool g_dn_core2_forced() { static const bool f = env_int("QE_DN_CORE2_SINGLE", 0) != 0; return f; }
static int dn_core2_lanes(int nseg) {
    if (g_dn_core2 < 0) g_dn_core2 = env_int("QE_DN_CORE2", 0);
    return g_dn_core2 == 1 ? (nseg == 1 ? 2 : 8) : g_dn_core2;
}

template <int L>
static void dn_core2_launch(const float* cv, int ch, const DeltaShape& s, const float* qk, const float* gb,
                            float* S, size_t slot_floats, const int* cur, int m, bool write_all, float* o,
                            int slot_off, const int* pn, const float* pend, cudaStream_t st) {
    dn_core2_kernel<L><<<dim3(s.nv, L), 128, DnCore2<L>::smem(m, dn_pcap(s)), st>>>(cv, ch, s, qk, gb, S, slot_floats, cur, m,
                                                                        write_all, o, slot_off, pn, pend);
}

// true when the dn_core2 kernel took the call
static bool dn_core2(const float* cv, int ch, const DeltaShape& s, const float* qk, const float* gb, float* S,
                     size_t slot_floats, const int* cur, int m, bool write_all, float* o, int slot_off,
                     const int* pn, const float* pend, cudaStream_t st) {
    if (m > kPendRows) return false;
    // single-sequence passes: off unless forced (QE_DN_CORE2_SINGLE=1). Bit identical in every
    // kernel test (plain / spec / pending), yet with it on
    // test_shared_prefix's alone-from-scratch agent 1 diverges after 20 tokens - unexplained,
    // (1 = spec and plain, 2 = spec only, 3 = plain only)
    static const int single = env_int("QE_DN_CORE2_SINGLE", 0);
    if (!single || (single == 2 && !write_all) || (single == 3 && write_all)) return false;
    const int ln = dn_core2_lanes(1);
    if (ln == 8 || ln == 4 || ln == 2) g_dn_ran.store(100 + ln, std::memory_order_relaxed);
    switch (ln) {
    case 8: dn_core2_launch<8>(cv, ch, s, qk, gb, S, slot_floats, cur, m, write_all, o, slot_off, pn, pend, st); return true;
    case 4: dn_core2_launch<4>(cv, ch, s, qk, gb, S, slot_floats, cur, m, write_all, o, slot_off, pn, pend, st); return true;
    case 2: dn_core2_launch<2>(cv, ch, s, qk, gb, S, slot_floats, cur, m, write_all, o, slot_off, pn, pend, st); return true;
    default: return false;
    }
}

static bool dn_core2_seg(const DnSegs& g, const float* cv, int ch, const DeltaShape& s, const float* qk,
                         const float* gb, size_t slot_floats, float* o, cudaStream_t st) {
    int mx = 1;
    for (int i = 0; i < g.n; i++) mx = std::max(mx, g.m[i]);
    if (mx > kPendRows) return false;
    const int ln = dn_core2_lanes(g.n);
    if (ln == 8 || ln == 4 || ln == 2) g_dn_ran.store(100 + ln, std::memory_order_relaxed);
    switch (ln) {
    case 8: dn_core2_seg_kernel<8><<<dim3(s.nv, 8, g.n), 128, DnCore2<8>::smem(mx, dn_pcap(s)), st>>>(g, cv, ch, s, qk, gb, slot_floats, o); return true;
    case 4: dn_core2_seg_kernel<4><<<dim3(s.nv, 4, g.n), 128, DnCore2<4>::smem(mx, dn_pcap(s)), st>>>(g, cv, ch, s, qk, gb, slot_floats, o); return true;
    case 2: dn_core2_seg_kernel<2><<<dim3(s.nv, 2, g.n), 128, DnCore2<2>::smem(mx, dn_pcap(s)), st>>>(g, cv, ch, s, qk, gb, slot_floats, o); return true;
    default: return false;
    }
}

// ---- dn_core3: batched decode recurrence as a persistent, software-pipelined kernel. A tile is
// (sequence, v head, 16 value columns) with the thread mapping of dn_core_dev (8 lanes of 16 k
// entries per column, same arithmetic: bit identical). Each block walks tiles b, b + G, ...; while
// it computes one tile, the next tile's state (registers) and row inputs (cp.async into the other
// shared buffer) are already in flight, so DRAM keeps streaming during the token loop instead of
// idling between the load and compute phases of a wave.
__device__ __forceinline__ void cpa4(float* sdst, const float* gsrc) {
    const unsigned sa = (unsigned)__cvta_generic_to_shared(sdst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(sa), "l"(gsrc));
}
__device__ __forceinline__ void cpa_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cpa_wait1() { asm volatile("cp.async.wait_group 1;\n" ::); }

// KS: shared-memory stride of a lane's 16 k / q entries (16 dense; 20: [q27-dn-core3-pad] no 4-way bank conflict on the
// 128-bit loads; same values, same order)
template <int KS = 16>
struct DnCore3 {
    static constexpr int KR = 8 * KS;
    static constexpr int OWN = 2 * KR + 16 + 4, PND = KR + 16 + 4;  // (KS 16: as DnCore2<8>)
    __host__ __device__ static int buf_floats(int mx, int pcap) { return mx * OWN + pcap * PND; }
    static __host__ __device__ constexpr int kx(int e) { return (e >> 4) * KS + (e & 15); }
};

template <int KS>
__global__ void __launch_bounds__(128) dn_core3_kernel(DnSegs g, const float* __restrict__ cv, int ch,
                                                       DeltaShape s, const float* __restrict__ qk,
                                                       const float* __restrict__ gb, size_t slot_floats,
                                                       float* __restrict__ o, int mx, int ntiles) { QE_IDLE_PROBE_SITE;
    using C3 = DnCore3<KS>;
    extern __shared__ float dsm[];
    const int bf = C3::buf_floats(mx, dn_pcap(s));
    const int t = threadIdx.x, col = t >> 3, j = t & 7;
    const int G = gridDim.x;
    const size_t qk_row = (size_t)2 * s.nk * 128;
    const int prf = dn_pend_row_floats(s);
    // per-tile scalars (seq, head, column block, rows, pending, slot)
    auto tz = [&](int tau) { return tau / (s.nv * 8); };
    auto prefetch = [&](int tau, int np, float* B) {
        const int z = tz(tau), h = (tau >> 3) % s.nv, vb = tau & 7, kh = s.v2k[h];
        const int m = g.m[z], r0 = g.r0[z];
        float* own = B;
        float* pnd = B + mx * C3::OWN;
        for (int mi = 0; mi < m; mi++) {
            float* r = own + mi * C3::OWN;
            const float* qr = qk + (size_t)(r0 + mi) * qk_row + kh * 128;
            cpa4(r + C3::kx(t), qr + s.nk * 128 + t);
            cpa4(r + C3::KR + C3::kx(t), qr + t);
            if (t < 16) cpa4(r + 2 * C3::KR + t, cv + (size_t)(r0 + mi) * ch + 2 * s.nk * 128 + h * 128 + vb * 16 + t);
            else if (t < 18) cpa4(r + 2 * C3::KR + t, gb + (size_t)(r0 + mi) * 2 * s.nv + (t - 16) * s.nv + h);
        }
        for (int mi = 0; mi < np; mi++) {
            float* r = pnd + mi * C3::PND;
            const float* pr = g.pend[z] + (size_t)mi * prf;
            cpa4(r + C3::kx(t), pr + kh * 128 + t);
            if (t < 16) cpa4(r + C3::KR + t, pr + s.nk * 128 + h * 128 + vb * 16 + t);
            else if (t < 18) cpa4(r + C3::KR + t, pr + s.nk * 128 + s.nv * 128 + (t - 16) * s.nv + h);
        }
    };
    auto off_of = [&](int tau) {
        const int h = (tau >> 3) % s.nv, vb = tau & 7;
        return ((size_t)h * 128 + vb * 16 + col) * 128 + j * 16;
    };
    auto load_st = [&](int tau, int cur, float* st) {
        const float* sp = g.S[tz(tau)] + (size_t)cur * slot_floats + off_of(tau);
#pragma unroll
        for (int i = 0; i < 16; i += 4) {
            const float4 v = *reinterpret_cast<const float4*>(sp + i);
            st[i] = v.x; st[i + 1] = v.y; st[i + 2] = v.z; st[i + 3] = v.w;
        }
    };
    auto scal = [&](int tau, int& np, int& cur) {
        if (tau < ntiles) {
            const int z = tz(tau);
            np = g.pn[z] ? *g.pn[z] : 0;
            cur = *g.cur[z];
        }
    };
    int tau = blockIdx.x;
    if (tau >= ntiles) return;
    int np_c = 0, cur_c = 0, np_n = 0, cur_n = 0, np_nn = 0, cur_nn = 0;
    scal(tau, np_c, cur_c);
    float st[16], nst[16];
    load_st(tau, cur_c, st);
    prefetch(tau, np_c, dsm);
    cpa_commit();
    scal(tau + G, np_n, cur_n);
    int cb = 0;
    for (; tau < ntiles; tau += G) {
        const int tn = tau + G;
        if (tn < ntiles) {
            load_st(tn, cur_n, nst);
            prefetch(tn, np_n, dsm + (cb ^ 1) * bf);
        }
        cpa_commit();
        scal(tn + G, np_nn, cur_nn);
        cpa_wait1();
        __syncthreads();
        {  // tile tau
            const int z = tz(tau), h = (tau >> 3) % s.nv, vb = tau & 7;
            const int vcol = vb * 16 + col, m = g.m[z], r0 = g.r0[z];
            const bool write_all = !g.fin[z];
            const float* B = dsm + cb * bf;
            const float* own = B;
            const float* pnd = B + mx * C3::OWN;
            float* S = g.S[z];
            const size_t off = off_of(tau);
            auto step = [&](const float* kr, float v, float dec, float beta, const float* qr) {
                float part = 0.f;
#pragma unroll
                for (int i = 0; i < 16; i += 4) {
                    const float4 k4 = *reinterpret_cast<const float4*>(kr + j * KS + i);
                    const float kk[4] = {k4.x, k4.y, k4.z, k4.w};
#pragma unroll
                    for (int e = 0; e < 4; e++) {
                        st[i + e] *= dec;
                        part += st[i + e] * kk[e];
                    }
                }
                part += __shfl_xor_sync(0xffffffffu, part, 1);
                part += __shfl_xor_sync(0xffffffffu, part, 2);
                part += __shfl_xor_sync(0xffffffffu, part, 4);
                const float delta = (v - part) * beta;
                float po = 0.f;
#pragma unroll
                for (int i = 0; i < 16; i += 4) {
                    const float4 k4 = *reinterpret_cast<const float4*>(kr + j * KS + i);
                    const float kk[4] = {k4.x, k4.y, k4.z, k4.w};
                    if (qr) {
                        const float4 q4 = *reinterpret_cast<const float4*>(qr + j * KS + i);
                        const float qq[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
                        for (int e = 0; e < 4; e++) {
                            st[i + e] += kk[e] * delta;
                            po += st[i + e] * qq[e];
                        }
                    } else {
#pragma unroll
                        for (int e = 0; e < 4; e++) st[i + e] += kk[e] * delta;
                    }
                }
                if (!qr) return 0.f;
                po += __shfl_xor_sync(0xffffffffu, po, 1);
                po += __shfl_xor_sync(0xffffffffu, po, 2);
                po += __shfl_xor_sync(0xffffffffu, po, 4);
                return po;
            };
            if (np_c > 0) {
                for (int mi = 0; mi < np_c; mi++) {
                    const float* r = pnd + mi * C3::PND;
                    step(r, r[C3::KR + col], r[C3::KR + 16], r[C3::KR + 17], nullptr);
                }
                if (write_all && np_c >= dn_lazy_of(s, m)) {
                    float* dp = S + (size_t)(cur_c ^ 1) * slot_floats + off;
#pragma unroll
                    for (int i = 0; i < 16; i += 4)
                        *reinterpret_cast<float4*>(dp + i) = make_float4(st[i], st[i + 1], st[i + 2], st[i + 3]);
                }
            }
            for (int mi = 0; mi < m; mi++) {
                const float* r = own + mi * C3::OWN;
                const float po = step(r, r[2 * C3::KR + col], r[2 * C3::KR + 16], r[2 * C3::KR + 17], r + C3::KR);
                if (j == 0) o[((size_t)(r0 + mi) * s.nv + h) * 128 + vcol] = po;
            }
            if (!write_all) {
                float* dp = S + (size_t)((cur_c + m) % kStateSlots) * slot_floats + off;
#pragma unroll
                for (int i = 0; i < 16; i += 4)
                    *reinterpret_cast<float4*>(dp + i) = make_float4(st[i], st[i + 1], st[i + 2], st[i + 3]);
            }
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 16; i++) st[i] = nst[i];
        np_c = np_n; cur_c = cur_n; np_n = np_nn; cur_n = cur_nn;
        cb ^= 1;
    }
}


// ---- dn_core4: batched decode recurrence with CPT value columns per thread group (8 lanes of 16
// k entries, as dn_core_dev). Every k / q fragment loaded from shared memory feeds CPT columns
// (CPT x fewer loads per FMA) and the CPT columns' chains and shuffles interleave (ILP). Each
// column's arithmetic is exactly dn_core_dev's: bit identical. Block 128 threads = 16 groups =
// 16 * CPT columns; grid (nv, 8 / CPT, nseg).
// KS: shared-memory stride of a lane's 16 k / q entries (16: dense; 20: [q27-dn-core4-occ] the 8 lanes of a column group
// read 8 distinct 4-bank groups with their 128-bit loads instead of a 4-way conflict; same values, same order)
template <int CPT, int KS = 16>
struct DnCore4 {
    static constexpr int COLS = 16 * CPT;
    static constexpr int KR = 8 * KS;  // one k (or q) row in shared memory
    static constexpr int OWN = 2 * KR + COLS + 4, PND = KR + COLS + 4;
    static __host__ __device__ constexpr int kx(int e) { return (e >> 4) * KS + (e & 15); }
    static size_t smem(int m, int pcap) { return (size_t)(m * OWN + pcap * PND) * 4; }
};

template <int CPT, int KS = 16, bool TREE = false>
__global__ void __launch_bounds__(128) dn_core4_seg_kernel(DnSegs g, const float* __restrict__ cv0, int ch,
                                                           DeltaShape s, const float* __restrict__ qk0,
                                                           const float* __restrict__ gb0, size_t slot_floats,
                                                           float* __restrict__ o0) { QE_IDLE_PROBE_SITE;
    using C = DnCore4<CPT, KS>;
    constexpr int COLS = C::COLS;
    extern __shared__ float dsm[];
    const int z = blockIdx.z, r0 = g.r0[z], m = g.m[z];
    const float* cv = cv0 + (size_t)r0 * ch;
    const float* qk = qk0 + (size_t)r0 * 2 * s.nk * 128;
    const float* gb = gb0 + (size_t)r0 * 2 * s.nv;
    float* o = o0 + (size_t)r0 * s.nv * 128;
    float* S = g.S[z];
    const bool write_all = !g.fin[z];
    float* own = dsm;
    float* pnd = dsm + m * C::OWN;
    const int h = blockIdx.x, vb = blockIdx.y, t = threadIdx.x;
    const int grp = t >> 3, j = t & 7;  // columns vb * COLS + grp + 16 * c
    const int kh = s.v2k[h];
    const int cur = *g.cur[z];
    float st[CPT][16];
#pragma unroll
    for (int c = 0; c < CPT; c++) {
        const float* sp = S + (size_t)cur * slot_floats + ((size_t)h * 128 + vb * COLS + grp + 16 * c) * 128 + j * 16;
#pragma unroll
        for (int i = 0; i < 16; i += 4) {
            const float4 v = *reinterpret_cast<const float4*>(sp + i);
            st[c][i] = v.x; st[c][i + 1] = v.y; st[c][i + 2] = v.z; st[c][i + 3] = v.w;
        }
    }
    const int np = g.pn[z] ? *g.pn[z] : 0;
    const size_t qk_row = (size_t)2 * s.nk * 128;
    const int xo = t < COLS ? 2 * s.nk * 128 + h * 128 + vb * COLS + t : t == COLS ? h : s.nv + h;
    const bool xs = t < COLS + 2;
    const float* xb = t < COLS ? cv : gb;
    const size_t xr = t < COLS ? (size_t)ch : (size_t)2 * s.nv;
    {
        float a[kPendRows], b[kPendRows], c[kPendRows];
#pragma unroll
        for (int mi = 0; mi < kPendRows; mi++)
            if (mi < m) {
                const float* qr = qk + mi * qk_row + kh * 128;
                a[mi] = qr[s.nk * 128 + t];
                b[mi] = qr[t];
                c[mi] = xs ? xb[mi * xr + xo] : 0.f;
            }
#pragma unroll
        for (int mi = 0; mi < kPendRows; mi++)
            if (mi < m) {
                float* r = own + mi * C::OWN;
                r[C::kx(t)] = a[mi];
                r[C::KR + C::kx(t)] = b[mi];
                if (xs) r[2 * C::KR + t] = c[mi];  // v[COLS] | dec | beta
            }
    }
    const int prf = dn_pend_row_floats(s);
    const int po_ = t < COLS ? s.nk * 128 + h * 128 + vb * COLS + t
                  : t == COLS ? s.nk * 128 + s.nv * 128 + h : s.nk * 128 + s.nv * 128 + s.nv + h;
    for (int m0 = 0; m0 < np; m0 += kPendRows) {
        float a[kPendRows], c[kPendRows];
#pragma unroll
        for (int i = 0; i < kPendRows; i++)
            if (m0 + i < np) {
                const float* pr = g.pend[z] + (size_t)(m0 + i) * prf;
                a[i] = pr[kh * 128 + t];
                c[i] = xs ? pr[po_] : 0.f;
            }
#pragma unroll
        for (int i = 0; i < kPendRows; i++)
            if (m0 + i < np) {
                float* r = pnd + (m0 + i) * C::PND;
                r[C::kx(t)] = a[i];
                if (xs) r[C::KR + t] = c[i];
            }
    }
    __syncthreads();
    // one token for the CPT columns: kr k[128], vr v[COLS] then dec, beta; qr q (null: no output)
    auto step = [&](const float* kr, const float* vr, const float* qr, float* po) {
        const float dec = vr[COLS], beta = vr[COLS + 1];
        float p[CPT];
#pragma unroll
        for (int c = 0; c < CPT; c++) p[c] = 0.f;
#pragma unroll
        for (int i = 0; i < 16; i += 4) {
            const float4 k4 = *reinterpret_cast<const float4*>(kr + j * KS + i);
            const float kk[4] = {k4.x, k4.y, k4.z, k4.w};
#pragma unroll
            for (int e = 0; e < 4; e++)
#pragma unroll
                for (int c = 0; c < CPT; c++) {
                    st[c][i + e] *= dec;
                    p[c] += st[c][i + e] * kk[e];
                }
        }
#pragma unroll
        for (int d = 1; d < 8; d *= 2)
#pragma unroll
            for (int c = 0; c < CPT; c++) p[c] += __shfl_xor_sync(0xffffffffu, p[c], d);
        float delta[CPT];
#pragma unroll
        for (int c = 0; c < CPT; c++) {
            delta[c] = (vr[grp + 16 * c] - p[c]) * beta;
            po[c] = 0.f;
        }
#pragma unroll
        for (int i = 0; i < 16; i += 4) {
            const float4 k4 = *reinterpret_cast<const float4*>(kr + j * KS + i);
            const float kk[4] = {k4.x, k4.y, k4.z, k4.w};
            if (qr) {
                const float4 q4 = *reinterpret_cast<const float4*>(qr + j * KS + i);
                const float qq[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
                for (int e = 0; e < 4; e++)
#pragma unroll
                    for (int c = 0; c < CPT; c++) {
                        st[c][i + e] += kk[e] * delta[c];
                        po[c] += st[c][i + e] * qq[e];
                    }
            } else {
#pragma unroll
                for (int e = 0; e < 4; e++)
#pragma unroll
                    for (int c = 0; c < CPT; c++) st[c][i + e] += kk[e] * delta[c];
            }
        }
        if (qr) {
#pragma unroll
            for (int d = 1; d < 8; d *= 2)
#pragma unroll
                for (int c = 0; c < CPT; c++) po[c] += __shfl_xor_sync(0xffffffffu, po[c], d);
        }
    };
    auto store = [&](int slot) {
#pragma unroll
        for (int c = 0; c < CPT; c++) {
            float* dp = S + (size_t)slot * slot_floats + ((size_t)h * 128 + vb * COLS + grp + 16 * c) * 128 + j * 16;
#pragma unroll
            for (int i = 0; i < 16; i += 4)
                *reinterpret_cast<float4*>(dp + i) = make_float4(st[c][i], st[c][i + 1], st[c][i + 2], st[c][i + 3]);
        }
    };
    float po[CPT];
    if (np > 0) {
        for (int mi = 0; mi < np; mi++) {
            const float* r = pnd + mi * C::PND;
            step(r, r + C::KR, nullptr, po);
        }
        if (write_all && np >= dn_lazy_of(s, m)) store(cur ^ 1);
    }
    if (TREE && g.sib && *g.sib && m == 8) {
        // [q27-sib] tree step: leaf 5 + j right after its parent row j, on a copy of the state (no commit): its output is
        // the one row j + 1 of a linear step holding the leaf token would give, bit for bit (the same step arithmetic)
#pragma unroll 1
        for (int x = 0; x < 8; x++) {
            const int mi = x < 6 ? ((x & 1) ? 5 + (x >> 1) : (x >> 1)) : x - 3;  // 0 5 1 6 2 7 3 4 (review L3: no stack array)
            const float* r = own + mi * C::OWN;
            float sv[CPT][16];
            if (mi >= 5)
#pragma unroll
                for (int c = 0; c < CPT; c++)
#pragma unroll
                    for (int i = 0; i < 16; i++) sv[c][i] = st[c][i];
            step(r, r + 2 * C::KR, r + C::KR, po);
            if (j == 0)
#pragma unroll
                for (int c = 0; c < CPT; c++) o[((size_t)mi * s.nv + h) * 128 + vb * COLS + grp + 16 * c] = po[c];
            if (mi >= 5)
#pragma unroll
                for (int c = 0; c < CPT; c++)
#pragma unroll
                    for (int i = 0; i < 16; i++) st[c][i] = sv[c][i];
        }
    } else {
        for (int mi = 0; mi < m; mi++) {
            const float* r = own + mi * C::OWN;
            step(r, r + 2 * C::KR, r + C::KR, po);
            if (j == 0)
#pragma unroll
                for (int c = 0; c < CPT; c++) o[((size_t)mi * s.nv + h) * 128 + vb * COLS + grp + 16 * c] = po[c];
        }
    }
    if (!write_all) store((cur + m) % kStateSlots);
}

static int g_dn_cpt = -1;  // [q27-dn-core3-pad] tests: batched dn_core4_seg variant (0 off, 2 / 4 dense, 3 / 5 padded; -1 env)
void dn_cpt_set(int v) { g_dn_cpt = v; }

static bool dn_core4_seg(const DnSegs& g, const float* cv, int ch, const DeltaShape& s, const float* qk,
                         const float* gb, size_t slot_floats, float* o, cudaStream_t st) {
    // [q27-dn-core3-pad] default 3: CPT 2 with padded k / q rows (48 layers, 1 card c = 4 x 8 rows 2861 -> 1243 us,
    // c = 8 x 8 5264 -> 2159, c = 8 x 2 1923 -> 1634; TP3 c = 4 x 8 1231 -> 599; bit-identical to dn_core_seg_kernel).
    // QE_DN_CPT=0: the previous chain (dn_core_seg_kernel), 2 / 4 dense CPT, 5 padded CPT 4
    static const int cpt_env = env_int("QE_DN_CPT", 3);
    const int cpt = g_dn_cpt >= 0 ? g_dn_cpt : cpt_env;  // (tests: dn_cpt_set)
    if (cpt != 2 && cpt != 4 && cpt != 3 && cpt != 5) return false;
    int mx = 1;
    for (int i = 0; i < g.n; i++) mx = std::max(mx, g.m[i]);
    if (mx > kPendRows) return false;
    const int pc = dn_pcap(s);
    // [q27-dn-core3-pad] 3 / 5: CPT 2 / 4 with the padded k / q rows
    const size_t sm = cpt == 2 ? DnCore4<2>::smem(mx, pc) : cpt == 4 ? DnCore4<4>::smem(mx, pc)
                    : cpt == 3 ? DnCore4<2, 20>::smem(mx, pc) : DnCore4<4, 20>::smem(mx, pc);
    if (sm > 48 * 1024) return false;
    g_dn_ran.store(10 + cpt, std::memory_order_relaxed);
    if (cpt == 2)
        dn_core4_seg_kernel<2><<<dim3(s.nv, 4, g.n), 128, sm, st>>>(g, cv, ch, s, qk, gb, slot_floats, o);
    else if (cpt == 4)
        dn_core4_seg_kernel<4><<<dim3(s.nv, 2, g.n), 128, sm, st>>>(g, cv, ch, s, qk, gb, slot_floats, o);
    else if (cpt == 3)
        dn_core4_seg_kernel<2, 20><<<dim3(s.nv, 4, g.n), 128, sm, st>>>(g, cv, ch, s, qk, gb, slot_floats, o);
    else
        dn_core4_seg_kernel<4, 20><<<dim3(s.nv, 2, g.n), 128, sm, st>>>(g, cv, ch, s, qk, gb, slot_floats, o);
    return true;
}

static int g_dn_core3 = -1;  // [q27-dn-core3-pad] tests: 0 off (reference kernels), 1 dense rows, 2 padded, -1 env
void dn_core3_set(int v) { g_dn_core3 = v; }

static bool dn_core3_seg(const DnSegs& g, const float* cv, int ch, const DeltaShape& s, const float* qk,
                         const float* gb, size_t slot_floats, float* o, cudaStream_t st) {
    static const int on0 = env_int("QE_DN_CORE3", 1);
    const int on = g_dn_core3 >= 0 ? g_dn_core3 != 0 : on0;  // (tests: dn_core3_set)
    static int g_bps = 0;
    if (!on || g.n < 2) return false;
    int mx = 1;
    for (int i = 0; i < g.n; i++) mx = std::max(mx, g.m[i]);
    if (mx > kPendRows) return false;
    // [q27-dn-core3-pad] padded k / q rows (QE_DN_CORE3_PAD=0: dense, as before)
    static const bool pad_env = env_int("QE_DN_CORE3_PAD", 1) != 0;
    const bool pad_on = g_dn_core3 >= 1 ? g_dn_core3 == 2 : pad_env;
    const size_t smem_pad = (size_t)2 * DnCore3<20>::buf_floats(mx, dn_pcap(s)) * 4;
    const bool pad = pad_on && smem_pad <= 64 * 1024;  // (a larger lazy window: the dense rows)
    const size_t smem = pad ? smem_pad : (size_t)2 * DnCore3<16>::buf_floats(mx, dn_pcap(s)) * 4;
    // the 64 KB opt-in per device (review M1: set on the first GPU only before; every worker thread launches on its own)
    static std::atomic<unsigned> opted{0};
    static int nsm = 0;
    int dev;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (!(opted.load() & (1u << dev))) {
        int n;
        CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev));
        nsm = n;
        CUDA_CHECK(cudaFuncSetAttribute(dn_core3_kernel<16>, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024));
        CUDA_CHECK(cudaFuncSetAttribute(dn_core3_kernel<20>, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024));
        opted.fetch_or(1u << dev);
    }
    if (smem > 64 * 1024) return false;  // (review L1: the next kernel of the chain)
    int bps = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, pad ? dn_core3_kernel<20> : dn_core3_kernel<16>, 128, smem));
    if (env_set("QE_DN_CORE3_BPS")) bps = std::min(bps, env_int("QE_DN_CORE3_BPS", bps));
    g_bps = bps;
    const int ntiles = g.n * s.nv * 8;
    const int grid = std::min(ntiles, std::max(1, bps) * nsm);
    g_dn_ran.store(pad ? 2 : 1, std::memory_order_relaxed);
    if (pad) dn_core3_kernel<20><<<grid, 128, smem, st>>>(g, cv, ch, s, qk, gb, slot_floats, o, mx, ntiles);
    else dn_core3_kernel<16><<<grid, 128, smem, st>>>(g, cv, ch, s, qk, gb, slot_floats, o, mx, ntiles);
    return true;
}

