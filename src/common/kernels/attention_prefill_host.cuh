// 27B tensor-core attention: launchers and host policy. Lines 3209-3793 of attn_prefill.cu before the q27 split.
// Holds: stats exchange kernel, work sizes, pf8 / dec8d / pattn switches, pkp model and splits, attention_prefill_init / _splits / _kernel / _combine / attention_prefill, attention_dec8_seg, attention_decode_tc.
// Piece of attn_prefill.cu, included there at file scope; not a standalone file.
namespace {

// Prefill stats exchange, grid ceil(m * nx / 256), block 256: thread per record (row, exchange q
// head): (max, sum) over the split-K partials of a position-split head's q head go to the peer
// (see attn_stats_dev); the last block of the launch raises the peer's flags on every exchange.
__global__ void prefill_stats_kernel(const float* __restrict__ work, int splits, int m, const AttnShape s,
                                     const int* __restrict__ pos) {
    __shared__ int xh[32];
    __shared__ int s_nx;
    if (threadIdx.x == 0) s_nx = xchg_heads(s, xh);
    __syncthreads();
    const int nx = s_nx, nq = s.nq, p0 = pos[0];
    const float* ml = work + (size_t)splits * m * nq * 256;
    for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < m * nx; r += gridDim.x * blockDim.x) {
        const int qi = r / nx, h = xh[r % nx], kv = s.q2kv[h];
        if (!xchg_has(s, kv, p0, m, 0)) continue;
        float mx = -FLT_MAX, den = 0.f;
        for (int sp = 0; sp < splits; sp++) mx = fmaxf(mx, ml[(((size_t)sp * m + qi) * nq + h) * 2]);
        for (int sp = 0; sp < splits; sp++) {
            const size_t b = ((size_t)sp * m + qi) * nq + h;
            const float l = ml[b * 2 + 1];
            if (l != 0.f) den += __expf(ml[b * 2] - mx) * l;
        }
        float* dst = s.xpo[kv] + ((size_t)(s.xrow0 + qi) * (s.kv_qe[kv] - s.kv_qb[kv]) + (h - s.kv_qb[kv])) * kXchgFloats;
        *reinterpret_cast<float2*>(dst) = make_float2(mx, den);
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(s.xdone, 1u) == gridDim.x - 1) {
        *s.xdone = 0;
        __threadfence();
        for (int j = 0; j < s.nkv; j++)
            if (s.kv_x[j] == 3) qe_st_release_sys(s.xpflag[j], xchg_seq(s));
    }
}

// Prefill combine, grid (m, nq), block 256: merges the split-K partials of a head; a position-split
// head waits for the peer's stats and scales its numerator by e^(m - M) / D (global M, D), then
// sigmoid(gate), bf16 output. Heads written by the attention kernel itself (whole head, one
// split) are left alone.
__global__ void prefill_combine_kernel(const float* __restrict__ work, int splits, int m, const AttnShape s,
                                       const float* __restrict__ proj, int ld, bf16* __restrict__ out,
                                       const int* __restrict__ pos) {
    const int qi = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const int nq = s.nq, kv = s.q2kv[h], no = s.no ? s.no : s.nq;
    const bool xch = s.kv_x[kv] == 3;
    if (!xch && splits == 1) return;
    if (h < s.ob || h >= s.ob + no) return;
    const int p0 = pos[0];
    const float* ml = work + (size_t)splits * m * nq * 256;
    float mx = -FLT_MAX;
    for (int sp = 0; sp < splits; sp++) mx = fmaxf(mx, ml[(((size_t)sp * m + qi) * nq + h) * 2]);
    float num = 0.f, den = 0.f;
    for (int sp = 0; sp < splits; sp++) {
        const size_t b = ((size_t)sp * m + qi) * nq + h;
        const float l = ml[b * 2 + 1];
        if (l == 0.f) continue;
        const float w = __expf(ml[b * 2] - mx);
        num += w * work[b * 256 + d];
        den += w * l;
    }
    float v;
    if (xch) {  // the peer's flag, raised on every exchange (data or not)
        if (d == 0) {
            unsigned ws = 0;
            while (!xchg_arrived(qe_ld_acquire_sys(s.xflag[kv]), xchg_seq(s))) {  // (xchg_seq.h, tested)
                __nanosleep(64);
                // a stuck wait (peer gone / flag-sequence mismatch) is reported by the watchdog, not silent
                QE_WD_POLL(ws, kWdKvPrefill, -1, xchg_seq(s), qe_ld_acquire_sys(s.xflag[kv]));
            }
        }
        __syncthreads();
    }
    if (xch && xchg_needed(s, kv, p0, m, 0)) {  // the peer holds keys of this head: merge its stats
        __shared__ float s_rm, s_rl;
        if (d == 0) {
            const float* rem = s.xo[kv] + ((size_t)(s.xrow0 + qi) * (s.kv_qe[kv] - s.kv_qb[kv]) + (h - s.kv_qb[kv])) * kXchgFloats;
            const float2 r = __ldcg(reinterpret_cast<const float2*>(rem));
            s_rm = r.x;
            s_rl = r.y;
        }
        __syncthreads();
        const float rm = s_rm, rl = s_rl;
        const float M = fmaxf(mx, rm);
        const float wa = mx == -FLT_MAX ? 0.f : __expf(mx - M), wb = rm == -FLT_MAX ? 0.f : __expf(rm - M);
        const float D = den * wa + rl * wb;
        v = den == 0.f ? 0.f : num * wa / D;
    } else {
        v = num / den;
    }
    const float gate = proj[(size_t)qi * ld + h * 512 + 256 + d];
    out[((size_t)qi * no + (h - s.ob)) * 256 + d] = __float2bfloat16(v / (1.f + __expf(-gate)));
}

}  // namespace

size_t attention_prefill_work_floats(int max_rows_x_splits, int nq) {
    return (size_t)max_rows_x_splits * nq * (256 + 2);
}

template <bool QK8, int NW>
static void set_pf8() {
    CUDA_CHECK(cudaFuncSetAttribute(attn_pf8_kernel<QK8, NW>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    (int)p8_smem<QK8, NW * 8>()));
    CUDA_CHECK(cudaFuncSetAttribute(attn_pf8_kernel<QK8, NW>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
}
// QE_PATTN_NW: warps of attn_pf8_kernel (8 = 128 rows, 64-key tiles, 1 block/SM; 4 = 64 rows, 32-key tiles, 2 blocks/SM)
static bool pf8_pp() {  // QE_PATTN_PP=1: the ping-pong kernel attn_pp8_kernel (fp16 Q K^T only)
    static const bool pp = env_set("QE_PATTN_PP") ? env_int("QE_PATTN_PP", false) != 0 : false;
    return pp;
}
static int pf8_nw() {
    static const int nw = env_int("QE_PATTN_NW", 8);
    return nw == 4 ? 4 : 8;
}
template <bool QK8, int NW>
static void launch_pf8(int m, int splits, const bf16* q, const void* kc, const void* vc, const AttnShape& s2,
                       const float* proj, int ld, const int* pos, bf16* out, float* work, cudaStream_t st) {
    const int nb = ((m + NW * 16 - 1) / (NW * 16)) * s2.nq * splits;
    attn_pf8_kernel<QK8, NW><<<nb, NW * 32, p8_smem<QK8, NW * 8>(), st>>>(q, (const uint8_t*)kc, (const uint8_t*)vc, s2,
                                                                         proj, ld, pos, m, out, work);
}

void attention_prefill_init() {
    set_attr<4, false, false>();
    set_attr<4, true, false>();
    CUDA_CHECK(cudaFuncSetAttribute(attn_pp8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kPPSmem));
    CUDA_CHECK(cudaFuncSetAttribute(attn_pp8_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    CUDA_CHECK(cudaFuncSetAttribute(attn_pkv_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kPKSmem));
    CUDA_CHECK(cudaFuncSetAttribute(attn_pkv_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    CUDA_CHECK(cudaFuncSetAttribute(attn_pkp_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kPKSmem));
    CUDA_CHECK(cudaFuncSetAttribute(attn_pkp_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    {
        const int cpos = env_int("QE_PKP_CPOS", 50);
        CUDA_CHECK(cudaMemcpyToSymbol(s_pkp_cpos, &cpos, sizeof(int)));
    }
    if (env_str("QE_PKP_DIAG")) {  // debug: host-mapped wait state of attn_pkp_kernel + a watchdog thread
        int dev = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        int* h = nullptr;
        CUDA_CHECK(cudaHostAlloc((void**)&h, 4096 * sizeof(int), cudaHostAllocMapped | cudaHostAllocPortable));
        memset(h, 0, 4096 * sizeof(int));
        int* d = nullptr;
        CUDA_CHECK(cudaHostGetDevicePointer((void**)&d, h, 0));
        CUDA_CHECK(cudaMemcpyToSymbol(g_pkp_diag, &d, sizeof(d)));
        std::thread([h, dev]() {
            for (;;) {
                std::this_thread::sleep_for(std::chrono::seconds(15));
                volatile int* v = h;
                fprintf(stderr, "[pkp diag] dev %d block starts %d ends %d\n", dev, v[2000], v[2001]);
                for (int b = 0; b < 128; b++)
                    if (v[2002 + b]) fprintf(stderr, "[pkp diag] dev %d block %d running, item %d kbeg %d kend %d midx %d tile %d\n", dev, b, v[3000 + b], v[3100 + b], v[3200 + b], v[3300 + b], v[3400 + b]);
                fprintf(stderr, "[pkp diag] dev %d call m %d p0 %d nwin %d S %d W %d total %d nQ %d nC %d nA %d\n", dev, v[1990], v[1991], v[1992], v[1993], v[1994], v[1995], v[1996], v[1997], v[1998]);
                for (int b = 0; b < 128; b++)
                    if (v[b * 8 + 4]) fprintf(stderr, "[pkp diag] dev %d block %d tag %d target %d value %d addr %x\n", dev, b, v[b * 8], v[b * 8 + 1], v[b * 8 + 2], v[b * 8 + 3]);
            }
        }).detach();
    }
    set_pf8<false, 8>();
    set_pf8<true, 8>();
    set_pf8<false, 4>();
    set_pf8<true, 4>();
}

// QE_PATTN_V2=0: the 4-warp attn_tc_kernel for fp8 prefill (before attn_pf8_kernel); also used for m < 128
static bool pattn_v2(const AttnShape& s, int m) {
    static const int v2 = env_int("QE_PATTN_V2", 1);
    return v2 && s.fp8 && m >= 128;
}

template <int MT>
void set_dec8d() {
    CUDA_CHECK(cudaFuncSetAttribute(attn_dec8d_kernel<MT>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    (int)dec8d_smem<MT>()));
    CUDA_CHECK(cudaFuncSetAttribute(attn_dec8d_seg_kernel<MT>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    (int)dec8d_smem<MT>()));
    CUDA_CHECK(cudaFuncSetAttribute(attn_dec8d_kernel<MT, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    (int)dec8d_smem<MT>()));
    CUDA_CHECK(cudaFuncSetAttribute(attn_dec8d_seg_kernel<MT, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    (int)dec8d_smem<MT>()));
    if (MT == 1)
        CUDA_CHECK(cudaFuncSetAttribute(attn_dec8d_leaf_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        (int)dec8d_smem<1>()));
}

void attention_decode_tc_init() {
    set_dec8d<1>();
    set_dec8d<2>();
    set_dec8d<3>();
    set_dec8<1, kDecKG>();
    set_dec8<2, kDecKG>();
    set_dec8<3, kDecKG>();
    set_attr<1, false, true>();
    set_attr<2, false, true>();
    set_attr<3, false, true>();
    set_attr<1, true, true>();
    set_attr<2, true, true>();
    set_attr<3, true, true>();
}

// int8 Q K^T (exact int32 scores, fp32 softmax) everywhere by default: with the 32-key fp16 P V it
// has the lowest KL vs fp32 attention of all variants, short and long prompts. QE_PATTN_QK8_MIN = n > 0: only for calls whose queries start at >= n (fp16 Q K^T below);
// QE_PATTN_QK8=1 / 0 forces it on / off everywhere.
static bool pattn_qk8(const AttnShape& s) {
    static const int qk8_env = env_int("QE_PATTN_QK8", -1);
    static const int qk8_min = env_int("QE_PATTN_QK8_MIN", 0);
    return qk8_env >= 0 ? qk8_env != 0 : (qk8_min <= 0 || (s.pf_p0 >= 0 && s.pf_p0 >= qk8_min));
}
// K smoothing (k - mean over the call, + q . mean exact): off - short-prompt KL 7,4e-4 vs 7,05e-4 without
static bool pattn_smooth() {
    static const bool v = env_int("QE_PATTN_KSMOOTH", 0);
    return v;
}
// windowed precomputed K / V: QE_PATTN_KVPRE = 2 (default) persistent kernel attn_pkp_kernel, 1 = one
// conversion + attention launch pair per window (attn_pkv_kernel), 0 = off
int g_pattn_kvpre = -1, g_pkp_splits = -1, g_pkp_min = -1;  // bench overrides (qe_pattn_mode), -1: env / default
static int pattn_kvpre() {
    static const int v = env_int("QE_PATTN_KVPRE", 2);
    return g_pattn_kvpre >= 0 ? g_pattn_kvpre : v;
}
// the per-key int8 K scale scratch holds every local key row the call can reach
static bool pattn_ksc_fits(const AttnShape& s) {
    bool fits = s.ksc != nullptr;
    for (int j = 0; j < s.nkv; j++) fits &= pm_cap(s.kv_pm[j], s.split + s.max_t) <= s.ksc_ld;
    return fits;
}
// the persistent windowed attention takes this call (its split count comes from pkp_splits)
static bool pkp_on(const AttnShape& s, int m) {
    if (!pattn_v2(s, m) || pattn_kvpre() != 2 || !s.pscr || s.pscr->w <= 0 || !s.pscr->ctr || s.pf_p0 < 0) return false;
    if (!pattn_qk8(s) || pattn_smooth() || !pattn_ksc_fits(s)) return false;
    // QE_PKP_MIN (default 16384): calls whose queries end below it keep attn_pf8, bit for bit as master (e2e gain
    // below 16K is within noise)
    static const int pmin = env_int("QE_PKP_MIN", 16384);
    if (s.pf_p0 + m < (g_pkp_min >= 0 ? g_pkp_min : pmin)) return false;
    int rows = 0;
    for (int j = 0; j < s.nkv; j++) rows = std::max(rows, pm_rank(s.kv_pm[j], s.pf_p0 + m));
    return (rows + s.pscr->w - 1) / s.pscr->w <= kPkpMaxWin;
}
// Makespan model of attn_pkp_kernel's attention items for S splits per window: list scheduling in queue order
// on nsm SMs, item = tiles x t_tile + a fixed cost (Q fragments, merge epilogue), empty items ~free
static double pkp_model(const AttnShape& s, int m, int S, int nsm) {
    constexpr double kTile = 5.05, kItem = 15.0;
    const int W = s.pscr->w, p0 = s.pf_p0, QT = (m + 127) / 128;
    int rows = 0;
    for (int j = 0; j < s.nkv; j++) rows = std::max(rows, pm_rank(s.kv_pm[j], p0 + m));
    const int nwin = (rows + W - 1) / W;
    // heads in the kernel's (LPT) order
    int kvo[kMaxLocalKv];
    for (int j = 0; j < s.nkv; j++) kvo[j] = j;
    std::stable_sort(kvo, kvo + s.nkv, [&](int x, int y) {
        return (long long)s.kv_pm[x].A * s.kv_pm[y].P > (long long)s.kv_pm[y].A * s.kv_pm[x].P;
    });
    std::vector<double> sm(nsm, 0.0);  // min-heap of free times
    std::make_heap(sm.begin(), sm.end(), std::greater<double>());
    for (int w = 0; w < nwin; w++)
        for (int jj = 0; jj < s.nkv; jj++) {
            const int kv = kvo[jj];
            const PosMap& pm = s.kv_pm[kv];
            const int krows = pm_rank(pm, p0 + m);
            const int vr = std::min(W, krows - w * W);
            int ch = (std::max(vr, 0) + S - 1) / S;
            ch = (ch + 63) / 64 * 64;
            for (int hq = s.kv_qb[kv]; hq < s.kv_qe[kv]; hq++)
                for (int sp = 0; sp < S; sp++)
                    for (int qt = 0; qt < QT; qt++) {
                        const int kendb = pm_rank(pm, p0 + std::min(qt * 128 + 128, m));
                        const int b0 = w * W + sp * ch, b1 = std::min(std::min(w * W + W, kendb), b0 + ch);
                        if (b0 >= b1) continue;
                        std::pop_heap(sm.begin(), sm.end(), std::greater<double>());
                        sm.back() += ((b1 - b0 + 63) / 64) * kTile + kItem;
                        std::push_heap(sm.begin(), sm.end(), std::greater<double>());
                    }
        }
    return *std::max_element(sm.begin(), sm.end());
}
// split slots of the persistent kernel per window (>= 2: the combine always runs): QE_PKP_SPLITS, else the
// best of 2..5 by pkp_model (cached for the last call shape: the layers of a micro-batch repeat it)
static int pkp_splits(const AttnShape& s, int m, int smax) {
    static const int v = env_int("QE_PKP_SPLITS", 0);
    const int f = g_pkp_splits > 0 ? g_pkp_splits : v;
    if (f > 0) return std::max(2, std::min(f, smax));
    static thread_local long long key = -1;
    static thread_local int best = 2;
    long long k = ((long long)s.pf_p0 * 4096 + m) * 64 + smax;
    for (int j = 0; j < s.nkv; j++) k = k * 1315423911LL + s.kv_pm[j].A * 7919 + s.kv_pm[j].P * 31 + s.kv_pm[j].O;
    if (k == key) return best;
    int dev = 0, nsm = 82;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev));
    double bt = 1e300;
    for (int S = 2; S <= smax; S++) {
        const double t = pkp_model(s, m, S, nsm);
        if (t < bt * 0.995) bt = t, best = S;
    }
    key = k;
    return best;
}

int attention_prefill_splits(const AttnShape& s, int m, size_t work_floats, bool have_work) {
    const bool v2 = pattn_v2(s, m);
    const int prow = v2 ? (pf8_pp() ? 128 : pf8_nw() * 16) : 64;
    const int qt = (m + prow - 1) / prow;
    // split the key range so the blocks fill whole waves of the slots (82 SMs x 2 blocks, v2: x 1): e.g.
    // m = 1024 -> 128 tiles (78% of one wave) -> 5 splits = 640 blocks = 3.9 waves (+22..25%)
    const int tiles = qt * s.nq, slots = v2 && (pf8_nw() == 8 || pf8_pp()) ? 82 : 164;
    int splits = 1;
    double best = 1e30;
    for (int sp = 1; sp <= std::max(12, slots / tiles); sp++) {
        if (sp > 1 && attention_prefill_work_floats(sp * m, s.nq) > work_floats) break;
        const double waves = (double)((tiles * sp + slots - 1) / slots);
        const double c = waves / sp * (sp > 1 ? 1.02 : 1.0);  // + partials and combine
        if (c < best - 1e-9) best = c, splits = sp;
    }
    static const int force = env_int("QE_PATTN_SPLITS", 0);
    if (force) splits = force;
    while (splits > 1 && attention_prefill_work_floats(splits * m, s.nq) > work_floats) splits--;
    if (!have_work) splits = 1;
    if (splits >= 2 && pkp_on(s, m)) {
        const int QT = (m + 127) / 128;
        int smax = 5;
        while (smax > 2 && (attention_prefill_work_floats(smax * m, s.nq) > work_floats || kPkpCtrSlot + QT * s.nq * smax > kPkpCtrInts))
            smax--;
        if (attention_prefill_work_floats(smax * m, s.nq) <= work_floats && kPkpCtrSlot + QT * s.nq * smax <= kPkpCtrInts)
            splits = pkp_splits(s, m, smax);
    }
    return splits;
}

void attention_prefill_kernel(const bf16* q, const void* kc, const void* vc, const AttnShape& s, const float* proj,
                              int ld, const int* pos, int m, bf16* out, cudaStream_t st, float* work, int splits) {
    if (pattn_v2(s, m)) {
        AttnShape s2 = s;
        s2.pf_splits = splits;
        const bool qk8 = pattn_qk8(s);
        if (!qk8 || !s.ksc) s2.kmu = nullptr;
        if (qk8 && s.ksc) {
            const bool fits = pattn_ksc_fits(s);
            const bool smooth = pattn_smooth();
            if (fits && smooth && s.kmu) {
                CUDA_CHECK(cudaMemsetAsync(s.kmu, 0, (size_t)s.nkv * D * sizeof(float), st));
                pattn_kmean_kernel<<<dim3(164, s.nkv), 256, 0, st>>>((const uint8_t*)kc, s, pos, m, s.kmu);
            } else {
                s2.kmu = nullptr;
            }
            // persistent windowed attention (the per-key K scales come from its conversion items)
            if (splits >= 2 && pkp_on(s, m)) {
                PattnScratch ps = *s.pscr;
                int rows = 0;
                for (int j = 0; j < s.nkv; j++) rows = std::max(rows, pm_rank(s.kv_pm[j], s.pf_p0 + m));
                const int nwin = (rows + ps.w - 1) / ps.w, QT = (m + 127) / 128;
                if (QT > ps.qt_max) ps.qf = nullptr, ps.qsq = nullptr;
                CHECK(kPkpCtrSlot + QT * s.nq * splits <= kPkpCtrInts, "pkp slots");
                int dev = 0, nsm = 0;
                CUDA_CHECK(cudaGetDevice(&dev));
                CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev));
                CUDA_CHECK(cudaMemsetAsync(ps.ctr, 0, (size_t)(kPkpCtrSlot + QT * s.nq * splits) * sizeof(int), st));
                attn_pkp_kernel<<<nsm, 256, kPKSmem, st>>>(q, (const uint8_t*)kc, (const uint8_t*)vc, s2, ps, pos, m, work, nwin);
                return;
            }
            if (fits) pattn_kscale_kernel<<<dim3(164, s.nkv), 256, 0, st>>>((const uint8_t*)kc, s2, pos, m, s2.ksc, s.ksc_ld);
            else s2.ksc = nullptr, s2.kmu = nullptr;
            // windowed precomputed K / V (QE_PATTN_KVPRE=0: off)
            if (pattn_kvpre() == 1 && fits && s.kvq && s.kvh && s.kvw > 0 && s.pf_p0 >= 0 && splits >= 2 && !s2.kmu) {
                int rows = 0;
                for (int j = 0; j < s.nkv; j++) rows = std::max(rows, pm_rank(s.kv_pm[j], s.pf_p0 + m));
                const int nwin = (rows + s.kvw - 1) / s.kvw;
                const int nb = ((m + 127) / 128) * s.nq * splits;
                for (int wi = 0; wi < nwin; wi++) {
                    pattn_kvpre_kernel<<<dim3((s.kvw + 7) / 8, s.nkv), 256, 0, st>>>((const uint8_t*)kc, (const uint8_t*)vc, s2, pos, m,
                                                                                   wi * s.kvw, s.kvq, s.kvh);
                    attn_pkv_kernel<<<nb, 256, kPKSmem, st>>>(q, s.kvq, s.kvh, s2, pos, m, work, wi * s.kvw, wi);
                }
                return;
            }
        }
        if (pf8_pp() && !qk8) {
            attn_pp8_kernel<<<((m + kPPRows - 1) / kPPRows) * s.nq * splits, kPPThreads, kPPSmem, st>>>(
                q, (const uint8_t*)kc, (const uint8_t*)vc, s2, proj, ld, pos, m, out, work);
        } else if (pf8_nw() == 4) {
            if (qk8) launch_pf8<true, 4>(m, splits, q, kc, vc, s2, proj, ld, pos, out, work, st);
            else launch_pf8<false, 4>(m, splits, q, kc, vc, s2, proj, ld, pos, out, work, st);
        } else {
            if (qk8) launch_pf8<true, 8>(m, splits, q, kc, vc, s2, proj, ld, pos, out, work, st);
            else launch_pf8<false, 8>(m, splits, q, kc, vc, s2, proj, ld, pos, out, work, st);
        }
        return;
    }
    const dim3 grid((m + 63) / 64, s.nq, splits);
    if (s.fp8) launch<4, true, false>(grid, q, kc, vc, s, proj, ld, pos, m, out, work, st);
    else launch<4, false, false>(grid, q, kc, vc, s, proj, ld, pos, m, out, work, st);
}

void attention_prefill_combine(const AttnShape& s, const float* proj, int ld, const int* pos, int m, bf16* out,
                               cudaStream_t st, float* work, int splits) {
    int nx = 0;  // exchange q heads
    for (int j = 0; j < s.nkv; j++)
        if (s.kv_x[j] == 3) nx += s.kv_qe[j] - s.kv_qb[j];
    const bool xchg = nx > 0;
    if (xchg) prefill_stats_kernel<<<(m * nx + 255) / 256, 256, 0, st>>>(work, splits, m, s, pos);
    if (splits > 1 || xchg)
        prefill_combine_kernel<<<dim3(m, s.nq), 256, 0, st>>>(work, splits, m, s, proj, ld, out, pos);
}

// The 4-bit cache for the prefill kernels: keys [0, p0 + m) of every local head (shared prefix region, then the
// slot's own) as fp8 rows of the staging arrays (split 0): K stays in the rotated basis (q is rotated too), V is
// rotated back (the prefill kernels write the output themselves). Block: 256 threads, 8 rows of one head, K or V.
__global__ void __launch_bounds__(256) kv4_stage_kernel(const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
                                                        const AttnShape s, const int* __restrict__ pos, int m, int b16) {
    const int j = blockIdx.y, isv = blockIdx.z, d = threadIdx.x;
    const PosMap pm = s.kv_pm[j];
    const int L = pm_rank(pm, pos[0] + m), splitl = pm_rank(pm, s.split);
    const uint8_t* own = (isv ? vc : kc) + head_rows(s, j, s.max_t) * kKv4Row;
    const uint8_t* pre = (const uint8_t*)(isv ? s.vc2 : s.kc2);
    if (pre) pre += head_rows(s, j, s.split) * kKv4Row;
    uint8_t* dst = (isv ? s.k4v : s.k4k) + head_rows(s, j, s.k4cap) * D * (b16 ? 2 : 1);
    const float inv = 1.f / (isv ? s.vs : s.ks);
    __shared__ float h[256];
    for (int i = 0; i < 8; i++) {
        const int r = blockIdx.x * 8 + i;
        if (r >= L) return;  // (block-uniform)
        const uint8_t* row = r < splitl ? pre + (size_t)r * kKv4Row : own + (size_t)(r - splitl) * kKv4Row;
        const int bo = isv ? d >> 1 : (d >> 2) * 2 + (d & 1), sh = isv ? (d & 1) * 4 : (d & 2) * 2;
        const float sc = __half2float(reinterpret_cast<const __half*>(row + 128)[d >> 5]);
        float x = ((float)((row[bo] >> sh) & 15) - 8.f + kKv4Off) * sc;
        if (isv) {  // rotate back: D H x / 16 (H symmetric, D the signs)
            __syncthreads();
            h[d] = x;
            for (int len = 1; len < 256; len <<= 1) {
                __syncthreads();
                const float a = h[d], b = h[d ^ len];
                __syncthreads();
                h[d] = (d & len) ? b - a : a + b;
            }
            __syncthreads();
            x = h[d] * 0.0625f * (((0x9E3779B9u * (unsigned)(d + 1)) >> 31) ? -1.f : 1.f);
        }
        if (b16) reinterpret_cast<bf16*>(dst)[(size_t)r * D + d] = __float2bfloat16(x);
        else dst[(size_t)r * D + d] = __nv_cvt_float_to_fp8(x * inv, __NV_SATFINITE, __NV_E4M3);
    }
}

void attention_prefill(const bf16* q, const void* kc, const void* vc, const AttnShape& s,
                       const float* proj, int ld, const int* pos, int m, bf16* out,
                       cudaStream_t st, float* work, size_t work_floats) {
    if (s.kv4) {
        CHECK(s.k4k && s.k4v && s.k4cap > 0, "4-bit KV cache: no prefill staging arrays");
        int rows = 0;  // local rows to stage: from the host's first position when it is known, else the whole cap
        for (int j = 0; j < s.nkv; j++)
            rows = std::max(rows, (int)pm_cap(s.kv_pm[j], s.pf_p0 >= 0 ? std::min(s.pf_p0 + m, s.k4cap) : s.k4cap));
        // (invariant, not a user-reachable stop: the engine serves at most k4cap - 1024 tokens per conversation and refuses
        // longer requests with a 400 before any prefill)
        CHECK(s.pf_p0 < 0 || s.pf_p0 + m <= s.k4cap, "4-bit KV cache: prefill to %d past the staging cap %d", s.pf_p0 + m, s.k4cap);
        static const int b16 = env_int("QE_KV4_STAGE16", 0);  // test: bf16 staging (the bf16 prefill kernels)
        // (the staged K is rotated, the layer's fp8 K scale was calibrated unrotated: e4m3 is floating, so only the
        // range matters; a 4x smaller scale measured 3.96e-3 vs 4.09e-3 KL, inside the noise: review M3)
        kv4_stage_kernel<<<dim3((rows + 7) / 8, s.nkv, 2), 256, 0, st>>>((const uint8_t*)kc, (const uint8_t*)vc, s, pos, m, b16);
        AttnShape s2 = s;
        s2.kv4 = 0;
        if (b16) s2.fp8 = 0;
        s2.split = 0;
        s2.kc2 = s2.vc2 = nullptr;
        s2.max_t = s.k4cap;
        attention_prefill(q, s.k4k, s.k4v, s2, proj, ld, pos, m, out, st, work, work_floats);
        return;
    }
    bool xchg = false;
    for (int j = 0; j < s.nkv; j++) xchg |= s.kv_x[j] != 0;
    CHECK(!xchg || work, "position-split heads need the prefill work buffer");
    const int splits = attention_prefill_splits(s, m, work_floats, work != nullptr);
    attention_prefill_kernel(q, kc, vc, s, proj, ld, pos, m, out, st, work, splits);
    attention_prefill_combine(s, proj, ld, pos, m, out, st, work, splits);
}

static int dec8d_mode() {
    static const int d8d = env_int("QE_ATTN_DEC8D", 2);
    return d8d;
}
bool attention_dec8d_fused() { return dec8d_mode() == 2; }
// QE_D8_ROWSPLIT=1: one 16-row tile per attn_dec8d block, the tiles of a group in separate blocks
// (grid.y = splits x tiles): more blocks (warps) per SM for the same splits; K/V tiles are read once per row
// tile (the repeats from L2). Every row's arithmetic is unchanged: bit-identical.
static int d8_rowsplit() {  // 0 off, 1 always (microbench), 2 auto: one sequence, gated by context length
    static const int v = env_int("QE_D8_ROWSPLIT", 2);
    return v;
}
static bool has_split_heads(const AttnShape& s) {
    for (int j = 0; j < s.nkv; j++)
        if (s.kv_x[j] == 3) return true;
    return false;
}

void attention_dec8_seg(const AttnSegs& g, const AttnShape& s, int G, cudaStream_t st) {
    const int d8d = dec8d_mode();
    if (s.kv4) {  // the 4-bit cache: attn_dec8d only (the same group-size rule as below)
        const dim3 gd(s.nkv, kAttnSplits, g.n);
        const int rsm = d8_rowsplit();
        if (G > 16 && (rsm == 1 || (rsm == 2 && s.d8rs)))
            attn_dec8d_seg_kernel<1, true><<<dim3(s.nkv, kAttnSplits * ((G + 15) / 16), g.n), kD8Warps * 32, dec8d_smem<1>(), st>>>(g, s, 0);
        else if (G <= 16) attn_dec8d_seg_kernel<1, true><<<gd, kD8Warps * 32, dec8d_smem<1>(), st>>>(g, s);
        else if (G <= 32) attn_dec8d_seg_kernel<2, true><<<gd, kD8Warps * 32, dec8d_smem<2>(), st>>>(g, s);
        else attn_dec8d_seg_kernel<3, true><<<gd, kD8Warps * 32, dec8d_smem<3>(), st>>>(g, s);
        return;
    }
    CHECK(d8d == 2 || !has_split_heads(s), "position-split heads need attn_dec8d (QE_ATTN_DEC8D=2)");
    const dim3 gd(s.nkv, kAttnSplits, g.n);
    const int rsm = d8_rowsplit();
    if (d8d == 2 && G > 16 && (rsm == 1 || (rsm == 2 && s.d8rs))) {
        const dim3 gr(s.nkv, kAttnSplits * ((G + 15) / 16), g.n);
        attn_dec8d_seg_kernel<1><<<gr, kD8Warps * 32, dec8d_smem<1>(), st>>>(g, s, 0);
        return;
    }
    if (d8d == 2 && G <= 16) attn_dec8d_seg_kernel<1><<<gd, kD8Warps * 32, dec8d_smem<1>(), st>>>(g, s);
    else if (d8d == 2 && G <= 32) attn_dec8d_seg_kernel<2><<<gd, kD8Warps * 32, dec8d_smem<2>(), st>>>(g, s);
    else if (G <= 16) launch_dec8_seg<1, kDecKG>(g, s, st);
    else if (G <= 32) launch_dec8_seg<2, kDecKG>(g, s, st);
    else if (d8d) attn_dec8d_seg_kernel<3><<<gd, kD8Warps * 32, dec8d_smem<3>(), st>>>(g, s);
    else launch_dec8_seg<3, kDecKG>(g, s, st);
}

bool attention_dec8_enabled() {
    static const bool on = env_set("QE_ATTN_DEC8") ? env_int("QE_ATTN_DEC8", true) != 0 : true;
    return on;
}

void attention_decode_tc(const bf16* q, const void* kc, const void* vc, const AttnShape& s,
                         const int* pos, int m, float* work, int G, cudaStream_t st) {
    const dim3 grid(s.nkv, kAttnSplits);
    if (s.kv4) {  // the 4-bit cache: attn_dec8d only (the same group-size rule as below)
        CHECK(!s.sib, "tree steps need the fp8 cache");
        const dim3 gd(s.nkv, kAttnSplits);
        const int rsm = d8_rowsplit();
        const uint8_t *k8 = (const uint8_t*)kc, *v8 = (const uint8_t*)vc;
        if (G > 16 && (rsm == 1 || (rsm == 2 && s.d8rs)))
            attn_dec8d_kernel<1, true><<<dim3(s.nkv, kAttnSplits * ((G + 15) / 16)), kD8Warps * 32, dec8d_smem<1>(), st>>>(q, k8, v8, s, pos, m, work, 0);
        else if (G <= 16) attn_dec8d_kernel<1, true><<<gd, kD8Warps * 32, dec8d_smem<1>(), st>>>(q, k8, v8, s, pos, m, work);
        else if (G <= 32) attn_dec8d_kernel<2, true><<<gd, kD8Warps * 32, dec8d_smem<2>(), st>>>(q, k8, v8, s, pos, m, work);
        else attn_dec8d_kernel<3, true><<<gd, kD8Warps * 32, dec8d_smem<3>(), st>>>(q, k8, v8, s, pos, m, work);
        return;
    }
    if (s.fp8 && attention_dec8_enabled()) {
        // attn_dec8d for every group size (one summation order for any number of verified rows);
        // QE_ATTN_DEC8D=0 / 1: the older attn_dec8 for all / for G <= 32
        const int d8d = dec8d_mode();
        CHECK(d8d == 2 || !has_split_heads(s), "position-split heads need attn_dec8d (QE_ATTN_DEC8D=2)");
        const dim3 gd(s.nkv, kAttnSplits);
        const int rsm = d8_rowsplit();
        // [q27-sib] tree steps: the leaf pass after the step's attention (same work buffer; it overwrites one split of
        // each leaf row)
        auto leaf_pass = [&] {
            if (!s.sib || m != 8) return;
            CHECK(d8d == 2, "tree steps need attn_dec8d (QE_ATTN_DEC8D=2)");
            attn_dec8d_leaf_kernel<<<dim3(s.nkv, (G + 15) / 16, 3), kD8Warps * 32, dec8d_smem<1>(), st>>>(
                q, (const uint8_t*)kc, (const uint8_t*)vc, s, pos, m, work);
        };
        if (d8d == 2 && G > 16 && (rsm == 1 || (rsm == 2 && s.d8rs))) {
            attn_dec8d_kernel<1><<<dim3(s.nkv, kAttnSplits * ((G + 15) / 16)), kD8Warps * 32, dec8d_smem<1>(), st>>>(
                q, (const uint8_t*)kc, (const uint8_t*)vc, s, pos, m, work, 0);
            leaf_pass();
            return;
        }
        if (d8d == 2 && G <= 16)
            attn_dec8d_kernel<1><<<gd, kD8Warps * 32, dec8d_smem<1>(), st>>>(q, (const uint8_t*)kc, (const uint8_t*)vc, s, pos, m, work);
        else if (d8d == 2 && G <= 32)
            attn_dec8d_kernel<2><<<gd, kD8Warps * 32, dec8d_smem<2>(), st>>>(q, (const uint8_t*)kc, (const uint8_t*)vc, s, pos, m, work);
        else if (G <= 16) launch_dec8<1, kDecKG>(q, kc, vc, s, pos, m, work, st);
        else if (G <= 32) launch_dec8<2, kDecKG>(q, kc, vc, s, pos, m, work, st);
        else if (d8d)
            attn_dec8d_kernel<3><<<gd, kD8Warps * 32, dec8d_smem<3>(), st>>>(q, (const uint8_t*)kc, (const uint8_t*)vc, s, pos, m, work);
        else launch_dec8<3, kDecKG>(q, kc, vc, s, pos, m, work, st);
        leaf_pass();
        return;
    }
    CHECK(!s.sib, "tree steps need the fp8 decode attention");
    if (s.fp8) {
        if (G <= 16) launch<1, true, true>(grid, q, kc, vc, s, nullptr, 0, pos, m, nullptr, work, st);
        else if (G <= 32) launch<2, true, true>(grid, q, kc, vc, s, nullptr, 0, pos, m, nullptr, work, st);
        else launch<3, true, true>(grid, q, kc, vc, s, nullptr, 0, pos, m, nullptr, work, st);
    } else {
        if (G <= 16) launch<1, false, true>(grid, q, kc, vc, s, nullptr, 0, pos, m, nullptr, work, st);
        else if (G <= 32) launch<2, false, true>(grid, q, kc, vc, s, nullptr, 0, pos, m, nullptr, work, st);
        else launch<3, false, true>(grid, q, kc, vc, s, nullptr, 0, pos, m, nullptr, work, st);
    }
}

