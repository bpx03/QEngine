//@ Shared GEMM kernels (27B prefill, Flash-Next / Qwen4 dense GEMMs): tile buffers, W4A8 selection, split-K plan, pre-quant. Lines 3367-4153 of gemm.cu before the gemm split.
//@ Holds: TlBuf, W4A8 class selection (QE_PREFILL_INT8), SkPlan, PreQuant and the launch choice.
//@ Piece of gemm.cu, included there inside the anonymous namespace; not a standalone file.
template <typename T>
struct TlBuf {
    T* p = nullptr;
    size_t n = 0;
    ~TlBuf() { if (p) cudaFree(p); }
};
thread_local TlBuf<float> tl_splitk_buf;
#define tl_splitk tl_splitk_buf.p
#define tl_splitk_n tl_splitk_buf.n

// One configuration of the W4 GEMM: token tile TB, warp layout WT, split-K count ks.
thread_local TlBuf<__half> tl_xh_buf;
thread_local TlBuf<float> tl_xs_buf;
#define tl_xh tl_xh_buf.p
#define tl_xs tl_xs_buf.p
#define tl_xh_n tl_xh_buf.n
bool g_gemm_h16 = [] {
    return env_int("QE_GEMM_H16", 1) != 0;
}();

// ---- W4A8 selection (QE_PREFILL_INT8: 1/all (default) | 0 | comma list of classes
// gu,in,out,down,fc; QE_PREFILL_INT8_G: activation group 32 / 64 (default) / 128, per class as
// "gu=64,in=64,out=32,down=32")
thread_local TlBuf<int8_t> tl_xq_buf;
thread_local TlBuf<float> tl_xqs_buf;
enum { I8_GU = 1, I8_IN = 2, I8_OUT = 4, I8_DOWN = 8, I8_FC = 16 };
int g_i8_mask = [] {
    const char* e = env_str("QE_PREFILL_INT8");
    if (!e || !*e || !strcmp(e, "1") || !strcmp(e, "all")) return 31;
    if (!strcmp(e, "0")) return 0;
    int m = 0;
    for (const char* p = e; *p;) {
        const char* q = strchr(p, ',');
        const size_t n = q ? (size_t)(q - p) : strlen(p);
        if (!strncmp(p, "gu", n)) m |= I8_GU;
        else if (!strncmp(p, "in", n)) m |= I8_IN;
        else if (!strncmp(p, "out", n)) m |= I8_OUT;
        else if (!strncmp(p, "down", n)) m |= I8_DOWN;
        else if (!strncmp(p, "fc", n)) m |= I8_FC;
        p = q ? q + 1 : p + n;
    }
    return m;
}();
// activation group per class: QE_PREFILL_INT8_G = "64" (all) or "gu=64,in=64,out=32,down=32,fc=64"
int g_i8_group[32] = {};
int i8_group_init = [] {
    const char* e = env_str("QE_PREFILL_INT8_G");
    auto valid = [](int g) { return (g == 64 || g == 128) ? g : 32; };
    int all = valid(e && !strchr(e, '=') ? env_int("QE_PREFILL_INT8_G", 64) : 64);
    for (int c = 0; c < 32; c++) g_i8_group[c] = all;
    if (e && strchr(e, '=')) {
        for (const char* p = e; *p;) {
            const char* q = strchr(p, ',');
            const size_t n = q ? (size_t)(q - p) : strlen(p);
            const char* eq = (const char*)memchr(p, '=', n);
            if (eq) {
                const size_t k = eq - p;
                const int g = valid(atoi(eq + 1));
                if (!strncmp(p, "gu", k)) g_i8_group[I8_GU] = g;
                else if (!strncmp(p, "in", k)) g_i8_group[I8_IN] = g;
                else if (!strncmp(p, "out", k)) g_i8_group[I8_OUT] = g;
                else if (!strncmp(p, "down", k)) g_i8_group[I8_DOWN] = g;
                else if (!strncmp(p, "fc", k)) g_i8_group[I8_FC] = g;
            }
            p = q ? q + 1 : p + n;
        }
    }
    return 0;
}();
// class of a prefill matrix by shape (Qwen3.8-27B: hidden 5120, mixer K 2048, MTP fc K 10240)
int i8_class(const W4& w) {
    if (w.glu) return I8_GU;
    if (w.k == 2048) return I8_OUT;
    if (w.k == 5120) return I8_IN;
    if (w.k == 10240) return I8_FC;
    return I8_DOWN;
}
bool i8_use(const W4& w) { return (g_i8_mask & i8_class(w)) != 0 && w.k % BKI == 0; }

// Epilogue of the split tiles of a persistent launch: c (or the GLU activation) of tile
// full + r = sum over parts (fixed order) of the fp32 partials wsp[(r * parts + p)][ROWS][TB].
// One thread per output element (row fastest: coalesced stores; the partials come from L2).
// tokmajor: partials stored [TB][ROWS] (gemm_i8t_kernel) instead of [ROWS][TB]
__global__ void sk_reduce_kernel(const float* __restrict__ wsp, int parts, int rem, int full, int rb,
                                 int ROWS, int TB, int N, int T, float* __restrict__ c, int ldc,
                                 bool glu, bool tokmajor, int grp_rows, bool o16 = false) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    const int orows = glu ? ROWS / 2 : ROWS;  // outputs per token of a tile
    if (i >= (size_t)rem * orows * TB) return;
    const int r = i / ((size_t)orows * TB), lt = (i / orows) % TB, o = i % orows;
    const int tile = full + r;
    int rbi, tbi;
    if (tokmajor) {  // gemm_i8t_kernel's tile order (groups of grp_rows row blocks)
        const int GRP = min(grp_rows, rb);
        const int tbn = (T + TB - 1) / TB, grp = tile / (GRP * tbn);
        const int gsz = min(GRP, rb - grp * GRP), idx = tile - grp * GRP * tbn;
        tbi = idx / gsz;
        rbi = grp * GRP + idx % gsz;
    } else {
        rbi = tile % rb;
        tbi = tile / rb;
    }
    const int row0 = rbi * ROWS, tok = tbi * TB + lt;
    if (tok >= T) return;
    const size_t rs = tokmajor ? 1 : TB;  // element stride along rows
    const float* p0 = wsp + (size_t)r * parts * ROWS * TB + (tokmajor ? (size_t)lt * ROWS : (size_t)lt);
    const size_t ps = (size_t)ROWS * TB;
    if (glu) {  // activation column o of the tile <- gate row (o / 8) * 16 + o % 8, up row + 8
        const int lr = (o / 8) * 16 + o % 8;
        if (row0 + lr >= N) return;
        float gv = 0.f, uv = 0.f;
        for (int p = 0; p < parts; p++) {
            gv += p0[p * ps + (size_t)lr * rs];
            uv += p0[p * ps + (size_t)(lr + 8) * rs];
        }
        reinterpret_cast<bf16*>(c)[(size_t)tok * ldc + row0 / 2 + o] = __float2bfloat16(gv / (1.f + __expf(-gv)) * uv);
        return;
    }
    if (row0 + o >= N) return;
    float v = 0.f;
    for (int p = 0; p < parts; p++) v += p0[p * ps + (size_t)o * rs];
    if (o16) reinterpret_cast<bf16*>(c)[(size_t)tok * ldc + row0 + o] = __float2bfloat16(v);
    else c[(size_t)tok * ldc + row0 + o] = v;
}

int g_i8_direct = [] { return env_int("QE_PREFILL_INT8_DIRECT", 0); }();
// gemm_i8t_kernel tile order: groups of QE_I8_GRP row blocks (token blocks inside a group) so the
// concurrently running blocks share weights and activations in L2; 0 / large = row block fastest
int g_i8_grp = [] { const int v = env_int("QE_I8_GRP", 8); return v > 0 ? v : 1 << 20; }();
// persistent grid (QE_GEMM_SK_BLOCKS, default 82 = all SMs; measured better than leaving 4 SMs
// to the overlapped all-reduce blocks, 8K prefill 1384 vs 1406 ms) and the number of workers the
// decomposition assumes (QE_GEMM_SK_WORKERS, default = blocks)
int g_sk_blocks = [] { return env_int("QE_GEMM_SK_BLOCKS", 82); }();
int g_sk_workers = [] { return env_int("QE_GEMM_SK_WORKERS", 0); }();
thread_local TlBuf<int> tl_sk_ctr_buf;
thread_local TlBuf<float> tl_sk_ws_buf;
constexpr int kSkCtrs = 256;  // [0]: unit counter, [1 + r]: stream-K tickets of split tile r (SKF)

// Work decomposition of a persistent launch: full tiles, then the remainder tiles split into
// `parts` K-ranges so that the last wave fills the grid (cost model: waves of the split units
// times the unit length plus a fixed per-unit overhead of ~3 stages).
int g_sk_maxparts_rt = 0;  // (bench) run-time cap of the stream-K split count, 0 = QE_SK_MAXPARTS / default
struct SkPlan { int grid, full, rem, parts; };
SkPlan sk_plan(int tiles, int nkt, int per_sm = 1, int min_nk = 1) {
    const int skb = env_int("QE_GEMM_SK_BLOCKS", g_sk_blocks);  // per call: in-process A/B
    const int B = std::max(1, skb) * per_sm, P = (g_sk_workers > 0 ? g_sk_workers : B / per_sm) * per_sm;
    SkPlan pl{std::min(B, tiles), (tiles / P) * P, tiles % P, 1};
    if (pl.rem) {
        double best = 1e30;
        static const int maxp_env = [] { return env_set("QE_SK_MAXPARTS") ? std::max(1, env_int("QE_SK_MAXPARTS", 64)) : 64; }();
        const int maxp = g_sk_maxparts_rt > 0 ? g_sk_maxparts_rt : maxp_env;
        for (int parts = 1; parts <= std::min(std::min(nkt / min_nk, 64), maxp); parts++) {
            const int waves = (pl.rem * parts + P - 1) / P;
            // split units: pipeline prologue ~3 stages each; the reduction kernel reads all
            // partials of rem tiles (~1 stage per 8 tile-parts, measured ~40 us per 56 x 4)
            const double cost = waves * ((double)nkt / parts + 3.0) +
                                (parts > 1 ? 4.0 + pl.rem * parts / 8.0 : 0.0);
            if (cost < best - 1e-9) { best = cost; pl.parts = parts; }
        }
        if (pl.parts == 1) { pl.full = tiles; pl.rem = 0; }
        pl.grid = std::min(B, pl.full + pl.rem * pl.parts);
    }
    return pl;
}

// Input quantized by its producer (the deferred all-reduce tail writes xn and, when the next
// GEMM runs W4A8, also the int8 rows + scales): one pending entry per device thread, consumed
// by the first gemm_i8_cfg call with the same x pointer, rows, k and group.
struct PreQuant { const bf16* x = nullptr; int t = 0, k = 0, G = 0; int8_t* xq = nullptr; float* xsc = nullptr; bool zeroed = false, must = false; };
thread_local PreQuant tl_prequant;
thread_local TlBuf<int8_t> tl_pq_xq_buf;
thread_local TlBuf<float> tl_pq_xs_buf;
// bf16 output of non-GLU prefill GEMMs (gemm_set_out_bf16): written by gemm_i8v_kernel / sk_reduce directly,
// converted from an fp32 scratch result on the other paths
thread_local bool tl_out16 = false;
thread_local TlBuf<float> tl_o16_buf;
__global__ void f32_to_bf16_kernel(const float* __restrict__ src, int n, int t, bf16* __restrict__ dst, int ldd) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)n * t) return;
    const int r = i / n, col = i % n;
    dst[(size_t)r * ldd + col] = __float2bfloat16(src[i]);
}
bool g_i8_fuse = [] { return env_int("QE_PREFILL_INT8_FUSE", 1) != 0; }();
// GLU epilogue quantizes the activations for the down GEMM (gemm_i8v_kernel; QE_I8_GLUQ=0 disables)
bool g_i8_gluq = [] { return env_int("QE_I8_GLUQ", 1) != 0; }();
thread_local TlBuf<int8_t> tl_gq_xq_buf;
thread_local bool tl_gluq_var = false;  // set by gemm_i8_dispatch: only the engine variant (100) quantizes in the GLU epilogue
thread_local TlBuf<float> tl_gq_xs_buf;

// load time (before the expert budget): grow this thread's W8A8 GEMM workspaces to t_max rows of k_max inputs and the
// stream-K workspace to skws_bytes, so serving does not allocate them later (see tl_alloc)
void tl_reserve_ws(int t_max, int k_max, size_t skws_bytes) {
    const size_t t16 = (size_t)(t_max + 15) / 16 * 16;
    const size_t ns = std::max({t16 * i8v_rec_floats(k_max, 64, true), t16 * i8v_rec_floats(k_max, 64, false),
                                (size_t)t_max * i8_rec_floats(k_max, 64), (size_t)t_max * i8_rec_floats(k_max, 128),
                                t16 * i8v_rec_floats(k_max, 32, true), (size_t)t_max * i8_rec_floats(k_max, 32)});
    tl_reserve("tl_xq_buf", (size_t)t_max * k_max);
    tl_reserve("tl_xqs_buf", ns * 4);
    tl_reserve("tl_sk_ctr_buf", kSkCtrs * sizeof(int));
    tl_reserve("tl_sk_ws_buf", skws_bytes);
}

// VF: gemm_i8v_kernel with HM = VF - 2 (2: shifted, 3: in-place u8 + C_hi records, 4: signed in place); MBV: mbarrier pipeline
template <int TB, int WT, int G, bool DIRECT, bool TR, int ABL = 0, int CCB = 64, int MINB = 1, int NST = STAGES, int NWB = 3, bool WREG = true, bool WS = false, int VF = 0, int MBV = 0>
void gemm_i8_cfg(const W4& w, const bf16* x, int ldx, float* c, int ldc, int t, int ks,
                 cudaStream_t st) {
    (void)ks;  // split-K is handled by the persistent decomposition
    const int rb = (w.n + block_rows<WT>() - 1) / block_rows<WT>(), tb = (t + TB - 1) / TB;
    const int nkt = w.k / BKI;
    const SkPlan pl = sk_plan(rb * tb, nkt, MINB, (VF >= 2 && VF <= 4 && (MBV & 8)) ? 3 : 1);
    const size_t need = (size_t)t * w.k;
    if (need > tl_xq_buf.n) {
        if (tl_xq_buf.p) tl_retire(tl_xq_buf.p);
        tl_xq_buf.n = tl_alloc((void**)&tl_xq_buf.p, need, "tl_xq_buf");
    }
    const size_t needs = VF ? (size_t)((t + 15) / 16 * 16) * i8v_rec_floats(w.k, G, VF == 3) : (size_t)t * i8_rec_floats(w.k, G);
    if (needs > tl_xqs_buf.n) {
        if (tl_xqs_buf.p) tl_retire(tl_xqs_buf.p);
        tl_xqs_buf.n = tl_alloc((void**)&tl_xqs_buf.p, needs * 4, "tl_xqs_buf") / 4;
    }
    if (!tl_sk_ctr_buf.p) {
        tl_alloc((void**)&tl_sk_ctr_buf.p, kSkCtrs * sizeof(int), "tl_sk_ctr_buf");
        tl_sk_ctr_buf.n = kSkCtrs;
    }
    const int8_t* xq = tl_xq_buf.p;
    const float* xsc = tl_xqs_buf.p;
    bool pre = false, zeroed = false;
    if (tl_prequant.x == x && tl_prequant.t == t && tl_prequant.k == w.k && tl_prequant.G == G) {
        xq = tl_prequant.xq;
        xsc = tl_prequant.xsc;
        pre = true;
        zeroed = tl_prequant.zeroed;
    }
    // an external int8 input (owner-finished AR: the bf16 rows were never written) must be consumed
    CHECK(pre || !tl_prequant.must || tl_prequant.x == nullptr, "prequantized input not consumed (x %p)", (const void*)tl_prequant.x);
    tl_prequant.x = nullptr;  // consumed (or stale)
    const size_t needw = (size_t)pl.rem * pl.parts * block_rows<WT>() * TB;
    if (needw > tl_sk_ws_buf.n) {
        if (tl_sk_ws_buf.p) tl_retire(tl_sk_ws_buf.p);
        tl_sk_ws_buf.n = tl_alloc((void**)&tl_sk_ws_buf.p, needw * sizeof(float), "tl_sk_ws_buf") / sizeof(float);
    }
    // GLU GEMM (gemm_i8v_kernel, 256-row blocks, no split tiles): quantize the activations for the down GEMM in
    // the epilogue and hand them over like the AR-tail quantizer does (QE_I8_GLUQ=0: down runs its pre-pass)
    int8_t* gq = nullptr;
    float* gsc = nullptr;
    if constexpr (VF >= 2 && VF <= 4) {
        if (w.glu && g_i8_gluq && tl_gluq_var && WT == 1 && w.n % 256 == 0 && pl.rem == 0 && (g_i8_mask & I8_DOWN) &&
            g_i8_group[I8_DOWN] == 64) {
            const int K2 = w.n / 2;
            const size_t nq = (size_t)t * K2, ns = (size_t)((t + 15) / 16 * 16) * i8v_rec_floats(K2, 64, false);
            if (nq > tl_gq_xq_buf.n) {
                if (tl_gq_xq_buf.p) tl_retire(tl_gq_xq_buf.p);
                tl_alloc((void**)&tl_gq_xq_buf.p, nq, "tl_gq_xq_buf");
                tl_gq_xq_buf.n = nq;
            }
            if (ns > tl_gq_xs_buf.n) {
                if (tl_gq_xs_buf.p) tl_retire(tl_gq_xs_buf.p);
                tl_alloc((void**)&tl_gq_xs_buf.p, ns * 4, "tl_gq_xs_buf");
                tl_gq_xs_buf.n = ns;
            }
            gq = tl_gq_xq_buf.p;
            gsc = tl_gq_xs_buf.p;
        }
    }
    // (merge prefill-night-combo: ar_finish zeroes only the unit counter ctr[0] (prefill-rest, QE_I8_CTR_FUSE); the
    // stream-K tickets of the bench-only SKF variant need the full memset)
    constexpr bool SKFV = VF >= 2 && VF <= 4 && (MBV & 131072);
    const int nctr = SKFV && pl.rem ? 1 + pl.rem : 1;
    CHECK(nctr <= kSkCtrs, "stream-K tickets %d", nctr);
    if (pre) { if (!zeroed || nctr > 1) CUDA_CHECK(cudaMemsetAsync(tl_sk_ctr_buf.p, 0, nctr * sizeof(int), st)); }
    else if constexpr (VF != 0) x_to_i8_kernel<G, VF == 3 ? 3 : 2><<<t, 256, 0, st>>>(x, ldx, w.k, tl_xq_buf.p, tl_xqs_buf.p, tl_sk_ctr_buf.p, nctr);
    else if constexpr (TR) x_to_i8_kernel<G><<<t, 256, 0, st>>>(x, ldx, w.k, tl_xq_buf.p, tl_xqs_buf.p, tl_sk_ctr_buf.p, 1);
    else x_to_i8_old_kernel<G><<<t, 256, 0, st>>>(x, ldx, w.k, tl_xq_buf.p, tl_xqs_buf.p, tl_sk_ctr_buf.p, 1);
    constexpr size_t smem = VF == 20 ? i8c_smem<WT, TB, G, NST>() : VF >= 10 ? i8w_smem<TB, G, VF - 10, NST>() : VF ? i8v_smem<WT, TB, G, VF - 2, NST, MBV>() : WS ? i8ws_smem<WT, TB, G, NST>() : TR ? i8t_smem<WT, TB, G, NST, NWB, WREG>()
                                : (size_t)STAGES * TB * (128 + 8 * (G == 128 ? 2 : 128 / G)) + 2 * kThreads * 64 + 2 * 8 * 64;
    static thread_local bool attr = false;  // per device (thread == device)
    if (!attr) {
        if constexpr (VF == 20) CUDA_CHECK(cudaFuncSetAttribute(gemm_i8c_kernel<WT, TB, G, MINB, NST>,
                                                cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        else if constexpr (VF >= 10) CUDA_CHECK(cudaFuncSetAttribute(gemm_i8w_kernel<TB, G, VF - 10, MBV, NST>,
                                                cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        else if constexpr (VF != 0) CUDA_CHECK(cudaFuncSetAttribute(gemm_i8v_kernel<WT, TB, G, VF - 2, MINB, NST, MBV>,
                                                cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        else if constexpr (WS) CUDA_CHECK(cudaFuncSetAttribute(gemm_i8ws_kernel<WT, TB, G, NST>,
                                                cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        else if constexpr (TR) CUDA_CHECK(cudaFuncSetAttribute(gemm_i8t_kernel<WT, TB, G, CCB, ABL, MINB, NST, NWB, WREG>,
                                                cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        else CUDA_CHECK(cudaFuncSetAttribute(gemm_i8_kernel<WT, TB, G, DIRECT>,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        attr = true;
    }
    if (env_str("QE_GEMM_DEBUG"))
        fprintf(stderr, "gemm i8%s n=%d k=%d t=%d tb=%d wt=%d G=%d: tiles %d grid %d full %d rem %d parts %d\n",
                TR ? "t" : "", w.n, w.k, t, TB, WT, G, rb * tb, pl.grid, pl.full, pl.rem, pl.parts);
    if constexpr (VF == 20)
        gemm_i8c_kernel<WT, TB, G, MINB, NST><<<pl.grid, kThreads, smem, st>>>(
            w.q, w.s, w.n, w.k, xq, reinterpret_cast<const float4*>(xsc), t, c, ldc, w.glu, tl_sk_ctr_buf.p,
            tl_sk_ws_buf.p, pl.full, pl.parts, g_i8_grp);
    else if constexpr (VF >= 10)
        gemm_i8w_kernel<TB, G, VF - 10, MBV, NST><<<pl.grid, kWThreads, smem, st>>>(
            w.q, w.s, w.n, w.k, xq, reinterpret_cast<const float4*>(xsc), t, c, ldc, w.glu, tl_sk_ctr_buf.p,
            tl_sk_ws_buf.p, pl.full, pl.parts, g_i8_grp);
    else if constexpr (VF != 0)
        gemm_i8v_kernel<WT, TB, G, VF - 2, MINB, NST, MBV><<<pl.grid, kThreads, smem, st>>>(
            w.q, w.s, w.n, w.k, xq, reinterpret_cast<const float4*>(xsc), t, c, ldc, w.glu, tl_sk_ctr_buf.p,
            tl_sk_ws_buf.p, pl.full, pl.parts, g_i8_grp, gq, gsc, tl_out16 && !w.glu);
    else if constexpr (WS)
        gemm_i8ws_kernel<WT, TB, G, NST><<<pl.grid, kWsThreads, smem, st>>>(
            w.q, w.s, w.n, w.k, xq, reinterpret_cast<const float4*>(xsc), t, c, ldc, w.glu, tl_sk_ctr_buf.p,
            tl_sk_ws_buf.p, pl.full, pl.parts, g_i8_grp);
    else if constexpr (TR)
        gemm_i8t_kernel<WT, TB, G, CCB, ABL, MINB, NST, NWB, WREG><<<pl.grid, kThreads, smem, st>>>(
            w.q, w.s, w.n, w.k, xq, reinterpret_cast<const float4*>(xsc), t, c, ldc, w.glu, tl_sk_ctr_buf.p,
            tl_sk_ws_buf.p, pl.full, pl.parts, g_i8_grp);
    else
        gemm_i8_kernel<WT, TB, G, DIRECT><<<pl.grid, kThreads, smem, st>>>(
            w.q, w.s, w.n, w.k, xq, xsc, t, c, ldc, w.glu, tl_sk_ctr_buf.p,
            tl_sk_ws_buf.p, pl.full, pl.parts);
    if (gq) tl_prequant = PreQuant{reinterpret_cast<const bf16*>(c), t, w.n / 2, 64, gq, gsc};
    if (pl.rem && !SKFV) {
        const size_t n = (size_t)pl.rem * (w.glu ? block_rows<WT>() / 2 : block_rows<WT>()) * TB;
        sk_reduce_kernel<<<(n + 255) / 256, 256, 0, st>>>(tl_sk_ws_buf.p, pl.parts, pl.rem, pl.full, rb,
                                                          block_rows<WT>(), TB, w.n, t, c, ldc, w.glu, TR, g_i8_grp,
                                                          VF >= 2 && VF <= 4 && tl_out16 && !w.glu);
    }
}
// W8A8 GEMM of a Q8 matrix (INT8 checkpoint): gemm_i8_kernel<..., Q8> after its own pre-pass (x_to_i8_old_kernel:
// {sx, -M sx} records). Persistent stream-K as the W4A8 kernels; the weight double buffer is 2 x 32 KB, so TB <= 64.
// The producers' W4A8 prequantization is off for Q8 models (gemm_q8_model), the GLU epilogue writes bf16 as usual.
template <int TB, int WT, int G>
void gemm_q8_cfg(const W4& w, const bf16* x, int ldx, float* c, int ldc, int t, cudaStream_t st) {
    static_assert(TB <= 64, "Q8 W8A8 smem");
    const int rb = (w.n + block_rows<WT>() - 1) / block_rows<WT>(), tb = (t + TB - 1) / TB;
    const int nkt = w.k / BKI;
    const SkPlan pl = sk_plan(rb * tb, nkt);
    const size_t need = (size_t)t * w.k, needs = (size_t)t * i8_rec_floats(w.k, G);
    if (need > tl_xq_buf.n) {
        if (tl_xq_buf.p) tl_retire(tl_xq_buf.p);
        tl_xq_buf.n = tl_alloc((void**)&tl_xq_buf.p, need, "tl_xq_buf");
    }
    if (needs > tl_xqs_buf.n) {
        if (tl_xqs_buf.p) tl_retire(tl_xqs_buf.p);
        tl_xqs_buf.n = tl_alloc((void**)&tl_xqs_buf.p, needs * 4, "tl_xqs_buf") / 4;
    }
    if (!tl_sk_ctr_buf.p) {
        tl_alloc((void**)&tl_sk_ctr_buf.p, kSkCtrs * sizeof(int), "tl_sk_ctr_buf");
        tl_sk_ctr_buf.n = kSkCtrs;
    }
    const size_t needw = (size_t)pl.rem * pl.parts * block_rows<WT>() * TB;
    if (needw > tl_sk_ws_buf.n) {
        if (tl_sk_ws_buf.p) tl_retire(tl_sk_ws_buf.p);
        tl_sk_ws_buf.n = tl_alloc((void**)&tl_sk_ws_buf.p, needw * sizeof(float), "tl_sk_ws_buf") / sizeof(float);
    }
    tl_prequant.x = nullptr;  // (never registered for Q8 models; a stale entry must not reach a later W4 GEMM)
    x_to_i8_old_kernel<G><<<t, 256, 0, st>>>(x, ldx, w.k, tl_xq_buf.p, tl_xqs_buf.p, tl_sk_ctr_buf.p, 1);
    constexpr size_t smem = (size_t)STAGES * TB * (128 + 8 * (G == 128 ? 2 : 128 / G)) + 2 * kThreads * 128 + 2 * 8 * 64;
    static_assert(smem <= 99 * 1024, "Q8 W8A8 smem");
    static thread_local bool attr = false;  // per device (thread == device)
    if (!attr) {
        CUDA_CHECK(cudaFuncSetAttribute(gemm_i8_kernel<WT, TB, G, false, true>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        attr = true;
    }
    if (env_str("QE_GEMM_DEBUG"))
        fprintf(stderr, "gemm q8a8 n=%d k=%d t=%d tb=%d wt=%d G=%d: tiles %d grid %d full %d rem %d parts %d\n", w.n, w.k,
                t, TB, WT, G, rb * tb, pl.grid, pl.full, pl.rem, pl.parts);
    gemm_i8_kernel<WT, TB, G, false, true><<<pl.grid, kThreads, smem, st>>>(
        w.q, w.s, w.n, w.k, tl_xq_buf.p, tl_xqs_buf.p, t, c, ldc, w.glu, tl_sk_ctr_buf.p, tl_sk_ws_buf.p, pl.full,
        pl.parts);
    if (pl.rem) {
        const size_t n = (size_t)pl.rem * (w.glu ? block_rows<WT>() / 2 : block_rows<WT>()) * TB;
        sk_reduce_kernel<<<(n + 255) / 256, 256, 0, st>>>(tl_sk_ws_buf.p, pl.parts, pl.rem, pl.full, rb,
                                                          block_rows<WT>(), TB, w.n, t, c, ldc, w.glu, false, g_i8_grp,
                                                          false);
    }
}
// candidates ci (gemm_run): 0 = 256 rows x 32 tokens, 1 = 256 x 64, 2 = 128 x 64, 3 = 128 x 32
template <int G>
void gemm_q8_run(int ci, const W4& w, const bf16* x, int ldx, float* c, int ldc, int t, cudaStream_t st) {
    switch (ci) {
        case 0: gemm_q8_cfg<32, 1, G>(w, x, ldx, c, ldc, t, st); break;
        case 1: gemm_q8_cfg<64, 1, G>(w, x, ldx, c, ldc, t, st); break;
        case 2: gemm_q8_cfg<64, 2, G>(w, x, ldx, c, ldc, t, st); break;
        default: gemm_q8_cfg<32, 2, G>(w, x, ldx, c, ldc, t, st); break;
    }
}
void gemm_q8_dispatch(int ci, int G, const W4& w, const bf16* x, int ldx, float* c, int ldc, int t, cudaStream_t st) {
    if (G == 128) gemm_q8_run<128>(ci, w, x, ldx, c, ldc, t, st);
    else if (G == 64) gemm_q8_run<64>(ci, w, x, ldx, c, ldc, t, st);
    else gemm_q8_run<32>(ci, w, x, ldx, c, ldc, t, st);
}
// kernel variant: QE_PREFILL_INT8_KERNEL = 2 (gemm_i8v_kernel, default) | 1 (gemm_i8t_kernel) | 0 (gemm_i8_kernel)
int g_i8_kernel = [] { return env_int("QE_PREFILL_INT8_KERNEL", 2); }();
// bench variant (gemm_i8_dispatch) that QE_PREFILL_INT8_KERNEL=2 runs: 100 = gemm_i8v_kernel with the
// engine configuration below (high nibbles signed in place, mbarrier pipeline), any group size
constexpr int kI8vVar = 100;
// candidates of the W4A8 kernels by index ci (as gemm_run): the old kernel shares the fp16
// path's tiles; the new one keeps the warp tile at <= 64 tokens x 32 rows (ci 2 = 128 x 128
// block of 2 x 4 warps, ci 3 = 128 rows x 64 tokens) and needs TB <= 64 for G = 32 (smem).
template <int TB, int WT, int G, int CCB = 64>
void gemm_i8t_cfg(const W4& w, const bf16* x, int ldx, float* c, int ldc, int t, cudaStream_t st) {
    if constexpr (i8t_smem<WT, TB, G>() <= 99 * 1024) gemm_i8_cfg<TB, WT, G, false, true, 0, CCB>(w, x, ldx, c, ldc, t, 1, st);
    else gemm_i8_cfg<64, 1, G, false, true, 0, CCB>(w, x, ldx, c, ldc, t, 1, st);
}
// ci 0: 256 rows x 32 tokens; 1: 256 x 64 (the usual winner); 2: 128 x 64 (2 x 4 warps of
// 32 x 32); 3: 128 x 64 with 2 blocks per SM (128 registers). The 256 x 128 block (warp 32 x 128)
// needs 128 fp32 + 32 int accumulators and spills at 255 registers (122 TOPS): not offered.
template <int G, int VF, int MBV = 0>
void gemm_i8v_run(int ci, const W4& w, const bf16* x, int ldx, float* c, int ldc, int t, cudaStream_t st) {
    switch (ci) {
        case 0: gemm_i8_cfg<32, 1, G, false, true, 0, 64, 1, STAGES, 3, true, false, VF, MBV>(w, x, ldx, c, ldc, t, 1, st); break;
        case 1: gemm_i8_cfg<64, 1, G, false, true, 0, 64, 1, STAGES, 3, true, false, VF, MBV>(w, x, ldx, c, ldc, t, 1, st); break;
        case 2: gemm_i8_cfg<64, 2, G, false, true, 0, 64, 1, STAGES, 3, true, false, VF, MBV>(w, x, ldx, c, ldc, t, 1, st); break;
        default: gemm_i8_cfg<64, 2, G, false, true, 0, 64, 2, STAGES, 3, true, false, VF, MBV>(w, x, ldx, c, ldc, t, 1, st); break;
    }
}
template <int G>
void gemm_i8t_run(int ci, const W4& w, const bf16* x, int ldx, float* c, int ldc, int t, cudaStream_t st) {
    switch (ci) {
        case 0: gemm_i8t_cfg<32, 1, G>(w, x, ldx, c, ldc, t, st); break;
        case 1: gemm_i8t_cfg<64, 1, G>(w, x, ldx, c, ldc, t, st); break;
        case 2: gemm_i8t_cfg<64, 2, G>(w, x, ldx, c, ldc, t, st); break;
        default: gemm_i8_cfg<64, 2, G, false, true, 0, 64, 2>(w, x, ldx, c, ldc, t, 1, st); break;
    }
}
template <int TB, int WT>
void gemm_i8_run(int G, const W4& w, const bf16* x, int ldx, float* c, int ldc, int t, int ks,
                 cudaStream_t st) {
    if (g_i8_direct) {
        if (G == 128) gemm_i8_cfg<TB, WT, 128, true, false>(w, x, ldx, c, ldc, t, ks, st);
        else if (G == 64) gemm_i8_cfg<TB, WT, 64, true, false>(w, x, ldx, c, ldc, t, ks, st);
        else gemm_i8_cfg<TB, WT, 32, true, false>(w, x, ldx, c, ldc, t, ks, st);
        return;
    }
    if (G == 128) gemm_i8_cfg<TB, WT, 128, false, false>(w, x, ldx, c, ldc, t, ks, st);
    else if (G == 64) gemm_i8_cfg<TB, WT, 64, false, false>(w, x, ldx, c, ldc, t, ks, st);
    else gemm_i8_cfg<TB, WT, 32, false, false>(w, x, ldx, c, ldc, t, ks, st);
}
// W4A8 dispatch by candidate index and kernel variant
void gemm_i8_dispatch(int var, int ci, int G, const W4& w, const bf16* x, int ldx, float* c, int ldc, int t,
                      cudaStream_t st) {
    tl_gluq_var = var == 100 || var == 101;
    if (var == 2) {  // warp-specialized variant (gate 1), 256 x 64 tiles
        if (G == 128) gemm_i8_cfg<64, 1, 128, false, true, 0, 64, 1, STAGES, 3, true, true>(w, x, ldx, c, ldc, t, 1, st);
        else if (G == 64) gemm_i8_cfg<64, 1, 64, false, true, 0, 64, 1, STAGES, 3, true, true>(w, x, ldx, c, ldc, t, 1, st);
        else gemm_i8_cfg<64, 1, 32, false, true, 0, 64, 1, STAGES, 3, true, true>(w, x, ldx, c, ldc, t, 1, st);
        return;
    }
    if (var == 22 || var == 23) {  // gemm_i8c_kernel (continuous stream), 3 / 4 stages
        if (var == 23) {
            if (G == 64) gemm_i8_cfg<64, 1, 64, false, true, 0, 64, 1, 4, 3, true, false, 20, 0>(w, x, ldx, c, ldc, t, 1, st);
            else gemm_i8v_run<128, 4, 1>(ci, w, x, ldx, c, ldc, t, st);
            return;
        }
        if (G == 128) gemm_i8v_run<128, 20, 0>(ci, w, x, ldx, c, ldc, t, st);
        else if (G == 64) gemm_i8v_run<64, 20, 0>(ci, w, x, ldx, c, ldc, t, st);
        else gemm_i8v_run<32, 20, 0>(ci, w, x, ldx, c, ldc, t, st);
        return;
    }
    if (var >= 1000) {  // ablations of the engine configuration: var = 1000 + OPT ablation bits (G = 64, ci as given)
        switch (var - 1000) {
            case 16: gemm_i8v_run<64, 4, 1 | 16>(ci, w, x, ldx, c, ldc, t, st); break;
            case 32: gemm_i8v_run<64, 4, 1 | 32>(ci, w, x, ldx, c, ldc, t, st); break;
            case 64: gemm_i8v_run<64, 4, 1 | 64>(ci, w, x, ldx, c, ldc, t, st); break;
            case 128: gemm_i8v_run<64, 4, 1 | 128>(ci, w, x, ldx, c, ldc, t, st); break;
            case 256: gemm_i8v_run<64, 4, 1 | 256>(ci, w, x, ldx, c, ldc, t, st); break;
            case 512: gemm_i8v_run<64, 4, 1 | 512>(ci, w, x, ldx, c, ldc, t, st); break;
            case 16 | 32 | 64 | 128: gemm_i8v_run<64, 4, 1 | 16 | 32 | 64 | 128>(ci, w, x, ldx, c, ldc, t, st); break;
            case 16 | 32 | 64 | 128 | 512: gemm_i8v_run<64, 4, 1 | 16 | 32 | 64 | 128 | 512>(ci, w, x, ldx, c, ldc, t, st); break;
            case 16 | 32 | 64 | 128 | 256 | 512: gemm_i8v_run<64, 4, 1 | 16 | 32 | 64 | 128 | 256 | 512>(ci, w, x, ldx, c, ldc, t, st); break;
            default: CHECK(false, "ablation %d", var);
        }
        return;
    }
    if (var == 27 || var == 28) {  // C1 + mbarrier with spin back-off 32 / 256 ns
        if (var == 27) {
            if (G == 128) gemm_i8v_run<128, 4, 1 | 4096 | 8192>(ci, w, x, ldx, c, ldc, t, st);
            else if (G == 64) gemm_i8v_run<64, 4, 1 | 4096 | 8192>(ci, w, x, ldx, c, ldc, t, st);
            else gemm_i8v_run<32, 4, 1 | 4096 | 8192>(ci, w, x, ldx, c, ldc, t, st);
        } else {
            if (G == 128) gemm_i8v_run<128, 4, 1 | 4096 | 16384>(ci, w, x, ldx, c, ldc, t, st);
            else if (G == 64) gemm_i8v_run<64, 4, 1 | 4096 | 16384>(ci, w, x, ldx, c, ldc, t, st);
            else gemm_i8v_run<32, 4, 1 | 4096 | 16384>(ci, w, x, ldx, c, ldc, t, st);
        }
        return;
    }
    if (var == 26) {  // C1 + continuous stream (CSL)
        if (w.k / BKI < 3) { gemm_i8v_run<64, 4, 1>(ci, w, x, ldx, c, ldc, t, st); return; }
        if (G == 128) gemm_i8v_run<128, 4, 1 | 8 | 4096>(ci, w, x, ldx, c, ldc, t, st);
        else if (G == 64) gemm_i8v_run<64, 4, 1 | 8 | 4096>(ci, w, x, ldx, c, ldc, t, st);
        else gemm_i8v_run<32, 4, 1 | 8 | 4096>(ci, w, x, ldx, c, ldc, t, st);
        return;
    }
    if (var == 25) {  // engine configuration with one accumulator set (C1)
        if (G == 128) gemm_i8v_run<128, 4, 1 | 4096>(ci, w, x, ldx, c, ldc, t, st);
        else if (G == 64) gemm_i8v_run<64, 4, 1 | 4096>(ci, w, x, ldx, c, ldc, t, st);
        else gemm_i8v_run<32, 4, 1 | 4096>(ci, w, x, ldx, c, ldc, t, st);
        return;
    }
    if (var == 24) {  // engine configuration + continuous stream across units (needs K >= 384)
        if (w.k / BKI < 3) { gemm_i8v_run<64, 4, 1>(ci, w, x, ldx, c, ldc, t, st); return; }
        if (G == 128) gemm_i8v_run<128, 4, 1 | 8>(ci, w, x, ldx, c, ldc, t, st);
        else if (G == 64) gemm_i8v_run<64, 4, 1 | 8>(ci, w, x, ldx, c, ldc, t, st);
        else gemm_i8v_run<32, 4, 1 | 8>(ci, w, x, ldx, c, ldc, t, st);
        return;
    }
    if (var == 100) {  // engine default (QE_PREFILL_INT8_KERNEL=2): HS + mbarrier pipeline (32 ns spin back-off) +
                       // one accumulator set (C1)
        if (G == 128) gemm_i8v_run<128, 4, 1 | 4096 | 8192>(ci, w, x, ldx, c, ldc, t, st);
        else if (G == 64) gemm_i8v_run<64, 4, 1 | 4096 | 8192>(ci, w, x, ldx, c, ldc, t, st);
        else gemm_i8v_run<32, 4, 1 | 4096 | 8192>(ci, w, x, ldx, c, ldc, t, st);
        return;
    }
    if (var == 29) {  // engine default + EP
        if (G == 128) gemm_i8v_run<128, 4, 1 | 4096 | 8192 | 32768>(ci, w, x, ldx, c, ldc, t, st);
        else if (G == 64) gemm_i8v_run<64, 4, 1 | 4096 | 8192 | 32768>(ci, w, x, ldx, c, ldc, t, st);
        else gemm_i8v_run<32, 4, 1 | 4096 | 8192 | 32768>(ci, w, x, ldx, c, ldc, t, st);
        return;
    }
    if (var == 30) {  // engine default + SEP (barrier-free unit boundaries)
        if (G == 128) gemm_i8v_run<128, 4, 1 | 4096 | 8192 | 65536>(ci, w, x, ldx, c, ldc, t, st);
        else if (G == 64) gemm_i8v_run<64, 4, 1 | 4096 | 8192 | 65536>(ci, w, x, ldx, c, ldc, t, st);
        else gemm_i8v_run<32, 4, 1 | 4096 | 8192 | 65536>(ci, w, x, ldx, c, ldc, t, st);
        return;
    }
    if (var == 31) {  // engine default + in-kernel stream-K fixup (SKF)
        if (G == 128) gemm_i8v_run<128, 4, 1 | 4096 | 8192 | 131072>(ci, w, x, ldx, c, ldc, t, st);
        else if (G == 64) gemm_i8v_run<64, 4, 1 | 4096 | 8192 | 131072>(ci, w, x, ldx, c, ldc, t, st);
        else gemm_i8v_run<32, 4, 1 | 4096 | 8192 | 131072>(ci, w, x, ldx, c, ldc, t, st);
        return;
    }
    if (var == 45) {  // engine default + weight LDGs without L1 allocation
        if (G != 64) { gemm_i8v_run<64, 4, 1 | 4096 | 8192>(ci, w, x, ldx, c, ldc, t, st); return; }
        gemm_i8v_run<64, 4, 1 | 4096 | 8192 | 16777216>(ci, w, x, ldx, c, ldc, t, st);
        return;
    }
    if (var >= 41 && var <= 44) {  // engine default with other spin back-offs: 16 / 64 / 128 ns, none
        constexpr int B = 1 | 4096;
        if (G != 64) { gemm_i8v_run<64, 4, 1 | 4096 | 8192>(ci, w, x, ldx, c, ldc, t, st); return; }
        if (var == 41) gemm_i8v_run<64, 4, B | 8388608>(ci, w, x, ldx, c, ldc, t, st);
        else if (var == 42) gemm_i8v_run<64, 4, B | 2097152>(ci, w, x, ldx, c, ldc, t, st);
        else if (var == 43) gemm_i8v_run<64, 4, B | 4194304>(ci, w, x, ldx, c, ldc, t, st);
        else gemm_i8v_run<64, 4, B>(ci, w, x, ldx, c, ldc, t, st);
        tl_gluq_var = false;
        return;
    }
    if (var == 40) {  // WSM + continuous load stream (CS2)
        if (G != 64) { gemm_i8v_run<64, 4, 1 | 4096 | 8192>(ci, w, x, ldx, c, ldc, t, st); return; }
        gemm_i8v_run<64, 4, 1 | 4096 | 8192 | 524288 | 1048576>(ci, w, x, ldx, c, ldc, t, st);
        return;
    }
    if (var == 39) {  // WSM with the 2-set accumulator ring (no C1)
        if (G != 64) { gemm_i8v_run<64, 4, 1 | 4096 | 8192>(ci, w, x, ldx, c, ldc, t, st); return; }
        gemm_i8v_run<64, 4, 1 | 8192 | 524288>(ci, w, x, ldx, c, ldc, t, st);
        return;
    }
    if (var >= 35 && var <= 38) {  // WSM: engine default (35), + SEP (36), + A prefetch (37), + EP (38)
        constexpr int B = 1 | 4096 | 8192 | 524288;
        if (G != 64) { gemm_i8v_run<64, 4, 1 | 4096 | 8192>(ci, w, x, ldx, c, ldc, t, st); return; }
        if (var == 35) gemm_i8v_run<64, 4, B>(ci, w, x, ldx, c, ldc, t, st);
        else if (var == 36) gemm_i8v_run<64, 4, B | 65536>(ci, w, x, ldx, c, ldc, t, st);
        else if (var == 37) gemm_i8v_run<64, 4, B | 2>(ci, w, x, ldx, c, ldc, t, st);
        else gemm_i8v_run<64, 4, B | 32768>(ci, w, x, ldx, c, ldc, t, st);
        return;
    }
    if (var == 101) {  // previous engine configuration (HS + mbarrier, ring of 2 accumulator sets)
        if (G == 128) gemm_i8v_run<128, 4, 1>(ci, w, x, ldx, c, ldc, t, st);
        else if (G == 64) gemm_i8v_run<64, 4, 1>(ci, w, x, ldx, c, ldc, t, st);
        else gemm_i8v_run<32, 4, 1>(ci, w, x, ldx, c, ldc, t, st);
        return;
    }
    if (var >= 16 && var <= 21) {  // mbarrier variants: 16 HM0, 17 HS 4 stages, 18 i8w HS, 19 i8w HM0, 20 i8w HS 4 st, 21 HM0 4 st
        if (G != 64) { gemm_i8v_run<64, 4>(ci, w, x, ldx, c, ldc, t, st); return; }
        switch (var) {
            case 16: gemm_i8v_run<64, 2, 1>(ci, w, x, ldx, c, ldc, t, st); break;
            case 17: gemm_i8_cfg<64, 1, 64, false, true, 0, 64, 1, 4, 3, true, false, 4, 1>(w, x, ldx, c, ldc, t, 1, st); break;
            case 18: gemm_i8_cfg<64, 1, 64, false, true, 0, 64, 1, STAGES, 3, true, false, 12, 1>(w, x, ldx, c, ldc, t, 1, st); break;
            case 19: gemm_i8_cfg<64, 1, 64, false, true, 0, 64, 1, STAGES, 3, true, false, 10, 1>(w, x, ldx, c, ldc, t, 1, st); break;
            case 20: gemm_i8_cfg<64, 1, 64, false, true, 0, 64, 1, 4, 3, true, false, 12, 1>(w, x, ldx, c, ldc, t, 1, st); break;
            default: gemm_i8_cfg<64, 1, 64, false, true, 0, 64, 1, 4, 3, true, false, 2, 1>(w, x, ldx, c, ldc, t, 1, st); break;
        }
        return;
    }
    if (var >= 10 && var <= 15) {  // gemm_i8w_kernel 256 x 64 (16 warps): 10 HM0, 11 HS, 12 HM0 + PF, 13 HS + PF, 14 HS + PSU, 15 HS + PF + PSU
        if (G != 64) { gemm_i8v_run<64, 4>(ci, w, x, ldx, c, ldc, t, st); return; }
        switch (var) {
            case 10: gemm_i8_cfg<64, 1, 64, false, true, 0, 64, 1, STAGES, 3, true, false, 10, 0>(w, x, ldx, c, ldc, t, 1, st); break;
            case 11: gemm_i8_cfg<64, 1, 64, false, true, 0, 64, 1, STAGES, 3, true, false, 12, 0>(w, x, ldx, c, ldc, t, 1, st); break;
            case 12: gemm_i8_cfg<64, 1, 64, false, true, 0, 64, 1, STAGES, 3, true, false, 10, 2>(w, x, ldx, c, ldc, t, 1, st); break;
            case 14: gemm_i8_cfg<64, 1, 64, false, true, 0, 64, 1, STAGES, 3, true, false, 12, 4>(w, x, ldx, c, ldc, t, 1, st); break;
            case 15: gemm_i8_cfg<64, 1, 64, false, true, 0, 64, 1, STAGES, 3, true, false, 12, 6>(w, x, ldx, c, ldc, t, 1, st); break;
            default: gemm_i8_cfg<64, 1, 64, false, true, 0, 64, 1, STAGES, 3, true, false, 12, 2>(w, x, ldx, c, ldc, t, 1, st); break;
        }
        return;
    }
    if (var >= 7 && var <= 9) {  // var 6 + OPT var - 6 (1: mbarrier pipeline, 2: A prefetch, 3: both)
        switch (var) {
            case 7: gemm_i8v_run<64, 4, 1>(ci, w, x, ldx, c, ldc, t, st); break;
            case 8: gemm_i8v_run<64, 4, 2>(ci, w, x, ldx, c, ldc, t, st); break;
            default: gemm_i8v_run<64, 4, 3>(ci, w, x, ldx, c, ldc, t, st); break;
        }
        return;
    }
    if (var == 6) {  // gemm_i8v_kernel, high nibbles as signed 16 w (s8 x s8 from the magic constant)
        if (G == 128) gemm_i8v_run<128, 4>(ci, w, x, ldx, c, ldc, t, st);
        else if (G == 64) gemm_i8v_run<64, 4>(ci, w, x, ldx, c, ldc, t, st);
        else gemm_i8v_run<32, 4>(ci, w, x, ldx, c, ldc, t, st);
        return;
    }
    if (var == 4 || var == 5) {  // gemm_i8v_kernel (4: in-place high nibbles, 5: shifted)
        if (var == 4) {
            if (G == 128) gemm_i8v_run<128, 3>(ci, w, x, ldx, c, ldc, t, st);
            else if (G == 64) gemm_i8v_run<64, 3>(ci, w, x, ldx, c, ldc, t, st);
            else gemm_i8v_run<32, 3>(ci, w, x, ldx, c, ldc, t, st);
        } else {
            if (G == 128) gemm_i8v_run<128, 2>(ci, w, x, ldx, c, ldc, t, st);
            else if (G == 64) gemm_i8v_run<64, 2>(ci, w, x, ldx, c, ldc, t, st);
            else gemm_i8v_run<32, 2>(ci, w, x, ldx, c, ldc, t, st);
        }
        return;
    }
    if (var == 3) {  // warp-specialized, 4 stages
        gemm_i8_cfg<64, 1, 64, false, true, 0, 64, 1, 4, 3, true, true>(w, x, ldx, c, ldc, t, 1, st);
        return;
    }
    if (var >= 16) {  // ablation experiments: <64, 1, 64> only
        switch (var >> 4) {
            case 1: gemm_i8_cfg<64, 1, 64, false, true, 1>(w, x, ldx, c, ldc, t, 1, st); break;
            case 2: gemm_i8_cfg<64, 1, 64, false, true, 2>(w, x, ldx, c, ldc, t, 1, st); break;
            case 3: gemm_i8_cfg<64, 1, 64, false, true, 3>(w, x, ldx, c, ldc, t, 1, st); break;
            case 4: gemm_i8_cfg<64, 1, 64, false, true, 4>(w, x, ldx, c, ldc, t, 1, st); break;
            case 7: gemm_i8_cfg<64, 1, 64, false, true, 7>(w, x, ldx, c, ldc, t, 1, st); break;
            case 8: gemm_i8_cfg<64, 1, 64, false, true, 8>(w, x, ldx, c, ldc, t, 1, st); break;
            case 9: gemm_i8_cfg<64, 1, 64, false, true, 9>(w, x, ldx, c, ldc, t, 1, st); break;
            case 11: gemm_i8_cfg<64, 1, 64, false, true, 11>(w, x, ldx, c, ldc, t, 1, st); break;
            case 15: gemm_i8_cfg<64, 1, 64, false, true, 15>(w, x, ldx, c, ldc, t, 1, st); break;
            case 16: gemm_i8_cfg<64, 1, 64, false, true, 16>(w, x, ldx, c, ldc, t, 1, st); break;
            case 17: gemm_i8_cfg<64, 1, 64, false, true, 17>(w, x, ldx, c, ldc, t, 1, st); break;
            case 31: gemm_i8_cfg<64, 1, 64, false, true, 31>(w, x, ldx, c, ldc, t, 1, st); break;
            case 47: gemm_i8_cfg<64, 1, 64, false, true, 47>(w, x, ldx, c, ldc, t, 1, st); break;
            case 63: gemm_i8_cfg<64, 1, 64, false, true, 63>(w, x, ldx, c, ldc, t, 1, st); break;
            // 128-token warp tile, ring of 2 (ci 2): 64 + ABL; ring of 3: 192 + ABL
            case 64 + 0: gemm_i8_cfg<128, 1, 64, false, true, 0, 64, 1, STAGES, 2>(w, x, ldx, c, ldc, t, 1, st); break;
            case 64 + 8: gemm_i8_cfg<128, 1, 64, false, true, 8, 64, 1, STAGES, 2>(w, x, ldx, c, ldc, t, 1, st); break;
            case 64 + 15: gemm_i8_cfg<128, 1, 64, false, true, 15, 64, 1, STAGES, 2>(w, x, ldx, c, ldc, t, 1, st); break;
            case 64 + 16: gemm_i8_cfg<128, 1, 64, false, true, 16, 64, 1, STAGES, 2>(w, x, ldx, c, ldc, t, 1, st); break;
            case 64 + 63: gemm_i8_cfg<128, 1, 64, false, true, 63, 64, 1, STAGES, 2>(w, x, ldx, c, ldc, t, 1, st); break;
            case 192 + 0: gemm_i8_cfg<128, 1, 64, false, true, 0, 64, 1, 2, 2>(w, x, ldx, c, ldc, t, 1, st); break;  // x 2 stages, w 2
            case 192 + 15: gemm_i8_cfg<128, 1, 64, false, true, 15, 64, 1, 2, 2>(w, x, ldx, c, ldc, t, 1, st); break;
            case 256 + 0: gemm_i8_cfg<64, 2, 64, false, true, 0, 64, 2>(w, x, ldx, c, ldc, t, 1, st); break;
            case 256 + 15: gemm_i8_cfg<64, 2, 64, false, true, 15, 64, 2>(w, x, ldx, c, ldc, t, 1, st); break;
            case 256 + 63: gemm_i8_cfg<64, 2, 64, false, true, 63, 64, 2>(w, x, ldx, c, ldc, t, 1, st); break;
            case 256 + 64: gemm_i8_cfg<64, 2, 64, false, true, 0, 64, 1>(w, x, ldx, c, ldc, t, 1, st); break;
            case 100: gemm_i8_cfg<64, 1, 64, false, true, 0, 64, 1, 4>(w, x, ldx, c, ldc, t, 1, st); break;   // 4 stages
            case 101: gemm_i8_cfg<64, 1, 64, false, true, 64, 64, 1, 4>(w, x, ldx, c, ldc, t, 1, st); break;
            case 102: gemm_i8_cfg<64, 1, 64, false, true, 0, 64, 1, 5>(w, x, ldx, c, ldc, t, 1, st); break;   // 5 stages
            case 103: gemm_i8_cfg<64, 1, 64, false, true, 64>(w, x, ldx, c, ldc, t, 1, st); break;           // no weight cp.async
            case 104: gemm_i8_cfg<64, 1, 64, false, true, 65>(w, x, ldx, c, ldc, t, 1, st); break;
            case 105: gemm_i8_cfg<64, 1, 64, false, true, 64 | 32>(w, x, ldx, c, ldc, t, 1, st); break;
            case 106: gemm_i8_cfg<64, 1, 64, false, true, 128>(w, x, ldx, c, ldc, t, 1, st); break;   // x loads at the top
            case 107: gemm_i8_cfg<64, 1, 64, false, true, 0, 64, 1, STAGES, 3, false>(w, x, ldx, c, ldc, t, 1, st); break;  // weights via smem
            case 108: gemm_i8_cfg<64, 1, 64, false, true, 0, 64, 1, 4, 3, true>(w, x, ldx, c, ldc, t, 1, st); break;  // 4 x stages
            case 109: gemm_i8_cfg<64, 1, 64, false, true, 0, 64, 1, 5, 3, true>(w, x, ldx, c, ldc, t, 1, st); break;  // 5 x stages      // no weight / x cp.async
            // 64-token warp tile with the ring of 2 (vs. all-at-once): 128 + ABL
            case 128 + 0: gemm_i8_cfg<64, 1, 64, false, true, 0, 2>(w, x, ldx, c, ldc, t, 1, st); break;
            case 128 + 15: gemm_i8_cfg<64, 1, 64, false, true, 15, 2>(w, x, ldx, c, ldc, t, 1, st); break;
            default: CHECK(false, "ablation %d", var);
        }
        return;
    }
    if (var) {
        if (G == 128) gemm_i8t_run<128>(ci, w, x, ldx, c, ldc, t, st);
        else if (G == 64) gemm_i8t_run<64>(ci, w, x, ldx, c, ldc, t, st);
        else gemm_i8t_run<32>(ci, w, x, ldx, c, ldc, t, st);
        return;
    }
    switch (ci) {
        case 0: gemm_i8_run<32, 1>(G, w, x, ldx, c, ldc, t, 1, st); break;
        case 1: gemm_i8_run<64, 1>(G, w, x, ldx, c, ldc, t, 1, st); break;
        case 2: gemm_i8_run<128, 1>(G, w, x, ldx, c, ldc, t, 1, st); break;
        default: gemm_i8_run<128, 2>(G, w, x, ldx, c, ldc, t, 1, st); break;
    }
}

template <int TB, int WT>
void gemm_cfg(const W4& w, const bf16* x, int ldx, float* c, int ldc, int t, int ks,
              cudaStream_t st) {
    const int rb = (w.n + block_rows<WT>() - 1) / block_rows<WT>(), tb = (t + TB - 1) / TB;
    if (g_gemm_h16 || w.bits == 8) {  // (Q8 has only the fp16-accumulate kernel among the non-W8A8 paths)
        // grow during the first prefills (never inside graph capture); the fp16 activations
        // need t * k elements, the token scales t: both checked (a call with more tokens but a
        // smaller k must still grow the scales)
        const size_t need = (size_t)t * w.k;
        if (need > tl_xh_n) {
            if (tl_xh) tl_retire(tl_xh);
            tl_alloc((void**)&tl_xh, need * 2, "tl_xh");
            tl_xh_n = need;
        }
        if ((size_t)t > tl_xs_buf.n) {
            if (tl_xs) tl_retire(tl_xs);
            tl_alloc((void**)&tl_xs, (size_t)t * 4, "tl_xs");
            tl_xs_buf.n = t;
        }
        x_to_h_kernel<<<t, 256, 0, st>>>(x, ldx, w.k, tl_xh, tl_xs);
        if (ks == 1) {
            if (w.bits == 8)
                gemm_h_kernel<WT, TB, true><<<dim3(rb, tb), kThreads, 0, st>>>(w.q, w.s, w.n, w.k, tl_xh, tl_xs,
                                                                               t, c, ldc, 0, w.glu);
            else
                gemm_h_kernel<WT, TB><<<dim3(rb, tb), kThreads, 0, st>>>(w.q, w.s, w.n, w.k, tl_xh, tl_xs,
                                                                        t, c, ldc, 0, w.glu);
            return;
        }
        const size_t zs = (size_t)t * w.n, needp = zs * ks;
        if (needp > tl_splitk_n) {
            if (tl_splitk) tl_retire(tl_splitk);
            tl_alloc((void**)&tl_splitk, needp * sizeof(float), "tl_splitk");
            tl_splitk_n = needp;
        }
        if (w.bits == 8)
            gemm_h_kernel<WT, TB, true><<<dim3(rb, tb, ks), kThreads, 0, st>>>(w.q, w.s, w.n, w.k, tl_xh, tl_xs,
                                                                               t, tl_splitk, w.n, zs, false);
        else
            gemm_h_kernel<WT, TB><<<dim3(rb, tb, ks), kThreads, 0, st>>>(w.q, w.s, w.n, w.k, tl_xh, tl_xs,
                                                                        t, tl_splitk, w.n, zs, false);
        splitk_reduce_kernel<<<(zs + 255) / 256, 256, 0, st>>>(tl_splitk, ks, t, w.n, zs, c, ldc,
                                                               w.glu);
        return;
    }
    if (ks == 1) {
        gemm_kernel<true, WT, TB><<<dim3(rb, tb), kThreads, 0, st>>>(w.q, w.s, w.n, w.k, x, ldx,
                                                                     t, c, ldc, 0, w.glu);
        return;
    }
    const size_t zs = (size_t)t * w.n, need = zs * ks;
    if (need > tl_splitk_n) {
        if (tl_splitk) tl_retire(tl_splitk);
        tl_alloc((void**)&tl_splitk, need * sizeof(float), "tl_splitk");
        tl_splitk_n = need;
    }
    gemm_kernel<true, WT, TB><<<dim3(rb, tb, ks), kThreads, 0, st>>>(w.q, w.s, w.n, w.k, x, ldx,
                                                                     t, tl_splitk, w.n, zs, false);
    splitk_reduce_kernel<<<(zs + 255) / 256, 256, 0, st>>>(tl_splitk, ks, t, w.n, zs, c, ldc,
                                                           w.glu);
}

// Estimated time of a configuration: waves of equal blocks (one block per SM on 82 SMs) times
// the block's work, plus the split-K partial traffic. eff: relative efficiency of the layout.
double gemm_cost(int n, int k, int t, int tb_tokens, int rows, int ks, double eff) {
    const long blocks = (long)((n + rows - 1) / rows) * ((t + tb_tokens - 1) / tb_tokens) * ks;
    const double t_block = 2.0 * rows * tb_tokens * k / ks / (0.75e12 * eff);
    return (double)((blocks + 81) / 82) * t_block + (ks > 1 ? (double)ks * t * n * 8 / 700e9 : 0.0);
}

void gemm_run(int ci, const W4& w, const bf16* x, int ldx, float* c, int ldc, int t, int ks,
              cudaStream_t st) {
    if (w.bits == 8 && i8_use(w)) {  // Q8: W8A8 (QE_PREFILL_INT8 classes), else the fp16-accumulate path below
        gemm_q8_dispatch(ci, g_i8_group[i8_class(w)], w, x, ldx, c, ldc, t, st);
        return;
    }
    if (i8_use(w)) {
        gemm_i8_dispatch(g_i8_kernel >= 2 ? kI8vVar : g_i8_kernel, ci, g_i8_group[i8_class(w)], w, x, ldx, c, ldc, t, st);
        return;
    }
    switch (ci) {
        case 0: gemm_cfg<32, 1>(w, x, ldx, c, ldc, t, ks, st); break;
        case 1: gemm_cfg<64, 1>(w, x, ldx, c, ldc, t, ks, st); break;
        case 2: gemm_cfg<128, 1>(w, x, ldx, c, ldc, t, ks, st); break;
        default: gemm_cfg<128, 2>(w, x, ldx, c, ldc, t, ks, st); break;
    }
}

// Measured GEMM choices per device: (n, k, power-of-two token bucket, glu) -> (candidate, split-K).
using TuneKey = std::tuple<int, int, int, bool>;
using TuneMap = std::map<TuneKey, std::pair<int, int>>;
thread_local std::map<int, TuneMap> tl_tuned;  // device ordinal -> choices (this thread's copy)
thread_local bool tl_tune_defer = false;       // gemm_tune_defer: save once at the end of a batch
// gemm_tune_default; atomic because it is read at every GEMM call and may be set while other host threads launch
// GEMMs ([f18-fix], f1_f8_review L2)
std::atomic<bool> g_tune_default{true};
bool gemm_tune_on() {
    // [f8-w8v] only the env is cached; gemm_tune_default is read at every call, so a call takes effect for the GEMMs
    // tuned after it (shapes already in tl_tuned and graphs captured before it keep their choice)
    static const int env = env_set("QE_GEMM_TUNE") ? env_int("QE_GEMM_TUNE", 1) != 0 : -1;
    return env >= 0 ? env != 0 : g_tune_default.load(std::memory_order_relaxed);
}

