// DSV4 engine: small launch helpers. Lines 1289-1780 of src/dsv4/dsv4.cu before the R5 split.
// Holds: q_fp8 / q_fp4 / rms / rope launchers, gemm_bf16, sgemm, profile and ledger names (LPN, DPT, PP), linq.
// A piece of engine.cu, included there inside namespace dsv4 after state.cuh; not a standalone header.
// ---------------------------------------------------------------- small launch helpers

static void q_fp8(cudaStream_t s, const float* x, int ldx, int n, int K, float* o, int ldo, bf16* ob, int ldb,
                  int brow = 0, int bmask = -1) {
    size_t warps = (size_t)n * (K / 32);
    k_q_fp8<<<cdiv(warps * 32, 256), 256, 0, s>>>(x, ldx, n, K, o, ldo, ob, ldb, brow, bmask);
}
static void q_fp4(cudaStream_t s, float* x, int ldx, int n, int K, int blk, int e4, bf16* ob, int ldb) {
    size_t warps = (size_t)n * (K / 32);
    k_q_fp4<<<cdiv(warps * 32, 256), 256, 0, s>>>(x, ldx, n, K, blk, e4, ob, ldb);
}
// [dsv4-kvpack] the packed writer (k_q_fp4_pk)
static void q_fp4_pk(cudaStream_t s, float* x, int ldx, int n, int K, int blk, int e4, uint8_t* ob, int ob_rb) {
    size_t warps = (size_t)n * (K / 32);
    k_q_fp4_pk<<<cdiv(warps * 32, 256), 256, 0, s>>>(x, ldx, n, K, blk, e4, ob, ob_rb);
}
// [dsv4-kvpack] the kernels that read the compressed rows, in the form the pool holds (launches and function attributes)
static const auto KR_attn_o = E_kvpk ? k_attn_o<true> : k_attn_o<false>;
static const auto KR_attn = E_kvpk ? k_attn<true> : k_attn<false>;
static const auto KR_attn_s = E_kvpk ? k_attn_s<true> : k_attn_s<false>;
static const auto KR_attn_tc = E_kvpk ? k_attn_tc<true> : k_attn_tc<false>;
static const auto KR_attn_tc2 = E_kvpk ? k_attn_tc2<true> : k_attn_tc2<false>;
static const auto KR_attn_tc3_16 = E_kvpk ? k_attn_tc3<1, 16, true> : k_attn_tc3<1, 16, false>;
static const auto KR_attn_tc3_24 = E_kvpk ? k_attn_tc3<2, 24, true> : k_attn_tc3<2, 24, false>;
static const auto KR_attn_tc5_16 = E_kvpk ? k_attn_tc5<16, true> : k_attn_tc5<16, false>;
static const auto KR_attn_tc5_24 = E_kvpk ? k_attn_tc5<24, true> : k_attn_tc5<24, false>;
static const auto KR_attn_tc5_32 = E_kvpk ? k_attn_tc5<32, true> : k_attn_tc5<32, false>;
static const auto KR_idx_score = E_kvpk ? k_idx_score<true> : k_idx_score<false>;
static const auto KR_idx_sr_all = E_kvpk ? k_idx_sr<false, true> : k_idx_sr<false, false>;
static const auto KR_idx_sr_cand = E_kvpk ? k_idx_sr<true, true> : k_idx_sr<true, false>;
static const auto KR_idx_pf = E_kvpk ? k_idx_pf<true> : k_idx_pf<false>;
static void rms(cudaStream_t s, const float* x, int ldx, const float* w, float* y, int ldy, int n, int K) {
    if (n > 0) k_rms<<<n, 256, 0, s>>>(x, ldx, w, y, ldy, K);
}
static void rope(cudaStream_t s, float* x, int ldx, int n, int nh, int hd, const float* c, const float* sn, int pos0,
                 int pstride, int inv) {
    if (n > 0) k_rope<<<n, 256, 0, s>>>(x, ldx, n, nh, hd, c, sn, pos0, pstride, inv);
}
// [dsv4-pf3-lazy] debug DSV4_BLASLOG=1: cuBLAS calls whose host enqueue took > 5 ms (lazy kernel loads), logged
static const bool g_blaslog = getenv("DSV4_BLASLOG") != nullptr;
static void blas_slow(const char* what, clk::time_point tb, int n, int N, int K) {
    const double ms = std::chrono::duration<double, std::milli>(clk::now() - tb).count();
    int d = -1;
    cudaGetDevice(&d);
    if (ms > 5.0) logf_("BLASLOG %s dev %d n %d N %d K %d: enqueue %.1f ms\n", what, d, n, N, K, ms);
}
// C[n][N] (ldc) = X[n][K] (ldx) . W[N][K]^T (ldw), bf16 in, fp32 out
static void gemm_bf16(cublasHandle_t h, const bf16* X, int ldx, const bf16* W, int ldw, float* C, int ldc, int n, int N,
                      int K, float beta = 0.f) {
    float alpha = 1.f;
    const auto tb = g_blaslog ? clk::now() : clk::time_point{};
    auto r = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, N, n, K, &alpha, W, CUDA_R_16BF, ldw, X, CUDA_R_16BF, ldx,
                          &beta, C, CUDA_R_32F, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (g_blaslog) blas_slow("gemm_bf16", tb, n, N, K);
    DCHECK(r == CUBLAS_STATUS_SUCCESS, "cublasGemmEx %d (n %d N %d K %d)", (int)r, n, N, K);
}
static void sgemm(cublasHandle_t h, const float* X, int ldx, const float* W, int ldw, float* C, int ldc, int n, int N,
                  int K) {
    float alpha = 1.f, beta = 0.f;
    const auto tb = g_blaslog ? clk::now() : clk::time_point{};
    auto r = cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, N, n, K, &alpha, W, ldw, X, ldx, &beta, C, ldc);
    if (g_blaslog) blas_slow("sgemm", tb, n, N, K);
    DCHECK(r == CUBLAS_STATUS_SUCCESS, "cublasSgemm %d", (int)r);
}


#define GEMV_DISPATCH(KERN, R, GRID, STREAM, ...)                                      \
    switch (R) {                                                                       \
        case 1: KERN<1><<<GRID, 256, 0, STREAM>>>(__VA_ARGS__); break;                 \
        case 2: KERN<2><<<GRID, 256, 0, STREAM>>>(__VA_ARGS__); break;                 \
        case 3: KERN<3><<<GRID, 256, 0, STREAM>>>(__VA_ARGS__); break;                 \
        case 4: KERN<4><<<GRID, 256, 0, STREAM>>>(__VA_ARGS__); break;                 \
        case 5: KERN<5><<<GRID, 256, 0, STREAM>>>(__VA_ARGS__); break;                 \
        case 6: KERN<6><<<GRID, 256, 0, STREAM>>>(__VA_ARGS__); break;                 \
        case 7: KERN<7><<<GRID, 256, 0, STREAM>>>(__VA_ARGS__); break;                 \
        case 8: KERN<8><<<GRID, 256, 0, STREAM>>>(__VA_ARGS__); break;                 \
        default: DCHECK(false, "gemv rows %d", R);                                     \
    }

#define GEMV_DISPATCH_LPR(LPR, R, GRID, SMEM, STREAM, ...)                             \
    switch (R) {                                                                       \
        case 1: k_gemv_f8<1, LPR><<<GRID, 256, SMEM, STREAM>>>(__VA_ARGS__); break;    \
        case 2: k_gemv_f8<2, LPR><<<GRID, 256, SMEM, STREAM>>>(__VA_ARGS__); break;    \
        case 3: k_gemv_f8<3, LPR><<<GRID, 256, SMEM, STREAM>>>(__VA_ARGS__); break;    \
        case 4: k_gemv_f8<4, LPR><<<GRID, 256, SMEM, STREAM>>>(__VA_ARGS__); break;    \
        case 5: k_gemv_f8<5, LPR><<<GRID, 256, SMEM, STREAM>>>(__VA_ARGS__); break;    \
        case 6: k_gemv_f8<6, LPR><<<GRID, 256, SMEM, STREAM>>>(__VA_ARGS__); break;    \
        case 7: k_gemv_f8<7, LPR><<<GRID, 256, SMEM, STREAM>>>(__VA_ARGS__); break;    \
        case 8: k_gemv_f8<8, LPR><<<GRID, 256, SMEM, STREAM>>>(__VA_ARGS__); break;    \
        default: DCHECK(false, "gemv rows %d", R);                                     \
    }
#define GEMV_DISPATCH_T(LPR, R, GRID, SMEM, STREAM, ...)                               \
    switch (R) {                                                                       \
        case 2: k_gemv_f8t<2, LPR><<<GRID, 256, SMEM, STREAM>>>(__VA_ARGS__); break;   \
        case 3: k_gemv_f8t<3, LPR><<<GRID, 256, SMEM, STREAM>>>(__VA_ARGS__); break;   \
        case 4: k_gemv_f8t<4, LPR><<<GRID, 256, SMEM, STREAM>>>(__VA_ARGS__); break;   \
        case 5: k_gemv_f8t<5, LPR><<<GRID, 256, SMEM, STREAM>>>(__VA_ARGS__); break;   \
        case 6: k_gemv_f8t<6, LPR><<<GRID, 256, SMEM, STREAM>>>(__VA_ARGS__); break;   \
        case 7: k_gemv_f8t<7, LPR><<<GRID, 256, SMEM, STREAM>>>(__VA_ARGS__); break;   \
        case 8: k_gemv_f8t<8, LPR><<<GRID, 256, SMEM, STREAM>>>(__VA_ARGS__); break;   \
        default: DCHECK(false, "gemv rows %d", R);                                     \
    }
#define GEMV_DISPATCH_SM(KERN, R, GRID, SMEM, STREAM, ...)                             \
    switch (R) {                                                                       \
        case 1: KERN<1><<<GRID, 256, SMEM, STREAM>>>(__VA_ARGS__); break;              \
        case 2: KERN<2><<<GRID, 256, SMEM, STREAM>>>(__VA_ARGS__); break;              \
        case 3: KERN<3><<<GRID, 256, SMEM, STREAM>>>(__VA_ARGS__); break;              \
        case 4: KERN<4><<<GRID, 256, SMEM, STREAM>>>(__VA_ARGS__); break;              \
        case 5: KERN<5><<<GRID, 256, SMEM, STREAM>>>(__VA_ARGS__); break;              \
        case 6: KERN<6><<<GRID, 256, SMEM, STREAM>>>(__VA_ARGS__); break;              \
        case 7: KERN<7><<<GRID, 256, SMEM, STREAM>>>(__VA_ARGS__); break;              \
        case 8: KERN<8><<<GRID, 256, SMEM, STREAM>>>(__VA_ARGS__); break;              \
        default: DCHECK(false, "gemv rows %d", R);                                     \
    }

static bool E_fuse_off = getenv("DSV4_NOFUSE") != nullptr;
// R20 [dsv4-r20-xh16]: bf16 xq in the run-ahead pack; review r20 M2: only the fused routing tail writes bf16, so one
// predicate for the kernel, the lane and the trace hash (DSV4_NOROUTEPUB=1 = the fp32 pack)
static const bool g_xh16 = getenv("DSV4_NOXH16") == nullptr && getenv("DSV4_NOROUTEPUB") == nullptr;
static const int g_spin_us = getenv("DSV4_SPIN_US") ? atoi(getenv("DSV4_SPIN_US")) : 0;   // R20 diagnostic: delay per layer (verify passes)
// [d14-200-seedtier] prompt-seeded tier, default on with _LOCAL since [d14-defaults] (DSV4_SEEDTIER=0: the old free-slot seeding).
// Each prefill chunk (moe_prefill, > MAXR rows) adds its routing counts to the sequence's histogram (Engine::st_hist) and
// rebuilds the layer's pool tier toward the top experts by that count (seedtier::plan): an expert staged in VRAM for
// this chunk (owner or helper stage buffer, prefetch slot) is copied VRAM -> VRAM into its slot after its compute read
// the bytes (W13); the tables change after the helpers joined (the chunk's own work never sees the new residency).
// Never from the CPU class (no staged bytes). DSV4_SEEDTIER_HOST=n: at the end of the prefill the n best seeds per
// layer still left (CPU class, a restored prefix, an earlier chunk) are admitted from their host copies (W14, async,
// visible 2 passes later; default 0 = none). DSV4_SEEDTIER_MIN=c: a seed needs >= c prompt rows (default 1).
// DSV4_SEEDTIER_CHK=1 (debug, synchronous): at the end of each prefill every slot seeded by it is read back and compared
// with the expert's host copy. DSV4_SEEDTIER_LOG=1: one line per layer and chunk.
// Review fixes: DSV4_SEEDTIER_MAX=n: at most n seeds per layer and chunk (default no cap; M2); DSV4_SEEDTIER_LOCAL=1: a
// seed only takes a slot on the card that holds its staged bytes (no P2P copy; without the pool split that is the
// owner's own stage / prefetch bytes only; M2). The host copies (HOST) are queued and issued one per layer per decode
// pass from dyn_update (L4), not all at the end of the prefill
// [d14-defaults] DSV4_SEEDTIER and DSV4_SEEDTIER_LOCAL default on (unset or empty = on; =0 = off)
static const bool g_seedtier = seedtier::env_switch(getenv("DSV4_SEEDTIER"), true);
static const int g_st_host = g_seedtier && getenv("DSV4_SEEDTIER_HOST") ? std::max(0, atoi(getenv("DSV4_SEEDTIER_HOST"))) : 0;
static const int g_st_min = getenv("DSV4_SEEDTIER_MIN") ? std::max(1, atoi(getenv("DSV4_SEEDTIER_MIN"))) : 1;
static const int g_st_max = getenv("DSV4_SEEDTIER_MAX") ? std::max(0, atoi(getenv("DSV4_SEEDTIER_MAX"))) : -1;
static const bool g_st_local = seedtier::env_switch(getenv("DSV4_SEEDTIER_LOCAL"), true);
static const bool g_st_chk = g_seedtier && seedtier::env_on(getenv("DSV4_SEEDTIER_CHK"));
static const bool g_st_log = g_seedtier && seedtier::env_on(getenv("DSV4_SEEDTIER_LOG"));
// counters (Engine::st_n per prefill call, st_tot per process)
enum { ST_OWN, ST_HELP, ST_PFX, ST_EVICT, ST_LEFT, ST_LCPU, ST_LNOST, ST_LCHURN, ST_LLATE, ST_HOST };
static bool E_embm_off = getenv("DSV4_NOEMBM") != nullptr;   // R17: decode embedding rows read in place off
static bool E_f8t_off = getenv("DSV4_NOF8T") != nullptr;    // R18: K-tiled multi-row FP8 GEMV off
static bool E_shs_off = getenv("DSV4_NOSHS") != nullptr;     // R17: shared expert on the side stream off
// R15: decode qr quantized once (FP8-rounded bf16, the GEMV's own rounding: exact) for wq_b on every card, X1 carries it
// (half the qr bytes); DSV4_NOQRB=1: fp32 qr, each wq_b block quantizes it. linq takes a bf16 input only with the fusion on
static bool E_qrb_off = getenv("DSV4_NOQRB") != nullptr;
static bool qrb_on() { return !E_qrb_off && !E_fuse_off; }
static bool E_f32k_off = getenv("DSV4_NOF32K") != nullptr;   // split-K fp32 GEMV off (old kernel)
static bool E_q1_off = false;
static bool E_qkv1_off = getenv("DSV4_NOQKV1") != nullptr;   // R8: one input quantization for wq_a + wkv (decode)
static bool E_ptime = getenv("DSV4_PTIME") != nullptr;      // prefill: per-layer timing log (syncs each layer)
static const bool E_attn2_off = getenv("DSV4_NOATTN2") != nullptr;   // [dsv4-pf-attn2] off: the old prefill attention kernel
static bool E_rp_off = getenv("DSV4_NOROUTEPUB") != nullptr;  // R10: fused routing tail off (k_route + q_fp8 + D2H + k_flag)
static bool E_hcf_off = getenv("DSV4_NOHCF") != nullptr;      // R10: fused mHC boundaries off
static const bool E_hcfr_off = getenv("DSV4_NOHCFR") != nullptr;   // R20 [dsv4-r20-hcfr]: fused mHC for 2 .. MAXR rows off
static bool hcfr_on(int n) { return n > 1 && n <= MAXR && !E_hcfr_off && !E_hcf_off; }
static const bool E_hcfr4_off = getenv("DSV4_NOHCFR4") != nullptr;   // [dsv4-dec2-hcfr2] off: k_hc_fused_r (rows in a loop)
static bool E_rf_off = getenv("DSV4_NOROPEF") != nullptr;     // R10: ropes inside the split attention kernels off
static bool E_kvt_off = getenv("DSV4_NOKVT") != nullptr;      // R10: fused window-KV tail off
static bool E_wqkv_off = getenv("DSV4_NOWQKV") != nullptr;    // R10: wq_a + wkv as one GEMV off
static bool E_gup_off = getenv("DSV4_NOGUP") != nullptr;      // R10: graph upload ahead of the launch off
static bool E_eapp_off = getenv("DSV4_NOEAPP") != nullptr;    // R10: next step's tier apply in the head-wait window off
static bool E_oq_off = getenv("DSV4_NOOQ") != nullptr;        // R10: wo_a input quantized by the attention store off
static bool E_gluq_off = getenv("DSV4_NOGLUQ") != nullptr;    // R10: fused expert GLU + q_fp8 off
// [dsv4-pf2-fx]: prefill routed experts of <= FXMAX rows as the fused IQ kernels (k_fx13 + k_fx2) instead of
// dequant + cuBLAS; DSV4_NOFX=1 off, DSV4_FXMAX=rows (default 448 since [dsv4-pf10-fxl] (128 with DSV4_NOFXL=1),
// clamped to 0 .. 65536; review pf11 L9)
static bool E_fx_off = getenv("DSV4_NOFX") != nullptr;
// [dsv4-pf10-fxl] DSV4_MHIST=1: histogram of the GPU routed experts' rows (count, rows) per m bin, printed at destroy
static const bool E_mhist = getenv("DSV4_MHIST") != nullptr;
static std::atomic<long long> g_mh_n[8], g_mh_r[8], g_mh_f[4][2];   // review pf11 M2: + 113..448 rows per w1 format
static inline void mhist_add(int m, XFmt f) {
    if (!E_mhist) return;
    const int b = m <= 8 ? 0 : m <= 32 ? 1 : m <= 112 ? 2 : m <= 256 ? 3 : m <= 448 ? 4 : m <= 1024 ? 5 : m <= 2048 ? 6 : 7;
    g_mh_n[b]++;
    g_mh_r[b] += m;
    if (m > 112 && m <= 448 && is_iq4(mat_fmt(f, 0))) {   // ([d14-200-ud-types] the R16 formats only)
        const int g = mat_fmt(f, 0) == XF_IQ2XXS ? 0 : mat_fmt(f, 0) == XF_IQ3XXS ? 1 : mat_fmt(f, 0) == XF_IQ2S ? 2 : 3;
        g_mh_f[g][0]++;
        g_mh_f[g][1] += m;
    }
}
// [dsv4-pf10-fxl]: default 448 (k_fxm above DSV4_FXLMIN rows; cuBLAS wins beyond ~450 rows), clamped to 0 .. 65536
static int E_fx_max = std::clamp(getenv("DSV4_FXMAX") ? atoi(getenv("DSV4_FXMAX")) : (getenv("DSV4_NOFXL") ? 128 : 448), 0, 65536);
// [dsv4-pf2-cpu]: prefill host experts of <= DSV4_CPUPF_MAX rows (default 8, 0 = off) may run on the CPU (exact
// bf16 weights, fp32 dot: order-only change), placed by the [dsv4-pf-lb] time model with the CPU as a 4th "card" of
// DSV4_CPUPF_BW GB/s (default 70) for all its threads; DSV4_NOCPUPF=1 off
static const int E_cpu_max = getenv("DSV4_NOCPUPF") ? 0 : std::clamp(getenv("DSV4_CPUPF_MAX") ? atoi(getenv("DSV4_CPUPF_MAX")) : 8, 0, 8);
static const double E_cpu_bw = std::clamp(getenv("DSV4_CPUPF_BW") ? atof(getenv("DSV4_CPUPF_BW")) : 70.0, 1.0, 1000.0);   // (review cpu L5)
static bool pfcpu_on(const Engine* E) { return E_cpu_max > 0 && E->gg && E->o.cpu_threads >= 4; }
static double g_eg_wait = 0, g_route_sync = 0;
// decode GPU profile (DSV4_DPROF=1): events at fixed points of each layer on every 8th decode step
// [r3-ledger] QE_LEDGER=<path> turns the same points on and adds every phase to the shared ledger (src/common/qe_ledger.h,
// canonical names in LPN; tools/ledger.py); both off: nothing recorded (host only, device code unchanged)
static bool E_dprof = getenv("DSV4_DPROF") != nullptr || qe_ledger::on();
constexpr int NPP = 11;
static const char* PPN[NPP] = {"start", "engram", "hc mixes + pre", "q / kv proj", "compressor + indexer", "wq_b + attention",
                               "wo_a + wo_b", "hc post + ffn mixes + pre", "router + route D2H", "GPU hot + shared experts", "lane wait + combine + post"};
static const char* LPN[NPP] = {"start", "engram", "hc_pre", "attention_proj", "attention_indexer", "attention", "attention_out",
                               "hc_post", "router", "moe", "tier_lane_wait"};
static void led_declare() {   // [r3-ledger] phases of the DSV4 step (GPU: owner stream of each layer's card; host: the runner)
    static bool done = false;
    if (done || !qe_ledger::on()) return;
    done = true;
    auto& L = qe_ledger::get();
    L.model("dsv4");
    L.phase("engram", "nvme", "Engram rows (layers 1 + 14): NVMe reads + e_wkv; DPROF point 1");
    L.phase("hc_pre", "latency", "mHC mixes + Sinkhorn + pre-RMS before the attention");
    L.phase("attention_proj", "vram", "q / kv projections (wq_a, wkv)");
    L.phase("attention_indexer", "vram", "compressor + indexer");
    L.phase("attention", "vram", "wq_b + attention (split over the cards, X1 hand-off)");
    L.phase("attention_out", "vram", "wo_a + wo_b");
    L.phase("hc_post", "latency", "mHC post + FFN mixes + pre-RMS");
    L.phase("router", "latency", "router + routing D2H (route_pub)");
    L.phase("moe", "vram", "GPU pool: hot + shared experts (beside the CPU lane)");
    L.phase("tier_lane_wait", "host", "GPU waits for the CPU lane, combine + post (overlaps the lane)");
    L.phase("tier_lane", "dram", "host: CPU lane, cold experts from host RAM (incl. barrier + dispatch)");
    L.phase("step_route_wait", "host", "host: waits for the routing flag (GPU dense chain + hand-offs)");
    L.phase("head", "vram", "host: split LM head");
    L.phase("drafter", "vram", "host: DSpark draft (window + block + head)");
    L.phase("step_host", "host", "host: rest of the pass (commit, boundary apply, bookkeeping)");
    L.phase("tier_admit", "link", "host -> GPU admissions (bytes only, off the critical path)");
}
// [r3-ledger] one DPROF pass read out: per layer and phase, on the layer's card
static void led_pass(const Engine* E, const std::string& kind, int l, int k, float ms);
static cudaEvent_t g_pe[NL][NPP];
static bool g_pon = false;
static double g_pacc[NPP] = {};
static double g_paccR[MAXR + 1][NPP] = {};   // R20: verify passes by rows (DSV4_DPROF)
static int g_pnR[MAXR + 1] = {};
static int g_psteps = 0;
// R9 nsys window (DSV4_NSYS=a,b: cudaProfilerStart at decode step a, stop at b; NVTX host ranges while on)
static int g_ns_a = -1, g_ns_b = -1, g_dstep = 0;
static bool g_nvtx = false;
struct NvR {
    bool on;
    NvR(const char* n) : on(g_nvtx) { if (on) nvtxRangePushA(n); }
    ~NvR() { if (on) nvtxRangePop(); }
};
// R22 drafter profile (DSV4_DRPROF=1): cudaEvents on the last card's stream at fixed points of draft_window /
// draft_block (every call), read after the block's own sync; per point mean ms (GPU time between consecutive points,
// launch gaps of the eager stream included) + the host enqueue time of the block
static const bool E_drprof = getenv("DSV4_DRPROF") != nullptr;
constexpr int NDP = 96;
static cudaEvent_t g_dev[NDP];
static const char* g_dlab[NDP];
static int g_dn = -1;                 // -1: closed
static std::vector<std::pair<std::string, double>> g_dpacc;   // label -> sum ms (first-seen order)
static long g_dcalls = 0;
static double g_denq = 0, g_dwall = 0;
static std::chrono::steady_clock::time_point g_dt0;
static void dp_open(cudaStream_t st) {
    if (!E_drprof || g_dn >= 0) return;
    if (!g_dev[0]) for (int i = 0; i < NDP; i++) DCK(cudaEventCreate(&g_dev[i]));
    g_dn = 0;
    g_dt0 = std::chrono::steady_clock::now();
    DCK(cudaEventRecord(g_dev[g_dn], st));
    g_dlab[g_dn++] = "start";
}
static inline void DPT(const char* lab, cudaStream_t st) {
    if (g_dn < 0 || g_dn >= NDP) return;
    DCK(cudaEventRecord(g_dev[g_dn], st));
    g_dlab[g_dn++] = lab;
}
static cudaEvent_t g_dhe[MAXCARDS][2];   // R22: the head GEMV share of cards 0 / 1 on their own streams (draft calls)
static bool g_dhon = false;
// R23 [dsv4-r23-hgap] DSV4_HPROF=1: every eager head GEMV (target verify / one-row, drafter) timed per card on its own
// stream by cudaEvents (only the GEMV: after the x hand-off wait), read one call later (no host sync added)
static const bool E_hprof = getenv("DSV4_HPROF") != nullptr;
struct HProf { cudaEvent_t e[MAXCARDS][2] = {}; int kind = -1, m = 0, nc = 0; };   // kind 0 target, 1 drafter
static HProf g_hp[2];
static int g_hpi = 0;
static double g_hpacc[2][MAXR + 1][MAXCARDS] = {};
static long g_hpn[2][MAXR + 1] = {};
// Test hook only (DSV4_TEST_DEVS with two ranks on one card): a kernel that polls for another rank's words keeps the card busy
// and the kernel that would send them may never start (3 ranks on 2 cards hang the same way). On such a card a pull first
// waits for the event behind the push into its ring, so it starts when its words are there; words, tags, rings and kernels
// are the same, a missing or wrong message still traps. Ranks with a card of their own poll as always.
// Events between cards cannot be captured, so inside the step graph a one-word k_xpush behind the push stores the tag into host
// memory and the pull waits for it in a batch memory operation node (the card's front end waits, no SM is occupied).
// One rank per card does not hang like this: no kernel that another card or the CPU lane needs is pending while the card polls for
// something that depends on it. All exchange kernels of a card run on its main stream, each push launched before its pull
// (tests/test_dsv4_card_arrays.py checks the stream), and the side stream st2, whose flags the CPU lane waits for, is joined
// before the kernel that needs its result. DSV4_PREDLATE=1 (off by default) drops one of those joins, with 3 cards too.
static bool g_xgate = false;
static CUresult cuCtxGetCurrent_(CUcontext* x) {   // (the driver API without linking libcuda)
    static CUresult (*f)(CUcontext*) = [] {
        void* p = nullptr;
        DCK(cudaGetDriverEntryPointByVersion("cuCtxGetCurrent", &p, 12000, cudaEnableDefault));
        return (CUresult(*)(CUcontext*))p;
    }();
    return f(x);
}
static int g_xg_ranks[MAXCARDS] = {};   // ranks per device
static std::map<std::pair<const uint4*, const Card*>, cudaEvent_t> g_xg_ev;   // (ring, sender) -> its event
static std::map<const uint4*, cudaEvent_t> g_xg_last;                         // ring -> the last push into it
static std::map<const uint4*, uint4*> g_xg_word;   // ring -> its word in host memory (step graph)
static uint4* g_xg_h = nullptr;                    // allocated at load (xgate_init)
constexpr size_t XG_N = 1024;
static void xgate_init() {
    if (!g_xgate) return;
    DCK(cudaHostAlloc((void**)&g_xg_h, XG_N * 16, cudaHostAllocPortable | cudaHostAllocMapped));
    memset(g_xg_h, 0, XG_N * 16);
}
static uint4* xgate_word(const uint4* ring) {
    uint4*& w = g_xg_word[ring];
    if (!w) {
        DCHECK(g_xg_h && g_xg_word.size() <= XG_N, "test hook: words");
        w = g_xg_h + g_xg_word.size() - 1;
    }
    return w;
}
static void one_word(const Card& c, uint4* to, unsigned tag) {   // an existing kernel: {anything, 0, 0, tag} behind the stream's work
    XSeg g{};
    g.p[0] = (uint32_t*)c.d_tok;
    g.ld[0] = g.w[0] = g.tot = g.wpr = g.nseg = g.nr[0] = 1;
    g.rmask[0] = -1;
    k_xpush<<<1, 128, 0, c.st>>>(g, 1, to, nullptr, tag);
}
static void xgate_graph_wait(const Card& c, const uint4* ring, unsigned tag) {
    using Add = CUresult (*)(CUgraphNode*, CUgraph, const CUgraphNode*, size_t, const CUDA_BATCH_MEM_OP_NODE_PARAMS*);
    static Add add = [] {
        void* f = nullptr;
        DCK(cudaGetDriverEntryPointByVersion("cuGraphAddBatchMemOpNode", &f, 12000, cudaEnableDefault));
        return (Add)f;
    }();
    DevGuard dg(c.dev);
    cudaStreamCaptureStatus cs;
    cudaGraph_t g = nullptr;
    const cudaGraphNode_t* dep = nullptr;
    size_t nd = 0;
    DCK(cudaStreamGetCaptureInfo(c.st, &cs, nullptr, &g, &dep, nullptr, &nd));
    DCHECK(cs == cudaStreamCaptureStatusActive, "test hook: no capture");
    CUstreamBatchMemOpParams op{};
    op.operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
    op.waitValue.address = (CUdeviceptr)&xgate_word(ring)->w;
    op.waitValue.value = tag;
    op.waitValue.flags = CU_STREAM_WAIT_VALUE_GEQ;
    CUDA_BATCH_MEM_OP_NODE_PARAMS p{};
    DCHECK(cuCtxGetCurrent_(&p.ctx) == CUDA_SUCCESS, "test hook: context");
    p.count = 1;
    p.paramArray = &op;
    CUgraphNode n = nullptr;
    const CUresult r = add(&n, (CUgraph)g, (const CUgraphNode*)dep, nd, &p);
    DCHECK(r == CUDA_SUCCESS, "test hook: wait node: CUDA driver error %d", (int)r);
    cudaGraphNode_t nn = (cudaGraphNode_t)n;
    DCK(cudaStreamUpdateCaptureDependencies(c.st, &nn, nullptr, 1, cudaStreamSetCaptureDependencies));
}
static void xgate_push(const Card& c, const uint4* ring, unsigned tag) {
    if (!g_xgate || !ring) return;
    if (tl_cap) {
        one_word(c, xgate_word(ring), tag);
        return;
    }
    cudaEvent_t& ev = g_xg_ev[{ring, &c}];
    DevGuard dg(c.dev);
    if (!ev) DCK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
    DCK(cudaEventRecord(ev, c.st));
    g_xg_last[ring] = ev;
}
static void xgate_pull(const Card& c, const uint4* ring, unsigned tag) {
    if (!g_xgate || g_xg_ranks[c.dev] < 2) return;
    static const bool graph_off = getenv("DSV4_TEST_NOGRAPHGATE") != nullptr;   // (test: hangs after a while, to see the message)
    if (tl_cap && graph_off) return;
    if (tl_cap) {
        xgate_graph_wait(c, ring, tag);
        return;
    }
    auto it = g_xg_last.find(ring);
    DCHECK(it != g_xg_last.end(), "test hook: a pull from a ring nobody has written");
    DCK(cudaStreamWaitEvent(c.st, it->second, 0));
}
// DSV4_XLOG=1 (debug): an event behind every exchange launch of an eager pass, so a pass that waits for more than 5 s (hspin)
// says per card which exchange it finished last and which it is in: the missing message and its two ends
static const bool E_xlog = getenv("DSV4_XLOG") && atoi(getenv("DSV4_XLOG")) != 0;
struct XLogRec { const Card* c = nullptr; const char* what = ""; unsigned tag = 0; cudaEvent_t ev = nullptr; };
static std::mutex g_xl_mu;
static std::vector<XLogRec> g_xl;   // a ring of the last XL_N launches over all cards, in launch order
static size_t g_xl_n = 0;
constexpr size_t XL_N = 8192;
// inside the step graph (events cannot be captured across cards): a one-word k_xpush behind each exchange launch stores its tag
// into pinned host memory, one word per (rank, launch name), so the last kernel each rank finished is known after a hang
static std::map<std::pair<const Card*, std::string>, uint4*> g_xmark;
static uint4* g_xmark_h = nullptr;
constexpr size_t XMARK_N = 1024;
static void xmark(const Card& c, const char* what, unsigned tag) {
    std::lock_guard<std::mutex> lk(g_xl_mu);
    if (!g_xmark_h) return;   // (allocated by the first eager launch)
    uint4*& p = g_xmark[{&c, what}];
    if (!p) {
        if (g_xmark.size() > XMARK_N) return;
        p = g_xmark_h + g_xmark.size() - 1;
    }
    one_word(c, p, tag);
}
static void xlog(const Card& c, const char* what, unsigned tag, cudaStream_t s = nullptr) {
    if (!E_xlog) return;
    if (tl_cap) {
        if (!s) xmark(c, what, tag);
        return;
    }
    XLogRec n;
    n.c = &c;
    n.what = what;
    n.tag = tag;
    cudaEvent_t old = nullptr;
    DevGuard dg(c.dev);
    DCK(cudaEventCreateWithFlags(&n.ev, cudaEventDisableTiming));
    DCK(cudaEventRecord(n.ev, s ? s : c.st));   // (may block when the card is stuck: not under the lock, the dump needs it)
    static std::once_flag once;
    std::call_once(once, [] {
        uint4* h = nullptr;   // (not under the lock: a failure dumps, and the dump needs it)
        DCK(cudaHostAlloc((void**)&h, XMARK_N * 16, cudaHostAllocPortable | cudaHostAllocMapped));
        memset(h, 0, XMARK_N * 16);
        std::lock_guard<std::mutex> lk(g_xl_mu);
        g_xmark_h = h;
    });
    {
        std::lock_guard<std::mutex> lk(g_xl_mu);
        if (g_xl.empty()) g_xl.resize(XL_N);
        XLogRec& r = g_xl[g_xl_n++ % XL_N];
        old = r.ev;
        r = n;
    }
    if (old) cudaEventDestroy(old);   // (events belong to a card: made anew for each record)
}
// rings in host memory (no P2P): what the CPU reads there while a pass is stuck, step graph included: the two newest tags of each
// ring and how many words carry them. All words there = the reader missed them; some or none = the sender has not stored them
static void xring_dump(const Engine* E) {
    if (!E->hostx && !E->xring_host) return;
    const int nc = (int)E->cards.size();
    logf_("xring newest pass launched or captured %u\n", (unsigned)E->xseq);
    std::set<const uint4*> seen;
    auto one = [&](int k, const char* nm, const uint4* p, size_t n) {
        if (!p || !seen.insert(p).second) return;
        std::map<unsigned, int, std::greater<unsigned>> t;
        for (size_t i = 0; i < n; i++)
            if (const unsigned w = *(const volatile unsigned*)&p[i].w) t[w]++;
        std::string s;
        int m = 0;
        for (auto& x : t) {
            if (m++ == 2) break;
            char b[96];
            snprintf(b, sizeof b, " | pass %u layer %u msg %u: %d words", x.first / 512, x.first / 8 % 64, x.first % 8, x.second);
            s += b;
        }
        logf_("xring rank %d %s%s\n", k, nm, s.empty() ? " | empty" : s.c_str());
    };
    for (int k = 0; k < nc; k++) {
        const Card& c = E->cards[k];
        one(k, "X1", c.rx1, (size_t)MAXR * X1W);
        for (int j = 0; j < nc; j++) {
            const std::string f = " from " + std::to_string(j);
            if (c.rx2) one(k, ("X2" + f).c_str(), c.rx2 + (size_t)j * MAXR * x2w_of(nc), (size_t)MAXR * x2w_of(nc));
            if (c.rx3) one(k, ("X3" + f).c_str(), c.rx3 + (size_t)j * MAXR * x3w_of(nc), (size_t)MAXR * x3w_of(nc));
            if (c.rx5h) one(k, ("X5 headers" + f).c_str(), c.rx5h + (size_t)j * MAXR * TOPK, (size_t)MAXR * TOPK);
            if (c.rx5) one(k, ("X5 rows" + f).c_str(), c.rx5 + (size_t)j * MAXR * TOPK * YW, (size_t)MAXR * TOPK * YW);
        }
        one(k, "X4", c.rx4, (size_t)(D + 2 * TOPK + 2) / 3);   // (the first row)
        one(k, "hand-off", c.rxh, 7008);
        one(k, "hand-off candidates", c.rxc, (size_t)((E->o.maxctx / CAND_BS + 1 + 3) / 4 + 2) / 3);
        one(k, "head", c.rxx, (size_t)(D + 2) / 3);
    }
}
static void xlog_dump(const Engine* E) {
    static std::atomic<unsigned> done{~0u};   // once a pass: after 5 s of waiting, or when the process ends
    if (!E_xlog || done.exchange(E->xseq) == E->xseq) return;
    std::lock_guard<std::mutex> lk(g_xl_mu);
    for (auto& m : g_xmark) {
        const unsigned t = *(const volatile unsigned*)&m.second->w;
        logf_("xmark rank %d graph: %s done: pass %u layer %u msg %u\n", (int)(m.first.first - E->cards.data()), m.first.second.c_str(),
              t / 512, t / 8 % 64, t % 8);
    }
    for (size_t k = 0; k < E->cards.size(); k++) {
        const XLogRec* last = nullptr;
        std::string open;
        int no = 0;
        for (size_t i = g_xl_n > XL_N ? g_xl_n - XL_N : 0; i < g_xl_n; i++) {
            const XLogRec& r = g_xl[i % XL_N];
            if (r.c != &E->cards[k]) continue;
            if (cudaEventQuery(r.ev) == cudaSuccess) { last = &r; continue; }
            if (no++ < 4) {   // tag = (pass * 64 + layer) * 8 + message
                char b[96];
                snprintf(b, sizeof b, "%s%s (pass %u layer %u)", no > 1 ? ", " : "", r.what, r.tag / 512, r.tag / 8 % 64);
                open += b;
            }
        }
        logf_("xlog rank %zu (device %d): last done %s (pass %u layer %u); %d open: %s\n", k, E->cards[k].dev, last ? last->what : "-",
              last ? last->tag / 512 : 0, last ? last->tag / 8 % 64 : 0, no, open.c_str());
    }
    xring_dump(E);   // (last: the longest part)
}
// DSV4_NC=4 only (create() sets dsv4_on_fatal): a failed check or CUDA call ends the process; say what it means for the user
static Engine* g_fatal_E = nullptr;
static void cards_fatal() {
    static std::atomic<int> state{0};   // 0 nobody, 1 a thread is telling, 2 told
    static thread_local bool mine = false;
    if (mine) return;                   // (a failure while telling)
    int nobody = 0;
    if (!state.compare_exchange_strong(nobody, 1)) {   // another thread tells: let it finish before this one ends the process
        for (int i = 0; i < 50 && state.load() != 2; i++) usleep(100000);
        return;
    }
    mine = true;
    const Engine* E = g_fatal_E;
    const size_t nc = E ? E->cards.size() : 4;
    logf_("FATAL: DSV4_NC=%zu: the engine stopped (reason above); the request and the server end here. To run on three cards again, start "
          "without DSV4_NC (or with DSV4_NC=3). tools/dsv4/cards_compare.py tests this machine with four cards.\n", nc);
    for (size_t k = 0; E && k < nc; k++)
        if (E->ev_probe[k] && cudaEventQuery(E->ev_probe[k]) == cudaErrorLaunchFailure)
            logf_("FATAL: card %zu stopped with an error: it waited 20 s or more for data of another card or of the CPU that never came, or a "
                  "kernel failed.\n", k);
    if (E) xlog_dump(E);
    state = 2;
}
// R23 [dsv4-r23-hstore]: the split head's m >= 2 rows with k_gemv_bf16s (block-staged 32-128 B stores into the last
// card's logits instead of 4 B remote stores per (row, x row); RPW rows per warp by the microbench, hgap/b3-b4);
// every row bitwise = k_gemv_bf16 = the one-row head. DSV4_NOHSTORE=1 = k_gemv_bf16
static const bool g_hstore = getenv("DSV4_NOHSTORE") == nullptr;
template <int R, int RPW>   // R23 (review r23 L2): the grid from RPW (8 RPW rows per block), never written twice
static void launch_bf16s(const bf16* W, int N, const float* x, float* y, cudaStream_t st) {
    k_gemv_bf16s<R, RPW><<<cdiv(N, 8 * RPW), 256, 0, st>>>(W, N, D, x, D, y, V);
}
static void head_rows_gemv(int m, const bf16* W, int N, const float* x, float* y, cudaStream_t st) {
    if (!g_hstore || m == 1) {
        GEMV_DISPATCH(k_gemv_bf16, m, cdiv(N, 8), st, W, N, D, x, D, y, V);
        return;
    }
    switch (m) {
        case 2: launch_bf16s<2, 1>(W, N, x, y, st); break;
        case 3: launch_bf16s<3, 4>(W, N, x, y, st); break;
        case 4: launch_bf16s<4, 4>(W, N, x, y, st); break;
        case 5: launch_bf16s<5, 4>(W, N, x, y, st); break;
        case 6: launch_bf16s<6, 2>(W, N, x, y, st); break;
        case 7: launch_bf16s<7, 4>(W, N, x, y, st); break;
        case 8: launch_bf16s<8, 4>(W, N, x, y, st); break;
        default: DCHECK(false, "head rows %d", m);
    }
}
static void hp_read(HProf& h) {
    if (h.kind < 0) return;
    for (int k = 0; k < h.nc; k++) {
        float ms = 0.f;
        // R23 (review r23 L4): never blocks (a sample not done yet is skipped), never clears an unrelated error
        if (cudaEventQuery(h.e[k][1]) != cudaSuccess || cudaEventElapsedTime(&ms, h.e[k][0], h.e[k][1]) != cudaSuccess) {
            h.kind = -1;
            return;
        }
        g_hpacc[h.kind][h.m][k] += ms;
    }
    g_hpn[h.kind][h.m]++;
    h.kind = -1;
}
static double g_dhacc[MAXCARDS] = {};
static int* g_drids = nullptr;   // R22 profile: the drafter's routing per stage (pinned host, 3 x 48 ints)
static long g_dpairs = 0, g_ddist = 0, g_dstages = 0;
static void dp_close() {   // after the stream sync
    if (g_dn < 0) return;
    if (g_drids) {
        for (int k = 0; k < 3; k++) {
            const int* r = g_drids + 48 * k;
            if (r[47] != 1) continue;   // stage not recorded this call
            int seen[16], ns = 0;
            for (int i = 0; i < 5 * TOPK; i++) {
                if (i % TOPK >= 3) continue;   // the drafter's top-3 (padding ids after)
                g_dpairs++;
                bool dup = false;
                for (int j = 0; j < ns; j++) dup |= seen[j] == r[i];
                if (!dup && ns < 16) seen[ns++] = r[i];
            }
            g_ddist += ns;
            g_dstages++;
            g_drids[48 * k + 47] = 0;
        }
    }
    if (g_dhon) {
        for (int k = 0; k < MAXCARDS; k++) {
            if (!g_dhe[k][0]) continue;   // R23 (review r22 L1): 2 cards: one head share
            float ms = 0.f;
            DCK(cudaEventElapsedTime(&ms, g_dhe[k][0], g_dhe[k][1]));
            g_dhacc[k] += ms;
        }
        g_dhon = false;
    }
    for (int i = 1; i < g_dn; i++) {
        float ms = 0.f;
        DCK(cudaEventElapsedTime(&ms, g_dev[i - 1], g_dev[i]));
        size_t j = 0;
        while (j < g_dpacc.size() && g_dpacc[j].first != g_dlab[i]) j++;
        if (j == g_dpacc.size()) g_dpacc.push_back({g_dlab[i], 0.0});
        g_dpacc[j].second += ms;
    }
    float tot = 0.f;
    DCK(cudaEventElapsedTime(&tot, g_dev[0], g_dev[g_dn - 1]));
    g_dwall += tot;
    g_dcalls++;
    g_dn = -1;
}
static void ns_tick() {
    if (g_ns_a == -1) {
        const char* v = getenv("DSV4_NSYS");
        g_ns_a = -2;
        if (v) sscanf(v, "%d,%d", &g_ns_a, &g_ns_b);
    }
    g_dstep++;
    if (g_dstep == g_ns_a) { DCK(cudaProfilerStart()); g_nvtx = true; }
    if (g_dstep == g_ns_b) { DCK(cudaProfilerStop()); g_nvtx = false; }
}
static inline void PP(int l, int k, cudaStream_t st) {
    if (g_pon && l < NL && !tl_cap) DCK(cudaEventRecord(g_pe[l][k], st));   // (R20: drafter layers / captures never)
}
#include "prefill_prof.h"   // [dsv4-pf-pprof] prefill profile (DSV4_PPROF, opt-in)

// FP8-weight linear with the reference's input quantization: y[n][N] = q_fp8(x) . W^T. grp: grouped wo_a
// (W rows per group; x columns per group = W.K, x row stride ldx)
// xq (optional, R8): x already quantized to FP8-rounded bf16 [n][Kx] by the caller (shared by several GEMVs on the
// same input, e.g. wq_a and wkv): the GEMV stages it with 16 B copies instead of quantizing in every block (same values)
// returns whether the bf16 input xq was used (review r15 N5: callers that need it check this, not a copy of the rule)
static bool linq(Card& c, const F8& W, const float* x, int ldx, int n, float* y, int ldy, int grp = 0,
                 const bf16* xq = nullptr, cudaStream_t sx = nullptr) {
    cudaStream_t s = sx ? sx : c.st;   // R17: sx = a side stream (the shared expert beside the routed experts)
    if (W.sq) {   // release prep [dsv4-rel-q8]: a GGUF Q8_0 weight (int8 + fp16 per 32)
        const int Kx = grp ? W.K * (W.N / grp) : W.K;
        if (n <= MAXR) {   // decode rows: x to int8 per 32, dp4a (the drafter's int8 kernel with per-32 weight scales)
            DCHECK(c.d_di8, "Q8_0 linear: no int8 scratch on card %d", c.dev);
            const size_t so = sx ? (size_t)MAXR * NH * HD : 0;
            i8_linear(s, (const int8_t*)W.w, W.sq, W.N, W.K, grp, x, ldx, n, y, ldy, c.d_di8 + so, c.d_di8s + so / 32,
                      (size_t)MAXR * NH * HD, true);
            return false;
        }
        DCHECK(!sx, "Q8_0 linear: prefill rows on a side stream");
        // prefill: x as bf16 (no FP8 rounding: the weights are not FP8), weights dequantized in row slices, bf16 GEMM
        k_to_bf16s<<<cdiv((size_t)n * Kx, 256), 256, 0, s>>>(x, ldx, n, Kx, c.xb, Kx);
        const int ng = grp ? W.N / grp : 1;
        const int rows_g = grp ? grp : W.N;
        int slice = std::max<int>(32, (int)std::min<size_t>(rows_g, c.deq_elems / W.K) / 32 * 32);
        for (int g = 0; g < ng; g++)
            for (int r0 = 0; r0 < rows_g; r0 += slice) {
                int nr = std::min(slice, rows_g - r0);
                int rr = g * rows_g + r0;
                k_deq_q8<<<cdiv((size_t)nr * W.K / 2, 256), 256, 0, s>>>((const int8_t*)W.w, W.sq, W.K, rr, nr, c.deq);
                gemm_bf16(c.blas, c.xb + (size_t)g * W.K, Kx, c.deq, W.K, y + rr, ldy, n, nr, W.K);
            }
        return false;
    }
    if (W.si) {   // R22 [dsv4-r22-di8]: a drafter int8 tensor (decode rows only); a side-stream call has its own scratch
        DCHECK(n <= MAXR, "int8 linear: n %d", n);
        const size_t so = sx ? (size_t)MAXR * NH * HD : 0;
        i8_linear(s, (const int8_t*)W.w, W.si, W.N, W.K, grp, x, ldx, n, y, ldy, c.d_di8 + so, c.d_di8s + so / 32,
                  (size_t)MAXR * NH * HD);   // (the scratch half: R23 review r22 L3 / r23 L7, checked in i8_linear)
        return false;
    }
    const int Kx = grp ? W.K * (W.N / grp) : W.K;   // columns of x per row
    // R18 (review r17 L6): a side-stream call uses its own scratch (never the main stream's c.f32tmp / c.xb)
    DCHECK(!sx || (n <= MAXR && Kx <= 8192), "linq on a side stream: n %d Kx %d", n, Kx);
    float* const ft = sx ? c.f32s : c.f32tmp;
    bf16* const xbt = sx ? c.xbs : c.xb;
    if (n <= MAXR) {
        const int lpr = gemv_lpr(W.K), rpb = 8 * (32 / lpr);
        // R18: 2-8 rows at K >= 2048 stage x per K tile (k_gemv_f8t: same per-row arithmetic, 1.2-1.6x faster at 4-8 rows)
        const bool tiled = n >= 2 && W.K >= 2048 && !E_f8t_off;
        size_t smem = tiled ? (size_t)n * 64 * lpr * 2
                            : (size_t)n * W.K * 2 <= F8_SMEM_MAX ? (size_t)n * W.K * 2 : 0;   // R17: up to 96 KB
        // input quantization fused into the GEMV's staging when x goes through shared memory (round 3)
        const float* xin = x;
        int lx = ldx, qx = 1;
        bool used = false;
        if (xq && smem && !E_fuse_off && Kx % 8 == 0) {
            used = true;
            xin = (const float*)xq;
            lx = Kx;
            qx = 2;
        } else if (!smem || E_fuse_off) {
            q_fp8(s, x, ldx, n, Kx, ft, Kx, nullptr, 0);
            xin = ft;
            lx = Kx;
            qx = 0;
        } else if ((size_t)cdiv(W.N, rpb) * W.K * n > ((size_t)1 << 20) && !E_q1_off && Kx % 8 == 0) {
            // many blocks: quantize once to bf16 instead of in every block (wo_a / wo_b / wq_b / shared w1, w3)
            q_fp8(s, x, ldx, n, Kx, nullptr, 0, xbt, Kx);
            xin = (const float*)xbt;
            lx = Kx;
            qx = 2;
        }
        if (tiled) {
            if (lpr == 32) GEMV_DISPATCH_T(32, n, cdiv(W.N, rpb), smem, s, W.w, W.s, W.N, W.K, xin, lx, y, ldy, grp, qx)
            else if (lpr == 16) GEMV_DISPATCH_T(16, n, cdiv(W.N, rpb), smem, s, W.w, W.s, W.N, W.K, xin, lx, y, ldy, grp, qx)
            else GEMV_DISPATCH_T(8, n, cdiv(W.N, rpb), smem, s, W.w, W.s, W.N, W.K, xin, lx, y, ldy, grp, qx)
        } else if (lpr == 32) GEMV_DISPATCH_LPR(32, n, cdiv(W.N, rpb), smem, s, W.w, W.s, W.N, W.K, xin, lx, y, ldy, grp, qx)
        else if (lpr == 16) GEMV_DISPATCH_LPR(16, n, cdiv(W.N, rpb), smem, s, W.w, W.s, W.N, W.K, xin, lx, y, ldy, grp, qx)
        else GEMV_DISPATCH_LPR(8, n, cdiv(W.N, rpb), smem, s, W.w, W.s, W.N, W.K, xin, lx, y, ldy, grp, qx)
        return used;
    }
    q_fp8(s, x, ldx, n, Kx, nullptr, 0, c.xb, Kx);
    const int ng = grp ? W.N / grp : 1;
    const int rows_g = grp ? grp : W.N;
    int slice = std::max<int>(32, (int)std::min<size_t>(rows_g, c.deq_elems / W.K) / 32 * 32);
    for (int g = 0; g < ng; g++)
        for (int r0 = 0; r0 < rows_g; r0 += slice) {
            int nr = std::min(slice, rows_g - r0);
            int rr = g * rows_g + r0;
            k_deq_f8<<<cdiv((size_t)nr * W.K / 2, 256), 256, 0, s>>>(W.w, W.s, W.K, rr, nr, c.deq);
            gemm_bf16(c.blas, c.xb + (size_t)g * W.K, Kx, c.deq, W.K, y + rr, ldy, n, nr, W.K);
        }
    return false;
}
// fp32-weight (or BF16-weight, R10) linear, no input quantization
template <typename WT>
static void lin32(Card& c, const WT* W, int N, int K, const float* x, int ldx, int n, float* y, int ldy) {
    if (n <= MAXR) {
        if (N <= 4096 && K >= 1024 && !E_f32k_off) {   // split-K: small N would leave most SMs idle
            switch (n) {
                case 1: k_gemv_f32k<1, 4><<<cdiv(N, 2), 256, 0, c.st>>>(W, N, K, x, ldx, y, ldy); break;
                case 2: k_gemv_f32k<2, 4><<<cdiv(N, 2), 256, 0, c.st>>>(W, N, K, x, ldx, y, ldy); break;
                case 3: k_gemv_f32k<3, 4><<<cdiv(N, 2), 256, 0, c.st>>>(W, N, K, x, ldx, y, ldy); break;
                case 4: k_gemv_f32k<4, 4><<<cdiv(N, 2), 256, 0, c.st>>>(W, N, K, x, ldx, y, ldy); break;
                case 5: k_gemv_f32k<5, 4><<<cdiv(N, 2), 256, 0, c.st>>>(W, N, K, x, ldx, y, ldy); break;
                case 6: k_gemv_f32k<6, 4><<<cdiv(N, 2), 256, 0, c.st>>>(W, N, K, x, ldx, y, ldy); break;
                case 7: k_gemv_f32k<7, 4><<<cdiv(N, 2), 256, 0, c.st>>>(W, N, K, x, ldx, y, ldy); break;
                default: k_gemv_f32k<8, 4><<<cdiv(N, 2), 256, 0, c.st>>>(W, N, K, x, ldx, y, ldy); break;
            }
            return;
        }
        GEMV_DISPATCH(k_gemv_f32, n, cdiv(N, 8), c.st, W, N, K, x, ldx, y, ldy);
        return;
    }
    const float* Wf = (const float*)W;
    if constexpr (!std::is_same_v<WT, float>) {   // prefill: widen into the (chunk-mode) dequant scratch
        DCHECK(c.deq && (size_t)N * K * 4 <= c.deq_elems * 2, "lin32 bf16 scratch");
        k_bf16_f32<<<cdiv((size_t)N * K, 256), 256, 0, c.st>>>(W, (size_t)N * K, (float*)c.deq);
        Wf = (const float*)c.deq;
    }
    sgemm(c.blas, x, ldx, Wf, K, y, ldy, n, N, K);
}

