// Inkling engine: slot offset tables, application views, steering rows, attention split counts. Lines 4891-5042 of src/inkling/ink.cu before the split.
// Holds: sko_upload, view, steer_rows, steer_go, set_steering, attn_splits.
// A piece of engine.cu, included there inside struct Engine::Impl (namespace ink) after sample_filter.inc; not a standalone header.
    void sko_upload() {
        std::vector<int> r(S), g(S), d(S);
        for (int i = 0; i < S; i++) {
            r[i] = i * nkvA() * RING;
            g[i] = sbase[i];
            d[i] = i * NKV * dcap[0];
        }
        CU(cudaMemcpyAsync(SKO_R, r.data(), S * 4, cudaMemcpyHostToDevice, st));
        CU(cudaMemcpyAsync(SKO_G, g.data(), S * 4, cudaMemcpyHostToDevice, st));
        CU(cudaMemcpyAsync(SKO_DR, d.data(), S * 4, cudaMemcpyHostToDevice, st));
        CU(cudaStreamSynchronize(st));
    }
    const int* dsko(int i) const { return (i == 1 && !getenv("INK_DR_TEST")) ? SKO_G : SKO_DR; }
    std::vector<int> spos;                 // per-slot positions (spos[cur] is stale while selected: pos is live)
    std::vector<std::vector<int>> shist;   // per-slot token histories (hist is live for cur)
    int *DRT = nullptr, *HRT = nullptr;    // row table (device / pinned), RT_* layout
    int rpos_h[MROW] = {}, nseg_h = 1;
    bool rows_batch = false;   // the row step's tokens come from HTOK (step_rows) instead of the drafter's DTOK
    int* HTOK = nullptr;       // host copy: row positions, segments of the current row step
    AppState view(int a, int sl) const {
        AppState v = A0[a];
        const size_t ko = v.ring ? (size_t)sl * nkvA() * v.cap * HD : (size_t)sbase[sl] * HD;   // [ink-srv-pool] global rows: the slot's interval
        v.K += ko;
        v.V += ko;
        v.kst += (size_t)sl * 3 * KVD;
        v.vst += (size_t)sl * 3 * KVD;
        v.ast += (size_t)sl * 3 * H;
        v.mst += (size_t)sl * 3 * H;
        return v;
    }
    bf16* emb_host = nullptr;   // mmapped embedding (rows gathered on the host)
    bf16 *embn = nullptr, *fnorm = nullptr, *unemb = nullptr;
    G12Args head12{};
    HeadArgs h2{};   // two-stage head (INK_HEAD2=0: the full 12-bit head)
    bool head2 = true;
    bf16* WS = nullptr;   // prefill: one layer's qkv / wo planes decoded to BF16 for cuBLAS (only dec16 writes it; else ws_invalidate())
    const void* ws_tag = nullptr;   // planes WS currently holds (dec16)
    float *outq = nullptr, *msgq = nullptr, *msgkv = nullptr;
    cublasHandle_t blas;
    cudaStream_t st;
    size_t dev_bytes = 0;
    int pos = 0, last_T = 1;
    // buffers (CH rows)
    bf16 *emb_rows_h = nullptr, *emb_rows_d = nullptr;
    float *E, *X6, *X12[2], *H17[2], *X18, *HA, *HB, *XA[3], *XG[3], *M[4], *Rr, *ATT, *MI, *MIG, *XMF, *MO, *P, *Qf,
        *Rf, *Sf, *ACT, *WTS, *FIN, *LOG;
    bf16 *XB[3], *AO, *XMB, *FINB;
    int *IDS, *ARG, *dpos, *ACNT, *RCNT;
    OrdBuf* ORD = nullptr;   // [ink-b-xord] per-application entry order (row steps)
    float* DPART = nullptr;  // [ink-b-dnsh] per-entry down partials [MROW][TOPK][H]
    unsigned* BCHK = nullptr;  // [ink-bres-gram] precision check counters (INK_BRES_CHK=1)
    float* MN = nullptr;       // [ink-bres-gram] loop-message squared norms [12][VR][4]
    float *ZB, *SC, *PM, *PL, *PA, *M48, *BMAX, *RFP, *RFS;
    int* hpos = nullptr;   // pinned: position of the first token of the next forward
    cudaGraphExec_t gstep = nullptr;
    bool cap_filt = false;   // [ink-samp-dev] the step graph holds the filter kernels
    // [ink-steer] activation steering: d_stw = the loaded vectors' folded w [n][2][NAPP][H] (null: none loaded, nothing
    // launched), d_stsel = each slot's selection [S][8] ints (vec, mode, lo, hi, scale bits; vec -1 off) read by k_steer at
    // run time; st_on = the slots steered (host). stv: the body being issued launches the steering kernels (set by body()
    // from its rows' slots; the step graph / row graphs are keyed by it, so unsteered steps replay the plain graphs)
    float* d_stw = nullptr;
    int* d_stsel = nullptr;
    std::vector<unsigned char> st_on;
    bool stv = false, cap_stv = false;
    bool steer_rows(int k) const {   // any of the k rows of the row table HRT on a steered slot
        if (!d_stsel) return false;
        for (int j = 0; j < k; j++)
            if (st_on[HRT[RT_SLOT + j]]) return true;
        return false;
    }
    bool steer_now(int T) const { return d_stsel && (vR ? steer_rows(vR) : (T > 0 && st_on[cur])); }
    void steer_go(float* y, const float* base, int T, int vis, int blk) {   // (inside layer_: the write of this call's rows)
        k_steer<<<T, 256, 0, st>>>(y, base, d_stw, d_stsel, vR ? DRT : nullptr, cur, vis, blk);
    }
    void set_steering(int sl, int vec, int mode, int lo, int hi, float scale) {
        ICHECK(sl >= 0 && sl < S, "set_steering: slot %d of %d", sl, S);
        if (!d_stsel) {
            ICHECK(vec < 0, "set_steering: no steering vectors loaded");
            return;
        }
        ICHECK(vec < 0 || (vec < o.steer_n && mode >= 0 && mode <= 1 && lo >= 0 && hi < NAPP && lo <= hi && std::isfinite(scale)),
               "set_steering: vector %d mode %d visits %d..%d", vec, mode, lo, hi);
        int b[8] = {vec < 0 ? -1 : vec, mode, lo, hi, 0, 0, 0, 0};
        memcpy(&b[4], &scale, 4);
        CU(cudaMemcpyAsync(d_stsel + 8 * sl, b, sizeof b, cudaMemcpyHostToDevice, st));   // (ordered after the queued steps)
        CU(cudaStreamSynchronize(st));
        st_on[sl] = vec >= 0;
    }
    int cap_C[2] = {0, 0};   // [ink-attn-tb] chunk keys the step graph was captured with
    cudaEvent_t ev_stage;
    // [ink-tp-pf2] TP prefill in two half-chunks on two streams: half A runs body() on st, half B on st2 with every
    // application gated by A's event of the same application (K / V rows, rings, conv states of A first); the two halves
    // use disjoint rows of every row buffer (B = the row offset TA) and their own per-call scratch, so A may run ahead and
    // its collective copies (copy engines) overlap B's kernels
    // generalised to K sub-chunks (INK_TPPFK, default 2): sub-chunk j waits for j - 1's application; slot 0 of the arrays
    // below is unused (sub-chunk 0 runs on the members themselves)
    static constexpr int PFK_MAX = 6;
    bool pf2 = false;
    int pfk = 2;
    int pf_half = -1;   // -1: one body; j: sub-chunk j
    cudaStream_t st2[PFK_MAX] = {}, cps2[PFK_MAX] = {};
    cublasHandle_t blas2[PFK_MAX] = {};
    cudaEvent_t pfEv[PFK_MAX][NAPP] = {}, pfJ[PFK_MAX] = {};
    int *dpos2[PFK_MAX] = {}, *hpos2[PFK_MAX] = {};
    bf16* WS2[PFK_MAX] = {};
    const void* ws_tag2[PFK_MAX] = {};
    int *pOFF2[PFK_MAX] = {}, *pUNITS2[PFK_MAX] = {}, *pNU2[PFK_MAX] = {};
    float *pZp2[PFK_MAX] = {}, *pZs2[PFK_MAX] = {};
    int pf_npmax = 0;
    bool stage_pending = false, capturing = false;
    int ab = 0;
    bool cmp_on = getenv("INK_ATTN_CMP") != nullptr;
    bool ustat = getenv("INK_USTAT") != nullptr;
    int bres2_min = getenv("INK_BR2MIN") ? atoi(getenv("INK_BR2MIN")) : 8;   // [ink-b-bres2] two-phase bres of row steps from T rows (A/B 132: off; k2-k6 verify lose 0.1-0.3 ms with it)
    int bres2_tt = getenv("INK_BR2TT") ? atoi(getenv("INK_BR2TT")) : 4;     // tokens per phase-B block (z)
    int bres2_ttr = getenv("INK_BR2TR") ? atoi(getenv("INK_BR2TR")) : 4;    // tokens per phase-B block (router)
    float* XZ = nullptr;
    int rpw_min = getenv("INK_RPW") ? atoi(getenv("INK_RPW")) : 5;   // [ink-bres-rpw] verify router bres with 2 experts per warp from this k
    bool convseg = !getenv("INK_CONVSEG") || atoi(getenv("INK_CONVSEG"));   // [ink-tp-convseg] row-step conv chains one block row per segment
    int x8sh_min = getenv("INK_X8SH") ? atoi(getenv("INK_X8SH")) : 64;   // [ink-tp-x8sh] shared-decode MXFP8 gate / up above this many entries (INK_X8SH=-1: the old k_gu8)
    int tcx_min = getenv("INK_TCX_MIN") ? atoi(getenv("INK_TCX_MIN")) : 0;   // [ink-tp-tcx] tensor-core experts from this many rows (0: off; not bitwise)
    int tcx_parts = getenv("INK_TCX_PARTS") ? atoi(getenv("INK_TCX_PARTS")) : 15;   // bits: 1 NVFP4 gate/up, 2 NVFP4 down, 4 MXFP8 gate/up, 8 MXFP8 down (down needs its gate/up)
    int tcx_dv = getenv("INK_TCX_DV") ? atoi(getenv("INK_TCX_DV")) : 0;   // NVFP4 down form
    int tcx_v = getenv("INK_TCX_V") ? atoi(getenv("INK_TCX_V")) : 2;   // NVFP4 gate/up stage form (2: NS3 SUB2, 3 blocks / SM: best of 0-5 at 16 / 32 rows)
    __half *TXH = nullptr, *TXL = nullptr, *TAH = nullptr, *TAL = nullptr;
    int* TPX = nullptr;
    OrdBuf* ORD8 = nullptr;
    bool tcx_chk = getenv("INK_TCX_CHK") != nullptr;
    double tcx_cs[2][4] = {};
    int gu4p_min = getenv("INK_GU4P") ? atoi(getenv("INK_GU4P")) : 3;   // [ink-gu4-pair] from this many verify rows (vbench 2K with the single-entry path: k2 +0.05, k3 -0.15, k4 -0.22 ms)
    long long cmp3_n = 0, cmp3_bad = 0, cmptb3_n = 0, cmptb3_bad = 0;
    double us_n[2][MROW + 1] = {}, us_u[2][MROW + 1] = {}, us_p[2][MROW + 1] = {};   // + pair jobs (k_gu4o blocks)
    double cmp_err[3] = {0, 0, 0}, cmp_ref = 0;
    std::vector<double> cmp_g[4], cmp_gm[4];   // [v + 2 local]: global / local layers, per call: rel. L2 error, max |d| / max |ref| of TC FP16-P (short form) and k_attn_tb
    int kps = 128;          // keys per split target (A/B: 128 vs 32 -2.4 % at 512 / -2.6 % at 4K; 256 +2.0 %)
    int cap_ns[2] = {0, 0};   // split counts the step graph was captured with   // A/B variant switch for same-process speed comparisons (bench --ab)
    // attention splits: decode (T = 1) a fixed count (graph-safe; the key range per split is computed on the device),
    // prefill bounded by the partial buffer (T * NS <= PSPLIT)
    static constexpr int PSPLIT = 16384;
    int attn_splits(int T, bool local) const {
        if (T == 1) {
            {   // depth buckets: ~kps keys per split (graph recaptured when a bucket changes); A/B vs fixed 32 / 128: -0.9 % at 512, = at 4K / 32K
                const int n = local ? std::min(pos + 1, WIN) : pos + 1;
                int ns = 1;
                const int kp = kps;
                while (ns < (local ? 32 : 128) && ns * kp < n) ns *= 2;
                return std::max(ns, 4);
            }
        }
        const int range = local ? std::min(pos + T, WIN) : pos + T;
        return std::max(1, std::min(std::min(PSPLIT / T, 64), (range + 255) / 256));
    }
