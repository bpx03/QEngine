// Inkling engine: speculative decoding state and policy tables. Lines 5043-5140 of src/inkling/ink.cu before the split.
// Holds: tbC, tbY, splits1.
// A piece of engine.cu, included there inside struct Engine::Impl (namespace ink) after step_views.inc; not a standalone header.
    // ---- speculative decoding ([ink-dspark-*])
    int vR = 0;                       // > 0 while a verify step of vR rows runs through body()
    float tau = 0.8f;   // confidence stop (re-tune 11-22, full answers: 0.8 > 0.7 > 0.6 > 0.5 on all 9): rows while the running product of the drafter's p >= tau; [ink-dr-drop] the trained drafter: TAU_QE 0.5
    int kmin = 2, lk_min = 0;   // rows at least; prompt lookup on a match of >= lk_min tokens (0 = off)
    // [ink-dpol] depth-aware fallback: measured costs (host ms, EMAs) of a plain step, verify per k, drafter block, and
    // the drafted steps' tokens / time; plain steps while spec decoding is slower than plain (re-probed), k capped
    // where the expected tokens per ms of the policy's k lose to plain (output unchanged: plain == verify)
    bool pol = !getenv("INK_POL") || atoi(getenv("INK_POL"));
    int pol_min = getenv("INK_POLMIN") ? atoi(getenv("INK_POLMIN")) : 0;   // [ink-tp-polmin] active from this depth (11-24: 0 = every depth, any N; TP2 chat 256 capital 152.6 -> 180.1, tcp / code -2.5 %, full answers level, one card level; INK_POLMIN=32768 the old rule). Old note (short depth: spec > plain on all 9 answers; the switch only lost there to noise)
    double e_tp = 0, e_tv[VR + 1] = {}, e_rn = 0, e_rt = 0;
    int plain_left = 0, since_tp = 0, n_ds = 0, plain_run = 32;
    long long st_pl = 0, st_kcap = 0;
    // samples capped at 2x the mean: a graph (re)capture at a depth bucket costs ms and must not flip the policy
    // the first sample is dropped (e = -1: it usually carries a graph capture), later ones capped at 2x the mean
    // (times only: token counts are never capped, cap = false)
    static void ema(double& e, double x, double a, bool cap = true) {
        if (e == 0) e = -1;
        else if (e < 0) e = x;
        else e = (1 - a) * e + a * (cap ? std::min(x, 2 * e) : x);
    }
    static constexpr double POL_M = 0.90;   // act only on a clear loss (0.97: short-depth py -2.3 % from noise-driven switches)
    float tau1 = 0.6f;   // [ink-tau1] one row when the first draft's p < tau1 (full answers 11-23: 0.6 >= 0.4 > off; INK_TAU1=0 off)
    int wrow_max = 3;                 // verify GEMVs: warp per row up to this many rows, else the row-loop kernels (A/B at 512: W better k <= 3, row loop k >= 4)
    CommitEnt* commit_ents = nullptr;
    int *ACC = nullptr, *VTOK = nullptr, *IOTA = nullptr;
    float* hiR = nullptr;
    unsigned* hcR = nullptr;
    // [ink-attn-tb] chunk keys for the row at position p: ~splits1 chunks, power of 2 >= 16
    // [ink-attn-tb-r4] the shared-row form only where attention is bytes-bound: global layers at n = p + 1 >= tb_min
    // (a rule of the position, so a verify row and the plain step at the same position use the same form)
    // [ink-b-attn-tb] default: the shared-row form (k_attn_tb3) at every position, local and global (one form for plain,
    // verify and batch rows; 8 x 4 rows at ~3K: attention 10.88 -> 6.13 ms per step, plain +1.1 %); INK_TBMIN=24576
    // INK_TBLMIN=0 = the round-5 rule
    int tb_min = getenv("INK_TBMIN") ? atoi(getenv("INK_TBMIN")) : 1;   // vbench 16K: plain +0.07 ms, k2 +0.18, k4 -1.15, k8 -2.9; 32K: plain level, k4 -3.2, k8 -6.7
    int tbt = getenv("INK_TBT") ? atoi(getenv("INK_TBT")) : 5;          // [ink-b-attn-tb] k_attn_tb3 rows per tile (<= 5)
    int tb_minb = getenv("INK_TBMINB") ? atoi(getenv("INK_TBMINB")) : 256;   // grids below this many blocks (at 5-row tiles): smaller tiles
    int tb_s1 = getenv("INK_TBS1") ? atoi(getenv("INK_TBS1")) : 0;   // [ink-tp-tb1] latency-bound grids: 1-row tiles up to this many rows (0: TP 6, one card 3; review7 M2: one card 4 / 6 rows at depth 1,000 +0.21 ms with 6)
    int tb_n1 = getenv("INK_TBN1") ? atoi(getenv("INK_TBN1")) : 640;   // [ink-tp-tb1] ... or at any rows while a row has <= this many keys
    int tb_nkv = getenv("INK_TBNKV") ? atoi(getenv("INK_TBNKV")) : 1;   // [ink-tp-tb1] 0: the latency test counts NKV (old)
    int tbl_min = getenv("INK_TBLMIN") ? atoi(getenv("INK_TBLMIN")) : 1;   // local layers: shared-row form from this n (0: never)
    // (packed K / V rows, kv_form.h: k_attn_tb3_f is their only decode form)
    bool tbOn(int p, bool local) const { return (!local && kf.packed()) || (ab != 80 && (ab == 124 || ab == 128 || (local ? tbl_min > 0 && p + 1 >= tbl_min : p + 1 >= tb_min))); }   // A/B 124: tb at every position
    int tbK(int p, bool local) const { return tbOn(p, local) ? tbC(p, local) : 0; }   // graph keys
    int tbC(int p, bool local) const {
        const int n = local ? std::min(p + 1, WIN) : p + 1, ns = splits1(p, local);
        const int kp = (n + ns - 1) / ns;   // the relative split length; chunk = its power-of-2 floor (<= 2 ns + 1 chunks)
        int c = 16;
        while (2 * c <= kp) c *= 2;
        if (ab == 127 || ab == 124 + 4) c *= 2;   // A/B 127 / 128 (with tb everywhere): chunks of 2x the keys
        return c;
    }
    // [ink-b-attn-tb] chunk rows of a tb launch: <= 2 ns + 1 chunks per row; while ns is below its cap a row has
    // n <= ns x kps keys, so ceil(ns x kps / C) + 1 chunks (+1: an unaligned local window); the extra blocks exit
    int tbY(int nsx, int cmin, bool local) const {
        const int y0 = 2 * nsx + 3;
        if (ab == 126 || cmin <= 0 || nsx >= (local ? 32 : 128)) return y0;   // A/B 126: the old bound
        const int n = local ? std::min(nsx * kps, WIN) : nsx * kps;
        return std::min(y0, (n + cmin - 1) / cmin + 2);
    }
    int splits1(int p, bool local) const {   // attn_splits(1, local) at position p
        const int n = local ? std::min(p + 1, WIN) : p + 1;
        int ns = 1;
        while (ns < (local ? 32 : 128) && ns * kps < n) ns *= 2;
        return std::max(ns, 4);
    }
    bool dr_on = false;
    // [ink-dr-nsg] drafter global-layer attention splits by depth (vbench --fake: 128 vs 32 at 100K 2.87 vs 3.01 ms,
    // at 512 1.57 vs 1.52): 32 below 64K, 128 from 64K (the drafter graph is recaptured on a change)
    int dns_cap = 0;
    int dns_g(int p) const { return p + DB >= 65536 ? DNS_GX : DNS_G; }
    File df;
    DLayer DL[3];
    bf16 *d_mnorm = nullptr, *d_mask = nullptr, *d_norm = nullptr, *d_Pse = nullptr, *d_Ph = nullptr, *d_Pf = nullptr, *d_Pb = nullptr,
         *d_W1 = nullptr;
    __half* d_UO = nullptr;
    int8_t* d_UO8 = nullptr;
    float* d_us = nullptr;
    bool dr_exact = false;
    float* d_uOb = nullptr;
    float d_fw[16];
    uint8_t *DK[3] = {}, *DV[3] = {};   // [ink-dr-fp8] E4M3 [NKV][cap][HD]
    float *DKS[3] = {}, *DVS[3] = {};   // scales [NKV][cap]
    int dcap[3] = {0, 0, 0};
    size_t dkstr[3] = {0, 0, 0}, dsstr[3] = {0, 0, 0};   // [ink-b-draft] per sequence slot: K / V bytes, scales
    int NDS = 1;                                          // sequences per drafter block (row steps)
    bf16 *FMS = nullptr, *FMB = nullptr;                  // f_3 per slot; gathered rows of a block
    int *dsl = nullptr, *hbd = nullptr;                   // [segment] slots (device); pinned [anchor pos | slot | token]
    float *TAP[3] = {}, *DKVb = nullptr, *Dh = nullptr, *DQKVb = nullptr, *DQ = nullptr, *DPM = nullptr, *DPL = nullptr, *DPA = nullptr,
          *DGU = nullptr, *BASE = nullptr, *Zp = nullptr, *Fz = nullptr, *MS = nullptr, *MRO = nullptr, *PMX = nullptr, *PSX = nullptr,
          *DPROB = nullptr;
    bf16 *DF[4] = {}, *DX = nullptr, *DAO = nullptr, *DA = nullptr, *HIN = nullptr, *FM = nullptr, *demb_d = nullptr, *demb_h = nullptr;
    int *PIX = nullptr, *DTOK = nullptr, *dan = nullptr, *han = nullptr;
    unsigned* MCNT = nullptr;
    int nbl = 0;
    int* MKCAND = nullptr;   // [ink-dr-topc] candidates [7][MKC_NC], tail (max, sum) [7][MKC_NCH]
    float *MKTM = nullptr, *MKTS = nullptr, *MKPAX = nullptr;
    std::vector<float> dump;   // per-application outputs (dump mode)
    std::vector<int> route;    // per-application top-8 ids (dump mode)
    bool dumping = false;
