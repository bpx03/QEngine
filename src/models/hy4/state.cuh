// ---------------------------------------------------------------- structures

struct HashTabs {
    std::vector<int32_t> tmap;
    int64_t pad = 0;
    int64_t primes[EG_NL][EG_NS][EG_ROWS] = {};
    int64_t offs[EG_NL][EG_NS * EG_ROWS] = {};
    int64_t mult[EG_NL][EG_NGRAM] = {};
};

// Shared host-side Engram tables & pinned staging (1 per Engram layer, shared by all N GPUs)
struct EgShared {
    const void* tab = nullptr;     // mmap'd checkpoint table (I8 or BF16) [rows][EG_HD]
    size_t tab_bytes = 0;
    int64_t rows = 0;
    bool is_i8 = false;
    const bf16* tscale = nullptr;  // optional per-row BF16 scales [rows]
    size_t tscale_bytes = 0;
    bool use_scale = false;
    void* h_ram = nullptr;         // non-null when --engram-ram 1 copied table into RAM
    bf16* h_sram = nullptr;        // non-null when --engram-ram 1 copied scales into RAM
    void* h_stage = nullptr;       // pinned [EG_SUB][COLS][EG_HD] (1 or 2 B/elem)
    bf16* h_sstage = nullptr;      // pinned [EG_SUB][COLS] BF16 scales
    uint8_t* h_live = nullptr;     // pinned [EG_SUB] non-masked flags
};

// Synchronized host-side dynamic LFU + static prior expert residency state for one MoE layer
struct DynLayer {
    int n_static = 0;               // [0 .. n_static-1]: static prior-pinned slots (never evicted, 0 host RAM)
    int base_slots = 0;             // [0 .. base_slots-1]: permanent slots surviving prefill (static + base_dyn)
    int borrow_slots = 0;           // [base_slots .. nslots-1]: tail slots borrowed during decode, reclaimed by pfs_ring
    int nslots = 0;                 // base_slots + borrow_slots
    int ncold = NE;                 // number of non-static experts stored in compact W.h_arena[0..ncold-1]
    std::vector<int> slot_ids;      // [nslots]: global slot index in c.dpool
    std::vector<int> h_dslot;       // [NE]: global c.dpool slot index, or -1 (cold)
    std::vector<int> h_cold_idx;    // [NE]: compact index in W.h_arena[0..ncold-1], or -1 (static-only in VRAM)
    std::vector<int> cold_e;        // [ncold]: ascending expert id for each entry of W.h_arena
    std::vector<int> dyn_e;         // [nslots]: resident expert id, or -1 (free)
    std::vector<int> pend_e;        // [nslots]: in-flight H2D admission expert id, or -1
    std::vector<float> score;       // [NE]: decayed LFU usage score
    std::vector<float> score_fast;  // [NE]: DualEMA fast score (decay 0.85)
    std::vector<float> score_slow;  // [NE]: DualEMA slow score (decay 0.96)
    std::vector<int> score_t;       // [NE]: last dyn_clock when score[e] was updated
    std::vector<int> miss_t;        // [NE]: last dyn_clock of a cold miss (for dyn_window)
    struct AdmitOp {
        int j = -1;                 // local slot index in [n_static .. nslots-1]
        int gslot = -1;             // global c.dpool slot index == slot_ids[j]
        int e = -1;
        int victim = -1;
    };
    std::vector<AdmitOp> pend_ops;  // in-flight admission batch on every rank's c.cp
};

// Dual-format linear weight (auto-supports BOTH v1 BF16 and v2 group-128 W8A16 checkpoints)
struct LinW {
    const bf16* bf = nullptr;  // non-null when BF16 (v1)
    uint4* q = nullptr;        // non-null when repacked Q8 (v2)
    bf16* s = nullptr;         // repacked BF16 group-128 scales
    int n = 0, k = 0;
    bool is_w8() const { return q != nullptr; }
    bool valid() const { return bf != nullptr || q != nullptr; }
};

static void free_linw(LinW& w) {
    if (w.bf) { cudaFree((void*)w.bf); w.bf = nullptr; }
    if (w.q)  { cudaFree(w.q);         w.q = nullptr; }
    if (w.s)  { cudaFree(w.s);         w.s = nullptr; }
    w.n = w.k = 0;
}

static LinW repack_i32_to_linw(const int32_t* h_pk, const bf16* h_sc, int N, int K, cudaStream_t s) {
    DCHECK(N % 16 == 0 && K % 128 == 0, "repack_i32_to_linw: bad shape [%d,%d]", N, K);
    const size_t qb = (size_t)N * (size_t)K;
    const size_t sb = (size_t)N * (size_t)(K / 128) * 2;
    int32_t* d_pk = nullptr;
    bf16* d_sc = nullptr;
    DCK(cudaMalloc(&d_pk, qb));
    DCK(cudaMalloc(&d_sc, sb));
    DCK(cudaMemcpyAsync(d_pk, h_pk, qb, cudaMemcpyHostToDevice, s));
    DCK(cudaMemcpyAsync(d_sc, h_sc, sb, cudaMemcpyHostToDevice, s));
    LinW out{};
    out.n = N;
    out.k = K;
    out.q = (uint4*)dmalloc(qb);
    out.s = (bf16*)dmalloc(sb);
    xq8_repack(d_pk, d_sc, N, K, out.q, out.s, s);
    DCK(cudaStreamSynchronize(s));
    DCK(cudaFree(d_pk));
    DCK(cudaFree(d_sc));
    return out;
}

static LinW quant_bf16_to_linw(const bf16* d_w, int N, int K, cudaStream_t s) {
    DCHECK(N % 16 == 0 && K % 128 == 0, "quant_bf16_to_linw: bad shape [%d,%d]", N, K);
    const size_t qb = (size_t)N * (size_t)K;
    const size_t sb = (size_t)N * (size_t)(K / 128) * 2;
    int32_t* d_pk = nullptr;
    bf16* d_sc = nullptr;
    DCK(cudaMalloc(&d_pk, qb));
    DCK(cudaMalloc(&d_sc, sb));
    const size_t ngrp = (size_t)N * (size_t)(K / 128);
    k_quant_bf16_g128_i32<<<cdiv(ngrp * 32, 256), 256, 0, s>>>(d_w, N, K, d_pk, d_sc);
    LinW out{};
    out.n = N;
    out.k = K;
    out.q = (uint4*)dmalloc(qb);
    out.s = (bf16*)dmalloc(sb);
    xq8_repack(d_pk, d_sc, N, K, out.q, out.s, s);
    DCK(cudaStreamSynchronize(s));
    DCK(cudaFree(d_pk));
    DCK(cudaFree(d_sc));
    return out;
}

static LinW up_linw_rows(SafeTensors& st, const std::string& base, int full_n, int full_k, cudaStream_t s,
                         int r0 = 0, int nr = -1) {
    const int rows = (nr < 0) ? (full_n - r0) : nr;
    const std::string pk_name = base + ".weight_packed";
    if (st.has(pk_name)) {
        const TensorInfo& pk = st.get(pk_name);
        const TensorInfo& sc = st.get(base + ".weight_scale");
        DCHECK(pk.dtype == "I32" && pk.shape.size() == 2 && pk.shape[0] == full_n && pk.shape[1] == full_k / 4,
               "%s: bad packed shape/dtype", pk_name.c_str());
        DCHECK(sc.dtype == "BF16" && sc.shape.size() == 2 && sc.shape[0] == full_n && sc.shape[1] == full_k / 128,
               "%s: bad scale shape/dtype", (base + ".weight_scale").c_str());
        const int32_t* h_pk = (const int32_t*)pk.data + (size_t)r0 * (size_t)(full_k / 4);
        const bf16* h_sc = (const bf16*)sc.data + (size_t)r0 * (size_t)(full_k / 128);
        return repack_i32_to_linw(h_pk, h_sc, rows, full_k, s);
    }
    const TensorInfo& t = st.get(base + ".weight");
    DCHECK(t.shape.size() == 2 && t.shape[0] == full_n && t.shape[1] == full_k,
           "%s.weight: bad shape (expected [%d,%d])", base.c_str(), full_n, full_k);
    LinW out{};
    out.bf = up_bf16_rows(t, r0, rows);
    out.n = rows;
    out.k = full_k;
    return out;
}

static LinW up_linw_cols(SafeTensors& st, const std::string& base, int full_n, int full_k,
                         int c0, int nc, cudaStream_t s) {
    const std::string pk_name = base + ".weight_packed";
    if (st.has(pk_name)) {
        const TensorInfo& pk = st.get(pk_name);
        const TensorInfo& sc = st.get(base + ".weight_scale");
        DCHECK(pk.dtype == "I32" && pk.shape.size() == 2 && pk.shape[0] == full_n && pk.shape[1] == full_k / 4,
               "%s: bad packed shape/dtype", pk_name.c_str());
        DCHECK(sc.dtype == "BF16" && sc.shape.size() == 2 && sc.shape[0] == full_n && sc.shape[1] == full_k / 128,
               "%s: bad scale shape/dtype", (base + ".weight_scale").c_str());
        DCHECK(c0 >= 0 && nc > 0 && c0 + nc <= full_k && c0 % 128 == 0 && nc % 128 == 0,
               "%s: bad col slice [%d,%d) of %d", pk_name.c_str(), c0, c0 + nc, full_k);
        if (c0 == 0 && nc == full_k) {
            return repack_i32_to_linw((const int32_t*)pk.data, (const bf16*)sc.data, full_n, full_k, s);
        }
        const int pk_w = full_k / 4, pk_c0 = c0 / 4, pk_nc = nc / 4;
        const int sc_w = full_k / 128, sc_c0 = c0 / 128, sc_nc = nc / 128;
        std::vector<int32_t> tmp_pk((size_t)full_n * pk_nc);
        std::vector<bf16> tmp_sc((size_t)full_n * sc_nc);
        const int32_t* spk = (const int32_t*)pk.data;
        const bf16* ssc = (const bf16*)sc.data;
        for (int r = 0; r < full_n; r++) {
            memcpy(&tmp_pk[(size_t)r * pk_nc], spk + (size_t)r * pk_w + pk_c0, (size_t)pk_nc * 4);
            memcpy(&tmp_sc[(size_t)r * sc_nc], ssc + (size_t)r * sc_w + sc_c0, (size_t)sc_nc * 2);
        }
        return repack_i32_to_linw(tmp_pk.data(), tmp_sc.data(), full_n, nc, s);
    }
    const TensorInfo& t = st.get(base + ".weight");
    DCHECK(t.shape.size() == 2 && t.shape[0] == full_n && t.shape[1] == full_k,
           "%s.weight: bad shape (expected [%d,%d])", base.c_str(), full_n, full_k);
    LinW out{};
    out.bf = up_bf16_cols(t, c0, nc);
    out.n = full_n;
    out.k = nc;
    return out;
}

// Per-rank, per-layer GPU weights & state
struct RankLayer {
    int lid = 0;
    int anh = 0;  // local attention heads on this rank

    // Attention
    LinW a_wq_a{};                   // [QLR][D] (replicated)
    LinW a_wq_abs{};                 // [anh * KVW][QLR] (sharded, kv_b K absorbed)
    LinW a_wkv_a{};                  // [KVW][D] (replicated)
    const bf16* a_wv = nullptr;      // [anh][VD][HD] (sharded, kv_b V lifted)
    LinW a_wgate{};                  // [anh * VD][D] (sharded)
    LinW a_wo{};                     // [D][anh * VD] (column-sharded)
    float* a_qnorm = nullptr;        // [QLR]
    float* a_kvnorm = nullptr;       // [HD]
    float* a_onorm = nullptr;        // [D]
    float* a_sink = nullptr;         // [anh] (sharded)

    // Norms & HyperCloud (replicated)
    float* attn_norm = nullptr;
    float* ffn_norm = nullptr;
    float* hc_fn[2] = {};
    float* hc_scale[2] = {};
    float* hc_base[2] = {};

    // DSA compressed indexer (non-null ONLY on rank == plan.idx_owner[lid])
    const bf16* x_wq = nullptr;      // [IH * IDIM][QLR]
    const bf16* x_wk_tok = nullptr;  // [IDIM][D]
    const bf16* x_wproj = nullptr;   // [IH][D]
    float* x_knorm_tok = nullptr;    // [IDIM]
    float* x_knorm = nullptr;        // [IDIM]
    float* x_kv = nullptr;           // [IDIM][IDIM]
    float* x_kgate = nullptr;        // [IDIM][IDIM]
    float* x_ape = nullptr;          // [ICR][IDIM]
    bf16* x_ik = nullptr;            // [maxctx / ICR][IDIM] (backed by x_ik_vmm when VMM is active)
    Hy4VRange x_ik_vmm{};            // [hy4-vmm] lazy CUDA VMM range for x_ik (fixed VA, grows in 2 MiB steps)
    bf16* x_tail = nullptr;          // [XTAIL_RING][IDIM]
    bf16* x_tail_snap = nullptr;     // [XTAIL_RING][IDIM] prompt-end snapshot of x_tail
    int* x_ver_sel = nullptr;        // [MAXR][ITOPK] on DFly2 target layers (every rank)

    // Dense layer 0 MLP (sharded)
    LinW m_d_gate{};                 // [d_inter][D]
    LinW m_d_up{};                   // [d_inter][D]
    LinW m_d_down{};                 // [D][d_inter]
    float* m_d_norm = nullptr;       // [D]

    // MoE layers 1..41
    const bf16* m_gate = nullptr;    // [NE][D] (replicated)
    float* m_gate_b = nullptr;       // [NE] (replicated)
    LinW m_sh_gate{};                // [sh_inter][D] (sharded)
    LinW m_sh_up{};                  // [sh_inter][D] (sharded)
    LinW m_sh_down{};                // [D][sh_inter] (column-sharded)
    LinW m_xl_down{};                // [ELAT][D] (replicated)
    LinW m_xl_up{};                  // [D][ELAT] (replicated)
    float* m_cnorm = nullptr;        // [D] (replicated)

    // Routed Q8 expert slice residency on this rank (layers 1..41)
    char* h_arena = nullptr;   // pinned host [ncold][sl_bytes] (null when all_vram or ncold == 0)
    char* d_arena = nullptr;   // mapped device pointer into h_arena
    int* d_dslot = nullptr;    // device [NE]: global c.dpool slot index, or -1 (cold)
    int* d_cold_idx = nullptr; // device [NE]: compact index in h_arena (null when identity / n_static == 0)

    // Engram GPU weights & staging (replicated on layers 1, 11, 21, 31)
    float* e_hnorm = nullptr;
    float* e_qk = nullptr;
    float* e_gamma = nullptr;
    LinW e_kv{};                     // [(HC + 1) * D][EG_DIM]
    float* e_kvb = nullptr;
    float* e_sc = nullptr;
    void* e_dstage = nullptr;
    bf16* e_dsstage = nullptr;
    uint8_t* e_dlive = nullptr;

    // KV cache
    bf16* kvw = nullptr;         // SWA: [ARING][KVW] VRAM; DSA (kv_ram=0): [maxctx][KVW] VRAM (VMM-backed when kv_vmm_on)
    Hy4VRange kvw_vmm{};         // [hy4-vmm] lazy CUDA VMM range for VRAM-resident DSA KV (fixed VA, grows in 2 MiB steps)
    bf16* d_kvw_host = nullptr;  // DSA (kv_ram=1): mapped device pointer to shared E->h_kvw[lid]
    int kmask = -1;              // ARING - 1 on SWA, -1 on DSA
};

struct Q8DecScratch {
    float* lat32 = nullptr;   // [MAXR][ELAT]
    bf16* xl = nullptr;       // [MAXR][ELAT]
    bf16* act = nullptr;      // [MAXR * TOPK][e_inter]
    float* ychoice = nullptr; // [MAXR * TOPK][ELAT]
    float* aol = nullptr;     // [MAXR][ELAT]
    float* up = nullptr;      // [MAXR][D]
    float* d_shg = nullptr;   // [MAXR][3 * sh_inter]
    float* d_shy = nullptr;   // [MAXR][D]
    float* logits = nullptr;  // [MAXR][NE]
    int* rids = nullptr;      // [MAXR * TOPK]
    float* rw = nullptr;      // [MAXR * TOPK]
    int* d_nuniq = nullptr;   // [1]
    int* d_uexp = nullptr;    // [MAXR * TOPK]
    int* d_ucnt = nullptr;    // [MAXR * TOPK]
    int* d_uchoice = nullptr; // [MAXR * TOPK * MAXR]
    uint8_t* d_ucpu = nullptr; // [MAXR * TOPK]: 1 if unique expert handled by CPU lane
    float* d_cpu_aol = nullptr; // Rank 0 only: [MAXR * ELAT] uploaded CPU cold-expert sum
};

struct RankDFlyLayer {
    int anh = 0;  // == c.rp.dsa_nh
    LinW a_wq_a{};                   // [QLR][D]
    LinW a_wq_abs{};                 // [anh * KVW][QLR]
    LinW a_wkv_a{};                  // [KVW][D]
    const bf16* a_wv = nullptr;      // [anh * VD][HD]
    LinW a_wgate{};                  // [anh * VD][D]
    LinW a_wo{};                     // [D][anh * VD]
    float* a_qnorm = nullptr;        // [QLR]
    float* a_kvnorm = nullptr;       // [HD]
    float* a_onorm = nullptr;        // [D]
    float* a_sink = nullptr;         // [anh]
    float* attn_norm = nullptr;      // [D]
    float* ffn_norm = nullptr;       // [D]
    LinW m_d_gate{};                 // [dfly_inter][D]
    LinW m_d_up{};                   // [dfly_inter][D]
    LinW m_d_down{};                 // [D][dfly_inter]
};

struct RankDFly {
    RankDFlyLayer L[DFLY_NL];
    const bf16* f_eh = nullptr;      // [D][2 * D]
    float* f_enorm = nullptr;        // [D]
    float* f_hnorm = nullptr;        // [D]
    float* f_gate = nullptr;         // [D]
    float* final_norm = nullptr;     // [D]
    LinW hc_gate{};                  // [dfly_hc_inter][2 * D] (sharded)
    LinW hc_up{};                    // [dfly_hc_inter][2 * D] (sharded)
    LinW hc_down{};                  // [D][dfly_hc_inter] (column-sharded)
    float* hc_hnorm = nullptr;       // [D]
    float* hc_enorm = nullptr;       // [D]
    float* conf_w = nullptr;         // [D] (Rank 0)
    float* conf_b = nullptr;         // [1] (Rank 0)
    // Working scratch (~1.5 MB/rank)
    float* h = nullptr;              // [DFLY_QW][D]
    float* x = nullptr;              // [DFLY_QW][D]
    float* ao = nullptr;             // [DFLY_QW][D]
    float* qr = nullptr;             // [DFLY_QW][QLR]
    float* mlp_gu = nullptr;         // [DFLY_QW][2 * dfly_inter]
    float* mlp_act = nullptr;        // [DFLY_QW][dfly_inter]
    float* comb = nullptr;           // [2 * D]
    float* target_h = nullptr;       // [D]
    float* corr = nullptr;           // [D]
    float* hc_gu = nullptr;          // [2 * dfly_hc_inter]
    float* hc_act = nullptr;         // [dfly_hc_inter]
    bf16* d_emb = nullptr;           // [DFLY_QW][D]
    int* d_sel = nullptr;            // [DFLY_QW][DFLY_LDSL]
    float* d_conf = nullptr;         // [8] (Rank 0)
    float* h_conf = nullptr;         // pinned [8] (Rank 0)
};

struct RankState {
    int rank = 0;
    int dev = 0;
    Hy4RankPlan rp{};

    cudaStream_t st = nullptr;   // main compute stream
    cudaStream_t st2 = nullptr;  // side stream (shared expert overlap)
    cudaStream_t cp = nullptr;   // async H2D copy stream (prefill stage + decode LFU admissions)
    cublasHandle_t blas = nullptr;
    void* blas_ws = nullptr;     // fixed 32 MiB cuBLAS workspace (prevents runtime cudaMalloc OOM)
    size_t blas_ws_bytes = 0;
    cudaEvent_t ev_s0 = nullptr, ev_s1 = nullptr;
    cudaEvent_t ev_xl_ready = nullptr;  // [hy4-w4b] Rank 0: signals D2H rids/rw/xl ready for CPU lane
    cudaEvent_t ev_eg[EG_NL] = {};
    cudaEvent_t st_rdy[NST] = {};
    cudaEvent_t st_free[NST] = {};
    cudaEvent_t pfs_rdy[2] = {};   // [hy4-v2] double-buffered whole-layer prefill staging ready events
    cudaEvent_t pfs_free[2] = {};  // [hy4-v2] double-buffered whole-layer prefill staging free events
    cudaEvent_t ev_adm[NL] = {};   // per-layer decode LFU admission completion event
    cudaEvent_t ev_adm_cut = nullptr;  // orders c.cp victim-slot overwrite strictly after c.st victim eviction

    // Core activations & workspaces (carved out of dec_ws_slab during decode, or pf_ws_perm / dpool tail during prefill)
    char* dec_ws_slab = nullptr;
    size_t dec_ws_bytes = 0;
    char* pf_ws_perm = nullptr;      // non-null only when prefill workspace is permanent (all_vram / HY4_BORROW=0 / --dyn 0)
    size_t pf_ws_bytes = 0;
    int owned_dsa_n = 0;             // count of DSA layers where plan.idx_owner[l] == rank
    float* h = nullptr;      // [rows][HC][D]
    float* x = nullptr;      // [C][D]
    float* ao = nullptr;     // [C][D]
    float* qr = nullptr;     // [C][QLR]
    float* mix = nullptr;    // [C][NMIX]
    float* ss = nullptr;     // [C]
    float* apre = nullptr;   // [C][HC]
    float* apost = nullptr;  // [C][HC]
    float* acomb = nullptr;  // [C][HC * HC]
    float* fpre = nullptr;   // [C][HC]
    float* fpost = nullptr;  // [C][HC]
    float* fcomb = nullptr;  // [C][HC * HC]
    float* hpre = nullptr;   // [C][HC]
    float* pre = nullptr;    // [C][HC]
    float* ones = nullptr;   // [C] all 1.0f
    float* head_x = nullptr; // [MAXR][D]

    char* phase = nullptr;   // shared phase scratch (attention / dense / MoE / Engram / indexer)
    size_t phase_bytes = 0;
    bf16* deq = nullptr;     // BF16 activation / FP32 widen scratch for lin32
    size_t deq_elems = 0;
    bf16* w8_x1 = nullptr;   // [hy4-v2] dedicated W8 decode BF16 scratch for c.st (CUDA-Graph safe)
    bf16* w8_x2 = nullptr;   // [hy4-v2] dedicated W8 decode BF16 scratch for c.st2 (stream-race free)
    size_t w8_x_elems = 0;
    bf16* xb = nullptr;      // [C][ELAT] gathered latent activations for prefill MoE
    int* sel = nullptr;      // [C][ITOPK] DSA selected key rows
    bf16* ik_buf = nullptr;  // [maxctx / ICR][IDIM] single reusable VRAM staging for query-sharded DSA indexer
    bf16* kvs = nullptr;     // [WIN + C][KVW] shared SWA prefill scratch
    float* part = nullptr;   // [MAXR][anh_max][32][HD + 2] decode split-K attention partials
    int* rows = nullptr;     // [C * TOPK]
    float* rwt = nullptr;    // [C * TOPK]
    bf16* d_emb = nullptr;   // [C][D] device embedding landing buffer
    int* d_rope3 = nullptr;  // [C][3] device 3D M-RoPE positions for multimodal prefill
    const int* d_rope3_cur = nullptr;  // non-null during chunks using 3D M-RoPE

    // Hybrid VRAM staging for host-RAM DSA KV (allocated only when kv_in_ram)
    bf16* kv_stage = nullptr;    // [KV_STAGE_ROWS][KVW]
    bf16* kv_cur = nullptr;      // [C][KVW]
    int* kv_ht_k = nullptr;      // [KV_HT_SIZE]
    int* kv_ht_v = nullptr;      // [KV_HT_SIZE]
    int* kv_uniq = nullptr;      // [KV_STAGE_ROWS]
    int* kv_sel = nullptr;       // [max(KV_STAGE_MS, MAXR) * DFLY_LDSL]
    int* kv_stat = nullptr;      // [2]
    int* h_kv_stat = nullptr;    // pinned [2]

    // Prefill expert DMA staging ring (legacy fallback: 3 x sl_bytes) + grouped prefill job tables
    uint8_t* stage[NST] = {};
    PfMoeJob* d_pf_jobs = nullptr;   // device [pf_jobs_cap]
    PfMoeJob* h_pf_jobs = nullptr;   // pinned host [(NL - 1) * pf_jobs_cap] (one slice per MoE layer)
    int pf_jobs_cap = 0;
    int pfs_map[2][NE] = {};         // [buf][e] -> slot in pfs_ring[buf], or -1
    int pfs_used[2] = {0, 0};        // slots populated in pfs_ring[buf] ([pfs_used..pfs_cap) free for big KV stage)
    // Unified Q8 VRAM pool: [0..static_slots_total) static + [static..base_slots_total) permanent base_dyn
    //                       + [base..pfs_end) pfs_ring[2] + [pf_ws_slot0..pf_ws_slot1) borrowed prefill ws
    //                       + [pf_ws_slot1..max_pool_slots) VMM x_ik/kvw loan
    uint8_t* dpool = nullptr;
    size_t dpool_bytes = 0;
    size_t dpool_fixed_bytes = 0;      // VMM lower prefix covering [0 .. min_pool_slots_1m)
    size_t dpool_lend_floor_bytes = 0; // VMM hard floor covering [0 .. static_slots_total) (never unmaps static slots)
    size_t vram_lent_bytes = 0;        // bytes currently unmapped from dpool_vmm for external borrowers (CUDA vision)
    Hy4VRange dpool_vmm{};             // active when E->dpool_vmm_on == true (fixed VA, shrinkable 2 MiB tail)

    // Decode Q8 scratch
    Q8DecScratch q8{};

    // On-the-fly RoPE inverse frequencies: [0] SWA (theta=1e4), [1] DSA (theta=1e7) -- 256 bytes total
    float* rope_inv[2] = {};

    // Output head (vocab-parallel shard [v0 .. v1)) + replicated final norms & hc_head
    const bf16* head = nullptr;  // [vr][D]
    float* fnorm = nullptr;      // [D]
    float* hc_head_fn = nullptr;
    float* hc_head_base = nullptr;
    float* hc_head_scale = nullptr;
    float* d_logits = nullptr;      // [MAXR][vr]
    VocabPart* d_vpart = nullptr;   // [MAXR]
    VocabPart* h_vpart = nullptr;   // pinned [MAXR]
    int* d_tgt = nullptr;           // [MAXR]
    float* d_spairs = nullptr;        // [MAXR][SAMP_TOPK][2] local top-64 pairs
    float* h_spairs = nullptr;        // pinned [MAXR][SAMP_TOPK][2]
    float* h_spairs_merged = nullptr; // Rank 0 only: pinned [MAXR][SAMP_TOPK][2] merged buffer for ngpu > 8
    float* d_spairs_all = nullptr;    // Rank 0 only: [ngpu][MAXR][SAMP_TOPK][2]
    int* d_tok = nullptr;           // Rank 0 only: [MAXR]

    RankLayer L[NL];
    RankDFly dfly;

    // [B2] Lazily captured CUDA Graphs for position-independent decode & DFly2 subgraphs
    struct DecGraphSlot {
        cudaGraphExec_t exec = nullptr;
        int n_ar = 0;
        uint8_t state = 0;  // 0=cold(eager once), 1=capture next, 2=ready, 3=disabled
    };
    DecGraphSlot g_layer_pre[NL][MAXR];
    DecGraphSlot g_layer_post[NL][MAXR];
    DecGraphSlot g_layer_mid[NL][MAXR];  // [hy4-w4b] post-attn -> router + xl_down + D2H
    DecGraphSlot g_layer_hot[NL][MAXR];  // [hy4-w4b] shared expert || GPU MoE (hot + GPU-cold)
    DecGraphSlot g_layer_end[NL][MAXR];  // [hy4-w4b] merge CPU aol -> xl_up -> AllReduce -> hc_post
    DecGraphSlot g_dfly_pre[DFLY_NL];
    DecGraphSlot g_dfly_post[DFLY_NL];
    DecGraphSlot g_dfly_hc[DFLY_N];

    uint8_t* pfs_buf(int buf, int base_slots_total, int pfs_cap) const {
        return dpool + (size_t)(base_slots_total + buf * pfs_cap) * rp.sl_bytes;
    }
};

// Persistent CPU thread pool for parallel Engram row gathering (page faults)
struct EgGatherPool {
    std::mutex mu;
    std::condition_variable cv_go, cv_done;
    std::vector<std::thread> th;
    std::function<void(int, int)> fn;
    int nw = 0, active = 0, gen = 0, pending = 0;
    bool quit = false;

    void ensure(int n) {
        if (nw >= n) return;
        for (int w = nw; w < n; w++) {
            th.emplace_back([this, w] {
                int my_gen = 0;
                for (;;) {
                    std::function<void(int, int)> job;
                    int cur_nw = 0;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_go.wait(lk, [&] { return quit || (gen != my_gen && w < active); });
                        if (quit) return;
                        my_gen = gen;
                        job = fn;
                        cur_nw = active;
                    }
                    job(w, cur_nw);
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        if (--pending == 0) cv_done.notify_one();
                    }
                }
            });
        }
        nw = n;
    }

    void run(int n, std::function<void(int, int)> f) {
        if (n <= 1) { f(0, 1); return; }
        std::unique_lock<std::mutex> lk(mu);
        ensure(n);
        fn = std::move(f);
        active = n;
        pending = n;
        gen++;
        cv_go.notify_all();
        cv_done.wait(lk, [&] { return pending == 0; });
    }

    ~EgGatherPool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            quit = true;
        }
        cv_go.notify_all();
        for (auto& t : th)
            if (t.joinable()) t.join();
    }
};

// Background Engram prefetcher for decode (overlaps layers 1->11->21->31 NVMe faults with GPU compute)
struct EgAsyncPrefetch {
    std::mutex mu;
    std::condition_variable cv_go, cv_done;
    std::thread th;
    Engine* cur_E = nullptr;
    int cur_s = 0, cur_n = 0;
    uint64_t job_id = 0, cur_job = 0, done_job = 0;
    std::atomic<uint64_t> ready_l[EG_NL]{};
    bool active = false, quit = false;

    void start(Engine* E, int s, int n);
    bool matches(const Engine* E, int s, int n) const {
        return active && cur_E == E && cur_s == s && cur_n == n;
    }
    void wait_layer(int li) {
        if (ready_l[li].load(std::memory_order_acquire) >= cur_job) return;
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&] {
            return ready_l[li].load(std::memory_order_acquire) >= cur_job || done_job >= cur_job;
        });
    }
    void wait_all() {
        if (!active) return;
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&] { return done_job >= cur_job; });
        active = false;
        cur_E = nullptr;
    }
    void stop() {
        wait_all();
        {
            std::lock_guard<std::mutex> lk(mu);
            quit = true;
        }
        cv_go.notify_all();
        if (th.joinable()) th.join();
    }
    ~EgAsyncPrefetch() { stop(); }
};

class Engine {
public:
    Options o;
    SafeTensors stf;
    Hy4Plan plan{};
    TpPool pool;
    Hy4Comm comm;
    std::vector<RankState> R;

    // Embeddings (host mmap + pinned staging) & multimodal M-RoPE state
    const bf16* embed = nullptr;
    bf16* h_emb = nullptr;   // pinned [chunk][D]
    int* h_rope3 = nullptr;  // pinned [chunk][3]
    int rope_delta = 0;      // post-image text M-RoPE offset (persisted in Hy4SeqHdr)
    const bf16* mm_emb = nullptr;   // one-shot for next prefill(): [mm_count][D]
    int mm_count = 0;
    int mm_cursor = 0;
    const int* mm_rope3 = nullptr;  // one-shot for next prefill(): [mm_rope_n][3]
    int mm_rope_n = 0;
    int mm_rope_delta = 0;
    bool mm_active = false;

    // Shared host-RAM DSA KV (when kv_in_ram == true): ONE allocation across all N GPUs
    bool kv_in_ram = false;
    bf16* h_kvw[NL] = {};
    // Shared host-RAM DSA indexer key mirror (for multi-GPU query-sharded prefill indexer)
    bool idx_shard = false;
    bf16* h_x_ik[NL] = {};

    // Engram shared host state
    bool eg_on = false;
    HashTabs hash;
    EgShared eg[EG_NL];
    EgGatherPool eg_pool;
    EgAsyncPrefetch eg_async;

    // Synchronized Q8 VRAM pool state across all N GPUs
    int nslots_per_layer = 0;      // average slots/layer across 41 MoE layers (for summary display)
    int total_pool_slots = 0;      // max slots in c.dpool per GPU (equals max_pool_slots)
    int max_pool_slots = 0;        // full pool slot capacity when x_ik is at base size
    int active_pool_slots = 0;     // currently mapped slots in c.dpool (shrinks only when x_ik grows past base)
    int min_pool_slots_1m = 0;     // guaranteed mapped slots even at full maxctx (covers base + pfs + pf_ws)
    int static_slots_total = 0;    // [0..static_slots_total): static prior-pinned slots (never evicted or unmapped)
    int base_slots_total = 0;      // [0..base_slots_total): static + permanent base_dyn slots
    int pfs_end_slot = 0;          // [base_slots_total..pfs_end_slot): 2 * pfs_cap prefill staging ring
    int pf_ws_slot0 = 0;           // [pf_ws_slot0..pf_ws_slot1): borrowable prefill workspace slab
    int pf_ws_slot1 = 0;
    int pf_ws_slots = 0;
    int pfs_cap = 0;               // slots per double-buffered prefill staging ring buffer (tail = 2 * pfs_cap)
    int pfs_borrow_min_n = 512;    // HY4_PFS_BORROW_MIN_N: min chunk size to reclaim borrowed slots for pfs_ring[2]
    int pfs_min_n = 512;           // HY4_PFS_MIN_N: min chunk size for whole-layer lookahead copy into pfs_ring[2]
    bool has_prior = false;        // true when expert_prior.bin loaded
    bool all_vram = false;         // true when all (NL-1)*NE experts fit in VRAM (0 host expert RAM)
    bool pf_ws_borrowed = false;   // true while c's row-sized workspaces are bound to the prefill slab
    bool pf_used_ws_any = false;   // true if any chunk in current prefill borrowed pf_ws slots from dpool
    // Lazy CUDA VMM state for DSA indexer cache (W.x_ik), VRAM-resident DSA KV (W.kvw), and shrinkable dpool tail
    bool xik_vmm_on = false;
    bool kv_vmm_on = false;
    bool dpool_vmm_on = false;
    size_t vmm_gran = 0;           // CUDA VMM allocation granularity (typically 2 MiB)
    size_t x_ik_cap_bytes = 0;     // reserved VMM capacity per DSA layer (aligned to vmm_gran)
    size_t x_ik_base_bytes = 0;    // initially mapped bytes per DSA layer (default 2 MiB = 32K ctx)
    size_t x_ik_mapped_bytes = 0;  // currently mapped bytes per DSA layer
    int x_ik_mapped_groups = 0;    // currently mapped ICR-groups per DSA layer
    size_t kvw_cap_bytes = 0;      // reserved VMM capacity per DSA layer when !kv_in_ram (aligned to vmm_gran)
    size_t kvw_base_bytes = 0;     // initially mapped bytes per DSA layer (default covers 8K ctx)
    size_t kvw_mapped_bytes = 0;   // currently mapped bytes per DSA layer
    int kvw_mapped_toks = 0;       // currently mapped token rows per DSA layer
    DynLayer dyn[NL];
    int dyn_clock = 0;
    bool graphs_on = true;         // [B2] CUDA Graphs for decode & DFly2 (HY4_GRAPH=0 disables)
    bool pf_legacy = false;        // HY4_PREFILL_LEGACY=1: legacy per-expert loop fallback
    bool pf_use_lookahead = false; // active chunk uses lookahead pfs_ring[0..1]
    bool pf_use_pfs = false;       // active chunk uses pfs_ring[0..1] (lookahead or on-demand)

    // Optional routing frequency recorder (HY4_ROUTE_DUMP=<path>) for building expert_prior.bin
    std::string route_dump_path;
    uint64_t route_cnt[NL][NE] = {};
    uint64_t route_toks = 0;

    // Prefill shared routing host buffers (Rank 0 fills, all ranks read after barrier)
    int* h_pids = nullptr;     // pinned [chunk * TOPK]
    float* h_rw = nullptr;     // pinned [chunk * TOPK]
    int* h_rows = nullptr;     // pinned [chunk * TOPK]
    float* h_wts = nullptr;    // pinned [chunk * TOPK]
    std::vector<int> pf_order;
    std::vector<int> pf_cnt;
    std::vector<int> pf_base;
    std::vector<int> pf_seed_slot;
    int pf_acc = 0;
    uint64_t pf_prompt_cnt[NL][NE] = {};
    bool pf_used_pfs_any = false;
    bool pf_warm = true;            // HY4_PF_WARM=1: refill borrowed pfs slots + warm top prompt experts post-prefill

    // Decode per-layer host route copy (Rank 0 async D2H, read at end of step for LFU)
    int* h_dec_rids[NL] = {};    // pinned [MAXR * TOPK]
    float* h_dec_rw[NL] = {};    // pinned [MAXR * TOPK]

    // [hy4-w4b] Hybrid AVX2 CPU cold-expert MoE lane + disjoint CCD-balanced core pinning.
    // Two explicit default CPU/GPU cold-expert offload profiles selected by lane thread count
    // (override anytime via HY4_CPU_PCT_R1 / HY4_CPU_PCT_BATCH):
    //   - Standard tier (< 14 lane threads, e.g. <= 16-vCPU / 2-CCD hosts): r1=75%, batch=65%
    //   - High-core tier (>= 14 lane threads, e.g. >= 22-vCPU / 3+-CCD hosts): r1=80%, batch=75%
    static constexpr int CPU_LANE_HI_THREADS = 14;
    static constexpr int CPU_PCT_R1_STD = 70, CPU_PCT_BATCH_STD = 65;
    static constexpr int CPU_PCT_R1_HI = 80, CPU_PCT_BATCH_HI = 85;
    bool cpu_lane_on = false;
    bool ar_early = true;           // HY4_AR_EARLY=1: overlap GPU MoE m_xl_up + AllReduce with CPU lane
    bool dual_ema = false;          // HY4_DUAL_EMA=0: single EMA 0.96 gives +4% higher hit rate on Hy4 512E
    bool bg_bound = true;           // HY4_BG_BOUND=1: defer H2D admissions after DFly2 + NBIO-2-first stagger
    int admit_step_cap = NL * 2;    // HY4_ADMIT_STEP_CAP: max experts admitted per decode step (default 2/layer = 84)
    bool kv_big_stage = true;       // HY4_KV_BIG_STAGE=1: chunk-level KV staging into unused pfs_ring tail
    bool df_opt = false;            // HY4_DF_OPT=0: default tau=0.45 with 1-sync fused DFly2 (opt-in =1)
    float df_t_base_ms = 19.f;      // EMA fixed base latency for R=1 verify pass
    float df_t_row_ms = 3.8f;       // EMA marginal verify latency per extra draft row
    float df_t_5l_ms = 2.6f;        // EMA 5-layer DFly2 trunk latency
    int cpu_pct_r1 = CPU_PCT_R1_STD;       // HY4_CPU_PCT_R1 (0..100): % of cold experts on CPU at R=1
    int cpu_pct_batch = CPU_PCT_BATCH_STD; // HY4_CPU_PCT_BATCH (0..100): % of cold experts on CPU at R>1
    int cpu_max_cnt_r1 = 1;       // HY4_CPU_MAX_CNT_R1
    int cpu_max_cnt_batch = MAXR; // HY4_CPU_MAX_CNT_BATCH
    CpuCoreMap cpu_map;
    Hy4CpuLane cpu_lane;
    uint16_t* h_cpu_xl = nullptr;   // pinned [MAXR * ELAT] (bf16)
    float* h_cpu_aol = nullptr;     // pinned [MAXR * ELAT] (f32)
    CpuSliceView cpu_slices[NL][HY4_MAX_GPUS] = {};
    pthread_t pinned_dec_tid{};
    bool dec_tid_pinned = false;
    double step_wait_route_ms = 0.0;
    double step_cpu_ms = 0.0;
    uint64_t step_lane_bytes = 0;
    int step_nucold = 0;

    // Sampling state (Rank 0)
    void* samp = nullptr;
    bool samp_on = false;
    int* h_samp_tok = nullptr;  // pinned [MAXR]
    int* h_emit = nullptr;      // pinned [MAXR + 2] for samp_merge_accept

    // TP-sharded DFly2 speculative drafter state (shared across ranks)
    bool dfly_on = false;
    bool dfly_have_h = false;
    int dfly_src_row = 0;
    bool dfly_have_draft = false;
    int dfly_draft_pos = -1;
    int dfly_draft_anchor = -1;
    int dfly_draft_nd = 0;
    bool dfly_stop = false;
    bool dfly_adapt = true;        // [hy4-v2] HY4_DFLY_ADAPT=1: EMA acceptance throttle/cooldown
    float dfly_acc_ema = 2.5f;     // EMA of emitted tokens/pass on DFly2 passes
    int dfly_skip_cd = 0;          // cooldown steps skipping DFly2 when EMA < 1.45
    int drafts[8] = {};
    float dconf[8] = {};
    bf16* dfly_h_emb = nullptr;  // pinned [DFLY_QW][D]
    std::vector<bf16> dfly_mask_emb;

    // Wave 4C: Prompt Lookup n-gram speculative drafting (0 = off; default 5 or HY4_LOOKUP)
    int lk_min = 0;
    int lk_hold = 0;
    bool lk_pre_ready = false;
    int lk_pre_pos = -1;
    int lk_pre_anchor = -1;
    int lk_pre_nd = 0;
    int lk_pre_drafts[MAXR] = {};
    long lk_passes = 0;
    long lk_verified = 0;
    long lk_accepted = 0;
    long lk_dfly_skipped = 0;

    // Sequence, prompt-end snapshot, periodic partial-prefix checkpoints, and parked-archive state
    struct PrefixCp {
        int pos = 0;
        int rope_delta = 0;
        std::vector<bf16> swa;     // [N_SWA_LAYERS * WIN * KVW] chronological [pos - WIN .. pos)
        std::vector<bf16> x_tail;  // [N_DSA_LAYERS * XTAIL_RING * IDIM]
    };
    int pos = 0;
    std::vector<int> toks;
    int snap_mark_pos = -1;
    int snap_saved_pos = -1;
    std::vector<bf16> h_swa_snap;  // 30 SWA rings [30][ARING][KVW] (~35.4 MB host RAM, 0 VRAM)
    int cp_step = 32768;           // HY4_CP_STEP (multiple of 1024, >= 4096, or 0 = off)
    std::vector<PrefixCp> cps;     // sorted strictly ascending by pos
    std::set<int> parked_ids;
    int next_park_id = 0;
    const int* pf_abort = nullptr;
    double kv_floor_gib = 16.0;
    size_t host_expert_bytes = 0;
    size_t host_kv_bytes = 0;
    size_t host_engram_bytes = 0;
};

