// ---------------------------------------------------------------- create() & memory management

Engine* create(const Options& opt) {
    auto t0 = clk::now();
    Engine* E = new Engine();
    E->o = opt;
    if (E->o.ckpt.empty() && getenv("HY4_CKPT")) E->o.ckpt = getenv("HY4_CKPT");
    DCHECK(E->o.gguf_model.empty(), "hy4-tp: GGUF checkpoints are not supported; pass --ckpt <dir>");
    DCHECK(!E->o.ckpt.empty(), "hy4-tp: pass --ckpt <dir> (or set HY4_CKPT)");
    E->o.chunk = std::max(MAXR + 1, E->o.chunk);
    E->lk_min = getenv("HY4_LOOKUP") ? std::max(0, atoi(getenv("HY4_LOOKUP"))) : 6;
    if (const char* s = getenv("HY4_AR_EARLY"); s && *s) E->ar_early = (atoi(s) != 0);
    if (const char* s = getenv("HY4_DUAL_EMA"); s && *s) E->dual_ema = (atoi(s) != 0);
    if (const char* s = getenv("HY4_BG_BOUND"); s && *s) E->bg_bound = (atoi(s) != 0);
    if (const char* s = getenv("HY4_ADMIT_STEP_CAP"); s && *s) E->admit_step_cap = std::clamp(atoi(s), 1, NL * 2);
    if (const char* s = getenv("HY4_KV_BIG_STAGE"); s && *s) E->kv_big_stage = (atoi(s) != 0);
    if (const char* s = getenv("HY4_DF_OPT"); s && *s) E->df_opt = (atoi(s) != 0);
    if (const char* s = getenv("HY4_PF_WARM"); s && *s) E->pf_warm = (atoi(s) != 0);
    if (const char* s = getenv("HY4_CP_STEP"); s && *s) {
        const int v = atoi(s);
        E->cp_step = (v <= 0) ? 0 : std::max(4096, (v / 1024) * 1024);
    }

    // 1. Open safetensors index
    {
        Json ix = Json::parse(rd_file(E->o.ckpt + "/model.safetensors.index.json"));
        std::vector<std::string> files;
        std::map<std::string, std::set<std::string>> names;
        for (auto& kv : ix["weight_map"].obj) {
            const std::string& fn = kv.second.str;
            if (std::find(files.begin(), files.end(), fn) == files.end()) files.push_back(fn);
            names[fn].insert(kv.first);
        }
        DCHECK(!files.empty(), "empty weight_map in %s", E->o.ckpt.c_str());
        std::stable_partition(files.begin(), files.end(), [](const std::string& f) { return f.rfind("q_", 0) != 0; });
        for (auto& fn : files) E->stf.open(E->o.ckpt + "/" + fn, &names[fn]);
        logf_("hy4-tp: %zu shards opened, %zu tensors\n", files.size(), ix["weight_map"].obj.size());
    }
    SafeTensors& st = E->stf;

    // 2. Discover visible GPUs & build arbitrary N-GPU TP plan
    int ndev = 0;
    DCK(cudaGetDeviceCount(&ndev));
    DCHECK(ndev >= 1, "hy4-tp: no CUDA devices found");
    int ngpu = std::min(ndev, NGRP);
    if (const char* tp_env = getenv("HY4_TP"); tp_env && *tp_env) {
        int req = atoi(tp_env);
        DCHECK(req >= 1 && req <= ndev && req <= NGRP, "HY4_TP=%d invalid (ndev=%d, max=%d)", req, ndev, NGRP);
        ngpu = req;
    }
    E->plan = build_tp_plan(ngpu);
    print_tp_plan(E->plan);

    for (int r = 0; r < HY4_MAX_GPUS; r++)
        for (int t = 0; t < NMTAG; t++) g_vram_bytes[r][t].store(0, std::memory_order_relaxed);

    if (const char* gs = getenv("HY4_GRAPH"); gs && *gs) E->graphs_on = (atoi(gs) != 0);
    if (const char* pl = getenv("HY4_PREFILL_LEGACY"); pl && *pl) E->pf_legacy = (atoi(pl) != 0);
    if (const char* pb = getenv("HY4_PFS_BORROW_MIN_N"); pb && *pb) E->pfs_borrow_min_n = std::max(MAXR + 1, atoi(pb));
    if (const char* pm = getenv("HY4_PFS_MIN_N"); pm && *pm) E->pfs_min_n = std::max(MAXR + 1, atoi(pm));
    if (const char* da = getenv("HY4_DFLY_ADAPT"); da && *da) E->dfly_adapt = (atoi(da) != 0);
    if (const char* rd = getenv("HY4_ROUTE_DUMP"); rd && *rd) E->route_dump_path = rd;
    E->idx_shard = (ngpu > 1);
    if (const char* is = getenv("HY4_IDX_SHARD"); is && *is) E->idx_shard = (ngpu > 1) && (atoi(is) != 0);

    // 3. Decide DSA KV placement: VRAM vs ONE shared pinned mapped host-RAM table
    {
        if (E->o.kv_ram >= 0) E->kv_in_ram = (E->o.kv_ram != 0);
        else if (const char* kv = getenv("HY4_KV"); kv && *kv)
            E->kv_in_ram = (strcmp(kv, "ram") == 0 || strcmp(kv, "RAM") == 0 || atoi(kv) != 0);
        else
            E->kv_in_ram = (E->o.maxctx > 65536);
        if (E->kv_in_ram) {
            const double active_gib = (double)12 * E->o.maxctx * KVW * 2 / 1073741824.0;
            logf_("hy4-tp: shared host-RAM DSA KV (ctx %d -> %.2f GiB total across all %d GPUs, hybrid VRAM staging)\n",
                  E->o.maxctx, active_gib, ngpu);
        }
        // Warn early if RLIMIT_MEMLOCK is smaller than expected pinned host RAM (experts + active KV).
        const size_t est_kv_pin = E->kv_in_ram ? ((size_t)12 * (size_t)E->o.maxctx * KVW * 2 + (size_t)1ULL << 30) : 0ULL;
        const size_t est_exp_pin = (ngpu >= 12) ? 0ULL : (size_t)100ULL << 30;
        if (est_kv_pin + est_exp_pin > 0) warn_if_low_memlock(est_kv_pin + est_exp_pin);
    }

    // 4. Initialize worker pool & collectives
    E->pool.init(E->plan);
    E->comm.init(E->plan, E->o.chunk, E->o.cpu_threads);
    E->R.resize(ngpu);

    // Allocate shared host-RAM DSA KV once before per-rank setup maps it
    if (E->kv_in_ram) {
        const size_t bytes_l = (size_t)E->o.maxctx * KVW * 2;
        const int touch_th = std::min(16, E->plan.hw_threads);
        for (int l = 0; l < NL; l++) {
            if (!is_dsa(l)) continue;
            E->h_kvw[l] = (bf16*)host_alloc_mapped(bytes_l, nullptr, touch_th);
            E->host_kv_bytes += bytes_l;
        }
    }
    // Allocate shared pinned host-RAM mirror of DSA x_ik for multi-GPU query-sharded prefill indexer
    if (E->idx_shard) {
        const size_t ik_rows = (size_t)(E->o.maxctx + ICR - 1) / ICR;
        const size_t ik_bytes = ik_rows * IDIM * 2;
        const int touch_th = std::min(16, E->plan.hw_threads);
        int n_dsa = 0;
        for (int l = 0; l < NL; l++) {
            if (!is_dsa(l)) continue;
            E->h_x_ik[l] = (bf16*)host_alloc_mapped(ik_bytes, nullptr, touch_th, /*portable=*/true);
            n_dsa++;
        }
        logf_("hy4-tp: query-sharded DSA indexer ON (%d GPUs, host mirror %.2f GiB, %.0f MiB/GPU staging)\n",
              ngpu, (double)n_dsa * (double)ik_bytes / 1073741824.0, (double)ik_bytes / 1048576.0);
    }

    // Check Engram presence & initialize shared Engram host metadata
    E->eg_on = !getenv("HY4_NOENGRAM") &&
               st.has("model.layers." + std::to_string(EG_LAYERS[0]) +
                      ".engram_layer.multi_head_embedding.embedding.weight");
    if (E->eg_on) {
        load_hash(E);
        for (int li = 0; li < EG_NL; li++) {
            const int l = EG_LAYERS[li];
            const std::string egp = "model.layers." + std::to_string(l) + ".engram_layer.";
            const TensorInfo& tab = st.get(egp + "multi_head_embedding.embedding.weight");
            DCHECK((tab.dtype == "BF16" || tab.dtype == "I8") && tab.shape.size() == 2 && tab.shape[1] == EG_HD,
                   "engram: layer %d bad table", l);
            EgShared& EG = E->eg[li];
            EG.is_i8 = (tab.dtype == "I8");
            EG.tab = tab.data;
            EG.tab_bytes = tab.nbytes;
            EG.rows = tab.shape[0];
            int64_t psum = 0;
            for (int o = 0; o < EG_NS; o++)
                for (int h = 0; h < EG_ROWS; h++) psum += EG_HEAD_VOCAB[li][o][h];
            DCHECK(psum == EG.rows, "engram: layer %d primes sum %lld != %lld", l, (long long)psum, (long long)EG.rows);
            if (E->o.engram_ram == 0) {
                const uintptr_t a0 = (uintptr_t)tab.data & ~(uintptr_t)4095;
                madvise((void*)a0, (size_t)((uintptr_t)tab.data + tab.nbytes - a0), MADV_RANDOM);
            }
            const std::string scn = egp + "multi_head_embedding.embedding.weight_scale";
            if (EG.is_i8 && st.has(scn)) {
                const TensorInfo& sct = st.get(scn);
                DCHECK(sct.dtype == "BF16" && sct.shape.size() == 1 && sct.shape[0] == EG.rows,
                       "engram: bad scale tensor %s", scn.c_str());
                EG.tscale = (const bf16*)sct.data;
                EG.tscale_bytes = sct.nbytes;
                if (E->o.engram_ram == 0) {
                    const uintptr_t s0 = (uintptr_t)sct.data & ~(uintptr_t)4095;
                    madvise((void*)s0, (size_t)((uintptr_t)sct.data + sct.nbytes - s0), MADV_RANDOM);
                }
                EG.use_scale = (getenv("HY4_ENGRAM_SCALE") != nullptr);
            }
            const size_t sb = (size_t)EG_SUB * EG_NS * EG_ROWS * EG_HD * (EG.is_i8 ? 1 : 2);
            DCK(cudaHostAlloc(&EG.h_stage, sb, cudaHostAllocPortable));
            DCK(cudaHostAlloc((void**)&EG.h_live, EG_SUB, cudaHostAllocPortable));
            if (EG.tscale) {
                DCK(cudaHostAlloc((void**)&EG.h_sstage, (size_t)EG_SUB * EG_NS * EG_ROWS * 2, cudaHostAllocPortable));
            }
        }
    }

    // On-the-fly RoPE inverse frequencies (256 bytes total instead of 537 MB/GPU at 1M context!)
    float rope_fr[2][32];
    rope_inv_freqs(0, rope_fr[0]);
    rope_inv_freqs(1, rope_fr[1]);

    // Host embeddings & shared prefill/decode pinned host arrays
    {
        const TensorInfo& em = st.get("model.embed_tokens.weight");
        DCHECK(em.dtype == "BF16" && em.nbytes == (size_t)V * D * 2, "embed_tokens must be BF16 [%d][%d]", V, D);
        E->embed = (const bf16*)em.data;
        DCK(cudaHostAlloc(&E->h_emb, (size_t)E->o.chunk * D * 2, cudaHostAllocPortable));
        DCK(cudaHostAlloc(&E->h_rope3, (size_t)E->o.chunk * 3 * 4, cudaHostAllocPortable));
        DCK(cudaHostAlloc(&E->h_pids, (size_t)E->o.chunk * TOPK * 4, cudaHostAllocPortable));
        DCK(cudaHostAlloc(&E->h_rw, (size_t)E->o.chunk * TOPK * 4, cudaHostAllocPortable));
        DCK(cudaHostAlloc(&E->h_rows, (size_t)E->o.chunk * TOPK * 4, cudaHostAllocPortable));
        DCK(cudaHostAlloc(&E->h_wts, (size_t)E->o.chunk * TOPK * 4, cudaHostAllocPortable));
        DCK(cudaHostAlloc(&E->h_samp_tok, (size_t)MAXR * 4, cudaHostAllocPortable));
        DCK(cudaHostAlloc(&E->h_emit, (size_t)(MAXR + 2) * 4, cudaHostAllocPortable));
        for (int l = 1; l < NL; l++) {
            DCK(cudaHostAlloc(&E->h_dec_rids[l], (size_t)MAXR * TOPK * 4, cudaHostAllocPortable));
            DCK(cudaHostAlloc(&E->h_dec_rw[l], (size_t)MAXR * TOPK * 4, cudaHostAllocPortable));
        }
        DCK(cudaHostAlloc(&E->h_cpu_xl, (size_t)MAXR * ELAT * 2, cudaHostAllocPortable));
        DCK(cudaHostAlloc(&E->h_cpu_aol, (size_t)MAXR * ELAT * 4, cudaHostAllocPortable));
        E->dfly_on = (E->o.dspark != 0) &&
                     (st.has("model.dfly_layers.0.self_attn.q_a_proj.weight") ||
                      st.has("model.dfly_layers.0.self_attn.q_a_proj.weight_packed"));
        if (E->dfly_on) {
            DCK(cudaHostAlloc(&E->dfly_h_emb, (size_t)DFLY_QW * D * 2, cudaHostAllocPortable));
            E->dfly_mask_emb.resize(D);
            memcpy(E->dfly_mask_emb.data(), E->embed + (size_t)DFLY_MASK_ID * D, (size_t)D * 2);
        }
    }

    // 5. Parallel per-rank initialization: streams, workspaces, non-expert weights, KV/indexer, head
    // Probe CUDA VMM support across all ranks for lazy DSA indexer cache (W.x_ik),
    // lazy VRAM-resident DSA KV (W.kvw when --kv-ram vram), and shrinkable dpool tail (context + vision lend)
    {
        const bool want_xik_vmm = !(getenv("HY4_XIK_VMM") && atoi(getenv("HY4_XIK_VMM")) == 0);
        const bool want_kv_vmm = !(getenv("HY4_KV_VMM") && atoi(getenv("HY4_KV_VMM")) == 0);
        size_t max_gran = 0;
        bool all_ok = true;
        for (int r = 0; r < ngpu && all_ok; r++) {
            size_t g = 0;
            DCK(cudaSetDevice(E->plan.r[r].dev));
            if (!hy4_vmm_supported(E->plan.r[r].dev, &g)) all_ok = false;
            else max_gran = std::max(max_gran, g);
        }
        if (all_ok && max_gran > 0) {
            E->vmm_gran = max_gran;
            const size_t ik_rows = (size_t)(E->o.maxctx + ICR - 1) / ICR;
            const size_t ik_raw_bytes = ik_rows * IDIM * 2;
            if (want_xik_vmm && ik_raw_bytes > max_gran) {
                int base_ctx = 32768;
                if (const char* bc = getenv("HY4_XIK_BASE_CTX"); bc && *bc)
                    base_ctx = std::clamp(atoi(bc), 4096, E->o.maxctx);
                const size_t base_rows = (size_t)(std::min(base_ctx, E->o.maxctx) + ICR - 1) / ICR;
                E->xik_vmm_on = true;
                E->x_ik_cap_bytes = vmm_up(ik_raw_bytes, max_gran);
                E->x_ik_base_bytes = std::min(E->x_ik_cap_bytes, vmm_up(base_rows * IDIM * 2, max_gran));
                E->x_ik_mapped_bytes = E->x_ik_base_bytes;
                E->x_ik_mapped_groups = (int)(E->x_ik_base_bytes / ((size_t)IDIM * 2));
                logf_("hy4-tp: lazy CUDA VMM for DSA x_ik ON (base %.0f MiB / cap %.0f MiB per layer, gran %.0f MiB, covers %dK ctx before grow)\n",
                      E->x_ik_base_bytes / 1048576.0, E->x_ik_cap_bytes / 1048576.0, max_gran / 1048576.0,
                      (E->x_ik_mapped_groups * ICR) / 1024);
            }
            const size_t kvw_raw_bytes = (size_t)E->o.maxctx * KVW * 2;
            if (!E->kv_in_ram && want_kv_vmm && kvw_raw_bytes > max_gran) {
                int kv_base_ctx = 8192;
                if (const char* kb = getenv("HY4_KV_BASE_CTX"); kb && *kb)
                    kv_base_ctx = std::clamp(atoi(kb), 2048, E->o.maxctx);
                E->kv_vmm_on = true;
                E->kvw_cap_bytes = vmm_up(kvw_raw_bytes, max_gran);
                E->kvw_base_bytes = std::min(E->kvw_cap_bytes,
                                             vmm_up((size_t)std::min(kv_base_ctx, E->o.maxctx) * KVW * 2, max_gran));
                E->kvw_mapped_bytes = E->kvw_base_bytes;
                E->kvw_mapped_toks = (int)(E->kvw_base_bytes / ((size_t)KVW * 2));
                logf_("hy4-tp: lazy CUDA VMM for VRAM DSA KV ON (base %.0f MiB / cap %.0f MiB per layer, gran %.0f MiB, covers %dK ctx before grow)\n",
                      E->kvw_base_bytes / 1048576.0, E->kvw_cap_bytes / 1048576.0, max_gran / 1048576.0,
                      E->kvw_mapped_toks / 1024);
            }
        }
    }

    const bool is_v2_w8_trunk = st.has("model.layers.0.self_attn.q_a_proj.weight_packed");
    bool qabs_w8 = is_v2_w8_trunk;
    if (const char* qs = getenv("HY4_QABS_W8"); qs && *qs) qabs_w8 = (atoi(qs) != 0);
    logf_("hy4-tp: checkpoint trunk format = %s (q_abs=%s)\n",
          is_v2_w8_trunk ? "Full-W8A16 (v2)" : "BF16 (v1)", qabs_w8 ? "W8A16" : "BF16");

    int blas_ws_mb = 8;
    if (const char* bw = getenv("HY4_BLAS_WS_MB"); bw && *bw) blas_ws_mb = std::clamp(atoi(bw), 4, 64);

    const int C = E->o.chunk;
    E->pool.run([&](int rank) {
        RankState& c = E->R[rank];
        c.rank = rank;
        c.rp = E->plan.r[rank];
        c.dev = c.rp.dev;
        DCK(cudaSetDevice(c.dev));
        xq8_init_device();
        const int max_gemm_k = std::max({D, ELAT, c.rp.d_inter, c.rp.swa_nh * VD});
        xq8_reserve_gemm_ws(c.dev, C, max_gemm_k);

        DCK(cudaStreamCreateWithFlags(&c.st, cudaStreamNonBlocking));
        DCK(cudaStreamCreateWithFlags(&c.st2, cudaStreamNonBlocking));
        DCK(cudaStreamCreateWithFlags(&c.cp, cudaStreamNonBlocking));
        DCHECK(cublasCreate(&c.blas) == CUBLAS_STATUS_SUCCESS, "cublasCreate rank %d", rank);
        DCHECK(cublasSetStream(c.blas, c.st) == CUBLAS_STATUS_SUCCESS, "cublasSetStream rank %d", rank);
        tl_mtag = MT_WS;
        c.blas_ws_bytes = (size_t)blas_ws_mb * 1024 * 1024;
        c.blas_ws = dmalloc(c.blas_ws_bytes);
        DCHECK(cublasSetWorkspace(c.blas, c.blas_ws, c.blas_ws_bytes) == CUBLAS_STATUS_SUCCESS,
               "cublasSetWorkspace rank %d", rank);
        DCK(cudaEventCreateWithFlags(&c.ev_s0, cudaEventDisableTiming));
        DCK(cudaEventCreateWithFlags(&c.ev_s1, cudaEventDisableTiming));
        DCK(cudaEventCreateWithFlags(&c.ev_xl_ready, cudaEventDisableTiming));
        for (int li = 0; li < EG_NL; li++) {
            DCK(cudaEventCreateWithFlags(&c.ev_eg[li], cudaEventDisableTiming));
            DCK(cudaEventRecord(c.ev_eg[li], c.st));
        }
        for (int i = 0; i < NST; i++) {
            DCK(cudaEventCreateWithFlags(&c.st_rdy[i], cudaEventDisableTiming));
            DCK(cudaEventCreateWithFlags(&c.st_free[i], cudaEventDisableTiming));
            DCK(cudaEventRecord(c.st_free[i], c.st));
        }
        for (int i = 0; i < 2; i++) {
            DCK(cudaEventCreateWithFlags(&c.pfs_rdy[i], cudaEventDisableTiming));
            DCK(cudaEventCreateWithFlags(&c.pfs_free[i], cudaEventDisableTiming));
            DCK(cudaEventRecord(c.pfs_rdy[i], c.st));
            DCK(cudaEventRecord(c.pfs_free[i], c.st));
        }
        for (int l = 0; l < NL; l++) DCK(cudaEventCreateWithFlags(&c.ev_adm[l], cudaEventDisableTiming));
        DCK(cudaEventCreateWithFlags(&c.ev_adm_cut, cudaEventDisableTiming));

        // Configure shared memory attributes for attention kernels
        DCK(cudaFuncSetAttribute(k_attn, cudaFuncAttributeMaxDynamicSharedMemorySize, AT_SMEM));
        DCK(cudaFuncSetAttribute(k_attn_s, cudaFuncAttributeMaxDynamicSharedMemorySize, AT_SMEM));
        DCK(cudaFuncSetAttribute(k_attn_s, cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared));
        DCK(cudaFuncSetAttribute(k_attn_tc2_hy4, cudaFuncAttributeMaxDynamicSharedMemorySize, HY4_TC_SMEM));

        // Workspaces: permanent compact decode slab (~10 MiB, fixed addresses for CUDA Graphs);
        // large prefill slab (~620 MiB) is borrowed from c.dpool tail during n > MAXR (or allocated permanently if needed).
        tl_mtag = MT_WS;
        const int anh_max = std::max(c.rp.dsa_nh, c.rp.swa_nh);
        c.pf_jobs_cap = NE + (C * TOPK) / PF_TILE_ROWS + 16;
        c.dec_ws_bytes = bind_ws_slab(E, c, nullptr, MAXR, false);
        c.pf_ws_bytes = bind_ws_slab(E, c, nullptr, C, true);
        c.dec_ws_slab = (char*)dmalloc(c.dec_ws_bytes);
        bind_ws_slab(E, c, c.dec_ws_slab, MAXR, false);
        k_fill_f32<<<cdiv(MAXR, 256), 256, 0, c.st>>>(c.ones, 1.f, (size_t)MAXR);

        c.head_x = (float*)dmalloc((size_t)MAXR * D * 4);
        c.w8_x_elems = (size_t)MAXR * (size_t)std::max({8192, c.rp.d_inter, 2 * D, c.rp.swa_nh * VD});
        c.w8_x1 = (bf16*)dmalloc(c.w8_x_elems * 2);
        c.w8_x2 = (bf16*)dmalloc(c.w8_x_elems * 2);
        c.part = (float*)dmalloc((size_t)MAXR * anh_max * 32 * (HD + 2) * 4);

        if (E->kv_in_ram) {
            c.kv_stage = (bf16*)dmalloc((size_t)KV_STAGE_ROWS * KVW * 2);
            c.kv_ht_k = (int*)dmalloc((size_t)KV_HT_SIZE * 4);
            c.kv_ht_v = (int*)dmalloc((size_t)KV_HT_SIZE * 4);
            c.kv_uniq = (int*)dmalloc((size_t)KV_STAGE_ROWS * 4);
            c.kv_sel = (int*)dmalloc((size_t)std::max(KV_STAGE_MS, MAXR) * DFLY_LDSL * 4);
            c.kv_stat = (int*)dmalloc(8);
            DCK(cudaHostAlloc(&c.h_kv_stat, 8, cudaHostAllocPortable));
        }

        DCK(cudaHostAlloc(&c.h_pf_jobs, (size_t)(NL - 1) * (size_t)c.pf_jobs_cap * sizeof(PfMoeJob),
                          cudaHostAllocPortable));

        // Decode Q8 scratch
        c.q8.lat32 = (float*)dmalloc((size_t)MAXR * ELAT * 4);
        c.q8.xl = (bf16*)dmalloc((size_t)MAXR * ELAT * 2);
        c.q8.act = (bf16*)dmalloc((size_t)MAXR * TOPK * c.rp.e_inter * 2);
        c.q8.ychoice = (float*)dmalloc((size_t)MAXR * TOPK * ELAT * 4);
        c.q8.aol = (float*)dmalloc((size_t)MAXR * ELAT * 4);
        c.q8.up = (float*)dmalloc((size_t)MAXR * D * 4);
        c.q8.d_shg = (float*)dmalloc((size_t)MAXR * 3 * c.rp.sh_inter * 4);
        c.q8.d_shy = (float*)dmalloc((size_t)MAXR * D * 4);
        c.q8.logits = (float*)dmalloc((size_t)MAXR * NE * 4);
        c.q8.rids = (int*)dmalloc((size_t)MAXR * TOPK * 4);
        c.q8.rw = (float*)dmalloc((size_t)MAXR * TOPK * 4);
        c.q8.d_nuniq = (int*)dmalloc(4);
        c.q8.d_uexp = (int*)dmalloc((size_t)MAXR * TOPK * 4);
        c.q8.d_ucnt = (int*)dmalloc((size_t)MAXR * TOPK * 4);
        c.q8.d_uchoice = (int*)dmalloc((size_t)MAXR * TOPK * MAXR * 4);
        c.q8.d_ucpu = (uint8_t*)dmalloc((size_t)MAXR * TOPK);
        c.q8.d_cpu_aol = (float*)dmalloc((size_t)MAXR * ELAT * 4);

        // On-the-fly RoPE inverse frequencies (128 bytes x 2)
        for (int k = 0; k < 2; k++) {
            c.rope_inv[k] = (float*)dmalloc(32 * sizeof(float));
            DCK(cudaMemcpy(c.rope_inv[k], rope_fr[k], 32 * sizeof(float), cudaMemcpyHostToDevice));
        }

        // Load all 42 layers' non-expert weights + KV/indexer caches
        auto t2 = [&](const std::string& nm, int n0, int n1) -> const TensorInfo& {
            const TensorInfo& t = st.get(nm);
            DCHECK(t.shape.size() == 2 && t.shape[0] == n0 && t.shape[1] == n1,
                   "%s: bad shape (expected [%d,%d])", nm.c_str(), n0, n1);
            return t;
        };
        auto t1 = [&](const std::string& nm, int n0) -> const TensorInfo& {
            const TensorInfo& t = st.get(nm);
            DCHECK(t.shape.size() == 1 && t.shape[0] == n0, "%s: bad shape (expected [%d])", nm.c_str(), n0);
            return t;
        };

        for (int l = 0; l < NL; l++) {
            RankLayer& W = c.L[l];
            W.lid = l;
            const bool dsa = is_dsa(l);
            const int full_nh = dsa ? NH : SWA_NH;
            const int h0 = dsa ? c.rp.dsa_h0 : c.rp.swa_h0;
            const int anh = dsa ? c.rp.dsa_nh : c.rp.swa_nh;
            W.anh = anh;
            const std::string mp = "model.layers." + std::to_string(l) + ".";
            const std::string sa = mp + "self_attn.";
            const std::string ml = mp + "mlp.";

            tl_mtag = MT_WT;
            W.a_wq_a = up_linw_rows(st, sa + "q_a_proj", QLR, D, c.st);
            W.a_wkv_a = up_linw_rows(st, sa + "kv_a_proj_with_mqa", KVW, D, c.st);
            {
                const bf16* qb_tmp = up_bf16_rows(t2(sa + "q_b_proj.weight", full_nh * QKHD, QLR),
                                                  h0 * QKHD, anh * QKHD);
                const bf16* kvb_tmp = up_bf16_rows(t2(sa + "kv_b_proj.weight", full_nh * (NOPE + VD), HD),
                                                   h0 * (NOPE + VD), anh * (NOPE + VD));
                absorb_kv_b_slice(c, qb_tmp, kvb_tmp, anh, W.a_wq_abs, W.a_wv, qabs_w8);
                dfree((void*)qb_tmp, (size_t)anh * QKHD * QLR * 2);
                dfree((void*)kvb_tmp, (size_t)anh * (NOPE + VD) * HD * 2);
            }
            W.a_wgate = up_linw_rows(st, sa + "linear_gate", full_nh * VD, D, c.st, h0 * VD, anh * VD);
            W.a_wo = up_linw_cols(st, sa + "o_proj", D, full_nh * VD, h0 * VD, anh * VD, c.st);
            W.a_qnorm = up_f32(t1(sa + "q_a_layernorm.weight", QLR));
            W.a_kvnorm = up_f32(t1(sa + "kv_a_layernorm.weight", HD));
            W.a_onorm = up_f32(t1(sa + "post_proj_norm.weight", D));
            W.a_sink = up_f32(t1(sa + "learnable_sink_param", full_nh), h0, anh);

            W.attn_norm = up_f32(t1(mp + "input_layernorm.weight", D));
            W.ffn_norm = up_f32(t1(mp + "post_attention_layernorm.weight", D));
            const char* hk[2] = {"attn", "mlp"};
            for (int i = 0; i < 2; i++) {
                const std::string hp = mp + "hc_" + hk[i] + "_layer.hc_pre.hc_";
                W.hc_fn[i] = up_f32(t2(hp + "fn", NMIX, HC * D));
                W.hc_scale[i] = up_f32(t1(hp + "scale", HC_NSC));
                W.hc_base[i] = up_f32(t1(hp + "base", NMIX));
            }

            if (is_dense(l)) {
                W.m_d_gate = up_linw_rows(st, ml + "gate_proj", DINTER, D, c.st, c.rp.d_i0, c.rp.d_inter);
                W.m_d_up = up_linw_rows(st, ml + "up_proj", DINTER, D, c.st, c.rp.d_i0, c.rp.d_inter);
                W.m_d_down = up_linw_cols(st, ml + "down_proj", D, DINTER, c.rp.d_i0, c.rp.d_inter, c.st);
                W.m_d_norm = up_f32(t1(ml + "post_fc2_norm.weight", D));
            } else {
                W.m_gate = up_bf16_rows(t2(ml + "gate.weight", NE, D));
                W.m_gate_b = up_f32(t1(ml + "gate.e_score_correction_bias", NE));
                W.m_sh_gate = up_linw_rows(st, ml + "shared_experts.gate_proj", INTER, D, c.st,
                                           c.rp.sh_i0, c.rp.sh_inter);
                W.m_sh_up = up_linw_rows(st, ml + "shared_experts.up_proj", INTER, D, c.st,
                                         c.rp.sh_i0, c.rp.sh_inter);
                W.m_sh_down = up_linw_cols(st, ml + "shared_experts.down_proj", D, INTER,
                                           c.rp.sh_i0, c.rp.sh_inter, c.st);
                W.m_xl_down = up_linw_rows(st, ml + "routed_expert_down_proj", ELAT, D, c.st);
                W.m_xl_up = up_linw_rows(st, ml + "routed_expert_up_proj", D, ELAT, c.st);
                W.m_cnorm = up_f32(t1(ml + "combine_output_norm.weight", D));
                W.d_dslot = (int*)dmalloc(NE * 4);
                DCK(cudaMemset(W.d_dslot, 0xff, NE * 4));
            }

            // DSA Indexer weights + cache: query projections replicated when idx_shard is active;
            // token-key pooling + persistent x_ik/x_tail owned by rank == plan.idx_owner[l].
            if (dsa && (E->plan.idx_owner[l] == rank || E->idx_shard)) {
                tl_mtag = MT_WT;
                W.x_wq = up_bf16_rows(t2(sa + "compressed_indexer.query_projection.weight", IH * IDIM, QLR));
                W.x_wproj = up_bf16_rows(t2(sa + "compressed_indexer.head_weight_projection.weight", IH, D));
            }
            if (dsa && E->plan.idx_owner[l] == rank) {
                tl_mtag = MT_WT;
                W.x_wk_tok = up_bf16_rows(t2(sa + "compressed_indexer.token_key_projection.weight", IDIM, D));
                W.x_knorm_tok = up_f32(t1(sa + "compressed_indexer.token_key_norm.weight", IDIM));
                W.x_knorm = up_f32(t1(sa + "compressed_indexer.key_norm.weight", IDIM));
                W.x_kv = up_f32(t2(sa + "compressed_indexer.key_value_projection.weight", IDIM, IDIM));
                W.x_kgate = up_f32(t2(sa + "compressed_indexer.key_gate_projection.weight", IDIM, IDIM));
                W.x_ape = up_f32(t2(sa + "compressed_indexer.intra_group_ape", ICR, IDIM));
                tl_mtag = MT_KV;
                c.owned_dsa_n++;
                const size_t ik_rows = (size_t)(E->o.maxctx + ICR - 1) / ICR;
                if (E->xik_vmm_on) {
                    DCHECK(vr_reserve(W.x_ik_vmm, E->x_ik_cap_bytes, c.dev, MT_KV, E->vmm_gran),
                           "hy4-tp: x_ik VMM reserve failed layer %d rank %d", l, rank);
                    for (size_t off = 0; off < E->x_ik_base_bytes; off += E->vmm_gran) {
                        vr_grow(W.x_ik_vmm, std::min(E->vmm_gran, E->x_ik_base_bytes - off), c.st);
                    }
                    W.x_ik = (bf16*)(uintptr_t)W.x_ik_vmm.va;
                } else {
                    W.x_ik = (bf16*)dmalloc(ik_rows * IDIM * 2);
                    DCK(cudaMemset(W.x_ik, 0, ik_rows * IDIM * 2));
                }
                W.x_tail = (bf16*)dmalloc((size_t)XTAIL_RING * IDIM * 2);
                DCK(cudaMemset(W.x_tail, 0, (size_t)XTAIL_RING * IDIM * 2));
                W.x_tail_snap = (bf16*)dmalloc((size_t)XTAIL_RING * IDIM * 2);
                DCK(cudaMemset(W.x_tail_snap, 0, (size_t)XTAIL_RING * IDIM * 2));
            }
            if (E->dfly_on && dfly_target_slot(l) >= 0) {
                tl_mtag = MT_DFLY;
                W.x_ver_sel = (int*)dmalloc((size_t)MAXR * ITOPK * 4);
                DCK(cudaMemset(W.x_ver_sel, 0xff, (size_t)MAXR * ITOPK * 4));
            }

            // Engram projections (replicated on the 4 Engram layers: ~47 MB/layer)
            if (E->eg_on && is_engram(l)) {
                tl_mtag = MT_WT;
                const int li = eg_slot(l);
                const std::string egp = mp + "engram_layer.";
                std::vector<float> hn((size_t)EG_NS * EG_ROWS * EG_HD);
                for (int j = 0; j < EG_NS * EG_ROWS; j++) {
                    const TensorInfo& t = t1(egp + "lookup_per_head_norms." + std::to_string(j) + ".weight", EG_HD);
                    const uint16_t* a = (const uint16_t*)t.data;
                    for (int d = 0; d < EG_HD; d++) {
                        const uint32_t u = (uint32_t)a[d] << 16;
                        memcpy(&hn[(size_t)j * EG_HD + d], &u, 4);
                    }
                }
                W.e_hnorm = (float*)dmalloc(hn.size() * 4);
                DCK(cudaMemcpy(W.e_hnorm, hn.data(), hn.size() * 4, cudaMemcpyHostToDevice));

                std::vector<float> qk((size_t)HC * D);
                for (int s = 0; s < HC; s++) {
                    const TensorInfo& nk = t1(egp + "norm_key." + std::to_string(s) + ".weight", D);
                    const TensorInfo& nq = t1(egp + "norm_query." + std::to_string(s) + ".weight", D);
                    const uint16_t* a = (const uint16_t*)nk.data;
                    const uint16_t* b = (const uint16_t*)nq.data;
                    for (int d = 0; d < D; d++) {
                        const uint32_t ua = (uint32_t)a[d] << 16, ub = (uint32_t)b[d] << 16;
                        float fa, fb;
                        memcpy(&fa, &ua, 4);
                        memcpy(&fb, &ub, 4);
                        qk[(size_t)s * D + d] = fa * fb;
                    }
                }
                W.e_qk = (float*)dmalloc((size_t)HC * D * 4);
                DCK(cudaMemcpy(W.e_qk, qk.data(), (size_t)HC * D * 4, cudaMemcpyHostToDevice));
                W.e_gamma = up_f32(t1(egp + "unified_pre_gamma", D));

                const bool eg_w8 = st.has(egp + "key_projs.0.weight_packed");
                std::vector<uint16_t> kvw;
                std::vector<int32_t> kv_pk;
                std::vector<bf16> kv_sc;
                if (eg_w8) {
                    kv_pk.resize((size_t)(HC + 1) * D * (EG_DIM / 4));
                    kv_sc.resize((size_t)(HC + 1) * D * (EG_DIM / 128));
                } else {
                    kvw.resize((size_t)(HC + 1) * D * EG_DIM);
                }
                std::vector<float> kvb((size_t)(HC + 1) * D), scf((size_t)HC * D);
                for (int s = 0; s <= HC; s++) {
                    const std::string nm = s < HC ? egp + "key_projs." + std::to_string(s) : egp + "value_proj";
                    if (eg_w8) {
                        const TensorInfo& pk = st.get(nm + ".weight_packed");
                        const TensorInfo& sc = st.get(nm + ".weight_scale");
                        DCHECK(pk.dtype == "I32" && pk.shape.size() == 2 && pk.shape[0] == D && pk.shape[1] == EG_DIM / 4,
                               "%s.weight_packed: bad shape/dtype", nm.c_str());
                        DCHECK(sc.dtype == "BF16" && sc.shape.size() == 2 && sc.shape[0] == D && sc.shape[1] == EG_DIM / 128,
                               "%s.weight_scale: bad shape/dtype", nm.c_str());
                        memcpy(&kv_pk[(size_t)s * D * (EG_DIM / 4)], pk.data, (size_t)D * EG_DIM);
                        memcpy(&kv_sc[(size_t)s * D * (EG_DIM / 128)], sc.data, (size_t)D * (EG_DIM / 128) * 2);
                    } else {
                        const TensorInfo& wt = t2(nm + ".weight", D, EG_DIM);
                        memcpy(&kvw[(size_t)s * D * EG_DIM], wt.data, (size_t)D * EG_DIM * 2);
                    }
                    const TensorInfo& bt = t1(nm + ".bias", D);
                    const uint16_t* b = (const uint16_t*)bt.data;
                    for (int d = 0; d < D; d++) {
                        const uint32_t u = (uint32_t)b[d] << 16;
                        memcpy(&kvb[(size_t)s * D + d], &u, 4);
                    }
                    if (s < HC) {
                        const TensorInfo& st_ = t1(egp + "unified_per_hc_scales." + std::to_string(s), D);
                        const uint16_t* a = (const uint16_t*)st_.data;
                        for (int d = 0; d < D; d++) {
                            const uint32_t u = (uint32_t)a[d] << 16;
                            memcpy(&scf[(size_t)s * D + d], &u, 4);
                        }
                    }
                }
                if (eg_w8) {
                    W.e_kv = repack_i32_to_linw(kv_pk.data(), kv_sc.data(), (HC + 1) * D, EG_DIM, c.st);
                } else {
                    bf16* kvd = (bf16*)dmalloc(kvw.size() * 2);
                    DCK(cudaMemcpy(kvd, kvw.data(), kvw.size() * 2, cudaMemcpyHostToDevice));
                    W.e_kv = LinW{kvd, nullptr, nullptr, (HC + 1) * D, EG_DIM};
                }
                W.e_kvb = (float*)dmalloc(kvb.size() * 4);
                DCK(cudaMemcpy(W.e_kvb, kvb.data(), kvb.size() * 4, cudaMemcpyHostToDevice));
                W.e_sc = (float*)dmalloc(scf.size() * 4);
                DCK(cudaMemcpy(W.e_sc, scf.data(), scf.size() * 4, cudaMemcpyHostToDevice));

                tl_mtag = MT_WS;
                const size_t sb = (size_t)EG_SUB * EG_NS * EG_ROWS * EG_HD * (E->eg[li].is_i8 ? 1 : 2);
                W.e_dstage = dmalloc(sb);
                W.e_dlive = (uint8_t*)dmalloc(EG_SUB);
                if (E->eg[li].tscale) W.e_dsstage = (bf16*)dmalloc((size_t)EG_SUB * EG_NS * EG_ROWS * 2);
            }

            // KV cache allocation
            tl_mtag = MT_KV;
            if (!dsa) {
                W.kmask = ARING - 1;
                W.kvw = (bf16*)dmalloc((size_t)ARING * KVW * 2);
                DCK(cudaMemset(W.kvw, 0, (size_t)ARING * KVW * 2));
            } else if (E->kv_in_ram) {
                W.kmask = -1;
                DCK(cudaHostGetDevicePointer((void**)&W.d_kvw_host, E->h_kvw[l], 0));
            } else if (E->kv_vmm_on) {
                W.kmask = -1;
                DCHECK(vr_reserve(W.kvw_vmm, E->kvw_cap_bytes, c.dev, MT_KV, E->vmm_gran),
                       "hy4-tp: kvw VMM reserve failed layer %d rank %d", l, rank);
                for (size_t off = 0; off < E->kvw_base_bytes; off += E->vmm_gran) {
                    vr_grow(W.kvw_vmm, std::min(E->vmm_gran, E->kvw_base_bytes - off), c.st);
                }
                W.kvw = (bf16*)(uintptr_t)W.kvw_vmm.va;
            } else {
                W.kmask = -1;
                W.kvw = (bf16*)dmalloc((size_t)E->o.maxctx * KVW * 2);
                DCK(cudaMemset(W.kvw, 0, (size_t)E->o.maxctx * KVW * 2));
            }
        }

        // Vocab-parallel output head + replicated final norm & hc_head
        tl_mtag = MT_HEAD;
        c.head = up_bf16_rows(t2("lm_head.weight", V, D), c.rp.v0, c.rp.vr);
        c.fnorm = up_f32(t1("model.norm.weight", D));
        c.hc_head_fn = up_f32(t2("model.hc_head.hc_head_fn", HC, HC * D));
        c.hc_head_base = up_f32(t1("model.hc_head.hc_head_base", HC));
        c.hc_head_scale = up_f32(t1("model.hc_head.hc_head_scale", 1));
        c.d_logits = (float*)dmalloc((size_t)MAXR * c.rp.vr * 4);
        c.d_vpart = (VocabPart*)dmalloc((size_t)MAXR * sizeof(VocabPart));
        DCK(cudaHostAlloc(&c.h_vpart, (size_t)MAXR * sizeof(VocabPart), cudaHostAllocPortable));
        c.d_tgt = (int*)dmalloc((size_t)MAXR * 4);
        c.d_spairs = (float*)dmalloc((size_t)MAXR * SAMP_TOPK * 2 * 4);
        DCK(cudaHostAlloc(&c.h_spairs, (size_t)MAXR * SAMP_TOPK * 2 * 4, cudaHostAllocPortable));
        if (rank == 0) {
            DCK(cudaHostAlloc(&c.h_spairs_merged, (size_t)MAXR * SAMP_TOPK * 2 * 4, cudaHostAllocPortable));
            c.d_spairs_all = (float*)dmalloc((size_t)ngpu * MAXR * SAMP_TOPK * 2 * 4);
            c.d_tok = (int*)dmalloc((size_t)MAXR * 4);
            E->samp = dmalloc(samp_bytes());
        }

        // TP-sharded 5-layer DFly2 speculative drafter (allocated BEFORE Step 6 so Q8 pool budgets around it)
        if (E->dfly_on) {
            tl_mtag = MT_DFLY;
            const std::string root = "model.dfly_layers.";
            RankDFly& D2 = c.dfly;
            const int anh = c.rp.dsa_nh, h0 = c.rp.dsa_h0;
            for (int i = 0; i < DFLY_NL; i++) {
                RankDFlyLayer& DL = D2.L[i];
                DL.anh = anh;
                const std::string lp = root + std::to_string(i) + ".";
                const std::string sa = lp + "self_attn.";
                const std::string ml = lp + "mlp.";
                DL.attn_norm = up_f32(t1(lp + "input_layernorm.weight", D));
                DL.ffn_norm = up_f32(t1(lp + "post_attention_layernorm.weight", D));
                DL.a_wq_a = up_linw_rows(st, sa + "q_a_proj", QLR, D, c.st);
                DL.a_wkv_a = up_linw_rows(st, sa + "kv_a_proj_with_mqa", KVW, D, c.st);
                DL.a_qnorm = up_f32(t1(sa + "q_a_layernorm.weight", QLR));
                DL.a_kvnorm = up_f32(t1(sa + "kv_a_layernorm.weight", HD));
                DL.a_onorm = up_f32(t1(sa + "post_proj_norm.weight", D));
                DL.a_sink = up_f32(t1(sa + "learnable_sink_param", NH), h0, anh);
                const bf16* wqb = up_bf16_rows(t2(sa + "q_b_proj.weight", NH * QKHD, QLR), h0 * QKHD, anh * QKHD);
                const bf16* wkvb = up_bf16_rows(t2(sa + "kv_b_proj.weight", NH * (NOPE + VD), HD),
                                                h0 * (NOPE + VD), anh * (NOPE + VD));
                absorb_kv_b_slice(c, wqb, wkvb, anh, DL.a_wq_abs, DL.a_wv, qabs_w8);
                dfree((void*)wqb, (size_t)anh * QKHD * QLR * 2);
                dfree((void*)wkvb, (size_t)anh * (NOPE + VD) * HD * 2);
                DL.a_wgate = up_linw_rows(st, sa + "linear_gate", NH * VD, D, c.st, h0 * VD, anh * VD);
                DL.a_wo = up_linw_cols(st, sa + "o_proj", D, NH * VD, h0 * VD, anh * VD, c.st);
                DL.m_d_gate = up_linw_rows(st, ml + "gate_proj", DFLY_INTER, D, c.st,
                                           c.rp.dfly_i0, c.rp.dfly_inter);
                DL.m_d_up = up_linw_rows(st, ml + "up_proj", DFLY_INTER, D, c.st,
                                         c.rp.dfly_i0, c.rp.dfly_inter);
                DL.m_d_down = up_linw_cols(st, ml + "down_proj", D, DFLY_INTER,
                                           c.rp.dfly_i0, c.rp.dfly_inter, c.st);
            }
            D2.f_eh = up_bf16_rows(t2(root + "mtp_fusion.eh_proj.weight", D, 2 * D));
            D2.f_enorm = up_f32(t1(root + "mtp_fusion.enorm.weight", D));
            D2.f_hnorm = up_f32(t1(root + "mtp_fusion.hnorm.weight", D));
            D2.f_gate = up_f32(t1(root + "mtp_fusion.gate", D));
            D2.final_norm = up_f32(t1(root + "final_norm.weight", D));
            D2.hc_gate = up_linw_rows(st, root + "hidden_correction.gate_proj", DFLY_HC_INTER, 2 * D, c.st,
                                      c.rp.dfly_hc_i0, c.rp.dfly_hc_inter);
            D2.hc_up = up_linw_rows(st, root + "hidden_correction.up_proj", DFLY_HC_INTER, 2 * D, c.st,
                                    c.rp.dfly_hc_i0, c.rp.dfly_hc_inter);
            D2.hc_down = up_linw_cols(st, root + "hidden_correction.down_proj", D, DFLY_HC_INTER,
                                      c.rp.dfly_hc_i0, c.rp.dfly_hc_inter, c.st);
            D2.hc_hnorm = up_f32(t1(root + "hidden_correction.hidden_norm.weight", D));
            D2.hc_enorm = up_f32(t1(root + "hidden_correction.embed_norm.weight", D));
            if (rank == 0 && st.has(root + "confidence_head.proj.weight")) {
                D2.conf_w = up_f32(t2(root + "confidence_head.proj.weight", 1, D));
                if (st.has(root + "confidence_head.proj.bias"))
                    D2.conf_b = up_f32(t1(root + "confidence_head.proj.bias", 1));
            }
            D2.h = (float*)dmalloc((size_t)DFLY_QW * D * 4);
            D2.x = (float*)dmalloc((size_t)DFLY_QW * D * 4);
            D2.ao = (float*)dmalloc((size_t)DFLY_QW * D * 4);
            D2.qr = (float*)dmalloc((size_t)DFLY_QW * QLR * 4);
            D2.mlp_gu = (float*)dmalloc((size_t)DFLY_QW * 2 * c.rp.dfly_inter * 4);
            D2.mlp_act = (float*)dmalloc((size_t)DFLY_QW * c.rp.dfly_inter * 4);
            D2.comb = (float*)dmalloc((size_t)2 * D * 4);
            D2.target_h = (float*)dmalloc((size_t)D * 4);
            D2.corr = (float*)dmalloc((size_t)D * 4);
            D2.hc_gu = (float*)dmalloc((size_t)2 * c.rp.dfly_hc_inter * 4);
            D2.hc_act = (float*)dmalloc((size_t)c.rp.dfly_hc_inter * 4);
            D2.d_emb = (bf16*)dmalloc((size_t)DFLY_QW * D * 2);
            D2.d_sel = (int*)dmalloc((size_t)DFLY_QW * DFLY_LDSL * 4);
            if (rank == 0) {
                D2.d_conf = (float*)dmalloc(8 * 4);
                DCK(cudaHostAlloc(&D2.h_conf, 8 * 4, cudaHostAllocPortable));
            }
        }
        // Warm up cuBLAS now so lazy cubin loads happen before VRAM pool sizing (strictly within decode slab)
        gemm_bf16(c.blas, c.w8_x1, D, c.head, D, c.x, D, std::min(E->o.chunk, MAXR), std::min(c.rp.vr, 256), D);
        if (E->eg_on && c.L[EG_LAYERS[0]].e_kv.bf) {
            gemm_bf16(c.blas, c.w8_x1, EG_DIM, c.L[EG_LAYERS[0]].e_kv.bf, EG_DIM, (float*)c.phase, (HC + 1) * D,
                      std::min(E->o.chunk, MAXR), (HC + 1) * D, EG_DIM);
        }
        sgemm(c.blas, c.x, D, c.x, D, c.ao, D, 1, std::min(E->o.chunk, 4), 64);
        DCK(cudaStreamSynchronize(c.st));
    });
    logf_("hy4-tp: non-expert weights & workspaces loaded in %.1f s\n", ms_since(t0) / 1e3);
    if (E->dfly_on) {
        const double df_gb = (double)g_vram_bytes[E->R[0].dev][MT_DFLY].load(std::memory_order_relaxed) / 1e9;
        logf_("hy4-tp: TP-sharded DFly2 drafter loaded across %d GPU(s) (%d layers, %d drafts, tau %.2f, %.2f GB/GPU, 0 mirrors)\n",
              ngpu, DFLY_NL, std::clamp(E->o.dspark_n, 1, DFLY_N), E->o.dspark_tau, df_gb);
    }

    // 6a. Load optional routing prior (expert_prior.bin) & decide VRAM pool sizing strategy:
    //   - All-VRAM mode: 100% of 41*512 experts fit in VRAM -> 0 host expert RAM.
    //   - Prior-split hybrid mode: pre-allocate c.dpool before Step 7 so static prior-pinned experts repack
    //     directly into VRAM (0 host RAM!) and only remaining ncold experts allocate compact pinned host RAM.
    //   - Uniform hybrid mode (no prior): load host arenas first, then size c.dpool cleanly from exact post-load free.
    double tp_res_gb = (fabs(E->o.reserve_gb - 0.6) < 1e-6) ? (E->graphs_on ? 0.45 : 0.25) : E->o.reserve_gb;
    if (const char* rs = getenv("HY4_RESERVE_GB"); rs && *rs) tp_res_gb = std::max(0.10, atof(rs));

    float prior_tbl[NL - 1][NE] = {};
    const bool no_prior = getenv("HY4_NO_PRIOR") && atoi(getenv("HY4_NO_PRIOR")) != 0;
    if (!no_prior) {
        std::string ppath = E->o.ckpt + "/expert_prior.bin";
        if (const char* pe = getenv("HY4_EXPERT_PRIOR"); pe && *pe) ppath = pe;
        E->has_prior = load_expert_prior(ppath, prior_tbl);
        if (E->has_prior) logf_("hy4-tp: loaded routing prior %s\n", ppath.c_str());
    }
    float static_frac = E->has_prior ? 0.40f : 0.0f;
    if (const char* sf = getenv("HY4_STATIC_FRAC"); sf && *sf)
        static_frac = std::clamp((float)atof(sf), 0.0f, 0.95f);
    if (!E->has_prior) static_frac = 0.0f;
    const bool want_pfs = !(getenv("HY4_NO_PFS") && atoi(getenv("HY4_NO_PFS")) != 0);

    bool dpool_prealloc = false;
    {
        const char* lce = getenv("HY4_LOAD_CHE");
        const int load_ch = std::max(1, (lce && *lce) ? atoi(lce) : 8);
        const size_t delta_xik = E->xik_vmm_on ? (E->x_ik_cap_bytes - E->x_ik_base_bytes) : 0;
        const size_t delta_kvw = E->kv_vmm_on ? (E->kvw_cap_bytes - E->kvw_base_bytes) : 0;
        int n_dsa_total = 0;
        for (int l = 0; l < NL; l++) if (is_dsa(l)) n_dsa_total++;
        bool fits_all = (E->o.dyn != 0);
        std::vector<size_t> avail_pre(ngpu, 0);
        int min_pre_slots = (NL - 1) * NE;
        for (int r = 0; r < ngpu; r++) {
            DCK(cudaSetDevice(E->R[r].dev));
            size_t free_b = 0, tot_b = 0;
            DCK(cudaMemGetInfo(&free_b, &tot_b));
            const size_t slb = E->R[r].rp.sl_bytes;
            const size_t load_need = (size_t)(2 * load_ch + 2) * slb + (size_t)64 * 1024 * 1024;
            const size_t mmu_est = std::max(load_need, (size_t)(NL - 1) * (size_t)NE * slb / 384);
            const size_t reserve_all = std::max(load_need, (size_t)(tp_res_gb * 1e9));
            const size_t vmm_need = (size_t)E->R[r].owned_dsa_n * delta_xik + (size_t)n_dsa_total * delta_kvw;
            const size_t need_all = (size_t)(NL - 1) * (size_t)NE * slb + E->R[r].pf_ws_bytes + vmm_need + reserve_all;
            if (free_b < need_all) fits_all = false;
            const size_t reserve_hyb = (size_t)(tp_res_gb * 1e9) + mmu_est;
            avail_pre[r] = free_b > reserve_hyb ? free_b - reserve_hyb : 0;
            const int sr = E->o.dyn ? (int)std::min<size_t>((size_t)(NL - 1) * NE, avail_pre[r] / slb) : 0;
            min_pre_slots = std::min(min_pre_slots, sr);
        }
        E->all_vram = fits_all;
        if (E->all_vram) {
            plan_dpool_layout(E, (NL - 1) * NE, (NL - 1) * NE, 0, false, prior_tbl, 0.f, false);
            dpool_prealloc = true;
            E->pool.run([&](int rank) {
                RankState& c = E->R[rank];
                tl_mtag = MT_WS;
                c.pf_ws_perm = (char*)dmalloc(c.pf_ws_bytes);
                tl_mtag = MT_POOL;
                c.dpool_bytes = (size_t)E->total_pool_slots * c.rp.sl_bytes;
                c.dpool = (uint8_t*)dmalloc(c.dpool_bytes);
            });
            logf_("hy4-tp: synchronized Q8 VRAM pool = %d/%d slots/layer (100.0%% resident -- 0 GiB host expert RAM!)\n",
                  NE, NE);
        } else if (E->o.dyn && E->has_prior && static_frac > 0.f && min_pre_slots > 0) {
            setup_hybrid_pool_and_ws(E, avail_pre, true, prior_tbl, static_frac, want_pfs);
            dpool_prealloc = true;
        }
    }

    // 7. Parallel N-GPU sliced Q8 routed expert load (layer-synchronized to read NVMe once!)
    {
        auto tx0 = clk::now();
        g_xg_charged.store(0, std::memory_order_relaxed);
        const int th_per_rank = std::max(1, E->plan.hw_threads / ngpu);
        const bool drop_off = getenv("HY4_NODROPCACHE") != nullptr;
        E->pool.run([&](int rank) {
            RankState& c = E->R[rank];
            tl_xg_touch_threads = th_per_rank;
            XAlloc al{};
            al.device_groups = xg_dev_groups;
            al.host_groups = xg_host_groups;
            al.device_buf = xg_dev_buf;
            al.host_buf = xg_host_buf;
            al.charge_host = xg_charge;
            al.release_bufs = xg_release;
            al.device = c.dev;
            al.cold_slab = true;

            for (int l = 1; l < NL; l++) {
                const std::string pre = "model.layers." + std::to_string(l) + ".";
                RankLayer& W = c.L[l];
                const DynLayer& D_ = E->dyn[l];
                if (E->all_vram) {
                    char* direct = (char*)(c.dpool + (size_t)(l - 1) * (size_t)NE * c.rp.sl_bytes);
                    xload_slice_slabs(st, al, pre, c.rp.e_g0, c.rp.e_ng, W.h_arena, W.d_arena, direct, th_per_rank, c.st);
                    DCK(cudaMemcpy(W.d_dslot, D_.h_dslot.data(), NE * 4, cudaMemcpyHostToDevice));
                } else if (dpool_prealloc && D_.n_static > 0) {
                    xload_slice_slabs(st, al, pre, c.rp.e_g0, c.rp.e_ng, W.h_arena, W.d_arena,
                                      (char*)c.dpool, th_per_rank, c.st,
                                      D_.h_dslot.data(), D_.h_cold_idx.data(), D_.ncold);
                    DCK(cudaMemcpy(W.d_dslot, D_.h_dslot.data(), NE * 4, cudaMemcpyHostToDevice));
                    tl_mtag = MT_WS;
                    W.d_cold_idx = (int*)dmalloc(NE * 4);
                    DCK(cudaMemcpy(W.d_cold_idx, D_.h_cold_idx.data(), NE * 4, cudaMemcpyHostToDevice));
                } else {
                    xload_slice_slabs(st, al, pre, c.rp.e_g0, c.rp.e_ng, W.h_arena, W.d_arena, nullptr, th_per_rank, c.st);
                }
                E->comm.load_bar.wait();
                if (rank == 0) {
                    if (!drop_off) st.drop_prefix(pre, {"engram"});
                    if (l == 1 || l % 10 == 0 || l == NL - 1) {
                        logf_("hy4-tp: experts layer %d/%d loaded (%.1f s, MemAvail %.1f GiB)\n",
                              l, NL - 1, ms_since(tx0) / 1e3, mem_avail_gib());
                    }
                }
                E->comm.load_bar.wait();
            }
        });
        E->host_expert_bytes = g_xg_charged.load(std::memory_order_relaxed);
        logf_("hy4-tp: all %d MoE layers loaded in %.1f s (host expert RAM %.2f GiB, total startup %.1f s)\n",
              NL - 1, ms_since(tx0) / 1e3, E->host_expert_bytes / 1073741824.0, ms_since(t0) / 1e3);
    }

    // 6b. Hybrid mode without static pre-alloc: measure exact post-load free VRAM and allocate c.dpool
    {
        if (!dpool_prealloc && !E->all_vram) {
            std::vector<size_t> avail_post(ngpu, 0);
            for (int r = 0; r < ngpu; r++) {
                DCK(cudaSetDevice(E->R[r].dev));
                size_t free_b = 0, tot_b = 0;
                DCK(cudaMemGetInfo(&free_b, &tot_b));
                const size_t reserve = (size_t)(tp_res_gb * 1e9);
                avail_post[r] = free_b > reserve ? free_b - reserve : 0;
                const int sr = E->o.dyn ? (int)std::min<size_t>((size_t)(NL - 1) * NE, avail_post[r] / E->R[r].rp.sl_bytes) : 0;
                logf_("  rank %d (dev %d): post-load free %.2f / %.2f GB -> up to %d slots (%.1f/layer, %.2f MB/slot)\n",
                      r, E->R[r].dev, free_b / 1e9, tot_b / 1e9, sr, (double)sr / (NL - 1), E->R[r].rp.sl_bytes / 1e6);
            }
            setup_hybrid_pool_and_ws(E, avail_post, E->has_prior, prior_tbl, 0.f, want_pfs);
        }
        if (!E->all_vram) {
            size_t min_post_free = (size_t)-1;
            for (int r = 0; r < ngpu; r++) {
                DCK(cudaSetDevice(E->R[r].dev));
                size_t fb = 0, tb = 0;
                DCK(cudaMemGetInfo(&fb, &tb));
                min_post_free = std::min(min_post_free, fb);
            }
            int st_tot = 0, mn_s = NE, mx_s = 0, mn_st = NE, mx_st = 0;
            double est_hit = 0.0;
            for (int l = 1; l < NL; l++) {
                const DynLayer& D_ = E->dyn[l];
                st_tot += D_.n_static;
                mn_s = std::min(mn_s, D_.nslots);
                mx_s = std::max(mx_s, D_.nslots);
                mn_st = std::min(mn_st, D_.n_static);
                mx_st = std::max(mx_st, D_.n_static);
                if (E->has_prior) {
                    for (int e = 0; e < NE; e++)
                        if (D_.h_dslot[e] >= 0) est_hit += prior_tbl[l - 1][e];
                }
            }
            const double avg_s = (double)E->total_pool_slots / (NL - 1);
            const int xik_loan_slots = E->max_pool_slots - E->min_pool_slots_1m;
            logf_("hy4-tp: unified Q8 VRAM pool = %d slots (avg %.1f/512 [min %d..max %d], %.1f%%) | "
                  "static=%d [%d..%d] base_dyn=%d borrow_pfs=%d (2x%d) borrow_ws=%d (%.0f MiB) xik_loan=%d | "
                  "post-pool free %.0f MiB (reserve %.2f GB)\n",
                  E->total_pool_slots, avg_s, mn_s, mx_s, 100.0 * avg_s / NE,
                  st_tot, mn_st, mx_st, E->base_slots_total - st_tot, 2 * E->pfs_cap, E->pfs_cap,
                  E->pf_ws_slots, E->R[0].pf_ws_bytes / 1048576.0, xik_loan_slots,
                  min_post_free / 1048576.0, tp_res_gb);
            if (E->has_prior && st_tot > 0) {
                logf_("hy4-tp: static prior expected hit rate = %.2f%% (before dynamic LFU)\n",
                      100.0 * est_hit / ((NL - 1) * TOPK));
            }
        }
    }

    // 8. Optional Engram RAM preload (--engram-ram 1): multi-threaded 32 MiB pread() + page-cache eviction
    if (E->eg_on && E->o.engram_ram != 0) {
        size_t need = 0;
        for (int li = 0; li < EG_NL; li++) need += E->eg[li].tab_bytes + E->eg[li].tscale_bytes;
        const double avail = mem_avail_gib();
        const double need_gib = need / 1073741824.0;
        if (avail >= 0 && avail < need_gib + 4.0) {
            logf_("WARNING hy4-tp: --engram-ram 1 needs %.2f GiB (+4 GiB headroom), only %.2f GiB free -> keeping on disk\n",
                  need_gib, avail);
            // Fall back to disk-mode random-access hint
            for (int li = 0; li < EG_NL; li++) {
                EgShared& EG = E->eg[li];
                const uintptr_t a0 = (uintptr_t)EG.tab & ~(uintptr_t)4095;
                madvise((void*)a0, (size_t)((uintptr_t)EG.tab + EG.tab_bytes - a0), MADV_RANDOM);
                if (EG.tscale && EG.tscale_bytes) {
                    const uintptr_t s0 = (uintptr_t)EG.tscale & ~(uintptr_t)4095;
                    madvise((void*)s0, (size_t)((uintptr_t)EG.tscale + EG.tscale_bytes - s0), MADV_RANDOM);
                }
            }
        } else {
            auto te0 = clk::now();
            struct EgJob {
                char* dst;
                const void* src_mmap;
                int fd;
                size_t file_off;
                size_t nbytes;
            };
            std::map<std::string, int> open_fds;
            auto get_fd = [&](const void* ptr, size_t len, size_t* out_off) -> int {
                size_t off = 0;
                std::string path = st.file_of(ptr, &off);
                if (path.empty()) return -1;
                *out_off = off;
                auto it = open_fds.find(path);
                if (it != open_fds.end()) return it->second;
                int fd = ::open(path.c_str(), O_RDONLY);
                if (fd >= 0) {
                    posix_fadvise(fd, (off_t)off, (off_t)len, POSIX_FADV_SEQUENTIAL);
                    open_fds[path] = fd;
                }
                return fd;
            };

            std::vector<EgJob> jobs;
            std::vector<std::pair<const void*, size_t>> src_mmaps;
            constexpr size_t EG_CHUNK = 32ULL << 20;  // 32 MiB stripes
            auto enqueue_copy = [&](char* dst, const void* src, size_t bytes) {
                src_mmaps.push_back({src, bytes});
                size_t foff = 0;
                int fd = get_fd(src, bytes, &foff);
                for (size_t off = 0; off < bytes; off += EG_CHUNK) {
                    const size_t n = std::min(EG_CHUNK, bytes - off);
                    jobs.push_back({dst + off, (const char*)src + off, fd, foff + off, n});
                }
            };

            for (int li = 0; li < EG_NL; li++) {
                EgShared& EG = E->eg[li];
                EG.h_ram = mmap(nullptr, EG.tab_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                DCHECK(EG.h_ram != MAP_FAILED, "engram RAM mmap failed");
                madvise(EG.h_ram, EG.tab_bytes, MADV_HUGEPAGE);
                maybe_numa_interleave(EG.h_ram, EG.tab_bytes);
                enqueue_copy((char*)EG.h_ram, EG.tab, EG.tab_bytes);
                if (EG.tscale && EG.tscale_bytes) {
                    EG.h_sram = (bf16*)mmap(nullptr, EG.tscale_bytes, PROT_READ | PROT_WRITE,
                                            MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                    DCHECK(EG.h_sram != MAP_FAILED, "engram scale RAM mmap failed");
                    madvise(EG.h_sram, EG.tscale_bytes, MADV_HUGEPAGE);
                    maybe_numa_interleave(EG.h_sram, EG.tscale_bytes);
                    enqueue_copy((char*)EG.h_sram, EG.tscale, EG.tscale_bytes);
                }
            }

            int ncpu = (int)std::thread::hardware_concurrency();
            int nw = std::clamp(ncpu / 2, 4, 16);
            if (const char* s = getenv("HY4_ENGRAM_THREADS"); s && *s) nw = std::clamp(atoi(s), 1, 32);
            nw = std::min(nw, std::max(1, (int)jobs.size()));

            std::atomic<size_t> next_job{0};
            std::atomic<int> io_err{0};
            std::vector<std::thread> ths;
            ths.reserve(nw);
            for (int t = 0; t < nw; t++) {
                ths.emplace_back([&] {
                    for (;;) {
                        const size_t ji = next_job.fetch_add(1, std::memory_order_relaxed);
                        if (ji >= jobs.size()) break;
                        const EgJob& j = jobs[ji];
                        if (j.fd >= 0) {
                            size_t done = 0;
                            while (done < j.nbytes) {
                                ssize_t r = ::pread(j.fd, j.dst + done, j.nbytes - done, (off_t)(j.file_off + done));
                                if (r < 0) {
                                    if (errno == EINTR) continue;
                                    io_err.store(errno, std::memory_order_relaxed);
                                    memcpy(j.dst + done, (const char*)j.src_mmap + done, j.nbytes - done);
                                    break;
                                }
                                if (r == 0) {
                                    memcpy(j.dst + done, (const char*)j.src_mmap + done, j.nbytes - done);
                                    break;
                                }
                                done += (size_t)r;
                            }
                            posix_fadvise(j.fd, (off_t)j.file_off, (off_t)j.nbytes, POSIX_FADV_DONTNEED);
                        } else {
                            memcpy(j.dst, j.src_mmap, j.nbytes);
                        }
                    }
                });
            }
            for (auto& th : ths) th.join();
            for (auto& kv : open_fds) {
                posix_fadvise(kv.second, 0, 0, POSIX_FADV_DONTNEED);
                ::close(kv.second);
            }
            for (auto& sm : src_mmaps) {
                const uintptr_t a0 = (uintptr_t)sm.first & ~(uintptr_t)4095;
                madvise((void*)a0, (size_t)((uintptr_t)sm.first + sm.second - a0), MADV_DONTNEED);
            }

            for (int li = 0; li < EG_NL; li++) {
                EgShared& EG = E->eg[li];
                EG.tab = EG.h_ram;
                if (EG.h_sram) {
                    EG.tscale = EG.h_sram;
                    EG.use_scale = true;
                }
            }
            E->host_engram_bytes = need;
            const double sec = ms_since(te0) / 1e3;
            logf_("hy4-tp: Engram tables preloaded into host RAM (%.2f GiB in %.1f s, %.0f MB/s, %d threads%s)\n",
                  need_gib, sec, (need / 1048576.0) / std::max(0.01, sec), nw,
                  io_err.load() ? ", fallback-memcpy" : "");
        }
    }

    // 9. [hy4-w4b] Hybrid AVX2 CPU cold-expert MoE lane + topology-aware core pinning
    //    Initialized AFTER startup expert load & Engram preload so disk loading uses all host vCPUs.
    {
        // Precedence: explicit --cpu-lane 0|1 CLI flag > HY4_CPU_LANE env > auto (-1).
        int lane_mode = E->o.cpu_lane;  // -1 = auto, 0 = off, 1 = on
        if (lane_mode < 0) {
            if (const char* s = getenv("HY4_CPU_LANE"); s && *s) {
                if (strcmp(s, "auto") == 0 || strcmp(s, "AUTO") == 0) lane_mode = -1;
                else lane_mode = (atoi(s) != 0) ? 1 : 0;
            }
        }
        const double avg_vram_frac = E->all_vram ? 1.0 : ((double)E->total_pool_slots / ((double)(NL - 1) * (double)NE));
        const bool has_avx2 = cpu_has_avx2_fma_f16c();
        bool want_lane = false;
        const char* off_reason = nullptr;
        if (E->all_vram) {
            want_lane = false;
            off_reason = "all experts in VRAM";
        } else if (lane_mode == 0) {
            want_lane = false;
            off_reason = "disabled (--cpu-lane 0 / HY4_CPU_LANE=0)";
        } else if (!has_avx2) {
            want_lane = false;
            off_reason = "CPU lacks AVX2+FMA+F16C (GPU-only fallback)";
        } else if (lane_mode < 0 && ngpu >= 8 && avg_vram_frac >= 0.75) {
            // On 8x-10x 24 GB rigs (~78-86% VRAM resident, tiny 0.6-1.2 MB/GPU slices across 8-10 PCIe links),
            // auto-disabling CPU offload avoids 41 per-layer host syncs/pass; --cpu-lane 1 / HY4_CPU_LANE=1 forces ON.
            want_lane = false;
            off_reason = "auto-OFF (TP>=8 with >=75% experts in VRAM; pass --cpu-lane 1 or HY4_CPU_LANE=1 to force)";
        } else {
            want_lane = true;
        }

        // os_res < 0 selects automatic reservation from physical core count P (4 if P>=28, 2 if P>=12, else 1).
        int os_res = -1;
        if (const char* s = getenv("HY4_OS_CPUS"); s && *s) os_res = std::max(0, atoi(s));
        else if (const char* s2 = getenv("HY4_OS_CORES"); s2 && *s2) os_res = std::max(0, atoi(s2));
        int req_th = E->o.cpu_threads;
        if (const char* s = getenv("HY4_CPU_THREADS"); s && *s) req_th = std::max(0, atoi(s));
        E->cpu_map = build_cpu_core_map(ngpu, req_th, os_res);
        const int n_lane = (int)E->cpu_map.lane_cpus.size();
        const bool hi_tier = (n_lane >= Engine::CPU_LANE_HI_THREADS);
        E->cpu_pct_r1 = hi_tier ? Engine::CPU_PCT_R1_HI : Engine::CPU_PCT_R1_STD;
        E->cpu_pct_batch = hi_tier ? Engine::CPU_PCT_BATCH_HI : Engine::CPU_PCT_BATCH_STD;

        bool r1_env = false, batch_env = false;
        if (const char* s = getenv("HY4_CPU_PCT_R1"); s && *s) {
            E->cpu_pct_r1 = std::clamp(atoi(s), 0, 100);
            r1_env = true;
        }
        if (const char* s = getenv("HY4_CPU_PCT_BATCH"); s && *s) {
            E->cpu_pct_batch = std::clamp(atoi(s), 0, 100);
            batch_env = true;
        }
        if (const char* s = getenv("HY4_CPU_MAX_CNT_R1"); s && *s) E->cpu_max_cnt_r1 = std::clamp(atoi(s), 0, MAXR);
        if (const char* s = getenv("HY4_CPU_MAX_CNT_BATCH"); s && *s) E->cpu_max_cnt_batch = std::clamp(atoi(s), 0, MAXR);

        if (want_lane && !E->all_vram && n_lane >= 2 &&
            (E->cpu_pct_r1 > 0 || E->cpu_pct_batch > 0)) {
            int max_inter_r = 128;
            for (int r = 0; r < ngpu; r++) max_inter_r = std::max(max_inter_r, E->R[r].rp.e_inter);
            for (int l = 1; l < NL; l++) {
                const int* cidx = (E->dyn[l].n_static > 0) ? E->dyn[l].h_cold_idx.data() : nullptr;
                for (int r = 0; r < ngpu; r++) {
                    const RankState& cr = E->R[r];
                    E->cpu_slices[l][r] = CpuSliceView{
                        cr.L[l].h_arena, cidx, cr.rp.e_ng, cr.rp.e_inter, cr.rp.sl_bytes,
                        cr.rp.sl_gu_s, cr.rp.sl_dn_q, cr.rp.sl_dn_s
                    };
                }
            }
            const int def_spin = E->cpu_map.tp_lane_shared ? 0 : 3000;
            E->cpu_lane.init(E->cpu_map.lane_cpus, ngpu, max_inter_r, def_spin);
            E->pool.pin_workers(E->cpu_map.tp_cpus);
            E->cpu_lane_on = E->cpu_lane.active();
            auto fmt_cpus = [](const std::vector<int>& v) {
                std::string s;
                for (size_t i = 0; i < v.size(); i++) {
                    if (i) s += ',';
                    s += std::to_string(v[i]);
                }
                return s;
            };
            const char* pct_src = (r1_env && batch_env)
                                      ? "env"
                                      : ((r1_env || batch_env)
                                             ? (hi_tier ? "auto:>=14th+env" : "auto:<14th+env")
                                             : (hi_tier ? "auto:>=14th" : "auto:<14th"));
            char topo_buf[160];
            if (E->cpu_map.hybrid_intel) {
                snprintf(topo_buf, sizeof(topo_buf), "hybrid %dP+%dE%s",
                         E->cpu_map.p_cores, E->cpu_map.e_cores, E->cpu_map.compact_tp ? ", compact-tp" : "");
            } else if (E->cpu_map.l3_domains > 0) {
                snprintf(topo_buf, sizeof(topo_buf), "%dP/%dsock/%dL3%s",
                         E->cpu_map.phys_cores, E->cpu_map.sockets, E->cpu_map.l3_domains,
                         E->cpu_map.compact_tp ? ", compact-tp" : "");
            } else {
                snprintf(topo_buf, sizeof(topo_buf), "%dP/stride8-vm%s",
                         E->cpu_map.phys_cores, E->cpu_map.compact_tp ? ", compact-tp" : "");
            }
            logf_("hy4-tp: CPU cold-expert lane ON (%d AVX2 %s threads, %s, spin=%dus, r1=%d%% batch=%d%% [%s]) | CPUs os=[%s] tp=[%s] lane=[%s]\n",
                  E->cpu_lane.num_threads(), E->cpu_lane.use_fp32() ? "FP32" : "INT16",
                  topo_buf, E->cpu_lane.spin_us(), E->cpu_pct_r1, E->cpu_pct_batch, pct_src,
                  fmt_cpus(E->cpu_map.os_cpus).c_str(),
                  fmt_cpus(E->cpu_map.tp_cpus).c_str(),
                  fmt_cpus(E->cpu_map.lane_cpus).c_str());
        } else {
            if (!off_reason) off_reason = (n_lane < 2) ? "insufficient physical CPUs" : "cpu_pct=0";
            logf_("hy4-tp: CPU cold-expert lane OFF (%s)\n", off_reason);
        }
    }

    return E;
}

void print_memory(Engine* E) {
    if (!E) return;
    const int act_per_l = E->active_pool_slots / (NL - 1);
    const char* vmm_tag = (E->xik_vmm_on && E->kv_vmm_on) ? ", VMM x_ik+kvw"
                        : (E->xik_vmm_on ? ", VMM x_ik" : (E->kv_vmm_on ? ", VMM kvw" : ""));
    logf_("hy4-tp memory summary (TP=%d, %s, ctx=%d, kv=%s, Q8 slots=%d/%d per layer%s):\n",
          E->plan.ngpu, E->plan.p2p ? "P2P" : "no-P2P", E->o.maxctx,
          E->kv_in_ram ? "host-RAM" : "VRAM", act_per_l, NE, vmm_tag);
    for (int r = 0; r < E->plan.ngpu; r++) {
        const int dev = E->R[r].dev;
        DCK(cudaSetDevice(dev));
        size_t free_b = 0, tot_b = 0;
        DCK(cudaMemGetInfo(&free_b, &tot_b));
        double sum_gb = 0;
        std::string brk;
        for (int t = 0; t < NMTAG; t++) {
            const double gb = (double)g_vram_bytes[dev][t].load(std::memory_order_relaxed) / 1e9;
            sum_gb += gb;
            if (gb >= 0.01) {
                char buf[64];
                snprintf(buf, sizeof buf, "%s%s %.2f", brk.empty() ? "" : ", ", MTAG_NAME[t], gb);
                brk += buf;
            }
        }
        logf_("  rank %d (dev %d): allocated %.2f GB [%s], free %.2f / %.2f GB\n",
              r, dev, sum_gb, brk.c_str(), free_b / 1e9, tot_b / 1e9);
    }
    logf_("  host RAM: experts %.2f GiB, DSA KV %.2f GiB, Engram %.2f GiB (MemAvailable %.2f GiB)\n",
          E->host_expert_bytes / 1073741824.0, E->host_kv_bytes / 1073741824.0,
          E->host_engram_bytes / 1073741824.0, mem_avail_gib());
}

static void drop_dec_graphs(Engine* E) {
    if (!E) return;
    auto clear_slot = [](RankState::DecGraphSlot& g) {
        if (g.exec) {
            cudaGraphExecDestroy(g.exec);
            g.exec = nullptr;
        }
        g.n_ar = 0;
        g.state = 0;
    };
    for (int rank = 0; rank < E->plan.ngpu && rank < (int)E->R.size(); rank++) {
        RankState& c = E->R[rank];
        DCK(cudaSetDevice(c.dev));
        if (c.st) DCK(cudaStreamSynchronize(c.st));
        for (int l = 0; l < NL; l++)
            for (int r = 0; r < MAXR; r++) {
                clear_slot(c.g_layer_pre[l][r]);
                clear_slot(c.g_layer_post[l][r]);
                clear_slot(c.g_layer_mid[l][r]);
                clear_slot(c.g_layer_hot[l][r]);
                clear_slot(c.g_layer_end[l][r]);
            }
        for (int i = 0; i < DFLY_NL; i++) {
            clear_slot(c.g_dfly_pre[i]);
            clear_slot(c.g_dfly_post[i]);
        }
        for (int i = 0; i < DFLY_N; i++) clear_slot(c.g_dfly_hc[i]);
    }
    if (!E->R.empty()) DCK(cudaSetDevice(E->R[0].dev));
}

void destroy(Engine* E) {
    if (!E) return;
    const bool vlog = getenv("HY4_VRAM_LOG") && atoi(getenv("HY4_VRAM_LOG")) != 0;
    auto min_free_mib = [&]() -> double {
        size_t mf = (size_t)-1;
        for (int r = 0; r < E->plan.ngpu && r < (int)E->R.size(); r++) {
            cudaSetDevice(E->R[r].dev);
            size_t fb = 0, tb = 0;
            if (cudaMemGetInfo(&fb, &tb) == cudaSuccess) mf = std::min(mf, fb);
        }
        return mf == (size_t)-1 ? 0.0 : mf / 1048576.0;
    };
    double free_pre_drop = vlog ? min_free_mib() : 0.0;
    dump_route_counts(E, false);
    drop_dec_graphs(E);
    if (vlog) {
        double free_post_drop = min_free_mib();
        logf_("hy4-tp: vram-log: min_free before drop_graphs=%.1f MiB, after drop_graphs=%.1f MiB (graphs=%.1f MiB)\n",
              free_pre_drop, free_post_drop, free_post_drop - free_pre_drop);
    }
    if (E->lk_passes > 0) {
        logf_("hy4-tp: prompt lookup: %ld passes, %ld drafts verified, %ld accepted (%.1f%%), %ld DFly2 drafts skipped\n",
              E->lk_passes, E->lk_verified, E->lk_accepted,
              E->lk_verified ? 100.0 * E->lk_accepted / E->lk_verified : 0.0, E->lk_dfly_skipped);
    }
    E->eg_async.stop();
    const int ngpu = E->plan.ngpu;
    E->pool.run([&](int rank) {
        RankState& c = E->R[rank];
        DCK(cudaSetDevice(c.dev));
        cudaDeviceSynchronize();
        for (int l = 0; l < NL; l++) {
            RankLayer& W = c.L[l];
            free_linw(W.a_wq_a);
            free_linw(W.a_wq_abs);
            free_linw(W.a_wkv_a);
            if (W.a_wv) cudaFree((void*)W.a_wv);
            free_linw(W.a_wgate);
            free_linw(W.a_wo);
            if (W.a_qnorm) cudaFree(W.a_qnorm);
            if (W.a_kvnorm) cudaFree(W.a_kvnorm);
            if (W.a_onorm) cudaFree(W.a_onorm);
            if (W.a_sink) cudaFree(W.a_sink);
            if (W.attn_norm) cudaFree(W.attn_norm);
            if (W.ffn_norm) cudaFree(W.ffn_norm);
            for (int i = 0; i < 2; i++) {
                if (W.hc_fn[i]) cudaFree(W.hc_fn[i]);
                if (W.hc_scale[i]) cudaFree(W.hc_scale[i]);
                if (W.hc_base[i]) cudaFree(W.hc_base[i]);
            }
            if (W.x_wq) cudaFree((void*)W.x_wq);
            if (W.x_wk_tok) cudaFree((void*)W.x_wk_tok);
            if (W.x_wproj) cudaFree((void*)W.x_wproj);
            if (W.x_knorm_tok) cudaFree(W.x_knorm_tok);
            if (W.x_knorm) cudaFree(W.x_knorm);
            if (W.x_kv) cudaFree(W.x_kv);
            if (W.x_kgate) cudaFree(W.x_kgate);
            if (W.x_ape) cudaFree(W.x_ape);
            if (W.x_ik_vmm.reserved > 0) vr_destroy(W.x_ik_vmm);
            else if (W.x_ik) cudaFree(W.x_ik);
            if (W.x_tail) cudaFree(W.x_tail);
            if (W.x_tail_snap) cudaFree(W.x_tail_snap);
            if (W.x_ver_sel) cudaFree(W.x_ver_sel);
            free_linw(W.m_d_gate);
            free_linw(W.m_d_up);
            free_linw(W.m_d_down);
            if (W.m_d_norm) cudaFree(W.m_d_norm);
            if (W.m_gate) cudaFree((void*)W.m_gate);
            if (W.m_gate_b) cudaFree(W.m_gate_b);
            free_linw(W.m_sh_gate);
            free_linw(W.m_sh_up);
            free_linw(W.m_sh_down);
            free_linw(W.m_xl_down);
            free_linw(W.m_xl_up);
            if (W.m_cnorm) cudaFree(W.m_cnorm);
            if (W.d_dslot) cudaFree(W.d_dslot);
            if (W.d_cold_idx) cudaFree(W.d_cold_idx);
            if (W.h_arena) host_free_mapped(W.h_arena);
            if (W.e_hnorm) cudaFree(W.e_hnorm);
            if (W.e_qk) cudaFree(W.e_qk);
            if (W.e_gamma) cudaFree(W.e_gamma);
            free_linw(W.e_kv);
            if (W.e_kvb) cudaFree(W.e_kvb);
            if (W.e_sc) cudaFree(W.e_sc);
            if (W.e_dstage) cudaFree(W.e_dstage);
            if (W.e_dsstage) cudaFree(W.e_dsstage);
            if (W.e_dlive) cudaFree(W.e_dlive);
            if (W.kvw_vmm.reserved > 0) vr_destroy(W.kvw_vmm);
            else if (W.kvw) cudaFree(W.kvw);
            if (c.ev_adm[l]) cudaEventDestroy(c.ev_adm[l]);
        }
        if (c.dpool_vmm.reserved > 0) vr_destroy(c.dpool_vmm);
        else if (c.dpool) cudaFree(c.dpool);
        {
            RankDFly& D2 = c.dfly;
            for (int i = 0; i < DFLY_NL; i++) {
                RankDFlyLayer& DL = D2.L[i];
                free_linw(DL.a_wq_a);
                free_linw(DL.a_wq_abs);
                free_linw(DL.a_wkv_a);
                if (DL.a_wv) cudaFree((void*)DL.a_wv);
                free_linw(DL.a_wgate);
                free_linw(DL.a_wo);
                if (DL.a_qnorm) cudaFree(DL.a_qnorm);
                if (DL.a_kvnorm) cudaFree(DL.a_kvnorm);
                if (DL.a_onorm) cudaFree(DL.a_onorm);
                if (DL.a_sink) cudaFree(DL.a_sink);
                if (DL.attn_norm) cudaFree(DL.attn_norm);
                if (DL.ffn_norm) cudaFree(DL.ffn_norm);
                free_linw(DL.m_d_gate);
                free_linw(DL.m_d_up);
                free_linw(DL.m_d_down);
            }
            if (D2.f_eh) cudaFree((void*)D2.f_eh);
            if (D2.f_enorm) cudaFree(D2.f_enorm);
            if (D2.f_hnorm) cudaFree(D2.f_hnorm);
            if (D2.f_gate) cudaFree(D2.f_gate);
            if (D2.final_norm) cudaFree(D2.final_norm);
            free_linw(D2.hc_gate);
            free_linw(D2.hc_up);
            free_linw(D2.hc_down);
            if (D2.hc_hnorm) cudaFree(D2.hc_hnorm);
            if (D2.hc_enorm) cudaFree(D2.hc_enorm);
            if (D2.conf_w) cudaFree(D2.conf_w);
            if (D2.conf_b) cudaFree(D2.conf_b);
            if (D2.h) cudaFree(D2.h);
            if (D2.x) cudaFree(D2.x);
            if (D2.ao) cudaFree(D2.ao);
            if (D2.qr) cudaFree(D2.qr);
            if (D2.mlp_gu) cudaFree(D2.mlp_gu);
            if (D2.mlp_act) cudaFree(D2.mlp_act);
            if (D2.comb) cudaFree(D2.comb);
            if (D2.target_h) cudaFree(D2.target_h);
            if (D2.corr) cudaFree(D2.corr);
            if (D2.hc_gu) cudaFree(D2.hc_gu);
            if (D2.hc_act) cudaFree(D2.hc_act);
            if (D2.d_emb) cudaFree(D2.d_emb);
            if (D2.d_sel) cudaFree(D2.d_sel);
            if (D2.d_conf) cudaFree(D2.d_conf);
            if (D2.h_conf) cudaFreeHost(D2.h_conf);
        }
        for (int i = 0; i < NST; i++) {
            if (c.st_rdy[i]) cudaEventDestroy(c.st_rdy[i]);
            if (c.st_free[i]) cudaEventDestroy(c.st_free[i]);
        }
        for (int i = 0; i < 2; i++) {
            if (c.pfs_rdy[i]) cudaEventDestroy(c.pfs_rdy[i]);
            if (c.pfs_free[i]) cudaEventDestroy(c.pfs_free[i]);
        }
        if (c.h_pf_jobs) cudaFreeHost(c.h_pf_jobs);
        if (c.head) cudaFree((void*)c.head);
        if (c.fnorm) cudaFree(c.fnorm);
        if (c.hc_head_fn) cudaFree(c.hc_head_fn);
        if (c.hc_head_base) cudaFree(c.hc_head_base);
        if (c.hc_head_scale) cudaFree(c.hc_head_scale);
        if (c.d_logits) cudaFree(c.d_logits);
        if (c.d_vpart) cudaFree(c.d_vpart);
        if (c.h_vpart) cudaFreeHost(c.h_vpart);
        if (c.d_tgt) cudaFree(c.d_tgt);
        if (c.d_spairs) cudaFree(c.d_spairs);
        if (c.h_spairs) cudaFreeHost(c.h_spairs);
        if (c.h_spairs_merged) cudaFreeHost(c.h_spairs_merged);
        if (c.d_spairs_all) cudaFree(c.d_spairs_all);
        if (c.d_tok) cudaFree(c.d_tok);
        if (rank == 0 && E->samp) cudaFree(E->samp);
        if (c.dec_ws_slab) cudaFree(c.dec_ws_slab);
        if (c.pf_ws_perm) cudaFree(c.pf_ws_perm);
        if (c.head_x) cudaFree(c.head_x);
        if (c.w8_x1) cudaFree(c.w8_x1);
        if (c.w8_x2) cudaFree(c.w8_x2);
        if (c.part) cudaFree(c.part);
        if (c.kv_stage) cudaFree(c.kv_stage);
        if (c.kv_ht_k) cudaFree(c.kv_ht_k);
        if (c.kv_ht_v) cudaFree(c.kv_ht_v);
        if (c.kv_uniq) cudaFree(c.kv_uniq);
        if (c.kv_sel) cudaFree(c.kv_sel);
        if (c.kv_stat) cudaFree(c.kv_stat);
        if (c.h_kv_stat) cudaFreeHost(c.h_kv_stat);
        if (c.q8.lat32) cudaFree(c.q8.lat32);
        if (c.q8.xl) cudaFree(c.q8.xl);
        if (c.q8.act) cudaFree(c.q8.act);
        if (c.q8.ychoice) cudaFree(c.q8.ychoice);
        if (c.q8.aol) cudaFree(c.q8.aol);
        if (c.q8.up) cudaFree(c.q8.up);
        if (c.q8.d_shg) cudaFree(c.q8.d_shg);
        if (c.q8.d_shy) cudaFree(c.q8.d_shy);
        if (c.q8.logits) cudaFree(c.q8.logits);
        if (c.q8.rids) cudaFree(c.q8.rids);
        if (c.q8.rw) cudaFree(c.q8.rw);
        if (c.q8.d_nuniq) cudaFree(c.q8.d_nuniq);
        if (c.q8.d_uexp) cudaFree(c.q8.d_uexp);
        if (c.q8.d_ucnt) cudaFree(c.q8.d_ucnt);
        if (c.q8.d_uchoice) cudaFree(c.q8.d_uchoice);
        if (c.q8.d_ucpu) cudaFree(c.q8.d_ucpu);
        if (c.q8.d_cpu_aol) cudaFree(c.q8.d_cpu_aol);
        for (int k = 0; k < 2; k++) {
            if (c.rope_inv[k]) cudaFree(c.rope_inv[k]);
        }
        if (c.ev_s0) cudaEventDestroy(c.ev_s0);
        if (c.ev_s1) cudaEventDestroy(c.ev_s1);
        if (c.ev_xl_ready) cudaEventDestroy(c.ev_xl_ready);
        if (c.ev_adm_cut) cudaEventDestroy(c.ev_adm_cut);
        for (int li = 0; li < EG_NL; li++)
            if (c.ev_eg[li]) cudaEventDestroy(c.ev_eg[li]);
        if (c.blas) cublasDestroy(c.blas);
        if (c.blas_ws) cudaFree(c.blas_ws);
        if (c.st) cudaStreamDestroy(c.st);
        if (c.st2) cudaStreamDestroy(c.st2);
        if (c.cp) cudaStreamDestroy(c.cp);
    });
    (void)ngpu;
    E->cpu_lane.destroy();
    E->comm.destroy();
    E->pool.destroy();
    for (int l = 0; l < NL; l++) {
        if (E->h_kvw[l]) host_free_mapped(E->h_kvw[l]);
        if (E->h_x_ik[l]) host_free_mapped(E->h_x_ik[l]);
    }
    for (int li = 0; li < EG_NL; li++) {
        if (E->eg[li].h_stage) cudaFreeHost(E->eg[li].h_stage);
        if (E->eg[li].h_sstage) cudaFreeHost(E->eg[li].h_sstage);
        if (E->eg[li].h_live) cudaFreeHost(E->eg[li].h_live);
        if (E->eg[li].h_ram) munmap(E->eg[li].h_ram, E->eg[li].tab_bytes);
        if (E->eg[li].h_sram) munmap(E->eg[li].h_sram, E->eg[li].tscale_bytes);
    }
    if (E->h_emb) cudaFreeHost(E->h_emb);
    if (E->h_rope3) cudaFreeHost(E->h_rope3);
    if (E->h_pids) cudaFreeHost(E->h_pids);
    if (E->h_rw) cudaFreeHost(E->h_rw);
    if (E->h_rows) cudaFreeHost(E->h_rows);
    if (E->h_wts) cudaFreeHost(E->h_wts);
    if (E->h_samp_tok) cudaFreeHost(E->h_samp_tok);
    if (E->h_emit) cudaFreeHost(E->h_emit);
    if (E->dfly_h_emb) cudaFreeHost(E->dfly_h_emb);
    for (int l = 1; l < NL; l++) {
        if (E->h_dec_rids[l]) cudaFreeHost(E->h_dec_rids[l]);
        if (E->h_dec_rw[l]) cudaFreeHost(E->h_dec_rw[l]);
    }
    if (E->h_cpu_xl) cudaFreeHost(E->h_cpu_xl);
    if (E->h_cpu_aol) cudaFreeHost(E->h_cpu_aol);
    delete E;
}

