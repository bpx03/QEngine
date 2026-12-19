// 27B engine (Engine: scheduler, slots, archive): DFlash2 drafter setup. Lines 6139-6384 of engine.cpp before the q27 split.
// Holds: dfl_init, dfl_free_host, use_block, dfl_bind, dfl_gap, dfl_bench.
// Piece of engine.cpp, included there at file scope in the old order; not a standalone file.
// ---------------------------------------------------------------- DFlash2 block drafter

void Engine::dfl_init(const std::string& model_dir, int req_ctx) {
    std::string d = env_str("QE_DRAFTER") ? env_str("QE_DRAFTER") : "auto";
    for (auto& c : d) c = (char)tolower((unsigned char)c);  // (review L6: as the server reads it)
    drafter_ = d == "mtp" ? 0 : d == "dflash2" ? 1 : 2;
    if (d != "mtp" && d != "dflash2" && d != "auto")
        fprintf(stderr, "qengine: QE_DRAFTER=%s unknown (mtp, dflash2, auto): auto\n", d.c_str());
    if (drafter_ == 0 || !has_mtp()) return;
    // the drafter checkpoint: QE_DFLASH (directory or file), else <model>/dflash2, else a sibling Qwen3.8-27B-DFlash2
    std::vector<std::string> cand;
    if (const char* e = env_str("QE_DFLASH")) cand.push_back(e);
    std::string md = model_dir;
    while (!md.empty() && md.back() == '/') md.pop_back();
    const std::string parent = md.substr(0, md.find_last_of('/') + 1);
    cand.push_back(md + "/dflash2");
    cand.push_back(parent + "Qwen3.8-27B-DFlash2");
    std::string file;
    for (const auto& c : cand) {
        for (const std::string& f : {c, c + "/model.safetensors"}) {
            struct stat sb;
            if (stat(f.c_str(), &sb) == 0 && S_ISREG(sb.st_mode)) { file = f; break; }
        }
        if (!file.empty()) break;
    }
    if (file.empty()) {
        printf("DFlash2 drafter: no checkpoint (QE_DFLASH, %s/dflash2 or %sQwen3.8-27B-DFlash2): MTP drafts\n", md.c_str(), parent.c_str());
        return;
    }
    // [q27-bdfl] QE_DF_BATCH = n: batched steps of up to n sequences draft with the block too (each needs its own ring)
    // default 2 on one card (1 card Swift: harness steady state c = 2 +8 %, c = 3 +6 %, c = 4 -5 %; real server, whole
    // replies: c = 2 +2.8 %, c = 3 -0.9 %); 0 (MTP in every batched step) with more cards until
    // measured there
    df_batch_ = std::max(0, env_int("QE_DF_BATCH", workers_.size() == 1 ? 2 : 0));
    int rings = std::max(1, env_int("QE_DF_RINGS", std::max(2, df_batch_ + 1)));
    size_t need = 0;
    dfl_st_.reset(new SafeTensors);
    bool dfl_bf16 = false;
    size_t dfl_tmp = 0;  // BF16 drafter: the extra peak while it is quantized (freed before the pool is planned)
    try {  // any checkpoint the loader does not expect: MTP, one line, never a stop (review M3)
        // [dfl-cfg] the drafter's config.json next to its weights (issue #36): tap layers, MLP size, RoPE base, norm eps,
        // mask token; none (the fetched W4A16 file): the 27B drafter's values; shapes our kernels do not take: refused
        const size_t sl = file.find_last_of('/');
        const std::string cdir = sl == std::string::npos ? "./" : file.substr(0, sl + 1);
        bool cfg_used = false;
        const std::string cwhy = Worker::dfl_config(cdir + "config.json", cfg_.layers, cfg_.hidden, cfg_.vocab, &dfl_cfg_, &cfg_used);
        if (!cwhy.empty()) throw std::runtime_error("drafter config not supported (" + cwhy + ")");
        // (review S2) the MLP split gives every card at least one 128-row group
        if (workers_.size() > 1 && env_int("QE_DF_TP", 1) != 0 && dfl_cfg_.inter / 128 < (int)workers_.size())
            throw std::runtime_error("intermediate_size " + std::to_string(dfl_cfg_.inter) + " is too small to split over " +
                                     std::to_string(workers_.size()) + " cards (QE_DF_TP=0 keeps it whole)");
        dfl_st_->open(file);
        const std::string why = Worker::dfl_schema(*dfl_st_, dfl_cfg_, cfg_.vocab);
        if (!why.empty()) throw std::runtime_error("not a DFlash2 drafter of the 27B's shape (" + why + ")");
        dfl_bf16 = !dfl_st_->has("fc.weight_packed");
        for (int l = 0; l < kDflLayers && !dfl_bf16; l++)
            for (const char* n : {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"})
                dfl_bf16 |= !dfl_st_->has("layers." + std::to_string(l) + "." + n + ".weight_packed");
        if (cfg_used || dfl_bf16) {
            const auto& c = dfl_cfg_;
            printf("DFlash2 drafter %s: %s, taps after layers %d %d %d %d %d, MLP %d, RoPE base %g, eps %g, mask token %d%s\n",
                   file.c_str(), cfg_used ? "settings from its config.json" : "no config.json (27B drafter settings)", c.taps[0], c.taps[1],
                   c.taps[2], c.taps[3], c.taps[4], c.inter, c.theta, c.eps, c.mask,
                   dfl_bf16 ? ", BF16 projections quantized to INT4 at load (RTN, as the MTP head)" : "");
        }
        need = Worker::dfl_weight_bytes(*dfl_st_, dfl_cfg_, (int)workers_.size(), &dfl_tmp) + rings * workers_[0]->dfl_ring_bytes();
    } catch (const std::exception& e) {
        printf("DFlash2 drafter %s: %s: MTP drafts\n", file.c_str(), e.what());
        fflush(stdout);
        dfl_st_.reset();
        return;
    }
    // memory (user 2026-11-12): auto loads the drafter next to MTP only when the requested context (one conversation)
    // and the requested slots still fit every card with it, counted as plan_slots counts them (review M5: slots from
    // QE_MAX_SEQS / QE_SLOTS, the region slack, the per-position buffers of a context past the native one); otherwise
    // MTP only, one line with the numbers and the --max-ctx that fits. dflash2 loads it whenever a 16K-token pool stays.
    int nslots = env_int("QE_MAX_SEQS", default_slots(workers_.size()));
    if (const char* e = env_str("QE_MAX_SEQS")) {
        std::string v(e);
        if (v.find(',') != std::string::npos) nslots = (int)std::count(v.begin(), v.end(), ',') + 1;
    }
    if (const char* e = env_str("QE_SLOTS")) {
        std::string v(e);
        nslots = (int)std::count(v.begin(), v.end(), ',') + 1;
    }
    nslots = std::max(1, nslots);
    // [dyn-slots-r45fix] (review M2) lazy slot state: the load backs one slot (plan_slots' fit charges one), so does this check
    const int nfixed = lazy_slots_want(nslots) ? 1 : nslots;
    std::vector<double> res(workers_.size(), 1.5);
    if (const char* e = env_str("QE_RESERVE_GB")) {
        std::stringstream ss(e);
        size_t r = 0;
        double last = 1.5;
        for (std::string x; std::getline(ss, x, ',') && r < res.size();) res[r++] = last = atof(x.c_str());
        for (; r < res.size(); r++) res[r] = last;
    }
    const long long req = std::min<long long>(req_ctx > 0 ? req_ctx : cfg_.max_pos, cfg_.max_pos);
    // [dyn-slots-r45fix] (user 2026-12-09) one card, auto, no --max-ctx (the server sets QE_CTX_AUTO=1): DFlash2 by default,
    // the context is the largest that fits next to it (as dflash2, with a 32K floor: below it MTP keeps the context); an
    // explicit --max-ctx above that fit serves MTP and the larger context (the line below says how to get DFlash2 back)
    const bool ctx_auto = drafter_ == 2 && workers_.size() == 1 && env_int("QE_CTX_AUTO", 0) != 0;
    const int dm = ctx_auto ? 1 : drafter_;  // (the memory check's mode)
    const long long dfloor = ctx_auto ? 32768 : 16384;
    const bool yarn = req > cfg_.native_ctx;
    long long fit_ctx = LLONG_MAX;  // the context that would fit next to the drafter at these slots (every card)
    int bad = -1;
    size_t bad_fr = 0, bad_keep = 0;
    // [q27-bdfl] review L2: the extra rings of batched block drafts never cost the drafter itself: without room for them
    // the check runs again with 2 rings and batched steps keep MTP (QE_DF_BATCH=0)
    for (int attempt = 0; attempt < 2; attempt++) {
    if (attempt == 1) {
        if (bad < 0 || rings <= 2 || env_set("QE_DF_RINGS")) break;
        need -= (size_t)(rings - 2) * workers_[0]->dfl_ring_bytes();
        rings = 2;
        bad = -1, fit_ctx = LLONG_MAX;
    }
    for (size_t r = 0; r < workers_.size(); r++) {
        Worker& w = *workers_[r];
        const size_t fr = w.free_bytes(), slack = w.region_slack();
        // (the 4-bit cache's prefill staging per position also at native contexts: re-review N2)
        const size_t per = w.slot_token_bytes() + (yarn ? w.ctx_bytes_per_pos((int)req) : w.kv4_stage_bytes_per_key()) +
                           (has_mtp() ? 4 * (size_t)(nslots + 1) : 0);
        const size_t base = (size_t)(res[r] * 1e9) +
                            (dm == 1 ? 0 : (size_t)(nfixed * (double)w.slot_fixed_bytes() * 1.05) + (yarn ? w.ctx_fixed_bytes((int)req) : 0));
        const size_t keep = base + (size_t)((dm == 1 ? dfloor : req + 1024) + slack) * per;
        const long long room = fr > need + base ? (long long)((fr - need - base) / per) - 1024 - (long long)slack : 0;
        fit_ctx = std::min(fit_ctx, room);
        if (fr < need + std::max(keep, dfl_tmp) && bad < 0) bad = (int)r, bad_fr = fr, bad_keep = keep;
    }
    if (attempt == 1 && bad < 0 && df_batch_ > 0) {
        printf("DFlash2 drafter: no room for %d context rings: 2 rings, batched steps draft with MTP (QE_DF_BATCH=0)\n", df_batch_ + 1);
        df_batch_ = 0;
    }
    }
    if (bad >= 0) {
        const long long k = std::max(0LL, fit_ctx) / 1024;
        char how[160];
        if (dm != 1 && k >= 8)
            snprintf(how, sizeof how, "--max-ctx <= %lldK%s or QE_DRAFTER=dflash2", k,
                     workers_.size() == 1 ? " (or no --max-ctx: the one-card default)" : "");
        else snprintf(how, sizeof how, nfixed < nslots ? "more free GPU memory or QE_DRAFTER=dflash2"  // (lazy: slots cost nothing at load)
                                                       : "fewer slots (QE_MAX_SEQS) or QE_DRAFTER=dflash2");
        printf("DFlash2 drafter not loaded (QE_DRAFTER=%s): GPU%d has %.2f GB free after the weights; the drafter needs %.2f GB and "
               "%s %.2f GB (%d slot state%s at load, %lld-token context, %.1f GB reserve): MTP drafts. For DFlash2: %s\n",
               drafter_ == 1 ? "dflash2" : "auto", workers_[bad]->device, bad_fr / 1e9, need / 1e9,
               dm == 1 ? (ctx_auto ? "a 32K-token pool" : "a 16K-token pool") : "the requested context and slots", bad_keep / 1e9,
               dm == 1 ? 1 : nfixed, dm == 1 || nfixed == 1 ? "" : "s", dm == 1 ? dfloor : req, res[bad],
               dm == 1 ? "more free GPU memory" : how);
        fflush(stdout);
        dfl_st_.reset();
        return;
    }
    dfl_req_ = dm == 2 ? (int)req : 0;
    if (ctx_auto)
        printf("DFlash2 drafter on (one card, no --max-ctx): the context is the largest that fits next to it (logged below); "
               "--max-ctx above that serves MTP with the larger context (up to the full pool), QE_DRAFTER=mtp too\n");
    const TensorInfo& pc = dfl_st_->get("candidate_selector.predecessor_codebook");
    const TensorInfo& sc = dfl_st_->get("candidate_selector.successor_codebook");
    dfl_cb_rows_ = (int)pc.shape[0];
    const double cb_gb = (double)(pc.nbytes + sc.nbytes) / 1e9;  // (pc / sc point into dfl_st_, reset below)
    // pinned codebooks (2 x 127 MB): a host-RAM shortage is MTP, not a stop (review L4)
    if (cudaHostAlloc(&dfl_pred_, pc.nbytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc(&dfl_succ_, sc.nbytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        (void)cudaGetLastError();
        printf("DFlash2 drafter not loaded: no pinned host memory for its codebooks (%.2f GB): MTP drafts\n", 2.0 * pc.nbytes / 1e9);
        fflush(stdout);
        dfl_free_host();
        dfl_st_.reset();
        return;
    }
    memcpy(dfl_pred_, pc.data, pc.nbytes);
    memcpy(dfl_succ_, sc.data, sc.nbytes);
    std::vector<char> ok(workers_.size(), 0);
    pool_->run([&](int r) { ok[r] = workers_[r]->dfl_load(*dfl_st_, dfl_cfg_, dfl_pred_, dfl_succ_, rings, dfl_cb_rows_); });
    dfl_st_.reset();  // weights uploaded, codebooks copied: the file mapping is not needed (review L4)
    if (std::count(ok.begin(), ok.end(), 1) != (long)ok.size()) {  // a card ran out of memory: every card drops it (review M4)
        pool_->run([&](int r) { workers_[r]->dfl_unload(); });
        dfl_free_host();
        printf("DFlash2 drafter not loaded: a card ran out of memory while loading it: MTP drafts\n");
        fflush(stdout);
        return;
    }
    drings_.assign(rings, DRing{});
    dfl_on_ = true;
    printf("DFlash2 drafter: %s, %s (codebooks %.2f GB pinned host memory)\n", file.c_str(),
           drafter_ == 1 ? "every single-sequence step (QE_DRAFTER=dflash2)" : df_batch_ > 0 ? "single-sequence steps and batched steps of <= QE_DF_BATCH sequences (QE_DRAFTER=auto)" : "single-sequence steps, MTP in batched steps (QE_DRAFTER=auto)",
           cb_gb);
    fflush(stdout);
}

void Engine::dfl_free_host() {
    if (dfl_pred_) cudaFreeHost(dfl_pred_);
    if (dfl_succ_) cudaFreeHost(dfl_succ_);
    dfl_pred_ = dfl_succ_ = nullptr;
}

bool Engine::use_block(int slot) const {
    return dfl_on_ && drafter_ != 0 && k_ > 0 && !seqs_.at(slot).constrained;
}

void Engine::dfl_bind(int slot, bool keep, int from) {
    if ((int)dring_of_.size() < (int)seqs_.size()) dring_of_.resize(seqs_.size(), -1);
    int r = dring_of_[slot];
    bool fresh = false;
    if (r < 0) {
        // free ring first, then the least recently used one whose owner has no prompt in flight (review L8), then any
        auto rank = [&](int i) { const int o = drings_[i].owner; return o < 0 ? 0 : pf_of(o) ? 2 : 1; };
        r = 0;
        for (int i = 1; i < (int)drings_.size(); i++)
            if (rank(i) != rank(r) ? rank(i) < rank(r) : drings_[i].used < drings_[r].used) r = i;
        if (drings_[r].owner >= 0) dring_of_[drings_[r].owner] = -1;
        drings_[r].owner = slot;
        dring_of_[slot] = r;
        fresh = true;
    }
    DRing& g = drings_[r];
    g.used = ++tick_;
    int inv = -1;
    if (fresh || !keep) inv = 0;
    else if (std::min(from, g.gap) < INT_MAX) inv = std::min(from, g.gap);
    g.gap = INT_MAX;
    if (inv >= 0) g.pinv = g.pinv < 0 ? inv : std::min(g.pinv, inv);
}

void Engine::dfl_gap(int slot, int pos) {
    if (slot < 0 || slot >= (int)dring_of_.size() || dring_of_[slot] < 0) return;
    DRing& g = drings_[dring_of_[slot]];
    g.gap = std::min(g.gap, pos);
}

double Engine::dfl_bench(int iters) {
    if (!dfl_on_) return -1;
    finish();
    std::vector<double> ms(workers_.size());
    pool_->run([&](int r) { ms[r] = workers_[r]->dfl_bench(iters); });
    return *std::max_element(ms.begin(), ms.end());
}
