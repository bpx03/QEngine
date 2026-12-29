// 27B engine (Engine: scheduler, slots, archive): setup and teardown. Lines 39-687 of engine.cpp before the q27 split.
// Holds: df_plain, GpuPool, Engine::Engine (workers, load, pool, slots, DFlash2, archive), Engine::~Engine.
// Piece of engine.cpp, included there at file scope in the old order; not a standalone file.
// [q27-plain] block steps that verify drafter drafts take the graph without the IF node (QE_DF_PLAIN=0: off). Only with
// the lookup on: without it the block graph has no conditional node, so a plain copy would be the same graph (review L4)
static bool df_plain(Worker& w) {
    static const bool on = env_int("QE_DF_PLAIN", 1) != 0;
    return on && w.lk_on();
}

GpuPool::GpuPool(const std::vector<int>& devices) : devices_(devices) {
    for (size_t i = 0; i < devices.size(); i++) threads_.emplace_back([this, i] { loop(i); });
}

GpuPool::~GpuPool() {
    {
        std::lock_guard<std::mutex> l(mu_);
        stop_ = true;
        gen_++;
    }
    cv_.notify_all();
    for (auto& t : threads_) t.join();
}

void GpuPool::loop(int rank) {
    CUDA_CHECK(cudaSetDevice(devices_[rank]));
    unsigned long seen = 0;
    while (true) {
        std::function<void(int)> job;
        {
            std::unique_lock<std::mutex> l(mu_);
            cv_.wait(l, [&] { return gen_ != seen; });
            seen = gen_;
            if (stop_) return;
            job = job_;
        }
        job(rank);
        {
            std::lock_guard<std::mutex> l(mu_);
            busy_ &= ~(1u << rank);
            if (--pending_ == 0) done_cv_.notify_all();
        }
    }
}

void GpuPool::run(const std::function<void(int)>& job) {
    // [q27-vision-lazy] one job's launches on all cards inside the driver gate (drv_gate.h; as Flash-Next's FE::run): the
    // server's vision encoder takes the gate (qe_drv_gate) around its launches, so with --vision (CUDA module loading
    // LAZY) a kernel module loaded at its first launch never meets this job's collectives spinning on a card
    qe_drv::Step gate;
    std::unique_lock<std::mutex> l(mu_);
    job_ = job;
    pending_ = threads_.size();
    busy_ = (1u << threads_.size()) - 1;
    gen_++;
    cv_.notify_all();
    // host-side diagnostics only (no kill: a job may legitimately be long, e.g. pinning the archive);
    // stuck device waits are ended by the collective watchdog (kernels/watchdog.cuh)
    for (int k = 1; !done_cv_.wait_for(l, std::chrono::seconds(60), [&] { return pending_ == 0; }); k++) {
        fprintf(stderr, "qengine: GPU job running for %d s, still busy:", 60 * k);
        for (size_t r = 0; r < threads_.size(); r++)
            if (busy_ & (1u << r)) fprintf(stderr, " GPU%d (rank %zu)", devices_[r], r);
        fprintf(stderr, "\n");
    }
}

Engine::Engine(const std::string& model_dir, const std::vector<int>& devices, int max_t,
               const std::vector<double>& split_weights) {
    req_ctx_ = max_t;
    auto t0 = std::chrono::steady_clock::now();
    model_dir_ = model_dir;
    cfg_ = Config::load(model_dir);
    {   // YaRN RoPE scaling (opt-in; model card: rope_type yarn, factor 4, original_max_position_embeddings 262144):
        // a context above the native one turns it on with factor context / native (1M: 4, 512K: 2), at most 4M;
        // QE_YARN=<factor> sets it (also at the native context), QE_YARN=0 keeps the native RoPE (positions above
        // native_ctx are then outside the trained range). Default: native RoPE, 262,144, bit-identical
        // A config.json with rope_type yarn (as the card describes) gives the factor like QE_YARN. plan_slots lowers a
        // derived factor to the context the KV pool holds (yarn_auto_)
        const int nat = cfg_.native_ctx;
        double f = 0;
        if (max_t > nat) {
            max_t = std::min(max_t, 4 * 1024 * 1024);
            f = (double)max_t / nat;
            yarn_auto_ = true;
        }
        if (cfg_.yarn_cfg > 0 && !env_set("QE_YARN")) {
            f = cfg_.yarn_cfg;
            yarn_auto_ = false;
            printf("config.json rope_type yarn: factor %.3f, original context %d\n", f, nat);
        }
        if (env_set("QE_YARN")) {
            f = env_double("QE_YARN", 0);
            yarn_auto_ = false;
        }
        cfg_.yarn = f > 1 ? f : 0;
        if (max_t > nat && cfg_.yarn > 0 && max_t > cfg_.yarn * nat) {
            const int was = max_t;
            max_t = (int)(cfg_.yarn * nat);
            printf("qengine: context %d lowered to %d (YaRN factor %.3f x %d)\n", was, max_t, cfg_.yarn, nat);
        }
        if (max_t > nat && cfg_.yarn == 0)
            fprintf(stderr, "qengine: context %d with QE_YARN off: positions above %d are outside the trained range\n", max_t, nat);
        cfg_.max_pos = std::max(nat, max_t);
    }
    // QE_STEER / QE_STEER_DIR (src/common/steer.h): validated first; a refused vector throws (qe_create returns null)
    steer_ = qsteer::steer_load_env(cfg_.hidden, cfg_.layers, model_dir, &steer_def_);
    if (steer_.size() > 4096) throw std::runtime_error("steering: more than 4096 vectors");
    if (!steer_.empty() && cfg_.layers > 64) throw std::runtime_error("steering: the cache key holds 6 bits per layer index");
    std::vector<double> weights = split_weights;
    if (weights.empty())
        if (const char* e = env_str("QE_SPLIT")) {  // relative per-GPU work, e.g. "1,1.04,0.98"
            std::stringstream ss(e);
            for (std::string x; std::getline(ss, x, ',');) weights.push_back(std::stod(x));
        }
    // QE_KV_SPLIT: position split of the kv heads (config.h KvSplit).
    // Unset / "auto" (default): GPU0's share of kv1 and GPU2's share of kv2 are chosen in plan_slots
    // from the free memory of the cards after the weights (every card's pool fills); "x,y": those
    // shares (0 < x, y < 1); "0": the old layout (kv1 / kv2 duplicated on two cards).
    // QE_KV_PERIOD: positions per ownership period (default 1024). Needs P2P between the cards
    // and 3 GPUs with 4 kv heads (else the old layout).
    {
        const char* e = env_str("QE_KV_SPLIT");
        if (env_set("QE_KV_PERIOD")) kvs_.period = std::max(64, env_int("QE_KV_PERIOD", kvs_.period) / 32 * 32);
        const bool can = devices.size() == 3 && cfg_.n_kv == 4;
        if (!e || !strcmp(e, "auto")) {
            kvs_auto_ = can;
            if (can) kvs_.a01 = kvs_.a12 = kvs_.to_a(0.4);  // placeholder until plan_slots
            else if (e) fprintf(stderr, "QE_KV_SPLIT: needs 3 GPUs and 4 kv heads, old layout\n");
        } else if (atof(e) > 0) {
            double x = 0, y = 0;
            if (sscanf(e, "%lf,%lf", &x, &y) < 2) y = x;
            if (can) {
                kvs_.a01 = kvs_.to_a(x);
                kvs_.a12 = kvs_.to_a(y);
            } else {
                fprintf(stderr, "QE_KV_SPLIT: needs 3 GPUs and 4 kv heads, old layout\n");
            }
        }
    }
    {   // the stats exchange lives in the batched fp8 attention path (one flag per launch): bf16
        // KV or a bf16 MTP cache (QE_KV_FP8=0 / QE_MTP_FP8=0) go through attention() per sequence
        const bool kv8 = env_int("QE_KV_FP8", 1) != 0;
        const bool mtp8 = kv8 && (env_int("QE_MTP_FP8", 1) != 0);
        if ((kvs_.on() || kvs_auto_) && !(kv8 && mtp8)) {
            fprintf(stderr, "QE_KV_SPLIT: needs fp8 KV and MTP caches (QE_KV_FP8=1, QE_MTP_FP8=1), old layout\n");
            kvs_ = KvSplit{kvs_.period, 0, 0};
            kvs_auto_ = false;
        }
    }
    plan_ = make_plan(cfg_, devices.size(), weights, kvs_);
    print_plan(cfg_, plan_);
    st_.open(model_dir + "/model.safetensors");
    // QE_MTP_FILE: another MTP head (e.g. a fine-tuned one), same tensor names
    const std::string mtp_file = env_str("QE_MTP_FILE") ? env_str("QE_MTP_FILE") : model_dir + "/model_mtp.safetensors";
    if (FILE* f = fopen(mtp_file.c_str(), "rb")) {
        fclose(f);
        mtp_st_.reset(new SafeTensors);
        mtp_st_->open(mtp_file);
    }
    CUDA_CHECK(cudaMallocHost(&emit_host_, 2 * 64 * 4));
    {  // GEMM tuning table: one per model (weights: path, sizes and times of the files)
        std::ostringstream fp;
        char rp[PATH_MAX];
        fp << (realpath(model_dir_.c_str(), rp) ? rp : model_dir_.c_str());
        for (const std::string& f : {model_dir_ + "/model.safetensors", mtp_file}) {
            struct stat stt;
            if (stat(f.c_str(), &stt) == 0) fp << "|" << f.substr(f.rfind('/') + 1) << ":" << stt.st_size << ":" << stt.st_mtime;
        }
        gemm_tune_set_model(fp.str());
    }
    if (env_set("QE_MTP_ADAPT")) adapt_ = env_int("QE_MTP_ADAPT", adapt_);
    if (const char* e = env_str("QE_SPEC_COST")) sscanf(e, "%lf,%lf", &cost0_, &cost1_);
    // checkpoint spacing of a prompt's prefill (state saved every QE_CKPT tokens, multiple of 256)
    if (env_set("QE_CKPT")) ckpt_every_ = std::max(256, env_int("QE_CKPT", ckpt_every_) / 256 * 256);
    // prompt-end state one token before the end when at least QE_END_CUT tokens or a new image are prefilled
    // (an identical prompt then reuses n-1 instead of falling back to a checkpoint); 0 = off
    if (env_set("QE_END_CUT")) end_cut_ = std::max(0, env_int("QE_END_CUT", end_cut_));
    // tail checkpoints: in the last QE_TAIL_CKPT tokens of a prompt, a checkpoint at chunk
    // boundaries at least kChunk apart (no extra passes): requests sharing everything but the
    // tail (RAG: one document, other chunks / questions) resume close to where they diverge
    if (env_set("QE_TAIL_CKPT")) tail_ckpt_ = std::max(0, env_int("QE_TAIL_CKPT", tail_ckpt_));
    // a prefill keeps at most QE_CKPT_KEEP of its periodic / tail checkpoints (older ones are
    // overwritten): a 200K prompt no longer flushes every other conversation's checkpoints
    if (env_set("QE_CKPT_KEEP")) ckpt_keep_ = std::max(1, env_int("QE_CKPT_KEEP", ckpt_keep_));

    // Embedding table in pinned host memory, read by every GPU over PCIe (one row per token).
    const TensorInfo& emb = st_.get("model.language_model.embed_tokens.weight");
    {  // out of host memory right after a crash (the previous process's memory is freed while its core is written):
        // retried for up to QE_PIN_WAIT_S (60) seconds, with the largest processes in the log
        static const int wait_s = env_int("QE_PIN_WAIT_S", 60);
        cudaError_t e = cudaHostAlloc(&embed_, emb.nbytes, cudaHostAllocMapped | cudaHostAllocPortable);
        for (int i = 0; e == cudaErrorMemoryAllocation && i < wait_s; i++) {
            cudaGetLastError();
            if (i == 0)
                fprintf(stderr, "qengine: pinning the embeddings (%.2f GB): out of host memory (MemAvailable %.1f GB); "
                                "retrying for up to %d s; largest processes: %s\n", emb.nbytes / 1e9,
                        qe_hostmem::available(true) / 1e9, wait_s, qe_hostmem::top_rss().c_str());
            sleep(1);
            e = cudaHostAlloc(&embed_, emb.nbytes, cudaHostAllocMapped | cudaHostAllocPortable);
        }
        CUDA_CHECK(e);
    }
#ifdef _WIN32
    {   // [win] the zero-copy paths (embeddings, the no-P2P all-reduce words in comm.cu, the drafter's buffers) pass
        // cudaHostAlloc'ed (Mapped | Portable) host pointers to kernels: valid only while each card maps them at the same
        // address. Registered memory does not under WDDM (CanUseHostPointerForRegisteredMem 0); checked once here.
        int cur = 0;
        CUDA_CHECK(cudaGetDevice(&cur));
        for (int d : devices) {
            CUDA_CHECK(cudaSetDevice(d));
            void* dp = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&dp, embed_, 0));
            CHECK(dp == embed_, "cudaHostAlloc'ed memory is not identity-mapped on device %d (host %p, device %p): "
                                "the zero-copy paths cannot run", d, embed_, dp);
        }
        CUDA_CHECK(cudaSetDevice(cur));
        printf("[win] cudaHostAlloc (mapped, portable) identity-mapped on %zu card(s): ok\n", devices.size()), fflush(stdout);
    }
#endif
    memcpy(embed_, emb.data, emb.nbytes);
    emb_bytes_ = emb.nbytes;

    comm_ = comm_create(devices.size(), kChunk * cfg_.hidden, cfg_.hidden);
    devs_ = devices;
    if (comm_enable_p2p(comm_, devices.data()))
        printf("P2P: peer access between all %zu GPUs (the paths: [comm] prefill transfers, [comm] decode collectives)\n", devices.size());
    // startup probe + prefill transfer path (QE_COMM=auto|p2p|ce|host): the copy-engine prefill all-reduce stays the
    // default; p2p = SM-store all-reduce; host (or auto when host staging is markedly faster than both peer paths,
    // e.g. GPUs on different NUMA nodes behind slow links): no peer access, every collective through host memory
    comm_.dcal_want = true;  // decode collectives: timed on real decode steps after the start-up (decode_calibrate)
    if (comm_select_path(comm_, devices.data(), "QE_COMM", false) == kXferHost && comm_.p2p) {
        comm_free_p2p(comm_, devices.data());
        printf("QE_COMM: collectives through pinned host memory (no peer access)\n");
    }
    if (kvs_.on() && !comm_.p2p) {  // the stats exchange needs peer access: fall back to the old layout
        fprintf(stderr, "QE_KV_SPLIT: no P2P between the GPUs, old KV layout\n");
        kvs_ = KvSplit{};
        kvs_auto_ = false;
        plan_ = make_plan(cfg_, devices.size(), weights, kvs_);
    }
    for (size_t r = 0; r < devices.size(); r++)
        workers_.emplace_back(new Worker(cfg_, plan_, r, devices[r], comm_));
    // MTP drafts only over the most frequent tokens (tools/draft_vocab.py ranking), split
    // across GPUs; QE_DRAFT_VOCAB=0 uses the full vocabulary; QE_TOKEN_RANK_FILE: the ranking file
    // (default <model_dir>/token_rank.bin; the server sets it to its cached download)
    {
        // [q27-acc-head] 98,304 (was 65,536): the DFlash2 block drafter reaches the full vocabulary's acceptance
        // (1 card Swift: sb3 3.080 -> 3.209 tok/step, 30-prompt mix 3.834 -> 3.909) for +0.04 ms per step.
        // [q27-vocab-mtp] (review q27_1card3 M2) the MTP draft head keeps the 65,536 most frequent (QE_MTP_VOCAB): with
        // 98,304 batched decode lost 1.4 % at c=8 (1 card, 537.0 -> 529.5 tok/s). Rows are kept in frequency order
        // (dealt round-robin to the cards), so the MTP head is the first rows of the same matrix: no second copy
        int nd = env_int("QE_DRAFT_VOCAB", 98304);
        int nm = env_int("QE_MTP_VOCAB", 65536);
        const std::string rank_file = env_str("QE_TOKEN_RANK_FILE") ? env_str("QE_TOKEN_RANK_FILE")
                                                                    : model_dir + "/token_rank.bin";
        FILE* f = fopen(rank_file.c_str(), "rb");
        if (f && nd > 0 && mtp_st_) {
            nd = std::min(nd, cfg_.vocab) / (16 * (int)devices.size()) * 16 * devices.size();
            std::vector<int> rank(nd);
            CHECK(fread(rank.data(), 4, nd, f) == (size_t)nd, "token_rank.bin");
            const int ng = devices.size();
            nm = nm <= 0 ? nd : std::min(nm, nd) / (16 * ng) * 16 * ng;
            for (int r = 0; r < ng; r++) {
                auto& ids = workers_[r]->draft_ids;
                ids.clear();
                for (int i = r; i < nd; i += ng) ids.push_back(rank[i]);  // frequency order: a prefix = the most frequent
                workers_[r]->draft_mtp_n = nm / ng;
            }
            printf("draft vocabulary: %d most frequent tokens (DFlash2 head), MTP drafts the first %d\n", nd, nm);
        }
        if (f) fclose(f);
    }
    pool_.reset(new GpuPool(devices));
    if (env_str("QE_LSA")) {  // LSA refusals before anything is allocated: one behaviour (off, the reason on stdout)
        std::string why;
        if (!comm_.p2p) why = "it needs peer access (P2P) between the GPUs";
        else if (devices.size() > 4) why = "it supports up to 4 GPUs";
        else if (cfg_.n_kv != 4 || cfg_.head_dim != 256) why = "it needs the Qwen3.8-27B attention shape";
        else if ([&] {  // each kv group's q heads counted on one card (each card rounds its group sums to bf16, as the
                        // reference): QE_KV_SPLIT=0 on 3 cards (q 8/8/8) or uneven QE_SPLIT weights split a group
                const int qpk = cfg_.n_q / cfg_.n_kv;
                std::vector<int> gcard(cfg_.n_kv, -1);
                for (size_t r = 0; r < plan_.size(); r++)
                    for (int j = 0; j < plan_[r].q_heads.size(); j++) {
                        const int h = plan_[r].q_heads.b + j;
                        bool own = true;  // (a q head on several cards is counted on the lowest rank)
                        for (size_t o = 0; o < r; o++)
                            if (h >= plan_[o].q_heads.b && h < plan_[o].q_heads.e) own = false;
                        if (!own) continue;
                        int& c = gcard[h / qpk];
                        if (c >= 0 && c != (int)r) return true;
                        c = (int)r;
                    }
                return false;
            }())
            why = "a kv group's q heads are split across cards in this plan (QE_KV_SPLIT=0 on 3 GPUs, uneven QE_SPLIT)";
        else
            try {  // the map, here (a malformed file is a refusal, never a throw on a worker thread)
                SafeTensors mp;
                mp.open(env_str("QE_LSA"));
                for (int i = 0; i < cfg_.layers; i++)
                    if (cfg_.is_full[i])
                        for (const char* w : {".W_Q_idx", ".W_K_idx"}) {
                            const TensorInfo& t = mp.get(std::to_string(i) + w);
                            if (t.dtype != "F32" || t.nbytes != (size_t)kLsaIn * kLsaDim * 4)
                                throw std::runtime_error("tensor " + std::to_string(i) + w + " is not fp32 [768, 64]");
                        }
            } catch (const std::exception& e) {
                why = std::string("map ") + env_str("QE_LSA") + ": " + e.what();
            }
        if (!why.empty())
            for (auto& w : workers_) w->lsa_refuse(why);
    }
    {  // load-time page cache (QE_LOAD_DROP: 1 on, 0 off, unset / auto: auto): a layer's file pages go once every card has
        // read its slice, so the files do not fill the page cache next to the pins. Auto: only when the host could not keep
        // the files cached next to what the engine pins (the archive and pinned prefixes as set, else their defaults of
        // 32 + 8 GiB, + 8 GiB for its buffers): on a large host the files stay cached as before (a restart reads them
        // from memory)
        const double GiB = (double)(1ull << 30), files = (double)st_.mapped_bytes(), avail = (double)qe_hostmem::available(true);
        const double pins = (std::max(0.0, env_double("QE_KV_ARCHIVE_GB", 32.0)) + std::max(0.0, env_double("QE_PREFIX_GB", 8.0)) + 8.0) * GiB;
        const double need = files + pins + (double)qe_hostmem::margin();
        const char* v = env_str("QE_LOAD_DROP");
        const bool forced = v && strcmp(v, "auto") != 0;
        const bool on = forced ? env_int("QE_LOAD_DROP", 0) != 0 : avail < need;
        g_load_drop27.begin((int)workers_.size(), on);
        if (forced)
            printf("load: model file pages %s (QE_LOAD_DROP=%s)\n", on ? "dropped layer by layer" : "kept in the page cache", v);
        else
            printf("load: model file pages %s (auto: MemAvailable %.1f GB %s %.1f GB of files + pinned archive and prefixes + "
                   "margin; QE_LOAD_DROP=0/1 sets it)\n", on ? "dropped layer by layer" : "kept in the page cache", avail / 1e9,
                   on ? "<" : ">=", need / 1e9);
        fflush(stdout);
    }
    {  // [q27-head4r] the verify head's bf16 rows (mapped pinned host memory, each card its vocabulary shard): every card or
        // none (review M5: a split would mix exact and INT8 values across the shards), and only when MemAvailable holds them
        // with the other pins in flight + 2 GB (review L5); else the INT8 head on every card, one line
        const int R = std::min(env_int("QE_HEAD4R", 16), kH4MaxR);
        if (R > 0) {
            size_t tot = 0;
            for (auto& w : workers_) tot += w->h4_pin_bytes();
            const char* why = nullptr;
            if (!qe_hostmem::pin_fits(qe_hostmem::available(true), tot, qe_hostmem::pin_untouched().load()))
                why = "MemAvailable does not hold";
            else
                for (auto& w : workers_)
                    if (!w->h4_pin()) {
                        why = "no pinned host memory for";
                        break;
                    }
            if (why) {
                for (auto& w : workers_) w->h4_unpin();
                printf("verify head: INT8 head on every card (%s the %.2f GB of bf16 rows the INT4 screen + exact rescore needs)\n",
                       why, tot / 1e9);
                fflush(stdout);
            }
            for (auto& w : workers_) w->h4_set(why ? 0 : R);
        }
    }
    pool_->run([&](int r) { workers_[r]->load(st_, mtp_st_.get(), embed_); });
    if (g_load_drop27.on()) printf("load: page cache of each layer dropped once loaded (%.1f GB of file ranges)\n", g_load_drop27.dropped() / 1e9), fflush(stdout);
    g_load_drop27.begin(0, false);
    // the load's staging buffers (their room goes to the slots / the pool); QE_VRAM_ADAPT=0: kept, as before (review L3)
    vram_adapt_ = env_int("QE_VRAM_ADAPT", 1) != 0;
    scratch_freed_.assign(workers_.size(), 0);
    if (vram_adapt_) pool_->run([&](int r) { scratch_freed_[r] = qe_release_load_scratch(); });
    dfl_init(model_dir, max_t);  // DFlash2 drafter: after the load scratch went (its memory check sees what the pool would get)
    // the stats exchange of a position-split head: each card writes into its peer's rows / flags
    for (size_t r = 0; r < workers_.size(); r++)
        for (int j = 0; j < plan_[r].kv_heads.size(); j++)
            if (plan_[r].kv_x[j] == 3) {
                const Worker& peer = *workers_[plan_[r].kv_peer[j]];
                workers_[r]->set_xchg_peer(j, peer.xchg_buf(), peer.xchg_flags());
                workers_[r]->set_xchg_peerH(j, peer.xchg_bufH(), peer.xchg_flagsH());  // (null without host candidates)
            }
    plan_slots(max_t);
    // snapshot store (pinned host, ~151 MB per entry on the 27B, all cards together): 4 per sequence slot, at least 32;
    // up to 8 per slot while they take at most 8 % of the host's RAM. A prefill takes about 5 states (periodic, tail,
    // divergence, end); with 32 entries 8 agent conversations dropped each other's last usable state before their next
    // turn and re-prefilled from the system prompt; with 4 per slot 16 conversations on 16 slots
    // still did (c16 light: 64 entries evicted on almost every save, 2.5-21.8K rows recomputed per 45 s window,
    // system-prompt fallbacks; 8 per slot: 0, [q27-snap-size])
    {
        size_t eb = 0;
        for (auto& w : workers_) eb += w->snapshot_bytes();
        const int ns = (int)seqs_.size();
        double ram = (double)qe_hostmem::total();  // (a cgroup limit is the host for this process, review try 5 M2)
        const qe_hostmem::CgroupMem cg = qe_hostmem::cgroup_mem();
        if (cg.limit > 0) ram = std::min(ram, cg.limit);
        const int by_ram = eb ? (int)std::min<size_t>(8 * ns, (size_t)(0.08 * ram) / eb) : 8 * ns;
        max_snaps_ = std::max(kSnapBase, std::max(4 * ns, by_ram));
        // pinned at start-up: the first kSnapBase and the rest up to the 8 % bound (review try 5 M1); past it (the 4 per slot
        // floor on a small host) only as the store fills, as before
        snap_eager_n_ = std::max(kSnapBase, std::min(max_snaps_, by_ram));
    }
    if (env_set("QE_SNAPSHOTS")) max_snaps_ = std::max(1, env_int("QE_SNAPSHOTS", max_snaps_));
    snap_eager_n_ = std::min(snap_eager_n_.load(), max_snaps_);
    // checkpoints keep max_snaps_/2 entries of their own (kv_snap_policy.h)
    snap_reserve0_ = max_snaps_ / 2;
    if (env_set("QE_SNAP_CKPT_RESERVE")) snap_reserve0_ = std::max(0, std::min(max_snaps_, env_int("QE_SNAP_CKPT_RESERVE", snap_reserve0_)));
    if (workers_[0]->lsa_on()) {  // LSA: who counts which q heads / kv positions in the index partials
        const int qpk = cfg_.n_q / cfg_.n_kv;
        int qcount = 0;
        std::vector<int> kwhole(cfg_.n_kv, 0), ksplit(cfg_.n_kv, 0);
        for (size_t r = 0; r < workers_.size(); r++) {
            LsaRoles R;
            const CardPlan& p = plan_[r];
            for (int j = 0; j < p.q_heads.size(); j++) {
                const int h = p.q_heads.b + j;
                size_t own = r;
                for (size_t o = 0; o < r; o++)
                    if (h >= plan_[o].q_heads.b && h < plan_[o].q_heads.e) own = std::min(own, o);
                if (own == r) R.qmask |= 1u << j, qcount++;
                R.qg[j] = h / qpk;
            }
            for (int j = 0; j < p.kv_heads.size(); j++) {
                const int g = p.kv_heads.b + j;
                R.kg[j] = g;
                if (!pm_full(p.kv_pm[j])) {
                    R.kcount[j] = 1;  // a position-split head: this card's share
                    ksplit[g]++;
                    continue;
                }
                bool lower = false;  // a whole head: the lowest-rank card holding it
                for (size_t o = 0; o < r; o++)
                    for (int jj = 0; jj < plan_[o].kv_heads.size(); jj++)
                        if (plan_[o].kv_heads.b + jj == g && pm_full(plan_[o].kv_pm[jj])) lower = true;
                R.kcount[j] = !lower;
                kwhole[g] += !lower;
            }
            CHECK(p.q_heads.size() <= 32 && p.kv_heads.size() <= kMaxLocalKv, "LSA roles: local heads");
            workers_[r]->lsa_set_roles(R);
            for (size_t g = 0; g < workers_.size(); g++)
                if (g != r) workers_[r]->lsa_set_peer(g, workers_[g]->lsa_rx(), workers_[g]->lsa_rf());
        }
        // every q head counted once; every kv head either whole on one card or split (counted where owned), never both
        CHECK(qcount == cfg_.n_q, "LSA roles: %d of %d q heads counted", qcount, cfg_.n_q);
        for (int g = 0; g < cfg_.n_kv; g++)
            CHECK((kwhole[g] == 1 && ksplit[g] == 0) || (kwhole[g] == 0 && ksplit[g] >= 2),
                  "LSA roles: kv head %d counted %d whole / %d split", g, kwhole[g], ksplit[g]);
    }
    if (!steer_.empty()) {  // activation steering vectors (validated above), on every GPU
        const int nv = steer_.size();
        std::vector<int> lo(nv), hi(nv);
        std::vector<float> w;
        for (int v = 0; v < nv; v++) {
            lo[v] = steer_[v].flo;
            hi[v] = steer_[v].fhi;
            w.insert(w.end(), steer_[v].w.begin(), steer_[v].w.end());
            printf("%s\n", steer_[v].log_line().c_str());
        }
        pool_->run([&](int r) { workers_[r]->set_steer(nv, lo.data(), hi.data(), w.data()); });
        steer_json_ = qsteer::steer_info_json(steer_, steer_def_);
        for (auto& x : steer_) std::vector<float>().swap(x.w);
        printf("steering: %d vector(s), default %s\n", nv, steer_def_ >= 0 ? steer_[steer_def_].name.c_str() : "off");
    } else {
        steer_json_ = qsteer::steer_info_json(steer_, steer_def_);  // no vector: still lists the dropped ones
    }
    set_steering(-2, 1.f, -1, -1, -1);
    CUDA_CHECK(cudaSetDevice(workers_[0]->device));
    for (auto& ev : emit_ev_) CUDA_CHECK(cudaEventCreate(&ev));
    for (auto& ev : tstart_) CUDA_CHECK(cudaEventCreate(&ev));
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    for (auto& w : workers_)
        printf("GPU%d: weights %.2f GB, cache+act %.2f GB\n", w->device, w->weight_bytes / 1e9,
               w->cache_bytes / 1e9);
    printf("loaded in %.1fs\n", secs);
    // Pinning snapshot buffers costs ~20 ms per GPU each: done in the background at startup
    // instead of on the request path.
    std::vector<size_t> sizes;
    for (auto& w : workers_) sizes.push_back(w->snapshot_bytes());
    {  // host-RAM plan (memory_budget.h): the archive and the pinned prefixes get what the host has left after the server,
        // the embeddings and the snapshot buffers: the prefixes up to 8 GiB, the archive a third of the rest, at least 32 GiB
        // where that fits ([arch-host]); QE_KV_ARCHIVE_GB / QE_PREFIX_GB win
        namespace hb = qe_hostbudget;
        hb::In in;  // (plan_wait updates in.avail)
        in.cards = (int)workers_.size();
        in.total = (double)qe_hostmem::total();
        in.avail = (double)qe_hostmem::available(true);
        {
            const qe_hostmem::CgroupMem cg = qe_hostmem::cgroup_mem();
            in.cg_limit = cg.limit;
            in.cg_anon = cg.anon;
        }
        in.margin_now = (double)qe_hostmem::margin();
        if (env_double("QE_HOST_RESERVE_GB", -1.0) >= 0) in.reserve = env_double("QE_HOST_RESERVE_GB", -1.0) * 1e9;
        in.base = std::max(0.0, env_double("QE_HOST_BASE_GB", 6.0)) * 1e9;
        double snap = 0;
        for (size_t sz : sizes) snap += (double)sz;
        // snapshot entries pinned at start: the first kSnapBase (background, no room check) and the rest up to snap_eager_n_
        // (the 8 % bound, room-checked; [q27-snap-size]), counted here; past them pinned only as the store fills and only
        // while MemAvailable - margin holds two more (alloc_thread_, take_snapshot; a failed pin keeps the store at its
        // size), and unused pre-pinned ones go back under the margin (mem_guard; entries in use stay)
        in.fixed = (double)emb_bytes_ + snap * snap_eager_n_;  // ([q27-snap-size] the entries pinned at start-up)
        for (auto& w : workers_) in.fixed += (double)w->h4_host_bytes_;  // [q27-head4r] bf16 head rows (pinned)
        const double GiB = (double)(1ull << 30);
        in.arch_def = 32 * GiB;
        in.pref_def = 8 * GiB;
        if (env_set("QE_KV_ARCHIVE_GB")) in.arch_user = std::max(0.0, env_double("QE_KV_ARCHIVE_GB", 32.0)) * GiB;
        if (env_set("QE_PREFIX_GB")) in.pref_user = std::max(0.0, env_double("QE_PREFIX_GB", 8.0)) * GiB;
        in.arch_env = "QE_KV_ARCHIVE_GB";
        in.pref_env = "QE_PREFIX_GB";
        in.prefix_needs_archive = false;  // (27B: the pinned prefixes have their own budget)
#ifdef _WIN32
        {  // [win-pin-cap] WDDM: what the cards may map of host memory, together about the adapters' non-local budget (DXGI);
           // every portable buffer is mapped into each card, so per card 85 % of the smallest budget / cards
           // (QE_WIN_PIN_CAP_GB: per card, 0 = no cap). As flash_capi.cpp (90 % there); 85 % here because the plan does
           // not see all of the 27B's mapped memory (comm staging rows, snapshot entries pinned later as the store
           // fills): 3 cards at 90 % measured 66.7 GB mapped per card at start (200 GB, the ceiling's low edge).
           // The archive + prefixes get what is left
            double bmin = 0;
            for (auto& w : workers_) {
                cudaDeviceProp pr;
                if (cudaGetDeviceProperties(&pr, w->device) != cudaSuccess) { cudaGetLastError(); continue; }
                const double b = qe_win_gpu_sysmem_budget(pr.luid);
                if (b > 0 && (bmin == 0 || b < bmin)) bmin = b;
            }
            const double user = env_set("QE_WIN_PIN_CAP_GB") ? std::max(0.0, env_double("QE_WIN_PIN_CAP_GB", 0.0)) * 1e9 : -1;
            in.pin_cap = user >= 0 ? user : 0.85 * bmin / std::max(1, in.cards);
            printf("[win] WDDM: host memory the cards may map: %.1f GB per card (%s; non-local budget %.1f GB, %d cards)\n",
                   in.pin_cap / 1e9, user >= 0 ? "QE_WIN_PIN_CAP_GB" : "85 % of the budget / cards", bmin / 1e9, in.cards);
        }
#endif
        double waited = 0;
        static std::vector<int> hb_devs;  // (busy(): a previous server alive on our cards, review N-L2)
        hb_devs = devs_;
        const hb::Out o = hb::plan_wait(in, [] { return (double)qe_hostmem::available(true); }, env_double("QE_RAM_WAIT_S", 20.0), &waited,
                                        [] { return qe_gpu_others::big_holder(hb_devs.data(), (int)hb_devs.size()); });
        if (waited > 0)
            printf("host RAM plan: MemAvailable was short at start; waited %.0f s for it (QE_RAM_WAIT_S), now %.1f GB\n", waited,
                   in.avail / 1e9);
        for (auto& w : o.warn) printf("host RAM plan: warning: %s\n", w.c_str());
        printf("%s\n", hb::line(in, o).c_str());
        fflush(stdout);
        host_json_ = hb::json(in, o);
        // the env expressions of 1.3.3 while the plan keeps the default or the set value (bit-identical budgets)
        const double ka = in.arch_user >= 0 ? in.arch_user : in.arch_def, kp = in.pref_user >= 0 ? in.pref_user : in.pref_def;
        archive_budget_ = o.archive == ka ? (size_t)((env_double("QE_KV_ARCHIVE_GB", 32.0)) * (1ull << 30)) : (size_t)o.archive;
        prefix_budget_ = o.prefix == kp ? (size_t)((env_double("QE_PREFIX_GB", 8.0)) * (1ull << 30)) : (size_t)o.prefix;
    }
    if (env_set("QE_ARCHIVE_MIN")) archive_min_ = env_int("QE_ARCHIVE_MIN", archive_min_);
    arch_subs_ = std::max(1, std::min<int>(kMaxSubs, env_int("QE_ARCH_SUBS", arch_subs_)));
    if (env_set("QE_SHARE_PREFIX")) share_prefix_ = env_int("QE_SHARE_PREFIX", share_prefix_) != 0;
    pool_log_ = env_int("QE_POOL_LOG", 0);
    disk_init();
    if (env_int("QE_ARCHIVE_PINNED", 1))
        hpool_.start(archive_budget_ + prefix_budget_,
                     (size_t)((env_double("QE_ARCHIVE_SLAB_GB", 4.0)) * (1ull << 30)));
    alloc_thread_ = std::thread([this, sizes] {
        // errors (e.g. the process exiting while pinning) just end the background allocation
        struct Done { std::atomic<bool>& f; ~Done() { f = true; } } done{snap_done_};  // (archive_wait: every way out)
        size_t tot = 0;
        for (size_t sz : sizes) tot += sz;
        for (int i = 0; i < max_snaps_ && !stop_alloc_; i++) {
            // past the base: only as the store fills (8 ahead of the entries in use; a workload that never needs them
            // pins none, and none is pinned next to the first replies: c=1 -15 % for seconds after start with 64 at
            // once) and only with host room (review M1)
            snap_busy_ = false;  // (a held calibration does not wait for this)
            {  // entries the engine thread made itself (no pre-pinned buffer left under load) count too (review L2)
                std::lock_guard<std::mutex> lk(snap_mu_);
                if (snap_n_.load() + (int)free_bufs_.size() > i) continue;
            }
            // (at start-up the whole store, then 8 ahead of the entries in use: [q27-snap-size]; inline pins on the engine
            // thread under load cost ~35 ms each, 128 of them a few seconds of the first minute)
            // (eager: entries below snap_eager_n_ while archive_wait runs, with a 2-slab cushion for the archive pinner)
            const bool eager = snap_eager_ && i < snap_eager_n_;
            if (i >= kSnapBase && !eager) snap_done_ = true;  // (archive_wait: nothing more to wait for)
            while (i >= kSnapBase && i - snap_n_.load() >= 8 && !stop_alloc_ && !(snap_eager_ && i < snap_eager_n_)) usleep(50000);
            while (i >= kSnapBase && qe_memp::holding() && !stop_alloc_) usleep(200000);  // (host memory pressure: no growth)
            if (stop_alloc_) break;
            if (i >= kSnapBase && snap_eager_ && i < snap_eager_n_ && qe_hostmem::headroom(true) < 2 * tot + ((size_t)8 << 30)) {
                snap_eager_n_ = i;  // (short at start-up: the rest as the store fills, review try 5 L1; not the end of pinning)
                i--;
                continue;
            }
            if (i >= kSnapBase && qe_hostmem::headroom(true) < 2 * tot) break;
            for (;;) {  // (decode calibration, as HostPool: announce, then check)
                snap_busy_ = true;
                if (!snap_pause_ || stop_alloc_) break;
                snap_busy_ = false;
                usleep(20000);
            }
            std::vector<void*> b;
            {
                // [q27-reg] the pinning under the driver gate (drv_gate.h, issue #32), only in an idle gap of the engine
                // (20 ms without a job); under sustained decode the store grows on the engine thread between jobs
                // (snap_save); a decode calibration (snap_pause_) ends the wait, the entry is pinned after it
                qe_drv::Reg g(&snap_pause_, 20, INT_MAX);
                // (a pause, a pressure hold or a short host seen only now: not this time, reviews L1 / M1)
                // (the cached MemAvailable: no /proc read while the gate is held)
                if (!g.ok() || snap_pause_ || stop_alloc_ || (i >= kSnapBase && (qe_memp::holding() || qe_hostmem::headroom() < 2 * tot))) {
                    snap_busy_ = false;
                    i--;  // (the same entry again)
                    continue;
                }
                {  // the engine thread may have made the entry itself during the wait (review L2, follow-up L-c)
                    std::lock_guard<std::mutex> lk(snap_mu_);
                    if (snap_n_.load() + (int)free_bufs_.size() > i) {
                        snap_busy_ = false;
                        continue;
                    }
                }
                for (size_t sz : sizes) {
                    void* p;
                    if (cudaHostAlloc(&p, sz, cudaHostAllocPortable) != cudaSuccess) {
                        cudaGetLastError();
                        for (void* q : b) cudaFreeHost(q);
                        snap_busy_ = false;
                        return;
                    }
                    b.push_back(p);
                }
            }
            std::lock_guard<std::mutex> lk(snap_mu_);
            free_bufs_.push_back(std::move(b));
        }
        snap_busy_ = false;
    });
    {   // a little VRAM kept for graphs (Worker::reserve_graphs); taken from what stays free after the load, the pool keeps its size
        const size_t mb = (size_t)std::max(0, env_int("QE_GRAPH_RESERVE_MB", 128));
        if (mb) pool_->run([&](int r) { workers_[r]->reserve_graphs(mb << 20); });
    }
    g_qe_loaded = true;  // (Worker::dalloc: an out-of-memory after this is not a load-time stop)
}

Engine::~Engine() {
    if (disk_thread_.joinable()) {  // pending writes are finished first
        {
            std::lock_guard<std::mutex> l(disk_mu_);
            disk_stop_ = true;
        }
        disk_cv_.notify_all();
        disk_thread_.join();
    }
    stop_alloc_ = true;
    snap_pause_ = true;  // (also the snapshot pinner's driver-gate cancel)
    if (alloc_thread_.joinable()) alloc_thread_.join();
    snap_host_wait();  // [q27-snapasync] (no copy into a buffer freed below)
    for (auto& b : free_bufs_)
        for (void* p : b) cudaFreeHost(p);
    pool_.reset();
    workers_.clear();
    for (auto& s : snaps_)
        for (void* p : s.bufs) cudaFreeHost(p);
    if (embed_) cudaFreeHost(embed_);
    if (comm_.p2p) comm_free_p2p(comm_, devs_.data());
    for (void* p : {(void*)comm_.data, (void*)comm_.flags, (void*)comm_.ll})
        if (p) cudaFreeHost(p);
    if (batch_host_) cudaFreeHost(batch_host_);
    if (img_table_) cudaFreeHost(img_table_);
    if (emit_host_) cudaFreeHost(emit_host_);
    dfl_free_host();  // (after the workers: their graphs read the mapped codebooks)
}

