// GLM engine: Engine: host barrier, run_all, load. Lines 2388-2945 of src/glm/glm.cu before the split.
// Holds: Engine::host_barrier, Engine::run_all, Engine::load.
// A piece of engine.cu, included there inside namespace glm after prefill_owner.cuh; not a standalone header.
// ---------------------------------------------------------------- engine

void Engine::host_barrier() {
    const unsigned g = hb_gen.load(std::memory_order_acquire);
    if (hb_cnt.fetch_add(1, std::memory_order_acq_rel) + 1 == ngpu) {
        hb_cnt.store(0, std::memory_order_relaxed);
        hb_gen.fetch_add(1, std::memory_order_acq_rel);
    } else {
        while (hb_gen.load(std::memory_order_acquire) == g) _mm_pause();
    }
}

// one call per card in parallel. GLM_POOL (default 1): persistent spinning threads pinned to cores outside the CPU lane
// (GLM_POOL_CPUS, default "23,47"; the caller runs card 0) instead of new threads per call
void Engine::run_all(const std::function<void(Worker&)>& f) {
    if (W.size() > 1 && pool_on < 0) pool_on = env_int("GLM_POOL", 1);
    if (pool_on <= 0 || W.size() < 2 || std::this_thread::get_id() != pool_owner && pool_th.size()) {
        // review rel L4: a caller other than the pool owner (the prefill job thread) spawns its card threads; with the
        // pool up they take the pool's CPUs (card 0: the caller CPU), never a lane core or its SMT sibling
        const bool pinned = pool_th.size() > 0;
        std::vector<std::thread> th;
        for (size_t i = 0; i < W.size(); i++) {
            const int cpu = !pinned ? -1 : i == 0 ? caller_cpu : i - 1 < pool_cpus.size() ? pool_cpus[i - 1] : -1;
            auto& w = W[i];
            th.emplace_back([&f, &w, cpu] {
                if (cpu >= 0) {
                    cpu_set_t cs;
                    CPU_ZERO(&cs);
                    CPU_SET(cpu, &cs);
                    pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
                }
                CUDA_CHECK(cudaSetDevice(w->dev));
                f(*w);
            });
        }
        for (auto& t : th) t.join();
        return;
    }
    if (pool_th.empty()) {
        pool_owner = std::this_thread::get_id();
        // round 11 (review 2 F8): the owner runs card 0 and spins in cudaStreamSynchronize for the whole step; unpinned it
        // landed on an SMT sibling of a lane core. GLM_CALLER_CPU (default 24 = sibling of the coordinator's core 0), -1 off
        // r12 (review C3): pinned only inside run_all (the owner's mask is restored on return), so threads that the
        // application or the engine create later do not inherit {cc}; skipped when cc is not an online CPU
        if (const int cc = env_int("GLM_CALLER_CPU", hcpu.caller); cc >= 0 && cc < CPU_SETSIZE && cc < (int)sysconf(_SC_NPROCESSORS_ONLN)
                                                          && pthread_getaffinity_np(pthread_self(), sizeof caller_mask, &caller_mask) == 0)
            caller_cpu = cc;
        caller_step = env_int("GLM_CALLER_STEP", 0) != 0;
        std::vector<int> cpus = hcpu.pool;  // [glm-rel-host] (23, 47 on the 24-core box)
        if (const char* pc = getenv("GLM_POOL_CPUS")) {
            cpus.clear();
            for (const char* q = pc; *q;) { cpus.push_back(atoi(q)); while (*q && *q != ',') q++; if (*q) q++; }
        }
        pool_cpus = cpus;
        for (size_t i = 1; i < W.size(); i++)
            pool_th.emplace_back([this, i, cpus] {
                if (i - 1 < cpus.size()) {
                    cpu_set_t cs;
                    CPU_ZERO(&cs);
                    CPU_SET(cpus[i - 1], &cs);
                    pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
                }
                CUDA_CHECK(cudaSetDevice(W[i]->dev));
                unsigned seen = 0;
                const long spin_us = idle_spin_us("GLM_POOL_SPIN_US");
                for (;;) {
                    // [glm-idle] spin while calls come back to back, then block on pool_gen (idle server)
                    seen = pool_gate.wait(pool_gen, seen, spin_us);
                    if (pool_quit) return;
                    (*pool_fn)(*W[i]);
                    pool_done.fetch_add(1, std::memory_order_acq_rel);
                }
            });
    }
    const bool pin = caller_cpu >= 0 && !caller_held;  // round 18: a step-wide pin (GLM_CALLER_STEP) holds it already
    if (pin) {
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(caller_cpu, &cs);
        pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
    }
    pool_fn = &f;
    pool_done.store(0, std::memory_order_relaxed);
    pool_gate.bump(pool_gen);
    CUDA_CHECK(cudaSetDevice(W[0]->dev));
    f(*W[0]);
    while (pool_done.load(std::memory_order_acquire) < (unsigned)(W.size() - 1)) _mm_pause();
    if (pin) pthread_setaffinity_np(pthread_self(), sizeof caller_mask, &caller_mask);
}
// round 18 (GLM_CALLER_STEP=1): the caller pinned once for a whole decode step (its verify, commit and MTP passes)
// instead of per run_all; the mask is restored on return, so threads created between steps do not inherit it
Engine::StepPin::StepPin(Engine* e_) : e(e_) {
    on = e->caller_step && e->caller_cpu >= 0 && !e->caller_held && !e->pool_th.empty()
         && std::this_thread::get_id() == e->pool_owner;
    if (!on) return;
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(e->caller_cpu, &cs);
    pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
    e->caller_held = true;
}
Engine::StepPin::~StepPin() {
    if (!on) return;
    e->caller_held = false;
    pthread_setaffinity_np(pthread_self(), sizeof e->caller_mask, &e->caller_mask);
}

void Engine::load(const std::string& d, int ctx_tokens) {
    dir = d;
    ctx = (ctx_tokens + 255) / 256 * 256;
    nl = env_int("GLM_LAYERS", NL);
    mla_pos = env_int("GLM_MLA_POS", 1) != 0 && env_int("GLM_SEQS", 1) <= 1;  // round 26 ([glm-p3-mlapos]); the
    // pages follow one sequence's position: GLM_SEQS=2 keeps the per-layer arrays
    mla_pg = std::max(256, env_int("GLM_MLA_PAGE", mla_pg) / 256 * 256);
    {
        char nm[64];
        kv_names(nm, sizeof nm);
        const char* v = getenv("GLM_KV");  // [glm-kv-bits] row form of the K/V cache: bf16, fp8, k4, or the bits 16 / 8 / 4 (default: bf16); an unknown one ends the start
        CHECK(kv_parse(v, &kvf), "GLM_KV=%s is not known; the K/V formats are %s", v, nm);
    }
    kv_set_form(kvf.id);
    const char* cvd = getenv("GLM_NGPU");
    int nd = 0;
    CUDA_CHECK(cudaGetDeviceCount(&nd));
    // [glm-ngpu4] up to kGlmMaxCards ranks: the per-rank structures (P2pAr, HxLayout, GAg, owner arrays, GCeCmd's
    // 3 peers, Comm) hold 4; 5+ would need them widened
    constexpr int kGlmMaxCards = 4;
    if (!cvd && !want_devs.empty()) {  // [glm-rel-host] the server's --devices (the first 4 of more)
        devs = want_devs;
        if ((int)devs.size() > kGlmMaxCards) {
            fprintf(stderr, "[glm] %zu cards given: GLM uses the first %d\n", devs.size(), kGlmMaxCards);
            devs.resize(kGlmMaxCards);
        }
        ngpu = (int)devs.size();
    } else {
        ngpu = cvd ? atoi(cvd) : std::min(nd, kGlmMaxCards);
        for (int i = 0; i < ngpu; i++) devs.push_back(i);
    }
    if (cvd && !want_devs.empty()) fprintf(stderr, "[glm] GLM_NGPU=%s: the server's --devices are not used\n", cvd);
    CHECK(ngpu >= 1 && ngpu <= kGlmMaxCards, "GLM runs on 1-%d cards, %d asked (--devices / GLM_NGPU)", kGlmMaxCards, ngpu);
    for (int i = 0; i < ngpu; i++)  // review rel L16
        for (int j = 0; j < i; j++) CHECK(devs[i] != devs[j], "card %d listed twice (--devices)", devs[i]);
    for (int d : devs) CHECK(d >= 0 && d < nd, "card %d asked, %d visible", d, nd);
    if (ngpu < 3) fprintf(stderr, "[glm] %d card(s): %s\n", ngpu, ngpu == 1 ? "one card holds every dense weight (VRAM permitting)" : "fewer expert slots per card than on 3 cards");
    hcpu = host_cpus(ngpu - 1);
    fprintf(stderr, "[glm] host threads: %s\n", hcpu.why.c_str());
    {   // [glm-rel-host] routed expert columns per card: the server's split, else 704 / 640 / 704 with the 640 on the
        // card with the least free VRAM (a desktop / other process; ties: card 1, the old fixed choice)
        std::vector<int> ec = want_ecols;
        if (ec.empty() && ngpu == 3 && !getenv("GLM_ECOLS") && !getenv("GLM_EGROUPS")) {
            size_t fr[3] = {};
            for (int r = 0; r < 3; r++) {
                size_t t = 0;
                CUDA_CHECK(cudaSetDevice(devs[r]));
                CUDA_CHECK(cudaMemGetInfo(&fr[r], &t));
            }
            int lo = 1;
            for (int r = 0; r < 3; r++) if (fr[r] + (256u << 20) < fr[lo]) lo = r;
            ec = {704, 704, 704};
            ec[lo] = 640;
            // review rel L10: the split follows the free VRAM (a fixed 640 card costs slots when another card is the least
            // free: R30 3,675 -> 3,547 slots, -5.7 % tok/s); a split other than the tie default changes the partial-sum
            // order, so the line says when output bits will differ from loads with the default
            fprintf(stderr, "[glm] expert columns %d / %d / %d (free VRAM %.1f / %.1f / %.1f GB; GLM_ECOLS or --split to set)%s\n",
                    ec[0], ec[1], ec[2], fr[0] / 1e9, fr[1] / 1e9, fr[2] / 1e9,
                    lo != 1 ? "; NOTE: not the default 704 / 640 / 704, so output bits differ from loads with that split" : "");
            CUDA_CHECK(cudaSetDevice(devs[0]));
        }
        if (!ec.empty() && (int)ec.size() != ngpu) {
            fprintf(stderr, "[glm] split ignored: %zu values for %d cards\n", ec.size(), ngpu);
            ec.clear();
        }
        bool ok = true;
        int sum = 0;
        for (int x : ec) { ok &= x > 0 && x % 64 == 0; sum += x; }
        if (!ec.empty() && (!ok || sum != INTER)) {
            fprintf(stderr, "[glm] split ignored: columns must be multiples of 64 summing to %d\n", INTER);
            ec.clear();
        }
        plans = make_plan(ngpu, ec.empty() ? nullptr : ec.data());
    }
    const double t0 = now_s();
    SafeTensors* stp = new SafeTensors();
    SafeTensors& st = *stp;
    std::vector<std::string> shard_files;
    {
        std::ifstream f(dir + "/model.safetensors.index.json");
        CHECK(f.good(), "no index in %s", dir.c_str());
        std::string s((std::istreambuf_iterator<char>(f)), {});
        // files from the index (json.h parser)
        Json v = Json::parse(s);
        std::vector<std::string> files;
        std::map<std::string, std::set<std::string>> names;  // the index decides which file serves a name
        for (auto& kv : v["weight_map"].obj) {
            const std::string& fn = kv.second.str;
            if (std::find(files.begin(), files.end(), fn) == files.end()) files.push_back(fn);
            names[fn].insert(kv.first);
        }
        // re-quantised expert files (glm_quant.py mkckpt: "q_*") shadow the same names in the base shards: open them last
        std::stable_partition(files.begin(), files.end(), [](const std::string& f) { return f.rfind("q_", 0) != 0; });
        for (auto& fn : files) { st.open(dir + "/" + fn, &names[fn]); shard_files.push_back(dir + "/" + fn); }
        if (const char* mf = getenv("GLM_MTP_FILE")) {  // tuned MTP non-expert weights (same names) shadow the checkpoint
            st.open(mf, nullptr, true);  // review r17 M1: same names by design (master's duplicate check would throw)
            fprintf(stderr, "[glm] MTP weights from %s\n", mf);
        }
    }
    g_st = &st;
    // host experts: pinned, mapped, original layout
    hx_layer.assign(NL + 1, nullptr);
    {
        std::vector<std::thread> th;
        std::mutex mu;
        const int nth = 24;
        gu3 = false;
        {
            std::ifstream mf(dir + "/qglm.json");  // calibrated re-quantised experts (tools/glm/glm_quant.py mkckpt)
            if (mf.good()) {
                std::string ms((std::istreambuf_iterator<char>(mf)), {});
                Json mv = Json::parse(ms);
                gu3 = mv["gate_up_bits"].num == 3 && env_int("GLM_GU3", 1) != 0;
                gu3_mixed = gu3 && mv.has("mixed") && mv["mixed"].b;
            }
        }
        hxl.set(plans, gu3, gu3_mixed);
        if (gu3) fprintf(stderr, "[glm] host gate/up INT3 (%s), host stride %.2f MB per expert\n",
                         gu3_mixed ? "mixed tiers: per expert by code range" : "all experts", hxl.stride / 1e6);
        const size_t lb = (size_t)NE * hxl.stride;
        for (int l = 3; l < nl; l++) {
            void* m = mmap(nullptr, lb, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            CHECK(m != MAP_FAILED, "mmap %zu", lb);
            madvise(m, lb, env_int("GLM_THP", 1) ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);  // round 8: 2 MB pages, pre-faulted below (GLM_THP=0: 4 KB)
            hx_layer[l] = (char*)m;
        }
        if (env_int("GLM_THP", 1) >= 1) {  // round 8: fault the 2 MB pages in before the checkpoint reads fill the page cache
            const double tp = now_s();
            std::vector<std::thread> tp_th;
            std::atomic<int> nx{0};
            for (int i = 0; i < nth; i++)
                tp_th.emplace_back([&] {
                    for (int l; (l = 3 + nx++) < nl;)
                        for (size_t o = 0; o < lb; o += 2 << 20) ((volatile char*)hx_layer[l])[o] = 0;
                });
            for (auto& t : tp_th) t.join();
            fprintf(stderr, "[glm] host copy pre-faulted on huge pages: %.1f s\n", now_s() - tp);
        }
        std::atomic<int> next{0}, n_g3{0};
        const int njob = (nl - 3) * NE;
        for (int i = 0; i < nth; i++)
            th.emplace_back([&] {
                for (;;) {
                    const int j = next++;
                    if (j >= njob) break;
                    const int l = 3 + j / NE, e = j % NE;
                    const std::string b = P + "layers." + std::to_string(l) + ".mlp.experts." + std::to_string(e) + ".";
                    const char* src[6];
                    const char* nm[6] = {"gate_proj.qweight", "gate_proj.scales", "up_proj.qweight", "up_proj.scales",
                                         "down_proj.qweight", "down_proj.scales"};
                    const size_t sz[6] = {HX_GQ, HX_GS, HX_GQ, HX_GS, HX_DQ, HX_DS};
                    for (int q = 0; q < 6; q++) {
                        const TensorInfo& t = st.get(b + nm[q]);
                        CHECK(t.nbytes == sz[q], "%s%s %zu", b.c_str(), nm[q], t.nbytes);
                        src[q] = t.data;
                    }
                    const bool g3 = gu3_mixed && hx_fits_int3(src[0], src[2]);
                    if (g3) n_g3++;
                    hx_pack_expert(hxl, hx_layer[l] + (size_t)e * hxl.stride, src[0], src[1], src[2], src[3], src[4], src[5], g3);
                    if (e == 0 || e == 287) {  // spot check: symmetric zero point
                        const TensorInfo& z = st.get(b + "gate_proj.qzeros");
                        CHECK(((const uint32_t*)z.data)[0] == 0x77777777u, "asymmetric zero %s", b.c_str());
                    }
                }
            });
        for (auto& t : th) t.join();
        const double t1 = now_s();
        for (int l = 3; l < nl; l++)
            CUDA_CHECK(cudaHostRegister(hx_layer[l], lb, cudaHostRegisterPortable | cudaHostRegisterMapped));
        fprintf(stderr, "[glm] host experts %.1f GB: copy %.1f s, register %.1f s%s\n",
                (double)lb * (nl - 3) / 1e9, t1 - t0, now_s() - t1,
                gu3_mixed ? (" (gu3 experts: " + std::to_string(n_g3.load()) + ")").c_str() : "");
        if (FILE* f = fopen("/proc/self/smaps_rollup", "r")) {  // round 8: huge-page coverage of the host copy
            char ln[256];
            while (fgets(ln, sizeof ln, f))
                if (!strncmp(ln, "AnonHugePages", 13)) fprintf(stderr, "[glm] GLM_THP=%d, process %s", env_int("GLM_THP", 1), ln);
            fclose(f);
        }
    }
    // embedding: pinned host
    {
        const TensorInfo& t = st.get(P + "embed_tokens.weight");
        CUDA_CHECK(cudaHostAlloc(&emb, t.nbytes, cudaHostAllocPortable | cudaHostAllocMapped));
        memcpy(emb, t.data, t.nbytes);
    }
    W.resize(ngpu);
    for (int r = 0; r < ngpu; r++) {
        W[r] = std::make_unique<Worker>();
        W[r]->dev = devs[r];
        W[r]->p = plans[r];
    }
    mtp = nl == NL;
    // GLM_MTP=0: no reply drafts (spec_start), and a prompt does not write the MTP layer's rows. The server sets it with --mtp-k 0. The layer stays loaded: the snapshots and the parking of replies have its rows in their layout
    mtp_off = env_int("GLM_MTP", 1) == 0;
    if (mtp_off) fprintf(stderr, "[glm] MTP drafts off (GLM_MTP=0): one token per step\n");
    mtp_count = env_int("GLM_MTP_COUNT", 0) != 0;
    if (mtp) mtp_rbias = host_f32(P + "layers." + std::to_string(MTP_L) + ".mlp.gate.e_score_correction_bias");
    pf_pn = env_int("GLM_PF_PN", 1) != 0;
    pf_part = std::max(4096, (env_int("GLM_PF_PART", 8192) + 63) / 64 * 64);
    pf_edge = (env_int("GLM_PF_EDGE", 2048) + 63) / 64 * 64;
    pf_skiplent = env_int("GLM_PF_SKIPLENT", 0) != 0;
    pf_mhc2 = env_int("GLM_PF_MHC2", 1) != 0;
    pf_spb = env_int("GLM_PF_SPB", 1) != 0;
    pf_kov = env_int("GLM_PF_KOV", 1) != 0;
    pf_gub = env_int("GLM_PF_GUB", 8);
    pf_head = (env_int("GLM_PF_HEAD", 0) + 63) / 64 * 64;
    pf_ring = env_int("GLM_PF_RING", 128);
    pf_ring_early = env_int("GLM_PF_RING_EARLY", -1);  // -1: by window size  // 32K 3,278 -> 3,293, 8K 2,403 -> 2,316 (event overhead per expert): opt-in
    // round 10: windows up to 64K rows with the parts (per-row window state ~130 KB, attention scratch per part)
    chunk = (env_int("GLM_CHUNK", pf_pn && env_int("GLM_PF_W8", 1) ? 65536 : 16384) + 63) / 64 * 64;
    pf_ov = env_int("GLM_PF_OV", 1) != 0;
    pf_cancel_mid = env_int("GLM_PF_CANCEL_MID", 1) != 0;  // [glm-rel3-cancel] 0: a cancel stops at window starts only
    pf_ss = env_int("GLM_PF_SS", 1) != 0;
    pf_mm = env_int("GLM_PF_MM", 1) != 0;
    pf_own = env_int("GLM_PF_OWN", 0) != 0;  // round 20: opt-in (exact with GLM_ROUTER_RB; 32K -3 % at load 12-20, 8K level)
    own_agov = env_int("GLM_OWN_PRE_OV", 0) != 0;
    own_la = env_int("GLM_OWN_LA", 0) != 0;
    own_side = env_int("GLM_OWN_SIDE", 1) != 0;
    router_rb = env_int("GLM_ROUTER_RB", 0);
    pf_lane_rows = env_int("GLM_PF_LANE_ROWS", 16);  // round 20: default 16 (gate 3: 1K -24 %, closer to the bf16 path); 0 = off
    pf_lane_maxt = env_int("GLM_PF_LANE_MAXT", 4096);
    pf_ubf = env_int("GLM_PF_UBF", 1) != 0;
    pf_f16 = env_int("GLM_PF_F16", 1) != 0;
    // round 24: copy-engine all-reduce for the overlapped prefill all-reduces (2, default: 32K -2.9 % with the packed
    // KDA recurrence, 8K +0.7 %); 1 = every prefill all-reduce (32K -2.4 %, 8K +1.8 %); 0 = SM P2P stores (off-switch)
    ar_ce_mode = env_int("GLM_AR_CE", 2);
    ar_ce = ar_ce_mode != 0;
    pf_rlk = env_int("GLM_PF_RLK", 1) != 0;  // round 27 (P4 b): prefill MoE row lists by a zero-copy kernel
    pf_w8 = env_int("GLM_PF_W8", 1) != 0;  // default on since round 6 (lossy knee, manager 2026-10-31); GLM_PF_W8=0 = lossless off-switch
    pf_w16 = env_int("GLM_PF_W16", 1) != 0;  // gate: TF and 47K on the floor
    pf_w16b = env_int("GLM_PF_W16B", 1) != 0;
    pf_mtpfull = env_int("GLM_PF_MTPFULL", 0) != 0;  // r12: full MTP prefill pass (off-switch of F5)
    pf_ubatch = env_int("GLM_PF_UBATCH", 1) != 0;    // r12: batched MLA unions (one sync per call)
    pfstat = env_int("GLM_PFSTAT", 0) != 0;
    idx_split = env_int("GLM_IDX_SPLIT", 1) != 0;
    if (!pf_w8) pf_pn = false;  // the parts need the W4A8 expert path (its scratch is per row lists only)
    if (pf_w8 && !moe8n_mode())  // review r23-L4: read here once (single thread) and logged
        fprintf(stderr, "[glm] GLM_PF_MOEN=0: W4A8 prefill expert kernels in the round-6 form (round-23 kernels off)\n");
    kring = (pf_pn ? std::min(chunk, pf_part) : chunk) + 64;  // index-key ring: rows of one MLA call (+ a pool's tail)
    mla_nl = NL / 4 + 1;  // round 26: MLA layers 3, 7, .., 43 and the MTP layer
    mla_size();
    run_all([&](Worker& w) {
        w.init(this, w.p, w.dev);
        // review r26 L4: always set (a second engine in the process may use the other layout)
        mla_set_strides((mla_pos ? mla_nl : 1) * kvf.lat_u, (mla_pos ? mla_nl : 1) * kvf.key_u);
    });
    if (mtp) {  // MTP experts: packed once, resident on every card (its slices), host copy dropped
        HxLayout hxm;  // the MTP experts stay INT4 (AutoRound) in every checkpoint
        hxm.set(plans, false);
        std::vector<char> tmp((size_t)NE * hxm.stride);
        std::vector<std::thread> th;
        std::atomic<int> next{0};
        for (int i = 0; i < 16; i++)
            th.emplace_back([&] {
                for (int e; (e = next++) < NE;) {
                    const std::string b = P + "layers." + std::to_string(MTP_L) + ".mlp.experts." + std::to_string(e) + ".";
                    const char* nm[6] = {"gate_proj.qweight", "gate_proj.scales", "up_proj.qweight", "up_proj.scales",
                                         "down_proj.qweight", "down_proj.scales"};
                    const char* src[6];
                    for (int q = 0; q < 6; q++) src[q] = st.get(b + nm[q]).data;
                    hx_pack_expert(hxm, tmp.data() + (size_t)e * hxm.stride, src[0], src[1], src[2], src[3], src[4], src[5]);
                }
            });
        for (auto& t : th) t.join();
        run_all([&](Worker& w) {  // host slices are tile-major: land in a temporary block, untile into the slot
            char* t = nullptr;
            CUDA_CHECK(cudaMalloc(&t, w.sl.bytes));
            for (int e = 0; e < NE; e++) {
                CUDA_CHECK(cudaMemcpy(t, tmp.data() + (size_t)e * hxm.stride + hxm.off[w.p.rank], w.sl.bytes, cudaMemcpyHostToDevice));
                untile(t, w.mtp_slab + (size_t)e * w.sl.bytes, w.sl, 128, 0);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaFree(t));
        });
    }
    // release the checkpoint mapping and its page cache (the pinned copy holds the experts; RAM is the bottleneck)
    delete stp;
    g_st = nullptr;
    for (auto& fn : shard_files) {
        const int fd = open(fn.c_str(), O_RDONLY);
        if (fd >= 0) { posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED); close(fd); }
    }
    fprintf(stderr, "[glm] weights on %d cards: %.1f s\n", ngpu, now_s() - t0);
    ar_rows = std::min(chunk, std::max(64, (env_int("GLM_AR_ROWS", 4096) + 63) / 64 * 64));  // round 20: 8192 = one all-reduce block (one owned range) per part
    comm = comm_create(ngpu, ar_rows * H, H);
    if (ngpu > 1 && env_int("GLM_P2P", 1)) {
        const bool pp = comm_enable_p2p(comm, devs.data());
        fprintf(stderr, "[glm] P2P %s\n", pp ? "on" : "off");
        p2p = pp;
        if (pp) {
            std::vector<P2pAr> loc(ngpu);
            for (int r = 0; r < ngpu; r++) loc[r] = ar_p2p_alloc(devs[r], ngpu, MAXR * H);
            for (int r = 0; r < ngpu; r++) {
                W[r]->par.maxn = MAXR * H;
                for (int g = 0; g < ngpu; g++) { W[r]->par.rbuf[g] = loc[g].rbuf[0]; W[r]->par.flag[g] = loc[g].flag[0]; }
            }
        }
    }
    if (ar_ce && !(p2p && comm.pstage[0] && comm.cfl[0])) ar_ce = false;  // review r24 M2: no CE buffers (QE_AR_CE=0)
    // issue #44: without peer access the indexer split's pool-list exchange (cudaMemcpyPeerAsync, driver-staged through
    // host memory) next to the overlapped host-path all-reduces spinning on cms (allreduce_rs_rows_kernel exchange())
    // stops making progress on 3 cards: the first prefill of >= 2,048 rows (the GLM_WARM warm-up at load) trapped in the
    // watchdog. Same failure class as the CE all-reduce above; the replicated indexer (GLM_IDX_SPLIT=0) runs instead.
    if (idx_split && ngpu > 1 && !p2p) {
        idx_split = false;
        const bool by_env = env_int("GLM_P2P", 1) == 0 || (env_set("QE_P2P") && env_int("QE_P2P", 1) == 0);  // review L3
        fprintf(stderr, "[glm] %s: prefill indexer split off (replicated indexer on every card)\n",
                by_env ? "P2P off (GLM_P2P=0 / QE_P2P=0)" : "no peer access");
    }
    // GLM does not call comm_select_path (the transport probe of the 27B / Flash-Next engines): its prefill all-reduces
    // pick their own route (GLM_AR_CE copy engine with P2P, the comm.cu SM path otherwise) and comm.xfer stays kXferP2P;
    // with p2p false every comm.cu collective it uses keys on comm.p2p, not on xfer. The probe's no-P2P branch would
    // allocate host-staged buffers and change which comm.cu kernels run, i.e. a new no-P2P path to measure, not a fix.
    if (ar_ce)
        run_all([&](Worker& w) {  // round 24: load the kernels of the copy-engine all-reduce now (scratch rows; prs2 / pstage
                                  // are rewritten before any read)
            const int m = 3 * ngpu;
            float* tmp = nullptr;
            CUDA_CHECK(cudaMalloc(&tmp, (size_t)m * H * 4));
            CUDA_CHECK(cudaMemsetAsync(tmp, 0, (size_t)m * H * 4, w.st));
            ce_pack(tmp, m, H, comm, w.p.rank, 0, w.st, 0);
            ce_sum(tmp, false, m, H, comm, w.p.rank, 0, 0, w.st);
            k_ce_out<<<1, 256, 0, w.st>>>(comm.prs2[w.p.rank], tmp, m * H / 4);
            CUDA_CHECK(cudaStreamSynchronize(w.st));
            CUDA_CHECK(cudaFree(tmp));
        });
    kernel_env_init();  // review r27 L4
    run_all([&](Worker&) { kda_rec_pk_init(); idx_dec_init(); });  // review r24 L1: the packed recurrence's shared-memory attribute at load
    run_all([&](Worker& w) {   // decode set; the prefill set lives in the lent slab tail
        w.alloc_acts(2 * MR);
        w.dec_acts = static_cast<Acts&>(w);
    });
    nseq = std::max(1, std::min(2, env_int("GLM_SEQS", 1)));
    eseq.assign(nseq, EngSeq{});
    if (nseq > 1) run_all([&](Worker& w) { w.alloc_seq(); });
    // expert cache slab: what is left minus a margin, the same slot count on every card
    size_t minfree = (size_t)-1;
    std::vector<size_t> avail(ngpu, 0);  // round 26: bytes the slab may take per card
    for (auto& w : W) {
        CUDA_CHECK(cudaSetDevice(w->dev));
        size_t fr = 0, tot = 0;
        CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
        const size_t margin = (size_t)env_int("GLM_MARGIN_MB", 300) << 20;
        avail[w->p.rank] = fr > margin ? (fr - margin) & ~(size_t)255 : 0;
        const int ns = fr > margin ? (int)((fr - margin) / w->sl.bytes) : 0;
        fprintf(stderr, "[glm] card %d: free %.2f GB, slice %.2f MB -> %d slots\n", w->dev, fr / 1e9, w->sl.bytes / 1e6, ns);
        minfree = std::min(minfree, (size_t)ns);
    }
    const int ns = std::min<int>((int)minfree, env_int("GLM_SLOTS", 1 << 30));
    // round 26 (GLM_MLA_POS): each card's slab takes its free bytes (at most the slots + the region) and the MLA region
    // sits at its end; slots below the region's start on every card (mla_s0) are always experts' (and lendable), the
    // ones above hold experts while the rows in use do not reach them. A card with spare bytes past the common slot
    // count (smaller slices) keeps its region there.
    // The cards whose region overlaps the slots start it at the same slot index (the lowest that fits on each), so
    // equal slices put the rows in use under the same slots (else the union of their slot sets is taken).
    mla_s0 = ns;
    if (mla_pos) {  // [glm-rel-host] a context whose MLA region does not fit next to the prefill set is lowered (never
                    // refused: the user may run what loads), with a warning
        const int want = ctx;
        auto fits = [&] {
            const size_t R_ = mla_kcb + mla_pkb;
            int s0 = ns;
            for (auto& w : W) {
                if (avail[w->p.rank] < R_) return false;
                const size_t o = avail[w->p.rank] - R_;
                s0 = std::min<int>(s0, (int)(std::min(o, (size_t)ns * w->sl.bytes) / w->sl.bytes));
            }
            return s0 > 0 && s0 >= lend_slots(std::min(chunk, 16384)) + 64;
        };
        while (ctx > 8192 && !fits()) {
            ctx = std::max(8192, ctx - 16384);
            mla_size();
        }
        if (ctx != want)
            fprintf(stderr, "[glm] WARNING: context lowered %d -> %d (the MLA cache of %d positions does not fit next to the "
                    "expert slots on these cards)\n", want, ctx, want);
        const size_t R = mla_kcb + mla_pkb;
        int sr = ns;
        for (auto& w : W) {
            CHECK(avail[w->p.rank] >= R, "card %d: no room for the MLA cache of %d positions (%.2f GB)", w->dev, ctx, R / 1e9);
            const size_t o = avail[w->p.rank] - R;
            if (o < (size_t)ns * w->sl.bytes) sr = std::min<int>(sr, (int)(o / w->sl.bytes));
        }
        for (auto& w : W) {
            const size_t o = avail[w->p.rank] - R;
            w->mla_off = o >= (size_t)ns * w->sl.bytes ? (size_t)ns * w->sl.bytes : (size_t)sr * w->sl.bytes;
            w->slab_b = std::max((size_t)ns * w->sl.bytes, w->mla_off + R);
            mla_s0 = std::min<int>(mla_s0, (int)(w->mla_off / w->sl.bytes));
        }
    }
    CHECK(mla_s0 > 0, "slab of %d slots cannot hold the MLA cache of %d positions (%.2f GB per card)", ns, ctx,
          (mla_kcb + mla_pkb) / 1e9);
    // the widest window that leaves >= 1/4 of the slots resident (round 10: windows up to 64K rows)
    while (chunk > 16384 && lend_slots(chunk) > mla_s0 * 3 / 4) chunk -= 8192;
    CHECK(mla_s0 >= lend_slots(chunk), "slab of %d slots cannot hold the prefill set (%d slots)", mla_s0, lend_slots(chunk));
    fprintf(stderr, "[glm] prefill set of %d rows lends %d slots\n", chunk, lend_slots(chunk));
    run_all([&](Worker& w) {
        w.nslots = ns;
        if (!mla_pos) w.slab_b = (size_t)ns * w.sl.bytes;
        if (w.slab_b) CUDA_CHECK(cudaMalloc(&w.slab, w.slab_b));
        if (!mla_pos) return;
        // review r26-6: the region is not cleared: rows past the positions written so far hold whatever expert bytes the
        // slots under them held (NaN patterns included). Every reader bounds its rows by the position (attention, pooled
        // keys, the archive / snapshot copies), so an unwritten row is never read.
        char* base = w.slab + w.mla_off;  // [pos][layer][latent row], then [pool][layer][index key]
        for (int l = 0; l < (int)w.L.size(); l++) {
            Layer& Y = w.L[l];
            if (!Y.mla) continue;
            Y.kc = (bf16*)(base + (size_t)mla_li(l) * kvf.lat_b);
            Y.pk = (float*)(base + mla_kcb + (size_t)mla_li(l) * kvf.key_b);
            if (!w.banks.empty()) { w.banks[w.cur_seq].ls[l].kc = Y.kc; w.banks[w.cur_seq].ls[l].pk = Y.pk; }
        }
    });
    run_all([&](Worker& w) {
        w.mem["expert cache slots"] += (double)w.nslots * w.sl.bytes;
        if (mla_pos) w.mem["MLA cache at the slab end (shares slots)"] += (double)(w.slab_b - (size_t)w.nslots * w.sl.bytes);
        size_t fr = 0, tot = 0;
        CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
        double used = 0;
        for (auto& kv : w.mem) used += kv.second;
        w.mem["(CUDA context, comm, graphs, other)"] = (double)(tot - fr) - used;
        w.mem["(free)"] = (double)fr;
    });
    {
        std::string s = "[glm] VRAM by kind (GB), cards 0 / 1 / 2:\n";
        for (auto& kv : W[0]->mem) {
            char line[160];
            snprintf(line, sizeof line, "  %-40s", kv.first.c_str());
            s += line;
            for (auto& w : W) { snprintf(line, sizeof line, " %7.3f", w->mem[kv.first] / 1e9); s += line; }
            s += "\n";
        }
        fprintf(stderr, "%s", s.c_str());
    }
    slot_of.assign((size_t)(NL + 1) * NE, -1);
    slot_owner.assign(ns, -1);
    slot_mla.assign(ns, 0);
    if (mla_pos) {  // the first page is always held (the seed never places experts under it)
        slot_mla = mla_mask(mla_page_rows(0));
        mla_rows = mla_page_rows(0);
        int nm = 0;
        for (char c : slot_mla) nm += c;
        fprintf(stderr, "[glm] MLA cache position-major in the slab from slot %d (%.2f GB per card at %d positions; "
                "pages of %d positions, %d slots under the first)\n", mla_s0, (mla_kcb + mla_pkb) / 1e9, ctx, mla_pg, nm);
    }
    if (kvf.id != KV_BF16) {  // what the form is and what it leaves free (computed from the regions of this start)
        const KvForm b = kv_form<RowBf16>();
        const size_t was = kv_lat_region(b, ctx, mla_nl) + kv_key_region(b, ctx, mla_nl, POOL), now = mla_kcb + mla_pkb;
        int held = 0;  // slots under a full context
        for (char c : mla_pos ? mla_mask(ctx) : std::vector<char>()) held += c;
        fprintf(stderr, "[glm] K/V cache: %d-bit latents (GLM_KV=%s), %.2f KB per token and card instead of %.2f (bf16, the default): "
                "a full context of %d tokens takes %.2f GB per card instead of %.2f and leaves %d of %d expert slots, about %d more\n",
                kvf.bits, kvf.name, kvf.pos_b(POOL) * mla_nl / 1e3, b.pos_b(POOL) * mla_nl / 1e3, ctx, now / 1e9, was / 1e9,
                ns - held, ns, (int)((was - now) / W[0]->sl.bytes));
    }
    coord_start();  // cache seeded at load: the prefill already finds the prior's experts resident
    policy_init();
    fprintf(stderr, "[glm] ready: %d expert slots per card (%.1f GB on rank 0), %.1f s\n", ns,
            (double)ns * W[0]->sl.bytes / 1e9, now_s() - t0);
}

