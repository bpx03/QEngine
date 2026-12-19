// GLM decode step: host coordinator: expert admission policy, cold experts. Lines 2348-3162 of src/glm/glm_step.cu before the split.
// Holds: Engine::coord_start, Engine::policy_init, Engine::admit, Engine::coord_loop.
// A piece of step.cu, included there inside namespace glm after memory_lend.cuh; not a standalone header.
// ---------------------------------------------------------------- host coordinator

void Engine::coord_start() {
    if (coord.joinable()) return;
    if (!req) {
        CUDA_CHECK(cudaHostAlloc(&req, sizeof(MoeReq) * 2 * (NL + 1), cudaHostAllocPortable | cudaHostAllocMapped));
        CUDA_CHECK(cudaHostAlloc(&dec, sizeof(MoeDec) * 2 * (NL + 1), cudaHostAllocPortable | cudaHostAllocMapped));
        CUDA_CHECK(cudaHostAlloc(&out, sizeof(MoeOut) * 2 * (NL + 1), cudaHostAllocPortable | cudaHostAllocMapped));
        memset((void*)req, 0, sizeof(MoeReq) * 2 * (NL + 1));
        memset((void*)dec, 0, sizeof(MoeDec) * 2 * (NL + 1));
        memset((void*)out, 0, sizeof(MoeOut) * 2 * (NL + 1));
        CUDA_CHECK(cudaHostAlloc(&bgq, sizeof(BgQ), cudaHostAllocPortable | cudaHostAllocMapped));
        CUDA_CHECK(cudaHostAlloc(&bg_flag, 64, cudaHostAllocPortable | cudaHostAllocMapped));
        CUDA_CHECK(cudaHostAlloc(&d_hxl, sizeof(char*) * (NL + 1), cudaHostAllocPortable | cudaHostAllocMapped));
        memset((void*)bgq, 0, sizeof(BgQ));
        memset((void*)bg_flag, 0, 64);
        for (int l = 0; l <= NL; l++) d_hxl[l] = l < (int)hx_layer.size() ? hx_layer[l] : nullptr;
        CUDA_CHECK(cudaHostAlloc(&h_tok, 256, cudaHostAllocPortable));
        CUDA_CHECK(cudaHostAlloc(&h_am, 256, cudaHostAllocPortable));
        CUDA_CHECK(cudaHostAlloc(&h_acc, 64, cudaHostAllocPortable));
        CUDA_CHECK(cudaHostAlloc(&h_mtok, 64, cudaHostAllocPortable));
        CUDA_CHECK(cudaHostAlloc(&h_mpos, 64, cudaHostAllocPortable));
        CUDA_CHECK(cudaHostAlloc(&h_mam, 256, cudaHostAllocPortable));
        CUDA_CHECK(cudaHostAlloc(&h_mse, 256, cudaHostAllocPortable));
        CUDA_CHECK(cudaHostAlloc(&h_chres, (size_t)2 * ngpu * 64 * 4, cudaHostAllocPortable));
        memset(h_chres, 0, (size_t)2 * ngpu * 64 * 4);
        if (env_int("GLM_STAMP", 0) == 2 || env_int("GLM_STAMP", 0) == 4 || env_int("GLM_STAMP", 0) == 5) {
            CUDA_CHECK(cudaHostAlloc(&stamps2, (size_t)4 * (NL + 1) * 16 * 8, cudaHostAllocPortable | cudaHostAllocMapped));
            memset(stamps2, 0, (size_t)4 * (NL + 1) * 16 * 8);
        }
        stamp_lvl = env_int("GLM_STAMP", 0);
        if (stamp_lvl == 1 || stamp_lvl == 3) {
            CUDA_CHECK(cudaHostAlloc(&stamps, (NL + 1) * 16 * 8, cudaHostAllocPortable | cudaHostAllocMapped));
            memset(stamps, 0, (NL + 1) * 16 * 8);
            hts = new long long[(NL + 1) * 8]();
            if (const char* sd = getenv("GLM_STAMP_DUMP")) stamp_dump = fopen(sd, "wb");
        }
        CUDA_CHECK(cudaHostAlloc(&h_tk, sizeof(TopK) * 4 * MR, cudaHostAllocPortable | cudaHostAllocMapped));
        CUDA_CHECK(cudaHostAlloc(&h_invT, 64, cudaHostAllocPortable | cudaHostAllocMapped));
        *h_invT = samp_T > 0 ? 1.f / samp_T : 1.f;
    }
    if (!lane) {
        lane = new CpuLane();
        if (getenv("GLM_CPU_THREADS") || getenv("GLM_CPU_FIRST") || getenv("GLM_LANE_CPUS"))
            lane->start(env_int("GLM_CPU_THREADS", 22), env_int("GLM_CPU_FIRST", 1), &hxl);
        else {  // [glm-rel-host] the cores between the coordinator's and the pool's (1-22 on the 24-core box)
            lane->cpus = hcpu.lane;
            lane->start((int)hcpu.lane.size(), hcpu.lane.front(), &hxl);
        }
        if (pf_lane_rows > 0 && pf_lane_maxt > 0 && !W[0]->lane_alloc()) {  // review r21 M1: degrade, never abort
            fprintf(stderr, "[glm] warning: prefill CPU lane buffers could not be allocated; prefill lane off (GPU path)\n");
            pf_lane_rows = 0;
        }
    }
    decay = (float)env_double("GLM_LFU_DECAY", 0.99);
    use_graph = env_int("GLM_GRAPH", 1) != 0;
    admit_margin = (float)env_double("GLM_ADMIT_MARGIN", 0.5);
    pcie_share = 0.f;  // zero-copy GPU jobs would need the row-major layout (host copy is tile-major)
    prefetch = env_int("GLM_PREFETCH", 1) != 0;
    lookup = env_int("GLM_LOOKUP", 0) != 0;  // 3 trigram drafts: slower on the standard set (4-row unions)
    w8a8 = env_int("GLM_W8A8", 1) != 0;
    skip_tau = (float)env_double("GLM_SKIP_TAU", 0.10);  // round 13 knee under the Maya-M bar (lossy; was 0.06 since round 8); 0 = off
    if (skip_tau > 0) fprintf(stderr, "[glm] lossy skip (default, GLM_SKIP_TAU=0 off): cold experts with gate weight < %.3f are skipped\n", skip_tau);
    // round 17 (coordinator, lossy budget): the prefill is lossless by default. The tau 0.10 skip in a long prompt's
    // prefill changed answers (32K prompt: first token '<tool_call>' instead of 'OK' at ctx 163840; last-row KL vs
    // tau 0 0.92 / 1.89 at ctx 40960 / 163840); it bought only 1.3 / 3.6 / 5.7 % prefill speed at 8K / 32K / 110K.
    // GLM_PF_TAU=x sets a prefill threshold (lossy); decode keeps GLM_SKIP_TAU.
    pf_tau = (float)env_double("GLM_PF_TAU", 0.0);
    if (pf_tau > 0) fprintf(stderr, "[glm] lossy prefill skip (GLM_PF_TAU): cold experts with gate weight < %.3f are skipped\n", pf_tau);
    chain_raw = env_int("GLM_CHAIN_RAW", 0) != 0;
    // round 19 [glm-mtp-dev]: the draft chain on the device (needs graphs, the P2P all-reduce and one sequence)
    // (review r19 L5: the chain's exchanges use the LL protocol, so GLM_AR_LL=0 runs the per-pass host path)
    dev_chain = env_int("GLM_MTP_DEV", 1) != 0 && use_graph && p2p && ngpu > 1 && env_int("GLM_AR_P2P", 1) != 0 && nseq == 1 &&
                env_int("GLM_AR_LL", 1) != 0;
    chain_chk = dev_chain && env_int("GLM_MTP_DEV_CHK", 0) != 0;
    ar_ll = env_int("GLM_AR_LL", 1) != 0;
    ar_ll12 = env_int("GLM_AR_LL12", 1) != 0;
    pf_max = env_int("GLM_PF_MAX", 8);
    pf_early = env_int("GLM_PF_EARLY", 1);  // round 13: default at tau 0.10 (+1.5 %); GLM_PF_EARLY=0 off. Review r13b L5: in the opt-in wave / pair
    // modes (GLM_WAVE=1, GLM_SEQS=2) group 0 raises the next layer's flag before group 1's lane ends, so the prefetch is practically off there
    if (env_int("GLM_PFSTAT", 0) && lane) {  // round 9 timeline: TSC rate
        const auto a = std::chrono::steady_clock::now();
        const uint64_t t = __rdtsc();
        while (std::chrono::steady_clock::now() - a < std::chrono::milliseconds(20)) {}
        tsc_mhz = (double)(__rdtsc() - t) / std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count();
        tsc0 = __rdtsc(); clk0 = std::chrono::steady_clock::now();
        lane->tl_on = true;
    }
    admit_cap = env_int("GLM_ADMIT_CAP", 64);
    admit_lcap = env_int("GLM_ADMIT_LCAP", MXE);  // admissions per request (PCIe time per layer)
    // round 13: in-step admissions per request. Only under GLM_ADMIT_RULE=2 (default) does a background branch take the
    // rest (total still bounded by admit_lcap, so ICAP > LCAP has no effect); under rule 0 / 1 it is a second total cap
    admit_icap = std::max(0, env_int("GLM_ADMIT_ICAP", MXE));  // review r13b L2: negative = 0
    admit_effi = env_int("GLM_ADMIT_EFFI", 1);  // round 14 default (review r13b M1): skip-only cold experts get no in-step place (GLM_ADMIT_EFFI=0 off)
    admit_eff = env_int("GLM_ADMIT_EFF", 1);  // round 13 default: the lane-cost model counts only cold experts with a row above tau (GLM_ADMIT_EFF=0 off)
    admit_par = env_int("GLM_ADMIT_PAR", 1) != 0;
    admit_rule = env_int("GLM_ADMIT_RULE", 2);
    bg_blocks = env_int("GLM_ADMIT_BG_BLOCKS", 2);
    adm_tp = (float)env_double("GLM_ADMIT_TP_US", 190.0);
    adm_tg = (float)env_double("GLM_ADMIT_TG_US", 18.0);
    adm_tl = (float)env_double("GLM_ADMIT_TL_US", 170.0);  // round 16: 95 -> 170 (measured lane ~115 us/expert + tail; alternated fixed-text pair -0.5..-2.0 %)
    adm_hot = (float)env_double("GLM_ADMIT_HOT_US", 150.0);
    wave = env_int("GLM_WAVE", 0) != 0;
    side = env_int("GLM_SIDE", 1) != 0;
    lane_defer = env_int("GLM_LANE_DEFER", 0);  // round 15 gate (lossy); 2 = exact check of the plumbing
    if (lane_defer < 0 || lane_defer > 2) {  // review r15 L9 / r16 L3: out of range = off
        fprintf(stderr, "[glm] GLM_LANE_DEFER=%d: only 0 / 1 / 2, deferral off\n", lane_defer);
        lane_defer = 0;
    }
    if (lane_defer && st_nvec > 0) {  // [glm-steer] (review M1) the deferred lane rows would bypass the steering projection
        fprintf(stderr, "[glm] GLM_LANE_DEFER=%d is not supported with steering vectors loaded: deferral off\n", lane_defer);
        lane_defer = 0;
    }
    defer_w = (float)env_double("GLM_DEFER_W", 0.0);
    defer_min = env_int("GLM_DEFER_MIN", 0);
    if (!lane_defer && (defer_w > 0 || defer_min > 0))
        fprintf(stderr, "[glm] GLM_DEFER_W / GLM_DEFER_MIN are ignored without GLM_LANE_DEFER\n");
    def_split = lane_defer && (defer_w > 0 || defer_min > 0);
    if (def_split && !out2) {  // second lane pass output (host -> all ranks), only with the split deferral
        CUDA_CHECK(cudaHostAlloc(&out2, sizeof(MoeOut) * 2 * (NL + 1), cudaHostAllocPortable | cudaHostAllocMapped));
        memset((void*)out2, 0, sizeof(MoeOut) * 2 * (NL + 1));
    }
    if (lane_defer && (wave || nseq > 1))  // review r16 L3: only the plain single-sequence body defers
        fprintf(stderr, "[glm] GLM_LANE_DEFER=%d: wave steps (GLM_WAVE, m >= 2) and pair steps (GLM_SEQS=2) run without "
                "deferral; m = 1 / single-sequence steps still defer\n", lane_defer);
    mla_split = env_int("GLM_MLA_SPLIT", 1) != 0;
    mla_tc = env_int("GLM_MLA_DTC", 24);
    mla_ubf = env_int("GLM_MLA_UBF", 1) != 0;
    idx_skip = env_int("GLM_IDX_SKIP", 1) != 0;  // round 27 (D4 b)
    fuse_bnd = env_int("GLM_FUSE_BND", 1) != 0;
    fuse_kda = env_int("GLM_FUSE_KDA", 1);  // opt-in: ~1.5 us per layer, within noise
    conf_tau = (float)env_double("GLM_CONF_TAU", 0.7);  // 0: fixed k
    // round 11: up to 16 background admission copies per step deferred to the step boundary (DMA + untile next to the
    // lm_head / MTP), joined at the head of the next verify graph (GLM_BG_BOUND=0: in-step copies as in round 8)
    // r12 (review C1): the pair path (GLM_SEQS=2) has no boundary join, so the deferral is single-sequence only
    bg_bound = admit_rule == 2 && nseq == 1 ? std::max(0, std::min(BgList::CAP, env_int("GLM_BG_BOUND", 16))) : 0;
    bg_bound_blk = env_int("GLM_BG_BOUND_BLK", 24);
    bg_dma = env_int("GLM_BG_BOUND_DMA", 1) != 0;
    // round 17: per-layer waits for the boundary copies (DMA path, plain single-sequence body, wait point layer 3)
    bg_perl = bg_bound && bg_dma && !wave && env_int("GLM_BG_WAITL", 3) == 3 && env_int("GLM_BG_PERL", 1) != 0;  // round 17 default (Maya-like +3.7 %); 0 = the layer-3 wait
    if (!bg_need) {
        CUDA_CHECK(cudaHostAlloc(&bg_need, (NL + 1) * 4, cudaHostAllocPortable));
        memset(bg_need, 0, (NL + 1) * 4);
    }
    bg_sync = env_int("GLM_BG_SYNC", 0) != 0;
    if (const char* dl = getenv("GLM_DELAY")) sscanf(dl, "%d,%d,%d,%d", &dbg_delay[0], &dbg_delay[1], &dbg_delay[2], &dbg_delay[3]);
    dbg_slotchk = env_int("GLM_SLOTCHK", 0) != 0;
    if (const char* hg = getenv("GLM_HOG")) sscanf(hg, "%d,%d,%d", &dbg_hog[0], &dbg_hog[1], &dbg_hog[2]);
    // where the next verify waits for the boundary copies: 3 = before layer 3's plan (default; layers 0-2 overlap the
    // copies), -1 = graph head; -2 / -3 debug splits. Exact since the queue goes to the kernels by value (r11 race fix)
    // r12 (review C2): only 3 (= the first MoE layer, from the layer table) and -1 are exact; -2 / -3 are the bisect
    // splits and need GLM_BG_DEBUG=1; anything else would drop the wait or place it after plans that depend on it
    {
        int fm = 0;
        while (fm < nl && is_dense(fm)) fm++;
        const int wl = env_int("GLM_BG_WAITL", 3);
        const bool dbg = env_int("GLM_BG_DEBUG", 0) != 0;
        CHECK(wl == 3 || wl == -1 || (dbg && (wl == -2 || wl == -3)), "GLM_BG_WAITL=%d: use 3 (first MoE layer) or -1 (graph head)", wl);
        first_moe = wl == 3 ? fm : wl;
    }
    pfstat = env_int("GLM_PFSTAT", 0) != 0;
    kda_ptr = env_int("GLM_KDA_PTR", 1) != 0 && nseq == 1;
    fuse_commit = env_int("GLM_FUSE_COMMIT", 1) != 0 && nseq == 1;
    if (const char* sd = getenv("GLM_SKIPDUMP")) skip_dump = fopen(sd, "wb");  // round 17 gate
    if (const char* cl = getenv("GLM_CONF_LOG")) conf_log = fopen(cl, "a");  // opt-in: GPU-bound today (two passes ~25 ms GPU-only vs lane ~21 ms)
    wave_a = std::max(1, env_int("GLM_WAVE_A", 1));
    coord_stop = false;
    coord = std::thread([this] {
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(env_int("GLM_COORD_CPU", hcpu.coord), &cs);
        pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
        coord_loop();
    });
}

void Engine::policy_init() {
    score.assign((size_t)(NL + 1) * NE, 0.f);
    const char* pf = getenv("GLM_PRIOR");
    std::string path = pf ? pf : glm_data_file("expert_prior_gen.f32");
    FILE* f = fopen(path.c_str(), "rb");
    std::vector<float> prior((size_t)NL * NE, 0.f);
    if (f) {
        const size_t n = fread(prior.data(), 4, prior.size(), f);
        fclose(f);
        fprintf(stderr, "[glm] expert prior %s (%zu)\n", path.c_str(), n);
    } else fprintf(stderr, "[glm] no expert prior (%s): cache starts empty\n", path.c_str());
    // seed: the most frequent experts of the prior fill the slots
    std::vector<std::pair<float, int>> v;
    for (int l = 3; l < nl; l++)
        for (int e = 0; e < NE; e++) v.push_back({prior[(size_t)l * NE + e], l * NE + e});
    std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.first > b.first; });
    const int ns = (int)slot_owner.size();
    std::vector<int> use;  // round 26: the slots not under the held MLA pages, in order
    for (int s = 0; s < ns; s++) if (!slot_mla[s]) use.push_back(s);
    const int nseed = std::min<int>((int)use.size(), f ? (int)v.size() : 0);
    double tot = 0;
    for (auto& x : v) tot += x.first;
    for (int i = 0; i < nseed; i++) {
        const int key = v[i].second, s = use[i];
        slot_owner[s] = key;
        slot_of[key] = s;
        // steady-state decayed count of an expert picked with probability q per token: q / (1 - decay)
        score[key] = (float)(v[i].first / std::max(1e-9, tot) * TOPK * (nl - 3) / (1.0 - decay));
    }
    for (int i = nseed; i < (int)use.size(); i++) free_slots.push_back(use[i]);
    run_all([&](Worker& w) {
        std::vector<int> tab((size_t)(NL + 1) * NE, -1);
        if (mtp) for (int e = 0; e < NE; e++) tab[(size_t)MTP_L * NE + e] = e;  // MTP experts: resident slab
        for (int i = 0; i < nseed; i++) {
            const int s = use[i];
            tab[slot_owner[s]] = s;
            const int l = slot_owner[s] / NE, e = slot_owner[s] % NE;
            const char* src = hx_layer[l] + (size_t)e * hxl.stride + hxl.off[w.p.rank];
            const SliceL& hs = hxl.lay(hx_layer[l] + (size_t)e * hxl.stride, w.p.rank);
            char* dst = w.slab + (size_t)s * w.sl.bytes;
            CUDA_CHECK(cudaMemcpyAsync(w.stage[0], src, hs.bytes, cudaMemcpyHostToDevice, w.cst));  // DMA, then untile
            untile(w.stage[0], dst, w.sl, 64, w.cst, &hs);
        }
        CUDA_CHECK(cudaMemcpyAsync(w.slots_all, tab.data(), tab.size() * 4, cudaMemcpyHostToDevice, w.cst));
        CUDA_CHECK(cudaStreamSynchronize(w.cst));
    });
    fprintf(stderr, "[glm] cache seeded: %d of %d slots\n", nseed, ns);
    if (env_int("GLM_TAU_ALL", 0) && skip_tau > 0) {  // round 17 gate: the skip rule without residency (KL gate only)
        const float v = skip_tau * RSF;
        run_all([&](Worker&) { set_tau_all(v); });
        fprintf(stderr, "[glm] GLM_TAU_ALL=1: every pick with weight < %.3f is skipped (resident ones too)\n", skip_tau);
    }
    pf_last1 = env_int("GLM_PF_LAST1", 1) != 0;
    det = env_int("GLM_DET", 1);
    if (det && nseq > 1) {  // the sequences share one cache: each one's residency depends on the other's tokens
        fprintf(stderr, "[glm] GLM_SEQS=%d: the cache is shared, so greedy output is not independent of the other sequence (GLM_DET off)\n", nseq);
        det = 0;
    }
    canon_owner = slot_owner;
    canon_free = free_slots;
    canon_score = score;
    canon_rng = rng;
    if (!det) fprintf(stderr, "[glm] GLM_DET=0: the expert cache carries over between sequences (greedy output can depend on earlier requests)\n");
}

int Engine::admit(int key, const int* now, int nnow, int* vkey) {
    *vkey = -1;
    if (!free_slots.empty()) {
        const int s = free_slots.back();
        free_slots.pop_back();
        return s;
    }
    const int ns = (int)slot_owner.size();
    if (!ns) return -1;
    int best = -1;
    float bs = 1e30f;
    // review r26-5: a draw on a slot without an expert (held by the MLA region at long context, ~20 % of the slots at
    // 262K) is drawn again (at most 128 draws), so the victim is still the best of 32 candidates; without such slots
    // the draws, and so the admissions, are the same as before
    for (int i = 0, t = 0; i < 32 && t < 128; t++) {
        const int s = (int)(rng() % ns);
        const int k = slot_owner[s];
        if (k < 0) continue;
        i++;
        if (bg_pend[s]) continue;  // round 11: a background copy into this slot is still pending (this step)
        bool used = false;
        for (int j = 0; j < nnow; j++) used |= now[j] == k;
        if (used) continue;
        if (score[k] < bs) { bs = score[k]; best = s; }
    }
    if (best < 0 || score[key] < bs + admit_margin) return -1;
    *vkey = slot_owner[best];
    return best;
}

void Engine::coord_loop() {
    const char* ex[MXE];
    int enr[MXE], erows[MXE * CpuLane::MR];
    float ew[MXE * CpuLane::MR];
    int padm[MXE], npadm = 0;  // keys admitted by the previous request (their copies / GEMVs may still be running)
    const char* pfl[MXE];      // last prefetch list (usefulness statistics) and the lane's touched bytes before it
    int npf = 0;
    unsigned long long pb0 = 0;
    unsigned s_done = 0;
    const long coord_spin = idle_spin_us("GLM_COORD_SPIN_US");
    while (!coord_stop) {
        const unsigned s = s_done + 1;
        int budget = admit_cap;
        int ng = 1;
        npadm = 0;
        for (int l = 3; l < nl; l++)
            for (int g = 0; g < ng; g++) {
                const int qi = g * (NL + 1) + l;
                MoeReq* r = req + qi;
                const auto tw = std::chrono::steady_clock::now();
                if (hts && g == 0) hts[l * 8 + 3] = rt_ns();
                if (l == 3 && g == 0) {  // [glm-idle] the step is not issued yet: spin GLM_COORD_SPIN_US, then block
                    unsigned go = coord_go.load(std::memory_order_acquire);
                    while ((int)(go - s) < 0) go = coord_gate.wait(coord_go, go, coord_spin);
                }
                while (*(volatile unsigned*)&r->seq != s) {
                    if (coord_stop) return;
                    _mm_pause();
                }
                const auto tc = std::chrono::steady_clock::now();
                const uint64_t tc_t = __rdtsc();
                if (hts && g == 0) hts[l * 8 + 0] = rt_ns();
                if (l > 3) st_wait_us += std::chrono::duration<double, std::micro>(tc - tw).count();
                std::atomic_thread_fence(std::memory_order_acquire);
                if (l == 3 && g == 0) {
                    ng = wave_cur.load(std::memory_order_acquire) ? 2 : 1;

                }
                MoeDec* d = dec + qi;
                const int m = r->m;
                int keys[MR * TOPK + MXE];
                for (int i = 0; i < m; i++)
                    for (int k = 0; k < TOPK; k++) {
                        keys[i * TOPK + k] = l * NE + r->ids[i][k];
                        score[keys[i * TOPK + k]] += 1.f;
                        if (r->hot[i][k]) st_hit++;
                        else st_miss++;
                    }
                int nkeys = m * TOPK;
                for (int i = 0; i < npadm; i++) keys[nkeys++] = padm[i];
                int nadm = 0, nex = 0, nzc = 0, nbg = 0;
                int bge[MXE], bgs[MXE], bgv[MXE];
                bool effc[MXE];  // round 14: cold expert c has a row >= tau (the lane would compute it)
                for (int c = 0; c < r->ncold; c++) {
                    bool any = skip_tau <= 0;
                    // review r14 L4: the lane's own predicate (`cw < thr` skips), so a NaN weight counts as kept on both sides
                    for (int i = 0; i < r->cnr[c] && !any; i++) any = !(r->cw[c][i] < skip_tau * RSF);
                    effc[c] = any;
                }
                int lcap = std::min(admit_lcap, admit_icap);  // round 13: in-step cap (GLM_ADMIT_ICAP); background keeps admit_lcap
                if (admit_rule) {  // largest a whose PCIe copies + GEMVs end inside the lane of the other nc - a effective experts
                    int nc = r->ncold;
                    // round 13 (GLM_ADMIT_EFF): skipped experts cost the lane nothing. Review r13b L3: only under rule 2,
                    // where skip-only experts still reach the cache through the background branch (rule 1 has none)
                    if (admit_eff && skip_tau > 0 && admit_rule == 2) {
                        nc = 0;
                        for (int c = 0; c < r->ncold; c++) nc += effc[c];
                    }
                    const float hot = adm_hot, tg = adm_tg;  // round-8 constants (row-dependent terms: [glm-admit-l1] ❌)
                    int a = 0;
                    while (a < nc &&
                           std::max(hot, (a + 1) * adm_tp) + (a + 1) * tg <=
                               std::max(hot, (nc - a - 1) * adm_tl))
                        a++;
                    lcap = std::min(lcap, a);
                }
                // PCIe share: the first experts that are not admitted go to the GPUs (zero-copy), the rest to the CPU lane
                int zmax = (int)std::lround(pcie_share * r->ncold);
                npadm = 0;
                // round 17 gate record (GLM_SKIPDUMP): step, layer, lane experts, partly skipped rows (their expert is
                // read anyway) and fully skipped experts (sum of w^2, rows)
                struct { int s, l, nlane, npart; float epart; int nfull; float fe[16]; int fn[16]; } sk{};
                sk.s = (int)s; sk.l = l;
                for (int c = 0; c < r->ncold; c++) {
                    const int key = l * NE + r->ce[c];
                    int vkey = -1, slot = -1;
                    bool bg = false;
                    // review r14 L1: EFFI only under rule 2 (rule 0 / 1 have no background branch, so skip-only experts
                    // would never reach the cache); L2: the in-step test also keeps the total under admit_lcap
                    if (budget > 0 && nadm < lcap && nadm + nbg < admit_lcap &&
                               (!admit_effi || admit_rule != 2 || effc[c]))
                        slot = admit(key, keys, nkeys, &vkey);
                    else if (admit_rule == 2 && budget > 0 && nadm + nbg < admit_lcap) {
                        slot = admit(key, keys, nkeys, &vkey);
                        bg = slot >= 0;
                    }
                    if (bg) {  // copied in the background; the lane computes its rows below
                        budget--;
                        st_admit++;
                        st_bg++;
                        st_bg_so += !effc[c];
                        padm[npadm++] = key;
                        bge[nbg] = c; bgs[nbg] = slot; bgv[nbg] = vkey; nbg++;
                        bg_pend[slot] = 1;
                        bg_pl.push_back(slot);
                        if (vkey >= 0) slot_of[vkey] = -1;
                        slot_of[key] = slot;
                        slot_owner[slot] = key;
                    }
                    if (slot >= 0 && !bg) {
                        budget--;
                        st_admit++;
                        st_ins++;
                        st_ins_so += !effc[c];
                        padm[npadm++] = key;
                        d->e[nadm] = r->ce[c];
                        d->slot[nadm] = slot;
                        d->vl[nadm] = vkey >= 0 ? vkey / NE : -1;
                        d->ve[nadm] = vkey >= 0 ? vkey % NE : -1;
                        d->nr[nadm] = r->cnr[c];
                        for (int i = 0; i < r->cnr[c]; i++) { d->row[nadm][i] = r->crow[c][i]; d->w[nadm][i] = r->cw[c][i]; }
                        nadm++;
                        if (vkey >= 0) slot_of[vkey] = -1;
                        slot_of[key] = slot;
                        slot_owner[slot] = key;
                    } else if (nzc < zmax) {
                        d->ze[nzc] = r->ce[c];
                        d->znr[nzc] = r->cnr[c];
                        for (int i = 0; i < r->cnr[c]; i++) { d->zrow[nzc][i] = r->crow[c][i]; d->zw[nzc][i] = r->cw[c][i]; }
                        nzc++;
                    } else {
                        // lossy skip, default tau 0.10 since round 13 (GLM_SKIP_TAU=0.06: round-8 default, 0: off): drop the rows whose gate weight is below tau
                        int nr = 0;
                        float e2 = 0.f;
                        int ns_ = 0;
                        for (int i = 0; i < r->cnr[c]; i++) {
                            if (r->cw[c][i] < skip_tau * RSF) {  // tau on the normalised weights
                                st_skip++;
                                const float wn = r->cw[c][i] / RSF;
                                e2 += wn * wn; ns_++;
                                continue;
                            }
                            erows[nex * CpuLane::MR + nr] = r->crow[c][i];
                            ew[nex * CpuLane::MR + nr] = r->cw[c][i];
                            nr++;
                        }
                        if (skip_dump && g == 0) {
                            if (nr) { sk.nlane++; sk.npart += ns_; sk.epart += e2; }
                            else if (sk.nfull < 16) { sk.fe[sk.nfull] = e2; sk.fn[sk.nfull] = ns_; sk.nfull++; }
                        }
                        if (nr) {
                            ex[nex] = hx_layer[l] + (size_t)r->ce[c] * hxl.stride;
                            enr[nex] = nr;
                            nex++;
                        }
                    }
                }
                if (skip_dump && g == 0) { fwrite(&sk, sizeof sk, 1, skip_dump); if (l + 1 == nl) fflush(skip_dump); }  // review r17 L11
                // round 11 (GLM_BG_BOUND): background copies deferred to the step boundary while the queue has room;
                // their victims are still released here (k_admit_fin), the copy + slot entry land at the boundary
                int nde = bg_bound ? std::max(0, std::min(nbg, bg_bound - bgq->n)) : 0;
                for (int i = 0; i < nbg; i++) {
                    const int j = nadm + i;
                    d->e[j] = r->ce[bge[i]];
                    d->slot[j] = bgs[i];
                    d->vl[j] = bgv[i] >= 0 ? bgv[i] / NE : -1;
                    d->ve[j] = bgv[i] >= 0 ? bgv[i] % NE : -1;
                    d->nr[j] = 0;
                    if (i >= nbg - nde) {
                        const int q = bgq->n++;
                        bgq->l[q] = l; bgq->e[q] = r->ce[bge[i]]; bgq->slot[q] = bgs[i];
                    }
                }
                d->l = l;
                d->nbgd = nde;
                nbg -= nde;
                d->nbg = nbg;
                d->nadm = nadm;
                d->nzc = nzc;
                st_zc += nzc;
                std::atomic_thread_fence(std::memory_order_release);
                *(volatile unsigned*)&d->seq = s;
                if (hts && g == 0) hts[l * 8 + 1] = rt_ns();
                st_cpu += nex;
                for (int i = 0; i < nex; i++) st_cpu_rows += enr[i];
                for (int i = 0; i < nadm; i++) st_adm_rows += d->nr[i];
                const auto t0 = std::chrono::steady_clock::now();
                const uint64_t t0_t = __rdtsc();
                const bool had_pf = npf != 0;
                lane->wait();  // a prefetch of this layer (if any) has stopped
                if (lane->tl_on && g == 0 && l > 3) {
                    const uint64_t nowt = __rdtsc();
                    const double us_dec = std::chrono::duration<double, std::micro>(t0 - tc).count();
                    st_tl[0] += us_dec;  // request -> decisions published
                    st_tl[1] += (double)(nowt - t0_t) / tsc_mhz;  // prefetch stop wait
                    if (had_pf) {
                        bool all_ex = true;
                        uint64_t mx = 0;
                        for (int i = 0; i < lane->nth; i++) { all_ex &= !lane->pf_ab[i]; mx = std::max(mx, lane->pf_end[i]); }
                        if (all_ex) { st_tl[2] += std::max(0.0, ((double)tc_t - (double)mx) / tsc_mhz); st_tl[3] += 1; }  // prefetch ran dry
                        // per-thread spread of the prefetch ends (threads that ran dry before the abort)
                        double idle = 0;
                        for (int i = 0; i < lane->nth; i++)
                            if (!lane->pf_ab[i]) idle += std::max(0.0, ((double)tc_t - (double)lane->pf_end[i]) / tsc_mhz);
                        st_tl[4] += idle / lane->nth;
                        if (!all_ex) st_tl[9] += std::max(0.0, ((double)mx - (double)tc_t) / tsc_mhz);  // last thread's abort latency
                    } else st_tl[5] += std::chrono::duration<double, std::micro>(tc - t_lane_end).count();  // no prefetch at all
                    st_tl[6] += std::chrono::duration<double, std::micro>(tc - t_lane_end).count();  // GPU window
                    st_tl[7] += 1;
                }
                if (hts && g == 0) hts[l * 8 + 4] = rt_ns();
                if (npf && g == 0) {  // prefetch usefulness: experts covered in list order (threads advance together)
                    const double xb = (double)hxl.stride;
                    double cov = (double)(lane->pbytes.load() - pb0) / xb;
                    for (int i = 0; i < npf && cov > 0; i++) {
                        const double f = std::min(1.0, cov);
                        cov -= 1.0;
                        bool used = false;
                        for (int j = 0; j < nex; j++) used |= ex[j] == pfl[i];
                        st_pf_cov += f;
                        if (used) st_pf_use += f;
                        else {  // round 9 audit: why the prefetched bytes were not used by the lane
                            const int e = (int)((pfl[i] - hx_layer[l]) / hxl.stride), key = l * NE + e;
                            bool routed = false, rt = false, cold = false;
                            for (int j = 0; j < m * TOPK; j++) routed |= keys[j] == key;
                            for (int j = 0; j < nadm; j++) rt |= d->e[j] == e;
                            for (int c = 0; c < r->ncold; c++) cold |= r->ce[c] == e;
                            const int why = !routed ? 0 : rt ? 1 : cold ? 2 : 3;  // mispredicted / admitted / skipped / hot
                            st_pf_why[why] += f;
                        }
                        st_pf_rank[std::min(i, 7)] += f;
                        if (used) st_pf_rank_use[std::min(i, 7)] += f;
                    }
                    npf = 0;
                }
                if (g == 0) {  // round 9 audit: lane experts that the previous step's lane also computed at this layer
                    auto& pv = prev_ex[l];
                    int hitp = 0;
                    for (int i = 0; i < nex; i++)
                        for (const char* q : pv) hitp += q == ex[i];
                    st_reuse[std::min(l - 3, 3)][0] += hitp;
                    st_reuse[std::min(l - 3, 3)][1] += nex;
                    pv.assign(ex, ex + nex);
                    if (l == 3 && t_last_lane.time_since_epoch().count()) {
                        const double b = std::chrono::duration<double, std::micro>(tc - t_last_lane).count();
                        if (b < 1e5) st_bound_us += b;  // not across generate calls
                    }
                }
                // round 16 split deferral: exact part (A) first, the deferred part (B) after it into out2 (single sequence)
                const bool spl = def_split && ng == 1 && l + 1 < nl;
                int na = nex;
                if (spl) {
                    const float wth = defer_w > 0 ? defer_w * RSF : 1e30f;
                    const bool big = nex >= defer_min;
                    const char* tx[MXE]; int tn[MXE], tr[MXE * CpuLane::MR]; float tw[MXE * CpuLane::MR];
                    int nb = 0;
                    na = 0;
                    for (int pass = 0; pass < 2; pass++)
                        for (int i = 0; i < nex; i++) {
                            float mw = 0.f;
                            for (int j = 0; j < enr[i]; j++) mw = std::max(mw, ew[i * CpuLane::MR + j]);
                            const bool defd = big && mw < wth;
                            if (defd != (pass == 1)) continue;
                            const int o = pass ? na + nb : na;
                            tx[o] = ex[i]; tn[o] = enr[i];
                            for (int j = 0; j < enr[i]; j++) { tr[o * CpuLane::MR + j] = erows[i * CpuLane::MR + j]; tw[o * CpuLane::MR + j] = ew[i * CpuLane::MR + j]; }
                            if (pass) { nb++; st_defb_rows += enr[i]; } else na++;
                        }
                    for (int i = 0; i < nex; i++) {
                        ex[i] = tx[i]; enr[i] = tn[i];
                        for (int j = 0; j < tn[i]; j++) { erows[i * CpuLane::MR + j] = tr[i * CpuLane::MR + j]; ew[i * CpuLane::MR + j] = tw[i * CpuLane::MR + j]; }
                    }
                    st_defa += na;
                    st_defb += nb;
                }
                lane->run_rows(&r->x[0][0], m, na, ex, enr, erows, ew, &out[qi].y[0][0]);
                if (spl) {
                    std::atomic_thread_fence(std::memory_order_release);
                    *(volatile unsigned*)&out[qi].seq = s;
                    lane->run_rows(&r->x[0][0], m, nex - na, ex + na, enr + na, erows + na * CpuLane::MR, ew + na * CpuLane::MR,
                                   &out2[qi].y[0][0]);
                    std::atomic_thread_fence(std::memory_order_release);
                    *(volatile unsigned*)&out2[qi].seq = s;
                }
                if (g == 0 && l == nl - 1) t_last_lane = std::chrono::steady_clock::now();
                if (g == 0) t_lane_end = std::chrono::steady_clock::now();
                st_cpu_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                std::atomic_thread_fence(std::memory_order_release);
                *(volatile unsigned*)&out[qi].seq = s;
                if (hts && g == 0) hts[l * 8 + 2] = rt_ns();
                // prefetch after the last group of the layer: group 0's prediction of the next layer, until group 0's
                // next request lands
                if (prefetch && g == ng - 1 && l + 1 < nl) {
                    MoeReq* r0 = req + l;  // group 0's request of this layer (pids = its router(l + 1) prediction)
                    while (*(volatile unsigned*)&r0->pseq != s) _mm_pause();
                    std::atomic_thread_fence(std::memory_order_acquire);
                    const char* pl[MXE];
                    int np = 0;
                    const int m0 = r0->m;
                    for (int k = 0; k < TOPK && np < pf_max; k++)
                        for (int i = 0; i < m0 && np < pf_max; i++) {
                            const int e = r0->pids[i][k], key = (l + 1) * NE + e;
                            if (slot_of[key] >= 0) continue;
                            const char* p_ = hx_layer[l + 1] + (size_t)e * hxl.stride;
                            bool dup = false;
                            for (int j = 0; j < np; j++) dup |= pl[j] == p_;
                            if (!dup) pl[np++] = p_;
                        }
                    MoeReq* rn = req + l + 1;
                    const unsigned cur = *(volatile unsigned*)&rn->seq;
                    const unsigned ecur = *(volatile unsigned*)&rn->eseq;
                    if (cur != s && np && (!pf_early || ecur != s)) {  // the next request is not there yet
                        st_pf += np;
                        npf = np;
                        for (int j = 0; j < np; j++) pfl[j] = pl[j];
                        pb0 = lane->pbytes.load();
                        if (lane->tl_on) st_tl[8] += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_lane_end).count();
                        if (pf_early) lane->prefetch(np, pl, &rn->eseq, ecur);
                        else lane->prefetch(np, pl, &rn->seq, cur);
                    }
                }
            }
        // round 17 (review r17 L4 / L5): the per-step decay at the end of the step, before it is reported done, so a
        // restore or seed (which waits for done) never races it, nothing runs while the GPU waits at layer 3, and the
        // first step after a seed / restore sees the counts undecayed (= the round-16 order)
        for (auto& x : score) x *= decay;
        s_done = s;
        coord_done.store(s, std::memory_order_release);
    }
}

