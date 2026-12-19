// gpt-oss engine: Engine construction. Lines 1780-2176 of src/gptoss/gptoss.cu before the split.
// Holds: Engine::Engine, build (cards, plan, load, graphs), Engine::~Engine, Impl::~Impl, getters, Engine::truncate.
// A piece of engine.cu, included there inside namespace gptoss after prefill.cuh; not a standalone header.
// ---------------------------------------------------------------- Engine
static void build(Impl& m, const Config& cfg);
Engine::Engine(const Config& cfg) : p_(new Impl) {
    try {
        build(*p_, cfg);
    } catch (...) {
        delete p_;
        throw;
    }
    if (p_->cfg.verbose) fprintf(stderr, "gptoss: ready in %.1f s, context %d rows\n%s", p_->load_s, p_->cfg.max_ctx, vram_table().c_str());
}
static void build(Impl& m, const Config& cfg) {
    const auto t0 = clk::now();
    m.cfg = cfg;
    if (const char* v = getenv("GPTOSS_PF_GEMM")) m.cfg.pf_gemm = std::max(1, std::min(5, atoi(v)));
    if (const char* v = getenv("GPTOSS_PF_GU_EP")) m.cfg.pf_gu_ep = atoi(v) != 0;
    if (const char* v = getenv("GPTOSS_PF_NLANES")) m.cfg.pf_nlanes = std::max(0, std::min(MAXLN, atoi(v)));
    if (const char* v = getenv("GPTOSS_PF_STAGGER")) m.cfg.pf_stagger = atoi(v);
    if (const char* v = getenv("GPTOSS_TAILPF_DN_MB")) m.cfg.tailpf_dn = (size_t)(atof(v) * 1048576.0);
    if (const char* v = getenv("GPTOSS_SLOTS"); v && *v) m.cfg.slots = std::max(1, std::min(16, atoi(v)));   // (review r6 L4: as the C API, empty = the caller's count)
    if (const char* v = getenv("GPTOSS_ROW_UNION")) m.cfg.row_union = atoi(v) != 0;
    if (const char* v = getenv("GPTOSS_SLOT_ORDER")) m.cfg.slot_order = atoi(v) != 0;
    if (const char* v = getenv("GPTOSS_AR_TRAIL")) m.cfg.ar_trail = atoi(v);
    if (const char* v = getenv("GPTOSS_ATTN_GRID")) m.cfg.attn_grid = atoi(v) != 0;
    if (const char* v = getenv("GPTOSS_ATTN_EP")) m.cfg.attn_ep = atoi(v) != 0;
    if (const char* v = getenv("GPTOSS_ROUTER_R")) m.cfg.router_r = atoi(v) != 0;
    if (const char* v = getenv("GPTOSS_AR_PUSH")) m.cfg.ar_push = atoi(v);
    if (const char* v = getenv("GPTOSS_XREG")) m.cfg.xreg = atoi(v) != 0;
    if (const char* v = getenv("GPTOSS_PF_DN_KB")) m.cfg.pf_dn = (size_t)atoi(v) * 1024;
    if (const char* v = getenv("GPTOSS_DN_OLD")) m.cfg.dn_old = atoi(v) != 0;
    if (const char* v = getenv("GPTOSS_TAILPF_MB")) m.cfg.tailpf = (size_t)(atof(v) * 1048576.0);
    if (const char* v = getenv("GPTOSS_LM_SCREEN")) m.cfg.lm_screen_mma = std::string(v) != "scalar";
    if (const char* v = getenv("GPTOSS_DENSE_MMA")) m.cfg.dense_mma = std::max(0, std::min(2, atoi(v)));
    if (const char* v = getenv("GPTOSS_KV")) {
        const std::string a = v;
        GCHECK(a == "fp8" || a == "k12" || a == "fp8sim" || a == "bf16" || a.empty(), "GPTOSS_KV=%s: bf16 (default), k12, fp8 or fp8sim", v);   // review r11 L2
        m.cfg.kv8 = a == "fp8" ? 1 : a == "fp8sim" ? 2 : a == "k12" ? 3 : 0;
    }
    if (const char* v = getenv("GPTOSS_KV_SIM")) m.cfg.kv8_sim = atoi(v);
    if (const char* v = getenv("GPTOSS_ATTN")) m.cfg.attn_win = std::string(v) == "win";
    if (const char* v = getenv("GPTOSS_PF_MOE")) m.cfg.pf_fused = std::string(v) != "blas";
    if (const char* v = getenv("GPTOSS_DENSE")) m.cfg.dense12 = std::string(v) == "12";
    if (const char* v = getenv("GPTOSS_LM")) m.cfg.lm2 = std::string(v) != "full";
    if (const char* v = getenv("GPTOSS_SAMP")) m.cfg.samp2 = std::string(v) != "full";   // [gptoss-r15-samp2]
    if (const char* v = getenv("GPTOSS_AR")) m.cfg.ar_split = std::string(v) == "split";
    if (const char* v = getenv("GPTOSS_PF_ATTN")) {
        const std::string a = v;
        m.cfg.pf_attn = a == "sgemm" || a == "blas" ? 0 : a == "flash" ? 1 : a == "flash2" ? 2 : a == "flashq" ? 3 : a == "flashx" ? 4 : -1;
        GCHECK(m.cfg.pf_attn >= 0, "GPTOSS_PF_ATTN=%s: use sgemm, flash, flash2, flashq or flashx", v);
    }
    if (const char* v = getenv("GPTOSS_PF_ROUTE")) m.cfg.pf_route = std::string(v) != "host";
    if (const char* v = getenv("GPTOSS_PF_SKIP")) m.cfg.pf_skip = atoi(v) != 0;
    if (const char* v = getenv("GPTOSS_PF_LANES")) m.cfg.pf_lanes = atoi(v) != 0;
    if (const char* v = getenv("GPTOSS_PF_AR")) {
        m.cfg.pf_rs = std::string(v) != "pull";
        m.cfg.pf_owner = std::string(v) != "pull" && std::string(v) != "rs";
    }
    if (const char* v = getenv("GPTOSS_AR_CLEAR")) m.cfg.ar_clear = std::max(1L, atol(v));
    m.cfg.ar_clear = std::min(1L << 23, std::max(1L, m.cfg.ar_clear));   // (a word must stay younger than 2^24 launches, also when set in code: second review L1)
    if (const char* v = getenv("GPTOSS_STEP0")) m.cfg.step0 = (unsigned)strtoul(v, nullptr, 10);
    if (const char* v = getenv("GPTOSS_PF_HOSTLANES")) m.cfg.pf_hostlanes = atoi(v) != 0;
    if (const char* v = getenv("GPTOSS_COMM")) m.cfg.comm = std::string(v) == "p2p" ? 1 : std::string(v) == "host" ? 2 : 0;
    m.ngpu = (int)cfg.devices.size();
    GCHECK(m.cfg.pf_attn >= 0 && m.cfg.pf_attn <= 4 && m.cfg.pf_gemm >= 1 && m.cfg.pf_gemm <= 5, "pf_attn 0..4, pf_gemm 1..5");
    GCHECK(cfg.chunk >= 1 && cfg.chunk <= 10240 && cfg.max_ctx >= 256, "chunk 1..10240, max_ctx >= 256");
    GCHECK(!cfg.devices.empty() && cfg.devices.size() <= 4, "1..4 cards");
    for (size_t i = 0; i < cfg.devices.size(); i++)
        for (size_t j = 0; j < i; j++) GCHECK(cfg.devices[i] != cfg.devices[j], "card %d listed twice", cfg.devices[i]);
    // the files first: a missing or broken model fails before any card is touched
    m.files.open_dir(cfg.model_dir);
    m.embed = (const uint16_t*)m.files.get("model.embed_tokens.weight", "BF16", (size_t)VOCAB * H * 2, {VOCAB, H}).p;
    if (const char* v = getenv("GPTOSS_DFLASH")) m.cfg.dflash_dir = v;   // [gptoss-r15-dflash]
    if (const char* v = getenv("GPTOSS_DF_CTX")) m.cfg.df_ctx = atoi(v);
    if (!m.cfg.dflash_dir.empty()) {   // (review L7) a drafter that cannot be used leaves the engine without it, never fails the load
        std::string why;
        std::ifstream cf(m.cfg.dflash_dir + "/config.json");
        std::string js((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>()), c;
        for (char ch : js)
            if (!isspace((unsigned char)ch)) c += ch;
        if (c.empty()) why = "no config.json";
        for (const char* k : {"\"num_hidden_layers\":8", "\"hidden_size\":2880", "\"intermediate_size\":7680", "\"num_attention_heads\":64",
                              "\"num_key_value_heads\":8", "\"head_dim\":64", "\"mask_token_id\":200000", "\"target_layer_ids\":[1,9,17,25,33]",
                              "\"rope_theta\":150000", "\"factor\":32.0", "\"original_max_position_embeddings\":4096"})
            if (why.empty() && c.find(k) == std::string::npos) why = std::string("config.json lacks ") + k;
        if (why.empty()) {
            try {
                m.dfiles.open_file(m.cfg.dflash_dir + "/model.safetensors");
            } catch (const std::exception& ex) {
                why = ex.what();
            }
        }
        if (!why.empty()) {
            fprintf(stderr, "gptoss: drafter %s not loaded: %s\n", m.cfg.dflash_dir.c_str(), why.c_str());
            m.cfg.dflash_dir.clear();
        }
    }
    int ndev = 0;
    CU(cudaGetDeviceCount(&ndev));
    // device routing needs bit-identical router logits (cuBLAS) on every card: only promised for the same GPU model
    // (review r4 M1); mixed cards route on the host
    if (m.cfg.pf_route) {
        cudaDeviceProp p0{};
        for (size_t i = 0; i < cfg.devices.size(); i++) {
            GCHECK(cfg.devices[i] >= 0 && cfg.devices[i] < ndev, "device %d not visible (%d devices; is CUDA_VISIBLE_DEVICES set?)", cfg.devices[i], ndev);
            cudaDeviceProp pi{};
            CU(cudaGetDeviceProperties(&pi, cfg.devices[i]));
            if (i == 0)
                p0 = pi;
            else if (strcmp(pi.name, p0.name) != 0 || pi.multiProcessorCount != p0.multiProcessorCount || pi.major != p0.major || pi.minor != p0.minor)
                m.cfg.pf_route = false;
        }
        if (!m.cfg.pf_route && m.cfg.verbose) fprintf(stderr, "gptoss: the cards are not one model: prefill routing on the host\n");
    }
    {   // [gptoss-rel1-arch] the build has sm_86 code only (8.0 cards cannot run it), and the certified two-stage head's
        // 1 % rounding margin was measured on RTX 3090 tensor cores: 8.7 / 8.9 cards run the sm_86 code with the full
        // head (exact by construction), untested; other generations are not supported in 1.5 (review rel1 M5)
        bool other = false;
        for (int d : cfg.devices) {
            GCHECK(d >= 0 && d < ndev, "device %d not visible (%d devices; is CUDA_VISIBLE_DEVICES set?)", d, ndev);
            cudaDeviceProp pi{};
            CU(cudaGetDeviceProperties(&pi, d));
            GCHECK(pi.major == 8 && pi.minor >= 6, "card %d (%s) is compute capability %d.%d: gpt-oss-120B supports "
                   "compute capability 8.6 (RTX 3090 class; 8.9 runs untested) in this release", d, pi.name, pi.major, pi.minor);
            other = other || pi.minor != 6;
        }
        if (other) {
            const bool lm_set = getenv("GPTOSS_LM") != nullptr, samp_set = getenv("GPTOSS_SAMP") != nullptr;
            if (!lm_set) m.cfg.lm2 = false;
            if (!samp_set) m.cfg.samp2 = false;
            if (!getenv("GPTOSS_LM_SCREEN")) m.cfg.lm_screen_mma = false;
            fprintf(stderr, "gptoss: not every card is compute capability 8.6 (RTX 3090 class): the output head runs in full "
                    "(%s), untested on these cards\n", lm_set || samp_set ? "except where GPTOSS_LM / GPTOSS_SAMP say otherwise"
                    : "the two-stage head's margin was measured on RTX 3090s only");
        }
    }
    // [gptoss-rel1-cards] the weights split over 2..4 cards (one card cannot hold its share: 90 MLP blocks per card > 45);
    // tested on exactly three 24 GB cards
    GCHECK(cfg.devices.size() >= 2, "gpt-oss-120B needs 2 to 4 cards with together more than %.0f GB free (the weights) "
           "plus room for the context (tested: three 24 GB RTX 3090s); 1 card given", m.files.total_bytes() / 1e9);
    if (cfg.devices.size() != 3)
        fprintf(stderr, "gptoss: WARNING %zu cards: accepted, but only three cards are tested\n", cfg.devices.size());
    std::vector<long long> free_mb;
    for (int d : cfg.devices) {
        GCHECK(d >= 0 && d < ndev, "device %d not visible (%d devices; is CUDA_VISIBLE_DEVICES set?)", d, ndev);
        // flags before the context exists (review L8); a context another engine of this process made keeps its own
        if (cudaInitDevice(d, cudaDeviceScheduleSpin | cudaDeviceMapHost, cudaInitDeviceFlagsAreValid) != cudaSuccess) {
            cudaGetLastError();
            if (cfg.verbose) fprintf(stderr, "gptoss: card %d keeps its existing scheduling flags\n", d);
        }
        CU(cudaSetDevice(d));
        size_t f = 0, t = 0;
        CU(cudaMemGetInfo(&f, &t));
        free_mb.push_back((long long)(f >> 20));
    }
    bool can = true;
    for (int a : cfg.devices)
        for (int b : cfg.devices) {
            int ok = 1;
            if (a != b) CU(cudaDeviceCanAccessPeer(&ok, a, b));
            can = can && ok;
        }
    GCHECK(can || m.cfg.comm != 1, "GPTOSS_COMM=p2p, but not every pair of cards has peer access");
    m.p2p = can && m.cfg.comm != 2;
    if (!m.p2p) m.cfg.ar_split = false;   // (the split all-reduce exists over P2P only: review rel2 L2)
    {   // lanes of a prefill chunk (round 14): the scratch of one compute step holds lane_cap rows
        if (!m.lanes_on()) m.cfg.chunk = std::min(m.cfg.chunk, 4096);   // one lane per chunk: its scratch is the chunk's
        m.cfg.pf_nlanes = std::max(0, std::min(MAXLN, m.cfg.pf_nlanes));   // also when set in code (review r14 L3)
        const int C = m.cfg.chunk, fn = m.cfg.pf_nlanes;
        m.lane_cap = !m.lanes_on() ? C : fn > 0 ? std::max(std::min(C, 511), (C + fn - 1) / fn) : std::max({std::min(C, 511), (C + 2) / 3, std::min((C + 1) / 2, 2048)});
        m.rt_stride = route_ints((size_t)m.lane_cap);
        m.pp_lane = (size_t)m.lane_cap / m.ngpu + 2;
    }
    if (m.p2p)
        for (int a : cfg.devices)
            for (int b : cfg.devices) {
                if (a == b) continue;
                CU(cudaSetDevice(a));
                const cudaError_t e = cudaDeviceEnablePeerAccess(b, 0);
                GCHECK(e == cudaSuccess || e == cudaErrorPeerAccessAlreadyEnabled, "peer access %d -> %d: %s", a, b, cudaGetErrorString(e));
            }
    if (m.cfg.verbose)
        fprintf(stderr, "gptoss: decode all-reduce over %s, prefill experts %s\n", m.p2p ? "P2P (peer memory)" : "pinned host memory (no peer access or GPTOSS_COMM=host; prefill collectives staged by the copy engines)",
                m.cfg.pf_fused ? "fused MXFP4 GEMM" : "dequant + cuBLAS");
    if (!m.cfg.dflash_dir.empty() && !(m.cfg.ar_trail == 1 && !m.cfg.ar_split)) {
        fprintf(stderr, "gptoss: the drafter needs the trailer all-reduce (GPTOSS_AR_TRAIL=1, no GPTOSS_AR_SPLIT); not loaded\n");
        m.cfg.dflash_dir.clear();
    }
    if (!m.cfg.dflash_dir.empty()) {
        m.dfh = new DfHost;
        m.dfh->cap = std::max(256, m.cfg.df_ctx / DF_TK * DF_TK);
        m.dfh->head = m.dfh->cap / 4;
        m.dfh->slot.resize(std::max(1, m.cfg.slots));
    }
    m.plan = make_plan(cfg.devices, free_mb);
    yarn(m.invf, &m.att);
    m.R.resize(m.ngpu);
    m.bar.n = m.ngpu;
    m.pool.dead = &m.bar.dead;
    for (int g = 0; g < m.ngpu; g++) {
        m.R[g].rank = g;
        m.R[g].dev = cfg.devices[g];
    }
    GCHECK(!(kvq(m.cfg.kv8) && m.cfg.pf_attn == 0), "GPTOSS_KV=fp8 / k12 needs a flash prefill attention (GPTOSS_PF_ATTN=sgemm reads bf16 K/V)");
    m.pool.start(m.ngpu, [&m](int r) { CU(cudaSetDevice(m.R[r].dev)); });
    try {
        m.pool.run([&m](int r) { m.load_rank(m.R[r]); });
    } catch (const std::exception& ex) {
        // [gptoss-rel1-cards] a card without room for its share of the weights: say what is needed (2 x 24 GB cannot
        // hold the ~65 GB)
        if (!strstr(ex.what(), "cannot allocate")) throw;   // (a device allocation, not pinned host memory: review rel1 L13)
        std::string fr;
        for (size_t i = 0; i < free_mb.size(); i++) fr += (i ? ", " : "") + std::to_string(free_mb[i] / 1024) + " GiB";
        GCHECK(false, "the weights do not fit: each of the %d cards needs more than about %.1f GiB free for its share "
               "of the %.0f GB of weights plus context; free: %s (tested: three 24 GB RTX 3090s). First error: %s", m.ngpu,
               m.files.total_bytes() / (double)m.ngpu / (1 << 30), m.files.total_bytes() / 1e9, fr.c_str(), ex.what());
    }
    const int seq_asked = m.cfg.ctx_all ? std::max(256, m.cfg.max_ctx) : 0;   // C API: max_ctx came in as the rows of one conversation
    if (m.cfg.ctx_all) m.cfg.max_ctx = 0x7fffff00;   // the pool: whatever fits (no "reduced" warning: nothing was asked for)
    long long fit = m.cfg.max_ctx;
    for (const Rank& r : m.R) fit = std::min(fit, ctx_fit(r, m.cfg.pf_attn == 0, m.cfg.kv8, m.cfg.reserve_extra, seq_asked, m.cfg.chunk));
    if (m.cfg.ctx_all && fit >= 256) m.cfg.max_ctx = (int)fit;
    GCHECK(fit >= 256, "the weights are loaded but only %lld context rows fit in the free VRAM (need >= 256); free memory on the cards or lower --chunk", fit);
    if (fit < m.cfg.max_ctx) {
        fprintf(stderr, "gptoss: WARNING context reduced from %d to %lld rows: that is what fits in the free VRAM\n", m.cfg.max_ctx, fit);
        m.cfg.max_ctx = (int)fit;
    }
    m.pf_rows = seq_asked ? std::min(seq_asked, m.cfg.max_ctx) : m.cfg.max_ctx;
    m.smax = std::max(SMIN, (size_t)512 * m.pf_rows);
    m.pool.run([&m](int r) { m.alloc_ctx(m.R[r]); });
    m.lim = m.cfg.max_ctx;   // [srv-gptoss-capi] (bind narrows it to a slot's rows)
    CU(cudaSetDevice(cfg.devices[0]));
    if (m.p2p) {
        for (int g = 0; g < m.ngpu; g++) {
            m.R[g].ar.nw = m.ngpu;
            m.R[g].tb.nw = m.ngpu;
            for (int k = 0; k < m.ngpu; k++) m.R[g].tb.wr[k] = m.R[k].tb.rd;
            for (int k = 0; k < m.ngpu; k++) m.R[g].ar.wr[k] = m.R[k].ar.rd;
        }
    } else {
        // one pinned buffer mapped on every card (unified addressing: the host pointer is the device pointer): the
        // all-reduce words (k_ar_host's layout is the larger one: 3 ARW 8 B words per row against ARW 16 B words of
        // k_ar_t), then the head threshold words of every rank
        const size_t nb = (size_t)AR_SLOTS * m.ngpu * MAXR * 3 * ARW * 8, nt = (size_t)4 * MAXR * sizeof(uint2);
        // (the cards poll these words: no pageable or smaller form exists; a few MB, allocated before the larger staging)
        GCHECK(pin_try((void**)&m.ar_host, nb + nt, cudaHostAllocPortable | cudaHostAllocMapped, 0),
               "pinned host memory for the all-reduce words without P2P (%.1f MB) could not be allocated: free host RAM", (nb + nt) / 1e6);
        m.shost.push_back(m.ar_host);
        memset(m.ar_host, 0, nb + nt);
        m.ar_host_nb = nb + nt;
        for (int g = 0; g < m.ngpu; g++) {
            m.R[g].ar.nw = 1;
            m.R[g].ar.sh = 1;
            m.R[g].ar.wr[0] = m.ar_host;
            m.R[g].ar.rd = m.ar_host;
            m.R[g].tb.nw = 1;   // [gptoss-rel2-hostar] the two-stage head's threshold exchange: one store, the ranks poll
            m.R[g].tb.wr[0] = m.R[g].tb.rd = (uint2*)((char*)m.ar_host + nb);
        }
    }
    // [gptoss-rel3-pin] host staging of the prefill under host-RAM pressure: the no-P2P lane staging falls back to the
    // one-lane host form (one lane per chunk, chunk <= lane_cap), the chunk staging (embedding rows, host routing)
    // halves the chunk; every scratch was sized for the larger chunk. The lane staging goes first, then the chunk
    // staging at the final chunk (nothing pinned for a size given up); a halving pins the lane staging again at the
    // new size.
    auto free_lanes = [&m] {
        for (int g = 0; g < m.ngpu; g++)
            if (m.R[g].hstage) {
                cudaFreeHost(m.R[g].hstage);
                m.shost.erase(std::find(m.shost.begin(), m.shost.end(), (void*)m.R[g].hstage));
                m.R[g].hstage = nullptr;
            }
    };
    for (bool first = true;; first = false) {
        if (!m.p2p && m.lanes_on()) {   // [gptoss-rel2-hostpf] staging rows of every rank's lanes
            bool ok = true;
            for (int g = 0; g < m.ngpu && ok; g++) {
                const size_t nb = ((size_t)m.nlanes(m.cfg.chunk) * std::max(m.lane_cap, MAXR) + MAXR) * H * 4;   // + the one-row lane's region (second review L2: a few rows)
                void* hp = nullptr;
                ok = pin_try(&hp, nb, cudaHostAllocPortable, g == m.ngpu - 1 ? 1 | 8 : 1);
                if (ok) {
                    m.shost.push_back(hp);
                    m.R[g].hstage = (float*)hp;
                }
            }
            if (!ok) {   // (review rel2 L3) the one-lane host form of rel1: no staging rows
                free_lanes();
                m.cfg.pf_hostlanes = false;
                const int ck = std::min(m.cfg.chunk, m.lane_cap);   // (one lane holds the chunk: its scratch is lane_cap rows)
                fprintf(stderr, "gptoss: WARNING pinned host memory for the prefill lane staging failed (host RAM low): the one-lane "
                        "host form (as GPTOSS_PF_HOSTLANES=0), prefill chunk %d -> %d rows (slower prefill)\n", m.cfg.chunk, ck);
                m.cfg.chunk = ck;
                bool df = false;
                for (Rank& r : m.R)
                    if (r.df && r.df->ptap) r.df->ptap = nullptr, df = true;   // (its taps come from the lanes only)
                if (df) fprintf(stderr, "gptoss: the drafter's prefill taps are off with one lane (its prompt rows come from the caller)\n");
            }
        }
        const size_t t = (size_t)m.cfg.chunk;   // the clamped chunk (review r14 L5)
        void* q[8];
        const size_t nb[8] = {t * 16, t * 16, (size_t)MAXLN * (t * 4 / 32 + NE) * 12, t * 16, t * 16, t * 16, t * 16, t * H * 4};
        int k = 0;
        while (k < 8 && pin_try(&q[k], nb[k], cudaHostAllocPortable, first ? 2 : 0)) k++;
        if (k == 8) {
            m.sh_exp = (int*)q[0], m.sh_inv = (int*)q[1], m.sh_units = (int*)q[2], m.sh_ids = (int*)q[3];
            m.sh_rw = (float*)q[4], m.sh_rows = (int*)q[5], m.sh_w = (float*)q[6], m.sh_h = (float*)q[7];
            for (void* x : q) m.shost.push_back(x);
            break;
        }
        for (int j = 0; j < k; j++) cudaFreeHost(q[j]);
        size_t tot = 0;
        for (size_t x : nb) tot += x;
        GCHECK(m.cfg.chunk > 256, "pinned host memory for the prefill staging (%.1f MB at a %d-row chunk) could not be allocated: free host RAM", tot / 1e6, m.cfg.chunk);
        const int ck = std::max(256, m.cfg.chunk / 2);
        fprintf(stderr, "gptoss: WARNING pinned host memory for the prefill staging failed (host RAM low): prefill chunk %d -> %d rows\n", m.cfg.chunk, ck);
        m.cfg.chunk = ck;
        free_lanes();   // (pinned again at the new size, if the lanes are on)
    }
    m.load_s = secs(t0);
}
Engine::~Engine() { delete p_; }
// everything goes back in reverse order (review M4): a second engine in the same process must find the memory free
Impl::~Impl() {
    pool.shutdown();
    // every stream of every card first (review L1): a peer copy queued on one card's copy stream reads another
    // card's buffers, so nothing is freed while any stream still has work
    // No blocking synchronise (review r4 L3): with events and tag waits a card's streams depend on the other cards'
    // streams, and a dead peer must not hang the shutdown. The streams are polled up to a deadline (a healthy engine
    // is idle here; a tag wait traps after AR_WAIT_NS, so a failed step ends by itself well inside it). If work is
    // still queued after the deadline nothing of the cards is freed or destroyed: queued work may still read the
    // buffers, and a leak at the end of a broken engine is better than a hang or a use after free.
    const auto t_end = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    bool quiet = false;
    for (long spins = 0; !quiet; spins++) {
        quiet = true;
        for (Rank& r : R) {
            if (cudaSetDevice(r.dev) != cudaSuccess) continue;
            for (cudaStream_t s : {r.st, r.st2})
                if (s && cudaStreamQuery(s) == cudaErrorNotReady) quiet = false;   // an error state counts as finished
        }
        if (quiet || std::chrono::steady_clock::now() > t_end) break;
        if (spins > 1000) std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    if (!quiet) {
        fprintf(stderr, "gptoss: streams still busy 30 s after the last step (a card stopped answering); the engine's device memory is left to the process exit: restart the process before loading a model on these cards again\n");
        cudaGetLastError();
        return;
    }
#ifdef GPTOSS_AR_TIME   // (probe builds; after the bounded poll, so no blocking synchronise: review r9 L5)
    for (Rank& r : R) {
        if (!r.ar.rd || cudaSetDevice(r.dev) != cudaSuccess) continue;
        unsigned long long acc[8] = {0}, t[8];
        for (int s = 0; s < AR_SLOTS; s++) {
            cudaMemcpy(t, (uint4*)r.ar.rd + (((size_t)s * ngpu + r.rank) * MAXR) * ARW + 800, sizeof t, cudaMemcpyDeviceToHost);
            for (int k = 0; k < 8; k++) acc[k] += t[k];
        }
        const double n = acc[0] ? (double)acc[0] : 1.;
        fprintf(stderr, "AR_TIME card %d: %llu calls; ns since entry: stores issued %.0f, trailer + residual %.0f, valid %.0f, end %.0f; %.3f extra checks\n",
                r.rank, acc[0], acc[1] / n, acc[2] / n, acc[4] / n, acc[5] / n, acc[6] / n);
    }
#endif
    for (Rank& r : R) {
        if (cudaSetDevice(r.dev) != cudaSuccess) continue;
        for (cudaGraphExec_t g : r.gexec)
            if (g) cudaGraphExecDestroy(g);
        for (cudaGraphExec_t g : r.gexec_s)   // [srv-gptoss-capi]
            if (g) cudaGraphExecDestroy(g);
        for (cudaGraphExec_t g : r.gexec_g)   // [gptoss-r15-samp2]
            if (g) cudaGraphExecDestroy(g);
        if (r.blas) cublasDestroy(r.blas);
        if (r.st2) cudaStreamDestroy(r.st2);
        for (int l = 0; l < MAXLN; l++) {
            if (r.evP[l]) cudaEventDestroy(r.evP[l]);
            if (r.evH[l]) cudaEventDestroy(r.evH[l]);
            if (r.evS[l]) cudaEventDestroy(r.evS[l]);
            if (r.evD[l]) cudaEventDestroy(r.evD[l]);
        }
        if (r.st) cudaStreamDestroy(r.st);
        df_free(r);   // [gptoss-r15-dflash]
        for (void* p : r.dptr) cudaFree(p);
        for (void* p : r.hptr) cudaFreeHost(p);
    }
    for (void* p : shost) cudaFreeHost(p);
    // peer access stays enabled: it is a property of the process' contexts, and another live engine may be using it
    cudaGetLastError();
}
int Engine::max_ctx() const { return p_->cfg.max_ctx; }
int Engine::chunk() const { return p_->cfg.chunk; }
int Engine::pos() const { return p_->pos; }
double Engine::load_seconds() const { return p_->load_s; }
const Plan& Engine::plan() const { return p_->plan; }
bool Engine::p2p() const { return p_->p2p; }
void Engine::set_dump(const Dump& d) { p_->dump = d; }
void Engine::reset() { p_->pos = 0; }
void Engine::truncate(int n) {
    GCHECK(n >= 0 && n <= p_->pos && (n == 0 || p_->pos - n <= 128), "truncate %d of %d", n, p_->pos);
    p_->pos = n;
}

