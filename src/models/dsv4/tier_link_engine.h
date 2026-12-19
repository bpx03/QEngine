#pragma once
// [d14-200-i1-link] link lane in the engine, opt-in DSV4_LINKLANE=dev (R8 M4: "1" is refused with a warning; default off: nothing here runs, no allocation, no
// kernel, every path byte for byte as before). Included INSIDE namespace dsv4 of engine.cu (after in_gtail).
//
// Per decode pass (run-ahead, R <= PRED_ROWS rows) and layer l >= 1:
//   GPU, layer l-1's MoE (side stream st2, as the R11 early predictor): layer l's router logits on layer l-1's MoE
//     input with the ridge map (weights on the card of l-1; DSV4_LINKLANE_RAW=1: the router itself, same card only),
//     k_link_pub adds the ridge bias and publishes them (host-mapped lz) with a flag.
//   pull thread (own host thread, never the decode thread): waits for that flag, computes the calibrated pass-union
//     probabilities (tier_link.h, the head of tools/dsv4/predict/link_export.py), picks the best N cold experts
//     (not resident, pool format, host copy), re-publishes an issued pull of this layer still in its ring slot (no
//     copy) or takes a ring slot (cards by rotation, linklane::assign), publishes the list, then (DSV4_LINKLANE_START=
//     lane, default: after layer l-1's lane) copies each new pull host -> ring slot on the card's link stream, after
//     the slot's previous occupant was released by its card's pool kernels and after any VRAM -> VRAM copy out of it,
//     repacks it (DSV4_GQ8=1: gq8_in, as every pool writer) and raises the slot's landing word (k_link_landed).
//   GPU, layer l, every card that runs layer l's pool kernels: k_link_apply before its pool GEMV (waits for the list,
//     enters its pulls into the card's pool table d_dls, waits for the landing of the pulls the routing chose),
//     k_link_revert after its last reader of the table (owner: the down GEMV; others: k_ypush): table back, release.
//     The owner's routing table d_dslot is never touched, so the routing (and CAR) is the same with the flag on / off.
//   decode thread, layer l: after the routing it reads the list (spin on its seq) and leaves the pulled experts off
//     the lane. An admission of an expert that sits in a ring slot (dyn_update, W10 site) copies VRAM -> VRAM on the
//     slot card's link stream after the slot's landing (no host read; DSV4_LINKLANE_ADMVRAM=0: the host copy).
// Ring slots = pool bytes stolen at load from the start of the last layer's region on each card (pend_e = -3, so no
// admission, seeding, loan or reset uses them); layer l's copy of slot r sits on layer l's slot grid (linklane::geom),
// so the unchanged pool kernels address it with an in-layer index.
// Determinism: the pick, the cards and the ring slots depend only on the logits, the tier state of the pass and the
// counters; the kernels wait for the copies. Two runs give the same text. With the flag on vs off the text changes (a
// pulled expert is computed by the pool kernel instead of the lane: another fp32 summation order), like any admission.
// (tier_link.h, tier_link.cuh, <deque>, <thread>: included at the top of engine.cu, outside the namespace)

static int lk_envi(const char* n, int d) { const char* v = getenv(n); return v && *v ? atoi(v) : d; }
static double lk_envf(const char* n, double d) { const char* v = getenv(n); return v && *v ? atof(v) : d; }
static const int g_lkmode = linklane::env_mode(getenv("DSV4_LINKLANE"));   // R8 review M4: "dev" only
static const bool g_lkon = g_lkmode == 2;
static const int g_lk_n = std::max(0, std::min(linklane::MAXN, lk_envi("DSV4_LINKLANE_N", 2)));        // pulls per layer
static const int g_lk_ring = std::max(1, std::min(8, lk_envi("DSV4_LINKLANE_RING", 3)));               // slots per card
static const double g_lk_gbps = lk_envf("DSV4_LINKLANE_GBPS", 0.0);   // pacing per link (GB/s, 0 = back to back)
static const double g_lk_chunk = std::max(0.0625, lk_envf("DSV4_LINKLANE_CHUNK_MB", 2.0));   // copy chunk (MB)
static const bool g_lk_start_pred = getenv("DSV4_LINKLANE_START") && !strcmp(getenv("DSV4_LINKLANE_START"), "pred");
static const double g_lk_pmin = lk_envf("DSV4_LINKLANE_PMIN", 0.0);   // minimum pass-union probability of a pull
static const bool g_lk_raw = lk_envi("DSV4_LINKLANE_RAW", 0) != 0;
static const int g_lk_log = lk_envi("DSV4_LINKLANE_LOG", 0);           // 1: a line per pass, 0: totals only (review L4)
static const bool g_lk_chk = lk_envi("DSV4_LINKLANE_CHK", 0) != 0;    // debug: each landed slot read back and compared
static const bool g_lk_admv = lk_envi("DSV4_LINKLANE_ADMVRAM", 1) != 0;
static const char* lk_file() {
    const char* v = getenv("DSV4_LINKLANE_PRED");
    return v && *v ? v : "link_pred.bin";   // opt-in DSV4_LINKLANE: set DSV4_LINKLANE_PRED to the prediction file
}

struct LinkLane {
    linklane::PredFile P;
    const linklane::Head* head[NL] = {};
    float gb[NL][NE] = {};
    bool pon[NL] = {};                 // layer l has the early prediction (from layer l-1)
    int elig[NL][3] = {}, nelig[NL] = {};
    bf16* dW[NL] = {};                 // ridge map of target layer l, on the card of l-1
    float* db[NL] = {};
    float *h_lz = nullptr, *d_lz = nullptr;    // [NL][PRED_ROWS][NE]
    int *h_lzf = nullptr, *d_lzf = nullptr;    // [NL][16]
    int *h_it = nullptr, *d_it = nullptr;      // [NL][IW]
    int *h_rel = nullptr, *d_rel = nullptr;    // [card][NL][16]
    int nc = 0, nr = 0;
    bool rok[3] = {};
    int* d_land[3] = {};
    int* d_pat[3] = {};                        // [NL][MAXN]
    cudaStream_t ls[3] = {};
    cudaEvent_t ev_land[3][8] = {}, ev_d2d[3][8][3] = {};
    std::vector<long long> lidx[3];            // [nr][NL]
    std::vector<size_t> off[3];                // [nr][NL] from the card's dpool
    std::vector<int> stolen[3];                // global pool slots of layer NL-1 that hold the ring
    uint8_t* chk = nullptr;                    // DSV4_LINKLANE_CHK read-back buffer (pinned)
    size_t chkb = 0;
    // pull thread
    std::thread th;
    std::mutex mu;                             // ring + queue
    std::condition_variable cv;
    std::deque<std::pair<int, int>> q;         // passes (seq, rows)
    std::atomic<bool> stop{false};
    std::atomic<int> busy{0};                  // the pull thread is inside a pass (lk_quiesce waits for 0)
    std::atomic<bool> active{true};            // review H2: false while the prefill borrows the pool tail (ring inside)
    // review M2: per-card copiers. The pull thread only picks and publishes; the copies (release wait, VRAM copies out
    // of the slot, pacing, repack, landing) run in one thread per card, in pick order (FIFO, the card's link stream)
    struct CJob {
        int l, e, r, use, seq;
        linklane::Use prev;
    };
    std::deque<CJob> cq[3];
    std::condition_variable ccv[3];
    std::thread cth[3];
    std::atomic<int> pend{0};                  // copy jobs queued or running
    linklane::Ring ring;
    long ctr = 0;
    // statistics: pull thread (atomics) and decode thread (plain)
    std::atomic<long> s_pub{0}, s_new{0}, s_renew{0}, s_lay{0}, s_linkb{0}, s_admv{0}, s_admh{0};
    long s_used = 0, s_seen = 0;
    double s_laneb = 0;
    // per-pass line: totals at the last line, previous pass
    long l_pub = 0, l_new = 0, l_renew = 0, l_used = 0, l_linkb = 0, l_admv = 0, l_admh = 0;
    double l_laneb = 0;
    int p_seq = -1, p_R = 0, p_s = -1;
    long t_tok = 0, t_pass = 0;   // since the last report
    long r_pub = 0, r_new = 0, r_renew = 0, r_used = 0, r_linkb = 0, r_admv = 0, r_admh = 0;
    double r_laneb = 0;
};

static int lk_card_index(const Engine* E, int dev) {
    for (int k = 0; k < (int)E->cards.size(); k++)
        if (E->cards[k].dev == dev) return k;
    return -1;
}
// layer l has pulls in a pass of R rows (the decode side must match the pull thread: pure function of the config)
static bool lk_on_shape(const Engine* E, int l, int R) {
    return E->lk && g_lk_n > 0 && R >= 1 && R <= PRED_ROWS && l >= 1 && l < NL && E->lk->pon[l] && E->lk->nelig[l] > 0 &&
           E->lk->active.load(std::memory_order_relaxed);   // (changed only between passes, with the threads idle)
}
// review H3: card j runs k_link_apply / k_link_revert for layer l (it has a ring; the owner also needs pool slots):
// the same rule as the cards that get pulls (elig), so each published pull is patched by exactly one card
static bool lk_card_on(const Engine* E, int l, int j) {
    return E->lk && j < 3 && linklane::card_patches(E->lk->rok[j], j == E->L[l].card, E->cards[j].ndyn > 0);
}

// at the layer split (before the pool is sized): the predictor file and the ridge maps onto the cards of l-1
static void lk_load(Engine* E) {
    if (g_lkmode == 1)
        logf_("WARNING DSV4_LINKLANE=%s ignored: the link lane is disabled (it aborts in its first passes); the engine runs "
              "without it\n", getenv("DSV4_LINKLANE"));
    if (!g_lkon) return;
    if (E->o.gguf_dir.empty() || !E->o.dyn || !E->psplit) {
        logf_("link lane (DSV4_LINKLANE): off (needs the GGUF experts in the split dynamic pool)\n");
        return;
    }
    // review L3: the conditions lk_init checks that are known now (env), so an "off" never shrinks the pool
    const char* why = E->cards.size() != linklane::MAXC ? "3 cards"
                    : getenv("DSV4_NOENQT") ? "the enqueue thread (no DSV4_NOENQT)" : E_rp_off ? "the fused routing tail (no DSV4_NOROUTEPUB)"
                    : !E->o.dump.empty() ? "no dump mode" : nullptr;
    if (why) {
        logf_("link lane (DSV4_LINKLANE): off (needs %s)\n", why);
        return;
    }
    LinkLane* K = new LinkLane;
    std::string err;
    if (!linklane::load(lk_file(), K->P, !g_lk_raw, &err)) {
        logf_("link lane (DSV4_LINKLANE): off (predictor file %s: %s)\n", lk_file(), err.c_str());
        delete K;
        return;
    }
    size_t mb = 0;
    for (int t = 1; t < NL; t++) {
        if (!K->P.has[t]) continue;
        K->head[t] = g_lk_raw ? &K->P.raw[t] : &K->P.ridge[t];
        if (g_lk_raw) continue;
        Card& c = E->cards[E->L[t - 1].card];
        DevGuard dg(c.dev);
        K->dW[t] = (bf16*)dmalloc((size_t)NE * D * 2);
        K->db[t] = (float*)dmalloc(NE * 4);
        DCK(cudaMemcpy(K->dW[t], K->P.W[t].data(), (size_t)NE * D * 2, cudaMemcpyHostToDevice));
        DCK(cudaMemcpy(K->db[t], K->P.bias[t].data(), NE * 4, cudaMemcpyHostToDevice));
        std::vector<uint16_t>().swap(K->P.W[t]);
        mb += (size_t)NE * D * 2 + NE * 4;
    }
    E->lk = K;
    logf_("link lane: predictor %s (%s), %.1f MB of ridge maps on the cards\n", lk_file(), g_lk_raw ? "raw router + raw head" : "ridge",
          mb / 1e6);
}
static void lk_free(Engine* E) {
    LinkLane* K = E->lk;
    if (!K) return;
    for (int t = 0; t < NL; t++) {
        if (K->dW[t]) { DevGuard dg(E->cards[E->L[t - 1].card].dev); cudaFree(K->dW[t]); cudaFree(K->db[t]); }
    }
    for (int j = 0; j < K->nc; j++) {
        DevGuard dg(E->cards[j].dev);
        if (K->d_land[j]) cudaFree(K->d_land[j]);
        if (K->d_pat[j]) cudaFree(K->d_pat[j]);
        if (K->ls[j]) cudaStreamDestroy(K->ls[j]);
        for (int r = 0; r < 8; r++) {
            if (K->ev_land[j][r]) cudaEventDestroy(K->ev_land[j][r]);
            for (int k = 0; k < 3; k++)
                if (K->ev_d2d[j][r][k]) { DevGuard dk(E->cards[k].dev); cudaEventDestroy(K->ev_d2d[j][r][k]); }
        }
    }
    for (void* p : {(void*)K->h_lz, (void*)K->h_lzf, (void*)K->h_it, (void*)K->h_rel, (void*)K->chk})
        if (p) cudaFreeHost(p);
    delete K;
    E->lk = nullptr;
}
static void lk_thread(Engine* E);
static void lk_copier(Engine* E, int j);
// end of the load (before the tier snapshot): ring slots, words, streams, the pull thread
static void lk_init(Engine* E) {
    LinkLane* K = E->lk;
    if (!K) return;
    const char* why = !E->gg ? "GGUF experts" : !E->psplit ? "the split pool" : !E->o.dyn ? "the dynamic tier"
                    : E->gswap ? "no exclusive swap" : E->dyn_fp4 ? "no FP4 tier"
                    : !E->runahead ? "run-ahead decode" : !E->enq_thread ? "the enqueue thread (no DSV4_NOENQT: the tier apply would race the picks)" : E_rp_off ? "the fused routing tail (no DSV4_NOROUTEPUB)" : nullptr;
    if (why) {
        logf_("link lane (DSV4_LINKLANE): off (needs %s)\n", why);
        lk_free(E);
        return;
    }
    K->nc = (int)E->cards.size();
    DCHECK(K->nc <= linklane::MAXC, "link lane: %d cards (at most %d)", K->nc, linklane::MAXC);   // review N3
    K->nr = g_lk_ring;
    const int nr = K->nr;
    Layer& WL = E->L[NL - 1];
    size_t xb[NL];
    for (int l = 0; l < NL; l++) xb[l] = expert_bytes(pool_fmt(E, l));
    int nst[3] = {};
    for (int j = 0; j < K->nc && j < 3; j++) {
        Card& c = E->cards[j];
        if (!c.dpool || c.pnl[NL - 1] < 2) continue;
        const size_t a0 = c.ploff[NL - 1];
        const size_t tot = linklane::geom(c.ploff, xb, NL, a0, nr, K->lidx[j], K->off[j]);
        const int need = tot ? (int)((tot + xb[NL - 1] - 1) / xb[NL - 1]) : 1 << 30;
        if (need > c.pnl[NL - 1] / 2) {
            logf_("link lane: card %d: no ring (needs %d slots of layer %d's %d)\n", j, need, NL - 1, c.pnl[NL - 1]);
            continue;
        }
        bool ok = true;
        std::vector<int> js;
        for (int i = 0; i < need && ok; i++) {
            const int g = j * GS + c.ps0[NL - 1] + i;
            int jj = -1;
            for (size_t q = 0; q < WL.dpool.size(); q++)
                if (WL.dpool[q] == g) jj = (int)q;
            const int ve = jj >= 0 ? WL.dyn_e[jj] : -1;
            // review H2: the borrowable prefill tail is allowed (prefill and decode never overlap: gborrow_ws
            // quiesces and clears the ring and leaves these slots out of its -2 / -1 rewrite), loan zones are not
            ok = jj >= 0 && WL.pend_e[jj] == -1 && !in_lzone(E, g) && (ve < 0 || (WL.hx[ve] && (WL.pin.empty() || !WL.pin[ve])));
            js.push_back(jj);
        }
        if (!ok) {
            logf_("link lane: card %d: no ring (the first slots of layer %d are in a loan zone, busy or hold copy-less seeds)\n", j, NL - 1);
            continue;
        }
        for (int jj : js) {
            const int ve = WL.dyn_e[jj];
            if (ve >= 0) set_pslot(E, WL, ve, -1);
            WL.dyn_e[jj] = -1;
            WL.pend_e[jj] = -3;   // neither free nor a victim
            if (!WL.seed_e.empty()) WL.seed_e[jj] = -1;
            K->stolen[j].push_back(WL.dpool[jj]);
        }
        nst[j] = need;
        K->rok[j] = true;
        DevGuard dg(c.dev);
        K->d_land[j] = (int*)dmalloc(nr * 4);
        DCK(cudaMemset(K->d_land[j], 0, nr * 4));
        K->d_pat[j] = (int*)dmalloc(NL * linklane::MAXN * 4);
        DCK(cudaMemset(K->d_pat[j], 0xff, NL * linklane::MAXN * 4));
        DCK(cudaStreamCreateWithFlags(&K->ls[j], cudaStreamNonBlocking));
        for (int r = 0; r < nr; r++) DCK(cudaEventCreateWithFlags(&K->ev_land[j][r], cudaEventDisableTiming));
    }
    for (int j = 0; j < K->nc && j < 3; j++)
        for (int r = 0; r < nr; r++)
            for (int k = 0; k < K->nc && k < 3; k++)
                if (K->rok[j] && K->rok[k]) {
                    DevGuard dg(E->cards[k].dev);
                    DCK(cudaEventCreateWithFlags(&K->ev_d2d[j][r][k], cudaEventDisableTiming));
                }
    for (auto& c : E->cards) {
        DevGuard dg(c.dev);
        DCK(cudaDeviceSynchronize());   // the table writes of the stolen slots
        // lazy module loading: every kernel the link lane launches is loaded now. A first launch during a pass waits
        // behind the kernels that spin on the pull thread's words: a deadlock (tests/test_link_gpu.cu hit it)
        int* scr = (int*)dmalloc(64 * 4);
        DCK(lkdev::warm(scr, c.st));
        float* x = (float*)dmalloc((size_t)PRED_ROWS * D * 4);
        float* y = (float*)dmalloc((size_t)PRED_ROWS * NE * 4);
        const bf16* w = E->L[c.l0].gate_w;
        k_gemv_f32k<1, 4><<<1, 256, 0, c.st>>>(w, NE, D, x, D, y, NE);
        k_gemv_f32k<2, 4><<<1, 256, 0, c.st>>>(w, NE, D, x, D, y, NE);
        k_gemv_f32k<3, 4><<<1, 256, 0, c.st>>>(w, NE, D, x, D, y, NE);
        k_gemv_f32k<4, 4><<<1, 256, 0, c.st>>>(w, NE, D, x, D, y, NE);
        k_gemv_f32k<5, 4><<<1, 256, 0, c.st>>>(w, NE, D, x, D, y, NE);
        k_gemv_f32k<6, 4><<<1, 256, 0, c.st>>>(w, NE, D, x, D, y, NE);
        DCK(cudaGetLastError());
        DCK(cudaStreamSynchronize(c.st));
        cudaFree(scr);
        cudaFree(x);
        cudaFree(y);
    }
    int npon = 0;
    double gbd = 0;
    for (int l = 1; l < NL; l++) {
        Layer& W = E->L[l];
        K->pon[l] = K->head[l] && (g_lk_raw ? W.card == E->L[l - 1].card : K->dW[l] != nullptr);
        for (int j = 0; j < K->nc && j < 3; j++)
            if (linklane::card_patches(K->rok[j], j == W.card, E->cards[j].ndyn > 0)) K->elig[l][K->nelig[l]++] = j;
        npon += K->pon[l] && K->nelig[l] > 0;
        DevGuard dg(E->cards[W.card].dev);
        DCK(cudaMemcpy(K->gb[l], W.gate_b, NE * 4, cudaMemcpyDeviceToHost));
        for (int e = 0; e < NE && !K->P.gb[l].empty(); e++) gbd = std::max(gbd, (double)fabsf(K->gb[l][e] - K->P.gb[l][e]));
    }
    void* p = nullptr;
    DCK(cudaHostAlloc(&p, (size_t)NL * PRED_ROWS * NE * 4, cudaHostAllocPortable | cudaHostAllocMapped));
    K->h_lz = (float*)p;
    DCK(cudaHostGetDevicePointer((void**)&K->d_lz, p, 0));
    DCK(cudaHostAlloc(&p, NL * 64, cudaHostAllocPortable | cudaHostAllocMapped));
    K->h_lzf = (int*)p;
    DCK(cudaHostGetDevicePointer((void**)&K->d_lzf, p, 0));
    DCK(cudaHostAlloc(&p, NL * linklane::IW * 4, cudaHostAllocPortable | cudaHostAllocMapped));
    K->h_it = (int*)p;
    DCK(cudaHostGetDevicePointer((void**)&K->d_it, p, 0));
    DCK(cudaHostAlloc(&p, 3 * NL * 64, cudaHostAllocPortable | cudaHostAllocMapped));
    K->h_rel = (int*)p;
    DCK(cudaHostGetDevicePointer((void**)&K->d_rel, p, 0));
    for (int i = 0; i < NL * 16; i++) K->h_lzf[i] = -1;
    for (int i = 0; i < NL * linklane::IW; i++) K->h_it[i] = -1;
    for (int i = 0; i < 3 * NL * 16; i++) K->h_rel[i] = -1;
    if (g_lk_chk) {
        size_t mx = 0;
        for (int l = 0; l < NL; l++) mx = std::max(mx, xb[l]);
        DCK(cudaHostAlloc((void**)&K->chk, mx, cudaHostAllocPortable));
        K->chkb = mx;
    }
    K->ring.init(K->nc, nr);
    long pin = 0, tot = 0;
    for (int e = 0; e < NE; e++)
        if (E->L[NL / 2].hx[e]) { tot++; pin += is_pinned(E->L[NL / 2].hx[e]); }
    int nring = 0;
    for (int j = 0; j < 3; j++) nring += K->rok[j];
    if (!nring) {   // review H2: say it plainly (the lane would be inert)
        logf_("link lane (DSV4_LINKLANE): off (no card could host a ring)\n");
        lk_free(E);
        return;
    }
    K->th = std::thread(lk_thread, E);
    for (int j = 0; j < K->nc; j++)
        if (K->rok[j]) K->cth[j] = std::thread(lk_copier, E, j);
    logf_("link lane (DSV4_LINKLANE): on, %d pulls per layer, ring of %d per card (stolen slots of layer %d: %d / %d / %d), "
          "start %s, pacing %s (chunk %.2f MB), pmin %.2f, VRAM admissions %s; %d layers predicted; router bias vs file "
          "max |diff| %.2g; host copies pinned %ld of %ld (layer %d)\n",
          g_lk_n, nr, NL - 1, nst[0], nst[1], nst[2], g_lk_start_pred ? "at the prediction" : "after the previous layer's lane",
          g_lk_gbps > 0 ? (std::to_string(g_lk_gbps) + " GB/s per link").c_str() : "off", g_lk_chunk, g_lk_pmin,
          g_lk_admv ? "on" : "off", npon, gbd, pin, tot, NL / 2);
}

// bounded host spin on a host word (written by a kernel or another host thread); false = stop requested
static bool lk_wait(Engine* E, const volatile int* f, int v, bool ge, const char* what, int l) {
    auto t0 = clk::now();
    for (unsigned it = 0;; it++) {
        const int x = *f;
        if (ge ? x >= v : x == v) break;
        if (E->lk->stop.load(std::memory_order_relaxed)) return false;
        _mm_pause();
        if ((it & 4095) == 4095) {
            DCHECK(ms_since(t0) < 120000, "link lane: %s of layer %d not there after 120 s (want %d, have %d)", what, l, v, x);
            if (ms_since(t0) > 2) std::this_thread::yield();
        }
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    return true;
}

static void lk_layer(Engine* E, int seq, int R, int l) {
    LinkLane& K = *E->lk;
    Layer& W = E->L[l];
    if (!lk_wait(E, K.h_lzf + l * 16, seq, false, "the early logits", l)) return;
    const XFmt pf = pool_fmt(E, W.lid);
    uint8_t ok[NE];
    for (int e = 0; e < NE; e++)
        ok[e] = W.h_slot[e] < 0 && W.h_dslot[e] < 0 && W.hx[e] && W.hfmt[e] == (int8_t)pf && (W.bor.empty() || !W.bor[e]);
    int ids[linklane::MAXN];
    const int n = linklane::pick(K.h_lz + (size_t)l * PRED_ROWS * NE, R, K.gb[l], *K.head[l], ok, g_lk_n, g_lk_pmin, ids, nullptr);
    int card[linklane::MAXN], slot[linklane::MAXN], use[linklane::MAXN], nn = 0;
    bool fresh[linklane::MAXN] = {};
    linklane::Use prev[linklane::MAXN];
    {
        std::lock_guard<std::mutex> lk(K.mu);
        int newi[linklane::MAXN], nnew = 0;
        for (int i = 0; i < n; i++) {   // an issued pull of this layer still in its slot: published again, no copy
            int j = -1;
            const int r = K.ring.renew(l, ids[i], seq, &j);
            if (r >= 0) { card[nn] = j; slot[nn] = r; use[nn] = K.ring.at(j, r).use; ids[nn] = ids[i]; nn++; }
            else newi[nnew++] = ids[i];
        }
        int cap[3] = {};
        for (int j = 0; j < 3; j++) cap[j] = j < K.nc ? K.nr - K.ring.held(j, l, seq) : 0;
        int cd[linklane::MAXN];
        const int na = linklane::assign(nnew, K.elig[l], K.nelig[l], cap, K.ctr, cd);
        for (int i = 0; i < na; i++) {
            const int r = K.ring.take(cd[i], l, newi[i], seq, &prev[nn]);
            DCHECK(r >= 0, "link lane: no ring slot on card %d for layer %d", cd[i], l);
            card[nn] = cd[i];
            slot[nn] = r;
            use[nn] = K.ring.at(cd[i], r).use;
            ids[nn] = newi[i];
            fresh[nn] = true;
            nn++;
        }
    }
    int* it = K.h_it + l * linklane::IW;
    it[1] = nn;
    for (int i = 0; i < nn; i++) {
        int* x = it + 2 + i * linklane::IE;
        x[0] = ids[i];
        x[1] = card[i];
        x[2] = (int)K.lidx[card[i]][(size_t)slot[i] * NL + l];
        x[3] = slot[i];
        x[4] = use[i];
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    ((volatile int*)it)[0] = seq;
    K.s_pub += nn;
    K.s_lay++;
    int nf = 0;
    for (int i = 0; i < nn; i++) nf += fresh[i];
    K.s_renew += nn - nf;
    if (!nf) return;
    {   // review M2: the copies are the card's copier's (this thread goes on to the next layer's list at once)
        std::lock_guard<std::mutex> lk(K.mu);
        for (int i = 0; i < nn; i++) {
            if (!fresh[i]) continue;
            K.cq[card[i]].push_back({l, ids[i], slot[i], use[i], seq, prev[i]});
            K.pend++;
        }
    }
    for (int j = 0; j < 3; j++) K.ccv[j].notify_one();
}
// one copy job of card j (its copier thread, pick order): after layer l-1's lane (START=lane), the release of the slot's
// previous occupant and every VRAM copy out of the slot; then host -> slot, repack, landing word
static void lk_copy(Engine* E, int j, const LinkLane::CJob& jb) {
    LinkLane& K = *E->lk;
    const int l = jb.l, r = jb.r, e = jb.e, seq = jb.seq;
    Layer& W = E->L[l];
    if (!g_lk_start_pred && l >= 1 && !lk_wait(E, E->yflag + (l - 1) * 16, seq, true, "the lane of the previous layer", l)) return;
    if (jb.prev.l >= 0 && !lk_wait(E, K.h_rel + (j * NL + jb.prev.l) * 16, jb.prev.seq, true, "the release of a ring slot", l)) return;
    const size_t PB = expert_bytes(pool_fmt(E, W.lid));
    {
        Card& c = E->cards[j];
        DevGuard dg(c.dev);
        {
            std::lock_guard<std::mutex> lk(K.mu);
            linklane::Use& x = K.ring.at(j, r);
            for (int k = 0; k < 3; k++)
                if (x.d2d & (1 << k)) DCK(cudaStreamWaitEvent(K.ls[j], K.ev_d2d[j][r][k], 0));
            x.d2d = 0;
        }
        uint8_t* dst = c.dpool + K.off[j][(size_t)r * NL + l];
        const uint8_t* src = W.hx[e];
        const size_t ch = (size_t)(g_lk_chunk * 1048576.0) & ~(size_t)255;
        const auto tc = clk::now();
        for (size_t o = 0; o < PB; o += ch) {
            if (g_lk_gbps > 0)   // pacing by sleeping on this card's copier only (review M2: no busy loop, no list waits)
                std::this_thread::sleep_until(tc + std::chrono::nanoseconds((long long)((double)o / g_lk_gbps)));
            DCK(cudaMemcpyAsync(dst + o, src + o, std::min(ch, PB - o), cudaMemcpyHostToDevice, K.ls[j]));
        }
        // review M1: always on the link stream itself, never on the card's shared pack stream (DSV4_GQ8PACK_STREAM):
        // a W10 pack queued there waits for the compute stream, which may spin for this landing (deadlock)
        if (gq8_on(E)) {
            gq8_pack_after(E, l, c, dst, c, K.ls[j], true, false);
            if (g_gq8chk) gq8_check(E, l, dst, src, false, "W15 link pull", K.ls[j], c.dev);
        }
        lkdev::k_link_landed<<<1, 1, 0, K.ls[j]>>>(K.d_land[j] + r, jb.use);
        DCK(cudaGetLastError());
        {
            std::lock_guard<std::mutex> lk(K.mu);
            DCK(cudaEventRecord(K.ev_land[j][r], K.ls[j]));
            if (K.ring.at(j, r).use == jb.use) K.ring.at(j, r).issued = true;   // (a later take may own the slot already)
        }
        K.s_new++;
        K.s_linkb += (long)PB;
        if (g_lk_chk && !gq8_on(E)) {   // debug: the landed bytes = the host copy (the link stream never waits on compute)
            DCK(cudaMemcpyAsync(K.chk, dst, PB, cudaMemcpyDeviceToHost, K.ls[j]));
            DCK(cudaStreamSynchronize(K.ls[j]));
            DCHECK(!memcmp(K.chk, src, PB), "DSV4_LINKLANE_CHK: layer %d expert %d ring slot %d card %d differs from its host copy", l, e, r, j);
        }
    }
}
static void lk_copier(Engine* E, int j) {
    LinkLane& K = *E->lk;
    for (;;) {
        LinkLane::CJob jb;
        {
            std::unique_lock<std::mutex> lk(K.mu);
            K.ccv[j].wait(lk, [&] { return K.stop.load() || !K.cq[j].empty(); });
            if (K.stop.load()) return;
            jb = K.cq[j].front();
            K.cq[j].pop_front();
        }
        lk_copy(E, j, jb);
        K.pend--;
    }
}
static void lk_thread(Engine* E) {
    LinkLane& K = *E->lk;
    for (;;) {
        std::pair<int, int> ps;
        {
            std::unique_lock<std::mutex> lk(K.mu);
            K.cv.wait(lk, [&] { return K.stop.load() || !K.q.empty(); });
            if (K.stop.load()) return;
            ps = K.q.front();
            K.q.pop_front();
            K.busy.store(1);
        }
        for (int l = 1; l < NL && !K.stop.load(std::memory_order_relaxed); l++)
            if (lk_on_shape(E, l, ps.second)) lk_layer(E, ps.first, ps.second, l);
        K.busy.store(0);
    }
}
// per-pass line (the pass before; its tokens = how far this pass starts after it)
static void lk_line(Engine* E, int s_now) {
    LinkLane& K = *E->lk;
    if (K.p_seq < 0) return;
    const long pub = K.s_pub - K.l_pub, nw = K.s_new - K.l_new, rn = K.s_renew - K.l_renew, used = K.s_used - K.l_used;
    const long linkb = K.s_linkb - K.l_linkb, av = K.s_admv - K.l_admv, ah = K.s_admh - K.l_admh;
    const double laneb = K.s_laneb - K.l_laneb;
    const int tok = s_now >= 0 && K.p_s >= 0 ? s_now - K.p_s : 0;
    K.t_tok += std::max(0, tok);
    K.t_pass++;
    if (g_lk_log)
        logf_("linklane pass %d rows %d tokens %d: pulls %ld (new %ld, kept %ld), used %ld, wasted %ld; lane %.1f MB (%.3f GB/token); "
              "link %.1f MB; admissions from VRAM %ld, from host %ld\n",
              K.p_seq, K.p_R, tok, pub, nw, rn, used, pub - used, laneb / 1e6, tok > 0 ? laneb / 1e9 / tok : 0.0, linkb / 1e6, av, ah);
    K.l_pub = K.s_pub; K.l_new = K.s_new; K.l_renew = K.s_renew; K.l_used = K.s_used; K.l_linkb = K.s_linkb;
    K.l_admv = K.s_admv; K.l_admh = K.s_admh; K.l_laneb = K.s_laneb;
    K.p_seq = -1;
}
// a run-ahead pass starts (its tier state is final): hand it to the pull thread
static void lk_pass(Engine* E, int s, int R) {
    if (!E->lk) return;   // (callers: run-ahead passes only)
    LinkLane& K = *E->lk;
    lk_line(E, s);
    K.p_seq = E->seq;
    K.p_R = R;
    K.p_s = s;
    {
        std::lock_guard<std::mutex> lk(K.mu);
        K.q.push_back({E->seq, R});
    }
    K.cv.notify_one();
}
static void lk_report(Engine* E, const char* when) {
    LinkLane* K = E->lk;
    if (!K) return;
    lk_line(E, -1);
    K->p_s = -1;
    const long pub = K->s_pub - K->r_pub, used = K->s_used - K->r_used;
    const double laneb = K->s_laneb - K->r_laneb;
    if (K->t_pass)
        logf_("linklane totals (%s): %ld passes, %ld tokens; pulls %ld (new copies %ld, kept in their slot %ld), used %ld (%.1f %%), "
              "wasted %ld; lane %.3f GB/token; link %.3f GB/token; admissions from VRAM %ld, from host %ld\n",
              when, K->t_pass, K->t_tok, pub, K->s_new - K->r_new, K->s_renew - K->r_renew, used, pub ? 100.0 * used / pub : 0.0,
              pub - used, K->t_tok ? laneb / 1e9 / K->t_tok : 0.0, K->t_tok ? (K->s_linkb - K->r_linkb) / 1e9 / K->t_tok : 0.0,
              K->s_admv - K->r_admv, K->s_admh - K->r_admh);
    K->r_pub = K->s_pub; K->r_new = K->s_new; K->r_renew = K->s_renew; K->r_used = K->s_used; K->r_linkb = K->s_linkb;
    K->r_admv = K->s_admv; K->r_admh = K->s_admh; K->r_laneb = K->s_laneb;
    K->t_tok = K->t_pass = 0;
}
static void lk_stop(Engine* E) {
    if (!E->lk) return;
    lk_report(E, "exit");
    {
        std::lock_guard<std::mutex> lk(E->lk->mu);
        E->lk->stop = true;
    }
    E->lk->cv.notify_one();
    if (E->lk->th.joinable()) E->lk->th.join();
    for (int j = 0; j < 3; j++) {
        E->lk->ccv[j].notify_one();
        if (E->lk->cth[j].joinable()) E->lk->cth[j].join();
    }
    for (int j = 0; j < E->lk->nc; j++)
        if (E->lk->ls[j]) { DevGuard dg(E->cards[j].dev); cudaStreamSynchronize(E->lk->ls[j]); }
    lk_free(E);
}
// decode thread, after layer l's routing: the pass's pulls (the lane skips them); n = 0 when the layer has none
static int lk_list(Engine* E, int l, int R, int* e) {
    if (!lk_on_shape(E, l, R)) return 0;   // (moe_process: run-ahead passes only)
    LinkLane& K = *E->lk;
    const volatile int* it = K.h_it + l * linklane::IW;
    hspin(E, it, E->seq, "link lane pull list");
    std::atomic_thread_fence(std::memory_order_acquire);
    const int n = std::min((int)it[1], linklane::MAXN);
    for (int i = 0; i < n; i++) e[i] = it[2 + i * linklane::IE];
    return n;
}
// dyn_update (W10): the admission of an expert held in a ring slot copies VRAM -> VRAM on the slot card's link stream
// after the slot's landing; ev = the admission's pend event (the slot card's). false = the host copy as before.
// No wait on the slot card's compute stream: the victim is not read in this pass (not routed in it, and adaptive
// top-k is off here), the next passes see its table entry -1 (set in stream order before them).
static bool lk_adm(Engine* E, Layer& W, int e, Card& sc, uint8_t* dst, size_t PB, cudaEvent_t ev) {
    LinkLane* K = E->lk;
    if (!K || !g_lk_admv || E->o.drop_w > 0) return false;
    const int k = lk_card_index(E, sc.dev);
    std::lock_guard<std::mutex> lk(K->mu);
    int j = -1;
    const int r = K->ring.find(W.lid, e, &j);
    // (review N1: no hostx test, the split pool needs P2P. Review L2: no wait for the slot card's compute stream as W10
    // has: that stream may hold a k_link_apply spinning for a landing queued behind this copy's link stream; safe
    // because the victim is not routed in this pass and its table entry goes -1 before the next pass)
    if (r < 0 || k < 0 || k > 2 || !K->ev_d2d[j][r][k]) {
        if (r >= 0) K->s_admh++;
        return false;
    }
    const uint8_t* src = E->cards[j].dpool + K->off[j][(size_t)r * NL + W.lid];
    DevGuard dg(sc.dev);
    DCK(cudaStreamWaitEvent(K->ls[k], K->ev_land[j][r], 0));
    DCK(cudaMemcpyAsync(dst, src, PB, cudaMemcpyDeviceToDevice, K->ls[k]));
    DCK(cudaEventRecord(K->ev_d2d[j][r][k], K->ls[k]));
    K->ring.at(j, r).d2d |= (uint8_t)(1 << k);
    DCK(cudaEventRecord(ev, K->ls[k]));
    if (g_gq8chk) gq8_check(E, W.lid, dst, W.hx[e], false, "W16 link admission (VRAM)", K->ls[k], sc.dev);
    K->s_admv++;
    return true;
}
// before a host copy is freed (memory guard): no pull may still read one. The pull thread finishes the last pass
// (it waits only for that pass's words, all raised by now), then the link streams drain (they never wait for a compute
// stream). Between passes only, on the decode thread
static void lk_quiesce(Engine* E);
// review H2: the prefill borrows the pool tail, where the ring may lie. on: no pull in flight, contents forgotten,
// no pass may pull until off (lk_on_shape); off: pulls again (fresh slots, new use ids)
static void lk_borrow(Engine* E, bool on) {
    LinkLane* K = E->lk;
    if (!K) return;
    lk_quiesce(E);
    if (on) {
        std::lock_guard<std::mutex> lk(K->mu);
        K->ring.clear();
    }
    K->active.store(!on);
}
static void lk_quiesce(Engine* E) {
    LinkLane* K = E->lk;
    if (!K) return;
    auto t0 = clk::now();
    for (;;) {
        bool idle;
        {
            std::lock_guard<std::mutex> lk(K->mu);
            idle = K->q.empty() && K->busy.load() == 0 && K->pend.load() == 0;
        }
        if (idle) break;
        std::this_thread::yield();
        DCHECK(ms_since(t0) < 120000, "link lane: the pull thread did not finish its pass in 120 s");
    }
    for (int j = 0; j < K->nc; j++)
        if (K->ls[j]) { DevGuard dg(E->cards[j].dev); DCK(cudaStreamSynchronize(K->ls[j])); }
}
