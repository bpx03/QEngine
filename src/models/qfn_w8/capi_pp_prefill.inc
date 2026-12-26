// Flash-Next / Qwen4 C API: FLASH_PAR=pp_prefill. Lines 3312-3989 of flash_capi.cpp before the R5 split.
// Holds: D3 / context-parallel switches (g_cp_*), pp_hybrid_init, prompt-end checkpoints, pp_start .. pp_step.
// Piece of capi.cpp, included inside extern "C" after the extern "C" opening.

// [q4cp-tp] FLASH_PP_CP: the pp_prefill flavour on 2 cards: 1 = D3 (two full-layer C workers, context-parallel), 0 = mode A
// (layer pipeline, only with FLASH_PAR=pp_prefill; the 2-card default takes plain TP2, [det-2card]). Qwen4 default 1 (user 12-04), QFN default 0
// [q4int2-review H1] D3's C workers push into the peer card's memory directly (no staged fallback): only with peer access
// both ways and the engine's P2P mode on (QE_P2P=0: off). Set once in qe_create before any use
static bool g_cp_peer = false;
// [cp-host] D3 without peer access: the C workers' pushes go through pinned host memory (Worker::cph_). On by default on
// Windows (WDDM has no P2P on GeForce), opt-in elsewhere (FLASH_CP_HOST=1); g_cp_ok: D3 possible at all
static bool g_cp_host = false, g_cp_ok = false;
// [win-d3-excl] D3 over host memory beside TP2 work (Windows / WDDM): the TP ranks' collectives spin in kernels on host
// flags; next to a running C-worker prefill the two cards deadlocked (a long prompt while two conversations decode, 1st
// run every time, any context): under WDDM a copy whose stream still waits (behind a spinning kernel, an event or a
// stream wait value) holds up every later copy of the context on any stream (kernels on other streams are not held up;
// scripts/two_stream_probe.py). A C worker's expert-staging copies wait behind its k_cp_wait (batch j waits for the
// peer's push of batch j - 1), the TP step's uploads / downloads queue behind them, the other card's TP collective
// spins for that step, and the other C worker's copies queue behind its TP step: a cycle. The engine's watchdog traps
// after QE_COLL_TIMEOUT_MS (20 s); that trap is what logs nvlddmkm event 153, not the OS GPU timeout (TDR): a longer
// TdrDelay does not help. With peer access unchanged. Host mode: TP steps and other TP
// prefills wait while the C workers run (decoders pause for the D3 prefill; it is ~2x faster than TP2 here), and a step
// launched ahead finishes before they start. FLASH_CP_HOST_EXCL=0: off (as before)
static bool cp_host_excl_on() {
    static const bool on = env_int("FLASH_CP_HOST_EXCL", 1) != 0;
    return g_cp_host && on && !flash::g_cp_pace.load(std::memory_order_relaxed);  // ([cp-pace] no gate beside paced batches)
}
// [q4-d3poll] the D3 driver runs slot's prompt (st 1): the TP ranks have no work for it until the hand-over, so a poll
// of it needs no bind (h.st under its lock: the driver thread writes it)
static bool pp_running(FE* e, int slot) {
    if (!e->pph || e->pph->slot != slot) return false;
    std::lock_guard<std::mutex> lk(e->pph->mu);
    return e->pph->st == 1 && e->pph->slot == slot;
}
// [q4-d3poll] steps may be launched ahead while prompts are in flight: only when the one prompt in flight is a D3
// prompt whose driver still runs (not over host memory: there the TP ranks are quiesced between C batches). The
// prompt's start and hand-over drain first (qe_prefill_more_slot). FLASH_D3_AHEAD=0: off (no launch-ahead during a
// prefill, as before)
static bool d3_ahead_beside(FE* e, int slot) {
    static const bool on = env_int("FLASH_D3_AHEAD", 1) != 0;
    return on && e->pph && e->pph->cp && !g_cp_host && pp_running(e, slot);
}
static bool pf_ahead_ok(FE* e) {
    return e->pfs.empty() || (e->pfs.size() == 1 && d3_ahead_beside(e, e->pfs.front().slot));
}
// [cp-pace] D3 over host memory beside decoders without the gate (the copy-queue cycle above). Host-paced batches (Worker::cp_pace_wait) enqueue a layer only once the peer's push of it has landed,
// so no queue ever waits on the other card. FLASH_CP_PACE: 0 off (gate / interleave), 1 prompts that start while
// another conversation decodes (others: graphs + the gate), 2 every D3 prompt
static bool cp_others_decode(FE* e, int slot) {
    for (int s = 0; s < (int)e->sl.size(); s++) {
        const Slot& q = e->sl[s];
        if (s != slot && q.active && !q.paused) return true;
    }
    return false;
}
static bool cp_pace_for(FE* e, int slot) {
    static const int mode = env_int("FLASH_CP_PACE", 0);
    if (!g_cp_host || mode <= 0) return false;
    return mode >= 2 || cp_others_decode(e, slot);
}
// TP work for another slot than the D3 prompt's (slot -1: any) while the C workers run, for the holder's scope:
// [win-d3-yield] FLASH_CP_YIELD_BATCHES=n (default 1): between their batches, after n more batches of the prompt (the C
// workers stop at a batch start, both cards idle; the decoders' gap ~ one D3 batch); 0: until the prompt's end. The
// holder's TP work finishes on the devices (a step launched ahead too) before the C workers go on
struct CpHostHold {
    FE* e;
    bool held = false;
    static int& depth() { static thread_local int d = 0; return d; }  // (nested entry points: the outer one holds)
    CpHostHold(FE* fe, int slot, const char* what) : e(fe) {
        if (depth() > 0 || !e->pph || !e->pph->cp || !cp_host_excl_on()) return;
        PpHy& h = *e->pph;
        if (h.st != 1 || h.slot == slot) return;
        static const int yb = env_int("FLASH_CP_YIELD_BATCHES", 1);
        const double t0 = FE::now_ms();
        if (yb > 0) {
            flash::cp_gate_acquire(yb);
            held = true;
            depth()++;
        } else {
            std::unique_lock<std::mutex> lk(h.mu);
            h.cv.wait(lk, [&] { return h.st != 1; });
        }
        static int said = 0;
        if (said < 4 || e->log) {
            said++;
            fprintf(stderr, "[qflash] D3 over host memory: %s waited %.0f ms for the context-parallel prefill (%s)\n", what,
                    FE::now_ms() - t0, yb > 0 ? "FLASH_CP_YIELD_BATCHES" : "FLASH_CP_HOST_EXCL");
        }
    }
    ~CpHostHold() {
        if (!held) return;
        depth()--;
        for (int r = 0; r < e->ng; r++) { cudaSetDevice(e->devs[r]); cudaDeviceSynchronize(); }
        flash::cp_gate_release();
    }
};
static bool cp_peer_ok(const std::vector<std::string>& devs) {
    if (devs.size() != 2 || !env_int("QE_P2P", 1)) return false;
    int a = 0, b = 0;
    const int d0 = std::stoi(devs[0]), d1 = std::stoi(devs[1]);
    if (d0 == d1) return false;
    if (cudaDeviceCanAccessPeer(&a, d0, d1) != cudaSuccess || cudaDeviceCanAccessPeer(&b, d1, d0) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return a && b;
}
static bool pp_cp_on() {
#ifdef QE_Q35
    static const int dflt = 1;
#else
    static const int dflt = 0;
#endif
    // (pf2c review L4, pf2c2 review M2: the C workers run the one-rank trunk only; a switch that keeps it off turns D3 off
    // here, in both builds: TP2 prefill instead of the trunk CHECK in a C worker at the first D3 prompt)
    static const bool on = env_int("FLASH_PP_CP", dflt) != 0 && [] {
        const char* off = Worker::pf1r_env_off();
        if (!off) return true;
        fprintf(stderr, "[qflash] context-parallel prefill (D3) off: %s disables the one-rank prefill trunk the C workers run\n", off);
        return false;
    }();
    return on && g_cp_ok;
}
// [q4-i59] what each card's D3 C worker needs beside its TP rank, the one set of numbers every D3 memory decision and log
// line uses: the part kept free while the TP rank loads (FLASH_CP_HOLD_GB) and its band (K / V, batch rows, ring), which
// lives in the TP rank's KV pool when the pool has room to lend it and is the worker's own memory otherwise
static double cp_hold_bytes() { return env_double("FLASH_CP_HOLD_GB", 4.5) * 1e9; }
static double cp_band_bytes(long long cp_ctx, int ng) {
    return (double)Worker::stage_arena_bytes(0, LAYERS, true, true, (int)cp_ctx, ng, env_int("FLASH_CP_BAND_ROWS", 4096));
}
// ---------------------------------------------------------------- FLASH_PAR=pp_prefill: per-request hybrid (PpHy)
// copy rate into card `dst` from pinned host memory (src < 0) or from card src (peer copy), bytes / s; 0 on failure
static double pp_probe_gbs(int dst, int src) {
    const size_t n = (size_t)64 << 20;
    void *d = nullptr, *h = nullptr;
    CUDA_CHECK(cudaSetDevice(dst));
    if (cudaMalloc(&d, n) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
    bool ok = true;
    if (src < 0) ok = cudaHostAlloc(&h, n, cudaHostAllocPortable) == cudaSuccess;
    else { CUDA_CHECK(cudaSetDevice(src)); ok = cudaMalloc(&h, n) == cudaSuccess; CUDA_CHECK(cudaSetDevice(dst)); }
    double gbs = 0;
    if (ok) {
        cudaEvent_t a, b;
        CUDA_CHECK(cudaEventCreate(&a));
        CUDA_CHECK(cudaEventCreate(&b));
        CUDA_CHECK(cudaMemcpy(d, h, n, cudaMemcpyDefault));  // (warm-up)
        CUDA_CHECK(cudaEventRecord(a, 0));
        for (int i = 0; i < 4; i++) CUDA_CHECK(cudaMemcpyAsync(d, h, n, cudaMemcpyDefault, 0));
        CUDA_CHECK(cudaEventRecord(b, 0));
        CUDA_CHECK(cudaEventSynchronize(b));
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
        gbs = ms > 0 ? 4.0 * n / (ms * 1e-3) : 0;
        CUDA_CHECK(cudaEventDestroy(a));
        CUDA_CHECK(cudaEventDestroy(b));
    }
    (void)cudaGetLastError();
    if (h) { if (src < 0) cudaFreeHost(h); else { cudaSetDevice(src); cudaFree(h); cudaSetDevice(dst); } }
    cudaFree(d);
    return gbs;
}

static void restart_stages_off();  // (capi_pp.inc)
// false: the D3 C workers ran out of device memory while loading ([q4-hogfix]); the caller serves plain TP2
static bool pp_hybrid_init(FE* e, const std::string& model, const std::vector<int>& bounds, const std::vector<std::vector<int>>& cold,
                           const std::vector<float>& prior, const std::vector<int>& draft_ids) {
    (void)model;
    PpHy* h = new PpHy;
    h->bounds = bounds;
    if (e->ng == 2 && pp_cp_on()) {  // [q4cp-tp] two full-layer C workers with views of the TP ranks
        h->cp = true;
        std::vector<const Worker*> vw(e->W.begin(), e->W.end());
        Plan pl = make_plan(1, std::vector<double>(1, 1.0))[0];
        pl.max_seqs = 1;
        struct CpResGuard { CpResGuard() { Worker::set_cp_reserve(cp_smres()); } ~CpResGuard() { Worker::set_cp_reserve(0); } };
        std::optional<CpResGuard> cp_res_guard;  // [q4cp-smres] (review L5: reset on any exit)
        cp_res_guard.emplace();
        // [q4-hogfix] a load-time out-of-memory in a C worker (VRAM taken by other processes after the fit check, or
        // FLASH_CP_FIT=0 on cards too small for D3) throws here instead of ending the process: the TP ranks are loaded, so
        // the engine serves plain TP2. [q4-i59] the half-loaded C workers free everything they allocated
        // (release_failed_load); qe_create then gives the free VRAM to the TP ranks' expert caches (ec_add_free)
        struct OomThrow { OomThrow() { Worker::set_load_oom_throw(true); } ~OomThrow() { Worker::set_load_oom_throw(false); } };
        try {
            OomThrow ot;
            for (int r = 0; r < 2; r++) {
                CUDA_CHECK(cudaSetDevice(e->devs[r]));
                Comm c1 = comm_create(1, ARU_MAX * H, H);
                c1.dev[0] = e->devs[r];
                Worker* c = new Worker(pl, e->devs[r], c1, (int)e->cp_ctx, e->checkpoint.format);
                h->S.push_back(c);
                c->set_cold(cold);
                c->set_expert_prior(prior);
                c->set_draft_vocab(draft_ids);
                c->set_views(vw, r);
                c->set_arena(e->W[r]);
                c->load(e->st, e->ht, &e->mst);
                c->alloc_state();
                c->set_ngram(e->ngd);
                c->use_slot(0, 0);
                c->reset();
            }
        } catch (const std::bad_alloc&) {
            (void)cudaGetLastError();
            const int dv = h->S.empty() ? e->devs[0] : h->S.back()->device();
            size_t freed = 0;
            for (Worker* c : h->S) freed += c->release_failed_load();  // [q4-i59] (the objects stay: no destructor, nothing points at them)
            for (int r = 0; r < 2; r++) freed += qe_ws_release_more(e->devs[r]);  // (review L3: their workspace reservations)
            g_cp_part_live.store(false, std::memory_order_relaxed);  // (review L7c: no C worker holds a partition)
            fprintf(stderr, "[qflash] D3 off: the context-parallel workers ran out of device memory while loading (GPU%d); their "
                    "%.2f GB freed, every prompt prefills in plain TP2\n", dv, freed / 1e9);
            delete h;
            return false;
        }
        cp_res_guard.reset();
        h->S[0]->cp_link(h->S[1]);
        h->S[1]->cp_link(h->S[0]);
        for (int r = 0; r < 2; r++) h->S[r]->cp_band_init(e->W[r]);
        // [q35-dfl-ctx] the prompt's last block-input rows from the context-parallel workers into both TP ranks' drafters
        Worker::dfl_cp_setup(e->W.data(), h->S.data());
        // [q35-d3-ckpt] checkpoints inside a D3 prefill: each C worker keeps a device copy of its recurrent state
        // (taken at the batch ends that are checkpoints). FLASH_CP_CKPT=0: none (such prompts keep only the prompt end)
        if (env_int("FLASH_CP_CKPT", 1)) {
            bool ok = true;
            for (int r = 0; r < 2; r++) ok = h->S[r]->cp_snap_init() && ok;
            if (!ok) for (int r = 0; r < 2; r++) h->S[r]->cp_snap_free();
            fprintf(stderr, "[qflash] CP hybrid: D3 checkpoints %s (FLASH_CP_CKPT; state copy %.0f MB per card, in the C worker's memory)\n",
                    ok ? "on" : "off: no room for the state copy", h->S[0]->cp_snap_bytes() / 1048576.0);
        }
        static const long long thr = std::max<long long>(env_ll("FLASH_CP_MIN_TOKENS", 6144), 2 * PFM + 1);  // (review M5; [q35-pf2c2-xo] 1.7.2 server, empty: TP2 / D3 5.6K 423-436 / 456, 6.1K 433-516 / 459, 6.7K 471-512 / 465 ms)
        h->thr = thr;
        // [q35-pf2c2-xo] another slot decoding: D3 from the floor (2 PFM + 1). Plain TP2 interleaves the prompt's chunks with
        // the others' steps (they keep ~6.7 ms gaps) and gets a much longer TTFT; D3 runs beside them (1.7.2 server, 2 decoders:
        // 5K 757 -> 498 ms, 7K 1137 -> 526 ms; the decoders' gaps ~16.5 ms during the prefill). Empty server: thr.
        // FLASH_CP_MIN_TOKENS_BUSY=n another threshold under load (also above thr: fewer D3 prompts beside decoders);
        // 0: off (thr in both cases)
        {
            static const long long tb = env_ll("FLASH_CP_MIN_TOKENS_BUSY", 2 * PFM + 1);
            h->thr_busy = tb > 0 ? std::max<long long>(tb, 2 * PFM + 1) : -1;
        }
        h->cp_ctx = e->cp_ctx;
        fprintf(stderr, "[qflash] CP hybrid: context-parallel prefill on GPU%d + GPU%d (C workers %.2f / %.2f GB), prompts with >= %lld "
                "uncached tokens (FLASH_CP_MIN_TOKENS), >= %lld while another conversation decodes (FLASH_CP_MIN_TOKENS_BUSY)\n",
                e->devs[0], e->devs[1], h->S[0]->weight_gb(), h->S[1]->weight_gb(), h->thr, h->thr_busy >= 0 ? h->thr_busy : h->thr);
        {  // (pf2c2 review L2: both thresholds)
            const long long tb = h->thr_busy >= 0 ? h->thr_busy : h->thr;
            if (h->cp_ctx <= std::min(h->thr, tb))
                fprintf(stderr, "[qflash] CP hybrid: FLASH_CP_MAX_CTX %lld <= the D3 thresholds (%lld idle, %lld busy): no prompt takes D3\n",
                        h->cp_ctx, h->thr, tb);
            else if (h->cp_ctx <= std::max(h->thr, tb))
                fprintf(stderr, "[qflash] CP hybrid: FLASH_CP_MAX_CTX %lld <= FLASH_CP_MIN_TOKENS%s %lld: D3 only %s\n", h->cp_ctx,
                        tb > h->thr ? "_BUSY" : "", std::max(h->thr, tb),
                        tb > h->thr ? "on an otherwise idle server" : "while another conversation decodes");
        }
        if (h->cp_ctx < e->ctx)
            fprintf(stderr, "[qflash] CP hybrid: prompts of up to %lld tokens (FLASH_CP_MAX_CTX); longer ones prefill TP2 (context %d)\n",
                    h->cp_ctx, e->ctx);
        e->pph = h;
        return true;
    }
    // the stages hold one sequence (slot 0); FLASH_MAX_SEQS sizes the TP ranks' slots
    std::vector<const Worker*> views(e->W.begin(), e->W.end());
    qe_set_load_oom_fallback(restart_stages_off);  // [det-2card] a stage that does not fit: never the end of the start (until the load is over)
    h->S = pp_make_stages(e->devs, bounds, e->ctx, e->st, e->ht, &e->mst, cold, prior, draft_ids, e->ngd, e->checkpoint.format, views, 1);
    int maxb = 0;
    for (Worker* w : h->S) maxb = std::max(maxb, w->pf_batch());
    h->pp = new PpEngine(h->S, std::max(maxb, MAXP));
    h->pp->all([](int, Worker* w) { w->use_slot(0, 0); w->reset(); });
    // link rates for the pick (the startup probe; FLASH_TEST_LINK_GBPS emulation: its rate)
    double h2d = 1e30, peer = 1e30;
    for (int r = 0; r < e->ng; r++) {
        h2d = std::min(h2d, pp_probe_gbs(e->devs[r], -1));
        if (r) peer = std::min(peer, pp_probe_gbs(e->devs[r], e->devs[r - 1]));
    }
    const double emu = env_double("FLASH_TEST_LINK_GBPS", 0.0) * 1e9;
    if (emu > 0 && env_int("FLASH_TEST_LINK_HOST", 0)) h2d = std::min(h2d, emu);
    double xlink = e->comm.p2p ? peer : h2d / 2;  // host-staged exchanges: D2H then H2D
    if (emu > 0) xlink = std::min(xlink, emu);
    pp_set_h2d_probe(h2d / 1e9);
    flash_pp::TpModel tm;
    tm.h2d = h2d;
    tm.xlink = xlink;
    tm.host = 0;
    for (Worker* w : e->W) tm.host = std::max(tm.host, (double)w->cold_bytes());
    tm.B = pf_batch_all(e->W) - PFM;
    tm.u = env_double("FLASH_PP_TP_U", e->ng == 2 ? 0.157 : 0.145);  // ms per row and pass (fit: 90K, real link)
    tm.xb = e->ng == 2 ? 555e3 : 555e3 * 2.0 / 3.0;
    const double cx = env_double("FLASH_PP_COST_X", 0.68);  // planner -> measured (mode B 3 cards 90K: 9.3 s vs 13.8 s model)
    auto tp_ms = [&](long long p) { return flash_pp::tp_prefill_ms(tm, p); };
    auto pp_ms = [&](long long p) { double w = 0; pp_microbatch(h->S, bounds, p, &w); return cx * w + 30.0; };  // + the state hand-over
    if (env_set("FLASH_PP_MIN_TOKENS")) h->thr = env_ll("FLASH_PP_MIN_TOKENS", -1);
    else h->thr = flash_pp::pp_threshold(tp_ms, pp_ms, std::max(8192, e->ctx), env_double("FLASH_PP_MARGIN", 0.10));
    fprintf(stderr, "[qflash] PP hybrid: %d prefill stages (layers", e->ng);
    for (int s2 = 0; s2 < e->ng; s2++) fprintf(stderr, " %d-%d", bounds[s2], bounds[s2 + 1] - 1);
    fprintf(stderr, "), shared expert views; links: host -> card %.1f GB/s, card -> card %.1f GB/s, TP exchanges %.1f GB/s%s\n", h2d / 1e9,
            peer / 1e9, xlink / 1e9, emu > 0 ? " (emulated)" : "");
    for (long long p : {8192LL, 32768LL, 90000LL})
        fprintf(stderr, "[qflash] PP hybrid model: %lldK tokens TP %.1f s (staging floor %.1f s, exchange floor %.1f s), pipelined %.1f s\n",
                p / 1024, tp_ms(p) / 1e3, flash_pp::tp_staging_floor_ms(tm, p) / 1e3, flash_pp::tp_exchange_floor_ms(tm, p) / 1e3, pp_ms(p) / 1e3);
    if (h->thr >= 0)
        fprintf(stderr, "[qflash] PP hybrid: prompts with >= %lld uncached tokens prefill in the pipeline (FLASH_PP_MIN_TOKENS overrides)\n", h->thr);
    else
        fprintf(stderr, "[qflash] PP hybrid: the model never picks the pipeline on this machine (FLASH_PP_MIN_TOKENS=n forces it)\n");
    for (size_t s2 = 0; s2 < h->S.size(); s2++)
        fprintf(stderr, "[qflash] PP stage %zu GPU%d: %.2f GB, %.2f GiB free\n", s2, e->devs[s2], h->S[s2]->weight_gb(), h->S[s2]->free_bytes() / 1073741824.0);
    e->pph = h;
    return true;
}

static void take_ck(FE* e, const FE::Pf& pf, int pos);
// 7: the prompt end ([qfn-ttft-pe]), 1: system end, 8: a message start ([ckpt-tail]), 2: prompt end - 1, 3: periodic,
// 5: divergence point
static int ck_kind(const FE* e, const FE::Pf& pf, int pos) {
    if (pos == pf.n) return 7;
    if (pos == pf.hint) return 1;
    if (std::find(pf.marks.begin(), pf.marks.end(), pos) != pf.marks.end()) return 8;
    return pos == pf.n - 1 ? 2 : e->ckpt_every > 0 && pos % e->ckpt_every == 0 ? 3 : 5;  // (#41: FLASH_CKPT=0)
}
// [q35-d3-ckpt] the checkpoints of a D3 prefill of [t0, t1): `inner` = the planned positions inside (qe_start_begin: every
// ckpt_every, the system end, the divergence point, the last message starts). The system end, the divergence point and
// the message starts cut the batches there (cp_cuts; one that would leave <= PFM rows on a side is not a cut); the
// periodic ones move back to the batch end at or before them (as mode B's snap, ppb_submit), and only the last ckpt_keep
// of them (add_ck keeps no more: the older periodic states go first). The state at a checkpoint batch end is copied by
// the C worker that ran the batch (cp_snap) into a host blob in the TP ranks' layout (cp_ck_out), so a later prompt
// restores it as any TP checkpoint, whichever path then prefills its rest. FLASH_CP_CK_CHECK=1 (test): the last batch
// too, compared byte for byte with the TP slot's state after the hand-over (cp_ck_finish)
static void cp_ck_plan(FE* e, FE::Pf& pf, const std::vector<int>& inner, int t0, int t1) {
    PpHy& h = *e->pph;
    h.ck = CpCk{};
    h.ck_check.reset();
    pf.ckst.clear();
    pf.ckpos.clear();
    pf.ckk.clear();
    static const bool chk = env_int("FLASH_CP_CK_CHECK", 0) != 0;
    Conv* conv = e->sl[pf.slot].conv;
    if (!h.S[0]->cp_snap_on() || !h.S[1]->cp_snap_on() || !e->budget || !conv || (inner.empty() && !chk)) return;
    // (review M1 / M3) priority of a kind: the system end, then a message start, then the divergence point, periodic last
    auto pr = [](int k) { return k == 1 ? 0 : k == 8 ? 1 : k == 5 ? 2 : 3; };
    std::vector<int> stops;
    {  // the cuts by priority: a stop keeps > PFM rows to the range ends and to every stop taken before it
        std::vector<std::pair<int, int>> cand;  // (priority, position)
        for (int c : inner) if (ck_kind(e, pf, c) != 3) cand.push_back({pr(ck_kind(e, pf, c)), c});
        std::sort(cand.begin(), cand.end());
        for (auto& [q, c] : cand) {
            bool ok = c - t0 > PFM && t1 - c > PFM;
            for (int a : stops) ok = ok && std::abs(c - a) > PFM;
            if (ok) stops.push_back(c);
        }
        std::sort(stops.begin(), stops.end());
    }
    bool cuts_ok = true;
    std::vector<int> cuts = cp_cuts(h.S[0], h.S[1], t0, t1, h.mtp, (long long)pf.n + 8, stops, &cuts_ok);
    if (!cuts_ok) {  // (review N6) a range the batch rules cannot cut: no stops (the cuts as without checkpoints), moved states only
        stops.clear();
        cuts = cp_cuts(h.S[0], h.S[1], t0, t1, h.mtp, (long long)pf.n + 8, stops);
    }
    struct Want { int pos, kind; bool moved; };
    std::vector<Want> want;
    int moved_ex = 0;  // system ends / message starts / divergence points not cut exactly (review L3: logged)
    for (int c : inner) {
        const int k = ck_kind(e, pf, c);
        if (std::find(cuts.begin(), cuts.end(), c) != cuts.end()) { want.push_back({c, k, false}); continue; }
        moved_ex += k != 3;
        int best = -1;
        for (int x : cuts) if (x <= c && x > t0 && x < t1) best = x;
        // moved: a system end is no longer one (5, not pinned); a message start stays in its own quota (8)
        if (best >= e->ckpt_min) want.push_back({best, k == 1 ? 5 : k, true});
    }
    // one state per position: an exact one before a moved one, then by priority; at most ckpt_keep periodic ones (the last)
    std::sort(want.begin(), want.end(), [&](const Want& a, const Want& b) {
        return a.pos != b.pos ? a.pos < b.pos : a.moved != b.moved ? !a.moved : pr(a.kind) < pr(b.kind);
    });
    {
        std::vector<Want> w2;
        for (auto& x : want)
            if (w2.empty() || w2.back().pos != x.pos) w2.push_back(x);
        int np3 = 0;
        for (auto& x : w2) np3 += x.kind == 3;
        want.clear();
        for (auto& x : w2) {
            if (x.kind == 3 && np3-- > e->ckpt_keep) continue;
            want.push_back(x);
        }
    }
    if (moved_ex) {
        static int said = 0;
        if (said++ < 16)
            fprintf(stderr, "[qflash] CP: slot %d: %d system-end / message-start / divergence checkpoints moved to a batch end "
                    "(within %d rows of another or of the range end)\n", pf.slot, moved_ex, PFM);
    }
    std::vector<size_t> sizes(e->ng);
    e->job = [&](int r) {
        std::vector<Worker::Piece> ps;
        e->W[r]->state_sizes_of(pf.slot, false, ps, ckpt_fp16_env() ? 0 : 1);  // (as cp_ck_out writes them)
        sizes[r] = FE::bytes_of(ps);
    };
    e->run("cp_ck_sizes");
    const int nb = (int)cuts.size() - 1;
    std::vector<int> idx(nb, -1);
    for (auto& x : want) {
        const int j = (int)(std::find(cuts.begin(), cuts.end(), x.pos) - cuts.begin()) - 1;  // the batch that ends there
        if (j < 0 || j >= nb - 1) continue;
        if (auto st = e->new_blob<State>(sizes, conv)) {
            idx[j] = (int)pf.ckst.size();
            pf.ckst.push_back(st);
            pf.ckpos.push_back(x.pos);
            pf.ckk.push_back(x.kind);
        }
    }
    // (review N5) the test blob goes last in `blobs` below, at index pf.ckst.size()
    if (chk)
        if (auto st = e->new_blob<State>(sizes, nullptr)) { idx[nb - 1] = (int)pf.ckst.size(); h.ck_check = st; }
    h.ck.cuts = cuts;
    h.ck.snap.assign(nb, 0);
    for (int j = 0; j < nb; j++) h.ck.snap[j] = idx[j] >= 0;
    std::vector<std::shared_ptr<State>> blobs = pf.ckst;
    if (h.ck_check) blobs.push_back(h.ck_check);
    std::vector<Worker*> W = e->W;
    h.ck.out = [blobs, idx, W](int j, Worker* w) {
        State& st = *blobs[idx[j]];
        for (size_t r = 0; r < W.size(); r++) {
            const size_t o = w->cp_ck_out(W[r], st.p[r], st.n[r]);
            CHECK(o == st.n[r], "flash: D3 checkpoint of rank %zu: %zu of %zu bytes (layout)", r, o, st.n[r]);
        }
    };
}
// after the hand-over (the slot's hist covers [0, t1)): the D3 checkpoints into the conversation (as ppb_finish)
static void cp_ck_finish(FE* e, FE::Pf& pf) {
    PpHy& h = *e->pph;
    {  // ([ckpt-tail] review L1 / this branch's review L4: the oldest message starts go for the new ones, once these exist)
        int m = 0;
        for (int k : pf.ckk) m += k == 8;
        if (m && e->sl[pf.slot].conv) kve::drop_oldest_kind(*e->sl[pf.slot].conv, 8, e->ckpt_tail - m);
    }
    for (size_t k = 0; k < pf.ckpos.size(); k++) {
        auto& st = pf.ckst[k];
        st->pos = pf.ckpos[k];
        st->pend = false;
        st->prev_m = 0;
        st->kind = pf.ckk[k];
        if (arch_check_on()) { st->sum = arch_sum(*st); st->sealed = true; e->arch_verify(*st, "async checkpoint", -1); }
        e->add_ck(e->sl[pf.slot].conv, st);
        if (st->kind == 1) e->pin_prefix(pf.slot, st->pos, st);
    }
    if (h.ck_check) {
        auto tp = e->save_state(pf.slot, false, 2, FE::ROOM_NONE, false);
        size_t diff = 0, tot = 0;
        if (tp)
            for (int r = 0; r < e->ng; r++) {
                CHECK(tp->n[r] == h.ck_check->n[r], "flash: FLASH_CP_CK_CHECK sizes");
                for (size_t b = 0; b < tp->n[r]; b++) diff += tp->p[r][b] != h.ck_check->p[r][b];
                tot += tp->n[r];
            }
        fprintf(stderr, "[qflash] D3 checkpoint check at %d: %s (%zu of %zu bytes differ)\n", h.t1, !tp ? "no room" : diff ? "MISMATCH" : "equal", diff, tot);
        h.ck_check.reset();
    }
    if (e->log && !pf.ckpos.empty()) {
        fprintf(stderr, "[qflash] CP: slot %d checkpoints at", pf.slot);
        for (size_t k = 0; k < pf.ckpos.size(); k++) fprintf(stderr, " %d (kind %d)", pf.ckpos[k], pf.ckk[k]);
        fprintf(stderr, "\n");
    }
    pf.ckst.clear();
    pf.ckpos.clear();
    pf.ckk.clear();
    h.ck = CpCk{};
}
// the driver: the prompt's rows [t0, t1) through the stages; each stage's KV rows leave for the TP slot batch by batch
// [q35-pf2c2-xo] the pipeline / D3 threshold for a prompt on `slot`: D3's lower one while another slot decodes (active, not
// paused, no prompt in flight). One host thread decides for all ranks
static long long pp_thr(FE* e, int slot) {
    const PpHy& h = *e->pph;
    if (!h.cp || h.thr < 0 || h.thr_busy < 0 || h.thr_busy == h.thr) return h.thr;  // (pf2c2 review L1: a higher one counts too)
    for (int s = 0; s < (int)e->sl.size(); s++) {
        const Slot& q = e->sl[s];
        if (s == slot || !q.active || q.paused) continue;
        bool pf = false;
        for (const FE::Pf& x : e->pfs) pf |= x.slot == s;
        if (!pf) return h.thr_busy;
    }
    return h.thr;
}

static void pp_start(FE* e, FE::Pf& pf) {
    PpHy& h = *e->pph;
    Worker::pp_hold_begin();  // (no expert-group chunk moves while the stages run: they read the TP ranks' groups)
    const int n = pf.n, i = pf.i;
    int t1 = n - 1;
    h.mtp = e->k > 0;
    // [q35-d3-ckpt] D3: a system end / message start / divergence point within PFM rows of the prompt end cannot be a
    // batch cut (a batch keeps > PFM rows); the context-parallel range ends there instead and the TP path, which runs
    // the rest, saves it exactly as on TP (an agent's long system prompt + a short question: the system end)
    // (review L1 / L2: only where the D3 checkpoints are saved, and never leaving D3 fewer than FLASH_CP_MIN_TOKENS rows)
    if (h.cp && h.S[0]->cp_snap_on() && e->budget && e->sl[pf.slot].conv)
        for (int c : pf.cks)
            if (c > i + 2 * PFM && c - i >= h.thr_now && c < t1 && t1 - c <= PFM && ck_kind(e, pf, c) != 3) { t1 = c; break; }
    // checkpoints inside the pipelined range are not taken (the TP slot has no state there); the prompt end - 1 is
    // ([q35-d3-ckpt] D3: the C workers save them, see cp_ck_plan)
    std::vector<int> inner;
    while (!pf.cks.empty() && pf.cks.front() < t1) {
        if (pf.cks.front() > i) inner.push_back(pf.cks.front());
        pf.cks.erase(pf.cks.begin());
    }
    if (h.cp) {  // [q4cp-tp] the reused prefix [0, i) from the TP slot into both C workers, then the driver
        const int base = e->sl[pf.slot].base;
        for (Worker* w : h.S) { w->use_slot(0, 0); w->reset(); w->kv_claim(n); }
        e->job = [&](int r) { e->W[r]->kv_claim(n); };  // the TP slot's rows [0, n) out of the expert cache
        e->run("cp_start");
        for (Worker* t : e->W) t->sync();  // (review M3: the slot's workspace copies landed before the gather reads them)
        if (i > 0) for (Worker* w : h.S) w->cp_gather(e->W, i, base);
        h.toks = pf.ids;
        cp_ck_plan(e, pf, inner, i, t1);
        h.slot = pf.slot;
        h.t0 = i;
        h.t1 = t1;
        h.mb = 0;
        h.t_start = FE::now_ms();
        h.st = 1;
        e->pp_idle_polls = 0;
        if (h.drv.joinable()) h.drv.join();
        h.drv = std::thread([e, &h] {
            const CpOut co = cp_prefill(h.S[0], h.S[1], h.toks.data(), (int)h.toks.size(), h.t0, h.t1, h.mtp, false,
                                        [e, &h](int t0, int m, bf16* o) { ngram_rows(e->ht, h.toks, t0, m, o); }, (long long)h.toks.size() + 8,
                                        h.ck.cuts.empty() ? nullptr : &h.ck);
            h.res.batches = co.batches;
            h.res.part = co.part_batches;
            {
                std::lock_guard<std::mutex> lk(h.mu);
                h.st = 2;
            }
            h.cv.notify_all();
        });
        if (e->log) fprintf(stderr, "[qflash] CP: slot %d prompt rows [%d, %d) context-parallel (%d reused), %zu batches, %zu checkpoints\n",
                            pf.slot, i, t1, i, h.ck.cuts.empty() ? (size_t)0 : h.ck.cuts.size() - 1, pf.ckpos.size());
        return;
    }
    h.pp->all([&](int, Worker* w) { w->use_slot(0, 0); w->reset(); w->kv_claim(n); });
    pp_xfer_prepare(h.S, e->W, n);  // the TP slot's rows [0, n) out of the expert cache, states in the workspaces
    h.xf = new PpXfer(h.S, e->W);
    if (i > 0) {  // the reused prefix [0, i) of the TP slot (KV + state at i) onto the stages first
        h.xf->kv(0, i, h.mtp, 1);
        h.xf->state(h.mtp, 1);
        h.xf->wait();
    }
    h.toks = pf.ids;
    h.slot = pf.slot;
    h.t0 = i;
    h.t1 = t1;
    h.mb = pp_microbatch(h.S, h.bounds, t1 - i);
    h.t_start = FE::now_ms();
    h.st = 1;
    e->pp_idle_polls = 0;
    if (h.drv.joinable()) h.drv.join();
    h.drv = std::thread([e, &h] {
        std::vector<PpEngine::PfJob> jobs(1);
        PpEngine::PfJob& jb = jobs[0];
        jb.slot = 0;
        jb.base = 0;
        jb.prompt = h.toks.data();
        jb.np = h.t1;
        jb.nknown = (int)h.toks.size();
        jb.start = h.t0;
        jb.mtp = h.mtp;
        jb.xf = h.xf;
        jb.ngram = [e, &h](int t0, int m, bf16* o) { ngram_rows(e->ht, h.toks, t0, m, o); };
        h.res = h.pp->prefill_many(jobs, h.mb)[0];
        {
            std::lock_guard<std::mutex> lk(h.mu);
            h.st = 2;
        }
        h.cv.notify_all();
    });
    if (e->log)
        fprintf(stderr, "[qflash] PP: slot %d prompt rows [%d, %d) in the pipeline (%d reused), micro-batch %d\n", pf.slot, i, t1, i, h.mb);
}
// after the driver (the TP ranks bound to the slot): the recurrent state at t1 to the TP slot; the TP path then runs
// the prompt's last row
static void pp_finish(FE* e, FE::Pf& pf) {
    PpHy& h = *e->pph;
    e->pp_quiesce();
    for (Worker* w : h.S) w->sync();
    for (Worker* t : e->W) t->sync();
    size_t mv = 0;
    if (h.cp) {  // [q4cp-tp] the slot's rows [t0, t1) + the state at t1 into the TP ranks (S[0] ran the last batch)
        const int base = e->sl[pf.slot].base;
        for (int r = 0; r < e->ng; r++) e->W[r]->cp_handover(h.S[0], h.t1, base, h.t0);
        for (int r = 0; r < e->ng; r++) h.S[r]->cp_release(e->W[r]);
        for (int r = 0; r < e->ng; r++) e->W[r]->dfl_ext_end(h.t0, h.t1, true);  // [q35-dfl-ctx] the drafter's context
    } else {
    h.xf->state(h.mtp, 0);
    h.xf->wait();
    mv = h.xf->moved();
    delete h.xf;
    h.xf = nullptr;
    for (int r = 0; r < e->ng; r++) e->W[r]->dfl_ext_end(h.t0, h.t1, false);  // [q35-dfl-rev L6] (no rows: holes, the slot bound)
    }
    for (int r = 0; r < e->ng; r++) e->W[r]->set_slot_prev_m(pf.slot, 0);
    auto& hist = e->sl[pf.slot].hist;
    for (int j = h.t0; j < h.t1; j++) hist.push_back(pf.ids[j]);
    pf.i = h.t1;
    if (h.cp) cp_ck_finish(e, pf);  // [q35-d3-ckpt] the C workers' checkpoints into the conversation
    const double ms = FE::now_ms() - h.t_start;
    h.n_pp++;
    h.tok_pp += h.t1 - h.t0;
    h.ms_pp += ms;
    if (h.cp)  // (pf2c review L7: D3 has no micro-batch size / pipeline fill: its batch count and the threshold it was judged by)
        fprintf(stderr, "[qflash] PP: slot %d %d prompt tokens context-parallel (D3): %.0f ms (%.0f tok/s; %d batches, threshold %lld)%s\n",
                pf.slot, h.t1 - h.t0, ms, (h.t1 - h.t0) / std::max(ms, 1.0) * 1e3, h.res.batches, h.thr_now,  // (pf2c2 review L5: no hand-over size, it is counted on the mode-A path only)
                cp_smres() > 0 && h.res.part >= 0 ? (" (" + std::to_string(h.res.part) + " C batch-halves with SMs kept for decode)").c_str() : "");
    else
    fprintf(stderr, "[qflash] PP: slot %d %d prompt tokens in the pipeline: %.0f ms (%.0f tok/s; %d batches of <= %d rows, fill %.0f ms), "
            "%.0f MB handed over%s\n", pf.slot, h.t1 - h.t0, ms, (h.t1 - h.t0) / std::max(ms, 1.0) * 1e3, h.res.batches, h.mb, h.res.fill_ms, mv / 1e6,
            h.cp && cp_smres() > 0 && h.res.part >= 0 ? (" (" + std::to_string(h.res.part) + " C batch-halves with SMs kept for decode)").c_str() : "");
    h.res.part = -1;  // [q4cp-smres] (review L7: printed only for the D3 run that set it)
    h.st = 0;
    Worker::pp_hold_end();
    h.slot = -1;
    e->np_cap = 0;  // [q4pp-lend] the bands back to the pool
    e->refresh_np();
    if (!pf.cks.empty() && pf.cks.front() == pf.i) {
        take_ck(e, pf, pf.i);
        pf.cks.erase(pf.cks.begin());
    }
}
// (pf2c2 review M1 / L3 / L4) whether the pipeline / D3 would take pf now, by the checks without side effects (all but the
// band take); *thr: the threshold it was judged by. pp_step and qe_prefill_multi_caps decide with it
static bool pp_may_take(FE* e, const FE::Pf& pf, long long* thr_out) {
    const PpHy& h = *e->pph;
    if (h.st != 0 || h.thr < 0) return false;
    const int n = pf.n, i = pf.i;
    const long long thr = pp_thr(e, pf.slot);
    if (n - 1 - i < thr || n - 1 - i < PFM) return false;
    if (h.cp && n > h.cp_ctx) return false;  // [q35-ctx-1m] beyond the C workers' context: TP
    const Slot& q = e->sl[pf.slot];
    if (!pf.dev.empty() || pf.img_n || q.con || (q.conv && q.conv->steer >= 0) || e->W[0]->rope_shift(pf.slot)) return false;
    if (e->W[0]->slot_prev_m(pf.slot) != 0) return false;  // pending rows of a step: the TP path commits them first
    // the system-end checkpoint (pinned prefixes) a short way ahead: TP gets there first; (L4) without the D3 checkpoints
    // (FLASH_CP_CKPT=0 / no room for the state copy) D3 cannot save it at all: TP up to it wherever it lies
    const bool ck_lost = h.cp && !h.S[0]->cp_snap_on();
    for (int c : pf.cks)
        if (c == pf.hint && c > i && c < n - 1 && (c - i < thr || ck_lost)) return false;
    *thr_out = thr;
    return true;
}
// qe_prefill_more_slot's pipeline part: 0 (the pipeline has the prompt, not done), or -1 (the TP path runs this call)
static int pp_step(FE* e, FE::Pf& pf) {
    PpHy& h = *e->pph;
    if (h.st != 0 && h.slot == pf.slot) {
        if (h.st == 1) {
            std::unique_lock<std::mutex> lk(h.mu);
            // nothing decoded since the last poll: wait a little instead of spinning the scheduler
            if (e->pp_idle_polls++ > 0) h.cv.wait_for(lk, std::chrono::milliseconds(20), [&] { return h.st != 1; });
            if (h.st == 1) return 0;
        }
        pp_finish(e, pf);
        return -1;
    }
    long long thr = -1;
    if (!pp_may_take(e, pf, &thr)) return -1;  // (pf2c2 review M1: every -1 check before the band take below)
    const int n = pf.n;
    const Slot& q = e->sl[pf.slot];
    {  // [q4pp-lend] the stages' bands: every TP rank's rows in use (all regions, this prompt's included) below them, else TP
        for (int r = 0; r < e->ng; r++)
            if (!(h.cp ? h.S[r]->cp_take(e->W[r], n, (long long)q.base * e->period + n)
                       : h.S[r]->stage_take(e->W[r], (long long)q.base * e->period + n))) {
                if (h.cp) for (int r2 = 0; r2 < r; r2++) h.S[r2]->cp_release(e->W[r2]);
                static int said = 0;
                if (said++ < 8) fprintf(stderr, "[qflash] PP: slot %d prefills TP-wise: the KV pool's rows in use reach into GPU%d's stage band\n", pf.slot, e->devs[r]);
                return -1;
            }
        long long line = 1LL << 60;
        for (int r = 0; r < e->ng; r++) line = std::min(line, e->W[r]->lend_line_pos());
        if (line < (1LL << 60)) {
            e->np_cap = (int)(line / e->period);
            e->refresh_np();
        }
    }
    h.thr_now = thr;
    flash::g_cp_pace.store(h.cp && cp_pace_for(e, pf.slot), std::memory_order_relaxed);
    if (h.cp && cp_host_excl_on())  // [win-d3-excl] a TP step launched ahead finishes before the C workers start
        for (int r = 0; r < e->ng; r++) { CUDA_CHECK(cudaSetDevice(e->devs[r])); CUDA_CHECK(cudaDeviceSynchronize()); }
    pp_start(e, pf);
    return 0;
}

