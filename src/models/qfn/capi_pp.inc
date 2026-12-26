// Flash-Next / Qwen4 C API: FLASH_PAR=pp mode B. Lines 3990-4420 of flash_capi.cpp before the R5 split.
// Holds: ppb_submit / finish / more; kept by order: D3 pre-gate, restart_self, small-VRAM retry, qe_vram_lend.
// Piece of capi.cpp, included inside extern "C" after capi_pp_prefill.inc.
// ---------------------------------------------------------------- FLASH_PAR=pp (mode B): prompts in the stage queues
// A prompt's rows [i, n) go into the stage queues as micro-batches (PpEngine::srv_submit) at its first prefill call; the
// call returns at once and the scheduler keeps stepping the decoding slots: their batched steps queue behind at most the
// micro-batch each stage is running. Checkpoint positions are micro-batch ends; each stage copies its part of the
// committed state there into the checkpoint's host blob right after it ran that micro-batch, so the pipeline never
// drains for a checkpoint. Micro-batch rows: the planner's for the prompt (FLASH_PPB_MB overrides), at most
// FLASH_PPB_MB_BUSY (default 2048) while other slots decode (a decode step waits for at most that per stage).
static void ppb_submit(FE* e, FE::Pf& pf) {
    PpEngine& pp = *e->ppb;
    auto j = std::make_shared<PpEngine::SrvJob>();
    j->slot = pf.slot;
    j->base = e->sl[pf.slot].base;
    j->ids = pf.ids;
    j->dev = pf.dev;
    j->r3 = pf.r3;
    j->i0 = pf.i;
    j->n = pf.n;
    j->mtp = e->k > 0;
    if (e->sl[pf.slot].con) j->mask0 = e->mh(pf.slot);  // structured output: the first token under mask row 0
    bool busy = false;
    for (int i = 0; i < (int)e->sl.size(); i++)
        if (i != pf.slot && e->sl[i].active && e->sl[i].pending >= 0 && !e->sl[i].paused) busy = true;
    // the cost model is TP's per-layer time x cards (exchanges included as a margin); a stage running its layers alone
    // measured ~0.65x of it (2 cards, 32K: 9 batches of <= 4096 rows in 6.2 s vs the model's 8.7 s; FLASH_PPB_U_X)
    static const double ux = env_double("FLASH_PPB_U_X", 0.65);
    // and at least 4096 rows (the cap allowing): the model misses a per-batch cost that grows with the context (10K after
    // 32K cached, 3 cards: 4 x 4096 rows 1.67 s vs 7 x 2048 2.56 s; a 32K prompt 3.77 vs 3.66 s; FLASH_PPB_MB_MIN)
    static const int mbmin = env_int("FLASH_PPB_MB_MIN", 4096);
    int b = env_set("FLASH_PPB_MB") ? env_int("FLASH_PPB_MB", 4096) : pp_microbatch(e->W, e->ppb_bounds, pf.n - pf.i, nullptr, pf.i, ux, mbmin);
    if (busy) b = std::min(b, env_int("FLASH_PPB_MB_BUSY", 2048));
    const int cap = pp.srv_cap(j->base, pf.n);
    b = std::max(PFM, std::min(b, pp.pool_cap() ? cap : cap - PFM) / PFM * PFM);
    // cuts: the checkpoints, then between two of them as few batches as b allows, of equal rows (multiples of PFM; a
    // checkpoint inside the prompt no longer leaves a short batch behind it: on 2 cards every batch restages the
    // host-backed experts, so a batch costs about the same whatever its rows)
    std::vector<int> stops;
    while (!pf.cks.empty() && pf.cks.front() <= pf.i) pf.cks.erase(pf.cks.begin());
    // stages that restage host-backed experts every batch (2 cards: ~0.55 s per batch whatever its rows; > 10 GB cold): only the
    // system end (pinned prefixes) cuts the prompt; the other checkpoints (every FLASH_CKPT, the divergence point, the
    // prompt end - 1) move back to the nearest batch end (FLASH_PPB_CK_SNAP=0: every checkpoint cuts, as before)
    static const int snap_env = env_int("FLASH_PPB_CK_SNAP", -1);
    bool snap = snap_env > 0;
    if (snap_env < 0)
        for (Worker* w : e->W) snap |= w->cold_bytes() > 10e9;  // (2 cards: 14-16 GB cold per card; 3 cards 3-6 GB keep
                                                               // exact checkpoints: a retry resumes at n - 1)
    // [ckpt-tail] review M3: a message start (planned on such cards only with FLASH_CKPT_TAIL_SNAP=1, see qe_start_begin) cuts like
    // the system end: snapped back to a batch end it would miss the turn it is for and count as another kind
    for (int c : pf.cks)
        if (c < pf.n && (!snap || c == pf.hint || std::find(pf.marks.begin(), pf.marks.end(), c) != pf.marks.end())) stops.push_back(c);
    stops.push_back(pf.n);
    int at = pf.i;
    for (int st : stops) {
        const int r = st - at;
        if (r <= 0) continue;
        int nb = r <= b + PFM && r <= cap ? 1 : (r + b - 1) / b;
        const int m = std::min((r + nb - 1) / nb, cap);
        while (at < st) {
            const int x = std::min(m, st - at);
            at += x;
            j->cuts.push_back(at);
        }
    }
    if (snap) {  // the checkpoints at batch ends (the largest end at or before each, before the prompt end)
        std::vector<int> c2;
        for (int c : pf.cks) {
            if (c >= pf.n) continue;
            int best = -1;
            for (int x : j->cuts) if (x <= c && x < pf.n) best = x;
            if (best > pf.i && best >= e->ckpt_min) c2.push_back(best);
        }
        std::sort(c2.begin(), c2.end());
        c2.erase(std::unique(c2.begin(), c2.end()), c2.end());
        pf.cks = c2;
    }
    // checkpoint states: host blobs now (the stages fill their parts as they pass); a full archive: no checkpoint there
    std::vector<size_t> sizes(e->ng);
    {
        std::mutex mm;
        e->each([&](Worker* w) {
            std::vector<Worker::Piece> ps;
            w->state_sizes_of(pf.slot, false, ps);  // ([scale-s16] review M1)
            const size_t b2 = FE::bytes_of(ps);
            std::lock_guard<std::mutex> l(mm);
            for (int r = 0; r < e->ng; r++) if (e->W[r] == w) sizes[r] = b2;
        }, "ppb_sizes");
    }
    pf.ckst.clear();
    pf.ckpos.clear();
    if (e->budget && e->sl[pf.slot].conv) {  // ([ckpt-tail] review L1: the oldest message starts go before the new ones are allocated)
        int m = 0;
        for (int c : pf.cks) m += c < pf.n && ck_kind(e, pf, c) == 8;
        if (m) kve::drop_oldest_kind(*e->sl[pf.slot].conv, 8, e->ckpt_tail - m);  // (review2 Low 1: room for all m new ones)
    }
    if (e->budget)
        for (int c : pf.cks)
            if (c < pf.n)
                if (auto st = e->new_blob<State>(sizes, e->sl[pf.slot].conv)) {
                    pf.ckst.push_back(st);
                    pf.ckpos.push_back(c);
                }
    j->ck = pf.ckpos;
    std::vector<std::shared_ptr<State>> cks = pf.ckst;
    const int slot = pf.slot;
    std::vector<Worker*> W = e->W;
    j->ck_fn = [cks, slot, W](int k, int s, Worker* w) {
        std::vector<Worker::Piece> ps;
        w->state_pieces_of(slot, false, ps);
        State& st = *cks[k];
        size_t off = 0;
        const cudaStream_t str = w->stream();
        for (auto& q : ps) {
            CUDA_CHECK(cudaMemcpyAsync(st.p[s] + off, q.p, q.n, cudaMemcpyDefault, str));
            off += q.n;
        }
        CHECK(off == st.n[s], "flash pipeline checkpoint: %zu vs %zu bytes", off, st.n[s]);
        CUDA_CHECK(cudaStreamSynchronize(str));
    };
    const HostTables* ht = &e->ht;
    std::shared_ptr<std::vector<int>> ids = std::make_shared<std::vector<int>>(pf.ids);
    j->ngram = [ht, ids](int t0, int m, bf16* o) { ngram_rows(*ht, *ids, t0, m, o); };
    pf.job = j;
    pp.srv_submit(j.get());
    if (e->log)
        fprintf(stderr, "[qflash] PP: slot %d prompt rows [%d, %d) in the stage queues: %zu micro-batches of <= %d rows%s, %zu checkpoints\n",
                pf.slot, pf.i, pf.n, j->cuts.size(), b, busy ? " (others decode)" : "", pf.ckpos.size());
}
// the prompt's job is done: its tokens, first token, MTP draft (chain row saved per slot), checkpoints
static void ppb_finish(FE* e, FE::Pf& pf) {
    PpEngine::SrvJob& j = *pf.job;
    if (j.no_room.load()) {  // [pause-room] not all rows ran: no history, no checkpoints; qe_start_finish_slot fails the request
        pf.i = pf.n;
        pf.pp_no_room = true;
        pf.cks.clear();
        pf.ckst.clear();
        pf.ckpos.clear();
        pf.job.reset();
        return;
    }
    auto& hist = e->sl[pf.slot].hist;
    for (int t = pf.i; t < pf.n; t++) hist.push_back(pf.ids[t]);
    e->ppb_jobs++;
    e->ppb_tok += pf.n - pf.i;
    e->ppb_ms += j.t_done - j.t_submit;
    if (e->log)
        fprintf(stderr, "[qflash] PP: slot %d %d prompt tokens through the pipeline in %.0f ms\n", pf.slot, pf.n - pf.i, j.t_done - j.t_submit);
    pf.i = pf.n;
    pf.pp_nf = j.nf.load();
    pf.nxt = j.next;
    if (e->k > 0) pf.drafts = {j.draft};
    pf.multi_end = e->k > 0;  // (the MTP chain row was saved per slot: qe_start_finish_slot loads it)
    for (size_t k = 0; k < pf.ckpos.size(); k++) {
        const int pos = pf.ckpos[k];
        auto& st = pf.ckst[k];
        st->pos = pos;
        st->pend = false;
        st->prev_m = 0;
        st->kind = ck_kind(e, pf, pos);
        if (arch_check_on()) { st->sum = arch_sum(*st); st->sealed = true; e->arch_verify(*st, "async checkpoint", -1); }
        e->add_ck(e->sl[pf.slot].conv, st);
        if (st->kind == 1) e->pin_prefix(pf.slot, pos, st);
    }
    pf.cks.clear();
    pf.ckst.clear();
    pf.ckpos.clear();
    pf.job.reset();
}
// qe_prefill_more_slot / qe_prefill_multi in mode B: every prompt in flight goes into the queues (in admission order);
// 1 when pf is done. Waits: block (the caller needs the prompt: qe_start_finish), else up to 20 ms when nothing decoded
// since the last poll (the scheduler would spin otherwise)
static int ppb_more(FE* e, FE::Pf& pf, bool block) {
    for (auto& x : e->pfs)
        if (!x.job && x.i < x.n) ppb_submit(e, x);
    if (!pf.job) return pf.i >= pf.n ? 1 : 0;
    double wait = block ? 1e12 : (e->pp_idle_polls++ > 0 ? 20.0 : 0.0);
    if (!e->ppb->srv_wait(pf.job.get(), wait)) return 0;
    ppb_finish(e, pf);
    return 1;
}

int qe_set_steering_ex(void* p, int vec, float scale, int mode, int lo, int hi);

static void decode_calibrate(FE* e, const char* model_dir, const std::string& extra);
// the confidence draft-count settings in the decode calibration key: empty at the defaults (cached picks stay valid),
// " conf 0" when off, else the non-default kmin / kmax / tau
static std::string conf_key(const Worker* w) {
    if (!w->conf_on()) return " conf 0";
    if (w->conf_kmin() == 3 && w->conf_kmax() == 5 && std::fabs(w->conf_tau() - 0.60f) < 1e-6f) return "";
    char b[64];
    snprintf(b, sizeof b, " conf %d-%d-%.3f", w->conf_kmin(), w->conf_kmax(), w->conf_tau());
    return b;
}  // (below: it drives the engine through the C API)
// Peer access as far as the driver says, every ordered pair (no data check): the modes that build no card-wide comm, and
// FLASH_KV=ram on 4 cards before anything is loaded. QE_P2P=0 means none, as in comm_enable_p2p.
static bool driver_peer_all(const std::vector<int>& d) {
    if (!env_int("QE_P2P", 1)) return false;
    bool all = true;
    for (size_t a = 0; a < d.size() && all; a++)
        for (size_t b = 0; b < d.size(); b++) {
            int ok = 0;
            if (a != b && (cudaDeviceCanAccessPeer(&ok, d[a], d[b]) != cudaSuccess || !ok)) all = false;
        }
    (void)cudaGetLastError();
    return all;
}
// FLASH_PAR=auto picked tp on 4 cards and the load ran out of device memory (#9: GBs free, no large block; the free VRAM
// cannot tell beforehand, and a half-loaded engine cannot be torn down in place, review pp M1): the same command again in
// pp, a fresh process with the GPU memory and the pins gone. A box that starts in pp keeps starting. Exec ends the other
// threads; fds of the GPU guard and the driver are close-on-exec. On failure it returns and the caller stops as before.
// [q4-d3off-kvgrow] the D3 decision before the TP ranks' KV pools exist (Worker::set_d3_gate): every rank reports whether
// its band fits its pool; when one does not (or a hold failed at start), each rank frees its card's hold and sizes its
// pool again with that memory, instead of the fit check after the load turning D3 off with the hold's VRAM idle
struct D3PreGate {
    std::mutex m;
    std::condition_variable cv;
    int n = 0, arrived = 0;
    bool off = false, done = false;
    std::vector<int> devs, unfit;
    std::vector<void*>* holds = nullptr;
};
static bool d3_pregate(void* c, int dev, bool fit) {
    D3PreGate* g = (D3PreGate*)c;
    std::unique_lock<std::mutex> lk(g->m);
    if (!fit) { g->off = true; g->unfit.push_back(dev); }
    if (++g->arrived >= g->n) { g->done = true; g->cv.notify_all(); }
    else g->cv.wait(lk, [g] { return g->done; });
    if (!g->off) return false;
    for (size_t r = 0; r < g->devs.size(); r++)
        if (g->devs[r] == dev && (*g->holds)[r]) {
            CUDA_CHECK(cudaSetDevice(dev));
            CUDA_CHECK(cudaFree((*g->holds)[r]));
            (*g->holds)[r] = nullptr;
        }
    return true;
}
static void restart_self(const char* par, const char* tag, const char* msg);
static void restart_in_pp() {
    restart_self("pp", "1", "FLASH_PAR=auto: tp could not start on these cards, restarting in pp (FLASH_PAR=tp keeps the stop)");
}
// [det-2card] FLASH_PAR=pp_prefill: a layer-pipeline stage ran out of device memory next to the TP ranks
static void restart_stages_off() {
    restart_self("tp", "stages", "FLASH_PAR=pp_prefill: a prefill stage does not fit next to the TP ranks, restarting in plain tp");
}
// the process again (same command line and environment, FLASH_PAR=<par>, FLASH_PAR_FALLBACK=<tag>); returns only when the
// exec failed (logged)
static void restart_self(const char* par, const char* tag, const char* msg) {
    static std::atomic_flag once = ATOMIC_FLAG_INIT;
    if (once.test_and_set()) for (;;) pause();  // (another load thread is on it)
    fprintf(stderr, "[qflash] %s\n", msg);
    fflush(stderr);
    std::string cmd;
    if (FILE* f = fopen("/proc/self/cmdline", "r")) {
        char b[4096];
        for (size_t n; (n = fread(b, 1, sizeof b, f)) > 0;) cmd.append(b, n);
        fclose(f);
    }
    std::vector<std::string> as = flash_pp::split_cmdline(cmd), es;
    for (char** v = environ; v && *v; v++) es.push_back(*v);
    es = flash_pp::restart_env(es, par, tag);
    std::vector<char*> av, ev;
    for (std::string& x : as) av.push_back(x.data());
    av.push_back(nullptr);
    for (std::string& x : es) ev.push_back(x.data());
    ev.push_back(nullptr);
    qe_log::drain();  // (the buffered lines before the new image replaces this one)
    if (av.size() > 1) execve("/proc/self/exe", av.data(), ev.data());
    const int err = errno;
    qe_log::resume();  // (still this image: the buffered streams again, re-review 3 N7)
    fprintf(stderr, "[qflash] the restart in %s failed: %s\n", par, strerror(err));
}
// [small-fix] a load-time out of memory in small mode (qe_create's load thread caught it): the half-loaded worker frees
// what it holds (VRAM, VMM chunks, streams, pinned host buffers: release_failed_load(true)), and the fit goes one step
// lower: the context by 1/8 (at least 8,192 tokens, down to 8,192), from the second retry fewer slots (one card: 1; two
// cards: half, [q4-two-small-r1fix]; not when FLASH_MAX_SEQS is set); KV in host RAM: the pool to the slots' contexts. At
// most 8 retries; with no lower step left: the clean exit 3 of a refused start. The caller loads new workers.
// [q4-two-small-r1fix] (review H1) two cards: every rank releases its worker (small_release, the one that loaded too) and
// one of them takes the step (small_step) while the others wait (qe_create's SmallTpGate), so both reload at one e->ctx
static size_t small_release(FE* e, int r) {
    (void)cudaGetLastError();
    const size_t freed = e->W[r] ? e->W[r]->release_failed_load(true) : 0;
    (void)qe_ws_release_dev(e->devs[r]);  // ((review L5) the card's workspace reservations too: the next load reserves anew)
    e->W[r] = nullptr;  // (the object stays: no destructor; nothing points at it, its card entries are gone)
    return freed;
}
static void small_step(FE* e, bool drop_on, size_t freed) {
    const long long c0 = e->ctx;
    const int s0 = std::clamp(max_seqs_env(), 1, kMaxSlots);
    const bool slots_fixed = env_set("FLASH_MAX_SEQS");
    // [q4-two-small-r2] the bytes the load was short when its expert budget stopped it (g_small_short): the context goes lower by
    // at least that much at once, and the slots stay (the step is sized from the measured shortfall); else one step of 1/8 and
    // from the second retry fewer slots, as before
    // ([q4-two-small-r2fix] review L3 / L7: flash_pp::small_retry_step, the shortfall + 256 MB of room for resident groups and the
    // staging ring, at the fit's own need per card: KV in host RAM its pool's keys follow the context)
    const long long short_b = g_small_short().exchange(0);
    g_small_abort().store(false);  // ((review L1) both ranks are at the gate: the next attempt starts clean)
    Worker::dt_meets_reset();      // ([q4-two-small-r3fix] review L3: and so do the disk tier's meetings, a timed-out one too)
    const bool kvr = kv_ram_mode() && e->small_pool > 0;
    const int lazy1 = flash::slot_lazy_flag().load() ? 1 : s0;
    auto need = [&](long long c) {
        return flash_pp::small_need(lazy1, c, kvr ? flash_pp::small_kv_pool(s0, c, e->small_pool) : 0, e->ng);
    };
    const flash_pp::SmallRetry st = flash_pp::small_retry_step(c0, s0, e->small_retry, (double)short_b, slots_fixed, e->ng, need);
    const long long c1 = st.ctx;
    const int s1 = st.slots;
    const char* who = e->ng == 2 ? "on two cards" : "";
    if (st.stop) {
        // ([disk-tier-r5bfix] review M2: set prefill batch sizes are not lowered by the retry: named. FLASH_DISK_PFB is not among them:
        // its big batch is backed after the expert budget, capped to what fits)
        const bool pfb_set = env_set("FLASH_PFB") || env_set("FLASH_PFB_BIG");
        fprintf(stderr, "[qflash] small-VRAM mode: out of device memory at load%s%s with context %lld and %d sequence slot%s, %s: the "
                "start is refused (lower --max-ctx or FLASH_MAX_SEQS%s, or free memory on the cards)\n", *who ? " " : "", who, c0, s0,
                s0 > 1 ? "s" : "", e->small_retry >= 8 ? "8 retries done" : "no lower step left",
                pfb_set ? ", or the set FLASH_PFB / FLASH_PFB_BIG (the prefill batch buffers)" : "");
        fflush(stderr);
        qe_load_oom_exit("out of device memory at load");
    }
    // [q4-two-small-r2fix] (review L5) the decisions made from the free memory at start, again from what the cards have now (both
    // ranks gave their worker back): the drafter (DFlash2 only while the smaller free memory keeps its line; FLASH_DFLASH set: as
    // set; never switched on here, the host plan charged it only when on) and a split by room (no --split, FLASH_SMALL_SPLIT on)
    {
        std::vector<double> frs;
        int cur = 0;
        if (cudaGetDevice(&cur) == cudaSuccess) {
            for (int d : e->devs) {
                size_t f = 0, t = 0;
                if (cudaSetDevice(d) != cudaSuccess || cudaMemGetInfo(&f, &t) != cudaSuccess) { frs.clear(); break; }
                frs.push_back((double)f);
            }
            (void)cudaSetDevice(cur);
        }
        (void)cudaGetLastError();
        if ((int)frs.size() == e->ng && (int)e->small_tots.size() == e->ng) {
            const double fmin = *std::min_element(frs.begin(), frs.end());
            const double tot = e->small_tots[flash_pp::smaller_card(e->small_tots)];
            if (g_small_dfl() && !env_set("FLASH_DFLASH") && !flash_pp::small_dfl(e->ng, tot, fmin)) {
                g_small_dfl() = false;
                fprintf(stderr, "[qflash] small-VRAM mode: %.1f GiB free on the smaller card now (below the %.1f GiB line): MTP drafts instead "
                        "of DFlash2 from this retry on\n", fmin / 1073741824.0, flash_pp::small_dfl_line(e->ng) / 1073741824.0);
            }
            if (e->small_auto_split) {
                const double fixed = flash_pp::small_need(s1, std::min<long long>(c1, 32768), 0, e->ng);
                std::vector<double> w = flash_pp::small_split(e->small_tots, frs, fixed);
                if (w.empty()) w = default_group_weights(e->ng);
                const std::vector<Plan> np = make_plan(e->ng, w);
                bool same = np.size() == e->plans.size();
                for (size_t r = 0; same && r < np.size(); r++) same = np[r].gcard == e->plans[r].gcard;
                if (!same) {
                    e->plans = np;
                    fprintf(stderr, "[qflash] small-VRAM mode: expert groups %.0f %% on GPU%d / %.0f %% on GPU%d from this retry on (room after "
                            "the %.1f GB part without experts: %.1f / %.1f GB)\n", w[0] / (w[0] + w[1]) * 100, e->devs[0],
                            w[1] / (w[0] + w[1]) * 100, e->devs[1], fixed / 1e9, std::max(0.0, frs[0] - fixed) / 1e9,
                            std::max(0.0, frs[1] - fixed) / 1e9);
                }
            }
        }
    }
    e->small_retry++;
    e->ctx = (int)c1;
    g_slots_pick() = s1;
    if (kv_ram_mode() && e->small_pool > 0) {  // (KV in host RAM: the pool's VRAM keys follow the slots' contexts)
        e->small_pool = std::min(e->small_pool, flash_pp::small_kv_pool(s1, c1, e->small_pool));
        set_kv_ram_plan(e->small_pool);
    }
    g_load_drop.begin(e->ng, drop_on, {"ple_embedding"});  // (the layer files are read again)
    fprintf(stderr, "[qflash] small-VRAM mode: out of device memory at load%s%s (%.2f GB of VRAM given back%s); loading again in this "
            "process with the fit %s (retry %d of at most 8): context %lld -> %lld, %d -> %d sequence slot%s%s\n",
            *who ? " " : "", who, freed / 1e9, e->ng == 2 ? " by both ranks" : "",
            short_b > 0 ? ("lower by the " + std::to_string((long long)(short_b / 1048576)) + " MB per card the load was short + " +
                           std::to_string((long long)(flash_pp::kSmallRetryRoomB / 1048576)) + " MB of room").c_str() : "one step lower",
            e->small_retry, c0, c1, s0, s1, s1 > 1 ? "s" : "",
            kv_ram_mode() && e->small_pool > 0 ? (", KV pool in host RAM " + std::to_string(e->small_pool) + " tokens").c_str() : "");
    fflush(stderr);
}
static void small_load_retry(FE* e, int r, bool drop_on) { small_step(e, drop_on, small_release(e, r)); }
// The free VRAM of the smallest card, after waiting for a previous server still exiting (it holds VRAM: up to 10 s while the
// free memory rises and `need` is short, L8; a holder alive on our cards, >= 1 GB, keeps it waiting, review N-L2).
static double wait_free_vram(const std::vector<int>& devs, double need, int* dmin) {
    double fmin = 1e30;
    *dmin = devs[0];
    int cur = 0;
    CUDA_CHECK(cudaGetDevice(&cur));
    for (int d : devs) {
        size_t f = 0, t = 0;
        CUDA_CHECK(cudaSetDevice(d));
        CUDA_CHECK(cudaMemGetInfo(&f, &t));
        if ((double)f < fmin) { fmin = (double)f; *dmin = d; }
    }
    CUDA_CHECK(cudaSetDevice(cur));
    int flat = 0;
    for (int t = 0; t < 10 && need > fmin; t++) {
        std::this_thread::sleep_for(std::chrono::seconds(1));
        double f2 = 1e30;
        for (int d : devs) {
            size_t f = 0, tt = 0;
            CUDA_CHECK(cudaSetDevice(d));
            CUDA_CHECK(cudaMemGetInfo(&f, &tt));
            f2 = std::min(f2, (double)f);
        }
        CUDA_CHECK(cudaSetDevice(cur));
        const bool rising = f2 > fmin + 256e6;
        fmin = f2;
        flat = rising || qe_gpu_others::big_holder(devs.data(), (int)devs.size()) ? 0 : flat + 1;
        if (flat >= 3) break;  // (three flat seconds with no such holder: nothing is exiting)
    }
    return fmin;
}
// the buffered engine log lines, written now (the server calls it before os._exit, which skips atexit; qe_log.h)
void qe_log_drain() { qe_log::drain(); }
// [qfn-stress2-lazy] the vision encoder's launches between engine jobs (1: take the driver gate, waits for the running
// job; 0: give it back; drv_gate.h qe_drv::hold): its lazy module loads never meet a step's spinning collectives
// [q35-vision] room for the vision encoder on CUDA device dev (an ordinal of this process): when less than `bytes` is
// free there, the coldest resident expert groups of that card's worker(s) move to host memory until it is (bounded by
// what is movable); they come back by themselves once the encoder has given its memory back (vram_tick's regrow). Call
// with the driver gate held (qe_drv_gate(1)): no engine job runs meanwhile. Returns the bytes free afterwards.
long long qe_vram_lend(void* p, int dev, long long bytes) {
    FE* e = (FE*)p;
    int cur = 0;
    CUDA_CHECK(cudaGetDevice(&cur));
    CUDA_CHECK(cudaSetDevice(dev));
    size_t fr = 0, tot = 0;
    CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
    const size_t low = (size_t)env_int("FLASH_VRAM_LOW_MB", 128) << 20;  // (the engine's own low mark stays free too)
    // [q4int2-review M1] one move is capped (FLASH_VRAM_STEP_MB): passes until the room is there or a pass moves nothing.
    // [q4int2-review M2] mode B (FLASH_PAR=pp): the stage threads move groups on their own: no lend (the caller sees the
    // free bytes and degrades)
    for (int pass = 0; !e->ppb && bytes > 0 && fr < (size_t)bytes + low && pass < 256; pass++) {
        size_t want = (size_t)bytes + low - fr, moved = 0;
        for (Worker* w : e->W)
            if (w && w->device() == dev && want > 0) {
                const size_t m = w->vram_lend(want, "vision encoder");
                moved += m;
                want = m >= want ? 0 : want - m;
            }
        CUDA_CHECK(cudaSetDevice(dev));
        CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
        if (!moved) break;
    }
    CUDA_CHECK(cudaSetDevice(cur));
    return (long long)fr;
}
int qe_drv_gate(int on) {
    qe_drv::hold(on != 0);
    return 1;
}
static int brows_max(int n);  // [scale-m64] (defined with qe_step_batch)
