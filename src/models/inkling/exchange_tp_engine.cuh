// Inkling engine: TP outer engine (ranks, recovery, run helpers). Lines 9702-10023 of src/inkling/ink.cu before the split.
// Holds: tp_of, tp_views, csv_ints, impl_init, TpOwner, Engine::tp_init, tp_recover, tp_run, tp_all_i, tp_pol_copy, tp_all_v.
// A piece of engine.cu, included there inside namespace ink after step_rows.inc; not a standalone header.
// [ink-tp-dec1] TP: the outer engine (owns the ranks) runs every call on all ranks, one worker thread per rank; the
// workers call the same Engine methods on non-owning views of their rank
static TpCtx* tp_of(Engine::Impl* p);
static std::vector<Engine*>& tp_views(TpCtx* t);
Engine::Engine(Impl* p) : p_(p), own_(false) {}
static std::vector<int> csv_ints(const char* s) {
    std::vector<int> v;
    for (const char* c = s; c && *c;) {
        v.push_back(atoi(c));
        c = strchr(c, ',');
        if (c) c++;
    }
    return v;
}
static void impl_init(Engine::Impl* p_, const Opts& o, int dev);
Engine::Engine(const Opts& o) : p_(nullptr) {
    std::vector<int> devs = o.devices;
    if (devs.empty() && getenv("QE_DEVICES")) devs = csv_ints(getenv("QE_DEVICES"));
    if (devs.size() > 1) {
        tp_init(o, devs);
        return;
    }
    // N = 1: the planner's shard is the whole model, i.e. the one-card engine itself (no ranks, no collectives)
    if (!devs.empty()) fprintf(stderr, "[ink] TP 1 rank on device %d: the one-card engine\n%s", devs[0], tp_plan_str(tp_plan(1)).c_str());
    p_ = new Impl;
    impl_init(p_, o, devs.empty() ? 0 : devs[0]);
}
static void impl_init(Engine::Impl* p_, const Opts& o, int dev) {
    p_->o = o;
    p_->dev = dev;
    CU(cudaSetDevice(dev));
    // [ink-tp-pf] else batched TP prefill (decode rows only as the fallback); review tp2 M2: the CUDA-core prefill
    // attention (INK_PFATT=0) and its precision check (INK_PATTN_CMP) are one-card forms: decode rows in TP
    if (p_->tps && (!p_->tpc->pf_ok || !p_->pfat || p_->pcmp)) p_->pfx = false;
    // [ink-tp-pf2] TP prefill as two half-chunks on two streams (INK_TPPF2=0: one stream)
    p_->pf2 = p_->tps && p_->pfx && !(getenv("INK_TPPF2") && atoi(getenv("INK_TPPF2")) == 0);
    if (const char* e = getenv("INK_TPPFK")) p_->pfk = std::max(2, std::min((int)Engine::Impl::PFK_MAX, atoi(e)));
    CU(cudaStreamCreateWithFlags(&p_->st, cudaStreamNonBlocking));
    if (p_->tpcc_chk) {   // review7 M1: check buffers before any capture
        CU(cudaMalloc(&p_->tpcc_buf, (size_t)2 * MROW * H * 4));
        CU(cudaMallocManaged(&p_->tpcc_bad, 3 * 8));
        p_->tpcc_bad[0] = p_->tpcc_bad[1] = p_->tpcc_bad[2] = 0;
    }
    CU(cudaEventCreateWithFlags(&p_->ev_stage, cudaEventDisableTiming));
    CB(cublasCreate(&p_->blas));
    CB(cublasSetStream(p_->blas, p_->st));
    CB(cublasSetMathMode(p_->blas, CUBLAS_DEFAULT_MATH));
    if (!p_->tps || o.drafter || p_->pfx) {   // fixed workspace: cuBLAS calls inside the step graph must not allocate ([ink-tp-dec1] TP ranks: the drafter only)
        void* ws = dmalloc(32 << 20, &p_->dev_bytes);
        CB(cublasSetWorkspace(p_->blas, ws, 32 << 20));
    }
    p_->keep16 = getenv("INK_BF16KEEP") != nullptr;
    p_->dr_on = o.drafter;
    if (Engine::Impl::drafter_qe(Engine::Impl::drafter_file(o.model_dir))) {   // [ink-dr-drop] the trained drafter's policy (env overrides below)
        p_->tau = Engine::Impl::TAU_QE;
        memcpy(p_->dcal_c, Engine::Impl::DCAL_QE, sizeof p_->dcal_c);
    }
    if (const char* e = getenv("INK_TAU")) p_->tau = (float)atof(e);
    if (const char* e = getenv("INK_KMIN")) p_->kmin = atoi(e);
    if (const char* e = getenv("INK_TAU1")) p_->tau1 = (float)atof(e);
    if (const char* e = getenv("INK_DCAL")) {   // [ink-dr-drop] 20 values
        const char* c = e;
        for (int i = 0; i < 20 && c && *c; i++) {
            p_->dcal_c[i] = (float)atof(c);
            c = strchr(c, ',');
            if (c) c++;
        }
    }
    if (const char* e = getenv("INK_LK")) p_->lk_min = atoi(e);
    CU(cudaHostAlloc((void**)&p_->hres, 2 * MROW * 4, 0));
    CU(cudaHostAlloc((void**)&p_->hdr, 1024, 0));
    CU(cudaHostAlloc((void**)&p_->hdp, 1024, 0));
    if (const char* e = getenv("INK_KPS")) p_->kps = atoi(e);
    if (const char* e = getenv("INK_AB")) p_->ab = atoi(e);   // development: run a variant everywhere
    p_->S = std::max(1, o.slots);
    if (o.steer_n > 0) {   // [ink-steer] the vectors + every slot's selection (off), before the load's memory fit
        ICHECK(o.steer_w.size() == (size_t)o.steer_n * 2 * NAPP * H, "steering: %zu floats for %d vectors", o.steer_w.size(), o.steer_n);
        p_->d_stw = (float*)dmalloc(o.steer_w.size() * 4, &p_->dev_bytes);
        CU(cudaMemcpy(p_->d_stw, o.steer_w.data(), o.steer_w.size() * 4, cudaMemcpyHostToDevice));
        p_->d_stsel = (int*)dmalloc((size_t)p_->S * 8 * 4, &p_->dev_bytes);
        std::vector<int> off((size_t)p_->S * 8, 0);
        for (int k = 0; k < p_->S; k++) off[(size_t)k * 8] = -1;
        CU(cudaMemcpy(p_->d_stsel, off.data(), off.size() * 4, cudaMemcpyHostToDevice));
        p_->st_on.assign(p_->S, 0);
    }
    p_->load();
    p_->alloc_state();
    for (int a = 0; a < NAPP; a++) p_->A[a] = p_->view(a, 0);
    p_->reset();
    CU(cudaStreamSynchronize(p_->st));
    if (!p_->tps) p_->pf_warm();   // [ink-pf-warm] (TP ranks: the first prefill warms; pf_warm has no collectives)
}
struct TpOwner {   // what the outer TP engine owns besides the ranks
    std::vector<Engine*> views;
};
static std::map<TpCtx*, TpOwner> g_tp_owner;
static std::mutex g_tp_mu;
static TpCtx* tp_of(Engine::Impl* p) { return p ? p->tpc : nullptr; }
static std::vector<Engine*>& tp_views(TpCtx* t) {
    std::lock_guard<std::mutex> l(g_tp_mu);
    return g_tp_owner[t].views;
}
void Engine::tp_init(const Opts& o, const std::vector<int>& devs) {
    const int n = (int)devs.size();
    ICHECK(n >= 1 && n <= TP_MAX, "TP: %d ranks (1..%d)", n, TP_MAX);
    TpCtx* t = new TpCtx;
    t->N = n;
    t->devs = devs;
    std::vector<double> w = o.tp_w;
    if (w.empty() && getenv("QE_TP_W"))
        for (const char* c = getenv("QE_TP_W"); c && *c;) {
            w.push_back(atof(c));
            c = strchr(c, ',');
            if (c) c++;
        }
    ICHECK(w.empty() || (int)w.size() == n, "QE_TP_W: %zu weights for %d ranks", w.size(), n);
    for (double x : w) ICHECK(std::isfinite(x) && x > 0, "QE_TP_W: weight %g (every card needs a finite weight > 0)", x);   // review tp L1
    t->plan = tp_plan(n, w);
    for (int d : devs) t->per_dev[d]++;
    const bool same = t->per_dev.size() == 1, distinct = (int)t->per_dev.size() == n;
    ICHECK(same || distinct, "TP: ranks must be all on one device (virtual) or on distinct devices");
    if (distinct && n > 1) {
        for (int a : devs)
            for (int b : devs) {
                if (a == b) continue;
                int ok = 0;
                CU(cudaDeviceCanAccessPeer(&ok, a, b));
                ICHECK(ok, "TP: no peer access %d -> %d (the host-memory transport is not built yet)", a, b);
            }
        t->push = true;
    } else
        t->push = n == 1;
    fprintf(stderr, "[ink] TP %d ranks on devices", n);
    for (int d : devs) fprintf(stderr, " %d", d);
    fprintf(stderr, " (%s)\n%s", n == 1 ? "one rank" : t->push ? "P2P push collectives" : "virtual: one device, direct collectives",
            tp_plan_str(t->plan).c_str());
    t->file.open(o.model_dir + "/model-00001-of-00001.safetensors");
    for (int k = 0; k < n; k++) {
        Impl* r = new Impl;
        r->tpc = t;
        r->sh = t->plan[k];
        r->sh.dev = devs[k];
        r->tps = !r->sh.full();
        t->R.push_back(r);
        // [ink-tp-pf] the grouped expert GEMM tiles: 2 x columns % 128 (gate / up rows), columns % 64 (down K)
        const int ni = r->sh.nu() * TP_UNIT;
        if (ni && ((2 * ni) % pf::XBM || ni % pf::XKS)) t->pf_ok = false;
    }
    if (!t->pf_ok) fprintf(stderr, "[ink] WARNING: TP %d: an expert share does not fit the prefill GEMM tiles: prefill runs as decode rows (slow)\n", n);
    t->bar.n = n;
    t->pool.bar = &t->bar;
    CU(cudaHostAlloc((void**)&t->abort_h, 64, cudaHostAllocMapped | cudaHostAllocPortable));   // review tp M2
    *(volatile unsigned*)t->abort_h = 0;
    t->abort_d = t->abort_h;   // UVA: the host pointer is valid on every device
    t->pool.abort_word = t->abort_h;
    t->pool.start(n, [t](int k) {
        CU(cudaSetDevice(t->devs[k]));
        if (t->push && t->N > 1)
            for (int g = 0; g < t->N; g++)
                if (g != k) {
                    const cudaError_t e = cudaDeviceEnablePeerAccess(t->devs[g], 0);
                    if (e == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
                    else CU(e);
                }
    });
    t->pool.run([&](int k) { impl_init(t->R[k], o, devs[k]); });
    auto& v = tp_views(t);
    for (int k = 0; k < n; k++) v.push_back(new Engine(t->R[k]));
    p_ = t->R[0];
}
// review tp M2: a failed call (one rank threw; the abort word made the peers' device waits leave): every rank drains
// its stream, the collective words and step counters are cleared on every rank (the wrap-clear state), the abort word
// is reset, then the error goes to the caller. A sticky CUDA error stays an error (the drain throws).
static void tp_recover(TpCtx* t) {
    t->pool.run([&](int k) {
        Engine::Impl& q = *t->R[k];
        try {
            CU(cudaStreamSynchronize(q.st));
            for (int j = 1; j < q.pfk; j++)   // review tp2 H1: the prefill sub-chunk streams too
                if (q.st2[j]) CU(cudaStreamSynchronize(q.st2[j]));
            for (int j = 1; j < q.pfk; j++)
                if (q.cps2[j]) CU(cudaStreamSynchronize(q.cps2[j]));
            if (q.cps) CU(cudaStreamSynchronize(q.cps));
        } catch (const std::exception& e) {
            fprintf(stderr, "[ink] TP rank %d drain: %s\n", k, e.what());
        }
        // review tp2 H1 / L2: the collective slot parities and the stress-gate counters equal on every rank again
        for (int j = 0; j < Engine::Impl::PS_MAX; j++) q.tpsl_[j] = q.agsl_[j] = 0;
        q.rs_last = q.ag_last = 0;
        q.pf_sub = q.pf_r0 = 0;
        q.tchk_calls = 0;
        if (q.tchk) cudaMemset(q.tchk, 0, 1024);
        q.pf_half = -1;
        q.sp = false;
        q.spm = 0xff;
    });
    t->pool.run([&](int k) { t->R[k]->tp_reset_words(); });
    *(volatile unsigned*)t->abort_h = 0;
}
template <class F>
static void tp_run(TpCtx* t, F f) {
    try {
        t->pool.run(f);
    } catch (...) {
        if (*(volatile unsigned*)t->abort_h) tp_recover(t);
        throw;
    }
}
// run f(view of rank k) on every rank's worker; returns rank 0's value, checks that every rank agrees
template <class F>
static int tp_all_i(TpCtx* t, F f, const char* what) {
    std::vector<int> r(t->N);
    auto& v = tp_views(t);
    tp_run(t, [&](int k) { r[k] = f(*v[k], k); });
    for (int k = 1; k < t->N; k++) ICHECK(r[k] == r[0], "TP: rank %d %s %d != rank 0's %d", k, what, r[k], r[0]);
    return r[0];
}
// [ink-n4-hosthop] the spec policy's host state of rank 0 on every rank, between two pool runs (no rank is running):
// replaces tp_pol_sync's two barriers inside the call
static void tp_pol_copy(TpCtx* t) {
    if (t->R[0]->bs_dbg && t->N > 1 && t->R[0]->bs_steps) {
        auto us = [](auto a, auto b) { return 1e6 * std::chrono::duration<double>(b - a).count(); };
        fprintf(stderr, "[bsdbg] rank 1 - rank 0: entry %+.0f us, verify start %+.0f us\n", us(t->R[0]->bs_te, t->R[1]->bs_te),
                us(t->R[0]->bs_tv, t->R[1]->bs_tv));
    }
    if (!t->R[0]->tp_hh()) return;
    for (int k = 1; k < t->N; k++) t->R[k]->tp_pol_from(*t->R[0]);
}
template <class F>
static void tp_all_v(TpCtx* t, F f) {
    auto& v = tp_views(t);
    tp_run(t, [&](int k) { f(*v[k], k); });
}
#define TP_OUTER (own_ && p_ && p_->tpc)
#define TP_NOT(what) ICHECK(!p_->tpc, "TP: %s is not in the TP build yet", what)
Engine::~Engine() {
    if (getenv("INK_RGSTAT") && (p_->rg_n[0] + p_->rg_n[1] + p_->rg_n[2]))
        fprintf(stderr, "[ink] row steps: eager %lld captured %lld replayed %lld (graphs %zu); segments updated %lld instantiated %lld failed %lld; record %.1f ms, instantiate %.1f ms\n", p_->rg_n[0], p_->rg_n[1], p_->rg_n[2], p_->vgraph.size(),
                p_->seg_n[0], p_->seg_n[1], p_->seg_n[2], p_->rg_ms[0], p_->rg_ms[1]);
    if (p_->hh_chk && p_->hh_n) fprintf(stderr, "[ink] INK_HHCHK rank %d: %llu drafter blocks compared, %llu differ\n", p_->sh.rank, p_->hh_n, p_->hh_bad);
    if (p_->tpcc_bad) {
        CU(cudaDeviceSynchronize());
        fprintf(stderr, "[ink] tpcc check: %llu fused collectives compared, %llu mismatching values\n", p_->tpcc_bad[2], p_->tpcc_bad[0] + p_->tpcc_bad[1]);
    }
    if (p_->ustat)
        for (int f = 0; f < 2; f++) {
            fprintf(stderr, "[ink] verify expert union per application (%s):", f ? "MXFP8" : "NVFP4");
            for (int k = 1; k <= MROW; k++)
                if (p_->us_n[f][k] > 0) fprintf(stderr, " k%d %.2f (pairs %.2f, n %.0f)", k, p_->us_u[f][k] / p_->us_n[f][k], p_->us_p[f][k] / p_->us_n[f][k], p_->us_n[f][k]);
            fprintf(stderr, "\n");
        }
    if (!own_) return;   // a rank view
    if (TP_OUTER) {      // ranks: device memory goes with the process (the Impl has no destructor of its own)
        TpCtx* t = p_->tpc;
        tp_all_v(t, [](Engine& e, int) {
            e.sync();
            if (e.p_->rthr.joinable()) e.p_->rthr.join();
            e.p_->vpend_drain();   // [ink-vp-vasync] review L6: no helper thread past the engine
        });
        for (auto* e : tp_views(t)) delete e;
        delete t;
        return;
    }
    if (p_->rthr.joinable()) p_->rthr.join();   // [ink-srv-review-fix] M3 (a joinable std::thread in delete p_ is std::terminate)
    p_->vpend_drain();   // [ink-vp-vasync] review L6
    for (auto& kv : p_->vgraph) cudaGraphExecDestroy(kv.second);
    p_->vgraph.clear();
    p_->pf_free();
    if (p_->scr_chk)
        fprintf(stderr, "[scr-chk] %llu vocab rows checked: %llu exact logits above the upper end, %llu thresholds above the exact max, min margin hi - exact %.4g\n",
                p_->scr_rows, p_->scr_bad, p_->scr_thr_bad, p_->scr_minmargin);
    if (p_->BCHK) {
        unsigned h[67];
        CU(cudaMemcpy(h, p_->BCHK, sizeof h, cudaMemcpyDeviceToHost));
        unsigned long long n = 0, c = 0;
        for (int b = 0; b < 64; b++) n += h[2 + b];
        int med = -1;
        for (int b = 63; b >= 0 && med < 0; b--) {   // bins from the smallest errors up
            c += h[2 + b];
            if (c * 2 >= n) med = b;
        }
        float mx, mr;
        memcpy(&mx, h, 4);
        memcpy(&mr, h + 1, 4);
        fprintf(stderr, "[bres-chk] %llu norms (direct-sum fallbacks %u): max rel. error %.3g, median bin 2^-%d, min cancellation ratio %.3g; bins (2^-b: count)", n, h[66], mx, med, mr);
        for (int b = 0; b < 64; b++)
            if (h[2 + b]) fprintf(stderr, " %d:%u", b, h[2 + b]);
        fprintf(stderr, "\n");
    }
#ifdef BRES_PROF
    {
        unsigned long long acc[8][8], n[8][8];
        CU(cudaMemcpyFromSymbol(acc, bp_acc, sizeof acc));
        CU(cudaMemcpyFromSymbol(n, bp_n, sizeof n));
        const char* nm[8] = {"plain", "msgs", "router", "?", "zg", "?", "?", "?"};
        for (int k = 0; k < 8; k++)
            if (n[k][0]) {
                fprintf(stderr, "[bres] %-6s launches-blocks %llu: cycles at loads+dots %.0f, residual reduce %.0f, norm %.0f, z/router %.0f, end %.0f, last-block topk %.0f (n %llu)\n", nm[k], n[k][0],
                        (double)acc[k][5] / n[k][0], (double)acc[k][1] / n[k][0], (double)acc[k][2] / n[k][0], (double)acc[k][3] / n[k][0], (double)acc[k][0] / n[k][0],
                        n[k][4] ? (double)acc[k][4] / n[k][4] : 0., n[k][4]);
                fprintf(stderr, "[bres]        scalar done %.0f, after barrier %.0f\n", (double)acc[k][6] / n[k][0], (double)acc[k][7] / n[k][0]);
            }
    }
#endif
    if (p_->cmp_on && p_->cmptb3_n) fprintf(stderr, "[ink] k_attn_tb3 vs k_attn_tb: %lld / %lld outputs differ (bitwise)\n", p_->cmptb3_bad, p_->cmptb3_n);
    if (p_->cmp_on && p_->cmp3_n) fprintf(stderr, "[ink] k_attn_tc3 vs k_attn_tc<FP16-P>: %lld / %lld outputs differ (bitwise)\n", p_->cmp3_bad, p_->cmp3_n);
    if (p_->cmp_on)
        for (int v = 0; v < 4; v++) {
            if (p_->cmp_g[v].empty()) continue;
            auto a = p_->cmp_g[v], b = p_->cmp_gm[v];
            std::sort(a.begin(), a.end());
            std::sort(b.begin(), b.end());
            fprintf(stderr, "[ink] %s layers vs CUDA-core, %s (%zu calls): rel. L2 median %.3e p99 %.3e max %.3e | max|d|/max|ref| median %.3e max %.3e\n",
                    v < 2 ? "global" : "local", v % 2 == 0 ? "TC FP16-P (k_attn_tc, short form)" : "k_attn_tb (shared-row form)", a.size(), a[a.size() / 2], a[a.size() * 99 / 100], a.back(),
                    b[b.size() / 2], b.back());
        }
    p_->pf_report();
    if (p_->cmp_on && p_->cmp_ref > 0)
        fprintf(stderr, "[ink] attention vs CUDA-core (fp32 Q, P), relative L2 error: TC BF16-P %.3e, TC FP16-P %.3e, TC hi/lo %.3e\n",
                sqrt(p_->cmp_err[0] / p_->cmp_ref), sqrt(p_->cmp_err[1] / p_->cmp_ref), sqrt(p_->cmp_err[2] / p_->cmp_ref));
    delete p_;
}
