// Engine construction, reset, captured steps and the decode loop. Piece of engine.cu.
// Puts every kernel of this library on the card now (about 40 MB, 0.1 s). Else the driver loads each one at its first use and waits for the card then: behind a card that hangs the host would stand in
// that call, where nobody watches (await() and the decode loop do), until the server's hang monitor ends the process. Only our own: CUDA_MODULE_LOADING=EAGER would load all of PyTorch's, too
static void preload_kernels() {
    cudaKernel_t k;
    CUlibrary lib;
    unsigned n = 0;
    int bad = cudaGetKernel(&k, k_pf_packet);                // any one of them
    auto ok = [&](CUresult x) { if (!bad) bad = x; return !bad; };
    if (!bad && ok(cuKernelGetLibrary(&lib, k)) && ok(cuLibraryGetKernelCount(&n, lib))) {
        std::vector<CUkernel> v(n);
        if (ok(cuLibraryEnumerateKernels(v.data(), n, lib))) for (CUkernel q : v) { CUfunction f; if (!ok(cuKernelGetFunction(&f, q))) break; }
    }
    if (!bad) return;                                      // only a help: without it the driver loads each one at its first use, as before
    cudaGetLastError();
    fprintf(stderr, "mistral5: WARNING not all GPU programs could be loaded at the start (driver error %d; 2: no GPU memory left, QE_RESERVE_GB keeps more free): they load at their first use\n", bad);
}
Engine::Impl::Impl(const Config& x) : Impl(x, nullptr) {
    int n = 0;
    CU(cudaGetDeviceCount(&n));
    int dev[NG];
    for (int r = 0; r < NG; r++) { dev[r] = dev_of(r); MCHECK(dev[r] < n, "%d cards needed, %d visible", NG, n); }
    MCHECK(cfg.mtp >= 0 && cfg.mtp < MTPR, "0..%d drafts", MTPR - 1);
    cfg.rows = rows_alloc(cfg);
    MCHECK(cfg.seqs >= 1 && cfg.rows <= MAXR, "1..%d sequences and rows", MAXR);
    // the cards count their rows for each other: one that holds none at topk + 1 positions sends no counts, and the others wait for them (SelectG). The first 32 positions are the first card's, and so on
    MCHECK(!cfg.kv_split || !cfg.fp8_act || cfg.topk >= 32 * (NG - 1), "--topk %d: at least %d with the split K/V cache on %d cards", cfg.topk, 32 * (NG - 1), NG);
    MCHECK(cfg.topk >= 1 && cfg.topk <= KSEL, "topk must be 1..%d", KSEL);
    MCHECK(HEADM <= 6 || cfg.kv_split, "a copy of the K/V cache on every card (--kv copy, M5_KV=copy) needs 3 cards or 4: the attention of a card holds at most 6 heads");
    link = link_pick(NG, H, dev, Prefill::lane_pulls(cfg, pf_owner(), cfg.chunk), Prefill::lane_pulls(cfg, pf_owner(), 600), cfg.prompts_host);   // 600: a turn of an agent
    cudaGetLastError();        // peer access "already enabled" is no error, also not for the next check of this thread
    MCHECK(cfg.ctx <= SEL_NB * 4096, "context of at most %d positions", SEL_NB * 4096);
    int sel = SEL_NB;                                      // the blocks of a selection in a launch of its own that every card holds at once: four per SM, so a card with fewer than 64 SMs lowers the context
    for (int r = 0; r < NG; r++) {
        CU(use_rank(r));
        Card k{};
        k.r = r;
        sel = std::min(sel, on_card<Js<Dep<Select>>>(k, 128, true));
        // (review A M1) one card: the selection's launch in steps of several rows holds 3 blocks an SM (130 to 168 registers), not the 4 of the kernel alone: with 4, a 3090 asked for the
        // model's full 1,048,576 tokens did not start (246 of 256 blocks fit). 82 SMs: 1,007,616 tokens; 28 SMs: 344,064; the default of 262,144 from 22 SMs on
        if (ng_pick(true, false, false, false)) { int sms = 0; CU(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev_of(r))); if (const char* t = getenv("M5_TEST_SMS"); t && *t) sms = std::max(1, atoi(t)); sel = std::min(sel, sms * 3); }
    }
    if (cfg.ctx > sel * 4096) fprintf(stderr, "mistral5: WARNING context %d -> %d tokens: the cards hold %d blocks of the selection at once, one per 4,096 tokens\n", cfg.ctx, sel * 4096, sel), cfg.ctx = sel * 4096;
    cfg.ctx = std::max(4096, (cfg.ctx + 4095) / 4096 * 4096);
    for (int b = cfg.topk == KSEL ? KSEL : 4096; b < cfg.ctx; b *= 2) buckets.push_back(b);
    buckets.push_back(cfg.ctx);
    const size_t ring = out_words(cfg.seqs, cfg.rows);
    MCHECK((size_t)(cfg.rows - 1) * OUTN + OUTN <= ring, "ring of %zu tokens for %d rows", ring, cfg.rows);   // Finish writes row r of a step at r * OUTN + position % OUTN
    CU(cudaHostAlloc((void**)&out, ring * 8, cudaHostAllocPortable | cudaHostAllocMapped));
    if (cfg.rows > 1) {
        CU(cudaHostAlloc((void**)&tab, 8 * sizeof(RowTab), cudaHostAllocPortable | cudaHostAllocMapped));
        CU(cudaHostAlloc((void**)&outr, cfg.rows * 8, cudaHostAllocPortable | cudaHostAllocMapped));
        memset((void*)tab, 0, 8 * sizeof(RowTab)), memset((void*)outr, 0, cfg.rows * 8);
        CU(cudaHostAlloc((void**)&outt, cfg.rows * 8, cudaHostAllocPortable | cudaHostAllocMapped));
        memset((void*)outt, 0, cfg.rows * 8);
        for (float*& d : hdots) CU(cudaHostAlloc((void**)&d, (HROWS + 1) * 4, cudaHostAllocPortable));
        samp.resize(cfg.seqs);
    }
    if (cfg.mtp) {
        CU(cudaHostAlloc((void**)&mtab, 8 * sizeof(MtpTab), cudaHostAllocPortable | cudaHostAllocMapped));
        CU(cudaHostAlloc((void**)&mout, 8 * 8, cudaHostAllocPortable | cudaHostAllocMapped));
        memset((void*)mtab, 0, 8 * sizeof(MtpTab)), memset((void*)mout, 0, 8 * 8);
        CU(cudaHostAlloc((void**)&btab, 8 * sizeof(RowTab), cudaHostAllocPortable | cudaHostAllocMapped));
        CU(cudaHostAlloc((void**)&bsrc, 8 * sizeof(MtpSrc), cudaHostAllocPortable | cudaHostAllocMapped));
        CU(cudaHostAlloc((void**)&bout, 8 * MAXR * 8, cudaHostAllocPortable | cudaHostAllocMapped));
        memset((void*)btab, 0, 8 * sizeof(RowTab)), memset((void*)bout, 0, 8 * MAXR * 8);
    }
    par(NG, [&](int r) {
        Card& k = c[r];
        k.r = r, k.seqs = cfg.seqs, k.rows = cfg.rows, k.ctx = cfg.ctx, k.raw = !cfg.fp8_act, k.split = cfg.kv_split, k.turn = kv_turn(r), k.km = &km, k.hrx = link.host, k.peers = link.peers, k.counts = counts_only(k, cfg);
        k.use();
        CU(cudaDeviceGetAttribute(&k.sm, cudaDevAttrMultiProcessorCount, dev_of(r)));
        if (const char* t = getenv("M5_TEST_SMS"); t && *t) k.sm = std::max(1, atoi(t));   // test only: block counts as on a card with so many SMs; the bits have to stay the same
        CU(cudaStreamCreate(&k.s));
        const u64 R = k.rows;
        k.ctl = k.mal<Ctl>(1, true), k.sig = k.mal<unsigned>(NSIG, true), k.recv = k.rx(R * RBT);
        k.fstr = cfg.pool ? 1 : cfg.ctx, k.forced = k.mal<unsigned>(R * k.fstr);   // prompts of reset(): with a pool the sequences begin()
        k.R = k.mal<float>(R * RREC, true);
        k.ss1 = k.mal<float>(R * SSS, true), k.ss2 = k.mal<float>(R * SSS, true), k.ssl = k.mal<float>(R * SSS, true), k.sso = k.mal<float>(R * SSS, true);
        k.y = k.mal<float>(R * YS), k.ydb = k.mal<float>(R * DBS), k.yrd = k.mal<float>(R * RDS + 4, true), k.w2p = k.mal<float>(R * W2S);
        k.pwo = k.mal<float>(R * RS, true), k.psh = k.mal<float>(R * NPS * RS, true), k.pup = k.mal<float>(R * RS, true);   // the all-reduce pads 3,072 to 3,075
        k.isc = k.counts ? (float*)k.lone<char>(kv_isc_bytes(km, r, (int)R, cfg.ctx), true) : k.mal<float>(R * cfg.ctx, true), k.part = k.mal<float>(R * PTS * 4 * (k.split ? NGRP : 1)), k.ew = k.mal<float>(R * ISS);
        k.x1 = k.mal<bf16>(R * RS, true), k.x2 = k.mal<bf16>(R * RS, true), k.xo = k.mal<bf16>(R * XOS), k.lat = k.mal<bf16>(R * LAT), k.latn = k.mal<bf16>(R * LAT);
        k.a1 = k.mal<bf16>(A1S), k.as = k.mal<bf16>(ASS);   // steps with several rows keep lists instead
        k.ids = k.mal<int>(XTAB ? 3 * MAXR * ISS : R * ISS + (KEEP ? ISS : 0)), k.sel = k.mal<int>((u64)R * KSEL * (M5_CHK + 1)), k.selg = k.mal<unsigned>(R * SEL_G + M5_CHK * 64, true);
        if (k.split) split_init(k, (int)R);
        k.best = k.mal<float2>(R * HWARPS), k.cand = k.mal<float2>(R * NCAND), k.full = k.mal<float2>(R * HWARPS), k.ub = k.mal<float>(R * HROWS), k.top = k.mal<float>(R);
        const std::vector<float2> lowest(R * HWARPS, float2{-1e30f, 0.f});
        CU(cudaMemcpy(k.best, lowest.data(), lowest.size() * 8, cudaMemcpyHostToDevice));
        if (R > 1) {
            const u64 G = R > 16 ? 4 : (R + 7) / 8;          // GdpW<4> computes four groups from 17 rows on
            k.xp = k.mal<unsigned>(G * 8 * H / 2), k.xq = k.mal<unsigned>(G * 8 * H / 2), k.xs = k.mal<float>(G * 12 * 32), k.rout = k.mal<float>(R);
            if (cfg.gdp8) k.gpart = k.mal<float>(gdp_part((NCONV + GHC * GV) / 16, 0, 0));
            k.un = k.mal<UnionL>(1);
            if (rowzero_on()) k.zpart = k.mal<float>(zs1_part(1, ERM / 16, 0, 0));   // ZS1W's partial sums of 8 rows: 264 KB
            k.nz = k.mal<float2>(R * NZW), k.thr = k.mal<float4>(R), k.win = k.mal<float4>(R), k.cs = k.mal<float4>(R * HWARPS), k.ab = k.mal<float4>(R * HWARPS), k.dots = k.mal<float>(HROWS + 1);
            k.le = {k.mal<unsigned>(R * TOPK * EPC * 32), k.mal<unsigned>(R * TOPK * EPC, true), EPC, 0}, k.lf = {k.mal<unsigned>(R * (DFR / 32) * 32), k.mal<unsigned>(R * (DFR / 32), true), DFR / 32, 0};
        }
#ifdef M5_PROF
        k.plog = k.mal<u64>((u64)PROF_S * PROF_L * PROF_B * PROF_E, true);
#endif
    });
    if (cfg.mtp) par(NG, [&](int r) { c[r].use(), mtp_init(r); });
    load();
    if (cfg.mtp) par(NG, [&](int r) { c[r].use(), batch_init(r); });
    MCHECK(cfg.chunk >= 0 && cfg.chunk <= 65536, "chunk of 0..65536 rows");
    if (cfg.chunk) pf.reset(new Prefill(*this, cfg.chunk));
    promo_init();
    ck.reset();
    pool_init();
    par(NG, [&](int r) { c[r].use(), preload_kernels(); });   // behind the pool: it keeps its size, the code goes into what is left free beside it, as before
    if (cfg.taps) tap_init();
    steer_init();
    placer_start();                                       // in front of the graphs: they hold the addresses of its words
    if constexpr (XTAB) if (!xw && xrec && env_int("M5_XSTAMP", 0)) c[0].use(), xw = c[0].mal<unsigned>((u64)xlayers * XW, true), xh0 = XP_NONE;   // the stamps of the window without the exchange: no place counts as "no slot", so nothing waits
    for (int b : buckets) capture(cfg.seqs, b, cfg.seqs > 1, false, false, steered(0));
    if (cfg.warm && cfg.seqs > 1) batch_warm();
}
Engine::Impl::~Impl() {
    placer_stop();
    if constexpr (XTAB) if (env_int("M5_ROUTE_STATS", 1)) fputs(route_stats().c_str(), stderr);   // 0: no line about the routing record at the end
    pf.reset();
    if (dead) return;
    for (auto* v : {&mt, &mb}) for (Card& d : *v) for (auto& g : d.graph) use_rank(d.r), cudaStreamSynchronize(d.s), cudaGraphExecDestroy(g.second);
    for (const Card& k : c) if (k.s) use_rank(k.r), cudaDeviceSynchronize();   // cuMemUnmap does not wait, as cudaFree does: a start that failed may still clear a buffer
    for (Card& k : c) {
        if (!k.s) continue;
        use_rank(k.r);
        for (auto& g : k.graph) cudaGraphExecDestroy(g.second);
        for (auto& x : k.alone) x.second.close();
        for (Packed& p : k.sl) p.close();
        k.sh.close(), k.pk.close();
        for (void* p : k.hmem) link_free(p);
        cudaStreamDestroy(k.s);
    }
    for (int r = 0; r < NG; r++) { use_rank(r); if (xs[r]) cudaStreamDestroy(xs[r]); for (char* p : stage[r]) if (p) cudaFreeHost(p); }
    for (int r = 0; r < NG; r++) { for (char* p : regs[r]) cudaHostUnregister(p); if (hkv[r]) free_kv(hkv[r], hlen[r]); }
    for (int r = 0; r < NG; r++) if (!vr[r].empty()) use_rank(r), vr[r].free_all();
    for (int r = 0; r < NG; r++) for (auto& g : xr[r]) use_rank(r), g.free_all();
    // (review H2) the routed experts by place: the card's slots and the homes in host memory, and what the card writes for the host: a second engine of this process finds them free
    for (int r = 0; r < NG; r++) if (!xpr[r].empty()) use_rank(r), xpr[r].free_all();
    for (void* q : {(void*)xrec, (void*)xun, (void*)xlatr, (void*)xew, (void*)xtout}) if (q) cudaFreeHost(q);
    if (img) cudaFreeHost(img);
    if (emb) cudaFreeHost(emb);
    if (out) cudaFreeHost((void*)out);
    if (mtab) cudaFreeHost(mtab);
    if (mout) cudaFreeHost((void*)mout), cudaFreeHost(btab), cudaFreeHost(bsrc), cudaFreeHost((void*)bout);
    if (tab) cudaFreeHost(tab), cudaFreeHost((void*)outr), cudaFreeHost((void*)outt);
    for (float* d : hdots) if (d) cudaFreeHost(d);
}

int Engine::Impl::bucket(int n) const {   // the smallest captured capacity for n rows
    for (int b : buckets) if (n <= b) return b;
    fail(__FILE__, __LINE__, "context full: %d positions, %d allowed", n, cfg.ctx);
}
void Engine::Impl::capture(int rows, int b, bool mr, bool smp, bool solo, bool st) {   // the step with that many rows and that index capacity, unless it is there already
    const int kind = mr + 2 * smp + 4 * solo + 8 * st;
    if (made(c, {rows, b, kind})) return;
    const int p = pos;
    pos = b - 1;   // bytes in the labels: a full bucket
    struct Back { int &x, v; ~Back() { x = v; } } back{pos, p};
    par(NG, [&](int r) {
        Card& k = c[r];
        k.nr = rows, k.mr = mr, k.smp = smp, k.solo = solo;
        make_graph(k, {rows, b, kind}, [&] {
            struct St { Card& k; ~St() { k.st = false; } } s{k};   // launches outside of a capture (the checks) are not steered
            k.st = st;
            launch_begin(k);
            for (int i = 0; i < (int)blocks.size(); i++) { k.mr ? rows_block(k, i, b) : launch_block(k, i, b); if (taps) tap_block(k, i); }
            launch_end(k);
        });
    });
}
// control block and dependency counters from the host (the card is idle)
void Engine::Impl::sync_ctl(Card& k, const unsigned* pos0, const unsigned* tok0, const unsigned* nforce) {
    Ctl x;
    CU(cudaMemcpy(&x, k.ctl, sizeof x, cudaMemcpyDeviceToHost));
    x.step = x.base = step;
    for (int i = 0; i < MAXR; i++) x.pos[i] = pos0[i], x.tok[i] = tok0[i], x.nforce[i] = nforce[i], x.bad[i] = 0, x.seq[i] = x.seg[i] = i, x.keep[i] = 1;
    for (int g = 0; g < SPG; g++) for (int i = 0; i < MAXR; i++) x.rst[g][i] = x.st[g][i];
    CU(cudaMemcpy(k.ctl, &x, sizeof x, cudaMemcpyHostToDevice));
    CU(cudaMemset(k.sig, 0, NSIG * 4));
}

Engine::Engine(const Config& c) : m(new Impl(c)) {}
Engine::~Engine() = default;

void Engine::reset(const std::vector<std::vector<int>>& prompts) {
    Impl& e = *m;
    e.alive();
    MCHECK((int)prompts.size() == e.cfg.seqs, "%zu prompts for %d rows", prompts.size(), e.cfg.seqs);
    MCHECK(!e.cfg.pool, "reset() with pages that are dealt out: use begin()");
    unsigned pos0[MAXR] = {}, tok0[MAXR] = {}, nf[MAXR] = {};
    for (int i = 0; i < e.cfg.seqs; i++) {
        MCHECK(!prompts[i].empty() && (int)prompts[i].size() <= e.cfg.ctx, "prompt of %zu tokens, context %d", prompts[i].size(), e.cfg.ctx);
        for (int t : prompts[i]) MCHECK(t >= 0 && t < VOCAB, "token id %d out of range", t);
        tok0[i] = prompts[i][0], nf[i] = (unsigned)prompts[i].size();
    }
    e.sync_all();
    for (Card& k : e.c) {
        k.use();
        for (int i = 0; i < e.cfg.seqs; i++) CU(cudaMemcpy(k.forced + (size_t)i * k.fstr, prompts[i].data(), prompts[i].size() * 4, cudaMemcpyHostToDevice));
        for (size_t b = 0; b < k.L.size(); b++) if (!e.blocks[b].mqa) {
            for (int i = 0; i < k.seqs; i++) CU(cudaMemset(e.gdp_state(k, k.L[b], i), 0, SBYTES + RBYTES));   // the ring lies behind the state
        }
        if (e.cfg.mtp) for (Card* d : {&e.mt[k.r], &e.mb[k.r]}) CU(cudaMemset(d->R, 0, (size_t)d->rows * RREC * 4));   // a pass replaces them as 0 x old + new: a NaN would stay
        e.sync_ctl(k, pos0, tok0, nf);
        CU(cudaDeviceSynchronize());
    }
    memset((void*)e.out, 0, (size_t)e.cfg.seqs * OUTN * 8);
    e.pos = 0;
    e.spos.assign(e.cfg.seqs, 0), e.sbad.assign(e.cfg.seqs, 0), e.last = {}, e.batch.reset(), e.apart = false;
    e.samp.assign(e.cfg.seqs, {});
    e.lk.clear(), e.lk_rest.v.clear();
}

void Engine::begin(int seq, int pos) {
#ifdef M5_SELCHK
    for (auto& k : this->m->c) { int o[10]; k.use(); cudaDeviceSynchronize(); cudaMemcpy(o, (int*)k.selg + (size_t)k.rows * SEL_G, 40, cudaMemcpyDeviceToHost); fprintf(stderr, "SELCHK card %d: %d differ, %d rows compared; first: layer %d row %d n %d place %d new %d old %d, scores %.9g %.9g\n", k.r, o[0], o[1], o[2], o[3], o[4], o[5], o[6], o[7], *(float*)(o + 8), *(float*)(o + 9)); }
#endif
    Impl& e = *m;
    e.alive();
    MCHECK(seq >= 0 && seq < e.cfg.seqs && !e.last.open, "sequence %d of %d", seq, e.cfg.seqs);
    if (e.spos.empty()) {                                  // never reset: the cards get the host's step tag
        const unsigned z[MAXR] = {};
        e.sync_all();
        for (Card& k : e.c) k.use(), e.sync_ctl(k, z, z, z);
        e.spos.assign(e.cfg.seqs, 0), e.sbad.assign(e.cfg.seqs, 0);
    }
    batch_drop(seq);
    const bool nan = e.sbad[seq];
    if (nan) e.sync_all();
    for (Card& k : e.c) {
        k.use();
        for (Layer& l : k.L) if (l.S && !pos) {
            CU(cudaMemsetAsync(e.gdp_state(k, l, seq), 0, SBYTES + RBYTES, k.s));
        }
        if (nan && e.cfg.mtp) for (Card* d : {&e.mt[k.r], &e.mb[k.r]}) CU(cudaMemsetAsync(d->R, 0, (size_t)d->rows * RREC * 4, k.s));   // as in reset()
    }
    e.spos[seq] = pos, e.sbad[seq] = 0, e.apart = true;
    if (e.tab) e.samp[seq] = {};
    if (e.lks(seq)) e.lk_rest.end(e.lk, seq);
}

double Engine::run(int steps) {
    Impl& e = *m;
    e.alive();
    if (steps <= 0) return 0;
    MCHECK(!e.last.n, "run() after step() needs a reset: it goes on from its own rows on the cards");
    MCHECK(!e.apart, "run() after prefill_each(): the sequences are at different positions, use batch_step()");
    for (int s = 0; s < e.cfg.seqs; s++) check_bad(e.sbad[s], s, "an earlier position");
    e.bucket(e.pos + steps);
    constexpr int AHEAD = 4;   // steps queued beyond the last token the host has seen
    const double t0 = now_s();
    const int from = e.pos, R = e.cfg.seqs;
    bool st = false;
    for (int s = 0; s < R; s++) st |= e.steered(s);
    if (!e.str.empty()) for (int b : e.buckets) if (b >= e.bucket(from + 1) && b <= e.bucket(from + steps)) e.capture(R, b, R > 1, false, false, st);   // only one of the two forms was captured at the start
    auto word = [&](int row, int p) { return (u64)e.out[(size_t)row * OUTN + p % OUTN]; };
    auto bad = [&](u64 w) { return (unsigned)w >> BAD_SHIFT; };
    int done[NG] = {};
    if (e.tab) for (int i = 0; i < 8; i++) e.tab[i].n = 0;   // the rows go on from what is on the cards
    try {
        par(NG, [&](int r) {
            Card& k = e.c[r];
            k.use();
            auto seen = [&](int p) {   // the tokens of position p are out; are all rows still finite?
                bool ok = true;
                const double t1 = now_s();
                for (int row = 0; row < R; row++) {
                    for (u64 n = 0; (word(row, p) >> 32) != (u64)p + 1; n++)
                        if ((n & 0xfffff) == 0xfffff) {
                            const cudaError_t q = cudaStreamQuery(k.s);
                            if (q != cudaErrorNotReady && (word(row, p) >> 32) != (u64)p + 1) MCHECK(!q, "card %d stopped: %s; restart the process", r, cudaGetErrorString(q));
                            MCHECK(now_s() - t1 < STALL_S, "no token for %g s; restart the process", STALL_S);
                        }
                    ok &= !bad(word(row, p));
                }
                return ok;
            };
            for (int i = from; i < from + steps; i++) {
                if (i - AHEAD >= from && !seen(i - AHEAD)) break;   // every card stops at the same step: they read the same word
                e.placer_wake();                             // the exchange's thread sleeps between replies (moe_placer.cuh)
                CU(cudaGraphLaunch(k.graph.at({R, e.bucket(i + 1), (R > 1) + 8 * st}), k.s));
                done[r]++;
            }
            for (int p = std::max(from, from + done[r] - AHEAD); p < from + done[r]; p++) seen(p);   // bounded, unlike the next line
            CU(cudaStreamSynchronize(k.s));
        });
    } catch (...) {
        e.dead = true;         // a waiting card gives up after WAIT_NS, so this ends on every card
        throw;
    }
    const double t = now_s() - t0;
    e.pos += done[0], e.step += done[0];
    for (int& p : e.spos) p += done[0];
    const int p0 = std::max(from, e.pos - AHEAD);
    for (int p = p0; p < e.pos; p++) for (int row = 0; row < R; row++) if (!e.sbad[row]) e.sbad[row] = bad(word(row, p));
    for (int p = p0; p < e.pos; p++) for (int row = 0; row < R; row++) check_bad(bad(word(row, p)), row, "position " + std::to_string(p));
    e.promo_pass(done[0] * R);
    return t;
}
int Engine::token(int row, int p) const {
    MCHECK(p >= 0 && p < m->pos && p >= m->pos - OUTN, "no token kept for position %d", p);
    return (int)(m->out[(size_t)row * OUTN + p % OUTN] & ((1u << BAD_SHIFT) - 1));
}
int Engine::context() const { return m->cfg.ctx; }
int Engine::launches() const { return (int)m->c[0].labs.size(); }
// The routing record as it stands (the last XREC steps at most): how many of a row's 280 halves of each kind the kernels read from host RAM, by the map as it is now.
// M5_ROUTE_LOG=FILE: the record as it is, int32 [XREC][layers][rows][16] (ten ids, the step's tag, 0: never written), written over at every call
std::string Engine::Impl::route_stats() const {
    if (!xrec || !xlayers) return "";
    long long rows = 0, m1 = 0, m2 = 0, steps = 0;
    for (int s = 0; s < XREC; s++) {
        bool any = false;
        for (int r = 0; r < cfg.rows; r++) {
            const int* q0 = xrec + (size_t)s * xrec_str() + r * ISS;
            if (!q0[TOPK] || ((unsigned)q0[TOPK] & (XREC - 1)) != (unsigned)s) continue;
            bool whole = true;
            for (int i = 0; i < xlayers - (cfg.mtp != 0); i++) whole &= (xrec + (size_t)s * xrec_str() + (size_t)i * cfg.rows * ISS + r * ISS)[TOPK] == q0[TOPK];
            if (!whole) continue;                          // (a step in flight, or rows of an older step with fewer rows)
            any = true, rows++;
            for (int i = 0; i < xlayers - (cfg.mtp != 0); i++) for (int k = 0; k < TOPK; k++) {
                const int e = (xrec + (size_t)s * xrec_str() + (size_t)i * cfg.rows * ISS + r * ISS)[k];
                if (e < 0 || e >= NEXP) continue;
                m1 += xm.kind[xm.at[xhalf(i, e, 0, NEXP)]] == XK_HOME, m2 += xm.kind[xm.at[xhalf(i, e, 1, NEXP)]] == XK_HOME;
            }
        }
        steps += any;
    }
    // the exchange's window: from the router's word of a layer (this step's record) to the start of the layer's w1 job and the end of its wait (the next step's record carries them)
    std::string wl;
    std::vector<int> kind;                                 // per MoE layer: 1 its block has an attention mixer, 0 a GDP mixer
    for (const Block& b : blocks) if (b.ffn == 'E') kind.push_back(b.mqa);
    if (xw) for (int m = 0; m < 2; m++) {
        std::vector<double> win, lat, wt;
        for (int s = 0; s < XREC; s++) for (int i = 0; i < xlayers - (cfg.mtp != 0) && i < (int)kind.size(); i++) {
            if (kind[i] != m) continue;
            const int *a = xrec + (size_t)s * xrec_str() + (size_t)i * cfg.rows * ISS, *b = xrec + (size_t)((s + 1) % XREC) * xrec_str() + (size_t)i * cfg.rows * ISS;
            if (!a[TOPK] || (unsigned)b[TOPK] != (unsigned)a[TOPK] + 1u || !b[14]) continue;
            const double w = (double)(unsigned)(b[14] - a[12]) * 1e-3, q = (double)(unsigned)(b[15] - b[14]) * 1e-3, z = (double)(unsigned)(b[13] - a[12]) * 1e-3;
            if (w < 1e5 && q < 1e7) win.push_back(w), wt.push_back(q);
            if (b[13] && z < 1e5) lat.push_back(z);
        }
        if (win.empty()) continue;
        std::sort(win.begin(), win.end()), std::sort(lat.begin(), lat.end());
        double sum = 0; int n = 0;
        for (double q : wt) if (q > 2.) sum += q, n++;
        char b[400];
        snprintf(b, sizeof b, "window, blocks with %s mixer (%zu layers of steps): from the router's word to the start of the w1 job: median %.0f us, a tenth below %.0f us; to the start of the sum of the ten experts: median %.0f us, a tenth below %.0f us; the first expert's w1 waited in %d, %.0f us on average\n",
                 m ? "an attention" : "a GDP", win.size(), win[win.size() / 2], win[win.size() / 10], lat.empty() ? 0. : lat[lat.size() / 2], lat.empty() ? 0. : lat[lat.size() / 10], n, n ? sum / n : 0.);
        wl += b;
    }
    if (const char* f = env_str("M5_ROUTE_LOG")) if (FILE* o = fopen(f, "wb")) { fwrite(xrec, 4, (size_t)XREC * xrec_str(), o); fclose(o); }
    if (!rows) return wl;
    const int uses = (xlayers - (cfg.mtp != 0)) * TOPK;
    char b[320];
    snprintf(b, sizeof b, "routing record: %lld steps, %lld rows; halves read from host RAM a row: w1 %.1f of %d (%.1f %%), w2 %.1f of %d (%.1f %%)\n", steps, rows, (double)m1 / rows, uses, 100. * m1 / rows / uses, (double)m2 / rows, uses, 100. * m2 / rows / uses);
    return b + wl;
}
std::string Engine::vram() const {
    std::string s;
    for (Card& k : m->c) {
        size_t f = 0, t = 0;
        k.use();
        CU(cudaMemGetInfo(&f, &t));
        char b[160];
        snprintf(b, sizeof b, "card %d: engine %.2f GiB, free %.2f of %.2f GiB\n", k.r, k.used / 1073741824., f / 1073741824., t / 1073741824.);
        s += b;
    }
    return s;
}
u64 Engine::head_rows() const {
    u64 n = 0;
    for (Card& k : m->c) { Ctl x; k.use(); CU(cudaMemcpy(&x, k.ctl, sizeof x, cudaMemcpyDeviceToHost)); n += x.head_rows; }
    return n;
}
static double own_asked(const Config& c) { return c.gdp8 && c.chunk ? (double)own_bytes(NG - 1, std::max(own_set(), 0)) : 0.; }   // the whole matrices of the prefill's owner count here only if they are set (M5_OWN_FFN): by themselves they take what the pool can spare (own_plan)
#if M5_NG == 4
// Cards of different sizes: all get the same share, so the smallest one sets rows, pool and context (said in the log)
StartNeed start_need(const Config& c) {
    StartNeed n;
    double least = 1e9, most = 0;
    std::string all;
    n.free = 1e9;
    for (int g = 0; g < NG; g++) {
        size_t f = 0, t = 0;
        CU(use_rank(g));
        CU(cudaMemGetInfo(&f, &t));
        n.free = std::min(n.free, f / GIB - pool_spare(g));
        least = std::min(least, t / GIB), most = std::max(most, t / GIB);
        char b[24];
        snprintf(b, sizeof b, "%s%.1f", g ? " / " : "", t / GIB);
        all += b;
    }
    if (most > least + 1.) fprintf(stderr, "mistral5: the cards differ in size (%s GiB): every card holds the same share, so the smallest sets the context, the pool and the rows of a step\n", all.c_str());
    n.fixed = beside_gib(c.gdp8) + tensor_bytes(SHARE4, c.gdp8, true) / GIB + 56 / 1024. + own_asked(c) / GIB, n.row = ROWS_GIB, n.cold = 28. * expert_bytes(ERM) / GIB;
    n.state = SPG * (KVPG / NG) * 9. * 660 / GIB;         // whole pages; with K/V in host RAM five pages of index rows each, the same bytes
    n.grows = [](int rows) { return grows_bytes(NG, rows); }, n.pool = [](bool ram) { return pool_bytes(NG, ram); };
    // cold experts need cards that map host memory (load.cuh), and host RAM for the shares of all cards beside the embeddings, the K/V rows of the target's pool and the 4 GB that the load leaves free
    const double room = (double)qe_hostmem::headroom(true) - 4e9 - (double)VOCAB * H * 2 - (double)PLAN_POOL * 4752;
    n.most = (int)std::clamp(room / (28. * expert_bytes(ERM) * NG), 0., (double)NEXP);
    for (int g = 0; g < NG; g++) if (!qe_vmm::supported_host(dev_of(g))) n.most = 0;
    return n;
}
#endif
bool rows_to_host(Config& c, int ctx, double image) {
    bool all = true;
    for (int g = 0; g < NG; g++) { size_t f = 0, t = 0; CU(use_rank(g)); CU(qe_mem_info(&f, &t)); all &= f / GIB - pool_spare(g) >= all2_gib(c.gdp8); }
    if (all) return false;
    const double tok = c.ram_tokens > 0 ? (double)c.ram_tokens : c.ram_gib * 1073741824. / (9. * 528);   // (bytes of the K/V rows of a position)
    c.kv_ram = true, c.cold_keep = keep2_ram(ctx, rows_alloc(c), c.kv_cache, tok, image);
    c.ram_most = (long long)(1.25 * pool2_ram(c.cold_keep, ctx, rows_alloc(c), c.kv_cache));   // what lies free beside all experts does not become a pool of many millions, whose rows the host would have to hold
    return true;
}
// Bytes of a card that do not depend on the context (with the prefill's two windows of K/V rows), and bytes per token of context: 1,956 of the pool's pages and 197 that grow with Config::ctx
// (grows_bytes, step_vram.cuh). The first measured with the server's 32 rows and the MTP layer ("Prompts
// together"); steps of at most 8 rows need 0.35 GiB and 32 B per token less. The rest stays free. The context has to fit the pool once
int context_that_fits(const Config& c) {
#if M5_NG == 3
    const double FIX[2][NG] = {{18.73, 18.72, 18.35}, {19.20, 19.19, 18.82}};
    const double ROWS = c.rows > 8 ? 0. : 0.35, TOK = (c.kv_ram ? 0.591 : c.kv_split ? 2.103 : 6.35) - (c.rows > 8 ? 0. : c.kv_split ? 0.031 : 0.094);   // GiB; KiB per token (K/V in host RAM: 197 + 396 index + 12 map, computed)
    if (c.cold == -2) {   // experts in host RAM as far as VRAM is short (capi.cpp's fallback): they leave M5_COLD_KEEP_GB free beside pool_spare, as on 2 cards (0.68 GiB of buffers measured there)
        const double keep = cold_keep_gb(c);
        return (int)std::max((keep - 0.68 + ROWS - (c.kv_ram ? 9. * c.kv_cache * 536 / 1073741824. : 0.)) * 1048576. / TOK - SPG * KVPG, 0.);
    }
#elif M5_NG == 4
    // nothing is measured on four cards: tensors and buffers by step_vram.cuh; pool_init takes what is really free then
    const double f8 = beside_gib(true) + tensor_bytes(SHARE4, true, true) / GIB, fb = beside_gib(false) + tensor_bytes(SHARE4, false, true) / GIB, cold = c.cold > 0 ? 28. * c.cold * expert_bytes(ERM) / GIB : 0.;
    const double FIX[2][NG] = {{f8, f8, f8, f8}, {fb, fb, fb, fb}};
    const double ROWS = (MAXR - std::min(c.rows, (int)MAXR)) * ROWS_GIB + cold, TOK = (grows_bytes(NG, c.rows) + pool_bytes(NG, c.kv_ram)) / 1024.;
    if (c.cold == -2) return (int)std::max((cold_keep_gb(c) - 0.68 + ROWS - (c.kv_ram ? 9. * c.kv_cache * 536 / 1073741824. : 0.)) * 1048576. / TOK - SPG * KVPG, 0.);
#elif M5_NG == 2
    // 2 cards: the experts leave M5_COLD_KEEP_GB free beside pool_spare (load.cuh), whatever the card has; of that 0.68 GiB are buffers that do not depend on the context
    // (measured with the server's 32 rows and the MTP layer: a 655,360 context and a pool of 1,060,864 positions in 4 GiB). Per token 2,970 B of the pool's pages (1,024 rows of
    // 9 layers per card in a page of 2,048 positions) and 196 that grow with Config::ctx; K/V in host RAM: 196 + 594 index + 12 map, computed. With M5_COLD set: context2 (step_vram.cuh)
    const int place = ahead_most(c.cold, ahead_want(), true);   // (whether the cards reach each other is not known yet)
    const double keep = cold_keep_gb(c);
    // The real memory of the cards does not count here: what the experts leave free holds the largest context there is, so larger cards lose nothing by it; what is free beyond that goes to the pool (pool_init)
    static_assert((COLD_KEEP_GB - 0.68) * GIB / (grows_bytes(NG, MAXR) + pool_bytes(NG, false)) - SPG * KVPG >= SEL_NB * 4096., "two cards: M5_COLD_KEEP_GB's default is too small for the largest context");
    if (c.cold < 0) return (int)std::clamp((keep - 0.68 + rows2_gib(c.rows) - cache2_gib(c.kv_ram, c.kv_cache)) * 1048576. / token2_kib(c.rows, c.kv_ram) - SPG * KVPG, 0., SEL_NB * 4096.);
#elif M5_NG == 1
    // one card: the pool is made for the context first and the slots of the routed experts take what is left (the start plan: B4). The bound of this guess: everything but the routed experts, with no slot at all.
    // Nothing is measured yet: tensors by step_vram.cuh, the rest as three times a 3-card card's
    constexpr Share SHARE1{ER[0], NHQ[0], GHC, LATR, VR[0], 1};
    const double ex = 29. * NEXP * expert_bytes(ERM) / GIB, f8 = beside_gib(true) + tensor_bytes(SHARE1, true, true) / GIB - ex, fb = beside_gib(false) + tensor_bytes(SHARE1, false, true) / GIB - ex;
    const double FIX[2][NG] = {{f8}, {fb}};
    const double ROWS = (MAXR - std::min(c.rows, (int)MAXR)) * ROWS_GIB * 3, TOK = (grows_bytes(NG, c.rows) + pool_bytes(NG, c.kv_ram)) / 1024.;
#endif
    double n = 1 << 20;
    const double more = own_asked(c) / 1073741824.;
    for (int g = 0; g < NG; g++) {
        size_t f = 0, t = 0;
        CU(use_rank(g));
        CU(qe_mem_info(&f, &t));                             // (as pool_init)
        const double room = f / 1073741824. - more - pool_spare(g);
#if M5_NG == 2
        n = std::min(n, context2(room, c.gdp8, c.rows, c.cold, place, c.kv_ram, c.kv_cache));
#elif M5_NG == 1 || M5_NG == 3 || M5_NG == 4
        n = std::min(n, (room + ROWS - FIX[!c.gdp8][g] - (c.kv_ram ? 9. * c.kv_cache * 536 / 1073741824. : 0.)) * 1048576. / TOK);
#endif
    }
    return (int)std::max(n, 0.);
}
