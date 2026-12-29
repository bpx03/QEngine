// Engine construction, reset, captured steps and the decode loop. Piece of engine.cu.
int engine_cards(int asked) {                                // asked several times a start: what it has to say, once
    int n = 0;
    static std::atomic<bool> many{false};
    CU(cudaGetDeviceCount(&n));
#ifdef M5_TEST_MAP
    if (rank_map().n) n = rank_map().n;                    // (ranks, some of them on one card)
#endif
    MCHECK(n > 0, "no NVIDIA card is visible (CUDA_VISIBLE_DEVICES, --devices)");
    MCHECK(asked >= 0 && asked <= MAXCARDS, "%d cards asked for: the engine runs on 1 to %d", asked, MAXCARDS);
    if (!asked && n > MAXCARDS && !many.exchange(true)) fprintf(stderr, "mistral5: WARNING %d cards are visible, the first %d are used; CUDA_VISIBLE_DEVICES (the server: --devices) chooses others\n", n, MAXCARDS);
    const int ng = asked ? asked : std::min(n, MAXCARDS);
    MCHECK(ng <= n, "%d cards needed, %d visible (CUDA_VISIBLE_DEVICES)", ng, n);
#ifdef _WIN32
    static std::atomic<bool> one{false};
    if (ng == 1 && !one.exchange(true)) fprintf(stderr, "mistral5: WARNING one card is not supported on Windows: most routed experts lie in host memory there, and that is hardly tried (#220). Give it 2 to %d cards, or run it on Linux\n", MAXCARDS);
#endif
    return ng;
}
static Config with_cards(Config c) { c.cards = engine_cards(c.cards); return c.resolved(); }
Engine::Impl::Impl(const Config& x) : ng(x.cards), sh(shape_of(x.cards)), places(by_place(sh)), cfg(x) {}   // x: with_cards()
// What a card is told before anything is allocated on it
void Engine::Impl::card_set(int r) {
    Card& k = c[r];
    k.shape = &sh, k.r = r, k.seqs = cfg.seqs, k.rows = cfg.rows, k.ctx = cfg.ctx, k.form = cfg.kv_form, k.split = cfg.kv_split, k.turn = kv_turn(r, ng), k.km = &km, k.hrx = link.host, k.peers = link.peers, k.counts = counts_only(k, cfg);
}
// The vectors of the steps. Allocations alone: memory_need.cuh runs this on a card on paper (Card::dry)
void Engine::Impl::step_buffers(Card& k) {
    const u64 R = k.rows;
    k.ctl = (CtlHead*)k.mal<char>(ctl_bytes(sh.SPG), true), k.sig = k.mal<unsigned>(NSIG, true), k.recv = k.rx(R * sh.RBT);
    k.fstr = cfg.pool ? 1 : cfg.ctx, k.forced = k.mal<unsigned>(R * k.fstr);   // prompts of reset(): with a pool the sequences begin()
    k.R = k.mal<float>(R * RREC, true);
    k.ss1 = k.mal<float>(R * sh.SSS, true), k.ss2 = k.mal<float>(R * sh.SSS, true), k.ssl = k.mal<float>(R * sh.SSS, true), k.sso = k.mal<float>(R * sh.SSS, true);
    k.y = k.mal<float>(R * sh.YS), k.ydb = k.mal<float>(R * DBS), k.yrd = k.mal<float>(R * sh.RDS + 4, true), k.w2p = k.mal<float>(R * W2S);
    k.pwo = k.mal<float>(R * RS, true), k.psh = k.mal<float>(R * sh.NPS * RS, true), k.pup = k.mal<float>(R * RS, true);   // the all-reduce pads 3,072 to 3,075
    k.isc = k.counts ? (float*)k.lone<char>(kv_isc_bytes(km, k.r, (int)R, cfg.ctx), true) : k.mal<float>(R * cfg.ctx, true), k.part = k.mal<float>(R * PTS * 4 * (k.split ? sh.NGRP : 1)), k.ew = k.mal<float>(R * ISS);
    k.x1 = k.mal<bf16>(R * RS, true), k.x2 = k.mal<bf16>(R * RS, true), k.xo = k.mal<bf16>(R * sh.XOS), k.lat = k.mal<bf16>(R * LAT), k.latn = k.mal<bf16>(R * LAT);
    k.a1 = k.mal<bf16>(sh.A1S), k.as = k.mal<bf16>(sh.ASS);   // steps with several rows keep lists instead
    k.ids = k.mal<int>(places ? 3 * MAXR * ISS : R * ISS + (sh.swaps ? ISS : 0)), k.sel = k.mal<int>((u64)R * KSEL * (M5_CHK + 1)), k.selg = k.mal<unsigned>(R * SEL_G + M5_CHK * 64, true);
    if (k.split) split_init(k, (int)R);
    k.best = k.mal<float2>(R * HWARPS), k.cand = k.mal<float2>(R * NCAND), k.full = k.mal<float2>(R * HWARPS), k.ub = k.mal<float>(R * sh.VRM), k.top = k.mal<float>(R);
    if (R > 1) {
        const u64 G = R > 16 ? 4 : (R + 7) / 8;          // GdpW<4> computes four groups from 17 rows on
        k.xp = k.mal<unsigned>(G * 8 * H / 2), k.xq = k.mal<unsigned>(G * 8 * H / 2), k.xs = k.mal<float>(G * 12 * 32), k.rout = k.mal<float>(R);
        if (cfg.gdp8) k.gpart = k.mal<float>(gdp_part((sh.NCONV + sh.GHC * GV) / 16, 0, 0));
        k.un = k.mal<UnionL>(1);
        if (rowzero_on(ng)) k.zpart = k.mal<float>(zs1_part(1, sh.ERM / 16, 0, 0));   // ZS1W's partial sums of 8 rows: 264 KB
        k.nz = k.mal<float2>(R * NZW), k.thr = k.mal<float4>(R), k.win = k.mal<float4>(R), k.cs = k.mal<float4>(R * HWARPS), k.ab = k.mal<float4>(R * HWARPS), k.dots = k.mal<float>(sh.VRM + 1);
        k.le = {k.mal<unsigned>(R * TOPK * sh.EPC * 32), k.mal<unsigned>(R * TOPK * sh.EPC, true), sh.EPC, 0}, k.lf = {k.mal<unsigned>(R * (sh.DFR / 32) * 32), k.mal<unsigned>(R * (sh.DFR / 32), true), sh.DFR / 32, 0};
    }
#ifdef M5_PROF
    k.plog = k.mal<u64>((u64)PROF_S * PROF_L * PROF_B * PROF_E, true);
#endif
}
// The longest context up to `asked` whose selections every card holds at once (step_plan.h SelProbe). Not a number of blocks an SM that is written down: the launches of the attention layers and of the drafter's
// passes are gone through on cards on paper (Card::dry, as memory_need.cuh does), for all numbers of rows that a step can have, and each that carries a selection says what its registers and shared memory allow on
// this card. So a kernel that grows, another form of the K/V rows or another card changes the limit by itself. A launch always finds a block an SM: a context that needs no more is not looked at.
// One card selects among all rows of a conversation, more cards among their shares
static std::unique_ptr<Engine::Impl> cards_new(const Config& c);
int Engine::Impl::longest_context(int asked) {
    int sm[MAXCARDS] = {}, least = 1 << 30;
    for (int r = 0; r < ng; r++) {
        CU(cudaDeviceGetAttribute(&sm[r], cudaDevAttrMultiProcessorCount, dev_of(r)));
        if (const char* t = getenv("M5_TEST_SMS"); t && *t) sm[r] = std::max(1, atoi(t));   // test only: the limit as on a card with so many SMs (as Card::sm)
        least = std::min(least, sm[r]);
    }
    if ((asked + SEL_ROWS - 1) / SEL_ROWS <= least) return asked;
    Config q = cfg;
    q.ctx = asked;
    const std::unique_ptr<Engine::Impl> e = cards_new(q);
    e->dead = true;                                        // (nothing of it is on a card)
    e->link = {true, false, true};
    for (int r = 0; r < ng; r++) {
        Card& k = e->c[r];
        k.dry = true;
        e->card_set(r), k.sm = sm[r];
        k.ram = q.kv_ram;                                  // (pool_init sets it for a real start: it picks other launches of the passes)
        e->step_buffers(k);
        k.L.resize(blocks.size());
        if (q.mtp) e->mtp_buffers(r), e->batch_buffers(r), e->mt[r].ram = e->mb[r].ram = q.kv_ram;
    }
    int first = 0;                                         // the first attention layer: all of them have the same launches
    while (!blocks[first].mqa) first++;
    auto look = [&](int ctx, const KvMap& m) {
        SelProbe p;
        e->km = m, e->buckets = {ctx};
        for (int r = 0; r < ng; r++) {
            CU(use_rank(r));
            Card& k = e->c[r];
            k.probe = &p;
            auto step = [&](int rows, bool mr, bool solo) { k.nr = rows, k.mr = mr, k.solo = solo, k.labs.clear(); if (mr) e->rows_block(k, first, ctx); else e->launch_block(k, first, ctx); };
            for (int n = 1; n <= std::min(cfg.rows, MAXR); n++) for (bool solo : {false, true}) {
                if (n > 8 && (solo || SIZES[size_for(n)] != n)) continue;   // steps of one conversation have 8 rows at most, those of several the sizes of batches
                if (n == 1) step(1, false, solo);
                if (cfg.rows > 1) step(n, true, solo);
            }
            if (!q.mtp) continue;
            const int b = e->pass_bucket(ctx);
            Card &d = e->mt[r], &w = e->mb[r];
            d.probe = w.probe = &p;
            for (int n = 1; n <= std::min(MTPR, cfg.rows); n++) e->mtp_pass(d, n, b, pass_key(ng, n, b)[2]);
            for (int s : SIZES) if (s <= cfg.rows) w.nr = s, e->batch_pass(w, b, false);
        }
        return p;
    };
    const bool given = cfg.kv_uneven == 1 && uneven_can(ng) && cfg.kv_ram && kv_uneven_can(cfg.kv_form);
    const KvMap m = given ? kv_map(cfg.kv_blocks, ng) : kv_even(ng);
    const SelProbe p = look(asked, m);
    if (cfg.kv_uneven < 0 && uneven_can(ng) && cfg.kv_ram && kv_uneven_can(cfg.kv_form)) {   // a split that the start chooses later must not give a card more rows than its kernels can select among
        int h[MAXCARDS];
        for (int t = 0; t < ng; t++) h[t] = KVCB + (t == 0) - (t == ng - 1);
        sel_most = look(asked, kv_map(h, ng)).holds;
        sel_most = sel_most < SEL_NB ? sel_most * SEL_ROWS : 0;
    }
    if (p.fits) return asked;
    const int ctx = longest_that_fits(asked, [&](int n) { return look(n, m).fits; });
    fprintf(stderr, "mistral5: WARNING context %d -> %d tokens: with %d-bit K/V rows a card holds %d blocks of a selection at once (launch %s), one for every %d tokens of a conversation that lie on it\n", asked, ctx,
            KV_FORMS[cfg.kv_form].bits, p.holds, p.name, SEL_ROWS);
    return ctx;
}
void Engine::Impl::start() {
    int dev[MAXCARDS], n = 0;
    CU(cudaGetDeviceCount(&n));
    for (int r = 0; r < ng; r++) { dev[r] = dev_of(r); MCHECK(dev[r] < n, "card %d needed, %d visible", dev[r], n); }
    MCHECK(cfg.mtp >= 0 && cfg.mtp < MTPR, "0..%d drafts", MTPR - 1);
    cfg.rows = rows_alloc(cfg);
    MCHECK(cfg.seqs >= 1 && cfg.rows <= MAXR, "1..%d sequences and rows", MAXR);
    // the cards count their rows for each other: one that holds none at topk + 1 positions sends no counts, and the others wait for them (SelectG). The first 32 positions are the first card's, and so on
    MCHECK(!cfg.kv_split || cfg.topk >= 32 * (ng - 1), "--topk %d: at least %d with the split K/V cache on %d cards", cfg.topk, 32 * (ng - 1), ng);
    MCHECK(cfg.kv_form == KV_FP8 || !cfg.kv_split || !getenv("M5_SCAN_TC") || atoi(getenv("M5_SCAN_TC")), "K/V rows of %d bits need the selection by a cutoff: not with M5_SCAN_TC=0", KV_FORMS[cfg.kv_form].bits);
    MCHECK(cfg.topk >= 1 && cfg.topk <= KSEL, "topk must be 1..%d", KSEL);
    MCHECK(sh.HEADM <= 6 || cfg.kv_split, "a copy of the K/V cache on every card (--kv copy, M5_KV=copy) needs 3 cards or 4: the attention of a card holds at most 6 heads");
    link = link_pick(ng, H, dev, Prefill::lane_pulls(sh, cfg, pf_owner(), cfg.chunk), Prefill::lane_pulls(sh, cfg, pf_owner(), 600), cfg.prompts_host);   // 600: a turn of an agent
    cudaGetLastError();        // peer access "already enabled" is no error, also not for the next check of this thread
    MCHECK(cfg.ctx <= SEL_NB * 4096, "context of at most %d positions", SEL_NB * 4096);
    cfg.ctx = longest_context(cfg.ctx);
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
        for (int r = 0; r < ng; r++) CU(cudaHostAlloc((void**)&hdots[r], (sh.VRM + 1) * 4, cudaHostAllocPortable));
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
    par(ng, [&](int r) {
        Card& k = c[r];
        card_set(r);
        k.use();
        CU(cudaDeviceGetAttribute(&k.sm, cudaDevAttrMultiProcessorCount, dev_of(r)));
        if (const char* t = getenv("M5_TEST_SMS"); t && *t) k.sm = std::max(1, atoi(t));   // test only: block counts as on a card with so many SMs; the bits have to stay the same
        CU(cudaStreamCreate(&k.s));
        step_buffers(k);
        const std::vector<float2> lowest((size_t)k.rows * HWARPS, float2{-1e30f, 0.f});
        CU(cudaMemcpy(k.best, lowest.data(), lowest.size() * 8, cudaMemcpyHostToDevice));
    });
    if (cfg.mtp) par(ng, [&](int r) { c[r].use(), mtp_init(r); });
    load();
    if (cfg.mtp) par(ng, [&](int r) { c[r].use(), batch_init(r); });
    MCHECK(cfg.chunk >= 0 && cfg.chunk <= 65536, "chunk of 0..65536 rows");
    if (cfg.chunk) pf.reset(new Prefill(*this, cfg.chunk));
    promo_init();
    ck.reset();
    pool_init();
    par(ng, [&](int r) { c[r].use(), preload_kernels(k_pf_packet<>), preload(); });   // behind the pool: it keeps its size, the code goes into what is left free beside it, as before
    if (cfg.taps) tap_init();
    steer_init();
    placer_start();                                       // in front of the graphs: they hold the addresses of its words
    if (places) if (!xw && xrec && env_int("M5_XSTAMP", 0)) c[0].use(), xw = c[0].mal<unsigned>((u64)xlayers * XW, true), xh0 = XP_NONE;   // the stamps of the window without the exchange: no place counts as "no slot", so nothing waits
    for (int b : buckets) capture(cfg.seqs, b, cfg.seqs > 1, false, false, steered(0));
    if (cfg.warm && cfg.seqs > 1) batch_warm();
}
Engine::Impl::~Impl() {
    placer_stop();
    if (places) if (env_int("M5_ROUTE_STATS", 1)) fputs(route_stats().c_str(), stderr);   // 0: no line about the routing record at the end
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
    for (int r = 0; r < ng; r++) { use_rank(r); if (xs[r]) cudaStreamDestroy(xs[r]); for (char* p : stage[r]) if (p) cudaFreeHost(p); }
    for (int r = 0; r < ng; r++) { for (char* p : regs[r]) cudaHostUnregister(p); if (hkv[r]) free_kv(hkv[r], hlen[r]); }
    for (int r = 0; r < ng; r++) if (!vr[r].empty()) use_rank(r), vr[r].free_all();
    for (int r = 0; r < ng; r++) for (auto& g : xr[r]) use_rank(r), g.free_all();
    // (review H2) the routed experts by place: the card's slots and the homes in host memory, and what the card writes for the host: a second engine of this process finds them free
    for (int r = 0; r < ng; r++) if (!xpr[r].empty()) use_rank(r), xpr[r].free_all();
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
    par(ng, [&](int r) {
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
    std::vector<u64> buf(ctl_bytes(sh.SPG) / 8);
    CtlHead& x = *(CtlHead*)buf.data();
    CU(cudaMemcpy(&x, k.ctl, ctl_bytes(sh.SPG), cudaMemcpyDeviceToHost));
    x.step = x.base = step;
    for (int i = 0; i < MAXR; i++) x.pos[i] = pos0[i], x.tok[i] = tok0[i], x.nforce[i] = nforce[i], x.bad[i] = 0, x.seq[i] = x.seg[i] = i, x.keep[i] = 1;
    for (int g = 0; g < sh.SPG; g++) for (int i = 0; i < MAXR; i++) memcpy((char*)&x + ctl_rst(sh.SPG, g, i), (char*)&x + ctl_st(g, i), 4);
    CU(cudaMemcpy(k.ctl, &x, ctl_bytes(sh.SPG), cudaMemcpyHostToDevice));
    CU(cudaMemset(k.sig, 0, NSIG * 4));
}

// The one place where the kernels of a number of cards are chosen (engine_cards.cuh)
static std::unique_ptr<Engine::Impl> cards_new(const Config& c) {
    switch (c.cards) {
    case 1: return cards_new1(c);
    case 2: return cards_new2(c);
    case 3: return cards_new3(c);
    default: return cards_new4(c);
    }
}
Engine::Engine(const Config& c) : m(cards_new(with_cards(c))) { m->start(); }
int Engine::cards() const { return m->ng; }
const Shape& Engine::shape() const { return m->sh; }
Engine::~Engine() = default;

void Engine::reset(const std::vector<std::vector<int>>& prompts) {
    const Shape& sh = m->sh;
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
            for (int i = 0; i < k.seqs; i++) CU(cudaMemset(e.gdp_state(k, k.L[b], i), 0, sh.SBYTES + sh.RBYTES));   // the ring lies behind the state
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
    const Shape& sh = m->sh;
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
            CU(cudaMemsetAsync(e.gdp_state(k, l, seq), 0, sh.SBYTES + sh.RBYTES, k.s));
        }
        if (nan && e.cfg.mtp) for (Card* d : {&e.mt[k.r], &e.mb[k.r]}) CU(cudaMemsetAsync(d->R, 0, (size_t)d->rows * RREC * 4, k.s));   // as in reset()
    }
    e.spos[seq] = pos, e.sbad[seq] = 0, e.apart = true;
    if (e.tab) e.samp[seq] = {};
    if (e.lks(seq)) e.lk_rest.end(e.lk, seq);
}

double Engine::run(int steps) {
    const int ng = m->ng;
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
    int done[MAXCARDS] = {};
    if (e.tab) for (int i = 0; i < 8; i++) e.tab[i].n = 0;   // the rows go on from what is on the cards
    try {
        par(ng, [&](int r) {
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
    for (Card& k : m->c) { CtlHead x; k.use(); CU(cudaMemcpy(&x, k.ctl, sizeof x, cudaMemcpyDeviceToHost)); n += x.head_rows; }
    return n;
}
