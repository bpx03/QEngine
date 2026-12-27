// Decoding of many conversations together, with drafts: passes of the MTP layer over rows of many sequences, and the choice of the rows of a step. Piece of engine.cu.
// Rules
// - The passes have vectors, receive buffers and counters of their own (Impl::mb); scratch without tags is shared with the main step, which never runs beside a pass.
// - A pass takes all its rows from the host (RowTab, MtpSrc, rings by tag). The rows of a sequence are neighbours at consecutive positions. A full pass makes a draft of every row,
//   a fill pass only writes the rows into the MTP cache. After a step every row that counts goes through one of them: else drafts get worse later (the text does not).
// - Steps and passes have the sizes of SIZES (step_plan.h), and Config::rows is one of them (rows_alloc), so that few graphs exist; places that are left over run rows of the spare sequence.
// - Tags: exchange 0 counts all passes of a place, the others full passes only (CountFull, cnt()), because a fill pass leaves them out.
// - What a step gets (BatchCosts::worth): all certain rows, then the drafts with the best chances, as many as come at the speed of whole rounds or better. All times are measured while decoding.
// - Lookup drafts (Config::lookup, step_plan.h): a conversation with a long match gets its copies before the passes and sits out the chain; one with a short match gets them after the
//   first full pass if its MTP draft is the copy's first token; without a full pass only the long ones. Their chances (LkSeq::p) compete with the MTP drafts'.

void Engine::Impl::batch_init(int r) {
    Card &k = c[r], &d = mb[r];
    const Card& t = mt[r];
    const u64 R = k.rows;
    d.pass = d.mr = true;
    d.r = r, d.sm = k.sm, d.seqs = k.seqs, d.rows = k.rows, d.ctx = k.ctx, d.raw = k.raw, d.s = k.s, d.L = t.L, d.out = t.out, d.kmin = t.kmin, d.kscale = t.kscale;
    if ((d.split = k.split)) d.turn = k.turn, d.km = k.km, d.rsc = k.rsc, d.hx = k.rx(R * HXB), d.lastk = t.lastk;
    d.head4 = mx[r].u ? (char*)mx[r].u : k.head4;
    // with tags or read by a later pass: own memory
    d.ctl = k.mal<Ctl>(1, true), d.sig = k.mal<unsigned>(3 * SIGB * 32, true), d.recv = k.rx(R * RBT), d.selg = k.mal<unsigned>(R * SEL_G + M5_CHK * 64, true);
    d.R = k.mal<float>(R * RREC, true), d.x1 = k.mal<bf16>(R * RS, true), d.ss1 = k.mal<float>(R * SSS, true);
    d.le = {k.le.ent, k.mal<unsigned>(R * TOPK * EPC, true), EPC, 0}, d.lf = {k.lf.ent, k.mal<unsigned>(R * (DFR / 32), true), DFR / 32, 0};
    // scratch of the main step
    d.x2 = k.x2, d.ss2 = k.ss2, d.ssl = k.ssl, d.sso = k.sso, d.y = k.y, d.ydb = k.ydb, d.yrd = k.yrd, d.w2p = k.w2p, d.pwo = k.pwo, d.psh = k.psh, d.pup = k.pup, d.isc = k.isc, d.part = k.part, d.ew = k.ew;
    d.xo = k.xo, d.lat = k.lat, d.latn = k.latn, d.ids = k.ids, d.sel = k.sel, d.xp = k.xp, d.xq = k.xq, d.xs = k.xs, d.rout = k.rout, d.un = k.un, d.full = k.full, d.ub = k.ub, d.top = k.top;
    d.best = k.mal<float2>(R * HWARPS), d.cand = k.mal<float2>(R * DC);
    const std::vector<float2> lowest(R * HWARPS, float2{-1e30f, 0.f});
    CU(cudaMemcpy(d.best, lowest.data(), lowest.size() * 8, cudaMemcpyHostToDevice));
    mx[r].inb = k.mal<bf16>(R * MXS, true), mx[r].z = k.mal<float>(R * DR), mx[r].full = k.mal<unsigned>(MAXR, true);
#ifdef M5_PROF
    d.plog = k.mal<u64>((u64)PROF_S * PROF_L * PROF_B * PROF_E, true);
#endif
    Ctl z{};
    z.step = bstep, z.base = bstep;
    CU(cudaMemcpy(d.ctl, &z, sizeof z, cudaMemcpyHostToDevice));
}

void Engine::Impl::batch_pass(Card& d, int cap, bool fill) {
    const Layer& l = d.L[0];
    const Mtp& q = mx[d.r];
    const int R = d.nr, r = d.r;
    static const Write fresh{{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}};
    d.labs.clear();
    unsigned *rW = d.sig, *cW = d.sig + 32, *cP = d.sig + 64, *cZ = d.sig + 2 * SIGB * 32, *cH = cZ + 32;
    auto dep = [&](const auto& j, unsigned* wc, int wn, unsigned* dc) { return Dep<std::decay_t<decltype(j)>>{j, wc, dc, d.ctl, wn}; };
    launch(d, "B0 rows", 128, jobs(RowsIn{d.ctl, btab, d.sig, 3 * SIGB * 32, R, !fill}, RowsIn::blocks(3 * SIGB * 32, 128), CountFull{q.full, fill ? 0 : R}, 1), 0);
    launch(d, "B1 in|pf", 384, jobs(MtpInR{d.ctl, bsrc, emb, c[r].x1, d.x1, c[r].ss1, d.ss1, q.ne, q.nh, q.inb, cfg.fp8_act, r == 0 ? pass_stamps(1) : nullptr}, 2, One<Pf>{{q.lin.p, 2 << 20, d.spread(41)}, 0}, d.spread(41)), 0);
    {
        using W = TcR<F8, MTL_CH, MTL_NW, E_RAW, IN_RAW>;
        const int T = 128, nw = grid<W>(H, T), nar = ArR::blocks(R, T), uw = units<W>(R);
        W w{};
        w.p = gemv(q.lin, q.inb + r * MTC, MXS, d.pwo, RS, nullptr, 1), w.p.nr = R, w.p.fq = cfg.fp8_act, w.p.ctl = d.ctl, w.rc = rW;
        ArP a0 = ar(d, 0, d.pwo, nullptr, &fresh, &l.mix, fill ? nullptr : &l.sc, true);
        a0.e.cnt = d.ctl->cnt;                             // the one exchange that fill passes run too
        launch(d, "B2 lin>ar|pf", T, jobs(dep(w, nullptr, 0, cW), nw, ArR{a0, R, rW, 8 * uw}, nar, dep(One<Pf>{{l.gdp.p, 2 << 20, d.spread(82)}, 0}, cW, nw * uw, nullptr), d.spread(82)), q.lin.bytes(), nw * uw,
               {{"lin", 0, nw * uw}, {"ar", nw * uw, nar}});
    }
    if (fill) {                                            // q, k, v and the index key of every row, as in rows_block
        auto kv = [&](auto raw, auto spl) {
            constexpr bool RAW = decltype(raw)::value;
            using P = Prep<F8, IN_RMS>; using Q = TcR<F8, 1, 12, E_RAW>;
            GemvP g1 = gemv(l.gdp, d.x1, RS, d.y, YS, d.ss1, H), gdb = gemv(l.db, d.x1, RS, d.ydb, DBS, d.ss1, H);
            for (GemvP* g : {&g1, &gdb}) g->nr = R, g->fq = cfg.fp8_act, g->ctl = d.ctl;
            P p; p.p = {g1, d.xp, d.xs, d.rout};
            Q z{}; z.p = g1, z.xp = d.xp, z.xs = d.xs, z.rout = d.rout, z.wc = cP, z.wn = P::blocks(R, 96, 384);
            launch(d, "F1 kv", 384, jobs(dep(p, nullptr, 0, cP), z.wn, BfRowR{gdb}, grid<BfRowR>(l.db.rows, 384), z, grid<Q>(l.gdp.rows, 384)), l.gdp.bytes() + l.db.bytes());
            if (d.split) launch(d, "F2 put", 128, jobs(split_jobs<RAW, decltype(spl)::value>(mb, d, c[r], l, NHQ[r], cfg.topk, cfg, cnt(d), 251, -1, 1).put, 1), 0);
            else launch(d, "F2 put", 128, jobs(KvPut<RAW>{{l.kv, l.ik, d.y, d.ydb, l.kw, l.kb, d.ctl, NHQ[r], d.pages()}}, 1), 0);
        };
        split_pick(d, kv);
        return;
    }
    rows_block(d, 1, cap);
    HeadP p{};
    for (int g = 0; g < NG; g++) p.e.wr[g] = mb[g].recv + RB3;
    p.e.rd = d.recv + RB3, p.e.ctl = d.ctl, p.e.cnt = d.ctl->cnt, p.e.rank = r, p.e.idx = 200;
    p.best = d.best, p.base = VR0[r], p.rows = VR[r], p.head = c[r].head.p, p.x = d.x1, p.sc = d.cand, p.ctl = d.ctl, p.outr = r == 0 ? bout : nullptr;
    const int ns = d.spread(164, HWARPS / 4);
    const int T = 128;
    int nwarps = ns * 4;
    if (q.u) {
        Mat u; u.p = (char*)q.u, u.rows = DR, u.nb = H / 32, u.fmt = BF;
        GemvP g = gemv(u, d.x1, RS, q.z, DR, d.ss1, H);
        g.nr = R, g.ctl = d.ctl;
        const int nz = d.spread(82);
        launch(d, "B7 proj>screen", 256, jobs(dep(BfW<>{g, nz}, nullptr, 0, cZ), nz), DR * 6144.0);
        launch(d, "B8 screen", T, jobs(DraftScreenR{q.low, q.z, d.best, d.ctl, cH + 32, 0, VR[r], R, ns}, ns), (double)VR[r] / 8 * DT8);
    } else {                                               // the full head's screen, with the bounds as scores
        GemvP h{};
        h.w = c[r].head4, h.x = d.x1, h.xr = RS, h.y = d.best, h.yr = HWARPS, h.rows = VR[r], h.ust = ns * 4, h.nr = R;
        launch(d, "B8 screen", T, jobs(ScreenR<MAXR / 8>{h, d.ub}, ns), (double)VR[r] / 4 * HT4);
    }
    launch(d, "B9 draft", T, jobs(dep(DraftRescoreR{p, nwarps}, nullptr, 0, cH), DraftRescoreR::blocks, dep(DraftEndR{p, d.ss1, r == 0 ? pass_stamps(1) : nullptr}, cH, DraftRescoreR::blocks * R, nullptr), 1), DC * 6144.0 * R);
}

// key[2]: 1 a fill pass; 2 a full pass with PassForms::form bit 4 (its rows from host memory in the launch of put); 0 a full pass as before
static int pass_kind(bool fill) { return fill ? 1 : (pass_forms().form & 4) >> 1; }
void Engine::Impl::batch_capture(int size, int cap, bool fill) {
    const std::array<int, 3> key{size, cap, pass_kind(fill)};
    g_pass_need_fold = key[2] == 2;
    if (!made(mb, key)) par(NG, [&](int r) { mb[r].nr = size, make_graph(mb[r], key, [&] { batch_pass(mb[r], key[1], fill); }); g_plabs[1][r][key] = mb[r].labs; });
}

// Starts a pass with `size` rows; its tag
unsigned Engine::Impl::batch_launch(const std::vector<BatchRow>& rows, int size, bool fill) {
    int last = 0;
    for (auto& x : rows) last = std::max(last, x.pos);
    const std::array<int, 3> key{size, fill ? 0 : pass_bucket(last + 1), pass_kind(fill)};
    batch_capture(size, key[1], fill);
    const unsigned tag = ++bstep;
    RowTab t{};
    MtpSrc s{};
    t.n = size;
    for (int i = 0; i < size; i++) {
        t.seq[i] = cfg.seqs, t.seg[i] = i;                 // a spare row, whose draft nobody reads
        if (i < (int)rows.size()) {
            const BatchRow& x = rows[i];
            t.seq[i] = x.seq, t.pos[i] = x.pos, t.tok[i] = x.tok, s.src[i] = x.src, t.seg[i] = i && rows[i - 1].seq == x.seq ? t.seg[i - 1] : i;
            if (!fill && noisy(x.seq)) t.smp[i].it = 1.f / samp[x.seq].temp, t.smp[i].key = noise_key(samp[x.seq].seed, x.pos + 2);   // as in mtp_launch
        }
    }
    btab[tag & 7] = t, bsrc[tag & 7] = s;
    pass_slot(1, tag, key, (int)rows.size(), fill);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    try { for (Card& d : mb) { d.use(); CU(cudaGraphLaunch(d.graph.at(key), d.s)); } }
    catch (...) { dead = true; throw; }
    return tag;
}
Draft Engine::Impl::batch_wait(unsigned tag, int row) {
    u64 w;
    const double t0 = now_s();
    for (u64 q = 1; ((w = bout[(size_t)(tag & 7) * MAXR + row]) >> 32) != tag; q++)
        if (!(q & 0xfffff)) {
            for (Card& k : c) { k.use(); const cudaError_t x = cudaStreamQuery(k.s); if (x && x != cudaErrorNotReady) dead = true; MCHECK(!dead, "card %d stopped: %s; restart the process", k.r, cudaGetErrorString(x)); }
            if (now_s() - t0 > STALL_S) dead = true;
            MCHECK(!dead, "no draft for %g s; restart the process", STALL_S);
        }
    return {(int)(w & (VOCAB - 1)), (float)((w >> 18) & 16383u) / 16383.f};
}

struct Engine::Impl::Batch : BatchCosts {
    std::vector<BatchSeq> s;
    BatchStats st{};
    int idle = 0;                                          // rounds without a draft pass: now and then one shows whether drafts pay again
    static bool plan_on() { static const bool on = !getenv("M5_PLAN") || atoi(getenv("M5_PLAN")); return on; }   // 0: rows and passes of batches chosen as in 2.6.2 (tokens per ms of the step alone, prices that go back to a table)
    explicit Batch(bool gdp8, bool learns_ = plan_on()) : BatchCosts(gdp8, learns_) {}
};

void Engine::batch_add(int seq, int tok, int left, int eos) {
    Impl& e = *m;
    MCHECK(e.tab, "batches need Config::rows > 1");
    MCHECK(seq >= 0 && seq < e.cfg.seqs && tok >= 0 && tok < VOCAB && left > 0, "sequence %d, token %d, %d tokens", seq, tok, left);
    if (!e.batch) e.batch.reset(new Impl::Batch(e.cfg.gdp8));
    for (auto& x : e.batch->s) MCHECK(x.id != seq, "sequence %d is in the batch", seq);
    MCHECK(!e.sbad[seq], "sequence %d cannot go on after a NaN or Inf, reset it", seq);
    MCHECK(room(seq) > 0, "the context of sequence %d is full: %d positions", seq, e.cfg.ctx);
    BatchSeq q{seq, tok, std::min(left, room(seq)), eos};
    q.full = left > room(seq);
    e.batch->s.push_back(std::move(q));
}
void Engine::batch_add(const Gen& g) {
    batch_add(g.seq, g.tok, g.left, g.o.eos);
    BatchSeq& q = m->batch->s.back();
    q.dr = g.drafts, q.masks = g.masks, q.depth = std::min(g.o.depth, MTPR - 1);
    for (size_t i = 0; i < q.dr.size(); i++) {             // a planned draft without a probability: the server's masks let it through
        q.conf.push_back(i < g.conf.size() && g.conf[i] > 0.f ? g.conf[i] : 0.96f);
        q.P.push_back((i ? q.P.back() : 1.f) * draft_chance((int)i, q.conf.back(), m->noisy(g.seq)));
    }
    if (LkSeq* l = m->lks(g.seq)) {
        if (g.masks) l->n = 0, q.planned = true;           // planned drafts of the caller
        else if (l->n) q.P = lk_chances(*l, (int)q.dr.size());   // copies of round()
    }
}
BatchSeq* Engine::batch_at(int seq) {
    if (m->batch) for (auto& x : m->batch->s) if (x.id == seq) return &x;
    return nullptr;
}
void Engine::batch_drop(int seq) {
    if (m->batch) std::erase_if(m->batch->s, [&](auto& x) { return x.id == seq; });
}
void Engine::batch_plan(bool learns) { MCHECK(!m->batch || m->batch->s.empty(), "conversations are still in the batch"); m->batch.reset(new Impl::Batch(m->cfg.gdp8, learns)); }
BatchStats Engine::batch_stats(bool clear) {
    if (!m->batch) return {};
    const BatchStats s = m->batch->st;
    if (clear) m->batch->st = {};
    return s;
}

void Engine::Impl::batch_warm() {
    const bool st = steered(0);                            // the server's default; the graphs of the other form come on first use
    for (int size : SIZES) {
        if (size > cfg.rows) break;
        for (int b : buckets) {
            for (bool smp : {false, true}) capture(size, b, true, smp, false, st);
            if (mb[0].ctl) batch_capture(size, pass_bucket(b), false);
        }
        if (mb[0].ctl) batch_capture(size, 0, true);
    }
}

std::string Engine::batch_costs() const {
    std::string s;
    char t[96];
    for (int i = 0; i < NSIZES && m->batch; i++) snprintf(t, sizeof t, "%s%d: %.2f/%.2f", i ? ", " : "ms of a step / pass by rows: ", SIZES[i], m->batch->ms[i], m->batch->pass[i]), s += t;
    if (m->rcost) {
        snprintf(t, sizeof t, "%sone conversation, pass %.2f, %.3f tokens per ms, steps:", s.empty() ? "" : "\n", m->rcost->pass(), m->rcost->rate(0)), s += t;
        for (int p : {2000, 60000, 200000, 332000}) {
            snprintf(t, sizeof t, " at %dK", p / 1000), s += t;
            for (int r = 1; r <= RCOST; r++) snprintf(t, sizeof t, " %.2f", m->rcost->step(r, p)), s += t;
        }
    }
    return s;
}

std::vector<BatchOut> Engine::batch_step(int depth, const std::function<void(const std::vector<BatchOut>&)>& ready) {
    Impl& e = *m;
    std::vector<BatchOut> out;
    if (!e.batch || e.batch->s.empty()) return out;
    Impl::Batch& b = *e.batch;
    const int c = (int)(std::stable_partition(b.s.begin(), b.s.end(), [](const BatchSeq& x) { return !x.hold; }) - b.s.begin()), D = e.cfg.mtp ? std::min(depth, 7) : 0;   // the held ones stay behind the others
    if (!c) return out;
    const double t0 = now_s();
    // ---- the rows of the step: drafts by their chance, as many as pay and fit
    struct Cand { float p; int s, d; };
    std::vector<Cand> cd;
    for (int i = 0; i < c; i++) for (int d = 0; d < (int)b.s[i].dr.size() && d + 1 < b.s[i].left; d++) cd.push_back({b.s[i].P[d], i, d});
    std::stable_sort(cd.begin(), cd.end(), [](const Cand& x, const Cand& y) { return x.p > y.p; });   // a chain's chances fall, so its drafts stay in order
    std::vector<float> P;
    for (auto& x : cd) P.push_back(x.p);
    int si = b.step_size(c, P, e.cfg.rows), size = std::min(SIZES[si], e.cfg.rows);
    std::vector<int> take(c, 1);
    int n = c;
    for (auto& x : cd) {
        if (n == size) break;
        if (take[x.s] != x.d + 1) continue;                // the draft before it did not fit
        take[x.s]++;
        if (place_rows(take, size).n) n++; else take[x.s]--;
    }
    if (b.learns && n < size) si = size_for(place_rows(take, size).n), size = std::min(SIZES[si], e.cfg.rows);   // drafts that found no place in a group
    std::vector<Row> rows;
    for (int i = 0; i < c; i++) for (int k = 0; k < take[i]; k++) rows.push_back({b.s[i].id, e.spos[b.s[i].id] + k, k ? b.s[i].dr[k - 1] : b.s[i].tok, k == 0, b.s[i].masks ? b.s[i].masks + k * (VOCAB / 32) : nullptr});
    const auto a = step_sized(rows, size);
    const double ts = now_s();                               // the step's tokens are here
    const volatile u64* pst = pass_stamps(1);
    // ---- what counts
    std::vector<std::pair<int, int>> acc;
    std::vector<BatchRow> pr;                              // the rows that count, for the MTP cache
    std::vector<int> lastrow(c, -1);
    for (int i = 0, o = 0; i < c; o += take[i], i++) {
        auto& q = b.s[i];
        BatchOut w{q.id};
        w.rows = take[i], w.first = o;
        int k = 1;
        while (k < take[i] && a[o + k - 1] == rows[o + k].tok) k++;
        for (int j = 0; j < k && !w.end; j++) if (a[o + j] < 0 || (q.eos >= 0 && a[o + j] == q.eos)) k = j + 1, w.end = true, w.bad = a[o + j] < 0;
        for (int j = 0; j < k; j++) if (a[o + j] >= 0) w.toks.push_back(a[o + j]);
        if (LkSeq* l = e.lks(q.id)) {
            if ((w.lk = l->n > 0 && take[i] > 1)) b.st.lk_drafts += take[i] - 1, b.st.lk_held += k - 1;
            lk_after(*l, take[i] - 1, k);
            l->h.add(w.toks.data(), (int)w.toks.size());   // the history ends with the token the next step goes on with
        }
        q.left -= k, q.tok = a[o + k - 1];
        w.stop = w.end ? Stop::eos : q.full ? Stop::context : Stop::length;
        w.end |= q.left <= 0;
        acc.push_back({q.id, k});
        b.st.drafts += take[i] - 1, b.st.held += k - 1, b.st.tokens += w.toks.size();
        if (!w.bad) {                                      // also of one that ends: it may come back for a next turn
            for (int j = 0; j < k; j++) pr.push_back({q.id, rows[o + j].pos, a[o + j], e.last.at[o + j]});
            if (!w.end) lastrow[i] = (int)pr.size() - 1;
        }
        q.dr.clear(), q.P.clear(), q.conf.clear(), q.masks = nullptr;
        out.push_back(std::move(w));
    }
    commit(acc);
    if (ready) ready(out);
    b.st.steps++, b.st.rows += rows.size(), b.st.places += size;
    double t1 = now_s();
    const double step_ms = (t1 - t0) * 1e3;
    b.stepped(si, t0, t1);
    // ---- drafts for the next step, as deep as they pay
    if (e.cfg.mtp && !pr.empty()) {
        struct Live { int s, row; };                       // a conversation and its row in the pass before
        std::vector<Live> live;
        int c1 = 0;
        for (int i = 0; i < c; i++) if (lastrow[i] >= 0) c1++, live.push_back({i, lastrow[i]});
        std::vector<float> have;                           // chances of the drafts so far
        float extra = 0.f;                                 // ms of the passes so far; without any there is a fill pass
        std::vector<BatchRow> in = pr;
        double tprev = ts;                                 // the result before a pass: the step, then the pass before
        std::vector<LkCand> weak(c);                       // copies of short matches: taken after the first full pass if the MTP draft agrees
        if (D) for (auto& x : live) {
            auto& q = b.s[x.s];
            LkSeq* l = e.lks(q.id);
            if (!l || !q.depth || q.planned) continue;
            LkCand k = lk_cand(*l, e.cfg, std::min({MTPR - 1, e.cfg.rows - 1, q.left - 1}));
            if (k.dr.size() < 2) continue;                 // one copy is no more than the MTP draft
            if (!k.strong) { weak[x.s] = std::move(k); continue; }
            q.dr = k.dr, q.conf.assign(k.dr.size(), LK_CONF), q.P = lk_chances(*l, (int)k.dr.size()), l->n = (int)k.dr.size();
            have.insert(have.end(), q.P.begin(), q.P.end());
        }
        std::sort(have.begin(), have.end(), std::greater<float>());
        for (int d = 0; d <= D; d++) {
            const int pi = size_for((int)in.size());
            // would this pass pay? Its drafts hold as often as the last ones of their conversations did
            std::vector<Live> may;
            std::vector<float> up;
            for (auto& x : live) {
                auto& q = b.s[x.s];
                const LkSeq* l = e.lks(q.id);
                if (d < std::min(D, q.depth) && d + 1 < q.left && (int)q.dr.size() == d && !(l && l->n)) may.push_back(x), up.push_back(d ? q.P.back() : q.first);   // copies: no chain after them
            }
            const bool probe = !d && D && ++b.idle >= 64;
            std::vector<Live> go;
            for (int k : b.pass_for(d, c1, have, up, (int)in.size(), extra, probe, e.cfg.rows)) go.push_back(may[k]);
            if (go.empty()) {
                if (!d) {
                    e.batch_launch(in, SIZES[pi], true), b.filled(pi, now_s()), b.st.fills++;
                    if (b.learns) { b.no_pass(); for (auto& x : live) { float& f = b.s[x.s].first; f += b.BACK * (b.NEXT - f); } }
                }
                break;
            }
            b.idle = 0;
            if (d) {
                in.clear();
                for (auto& x : go) { auto& q = b.s[x.s]; in.push_back({q.id, e.spos[q.id] - 1 + d, q.dr.back(), -1 - x.row}); }
            }
            const int pj = size_for((int)in.size());
            const double tl = now_s();
            const unsigned tag = e.batch_launch(in, SIZES[pj], false);
            std::vector<Live> nl;
            for (size_t j = 0; j < go.size(); j++) {
                auto& q = b.s[go[j].s];
                const int row = d ? (int)j : go[j].row;
                const Draft x = e.batch_wait(tag, row);
                if (g_dlog) g_dlog->push_back({q.id, e.spos[q.id], d, x.tok, (int)lroundf(x.conf * 16383.f)});
                const float p = draft_chance(d, x.conf, e.noisy(q.id));
                if (!d) q.first += 0.1f * (p - q.first);
                if (!d && lk_take(weak[go[j].s], x.tok)) {        // the copy goes on past the MTP draft; the chain leaves it (dr has more than d + 1)
                    const LkCand& k = weak[go[j].s];
                    LkSeq& l = *e.lks(q.id);
                    q.dr = k.dr, q.conf.assign(k.dr.size(), LK_CONF), q.P = lk_chances(l, (int)k.dr.size(), p), l.n = (int)k.dr.size();
                    have.insert(have.end(), q.P.begin(), q.P.end());
                    nl.push_back({go[j].s, row});
                    continue;
                }
                q.dr.push_back(x.tok), q.conf.push_back(x.conf), q.P.push_back((d ? q.P.back() : 1.f) * p), have.push_back(q.P.back());
                nl.push_back({go[j].s, row});
            }
            live = nl;
            std::sort(have.begin(), have.end(), std::greater<float>());
            const double t2 = now_s();
            {                                              // Engine::pass_stats
                std::vector<int> rr;
                for (size_t j = 0; j < go.size(); j++) rr.push_back(d ? (int)j : go[j].row);
                pass_note(1, d ? 1 : 0, (int)in.size(), (t2 - tl) * 1e3, stamp_ms(pst, tag, rr), (tl - tprev) * 1e3);
                tprev = t2;
            }
            b.passed(pj, (t2 - t1) * 1e3), extra += b.pass[pj], t1 = t2, b.st.passes++;
        }
    }
    std::vector<int> ended;
    for (auto& w : out) if (w.end) ended.push_back(w.seq);
    for (int s : ended) batch_drop(s);
    const double end_ = now_s();
    int given = 0;
    for (auto& w : out) given += (int)w.toks.size();
    b.round(c, given, t0, end_, step_ms);
    b.st.secs += end_ - t0;
    e.maybe_promote(given);
    return out;
}
