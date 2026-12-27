// Launches of one decode step on a card: which jobs run together in one launch, and their order. Piece of engine.cu.
// Notation in the names: ">" = waits on a counter inside the launch, "|" = beside. Blocks are dispatched in index order,
// so a job may wait only for jobs to its left.
//   M+E: gdp|rd>gather, delta>wo>ar|e1>e2|pf, sh1>sh2|lat_ar>up>ar|pf       *+E: qkv|rd>send, gather|scan (short histories: qkv>scan|rd>gather), select>need|kv|e1,
//   attn>merge|e2|pf, wo>ar|lat_ar|pf, sh1>sh2|up>ar|pf                      M alone or before dense: gdp, delta>wo>ar|pf
// The experts read the streams before the mixer, so they run beside it; the last all-reduce of a block also does the
// reads of the next one.
// - A launch gets the registers of its largest job: three blocks of 192 threads fit on an SM up to 112 registers. launch<192, 3> enforces it, but the
//   compiler may then spill: check cuobjdump -res-usage.
static Js<> jobs() { return {}; }
template <class A, class... R> static auto jobs(const A& a, int n, const R&... r) {
    auto t = jobs(r...);
    return [&]<class... Q>(const Js<Q...>& q) { return Js<A, Q...>{a, n, q}; }(t);
}
static int count(const Js<>&, int) { return 0; }
template <class A, class... R> static int count(const Js<A, R...>& j, int rows) { return j.n * units<A>(rows) + count(j.r, rows); }

// Captured graphs. An entry appears when its graph is made: an empty one would be launched by the next step of that shape, and that ends the process. The cards capture side by side, so one can fail
// alone: a graph counts when every card has it, and the next step makes the missing ones
static int graph_fault = -1;                               // test only (--fault graph): the next graph of this card cannot be made
static bool made(const std::array<Card, NG>& v, const std::array<int, 3>& key) { for (const Card& k : v) if (!k.graph.count(key)) return false; return true; }
template <class F> static void make_graph(Card& k, const std::array<int, 3>& key, const F& launches) {
    if (k.graph.count(key)) return;
    cudaGraph_t g = nullptr;
    cudaGraphExec_t x = nullptr;
    k.use();
    CU(cudaStreamBeginCapture(k.s, cudaStreamCaptureModeThreadLocal));
    try { launches(); } catch (...) { if (cudaStreamEndCapture(k.s, &g) == cudaSuccess && g) cudaGraphDestroy(g); throw; }
    CU(cudaStreamEndCapture(k.s, &g));
    cudaError_t e = cudaGraphInstantiate(&x, g, 0);
    if (graph_fault == k.r) { graph_fault = -1; if (!e) cudaGraphExecDestroy(x); e = cudaErrorMemoryAllocation; }
    cudaGraphDestroy(g);
    MCHECK(e == cudaSuccess, "card %d: cannot make the graph of a step: %s", k.r, cudaGetErrorString(e));
    k.graph.emplace(key, x);
}

// The blocks of a row's selection wait for each other (Select::meet). (So do those of a steered all-reduce, ArS, but at most 10 neighbours, one row on 128 threads a block, and every launch holds a
// block per SM.) All of the selection's blocks have to be on the card at once, or
// they wait until WAIT_NS traps (a 3090 beyond 1,007,616 positions, with more than 5 rows beyond 671,744). How many the card holds follows from the registers of the launch, which are those of its largest job, and from its SMs
template <class P> static int on_card(const Card& c, int T, bool mr) {
    cudaFuncAttributes a{};
    SmLimits s;
    int sms = 0;
    CU(cudaFuncGetAttributes(&a, mr ? k_stage<P, true> : k_stage<P, false>));
    const int dev = dev_of(c.r);
    CU(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    if (const char* t = getenv("M5_TEST_SMS"); t && *t) sms = std::max(1, atoi(t));   // test only, as in step.cuh: the start's cut of the context as on a card with so many SMs
    CU(cudaDeviceGetAttribute(&s.file, cudaDevAttrMaxRegistersPerMultiprocessor, dev));
    CU(cudaDeviceGetAttribute(&s.threads, cudaDevAttrMaxThreadsPerMultiProcessor, dev));
    CU(cudaDeviceGetAttribute(&s.shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    return sms * sm_blocks(a.numRegs, (int)a.sharedSizeBytes, T, s);
}
// The jobs of a launch with their all-reduces in the form for steered rows (kernels/steer.cuh); hit: there are any. The launches of a step without steered rows do not go through here
static StrP steer_of(const Card& c, const ArP& p) {
    static const std::vector<Block> B = make_blocks();
    StrP s = c.stp;
    s.blk = p.e.idx / 2, s.last = p.e.idx % 2 || !B[s.blk].ffn;
    return s;
}
template <class J> struct StOf { using T = J; static constexpr bool hit = false; static const T& of(const J& j, const Card&) { return j; } };
template <> struct StOf<Ar> { using T = ArS; static constexpr bool hit = true; static T of(const Ar& j, const Card& c) { return {j.p, steer_of(c, j.p)}; } };
template <> struct StOf<ArR> { using T = ArRS; static constexpr bool hit = true; static T of(const ArR& j, const Card& c) { return {j.p, steer_of(c, j.p), j.nr, j.rc, j.rn}; } };
template <class J> requires (StOf<J>::hit) struct StOf<Dep<J>> { using T = DepS<typename StOf<J>::T>; static constexpr bool hit = true; static T of(const Dep<J>& d, const Card& c) { return {StOf<J>::of(d.j, c), d.wc, d.dc, d.ctl, d.wn, d.inc}; } };
template <class A, class... R> struct StOf<Js<A, R...>> {
    static constexpr bool hit = StOf<A>::hit || StOf<Js<R...>>::hit;
    using T = decltype([]<class... Q>(const Js<Q...>&) { return Js<typename StOf<A>::T, Q...>{}; }(typename StOf<Js<R...>>::T{}));
    static T of(const Js<A, R...>& j, const Card& c) { return {StOf<A>::of(j.a, c), j.n, StOf<Js<R...>>::of(j.r, c)}; }
};
// Whether the n blocks of the selection fit beside the other jobs of launch j
template <class P> static bool sel_fits(const Card& c, int T, const P&, int n) { return n < 2 || n <= on_card<P>(c, T, c.mr); }
// sel: blocks of a selection in the launch
template <int BT = 0, int BL = 0, class P> static void launch(Card& c, const char* name, int T, const P& j, double bytes, int ar = -1, std::vector<Sub> sub = {}, int sel = 0) {
    if constexpr (StOf<P>::hit) if (c.st) { launch<BT, BL>(c, name, T, StOf<P>::of(j, c), bytes, ar, std::move(sub), sel); return; }
    Pack<P> p{j, {c.plog, c.ctl, (int)c.labs.size(), c.nr}};
    static_assert(sizeof(p) <= 4096);
    const int n = count(j, c.nr);
    if constexpr (!BL) if (sel > 1) MCHECK(sel <= on_card<P>(c, T, c.mr), "launch %s: a selection of %d blocks, %d fit on card %d at once; a smaller --max-ctx (--ctx) avoids this", name, sel, on_card<P>(c, T, c.mr), c.r);
    if constexpr (BL) {                                                    // BL blocks of BT = T threads have to fit on an SM
        MCHECK(T == BT, "launch %s: %d threads", name, T);
        if (c.mr) k_stageb<P, true, BT, BL><<<n, T, 0, c.s>>>(p);
        else k_stageb<P, false, BT, BL><<<n, T, 0, c.s>>>(p);
    } else if (c.mr) k_stage<P, true><<<n, T, 0, c.s>>>(p);
    else k_stage<P, false><<<n, T, 0, c.s>>>(p);
    const cudaError_t e = cudaGetLastError();
    MCHECK(e == cudaSuccess, "launch %s: %d blocks of %d threads: %s", name, n, T, cudaGetErrorString(e));
    c.labs.push_back({name, n, bytes, ar, std::move(sub)});
}

// blocks of a GEMV for T threads per block
template <class G> struct Gi;
template <int F, int C, int N, int E, int I, bool L> struct Gi<Tc<F, C, N, E, I, L>> { static constexpr int rpu = 16, warps = N; };
template <int G, int B, int U> struct Gi<BfG<G, B, U>> { static constexpr int rpu = BfG<G, B, U>::rpu, warps = 1; };
template <> struct Gi<BfRow> { static constexpr int rpu = 1, warps = 1; };
template <class G> static int grid(int rows, int T) {
    const int per = T / 32 / Gi<G>::warps * Gi<G>::rpu;
    MCHECK(per > 0, "a GEMV of %d warps a tile in blocks of %d threads", Gi<G>::warps, T);   // (one card, steps of several rows: the GDP's wo has 6 warps a tile)
    return (rows + per - 1) / per;
}
static GemvP gemv(const Mat& m, const void* x, int xr, void* y, int yr, const float* ss, int n) {
    GemvP g{};
    g.w = m.p, g.x = (const bf16*)x, g.xr = xr, g.y = y, g.yr = yr, g.ssp = ss, g.ssn = 1.f / n, g.rows = m.rows, g.nb = m.nb;
    return g;
}

ArP Engine::Impl::ar(Card& c, int idx, const float* p0, const float* p1, const Write* w, const Read* r1, const Read* r2, bool ln) {
    ArP a{};
    if (c.pass) a.where = a.next = 1;
    else a.where = bad_at(idx / 2, 1 + idx % 2), a.next = bad_at(p0 ? idx / 2 + (idx % 2 || !blocks[idx / 2].ffn) : idx / 2, 0);
    if (p0) {
        for (int g = 0; g < NG; g++) a.e.wr[g] = peer(c, g).recv + RB0;
        a.e.rd = c.recv + RB0, a.e.rank = c.r, a.e.idx = idx, a.e.slot = idx % NSL, a.flags |= AR_X;
    }
    a.e.ctl = c.ctl, a.e.cnt = cnt(c), a.p0 = p0, a.p1 = p1, a.np = 1, a.ps = p0 == c.psh ? NPS * RS : RS, a.R = c.R;
    if (w) { a.flags |= AR_W; for (int i = 0; i < 3; i++) a.ret[i] = w->ret[i], a.wc[i] = w->wc[i]; }
    if (r1) { a.flags |= AR_R1; a.r1 = {r1->nw, c.x1, c.ss1, {r1->c[0], r1->c[1], r1->c[2]}}; }
    if (r2) { a.flags |= AR_R2; a.r2 = {r2->nw, c.x2, c.ss2, {r2->c[0], r2->c[1], r2->c[2]}}; }
    if (ln) a.flags |= AR_LN;
    return a;
}

void Engine::Impl::launch_begin(Card& c) {
    c.labs.clear();
    if (tab) launch(c, "begin rows", 128, jobs(RowsIn{c.ctl, tab, c.sig, NSIG, c.nr, c.smp}, RowsIn::blocks(NSIG, 128)), 0);
    launch(c, "begin", 128, jobs(Begin{c.ctl, emb, ar(c, 0, nullptr, nullptr, nullptr, &c.L[0].mix, blocks[0].ffn == 'E' ? &c.L[0].sc : nullptr, blocks[0].mqa), !tab}, Begin::blocks), 0);
}

void Engine::Impl::launch_block(Card& c, int b, int cap) {
    const Block& k = blocks[b];
    const Layer& l = c.L[b];
    const int R = 1, r = c.r, Er = ER[r], nh = NHQ[r], fq = cfg.fp8_act, na = Ar::blocks;
    const bool E = k.ffn == 'E', last = b + 1 == (int)blocks.size();
    const Read* nmix = last ? &c.out : &c.L[b + 1].mix;                    // the reads of the next block
    const Read* nsc = !last && blocks[b + 1].ffn == 'E' ? &c.L[b + 1].sc : nullptr;
    const bool nln = !last && blocks[b + 1].mqa;
    const char* nw = last ? c.head4 : c.L[b + 1].gdp.p;                    // the next matrix on the critical path
    int ns = 0;
    auto sig = [&] { return c.sig + (b * SIGB + ns++) * 32; };                // a counter per dependency, each in its own cache line
    auto dep = [&](const auto& j, unsigned* wc, int wn, unsigned* dc) { return Dep<std::decay_t<decltype(j)>>{j, wc, dc, c.ctl, wn * R}; };
    auto ex = [&](u64 off) { Ex e{}; for (int g = 0; g < NG; g++) e.wr[g] = this->c[g].recv + off; e.rd = c.recv + off, e.ctl = c.ctl, e.cnt = cnt(c), e.rank = r, e.idx = b, e.slot = b % NSL; return e; };
    const int np = c.spread(82);
    auto pf = [&](const char* m) { return Pf{m, 3 << 20, np}; };           // what DRAM can deliver beside an all-reduce (every m has more)
    unsigned *cR = sig(), *cX = sig(), *cW = sig(), *cM = sig(), *cF = sig(), *cD = sig(), *cE = sig();

    // ---- the GEMVs of the block
    GemvP g1 = gemv(l.gdp, c.x1, RS, c.y, YS, c.ss1, H), gdb = gemv(l.db, c.x1, RS, c.ydb, DBS, c.ss1, H), gwo = gemv(l.wo, c.xo, XOS, c.pwo, RS, c.sso, GV);
    g1.fq = gwo.fq = fq, gwo.ctl = c.ctl;
    g1.hist = l.hist, g1.g = l.g, g1.ss = c.ss(), g1.cw = l.cw, g1.ctl = c.ctl, g1.nconv = NCONV;
    GemvP rd{}, e1{}, e2{}, up{}, s1{}, s2{};
    double be = 0;
    Gather<> gat{};
    LatAr lat{};
    if (E) {
        rd = gemv(l.rd, c.x2, RS, c.yrd, RDS, c.ss2, H);
        e1 = gemv(l.ew1, c.lat, LAT, c.a1, A1S, nullptr, 1), e2 = gemv(l.ew2, c.a1, A1S, c.w2p, W2S, nullptr, 1);
        e1.ids = e2.ids = c.ids, e1.ew = c.ew;
        e1.rpe = Er, e1.estride = l.ew1.bytes(), e1.rows = TOPK * Er;
        e2.estride = l.ew2.bytes(), e2.xstride = Er * 2;
        be = (double)TOPK * R;
        up = gemv(l.up, c.latn + LATR * r, LAT, c.pup, RS, c.ssl, LAT);
        gat = Gather<>{{ex(RB1), c.yrd, l.bias, c.lat, c.ids, c.ew, c.kmin, c.kscale}};
        gat.p.hits = (!c.pass && r == 0) ? l.hits : nullptr;
        gat.p.tie = l.tie, gat.p.inv_tie = l.inv_tie;
        if (KEEP && l.keep.k && R == 1) {                                // w1 by its own numbers
            KeepP kp = l.keep;
            e1.ids = kp.to = c.ids + c.rows * ISS, gat.kp = keep_of(kp);
        }
#ifdef M5_XTAB_ON
        { const TabP tp = xtp(c, l, true); e1.ids = tp.n1, e2.ids = tp.n2, gat.tb = tp; e1.wc = tp.xw; }   // w1 and w2 by their places; the exchange: w1 waits for the layer's ready word
        xhostrows(gat.p, c, l);
#endif
        lat = LatAr{{ex(RB2), c.w2p, l.lnw, c.latn, c.ssl}};
#ifdef M5_XTAB_ON
        lat.xw = gat.tb.xw;
        if (xlane_step && lat.xw) lat.tin = xtin, lat.tout = xtout;
#endif
    }
    if (k.ffn) s1 = gemv(l.s1, c.x1, RS, c.as, ASS, c.ss1, H), s2 = gemv(l.s2, c.as, ASS, c.psh, NPS * RS, nullptr, 1), s1.fq = s2.fq = fq, s2.w = l.s2c;
    const ArP amix = k.ffn ? ar(c, 2 * b, c.pwo, nullptr, &l.wmix, &l.ffn, nullptr, false) : ar(c, 2 * b, c.pwo, nullptr, &l.wmix, nmix, nsc, nln);
    const double be1 = be * l.ew1.bytes(), be2 = be * l.ew2.bytes(), bS = 2.0 * R * GHC * GV * GK * 4, bH = 4.0 * 4 * 2 * NCONV * R;

    // ---- mixer, with the routed experts beside it
    if (!k.mqa) {
        auto gdp = [&](auto g, auto w, auto wl, auto t1) {   // g, w: the GEMV types of the projections and of wo (INT8 or bf16), wl: wo that asks for its weights before it waits; t1: threads of g
            using G = decltype(g); using W = decltype(w);
            using Db = BfG<32, 3, 1>; using E2 = Col<F4, 8, 6>;
            g.p = g1, w.p = wl.p = gwo;
            const PfSeq pS{{(const char*)l.S, (u64)GHC * GV * GK * 4, 6}, c.ctl, l.g, c.ss()};
            constexpr int T1 = decltype(t1)::value;
            const int n3 = grid<Db>(l.rd.rows, T1), d3 = grid<Db>(l.db.rows, T1), ng = grid<G>(l.gdp.rows, T1), T = 192, nwo = grid<W>(H, T), ne1 = E ? grid<Tc<F4, 1, 3, E_ACT>>(e1.rows, T) : 0, ne2 = E ? E2::blocks(LAT, 0, TOPK) : 0;
            const Delta16<false> dl{{l.S, c.y, c.ydb, l.ea, l.dt, l.onw, c.xo, c.sso, c.ctl, l.g, c.ss()}, 1};
            const int nd = Delta16<false>::blocks(T), nm = nd + 32;
            if (E) launch(c, "H1 gdp|rd>gat", T1, jobs(dep(Db{rd}, nullptr, 0, cR), n3, dep(gat, cR, n3, nullptr), 1, pS, 6, Db{gdb}, d3, g, ng), l.gdp.bytes() + l.db.bytes() + l.rd.bytes() + bH, n3,
                          {{"rd", 0, n3}, {"gather", n3, 1}, {"gdp", n3 + 7 + d3, ng}});
            else launch(c, "Q1 gdp", T1, jobs(pS, 6, Db{gdb}, d3, g, ng), l.gdp.bytes() + l.db.bytes() + bH, -1, {{"db", 6, d3}, {"gdp", 6 + d3, ng}});
            // a block of e1 holds two 16-row tiles of one expert: e2 starts when the w1 of its expert is done
            const Pf pw{l.wo.p, l.wo.bytes(), 32};
            const auto dd = dep(dl, nullptr, 0, cD);
            const auto dw = dep(w, cD, nd, cW);
            const auto da = dep(Ar{amix}, cW, nwo, nullptr);
            if (E) {
                const int per = ne1 / TOPK;
                e2.ctl = c.ctl;
                launch<192, 3>(c, "H2 delta>wo>ar|e1>e2|pf", T, jobs(dd, nd, pw, 32, dw, nwo, da, na, DepBy<Tc<F4, 1, 3, E_ACT>>{{e1}, cE, per}, ne1, E2{e2, TOPK, cE, per * R}, ne2, dep(pf(l.s1.p), cW, nwo, nullptr), np), bS + be1 + l.wo.bytes() + be2, nm + nwo,
                       {{"delta", 0, nd}, {"pf wo", nd, 32}, {"wo", nm, nwo}, {"ar", nm + nwo, na}, {"e1", nm + nwo + na, ne1}, {"e2", nm + nwo + na + ne1, ne2}, {"pf", nm + nwo + na + ne1 + ne2, np}});
            } else wl.p.wc = cD, wl.p.wn = nd, launch(c, "Q2 delta>wo>ar|pf", T, jobs(dd, nd, pw, 32, dep(wl, nullptr, 0, cW), nwo, da, na, dep(pf(k.ffn ? l.s1.p : nw), cW, nwo, nullptr), np), bS + l.wo.bytes(), nm + nwo, {{"delta", 0, nd}, {"wo", nm, nwo}, {"ar", nm + nwo, na}});
        };
        if (cfg.gdp8) gdp(Tc<I8, 3, 4, E_CONV, IN_RMS>{}, Tc<I8, 1, WOG_NW, E_RAW, IN_HEAD>{}, Tc<I8, 1, WOG_NW, E_RAW, IN_HEAD, true>{}, std::integral_constant<int, 128>{});
        else gdp(Tc<BF, 1, 12, E_CONV, IN_RMS>{}, Tc<BF, 1, WOG_NW, E_RAW, IN_HEAD>{}, Tc<BF, 1, WOG_NW, E_RAW, IN_HEAD, true>{}, std::integral_constant<int, 384>{});
    } else {
        auto mqa = [&](auto raw, auto spl) {
            constexpr bool RAW = decltype(raw)::value;
            constexpr int SPL = decltype(spl)::value;         // of the split cache: the equal split 1, an uneven one 2
            using Q = Tc<F8, 1, 12, E_RAW, IN_RMS>; using IQ = Tc<F8, 1, 12, E_RAW, IN_LN>;
            const bool scan = cap > cfg.topk;   // else every row is attended to and no score is needed
            const float* yq = c.y + nh * 256 + 512;
            GemvP giq = gemv(l.iq, c.x1, RS, (void*)yq, YS, c.ss1, H);
            giq.lnw = l.qw, giq.lnb = l.qb, giq.fq = fq;
            const Scan<RAW> sc{{l.ik, yq, c.ydb, l.kw, l.kb, c.ctl, c.isc, fq, c.pages(), cap}};
            const int T1 = 384, n3 = grid<BfRow>(l.rd.rows, T1), d3 = grid<BfRow>(l.db.rows, T1), q3 = grid<Q>(l.gdp.rows, T1), iq3 = grid<IQ>(512, T1), i3 = scan ? iq3 : 0, s3 = scan ? (cap / Scan<RAW>::rpw + T1 / 32 - 1) / (T1 / 32) : 0, b3 = n3 + 1 + d3;
            const SplitJobs<RAW, SPL> sj = c.split ? split_jobs<RAW, SPL>(this->c, c, c, l, nh, cap, cfg, cnt(c), b, -1, bad_at(b, 1)) : SplitJobs<RAW, SPL>{};
            const bool tc = scan && topk_on(c), beside = cap <= SCAN_BESIDE;
            unsigned* cI = cX + 8;                                         // the index has the new key: every graph adds one
            if (tc) {                                                      // the new key goes into the index first: the scan reads it there
                ScanTP st = sj.st;
                if (beside) st.nblk = c.spread(SCAN_NB);
                auto gs = gat, gr = gat; gs.part = beside ? 0 : 1, gr.part = 2;   // the scan's launch takes the router's words in
                launch(c, "A1 qkv>scan|rd>gat", T1, jobs(dep(BfRow{rd}, nullptr, 0, cR), n3, dep(gs, cR, n3, nullptr), 1, dep(BfRow{gdb}, nullptr, 0, cX), d3, dep(Q{g1}, nullptr, 0, cX), q3, dep(IQ{giq}, nullptr, 0, cX), i3,
                       dep(sj.ix, cX, d3 + q3 + iq3, cI), 1, dep(ScanT<SPL, 2>{st}, cI, 1, nullptr), beside ? st.nblk : 0, dep(sj.qa, cX, d3 + q3 + iq3, nullptr), QAll::blocks(T1)),
                       l.gdp.bytes() + l.db.bytes() + l.rd.bytes() + l.iq.bytes(), n3, {{"rd", 0, n3}, {"gather", n3, 1}, {"qkv", b3, q3 + i3}, {"scan", b3 + q3 + i3 + 1, beside ? st.nblk : 0}, {"q all", b3 + q3 + i3 + 1 + (beside ? st.nblk : 0), 1}});
                if (!beside) st.nblk--, launch(c, "A2a gat|scan", 256, jobs(gr, 1, ScanT<SPL, 2>{st}, st.nblk), (double)std::min(cap, pos + 1) / NG * KvF<RAW>::ixb, 0, {{"gather", 0, 1}, {"scan", 1, st.nblk}});
            } else if (c.split) {                                          // the scores and the queries of the other cards come in beside each other
                auto in = sj.in;
                const int s4 = scan ? (split_scan(c, cap) / 8 + T1 / 32 - 1) / (T1 / 32) : 0, sn = in.nblk = scan ? in.blocks(1, split_words(c, cap), T1) : 0, b4 = b3 + q3 + i3 + !scan + 1;
                launch(c, "A1 qkv>scan|rd>gat", T1, jobs(dep(BfRow{rd}, nullptr, 0, cR), n3, dep(gat, cR, n3, nullptr), 1, dep(BfRow{gdb}, nullptr, 0, cX), d3, dep(Q{g1}, nullptr, 0, cX), q3, dep(IQ{giq}, nullptr, 0, cX), i3,
                       Dep<Nop>{{}, nullptr, cX, c.ctl, 0, (unsigned)iq3}, scan ? 0 : 1, Dep<Nop>{{}, nullptr, cI, c.ctl, 0}, 1, dep(Scan<RAW, false, SPL>{sj.sc}, cX, d3 + q3 + iq3, nullptr), s4, dep(sj.qa, cX, d3 + q3 + iq3, nullptr), QAll::blocks(T1), in, sn),
                       l.gdp.bytes() + l.db.bytes() + l.rd.bytes() + (scan ? l.iq.bytes() + (double)std::min(cap, pos + 1) / NG * KvF<RAW>::ixb * R : 0), n3, {{"rd", 0, n3}, {"gather", n3, 1}, {"qkv", b3, q3 + i3}, {"scan", b4, s4}, {"q all", b4 + s4, 1}, {"scores in", b4 + s4 + 1, sn}});
            } else launch(c, "A1 qkv>scan|rd>gat", T1, jobs(dep(BfRow{rd}, nullptr, 0, cR), n3, dep(gat, cR, n3, nullptr), 1, dep(BfRow{gdb}, nullptr, 0, cX), d3, dep(Q{g1}, nullptr, 0, cX), q3, dep(IQ{giq}, nullptr, 0, cX), i3, dep(sc, cX, d3 + q3 + i3, nullptr), s3,
                   Dep<Nop>{{}, nullptr, cX, c.ctl, 0, (unsigned)iq3}, scan ? 0 : 1),
                   l.gdp.bytes() + l.db.bytes() + l.rd.bytes() + (scan ? l.iq.bytes() + (double)std::min(cap, pos + 1) * KvF<RAW>::ixb * R : 0), n3, {{"rd", 0, n3}, {"gather", n3, 1}, {"qkv", b3, q3 + i3}, {"scan", b3 + q3 + i3, s3}});
            const int T = 128, nsel = scan ? (cap + 4095) / 4096 : 0;
            const Select sl{{c.isc, c.sel, c.selg, c.ctl, cap, nsel, cfg.topk, b, cnt(c)}};
            const KvPut<RAW> put{{l.kv, l.ik, c.y, c.ydb, l.kw, l.kb, c.ctl, nh, c.pages()}};
            using E1 = Tc<F4, 3, 1, E_ACT>; using E2 = Col<F4, 4, 4>; using W = Tc<F8, WOM_CH, 2, E_RAW>;
            const int ne1 = grid<E1>(e1.rows, T), ne2 = E2::blocks(LAT, 0, TOPK), nwo = grid<W>(H, T), nl = LatAr::threads / T;
            const int nb1 = nsel > 1 ? c.spread(82) : ne1;                           // a selection over several blocks waits on many trips to memory: keep the queue short
            const int nsg = tc ? SelectG<SPL>::blocks(split_scan(c, cap)) : 0;
            Need nd = sj.need;
            nd.nb = 16;
            const int nn = c.ram ? nd.nb : 0;
            if (tc) launch<KEEP ? 128 : 0, KEEP ? 4 : 0>(c, "A2b sel>need|kv|e1", T, jobs(dep(sj.sg, nullptr, 0, cD), nsg, Dep<Nop>{{}, nullptr, cD, c.ctl, 0, (unsigned)(SEL_NB - 1 - nsg)}, 1, dep(sj.put, nullptr, 0, cD), 1, dep(nd, cD, SEL_NB, nullptr), nn, Lp<E1>{{e1}, ne1, nb1}, nb1), be1, -1,
                            {{"select", 0, nsg}, {"kv", nsg + 1, 1}, {"need", nsg + 2, nn}, {"e1", nsg + 2 + nn, nb1}}, nsg);
            else if (c.split) launch(c, "A2 sel|e1", T, jobs(dep(sl, nullptr, 0, cD), nsel, Dep<Nop>{{}, nullptr, cD, c.ctl, 0, (unsigned)(SEL_NB - nsel)}, 1, sj.put, 1, dep(sj.own, cD, SEL_NB, nullptr), scan || c.ram ? 1 : 0, Lp<E1>{{e1}, ne1, nb1}, nb1), be1, -1,
                                {{"select", 0, nsel}, {"kv", nsel + 1, 1}, {"own", nsel + 2, scan}, {"e1", nsel + 2 + scan, nb1}}, nsel);
            else launch(c, "A2 sel|e1", T, jobs(sl, nsel, put, 1, Lp<E1>{{e1}, ne1, nb1}, nb1), be1, -1, {{"select", 0, nsel}, {"kv", nsel, 1}, {"e1", nsel + 1, nb1}}, nsel);
            if (c.split && c.ram && !tc) launch(c, "A2n need", 256, jobs(sj.need, Need::NB), 0);   // K/V in host memory: the selected rows into the cache
            const AttnP ap{l.kv, scan ? c.sel : nullptr, c.y, c.part, c.xo, c.ctl, nh, cfg.topk, fq, c.pages(), bad_at(b, 1)};
            constexpr int na3 = NGRP * Attn<RAW>::blocks;                     // all rows on one card at worst
            if (c.split) launch(c, "A3 attn>mrg|e2", T, jobs(dep(sj.attn(na3), nullptr, 0, cM), na3, dep(sj.mg, cM, na3, nullptr), sj.mg.blocks, E2{e2, TOPK}, ne2, dep(pf(l.wo.p), cM, na3, nullptr), np), (double)std::min(cfg.topk, pos + 1) * KvF<RAW>::kvb * R + be2, -1,
                                {{"attn", 0, na3}, {"merge", na3, sj.mg.blocks}, {"e2", na3 + sj.mg.blocks, ne2}});
            else launch(c, "A3 attn>mrg|e2", T, jobs(dep(Attn<RAW>{ap}, nullptr, 0, cM), Attn<RAW>::blocks, dep(Merge{ap}, cM, Attn<RAW>::blocks, nullptr), Merge::blocks, E2{e2, TOPK}, ne2), (double)std::min(cfg.topk, pos + 1) * KvF<RAW>::kvb * R + be2, -1,
                   {{"attn", 0, 64}, {"merge", 64, 24}, {"e2", 88, ne2}});
            launch(c, "A45 wo>ar|lat_ar|pf", T, jobs(dep(W{gwo}, nullptr, 0, cW), nwo, lat, nl, dep(Ar{amix}, cW, nwo, nullptr), na, dep(pf(l.s1.p), cW, nwo, nullptr), np), l.wo.bytes(), nwo + nl, {{"wo", 0, nwo}, {"ar", nwo + nl, na}});
        };
        split_pick(c, mqa);
    }

    // ---- shared expert and latent up, or the dense FFN
    if (!k.ffn) return;
    ArP affn = ar(c, 2 * b + 1, c.psh, E ? c.pup : nullptr, &l.wffn, nmix, nsc, nln);
    using S2 = W2Shared; using D2 = W2Dense;
    if (E) {
        using S1 = Tc<F8, 2, 6, E_ACT, IN_RMS>; using U = BfG<M5_UPG>;
        const int T = 192, n1 = grid<S1>(Er, T), n2 = S2::blocks(H, s2.nb, 0), nu = grid<U>(H, T), nl = k.mqa ? 0 : (LatAr::threads + T - 1) / T, nb = n1 + nl;
        affn.np = S2::parts_of(s2.nb);
        unsigned* cP = sig();                                              // cP: a counter per 32 rows of w1 (CPS slots)
        for (int i = 1; i < CPS; i++) sig();
        unsigned* cL = sig();
        MCHECK(ns <= SIGB, "block %d: %d slots of counters, a block has %d", b, ns, SIGB);
        s2.ctl = c.ctl;
        const S2 sh2{s2, affn.np, cP, 2 * R};
        // M + E: the latents are summed beside w1; * + E: in the launch before
        launch(c, "H4 sh1>sh2|up>ar|pf", T, jobs(dep(lat, nullptr, 0, cL), nl, DepBy<S1>{{s1}, cP, 2}, n1, dep(U{up}, k.mqa ? nullptr : cL, nl, cF), nu, dep(sh2, nullptr, 0, cF), n2, dep(Ar{affn}, cF, n2 + nu, nullptr), na, dep(pf(nw), cF, n2 + nu, nullptr), np),
               l.s1.bytes() + l.s2.bytes() + l.up.bytes(), k.mqa ? nb + nu + n2 : 0, {{"lat_ar", 0, nl}, {"sh1", nl, n1}, {"up", nb, nu}, {"sh2", nb + nu, n2}, {"ar", nb + nu + n2, na}, {"pf", nb + nu + n2 + na, np}});
    } else {
        using D1 = Tc<F8, 1, 12, E_ACT, IN_RMS>;
        s2.rows = H, s2.nb = DFR / 32;
        const int n2 = D2::blocks(H, s2.nb, 0);
        affn.np = D2::parts_of(s2.nb);
        launch(c, "D1 ffn1", 384, jobs(D1{s1}, grid<D1>(DFR, 384)), l.s1.bytes());
        launch(c, "D23 ffn2>ar|pf", 256, jobs(dep(D2{s2, D2::parts_of(s2.nb)}, nullptr, 0, cF), n2, dep(Ar{affn}, cF, n2, nullptr), na, dep(pf(nw), cF, n2, nullptr), np), l.s2.bytes(), n2,
               {{"ffn2", 0, n2}, {"ar", n2, na}});
    }
}

void Engine::Impl::launch_end(Card& c) {
    const int nh = c.spread(164, HWARPS / 4), nf = c.spread(82, HWARPS / 4);   // every warp strides over the whole matrix: all blocks end together
    unsigned *cH = c.sig + 40 * SIGB * 32, *cT = cH + 32, *cF = cT + 32;
    GemvP h{};
    h.w = c.head4, h.x = c.x1, h.xr = RS, h.y = c.best, h.yr = HWARPS, h.rows = VR[c.r], h.ust = nh * 4;
    h.nr = c.nr;
    if (c.mr && c.nr > 16) launch(c, "E1 head", 128, jobs(ScreenR<MAXR / 8>{h, c.ub}, nh), (double)VR[c.r] / 4 * HT4);
    else if (c.mr && c.nr > 8) launch(c, "E1 head", 128, jobs(ScreenR<2>{h, c.ub}, nh), (double)VR[c.r] / 4 * HT4);
    else if (c.mr) launch(c, "E1 head", 128, jobs(ScreenR<>{h, c.ub}, nh), (double)VR[c.r] / 4 * HT4);
    else launch(c, "E1 head", 128, jobs(Screen{h, c.ub}, nh), (double)VR[c.r] / 4 * HT4);
    HeadP p{};
    for (int g = 0; g < NG; g++) p.e.wr[g] = this->c[g].recv + RB3;
    p.e.rd = c.recv + RB3, p.e.ctl = c.ctl, p.e.cnt = cnt(c), p.e.rank = c.r;
    p.best = c.best, p.ub = c.ub, p.base = VR0[c.r], p.rows = VR[c.r], p.ncand = nf, p.head = c.head.p, p.x = c.x1, p.sc = c.cand, p.top = c.top, p.full = c.full, p.ctl = c.ctl;
    p.forced = c.forced, p.fstr = c.fstr, p.out = c.r == 0 ? out : nullptr, p.outn = OUTN, p.outr = c.r == 0 ? outr : nullptr;
    const int n = Rescore::blocks * c.nr, t = Rescore::blocks;
    if (c.smp) {
        SmpP q{p, c.ss1, c.nz, c.thr, c.win, c.cs, c.ab, c.r == 0 ? outt : nullptr};
        unsigned *cW = cF + 32, *cA = cW + 32;
        launch(c, "S2 top", 128, jobs(Dep<SRescore>{{q}, nullptr, cH, c.ctl, 0}, t, Dep<SNoise>{{q}, nullptr, cH, c.ctl, 0}, NZB, Dep<STop>{{q}, cH, nullptr, c.ctl, (t + NZB) * c.nr}, 1), (NCAND + NZW) * 6144.0 * c.nr);
        launch(c, "S3 pick", 128, jobs(Dep<SCand>{{q}, nullptr, cF, c.ctl, 0}, nf, Dep<SWin>{{q}, cF, cW, c.ctl, nf * c.nr}, 1, Dep<SAbove>{{q}, cW, cA, c.ctl, c.nr}, ABB, Dep<SEnd>{{q}, cA, nullptr, c.ctl, ABB * c.nr}, 1), NCAND * 6144.0 * c.nr);
        return;
    }
    launch(c, "E2 finish", 128, jobs(Dep<Rescore>{{p}, nullptr, cH, c.ctl, 0}, t, Dep<Top>{{p}, cH, cT, c.ctl, n}, 1, Dep<Cand>{{p}, cT, cF, c.ctl, c.nr}, nf, Dep<Finish>{{p}, cF, nullptr, c.ctl, nf * c.nr}, 1),
           NCAND * 6144.0 * c.nr, t + 1 + nf, {{"rescore", 0, t}, {"top", t, 1}, {"cand", t + 1, nf}, {"finish", t + 1 + nf, 1}});
}
