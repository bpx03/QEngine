// Steps with several rows: the launches of a block (the same stages as step_launch.cuh, the jobs of kernels/step_gemv_rows.cuh), step() and commit().
// Piece of engine.cu. Rows come in groups of 8, the columns of an mma; every further group reads the weights again.
// Rules
// - Steps with several rows: Config::seqs states, Config::rows rows at most. step(rows), then commit({sequence, rows that count}). The rows of a sequence are
//   neighbours at consecutive positions, at most 8. Only a first row marked sure enters the recurrent state during the step; later ones wait in Layer::y, ydb. The ring of raw projections, K/V and index keys go by position and need no undo.
// - A step of one row of one sequence runs the one-row kernels if the row is sure: they write the state at once, so a row that can be taken back needs the kernels for several.
// - Their graphs are captured on first use, one per number of rows and context bucket. Their counters start at zero in every step (RowsIn); one counter per dependency, and
//   sig() gives 32 words: a counter array longer than that needs two.
// - The first use of a kernel loads it, and that can wait until the card is idle. Kernels that wait for other cards are launched as captured graphs or from a thread per card.
// - A list of columns (ListP) may be read only after its count shows the tag of the step and layer.
// - Conversations in steps of more than ROWS_FEW rows take the walks over the weights (GdpW, BfW, ColW, UpW). Shared memory is counted for every block of a launch, whatever job it runs: the jobs of a
//   launch share one piece (shared_pool), and what they take is lost for L1.
// - run() continues from what reset, the prefill or run() left, step() from all of them; after step() run() throws until the next reset.
template <int F, int C, int N, int E, int I, int P, int K, int R> struct Gi<TcR<F, C, N, E, I, P, K, R>> { static constexpr int rpu = 16, warps = N; };
template <int G, int B, int U> struct Gi<BfGR<G, B, U>> { static constexpr int rpu = BfGR<G, B, U>::rpu, warps = 1; };
template <int C, int N, int R, int K, int P, int B> struct Gi<TcR2<C, N, R, K, P, B>> { static constexpr int rpu = 16, warps = N; };
template <> struct Gi<BfRowR> { static constexpr int rpu = 1, warps = 1; };
// blocks of nw warps for n pieces of work, a multiple of 4 from most - 16 up to most (72 on 82 SMs), so that the last round is as full as can be
static int walk_blocks(int n, int nw, int most) {
    int best = most;
    double full = 0;
    for (int b = most; b >= std::max(most - 16, 4); b -= 4) { const int w = b * nw; const double f = (double)n / ((n + w - 1) / w * w); if (f > full + 1e-9) full = f, best = b; }
    return best;
}

// Set while a draft pass over several conversations is captured (batch_capture, PassForms::form bit 4): its rows from host memory (Need) go into the launch of put and routed w1.
// Only launches with Card::pass read it: the main step keeps its launches
static int g_pass_need_fold = 0;
void Engine::Impl::rows_block(Card& c, int b, int cap) {
    static const Write onto{{1.f, 0.f, 0.f}, {1.f, 0.f, 0.f}};   // the MTP layer works on stream 0 alone
    const Block k = c.pass ? Block{0, true, 'E', 0} : blocks[b];
    const Layer& l = c.L[c.pass ? 0 : b];
    const Write &wmix = c.pass ? onto : l.wmix, &wffn = c.pass ? onto : l.wffn;
    const int R = c.nr, r = c.r, Er = ER[r], nh = NHQ[r], fq = cfg.fp8_act, gr = (R + 7) / 8;
    const bool many = R > (c.seqs > 1 && !c.solo ? ROWS_FEW : 8);                       // the walks for many rows
    const bool E = k.ffn == 'E', last = c.pass || b + 1 == (int)blocks.size();
    const Read* nmix = last ? &c.out : &c.L[b + 1].mix;
    const Read* nsc = !last && blocks[b + 1].ffn == 'E' ? &c.L[b + 1].sc : nullptr;
    const bool nln = !last && blocks[b + 1].mqa;
    const char* nw = last ? c.head4 : c.L[b + 1].gdp.p;   // pass: the directions of the draft head
    int ns = 0;
    auto sig = [&] { return c.sig + (b * SIGB + ns++) * 32; };
    auto dep = [&](const auto& j, unsigned* wc, int wn, unsigned* dc) { return Dep<std::decay_t<decltype(j)>>{j, wc, dc, c.ctl, wn}; };   // wn: blocks of all rows
    auto ex = [&](u64 off) { Ex e{}; for (int g = 0; g < NG; g++) e.wr[g] = peer(c, g).recv + off; e.rd = c.recv + off, e.ctl = c.ctl, e.cnt = cnt(c), e.rank = r, e.idx = b, e.slot = b % NSL; return e; };
    const int np = c.spread(82);
    auto pf = [&](const char* m) { return One<Pf>{{m, 3 << 20, np}, 0}; };   // one set of blocks, not one per row: those of further rows would take places for nothing
    unsigned *cR = sig(), *cX = sig(), *cW = sig(), *cM = sig(), *cF = sig(), *cD = sig(), *cP = sig(), *cQ = sig(), *cU = sig();
    unsigned* cE = sig();
    c.le.tag = c.lf.tag = b;
    auto mat = [&](const Mat& m, const void* x, int xr, void* y, int yr, const float* ss, int n) { GemvP g = gemv(m, x, xr, y, yr, ss, n); g.nr = R, g.fq = fq, g.ctl = c.ctl; return g; };
    auto prep = [&](auto t, const GemvP& g, unsigned* xp, unsigned* dc) { decltype(t) q; q.p = {g, xp, c.xs, c.rout}; return dep(q, nullptr, 0, dc); };
    auto rows8 = [&](auto t, const GemvP& g, const unsigned* xp, const unsigned* wc, int wn) { decltype(t) q{}; q.p = g, q.xp = xp, q.xs = c.xs, q.rout = c.rout, q.wc = wc, q.wn = wn; return q; };

    float *y = k.mqa ? c.y : l.y, *ydb = k.mqa ? c.ydb : l.ydb;
    GemvP g1 = mat(l.gdp, c.x1, RS, y, YS, c.ss1, H), gdb = mat(l.db, c.x1, RS, ydb, DBS, c.ss1, H), gwo = mat(l.wo, c.xo, XOS, c.pwo, RS, c.sso, GV);
    g1.hist = l.hist, g1.g = l.g, g1.ss = c.ss(), g1.cw = l.cw, g1.nconv = NCONV;
    GemvP rd{}, e1{}, e2{}, up{}, s1{}, s2{};
    Gather<true> gat{};
    UnionJ<> uni{c.ids, c.un, R};
    uni.kp = keep_of(l.keep);
#ifdef M5_XTAB_ON
    const TabP utb = xtp(c, l, false);
    uni.tb = utb;
    const bool xsw = env_int("M5_SWAP_ROWS", 1) || xlane_step;   // (the lane of a step serves every step form) 1: the exchange also serves steps of several rows (its placer's side: moe_placer.cuh); 0: their w1 job waits for nothing and reads by the table
#endif
    LatAr lat{};
    if (E) {
        rd = mat(l.rd, c.x2, RS, c.yrd, RDS, c.ss2, H);
        e1 = mat(l.ew1, c.lat, LAT, nullptr, 0, nullptr, 1), e2 = mat(l.ew2, nullptr, 0, c.w2p, W2S, nullptr, 1);
        e1.ew = c.ew, e1.rpe = Er, e1.estride = l.ew1.bytes(), e2.estride = l.ew2.bytes();
#ifdef M5_XTAB_ON
        if (xsw) e1.wc = utb.xw; else uni.tb.xw = nullptr, uni.tb.xun = nullptr;
#endif
        up = mat(l.up, c.latn + LATR * r, LAT, c.pup, RS, c.ssl, LAT);
        gat = {{ex(RB1), c.yrd, l.bias, c.lat, c.ids, c.ew, c.kmin, c.kscale}};
        gat.p.hits = (!c.pass && r == 0) ? l.hits : nullptr;
        gat.p.tie = l.tie, gat.p.inv_tie = l.inv_tie;
        lat = LatAr{{ex(RB2), c.w2p, l.lnw, c.latn, c.ssl}};
#ifdef M5_XTAB_ON
        xhostrows(gat.p, c, l);
        if (xsw) lat.xw = utb.xw;                     // the lane of a step: the sum of the ten waits for the second ready word
        if (xlane_step && lat.xw) lat.tin = xtin, lat.tout = xtout;
#endif
    }
    if (k.ffn) s1 = mat(l.s1, c.x1, RS, nullptr, 0, c.ss1, H), s2 = mat(l.s2, nullptr, 0, c.psh, NPS * RS, nullptr, 1), s2.w = l.s2c;
    // the all-reduces start piece by piece: counters per 128 values
    unsigned *rW = sig(), *rF = sig();
    const ArP amix = k.ffn ? ar(c, 2 * b, c.pwo, nullptr, &wmix, &l.ffn, nullptr, false) : ar(c, 2 * b, c.pwo, nullptr, &wmix, nmix, nsc, nln);
    // the first w1 of the FFN finds its inputs converted: behind the all-reduce that makes them, beside the prefetch of its weights
    unsigned* cA = sig();
    Prep<F8, IN_RMS> ps{};
    if (k.ffn) ps.p = {s1, c.xp, c.xs, c.rout};
    const double be = (double)TOPK * R, be1 = be * l.ew1.bytes(), be2 = be * l.ew2.bytes(), bS = 2.0 * R * GHC * GV * GK * 4, bH = 4.0 * 4 * 2 * NCONV * R;   // be: no expert shared

    if (!k.mqa) {
        auto gdp = [&](auto fmt, auto g, auto w, auto t1, auto ah) {
            using G = decltype(g); using W = decltype(w);
            const int ug = units<G>(R), uw = units<W>(R), ud = units<BfGR<32, 3, 1>>(R);
            constexpr int F = decltype(fmt)::value, T1 = decltype(t1)::value;
            using Db = BfGR<32, 3, 1>; using P = Prep<F, IN_RMS>;
            const PfSeq pS{{(const char*)l.S, R <= 8 ? (u64)GHC * GV * GK * 4 : 0, 6}, c.ctl, l.g, c.ss()};   // more than 8 states do not fit into L2 beside the weights
            const int n3 = E ? grid<Db>(l.rd.rows, T1) : 0, d3 = grid<Db>(l.db.rows, T1), ng = grid<G>(l.gdp.rows, T1), np1 = P::blocks(R, 96, T1), T = 128, nwo = grid<W>(H, T);
            const auto pr = prep(P{}, g1, c.xp, cP);
            const auto gg = rows8(G{}, g1, c.xp, cP, np1);
            if (F == I8 && many) if constexpr (F == I8) {       // more than 8 rows: the walk over the tiles
                // a block of the walk holds 48 KB of shared memory and all registers of an SM: the jobs of the router come first
                constexpr int T2 = 256;
                const int nw = c.spread(82), nr = nw, np2 = P::blocks(R, 96, T2), nd2 = grid<Db>(l.db.rows, T2), ns = GdpS::blocks(l.gdp.rows, R, T2), b0 = np2 + (E ? nr + R : 0), b1 = b0 + nw + E;
                const GdpWP gw{g1, c.xp, c.xs, c.rout, c.gpart, cP, np2, nw};
                const auto wk = dep(GdpW<G::RU / 8>{gw}, nullptr, 0, cX);
                const auto su = dep(GdpS{gw}, cX, nw, nullptr);
                if constexpr (G::RU == 16) {
                    // 9 to 16 rows [m5-many-gdp]: the pieces of the walk (a tile of one part) come out even on fewer blocks (3 cards: 1,536 pieces on 64 blocks, three rounds); a block of the walk fills an SM. The decay
                    // rows start first (behind the walk they ended the launch), the router's rows go four at a time (9 to 12 are three equal groups), on 72 blocks: with the decay rows they find a place at once
                    constexpr int PL = GDPW_POOL16;
                    const int nr6 = c.spread(72), n64 = walk_blocks(l.gdp.rows / 16 * 4, T2 / 32, nr6 / 4 * 4), q0 = np2 + nd2 * ud, q1 = q0 + (E ? nr6 + R : 0);
                    const GdpWP g6{g1, c.xp, c.xs, c.rout, c.gpart, cP, np2, n64};
                    const auto w6 = dep(GdpW<2, PL>{g6}, nullptr, 0, cX);
                    const auto s6 = dep(GdpS{g6}, cX, n64, nullptr);
                    if (E) launch(c, "H1 gdp|rd>gat", T2, jobs(pr, np2, Db{gdb}, nd2, dep(BfW<4, PL>{rd, nr6}, nullptr, 0, cR), nr6, dep(Gather<true, PL>{gat.p}, cR, nr6, cU), 1, w6, n64, dep(UnionJ<PL>{c.ids, c.un, R, keep_of(l.keep) M5_TAB_INIT(uni.tb)}, cU, R, nullptr), 1, s6, ns), l.gdp.bytes() + l.db.bytes() + l.rd.bytes() + bH, q0 + nr6,
                                  {{"prep", 0, np2}, {"db", np2, nd2 * ud}, {"rd", q0, nr6}, {"gather", q0 + nr6, R}, {"gdp", q1, n64}, {"union", q1 + n64, 1}, {"sum", q1 + n64 + 1, ns}});
                    else launch(c, "Q1 gdp", T2, jobs(pr, np2, Db{gdb}, nd2, w6, n64, s6, ns), l.gdp.bytes() + l.db.bytes() + bH, -1, {{"prep", 0, np2}, {"db", np2, nd2 * ud}, {"gdp", q0, n64}, {"sum", q0 + n64, ns}});
                } else {
                const Gather<true, GDPW_POOL> gt{gat.p};
                if (E) launch(c, "H1 gdp|rd>gat", T2, jobs(pr, np2, dep(BfW<>{rd, nr}, nullptr, 0, cR), nr, dep(gt, cR, nr, cU), 1, wk, nw, dep(UnionJ<GDPW_POOL>{c.ids, c.un, R, keep_of(l.keep) M5_TAB_INIT(uni.tb)}, cU, R, nullptr), 1, Db{gdb}, nd2, su, ns), l.gdp.bytes() + l.db.bytes() + l.rd.bytes() + bH, np2 + nr,
                              {{"prep", 0, np2}, {"rd", np2, nr}, {"gather", np2 + nr, R}, {"gdp", b0, nw}, {"union", b0 + nw, 1}, {"db", b1, nd2 * ud}, {"sum", b1 + nd2 * ud, ns}});
                else launch(c, "Q1 gdp", T2, jobs(pr, np2, wk, nw, Db{gdb}, nd2, su, ns), l.gdp.bytes() + l.db.bytes() + bH, -1, {{"prep", 0, np2}, {"gdp", np2, nw}, {"db", b1, nd2 * ud}, {"sum", b1 + nd2 * ud, ns}});
                }
            }
            // 4 to 8 rows [m5-prod-walk]: the projections as a walk on 128 blocks that stay, three tiles each, the next tile's chunks on their way (TcRW). At 2 and 3 rows it is level (
            // to E9). Only where the tiles come out even on its blocks (3 cards) and on 82 SMs, where it was measured: 164 places, two blocks an SM; the jobs in front (with experts at 8 rows about 196
            // blocks) give theirs on, and every job waits only for jobs before it
            constexpr int WALK = 128;
            static const bool walk_on = !getenv("M5_TURNS") || atoi(getenv("M5_TURNS"));   // 0: the GDP projections of 4 to 8 rows by TcR, as in 2.6.2
            auto wgo = [&] {
                if constexpr (F == I8) {
                    TcRW<I8, 3, 4, E_CONV> gw{};
                    gw.p = g1, gw.xp = c.xp, gw.xs = c.xs, gw.rout = c.rout, gw.wc = cP, gw.wn = np1, gw.nblk = WALK;
                    if (E) launch(c, "H1 gdp|rd>gat", T1, jobs(pr, np1, dep(Db{rd}, nullptr, 0, cR), n3, dep(gat, cR, n3 * ud, cU), 1, dep(uni, cU, R, nullptr), 1, pS, 6, Db{gdb}, d3, gw, WALK), l.gdp.bytes() + l.db.bytes() + l.rd.bytes() + bH, np1 + n3 * ud,
                                  {{"prep", 0, np1}, {"rd", np1, n3 * ud}, {"gather", np1 + n3 * ud, R}, {"union", np1 + n3 * ud + R, 1}, {"db", np1 + n3 * ud + 7 * R + 1, d3 * ud}, {"gdp", np1 + n3 * ud + R + 1 + 6 * R + d3 * ud, WALK}});
                    else launch(c, "Q1 gdp", T1, jobs(pr, np1, pS, 6, Db{gdb}, d3, gw, WALK), l.gdp.bytes() + l.db.bytes() + bH, -1, {{"prep", 0, np1}, {"db", np1 + 6 * R, d3 * ud}, {"gdp", np1 + 6 * R + d3 * ud, WALK}});
                }
            };
            if (F == I8 && many) {}
            else if (walk_on && F == I8 && R >= 4 && l.gdp.rows % (16 * WALK) == 0 && c.sm >= 82) wgo();
            else if (E) launch(c, "H1 gdp|rd>gat", T1, jobs(pr, np1, dep(Db{rd}, nullptr, 0, cR), n3, dep(gat, cR, n3 * ud, cU), 1, dep(uni, cU, R, nullptr), 1, pS, 6, Db{gdb}, d3, gg, ng), l.gdp.bytes() + l.db.bytes() + l.rd.bytes() + bH, np1 + n3 * ud,
                          {{"prep", 0, np1}, {"rd", np1, n3 * ud}, {"gather", np1 + n3 * ud, R}, {"union", np1 + n3 * ud + R, 1}, {"db", np1 + n3 * ud + 7 * R + 1, d3 * ud}, {"gdp", np1 + n3 * ud + R + 1 + 6 * R + d3 * ud, ng * ug}});
            else launch(c, "Q1 gdp", T1, jobs(pr, np1, pS, 6, Db{gdb}, d3, gg, ng), l.gdp.bytes() + l.db.bytes() + bH, -1, {{"prep", 0, np1}, {"db", np1 + 6 * R, d3 * ud}, {"gdp", np1 + 6 * R + d3 * ud, ng * ug}});
            const One<Pf> pw{{l.wo.p, l.wo.bytes(), 32}, 0};
            const DeltaP dp{l.S, y, ydb, l.ea, l.dt, l.onw, c.xo, c.sso, c.ctl, l.g, c.ss()};
            constexpr int NXF = ng_pick(216, 216, 216, 2 * TOPK * EPC / 4);
            const int npf = k.ffn ? Prep<F8, IN_RMS>::blocks(R, 96, T) : 0, nar = ArR::blocks(R, T), nx = !E ? 0 : gr == 2 ? c.spread(246) : many ? c.spread(164) : NXF;
            // the experts' w1 runs through the whole launch on blocks of its own and comes first; their w2 is in the next one. NXF, 216 blocks: a warp each for the 43 pieces of 10 experts of 2 rows (4 cards:
            // 32 pieces, 160 blocks), two rounds for 4 rows.
            // 9 to 16 rows: 3 blocks of w1 an SM, which take their pieces from a counter; the chain behind it has the fourth place: the launch is held to 4 [m5-many-w1wide]
            auto mix = [&](const auto& dj, int nj, int nd) {   // dj: the delta rule, nj blocks of a unit of rows, nd in all
                auto wj = rows8(W{}, gwo, nullptr, cD, nd);
                wj.rc = rW;
                const int nm = nx + nd + 32, n1 = nm + nwo * uw;
                const auto dd = dep(dj, nullptr, 0, cD);
                const auto dw = dep(wj, nullptr, 0, cW);
                const auto da = dep(ArR{amix, R, rW, 8 * uw}, nullptr, 0, cA);
                const auto jp = dep(ps, cA, nar, nullptr);
                const auto jf = dep(pf(k.ffn ? l.s1.p : nw), cW, nwo * uw, nullptr);
                const auto je = [&] {
                    if constexpr (G::RU != 16) return ExS<true, 8, decltype(ah)::value>{e1, c.un, c.le, nx};
                    else { GemvP q = e1; q.y = cM; return ExS<true, 8, 1, true>{q, c.un, c.le, nx}; }   // cM: free in a block without attention
                }();
                const std::vector<Sub> ps_{{"e1", 0, nx}, {"delta", nx, nd}, {"wo", nm, nwo * uw}, {"ar", n1, nar}, {"prep", n1 + nar, npf}, {"pf", n1 + nar + npf, np}};
                if constexpr (std::is_same_v<std::decay_t<decltype(dj)>, DeltaR> && G::RU == 16) launch<128, 4>(c, "H2 e1|delta>wo>ar|pf", T, jobs(je, nx, dd, nj, pw, 32, dw, nwo, da, nar, jp, npf, jf, np), bS + be1 + l.wo.bytes(), n1, ps_);
                else if constexpr (std::is_same_v<std::decay_t<decltype(dj)>, DeltaR>) launch<KEEP && G::RU == 8 ? 128 : 0, KEEP && G::RU == 8 ? 4 : 0>(c, "H2 e1|delta>wo>ar|pf", T, jobs(je, nx, dd, nj, pw, 32, dw, nwo, da, nar, jp, npf, jf, np), bS + be1 + l.wo.bytes(), n1, ps_);
                else if (E) { if constexpr (G::RU == 8) launch<128, 4>(c, "H2 e1|delta>wo>ar|pf", T, jobs(je, nx, dd, nj, pw, 32, dw, nwo, da, nar, jp, npf, jf, np), bS + be1 + l.wo.bytes(), n1, ps_); }   // (DeltaR above 3 rows)
                else launch<128, 4>(c, "Q2 delta>wo>ar|pf", T, jobs(dd, nj, pw, 32, dw, nwo, da, nar, jp, npf, jf, np), bS + l.wo.bytes(), n1, ps_);
            };
            // beside the experts of 4 rows and more its blocks would take the places of w1
            const int d16 = Delta16<true>::blocks(T) * (c.solo || c.seqs == 1 ? 1 : R);   // one conversation: only row 0 is a first row
            if (E && R > 3) mix(DeltaR{dp, c.ctl, R}, DeltaR::blocks, DeltaR::blocks * R);
            else if constexpr (G::RU == 16) mix(DeltaRF{dp, c.ctl, R}, DeltaRF::blocks, DeltaRF::blocks * R);
            else mix(Delta16<true>{dp, R}, d16, d16);
        };
        // more than 8 rows: a block takes all groups of 8 on one read of the weights
        auto pick = [&](auto G) {
            constexpr int g = decltype(G)::value;
            if (cfg.gdp8) gdp(std::integral_constant<int, I8>{}, TcR<I8, 3, 4, E_CONV, IN_RMS, 3, 2, g>{}, TcR<I8, WOR_CH, WOR_NW, E_RAW, IN_HEAD, 1, 2, g>{}, std::integral_constant<int, 128>{}, std::integral_constant<int, g == 1 ? 1 : 2>{});
            else gdp(std::integral_constant<int, BF>{}, TcR<BF, 1, 12, E_CONV, IN_RMS, 1, 2, g>{}, TcR<BF, WOR_CH, WOR_NW, E_RAW, IN_HEAD, 1, 2, g>{}, std::integral_constant<int, 384>{}, std::integral_constant<int, g == 1 ? 1 : 2>{});
        };
        if (gr > 2) pick(std::integral_constant<int, 4>{});
        else if (gr > 1) pick(std::integral_constant<int, 2>{});
        else pick(std::integral_constant<int, 1>{});
    } else {
        auto mqa = [&](auto raw, auto spl, auto GN) {
            constexpr bool RAW = decltype(raw)::value;
            constexpr int SPL = decltype(spl)::value;
            constexpr int gn = decltype(GN)::value;
            constexpr int T1 = gn == 1 ? 192 : 384;            // of A1. Up to 8 rows two blocks of 192 threads fit on an SM where one of 384 did: a block that waits for its inputs holds half as much
            using Q = std::conditional_t<gn == 1, TcR<F8, 2, 6, E_RAW, IN_RMS, 1>, TcR<F8, 1, 12, E_RAW, IN_RMS, 1, 2, gn>>;
            const bool scan = cap > cfg.topk && !c.lastk, own = cap > cfg.topk || c.ram;   // own: the attention reads a list of rows
            const float* yq = c.y + nh * 256 + 512;
            GemvP giq = mat(l.iq, c.x1, RS, (void*)yq, YS, c.ss1, H);
            giq.lnw = l.qw, giq.lnb = l.qb;
            const int sb = std::min(cap / 32 * R, c.spread(328));
            const ScanW<RAW> sc{{l.ik, yq, c.ydb, l.kw, l.kb, c.ctl, c.isc, fq, c.pages(), cap}, R, sb};
            const int n3 = grid<BfRowR>(l.rd.rows, T1), d3 = grid<BfRowR>(l.db.rows, T1), q3 = grid<Q>(l.gdp.rows, T1), np1 = Prep<F8, IN_RMS>::blocks(R, 96, T1), np2 = scan ? np1 : 0;
            const int i3 = scan ? grid<Q>(512, T1) : 0, b3 = np1 + np2 + n3 * gr + R + 1 + d3 * gr;
            const SplitJobs<RAW, SPL> sj = c.split ? split_jobs<RAW, SPL>(c.pass ? mb : this->c, c, this->c[r], l, nh, cap, cfg, cnt(c), c.pass ? 251 : b, -1, bad_at(b, 1)) : SplitJobs<RAW, SPL>{};
            unsigned* cS = cD + 8;                           // cD is free here: cD the queries, cS the selection
            const bool tc = scan && topk_on(c), beside = cap <= SCAN_BESIDE && R <= 8;   // the new keys go into the index first: the scan reads them there
            const int nsb = tc && beside ? c.spread(SCAN_NB) * (384 / T1) : 0;
            const int ngs = tc && !beside ? 0 : 1;           // 0: A1 sends the router's words, the scan's launch takes them in and makes the lists of experts: the chain would end A1 on its own (5 us)
            auto gs = gat, gr2 = gat; gs.part = ngs ? 0 : 1, gr2.part = 2;
            const auto scb = [&] { if constexpr (gn > 1) return Nop{}; else { ScanT<SPL, 8> t{sj.st}; t.p.nblk = c.spread(SCAN_NB) * (384 / T1); return t; } }();   // (more than 8 rows: no shared memory left for it)
            if (tc) launch(c, "A1 qkv>scan|rd>gat", T1, jobs(prep(Prep<F8, IN_RMS>{}, g1, c.xp, cP), np1, prep(Prep<F8, IN_LN>{}, giq, c.xq, cQ), np2, dep(BfRowR{rd}, nullptr, 0, cR), n3, dep(gs, cR, n3 * gr, ngs ? cU : nullptr), 1, dep(uni, cU, R, nullptr), ngs, dep(BfRowR{gdb}, nullptr, 0, cX + 16), d3, dep(sj.ix, cX + 16, d3 * gr, cX + 17), 1,
                   dep(rows8(Q{}, g1, c.xp, cP, np1), nullptr, 0, cD), q3, dep(rows8(Q{}, giq, c.xq, cQ, np2), nullptr, 0, cX + 17), i3, dep(scb, cX + 17, R + i3 * units<Q>(R), nullptr), nsb, dep(sj.qa, cD, q3 * units<Q>(R), nullptr), QAll::blocks(T1)),
                   l.gdp.bytes() + l.db.bytes() + l.rd.bytes() + (scan ? l.iq.bytes() : 0), np1 + np2 + n3 * gr,
                   {{"prep", 0, np1 + np2}, {"rd", np1 + np2, n3 * gr}, {"gather", np1 + np2 + n3 * gr, R}, {"qkv", b3 - 1 + ngs + R, (q3 + i3) * units<Q>(R)}, {"scan", b3 - 1 + ngs + R + (q3 + i3) * units<Q>(R), nsb}, {"q all", b3 - 1 + ngs + R + (q3 + i3) * units<Q>(R) + nsb, R * QAll::blocks(T1)}});
            else if (c.split) launch(c, "A1 qkv|rd>gat", T1, jobs(prep(Prep<F8, IN_RMS>{}, g1, c.xp, cP), np1, prep(Prep<F8, IN_LN>{}, giq, c.xq, cQ), np2, dep(BfRowR{rd}, nullptr, 0, cR), n3, dep(gat, cR, n3 * gr, cU), 1, dep(uni, cU, R, nullptr), 1, BfRowR{gdb}, d3,
                   dep(rows8(Q{}, g1, c.xp, cP, np1), nullptr, 0, cD), q3, rows8(Q{}, giq, c.xq, cQ, np2), i3, dep(sj.qa, cD, q3 * units<Q>(R), nullptr), QAll::blocks(T1)),
                   l.gdp.bytes() + l.db.bytes() + l.rd.bytes() + (scan ? l.iq.bytes() : 0), np1 + np2 + n3 * gr,
                   {{"prep", 0, np1 + np2}, {"rd", np1 + np2, n3 * gr}, {"gather", np1 + np2 + n3 * gr, R}, {"qkv", b3, (q3 + i3) * units<Q>(R)}, {"q all", b3 + (q3 + i3) * units<Q>(R), R * QAll::blocks(T1)}});
            else launch(c, "A1 qkv|rd>gat", T1, jobs(prep(Prep<F8, IN_RMS>{}, g1, c.xp, cP), np1, prep(Prep<F8, IN_LN>{}, giq, c.xq, cQ), np2, dep(BfRowR{rd}, nullptr, 0, cR), n3, dep(gat, cR, n3 * gr, cU), 1, dep(uni, cU, R, nullptr), 1, BfRowR{gdb}, d3,
                   rows8(Q{}, g1, c.xp, cP, np1), q3, rows8(Q{}, giq, c.xq, cQ, np2), i3),
                   l.gdp.bytes() + l.db.bytes() + l.rd.bytes() + (scan ? l.iq.bytes() : 0), np1 + np2 + n3 * gr,
                   {{"prep", 0, np1 + np2}, {"rd", np1 + np2, n3 * gr}, {"gather", np1 + np2 + n3 * gr, R}, {"qkv", b3, (q3 + i3) * units<Q>(R)}});
            // w1 of the experts fills the next launch: the chain scores > selection hides behind it
            const int T = 128, nsel = scan ? (cap + 4095) / 4096 : 0, s3 = scan ? sb : 0;
            const Select sl{{c.isc, c.sel, c.selg, c.ctl, cap, nsel, cfg.topk, b, cnt(c)}};
            const KvPut<RAW> put{{l.kv, l.ik, c.y, c.ydb, l.kw, l.kb, c.ctl, nh, c.pages()}};
            using E2 = ColL<F4, 4, 4>; using W = TcR<F8, WOM_CH, 2, E_RAW, IN_RAW>;
            const int uw = units<W>(R), ne2 = E2::blocks(LAT, R, 0), nwo = grid<W>(H, T), nar = ArR::blocks(R, T), npf = Prep<F8, IN_RMS>::blocks(R, 96, T);
            const int nb1 = c.spread(many ? 164 : R <= 2 ? 82 : 123);   // beside the selection, which waits for one trip to memory after the other: the fetch of its rows ends the launch, not w1
            bool need_in = false;                             // Need ran in the launch of put
            if (c.split) {
                const int s4 = scan ? std::min((c.km->even ? cap / KVRND : split_scan(c, cap) / 32) * R + 1, c.spread(328)) : 0, sn = scan ? sj.in.blocks(R, split_words(c, cap), T) : 0;
                auto in = sj.in;
                in.nblk = sn;
                const auto sw = dep(ScanW<RAW, SPL>{sj.sc, R, s4}, nullptr, 0, cX);
                const auto si = dep(in, nullptr, 0, cX);
                const auto se = dep(sl, cX, s4 + sn, cS);
                const auto ow = dep(sj.own, cS, nsel * R, nullptr);
                const double by = be1 + (scan ? (double)std::min(cap, pos + 1) / NG * KvF<RAW>::ixb * R : 0);
                const ExS<false, 4, 2> em{e1, c.un, c.le, nb1};
                const ExS<false, 4> ef{e1, c.un, c.le, nb1};
                auto apart = [&] {                        // the selection in a launch of its own: same jobs, order and counters
                    if (many) launch(c, "A2a e1|scan", T, jobs(em, nb1, sw, s4, si, sn), by, -1, {{"e1", 0, nb1}, {"scan", nb1, s4}, {"scores in", nb1 + s4, sn}});
                    else launch(c, "A2a scan", T, jobs(sw, s4, si, sn), by - be1, -1, {{"scan", 0, s4}, {"scores in", s4, sn}});
                    launch(c, "A2b sel", T, jobs(se, nsel), 0, -1, {{"select", 0, nsel * R}}, nsel);
                    if (many) launch(c, "A2c kv", T, jobs(sj.put, 1, ow, 1), 0);
                    else launch(c, "A2c kv|e1", T, jobs(sj.put, 1, ow, 1, ef, nb1), be1, -1, {{"e1", 2 * R, nb1}});
                };
                if (tc) {
                    Need nd = sj.need;
                    nd.nb = 8;
                    const auto need = dep(nd, cS, (SelectG<SPL>::blocks(split_scan(c, cap)) + 1) * R, nullptr);
                    const auto sg = dep(sj.sg, nullptr, 0, cS);
                    const auto pt = dep(sj.put, nullptr, 0, cS);
                    const int nn = c.ram ? nd.nb : 0;
                    const int nl = SelectG<SPL>::blocks(split_scan(c, cap));
                    if (nsb) {}
                    else {
                        ScanTP st = sj.st;
                        st.nblk = std::max(st.nblk - R - 1, 1);   // two blocks an SM
                        const auto scan1 = [&](auto s) { launch(c, "A2a gat>un|scan", 256, jobs(dep(gr2, nullptr, 0, cU), 1, dep(uni, cU, R, nullptr), 1, s, st.nblk), by - be1, 0, {{"gather", 0, R}, {"union", R, 1}, {"scan", R + 1, st.nblk}}); };
                        if (R > 8) scan1(ScanT<SPL, MAXR>{st}); else scan1(ScanT<SPL, 8>{st});
                    }
                    if (gr == 2) {                        // w1 from a counter: its blocks that wait behind the selection's take what is left
                        GemvP q = e1; q.y = cX + 24;      // (a word of the line that nobody uses)
                        const int nb2 = c.spread(246);
                        launch(c, "A2b sel|kv|e1", T, jobs(sg, nl, pt, 1, need, nn, ExS<false, 4, 1, true>{q, c.un, c.le, nb2}, nb2), be1, -1, {{"select", 0, nl * R}, {"need", (nl + 1) * R, nn * R}, {"e1", (nl + 1 + nn) * R, nb2}}, nl);
                    } else if (many) launch(c, "A2b sel|kv|e1", T, jobs(sg, nl, pt, 1, need, nn, em, nb1), be1, -1, {{"select", 0, nl * R}, {"need", (nl + 1) * R, nn * R}, {"e1", (nl + 1 + nn) * R, nb1}}, nl);
                    else launch(c, "A2b sel|kv|e1", T, jobs(sg, nl, pt, 1, need, nn, ef, nb1), be1, -1, {{"select", 0, nl * R}, {"need", (nl + 1) * R, nn * R}, {"e1", (nl + 1 + nn) * R, nb1}}, nl);
                } else {
                static const bool prune_on = !getenv("M5_SEL_PRUNE") || atoi(getenv("M5_SEL_PRUNE"));   // 0: all scores travel, as below PRUNE_CAP
                if (scan && prune_on && cap >= PRUNE_CAP) {   // CandP: only the best rows of each card travel
                    const int nl = (split_scan(c, cap) + 4095) / 4096;
                    SelP s1 = sl.p, s2 = sl.p;
                    s1.ids = (int*)sj.cd.own, s1.nb = nl, s1.turn = c.turn, s2.sc = sj.cd.cs, s2.nb = CANDS / 4096, s2.cap = CANDS;
                    static const int ch_set = getenv("M5_SCAN_CH") ? std::max(1, atoi(getenv("M5_SCAN_CH"))) : 0;
                    const ScanW<RAW, SPL, true> sw1{sj.sc, R, s4, ch_set ? ch_set : std::clamp(cap / 16384, 4, 24)};
                    if (many) launch(c, "A2a e1|scan", T, jobs(em, nb1, sw1, s4), by, -1, {{"e1", 0, nb1}, {"scan", nb1, s4}});
                    else launch(c, "A2a scan", T, jobs(sw1, s4), by - be1, -1, {{"scan", 0, s4}});
                    const int nbs = CandSend<SPL>::NB, nbr = CandRecv<SPL>::NB;
                    launch(c, "A2b sel>send|recv", T, jobs(dep(SelectT<1, SPL>{s1}, nullptr, 0, cS), nl, dep(CandSend<SPL>{sj.cd}, cS, nl * R, nullptr), nbs, CandRecv<SPL>{sj.cd}, nbr), 0, -1, {{"select", 0, nl * R}, {"send", nl * R, nbs * R}, {"recv", (nl + nbs) * R, nbr * R}}, nl);
                    launch(c, "A2c merge", T, jobs(CandMerge<SPL>{sj.cd}, CandMerge<SPL>::NB), 0);
                    const auto sf = dep(SelectT<2, SPL>{s2}, nullptr, 0, cS + 8);
                    const auto mp = dep(CandMap{sj.cd}, cS + 8, s2.nb * R, cS + 16);
                    const auto ow2 = dep(sj.own, cS + 16, R, nullptr);
                    if (many) launch(c, "A2d sel>map>own|kv", T, jobs(sf, s2.nb, mp, 1, sj.put, 1, ow2, 1), 0, -1, {}, s2.nb);
                    else launch(c, "A2d sel>map>own|kv|e1", T, jobs(sf, s2.nb, mp, 1, sj.put, 1, ow2, 1, ef, nb1), be1, -1, {}, s2.nb);
#ifdef M5_SELCHK
                    if (!c.pass) {   // both ways, compared (test build)
                        auto sc2 = sj.sc; auto in2 = in; sc2.idx = in2.idx = sj.cd.idx ^ 64;
                        SelP o = sl.p; o.ids = c.sel + (size_t)c.rows * KSEL; o.layer = 62 - (sl.p.layer & 15); 
                        launch(c, "chk scan", T, jobs(ScanW<RAW, SPL>{sc2, R, s4}, s4, in2, sn), 0);
                        launch(c, "chk sel", T, jobs(Select{o}, nsel), 0, -1, {}, nsel);
                        launch(c, "chk cmp", T, jobs(SelCmp{c.sel, o.ids, c.isc, c.ctl, cfg.topk, cap, b, (int*)c.selg + (size_t)c.rows * SEL_G}, 1), 0);
                    }
#endif
                } else if (many) {
                    const auto j = jobs(em, nb1, sw, s4, si, sn, se, nsel, sj.put, 1, ow, own ? 1 : 0);
                    if (sel_fits(c, T, j, nsel)) launch(c, "A2 e1|scan>sel|kv", T, j, by, -1, {{"e1", 0, nb1}, {"scan", nb1, s4}, {"scores in", nb1 + s4, sn}, {"select", nb1 + s4 + sn, nsel * R}});
                    else apart();
                } else if (c.pass && c.ram && g_pass_need_fold && !scan && own) {   // a pass, few rows, no selection: put and the list of rows, then the rows from host memory behind both
                    unsigned* cN = cS;                    // the selection's counter: without a selection nothing else adds to it or waits for it
                    Need nd = sj.need;
                    nd.nb = 8;
                    need_in = true;
                    launch(c, "A2 kv>need|e1", T, jobs(dep(sj.put, nullptr, 0, cN), 1, dep(sj.own, nullptr, 0, cN), 1, dep(nd, cN, 2 * R, nullptr), nd.nb, ef, nb1), by, -1, {{"need", 2 * R, nd.nb * R}, {"e1", (2 + nd.nb) * R, nb1}});
                } else {
                    const auto j = jobs(sw, s4, si, sn, se, nsel, sj.put, 1, ow, own ? 1 : 0, ef, nb1);
                    if (sel_fits(c, T, j, nsel)) launch(c, "A2 scan>sel|kv|e1", T, j, by, -1, {{"scan", 0, s4}, {"scores in", s4, sn}, {"select", s4 + sn, nsel * R}, {"e1", s4 + sn + (nsel + 1 + own) * R, nb1}});
                    else apart();
                }
                }
                if (c.ram && !tc && !need_in) launch(c, "A2n need", 256, jobs(sj.need, Need::NB), 0);
            } else if (many) launch(c, "A2 e1|scan>sel|kv", T, jobs(ExS<false, 4, 2>{e1, c.un, c.le, nb1}, nb1, dep(sc, nullptr, 0, cX), s3, dep(sl, cX, s3, nullptr), nsel, put, 1), be1 + (scan ? (double)std::min(cap, pos + 1) * KvF<RAW>::ixb * R : 0), -1,
                               {{"e1", 0, nb1}, {"scan", nb1, s3}, {"select", nb1 + s3, nsel * R}}, nsel);
            else launch(c, "A2 scan>sel|kv|e1", T, jobs(dep(sc, nullptr, 0, cX), s3, dep(sl, cX, s3, nullptr), nsel, put, 1, ExS<false, 4>{e1, c.un, c.le, nb1}, nb1), be1 + (scan ? (double)std::min(cap, pos + 1) * KvF<RAW>::ixb * R : 0), -1,
                   {{"scan", 0, s3}, {"select", s3, nsel * R}, {"e1", s3 + (nsel + 1) * R, nb1}}, nsel);
            const AttnP ap{l.kv, scan ? c.sel : nullptr, c.y, c.part, c.xo, c.ctl, nh, cfg.topk, fq, c.pages(), bad_at(b, 1)};
            if (c.split) {
                const int ew = many ? c.spread(164) : 0, n0 = std::min(NGRP * Attn<RAW>::blocks * R, c.spread(many ? 164 : 246));
                const auto at = dep(sj.attn(n0), nullptr, 0, cM);
                const auto mg = dep(sj.mg, cM, n0, nullptr);
                const double by = (double)std::min(cfg.topk, pos + 1) * KvF<RAW>::kvb * R;
                if (gr == 2) {                            // three blocks on an SM: two of the routed w2, one of the attention, which gets the others when those end
                    const int n2 = c.spread(246);
                    const auto ac = dep(AttnC<RAW, SPL>{sj.attn(n2), cX + 25}, nullptr, 0, cM);
                    launch<128, 3>(c, "A3 e2|attn>mrg", T, jobs(ColW<F4, 4, 4, 1>{e2, c.le, c.un, ew}, ew, ac, n2, dep(sj.mg, cM, n2, nullptr), sj.mg.blocks), by + be2, -1, {{"e2", 0, ew}, {"attn", ew, n2}, {"merge", ew + n2, sj.mg.blocks * R}});
                } else if (many) launch(c, "A3 e2|attn>mrg", T, jobs(ColW<F4, 4, 4, 1>{e2, c.le, c.un, ew}, ew, at, n0, mg, sj.mg.blocks), by + be2, -1, {{"e2", 0, ew}, {"attn", ew, n0}, {"merge", ew + n0, sj.mg.blocks * R}});
                else launch(c, "A3 attn>mrg|e2|pf", T, jobs(at, n0, mg, sj.mg.blocks, E2{e2, c.le, c.un, 0}, ne2, dep(pf(l.wo.p), cM, n0, nullptr), np), by + be2, -1, {{"attn", 0, n0}, {"merge", n0, sj.mg.blocks * R}, {"e2", n0 + sj.mg.blocks * R, ne2}});
            } else if (many) {                             // the routed w2 as a walk beside the attention, two of four blocks on an SM
                using EW = ColW<F4, 4, 4, 1>;
                const int ew = c.spread(164), n0 = Attn<RAW>::blocks * R;
                launch(c, "A3 e2|attn>mrg", T, jobs(EW{e2, c.le, c.un, ew}, ew, dep(Attn<RAW>{ap}, nullptr, 0, cM), Attn<RAW>::blocks, dep(Merge{ap}, cM, n0, nullptr), Merge::blocks), (double)std::min(cfg.topk, pos + 1) * KvF<RAW>::kvb * R + be2, -1,
                       {{"e2", 0, ew}, {"attn", ew, n0}, {"merge", ew + n0, 24 * R}});
            } else launch(c, "A3 attn>mrg", T, jobs(dep(Attn<RAW>{ap}, nullptr, 0, cM), Attn<RAW>::blocks, dep(Merge{ap}, cM, Attn<RAW>::blocks * R, nullptr), Merge::blocks), (double)std::min(cfg.topk, pos + 1) * KvF<RAW>::kvb * R, -1,
                   {{"attn", 0, 64 * R}, {"merge", 64 * R, 24 * R}});
            auto wj = rows8(W{}, gwo, nullptr, nullptr, 0);
            wj.rc = rW;
            if (many) launch(c, "A45 wo>ar|pf", T, jobs(dep(wj, nullptr, 0, cW), nwo, dep(ArR{amix, R, rW, 8 * uw}, nullptr, 0, cA), nar, dep(ps, cA, nar, nullptr), npf, dep(pf(l.s1.p), cW, nwo * uw, nullptr), np), l.wo.bytes(), nwo * uw,
                               {{"wo", 0, nwo * uw}, {"ar", nwo * uw, nar}, {"prep", nwo * uw + nar, npf}, {"pf", nwo * uw + nar + npf, np}});
            else launch(c, "A45 wo>ar|e2|pf", T, jobs(dep(wj, nullptr, 0, cW), nwo, dep(ArR{amix, R, rW, 8 * uw}, nullptr, 0, cA), nar, dep(ps, cA, nar, nullptr), npf, E2{e2, c.le, c.un, 0}, c.split ? 0 : ne2, dep(pf(l.s1.p), cW, nwo * uw, nullptr), np), l.wo.bytes() + (c.split ? 0 : be2), nwo * uw,
                   {{"wo", 0, nwo * uw}, {"ar", nwo * uw, nar}, {"prep", nwo * uw + nar, npf}, {"e2", nwo * uw + nar + npf, c.split ? 0 : ne2}, {"pf", nwo * uw + nar + npf + (c.split ? 0 : ne2), np}});
        };
        split_pick(c, [&](auto raw, auto spl) { if (gr > 1) mqa(raw, spl, std::integral_constant<int, MAXR / 8>{}); else mqa(raw, spl, std::integral_constant<int, 1>{}); });
    }

    if (!k.ffn) return;
    ArP affn = ar(c, 2 * b + 1, c.psh, E ? c.pup : nullptr, &wffn, nmix, nsc, nln);
    if (E) {
        auto moe = [&](auto GN) {
        constexpr bool MANY = decltype(GN)::value > 1, BIG = decltype(GN)::value != 1;        // more than 8 rows: routed w2 and latent up as walks
        // GN 0, up to 3 rows: blocks of 384 threads, one on an SM. GN 1, from 4 rows to ROWS_FEW: blocks of half the size, w1 on half the warps, 16 rows of latent up a warp;
        // every job of a chain that finds no place at once waits for a whole job, so the routed w2 starts beside w1, latent up fetches its weights early on few blocks, and the shared w2 comes last.
        // With 2 and 3 rows the smaller blocks are slower in the step (3.60 -> 3.67 and 3.96 -> 4.00 ms) [m5-ffn-waves]
        constexpr int T = BIG ? 384 : 192, UN = BIG ? 2 : 1, POOL = UN * 6 * ((MANY ? 2 : 1) * 272 + 128) * 4;
        // 9 to 16 rows (GN 2): w1 reads its weights once for all rows, on 43 blocks: the routed w2 starts beside it at once [m5-many-ffn]
        using S1 = std::conditional_t<decltype(GN)::value == 2, TcR2<2, 6, 2, 2, 2, POOL>, std::conditional_t<BIG, TcR<F8, 2, 6, E_LIST, IN_RMS, 2, 2>, TcR<F8, 4, 3, E_LIST, IN_RMS, 2, 2>>>; using E2 = std::conditional_t<MANY, ColW<F4, 8, 6, 2, POOL>, ColL<F4, 8, 6, UN, POOL>>;
        using U2 = std::conditional_t<!BIG, BfGR<M5_UPF>, std::conditional_t<MANY && UPW_OK, UpW<POOL>, BfGR<M5_UPG>>>; using S2 = std::conditional_t<MANY, ColM<F8, 2, 6, 2, POOL>, ColL<F8, 2, 6, UN, POOL>>;
        constexpr bool UW = MANY && UPW_OK;
        // rl: rows of the shared w2 a block takes one after the other, in even shares: 9 or 10 rows in one block, up to 12 in two of 6, up to 16 in two of 8
        const int rl = R <= 8 ? 4 : R <= 10 ? 10 : R <= 12 ? 6 : 8, n1 = grid<S1>(Er, T) * units<S1>(R), n2 = [&] { if constexpr (MANY) return S2::blocks(H, R, S2::parts_of(s2.nb), rl); else return S2::blocks(H, R, S2::parts_of(s2.nb)); }(), nl = (LatAr::threads + T - 1) / T, nar = ArR::blocks(R, T), uu = units<U2>(R);
        const int nu = [&] { if constexpr (UW) return c.spread(82); else return grid<U2>(H, T); }(), wu = [&] { if constexpr (UW) return 16; else return 128 / U2::rpu; }() * uu;   // wu: warps of latent up per 128 rows
        const int ne2 = k.mqa ? 0 : MANY ? c.spread(82) : ColL<F4, 8, 6, UN>::blocks(LAT, R, 0);
        affn.np = S2::parts_of(s2.nb);
        unsigned* cL = sig();
        MCHECK(ns <= SIGB, "counters");
        S1 sj{};
        sj.p = s1, sj.xp = c.xp, sj.ls = c.lf;
        MCHECK(s1.nb == 96 && Er % 32 == 0, "shared w1 of %d x %d blocks", Er, s1.nb);   // TcR2 reads whole pieces of 32 rows and 96 blocks
        if constexpr (decltype(GN)::value != 2) sj.xs = c.xs, sj.rout = c.rout;
        U2 ul{up, rF};
        if constexpr (UW) ul.nblk = nu;
        else ul.wc = cL, ul.wn = nl * R;                      // asks for its weights before it waits for the latents
        S2 sh{};
        sh.p = s2, sh.ls = c.lf, sh.rc = rF, sh.parts = S2::parts_of(s2.nb);
        if constexpr (MANY) { MCHECK(rl <= S2::RL, "%d rows a block of the shared w2", rl); sh.rl = rl; }
        E2 ee{e2, c.le, c.un, 0};
        if constexpr (MANY) ee.nblk = ne2;
        const auto je = dep(ee, nullptr, 0, cE);
        const auto jl = dep(lat, cE, ne2, cL);
        const auto j2 = dep(sh, nullptr, 0, cF);
        const auto ju = dep(ul, UW ? cL : nullptr, nl * R, cF);
        const auto jp = dep(pf(nw), cF, n2 + nu * uu, nullptr);
        const ArR ja{affn, R, rF, affn.np * R + wu};
        const double by = l.s1.bytes() + l.s2.bytes() + l.up.bytes() + (k.mqa ? 0 : be2);
        const int b1 = n1, b2 = b1 + ne2, b3 = b2 + nl * R, b5 = b3 + n2 + nu * uu, b6 = b5 + nar;
        // many rows: latent up waits for the latents behind the first jobs, so that its blocks do not hold the places of w2
        if constexpr (BIG) launch<T, 1>(c, "H4 sh1>sh2|e2>lat>up>ar|pf", T, jobs(sj, n1 / units<S1>(R), je, ne2, jl, nl, j2, n2, ju, nu, ja, nar, jp, np), by, b5,
               {{"sh1", 0, n1}, {"e2", b1, ne2}, {"lat_ar", b2, nl * R}, {"sh2", b3, n2}, {"up", b3 + n2, nu * uu}, {"ar", b5, nar}, {"pf", b6, np}});
        else launch<T, 2>(c, "H4 sh1>sh2|e2>lat>up>ar|pf", T, jobs(sj, n1 / units<S1>(R), je, ne2, jl, nl, ju, nu, j2, n2, ja, nar, jp, np), by, b5,
               {{"sh1", 0, n1}, {"e2", b1, ne2}, {"lat_ar", b2, nl * R}, {"up", b3, nu * uu}, {"sh2", b3 + nu * uu, n2}, {"ar", b5, nar}, {"pf", b6, np}});
        };
        // 5 to 8 rows [m5-rowzero], default on three cards: the shared w1 by parts of the columns on 90 blocks (ZS1W, its pieces by ZS1F), the shared w2 with a unit a block and all rows (ZS2), in blocks of
        // 192 threads; the other jobs as they are. Same sums (kernels/step_gemv_zero.cuh). Level at 2 to 4 and at 9 to 16 rows
        auto zmoe = [&] {
            constexpr int T = 192;
            using E2 = ColL<F4, 8, 6, 1, ZPOOL>; using S2 = ZS2<1, ZPOOL>; using U2 = BfGR<M5_UPF>;
            const int np2 = S2::parts_of(s2.nb), n1 = ZS1W<>::blocks(Er), nf = ZS1F<>::blocks(Er, R, T), n2 = S2::blocks(H, np2), nl = (LatAr::threads + T - 1) / T, nar = ArR::blocks(R, T);
            const int uu = units<U2>(R), nu = grid<U2>(H, T), wu = 128 / U2::rpu * uu, ne2 = k.mqa ? 0 : E2::blocks(LAT, R, 0);
            affn.np = np2;
            unsigned *cL = sig(), *cS = cL + 16;              // (a word of the latents' line that nobody uses)
            MCHECK(ns <= SIGB, "counters");
            MCHECK(s1.nb == 96 && Er % 32 == 0 && R <= 8 && c.zpart, "shared w1 of %d x %d blocks, %d rows", Er, s1.nb, R);
            const ZS1W<> sw{s1, c.xp, c.zpart};
            const ZS1F<> sf{s1, c.lf, c.zpart};
            U2 ul{up, rF};
            ul.wc = cL, ul.wn = nl * R;                       // asks for its weights before it waits for the latents
            S2 sh{};
            sh.p = s2, sh.ls = c.lf, sh.rc = rF, sh.parts = np2;
            const auto j1 = dep(sw, nullptr, 0, cS);
            const auto jf = dep(sf, cS, n1, nullptr);
            const auto je = dep(E2{e2, c.le, c.un, 0}, nullptr, 0, cE);
            const auto jl = dep(lat, cE, ne2, cL);
            const auto j2 = dep(sh, nullptr, 0, cF);
            const auto ju = dep(ul, nullptr, nl * R, cF);
            const auto jp = dep(pf(nw), cF, n2 + nu * uu, nullptr);
            const ArR ja{affn, R, rF, np2 * R + wu};
            const double by = l.s1.bytes() + l.s2.bytes() + l.up.bytes() + (k.mqa ? 0 : be2);
            const int b1 = n1, b2 = b1 + ne2, b3 = b2 + nl * R, b4 = b3 + nf, b5 = b4 + nu * uu + n2, b6 = b5 + nar;
            launch<T, 2>(c, "H4 sh1>sh2|e2>lat>up>ar|pf", T, jobs(j1, n1, je, ne2, jl, nl, jf, nf, ju, nu, j2, n2, ja, nar, jp, np), by, b5,
                   {{"sh1", 0, n1}, {"e2", b1, ne2}, {"lat_ar", b2, nl * R}, {"fin", b3, nf}, {"up", b4, nu * uu}, {"sh2", b4 + nu * uu, n2}, {"ar", b5, nar}, {"pf", b6, np}});
        };
        if (c.zpart && R >= 5 && R <= 8) { zmoe(); return; }
        if (many && gr > 2) moe(std::integral_constant<int, 4>{});
        else if (many) moe(std::integral_constant<int, 2>{});
        else if (R > 3) moe(std::integral_constant<int, 1>{});
        else moe(std::integral_constant<int, 0>{});
    } else {
        // one round of blocks each: w1 on 128 blocks of half the size, w2 takes the rows of a piece one after the other (2 or 4 a block; 9 to 16 rows are faster with 2, 9 rows alone 52.7 -> 42.6 us, 16 69.7 -> 63.7, but 12, three even shares of 4: 46.0 against 49.2 in the step)
        using D1 = TcR<F8, 4, 3, E_LIST, IN_RMS, 1, 4>; using D2 = ColM<F8, 4, 8, 1>;
        const int rl = R <= 2 || (gr == 2 && R != 12) ? 2 : 4;
        s2.rows = H, s2.nb = DFR / 32;
        const int n2 = D2::blocks(H, R, D2::parts_of(s2.nb), rl), nar = ArR::blocks(R, 256);
        MCHECK(rl <= D2::RL, "%d rows a block of the dense w2", rl);
        affn.np = D2::parts_of(s2.nb);
        auto dj = rows8(D1{}, s1, c.xp, nullptr, 0);
        dj.ls = c.lf;
        if (gr == 2) {                                        // 9 to 16 rows: one read of the weights
            TcR2<4, 3, 2, 4, 1> d2{};
            d2.p = s1, d2.xp = c.xp, d2.ls = c.lf;
            MCHECK(s1.nb == 96 && DFR % 32 == 0, "dense w1 of %d x %d blocks", DFR, s1.nb);
            launch<192, 2>(c, "D1 ffn1", 192, jobs(d2, DFR / 32), l.s1.bytes());
        } else launch<192, 2>(c, "D1 ffn1", 192, jobs(dj, grid<D1>(DFR, 192)), l.s1.bytes());
        launch<256, 2>(c, "D23 ffn2>ar|pf", 256, jobs(dep(D2{s2, c.lf, affn.np, rl, rF}, nullptr, 0, cF), n2, ArR{affn, R, rF, affn.np * R}, nar, dep(pf(nw), cF, n2, nullptr), np), l.s2.bytes(), n2,
               {{"ffn2", 0, n2}, {"ar", n2, nar}});
    }
}

int Engine::next_pos(int seq) const { MCHECK(seq >= 0 && seq < m->cfg.seqs, "sequence %d of %d", seq, m->cfg.seqs); return m->spos[seq]; }
int Engine::room(int seq) const { return m->cfg.ctx - next_pos(seq); }
bool Engine::broken() const { return m->dead; }
bool Engine::alive(int seq) const { MCHECK(seq >= 0 && seq < m->cfg.seqs, "sequence %d of %d", seq, m->cfg.seqs); return !m->sbad[seq]; }
const unsigned short* Engine::hidden(int card, int row) const { MCHECK(row >= 0 && row < (int)m->last.at.size(), "row %d of %zu", row, m->last.at.size()); return m->c.at(card).x1 + (size_t)m->last.at[row] * RS; }

std::vector<int> Engine::step(const std::vector<Row>& rows) { return step_sized(rows, 0); }
std::vector<int> Engine::step_sized(const std::vector<Row>& rows, int places) {
    Impl& e = *m;
    e.alive();
    MCHECK(e.tab, "step() needs Config::rows > 1");
    MCHECK(!e.last.open, "the last step() has not been committed");
    MCHECK(!rows.empty() && (int)rows.size() <= e.cfg.rows, "%zu rows, at most %d", rows.size(), e.cfg.rows);
    // the rows of a sequence have to lie in one group of 8 (they see each other's raw projections there): gaps are filled with rows of the spare sequence
    std::vector<int> at(rows.size()), size;
    int n = 0;
    std::set<int> seen;
    for (size_t i = 0, j; i < rows.size(); i = j) {
        const int s = rows[i].seq;
        MCHECK(s >= 0 && s < e.cfg.seqs && seen.insert(s).second, "sequence %d of %d, or its rows are not together", s, e.cfg.seqs);
        MCHECK(!e.sbad[s], "sequence %d cannot go on after a NaN or Inf, reset it", s);
        for (j = i; j < rows.size() && rows[j].seq == s; j++) {
            MCHECK(rows[j].pos == e.spos[s] + (int)(j - i), "sequence %d: row at position %d, %d expected", s, rows[j].pos, e.spos[s] + (int)(j - i));
            MCHECK(e.tok_ok(rows[j].tok), "token id %d out of range", rows[j].tok);
            MCHECK(rows[j].pos < (int)e.pages[s].size() * KVPG, "sequence %d has no page for position %d", s, rows[j].pos);
        }
        MCHECK(j - i <= 8, "at most 8 rows of a sequence in a step");
        size.push_back((int)(j - i)), n = std::max(n, rows[j - 1].pos + 1);
    }
    const Places pl = place_rows(size, e.cfg.rows);
    MCHECK(pl.n, "%zu rows of %zu sequences do not fit into Config::rows = %d places: the rows of a sequence need a place in one group of 8", rows.size(), size.size(), e.cfg.rows);
    const int cap = e.bucket(n), R = std::max(pl.n, std::min(places, e.cfg.rows));
    const bool solo = e.cfg.seqs > 1 && size.size() == 1 && R <= 8, mr = R > 1 || !rows[0].sure || (e.cfg.seqs > 1 && !solo);
    RowTab t{};
    t.n = R;
    for (int i = 0; i < R; i++) t.seq[i] = e.cfg.seqs, t.seg[i] = i;
    for (size_t s = 0, q = 0; s < size.size(); s++) for (int k = 0; k < size[s]; k++, q++) {
        const int i = at[q] = pl.at[s] + k;
        t.pos[i] = rows[q].pos, t.tok[i] = rows[q].tok, t.seq[i] = rows[q].seq, t.seg[i] = pl.at[s], t.keep[i] = !k && rows[q].sure;
    }
    // sampled rows, masks and bans: the rule of the sequence, the noise of the token's position
    bool smp = false;
    for (size_t q = 0; q < rows.size(); q++) smp |= e.samp[rows[q].seq].temp > 0.f;
    if (smp) {
        for (int i = 0; i < R; i++) t.smp[i] = SmpRow{};
        for (size_t q = 0; q < rows.size(); q++) t.smp[at[q]] = smp_row(e.samp[rows[q].seq], rows[q].pos + 1, rows[q].mask);
    }
    const bool st = e.any_steered(rows);
    const int kind = mr + 2 * smp + 4 * solo + 8 * st;
    e.capture(R, cap, mr, smp, solo, st);
    e.last.n = R, e.last.mr = mr;
    const unsigned tag = ++e.step;
    e.tab[tag & 7] = t;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    std::vector<int> out(rows.size());
    try {
        e.placer_wake();
        for (Card& k : e.c) { k.use(); CU(cudaGraphLaunch(k.graph.at({R, cap, kind}), k.s)); }
        const double t0 = now_s();
        for (size_t i = 0; i < rows.size(); i++) {
            u64 w;
            for (u64 q = 1; ((w = e.outr[at[i]]) >> 32) != tag; q++)
                if (!(q & 0xfffff)) {
                    for (Card& k : e.c) { k.use(); const cudaError_t x = cudaStreamQuery(k.s); MCHECK(!x || x == cudaErrorNotReady, "card %d stopped: %s; restart the process", k.r, cudaGetErrorString(x)); }
                    MCHECK(now_s() - t0 < STALL_S, "no token for %g s; restart the process", STALL_S);
                }
            const unsigned bad = (unsigned)w >> BAD_SHIFT;
            out[i] = bad ? -1 - (int)bad : (int)(w & (VOCAB - 1));
            const Sampling& s = e.samp[rows[i].seq];
            size_t i0 = i;                                 // its sequence's first row: the drafts behind it count for penalties
            while (i0 && rows[i0 - 1].seq == rows[i].seq) i0--;
            const RowAdj adj{s, rows.data() + i0 + 1, (int)(i - i0)};
            if (bad || !((w & SMP_OPEN) || rows[i].mask || !s.ban.empty() || adj.on())) continue;
            // not proven on the cards, or the winner or the best token is not allowed: the rule over all logits
            int top = out[i];
            if (smp) {
                for (u64 q = 1; ((w = e.outt[at[i]]) >> 32) != tag; q++) if (!(q & 0xfffff)) MCHECK(now_s() - t0 < STALL_S, "no token for %g s; restart the process", STALL_S);
                top = (int)(w & (VOCAB - 1));
            }
            const bool open = (e.outr[at[i]] & SMP_OPEN) != 0;
            if (open || (s.filter() && (rows[i].mask || !s.ban.empty() || adj.on())) || !allowed(out[i], rows[i].mask, s) || !allowed(top, rows[i].mask, s) || (adj.on() && (adj.up() || adj.of(out[i]) != 0.f || adj.of(top) != 0.f)))
                out[i] = e.host_pick(at[i], rows[i].pos + 1, s, rows[i].mask, adj);
        }
    } catch (...) { e.dead = true; throw; }
    for (size_t i = 0; i < rows.size(); i++) if (out[i] < 0 && t.keep[at[i]]) e.sbad[rows[i].seq] = -1 - out[i];   // in the state already
    e.last.rows = rows, e.last.at = std::move(at), e.last.out = out, e.last.open = true;
    for (int& x : out) x = std::max(x, -1);
    return out;
}

void Engine::commit(const std::vector<std::pair<int, int>>& accepted) {
    Impl& e = *m;
    e.alive();
    MCHECK(e.last.open, "commit() without a step()");
    CommitP p{};
    const auto& rows = e.last.rows;
    const std::string err = commit_error(rows, accepted);    // before anything changes: the step stays open
    MCHECK(err.empty(), "commit(): %s", err.c_str());
    for (auto [s, n] : accepted) {
        size_t i = 0;
        while (rows[i].seq != s) i++;
        for (int q = 0; q < n; q++) if (e.last.out[i + q] < 0 && !e.sbad[s]) e.sbad[s] = -1 - e.last.out[i + q];
        if (Sampling& x = e.samp[s]; x.presence != 0.f || x.frequency != 0.f) for (int q = 0; q < n; q++) if (e.last.out[i + q] >= 0) x.seen[e.last.out[i + q]]++;
        e.spos[s] += n;
        if (n > (int)rows[i].sure && !e.sbad[s]) p.seq[p.n] = s, p.from[p.n] = e.last.at[i] + rows[i].sure, p.to[p.n++] = e.last.at[i] + n;
    }
    e.last.open = false;
    if (!p.n) return;
    for (Card& k : e.c) {
        k.use();
        p.layers = 0;
        for (const Layer& l : k.L) if (l.S) p.l[p.layers++] = {l.S, l.y, l.ydb, l.ea, l.dt, nullptr, nullptr, nullptr, k.ctl, l.g, k.ss()};
        k_commit<<<p.n * p.layers * Delta::blocks, Delta::WPB * 32, 0, k.s>>>(p);
        CU(cudaGetLastError());
    }
}
double Engine::step_experts() const {
    const Card& k = m->c[0];
    if (!k.un) return 0;
    if (m->last.n ? !m->last.mr : m->cfg.seqs == 1) return TOPK;      // the one-row kernels make no list
    const int most = TOPK * (m->last.n ? m->last.n : m->cfg.seqs);    // behind it lie entries of earlier steps
    UnionL u;
    k.use();
    CU(cudaMemcpy(&u, k.un, sizeof u, cudaMemcpyDeviceToHost));
    int n = 0;
    while (n < most && u.id[n] >= 0) n++;
    return n;
}
