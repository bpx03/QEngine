// MTP drafter: launches of a pass, and greedy decoding with drafts. Piece of engine.cu. Kernels: kernels/drafter.cuh.
//   begin: rows, counters, inputs    linear>ar    qkv>scan|rd>gather    select|kv|e1    attn>merge|e2    wo>ar|lat_ar|pf    sh1>sh2|up>ar|pf    screen    draft
// Rules
// - The passes have a control block, counters, receive buffers and work vectors of their own (Impl::mt, a Card that shares the stream and the weights). They only read the
//   head inputs of the main step (Card::x1, ss1), so a pass may not run beside a main step.
// - Row i of the MTP cache belongs to the main step's row at position i and the token after it. A pass over the accepted rows with their true head inputs fills it and drafts from the
//   last one; the passes of a chain write rows of drafts, which the next first pass overwrites.
// - A pass takes tokens, positions and the source of the head input from a table in host memory (MtpTab, a ring by tag), or goes on from the pass before (n = 0).
// - Drafts of a sampled reply are chosen with the noise that the main step will use for the same token (draft_score, sample_rule.h) and have chances of their own (MTP_CHANCE_S). Greedy: as before
constexpr int MSIG = 24 * 32;                            // counters of a pass, words
constexpr int MTP_SLOTS = 8;                             // results the host can read back (by tag)
static bool draft_noise_on() { static const bool on = !getenv("M5_DRAFT_NOISE") || atoi(getenv("M5_DRAFT_NOISE")); return on; }   // 0: a draft is the drafter's most likely token in sampled replies too
bool Engine::Impl::noisy(int seq) const {
    if (samp.empty() || !draft_noise_on()) return false;
    const Sampling& s = samp[seq];
    return noise_helps(s.temp, s.top_p, s.top_k, s.min_p);
}

void Engine::Impl::mtp_init(int r) {
    Card &k = c[r], &d = mt[r];
    const u64 R = MTPR;
    d.r = r, d.sm = k.sm, d.seqs = k.seqs, d.rows = MTPR, d.ctx = k.ctx, d.raw = k.raw, d.s = k.s;
    d.L.resize(1);
    if (r == 0) pass_stamps(0), pass_stamps(1);              // host memory, before any graph is captured
    d.ctl = k.mal<Ctl>(1, true), d.sig = k.mal<unsigned>(MSIG, true), d.recv = k.rx(R * RBT);
    d.R = k.mal<float>(R * RREC, true);
    d.ss1 = k.mal<float>(R * SSS, true), d.ss2 = k.mal<float>(R * SSS, true), d.ssl = k.mal<float>(R * SSS, true), d.sso = k.mal<float>(SSS, true);   // sso: the head input of a draft
    d.y = k.mal<float>(R * YS), d.ydb = k.mal<float>(R * DBS), d.yrd = k.mal<float>(R * RDS + 4, true), d.w2p = k.mal<float>(R * W2S);
    d.pwo = k.mal<float>(R * RS, true), d.psh = k.mal<float>(R * NPS * RS, true), d.pup = k.mal<float>(R * RS, true);
    if ((d.split = k.split)) d.turn = k.turn, d.km = k.km, d.rsc = k.rsc, d.hx = k.rx(HXB), d.lastk = mtp_window();   // of one row, the rest is the main step's
    d.isc = k.counts ? k.isc : k.mal<float>(R * k.ctx, true), d.part = k.split ? k.part : k.mal<float>(R * PTS * 4), d.ew = k.mal<float>(R * ISS);
    d.x1 = k.mal<bf16>(R * RS, true), d.x2 = k.mal<bf16>(R * RS, true), d.xo = k.mal<bf16>(R * XOS), d.lat = k.mal<bf16>(R * LAT), d.latn = k.mal<bf16>(R * LAT);
    d.a1 = k.mal<bf16>(R * A1S), d.as = k.mal<bf16>(R * ASS);
    d.ids = k.mal<int>(XTAB ? 3 * MAXR * ISS : R * ISS), d.sel = k.mal<int>((u64)R * KSEL * (M5_CHK + 1)), d.selg = k.mal<unsigned>(R * SEL_G + M5_CHK * 64, true);
    d.best = k.mal<float2>(HWARPS), d.cand = k.mal<float2>(DC), d.ub = k.mal<float>(HWARPS), d.top = k.mal<float>(NG);   // ub: the sums of the screen
    const std::vector<float2> lowest(HWARPS, float2{-1e30f, 0.f});
    CU(cudaMemcpy(d.best, lowest.data(), lowest.size() * 8, cudaMemcpyHostToDevice));
    d.xp = k.mal<unsigned>(8 * H / 2), d.xq = k.mal<unsigned>(8 * H / 2), d.xs = k.mal<float>(12 * 32), d.rout = k.mal<float>(R);
    mx[r].in = k.mal<bf16>(R * MXS, true), mx[r].h = k.mal<bf16>(RS, true);
    Ctl z{};
    z.step = mstep, z.base = mstep - 1;
    CU(cudaMemcpy(d.ctl, &z, sizeof z, cudaMemcpyHostToDevice));
#ifdef M5_PROF
    d.plog = k.mal<u64>((u64)PROF_S * PROF_L * PROF_B * PROF_E, true);
#endif
}

// the launches of a pass with R rows, the last of them (at) drafts
void Engine::Impl::mtp_pass(Card& d, int R, int cap, int form) {
    const Card& k = c[d.r];
    const Layer& l = d.L[0];
    const Mtp& q = mx[d.r];
    const int r = d.r, at = R - 1, Er = ER[r], nh = NHQ[r], fq = cfg.fp8_act, na = Ar::blocks;
    d.labs.clear(), d.nr = R, d.mr = R > 1;
    int ns = 0;
    auto sig = [&] { return d.sig + ns++ * 32; };
    auto dep = [&](const auto& j, unsigned* wc, int wn, unsigned* dc) { return Dep<std::decay_t<decltype(j)>>{j, wc, dc, d.ctl, wn}; };
    auto one = [&](const auto& j) { return One<std::decay_t<decltype(j)>>{j, at}; };
    // exchanges of the one-row jobs: in the receive slots of row 0, whatever `at` is, so that every pass uses them
    auto ex = [&](u64 off, int idx, int slot, int row) { Ex e{}; for (int g = 0; g < NG; g++) e.wr[g] = mt[g].recv + off - row * RBT; e.rd = d.recv + off - row * RBT, e.ctl = d.ctl, e.cnt = &d.ctl->step - row, e.rank = r, e.idx = idx, e.slot = slot; return e; };
    const int np = d.spread(82);
    auto pf = [&](const char* m) { return Pf{m, 3 << 20, np}; };
    // all-reduce number idx of a pass: partials p0 (+ p1) into stream 0 (new: in place of what it holds), then the reads
    auto ar = [&](int idx, const float* p0, const float* p1, bool fresh, const Read& r1, const Read* r2, bool ln) {
        ArP a{};
        a.where = a.next = 1, a.e = ex(RB0, idx, idx, fresh ? 0 : at), a.e.cnt = fresh ? d.ctl->cnt : a.e.cnt, a.flags = AR_X | AR_W | AR_R1 | (r2 ? AR_R2 : 0) | (ln ? AR_LN : 0);
        a.p0 = p0, a.p1 = p1, a.np = 1, a.ps = p0 == d.psh ? NPS * RS : RS, a.R = d.R;
        a.ret[0] = fresh ? 0.f : 1.f, a.wc[0] = 1.f;       // streams 1 and 2 stay zero
        a.r1 = {r1.nw, d.x1, d.ss1, {r1.c[0], r1.c[1], r1.c[2]}};
        if (r2) a.r2 = {r2->nw, d.x2, d.ss2, {r2->c[0], r2->c[1], r2->c[2]}};
        return a;
    };

    // ---- inputs, mtp_linear
    {
        const MtpBegin b{d.ctl, mtab, d.sig, MSIG, emb, k.x1, q.h, k.ss1, d.sso, q.ne, q.nh, q.in, R, fq, r == 0 ? pass_stamps(0) : nullptr};
        launch(d, "P0 begin", 384, jobs(b, MtpBegin::blocks(R), one(Pf{q.lin.p, 2 << 20, d.spread(41)}), d.spread(41)), 0);
        using W = TcR<F8, MTL_CH, MTL_NW, E_RAW, IN_RAW>;
        const int T = 128, nw = grid<W>(H, T), nar = ArR::blocks(R, T);
        unsigned *rW = sig(), *cW = sig();
        GemvP g = gemv(q.lin, q.in + r * MTC, MXS, d.pwo, RS, nullptr, 1);
        g.nr = R, g.fq = fq, g.ctl = d.ctl;
        W w{};
        w.p = g, w.rc = rW;
        launch(d, "P1 lin>ar|pf", T, jobs(dep(w, nullptr, 0, cW), nw, ArR{ar(0, d.pwo, nullptr, true, l.mix, &l.sc, true), R, rW, 8}, nar, dep(one(pf(l.gdp.p)), cW, nw, nullptr), np), q.lin.bytes(), nw, {{"lin", 0, nw}, {"ar", nw, nar}});
    }
    // ---- mixer, routed experts beside it
    auto mqa = [&](auto raw, auto spl) {
        constexpr bool RAW = decltype(raw)::value;
        constexpr int SPL = decltype(spl)::value;
        using Q = TcR<F8, 1, 12, E_RAW>; using P = Prep<F8, IN_RMS>; using PL = Prep<F8, IN_LN>;
        const bool scan = cap > cfg.topk && !d.lastk, own = cap > cfg.topk || d.ram;
        const float* yq = d.y + nh * 256 + 512;
        unsigned *cP = sig(), *cQ = sig(), *cX = sig(), *cG = sig();
        GemvP g1 = gemv(l.gdp, d.x1, RS, d.y, YS, d.ss1, H), gdb = gemv(l.db, d.x1, RS, d.ydb, DBS, d.ss1, H), giq = gemv(l.iq, d.x1, RS, (void*)yq, YS, d.ss1, H);
        for (GemvP* g : {&g1, &gdb, &giq}) g->nr = R, g->fq = fq, g->ctl = d.ctl;
        giq.lnw = l.qw, giq.lnb = l.qb;
        GemvP rd = gemv(l.rd, d.x2 + at * RS, RS, d.yrd + at * RDS, RDS, d.ss2 + at * SSS, H);
        rd.nr = 1;
        Gather<> gat{{ex(RB1, 0, 0, at), d.yrd, l.bias, d.lat, d.ids, d.ew, d.kmin, d.kscale}};
#ifdef M5_XTAB_ON
        gat.tb = TabP{l.xt, d.xn(0), d.xn(1), nullptr, nullptr, 0};   // (the passes are not recorded yet)
#endif
        auto prep = [&](auto t, const GemvP& g, unsigned* xp, unsigned* dc) { decltype(t) z; z.p = {g, xp, d.xs, d.rout}; return dep(z, nullptr, 0, dc); };
        auto rows = [&](const GemvP& g, const unsigned* xp, const unsigned* wc, int wn) { Q z{}; z.p = g, z.xp = xp, z.xs = d.xs, z.rout = d.rout, z.wc = wc, z.wn = wn; return z; };
        const bool q1 = (form & 2) && R == 1 && !scan && d.split;   // q, k, v by the one-row kernel: it converts its inputs itself
        using Q1 = Tc<F8, 1, 12, E_RAW, IN_RMS>;
        const int T1 = 384, n3 = grid<BfRowR>(l.rd.rows, T1), d3 = grid<BfRowR>(l.db.rows, T1), q3 = grid<Q>(l.gdp.rows, T1), i3 = scan ? grid<Q>(512, T1) : 0, np1 = q1 ? 0 : P::blocks(R, 96, T1), np2 = scan ? np1 : 0,
                  s3 = scan ? (cap / Scan<RAW>::rpw + T1 / 32 - 1) / (T1 / 32) : 0, b3 = np1 + np2 + n3 + 1 + d3;
        const Scan<RAW, true> sc{{l.ik, yq, d.ydb, l.kw, l.kb, d.ctl, d.isc, fq, d.pages(), cap}};
        const SplitJobs<RAW, SPL> sj = d.split ? split_jobs<RAW, SPL>(mt, d, k, l, nh, cap, cfg, &d.ctl->step - at, 250, at, 1) : SplitJobs<RAW, SPL>{};
        unsigned* cS = cX + 8;
        if (q1) {
            launch(d, "P2 qkv|rd>gat", T1, jobs(dep(BfRowR{rd}, nullptr, 0, cG), n3, dep(one(gat), cG, n3, nullptr), 1, dep(BfRowR{gdb}, nullptr, 0, cX), d3, dep(Q1{g1}, nullptr, 0, cX), q3, dep(one(sj.qa), cX, d3 + q3, nullptr), QAll::blocks(T1)),
                   l.gdp.bytes() + l.db.bytes() + l.rd.bytes(), n3, {{"rd", 0, n3}, {"gather", n3, 1}, {"qkv", n3 + 1 + d3, q3}, {"q all", n3 + 1 + d3 + q3, 1}});
        } else if (d.split) {
            auto in = sj.in;
            const int s4 = scan ? (split_scan(d, cap) / 8 + T1 / 32 - 1) / (T1 / 32) : 0, sn = in.nblk = scan ? in.blocks(1, split_words(d, cap), T1) : 0;
            launch(d, "P2 qkv>scan|rd>gat", T1, jobs(prep(P{}, g1, d.xp, cP), np1, prep(PL{}, giq, d.xq, cQ), np2, dep(BfRowR{rd}, nullptr, 0, cG), n3, dep(one(gat), cG, n3, nullptr), 1, dep(BfRowR{gdb}, nullptr, 0, cX), d3,
                   dep(rows(g1, d.xp, cP, np1), nullptr, 0, cX), q3, dep(rows(giq, d.xq, cQ, np2), nullptr, 0, cX), i3, dep(one(Scan<RAW, true, SPL>{sj.sc}), cX, d3 + q3 + i3, nullptr), s4, dep(one(sj.qa), cX, d3 + q3 + i3, nullptr), QAll::blocks(T1), in, sn),
                   l.gdp.bytes() + l.db.bytes() + l.rd.bytes() + (scan ? l.iq.bytes() + (double)cap / NG * KvF<RAW>::ixb : 0), np1 + np2 + n3, {{"prep", 0, np1 + np2}, {"rd", np1 + np2, n3}, {"gather", np1 + np2 + n3, 1}, {"qkv", b3, q3 + i3}, {"scan", b3 + q3 + i3, s4}, {"q all", b3 + q3 + i3 + s4, 1}, {"scores in", b3 + q3 + i3 + s4 + 1, sn}});
        } else launch(d, "P2 qkv>scan|rd>gat", T1, jobs(prep(P{}, g1, d.xp, cP), np1, prep(PL{}, giq, d.xq, cQ), np2, dep(BfRowR{rd}, nullptr, 0, cG), n3, dep(one(gat), cG, n3, nullptr), 1, dep(BfRowR{gdb}, nullptr, 0, cX), d3,
               dep(rows(g1, d.xp, cP, np1), nullptr, 0, cX), q3, dep(rows(giq, d.xq, cQ, np2), nullptr, 0, cX), i3, dep(one(sc), cX, d3 + q3 + i3, nullptr), s3),
               l.gdp.bytes() + l.db.bytes() + l.rd.bytes() + (scan ? l.iq.bytes() + (double)cap * KvF<RAW>::ixb : 0), np1 + np2 + n3, {{"prep", 0, np1 + np2}, {"rd", np1 + np2, n3}, {"gather", np1 + np2 + n3, 1}, {"qkv", b3, q3 + i3}, {"scan", b3 + q3 + i3, s3}});

        using E1 = Tc<F4, 3, 1, E_ACT>; using E2 = Col<F4, 4, 4>; using W = Tc<F8, WOM_CH, 2, E_RAW>;
        GemvP e1 = gemv(l.ew1, d.lat, LAT, d.a1, A1S, nullptr, 1), e2 = gemv(l.ew2, d.a1, A1S, d.w2p, W2S, nullptr, 1), gwo = gemv(l.wo, d.xo, XOS, d.pwo, RS, nullptr, GV);
        gwo.fq = fq, e1.ids = XTAB ? d.xn(0) : d.ids, e2.ids = XTAB ? d.xn(1) : d.ids, e1.ew = d.ew, e1.rpe = Er, e1.estride = l.ew1.bytes(), e1.rows = TOPK * Er, e2.estride = l.ew2.bytes(), e2.xstride = Er * 2;
        const double be1 = (double)TOPK * l.ew1.bytes(), be2 = (double)TOPK * l.ew2.bytes();
        const int T = 128, nsel = scan ? (cap + 4095) / 4096 : 0, ne1 = grid<E1>(e1.rows, T), ne2 = E2::blocks(LAT, 0, TOPK), nwo = grid<W>(H, T), nl = LatAr::threads / T, nb1 = nsel > 1 ? d.spread(82) : ne1;
        const Select sl{{d.isc, d.sel, d.selg - at * SEL_G, d.ctl, cap, nsel, cfg.topk, 0, &d.ctl->step - at}};
        const KvPut<RAW> put{{l.kv, l.ik, d.y, d.ydb, l.kw, l.kb, d.ctl, nh, d.pages()}};
        const bool nf = (form & 1) && d.split && d.ram && own;   // the rows from host memory behind the put and the list of rows, in their launch
        if (nf) {
            unsigned* cN = sig();
            Need nd = sj.need;
            nd.nb = 16;
            launch(d, "P3 sel|kv>need|e1", T, jobs(dep(one(sl), nullptr, 0, cS), nsel, dep(sj.put, nullptr, 0, cN), 1, Dep<One<decltype(sj.own)>>{one(sj.own), cS, cN, d.ctl, nsel}, 1, dep(one(nd), cN, R + 1, nullptr), nd.nb, one(Lp<E1>{{e1}, ne1, nb1}), nb1), be1, -1,
                   {{"select", 0, nsel}, {"kv", nsel, R}, {"need", nsel + R + 1, nd.nb}, {"e1", nsel + R + 1 + nd.nb, nb1}}, nsel);
        } else if (d.split) launch(d, "P3 sel|kv|e1", T, jobs(dep(one(sl), nullptr, 0, cS), nsel, sj.put, 1, dep(one(sj.own), cS, nsel, nullptr), own ? 1 : 0, one(Lp<E1>{{e1}, ne1, nb1}), nb1), be1, -1, {{"select", 0, nsel}, {"kv", nsel, R}, {"e1", nsel + R + own, nb1}}, nsel);
        else launch(d, "P3 sel|kv|e1", T, jobs(one(sl), nsel, put, 1, one(Lp<E1>{{e1}, ne1, nb1}), nb1), be1, -1, {{"select", 0, nsel}, {"kv", nsel, R}, {"e1", nsel + R, nb1}}, nsel);
        if (d.split && d.ram && !nf) launch(d, "P3n need", 256, jobs(one(sj.need), Need::NB), 0);
        unsigned *cM = sig(), *cW = sig();
        const AttnP ap{l.kv, scan ? d.sel : nullptr, d.y, d.part, d.xo, d.ctl, nh, cfg.topk, fq, d.pages(), 1};
        constexpr int na4 = NGRP * Attn<RAW>::blocks;
        if (d.split) launch(d, "P4 attn>mrg|e2", T, jobs(dep(sj.attn(na4), nullptr, 0, cM), na4, dep(one(sj.mg), cM, na4, nullptr), sj.mg.blocks, one(E2{e2, TOPK}), ne2), (double)std::min(cfg.topk, cap) * KvF<RAW>::kvb + be2, -1,
                            {{"attn", 0, na4}, {"merge", na4, sj.mg.blocks}, {"e2", na4 + sj.mg.blocks, ne2}});
        else launch(d, "P4 attn>mrg|e2", T, jobs(dep(one(Attn<RAW>{ap}), nullptr, 0, cM), Attn<RAW>::blocks, dep(one(Merge{ap}), cM, Attn<RAW>::blocks, nullptr), Merge::blocks, one(E2{e2, TOPK}), ne2), (double)std::min(cfg.topk, cap) * KvF<RAW>::kvb + be2, -1,
               {{"attn", 0, 64}, {"merge", 64, 24}, {"e2", 88, ne2}});
        launch(d, "P5 wo>ar|lat_ar|pf", T, jobs(dep(one(W{gwo}), nullptr, 0, cW), nwo, one(LatAr{{ex(RB2, 0, 0, at), d.w2p, l.lnw, d.latn, d.ssl}}), nl, dep(one(Ar{ar(1, d.pwo, nullptr, false, l.ffn, nullptr, false)}), cW, nwo, nullptr), na, dep(one(pf(l.s1.p)), cW, nwo, nullptr), np),
               l.wo.bytes(), nwo + nl, {{"wo", 0, nwo}, {"ar", nwo + nl, na}});
    };
    split_pick(d, mqa);
    // ---- shared expert and latent up; the head input goes to a place of its own
    {
        using S1 = Tc<F8, 2, 6, E_ACT, IN_RMS>; using S2 = W2Shared; using U = BfG<M5_UPG>;
        GemvP s1 = gemv(l.s1, d.x1, RS, d.as, ASS, d.ss1, H), s2 = gemv(l.s2, d.as, ASS, d.psh, NPS * RS, nullptr, 1), up = gemv(l.up, d.latn + LATR * r, LAT, d.pup, RS, d.ssl, LAT);
        s1.fq = s2.fq = fq, s2.w = l.s2c, s2.ctl = d.ctl;
        const int T = 192, n1 = grid<S1>(Er, T), n2 = S2::blocks(H, s2.nb, 0), nu = grid<U>(H, T);
        unsigned *cF = sig(), *cP = sig();
        ns += CPS - 1;                                   // cP: a counter per 32 rows of w1, CPS slots
        ArP a = ar(2, d.psh, d.pup, false, d.out, nullptr, false);
        a.np = S2::parts_of(s2.nb), a.r1.x = q.h - at * RS, a.r1.ss = d.sso - at * SSS;
        const S2 sh2{s2, a.np, cP, 2};
        launch(d, "P6 sh1>sh2|up>ar|pf", T, jobs(DepBy<One<S1>>{one(S1{s1}), cP, 2}, n1, dep(one(U{up}), nullptr, 0, cF), nu, dep(one(sh2), nullptr, 0, cF), n2, dep(one(Ar{a}), cF, n2 + nu, nullptr), na, dep(one(pf(q.u ? (const char*)q.u : k.head4)), cF, n2 + nu, nullptr), np),
               l.s1.bytes() + l.s2.bytes() + l.up.bytes(), n1 + nu + n2, {{"sh1", 0, n1}, {"up", n1, nu}, {"sh2", n1 + nu, n2}, {"ar", n1 + nu + n2, na}});
    }
    // ---- draft
    {
        const int nb = d.spread(164, HWARPS / 4);
        unsigned* cH = sig();
        GemvP h = gemv(k.head, q.h, RS, d.best, HWARPS, d.sso, H);
        h.w = k.head4, h.rows = VR[r], h.ust = nb * 4;
        if (q.u) {
            unsigned* cZ = sig();
            const int nz = DraftProj::blocks(128);
            launch(d, "P7 proj>screen", 128, jobs(dep(one(DraftProj{(const char*)q.u, q.h, d.ub}), nullptr, 0, cZ), nz, one(DraftScreen8{q.low, d.ub, d.best, d.ctl, cZ, nz, VR[r], nb * 4}), nb), (double)VR[r] / 8 * DT8 + DR * 6144.0, -1, {{"proj", 0, nz}, {"screen", nz, nb}});
        } else launch(d, "P7 screen", 128, jobs(one(DraftScreen{h, d.ub}), nb), (double)VR[r] / 4 * HT4);
        HeadP p{};
        p.e = ex(RB3, 0, 0, 0), p.best = d.best, p.base = VR0[r], p.rows = VR[r], p.head = k.head.p, p.x = q.h, p.sc = d.cand, p.top = d.top, p.ctl = d.ctl, p.outr = r == 0 ? mout : nullptr;
        const int n = DraftRescore::blocks;
        MCHECK(ns * 32 <= MSIG, "counters of a pass");
        launch(d, "P8 draft", 128, jobs(Dep<One<DraftRescore>>{{{p, nb * 4}, 0}, nullptr, cH, d.ctl, 0}, n, Dep<DraftEnd>{{p, q.u ? nullptr : d.ub, d.sso, nb * 4, at, r == 0 ? pass_stamps(0) : nullptr}, cH, nullptr, d.ctl, n}, 1), DC * 6144.0, n, {{"rescore", 0, n}, {"end", n, 1}});
    }
}

static std::array<int, 3> pass_key(int rows, int b) { return {rows, b, pass_forms().form & 3}; }
void Engine::Impl::mtp_capture(int rows, int b) {
    const std::array<int, 3> key = pass_key(rows, b);
    if (made(mt, key)) return;
    par(NG, [&](int r) { make_graph(mt[r], key, [&] { mtp_pass(mt[r], rows, b, key[2]); }); g_plabs[0][r][key] = mt[r].labs; });
}

// Starts a pass over rows (empty: the chain goes on from the pass before); its tag
unsigned Engine::Impl::mtp_launch(const std::vector<MtpRow>& rows, int seq, int last) {
    const int R = std::max(1, (int)rows.size()), b = pass_bucket(last + 1);
    const std::array<int, 3> key = pass_key(R, b);
    MCHECK(R <= MTPR, "%d rows in a pass, at most %d", R, MTPR);
    mtp_capture(R, b);
    const unsigned tag = mstep++;
    MtpTab t{};
    t.n = (unsigned)rows.size(), t.seq = seq;
    for (int i = 0; i < (int)rows.size(); i++) t.pos[i] = rows[i].pos, t.tok[i] = rows[i].tok, t.src[i] = rows[i].src;
    if (noisy(seq)) t.it = 1.f / samp[seq].temp, t.key = noise_key(samp[seq].seed, last + 2);   // the last row holds the token at `last` and the one after it: the draft is the next
    mtab[tag & 7] = t;
    pass_slot(0, tag, key, R, false);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    try { for (Card& d : mt) { d.use(); CU(cudaGraphLaunch(d.graph.at(key), d.s)); } }
    catch (...) { dead = true; throw; }
    return tag;
}
Draft Engine::Impl::mtp_wait(unsigned tag) {
    u64 w;
    const double t0 = now_s();
    for (u64 q = 1; ((w = mout[tag & 7]) >> 32) != tag; q++)
        if (!(q & 0xfffff)) {
            for (Card& k : c) { k.use(); const cudaError_t x = cudaStreamQuery(k.s); if (x && x != cudaErrorNotReady) dead = true; MCHECK(!dead, "card %d stopped: %s; restart the process", k.r, cudaGetErrorString(x)); }
            if (now_s() - t0 > STALL_S) dead = true;
            MCHECK(!dead, "no draft for %g s; restart the process", STALL_S);
        }
    return {(int)(w & (VOCAB - 1)), (float)((w >> 18) & 16383u) / 16383.f};
}

// How many drafts a step gets. A draft's chance by its depth and the drafter's probability of it (m5_draft_chance.py, 33 prompts that are not in the measurement set), the cost of a step by its
// rows and of a pass: RoundCosts (step_plan.h), measured while decoding. A further token has to come at least at the speed, tokens per ms, that the text has at present.
static const float MTP_BIN[22] = {.05f, .1f, .15f, .2f, .25f, .3f, .35f, .4f, .45f, .5f, .55f, .6f, .65f, .7f, .75f, .8f, .85f, .9f, .95f, .97f, .99f, .995f};
static const float MTP_CHANCE_S[5][23] = {               // drafts chosen with the noise, by the probability of draft_score (m5_draft_replay.py: 54 sampled replies, 10,149 tokens)
    {0.025f, 0.074f, 0.044f, 0.115f, 0.203f, 0.243f, 0.319f, 0.367f, 0.423f, 0.431f, 0.539f, 0.582f, 0.606f, 0.686f, 0.701f, 0.774f, 0.748f, 0.820f, 0.867f, 0.945f, 0.960f, 0.981f, 0.994f},
    {0.025f, 0.016f, 0.068f, 0.072f, 0.157f, 0.175f, 0.267f, 0.296f, 0.330f, 0.412f, 0.497f, 0.498f, 0.505f, 0.581f, 0.635f, 0.646f, 0.723f, 0.753f, 0.843f, 0.874f, 0.946f, 0.971f, 0.991f},
    {0.025f, 0.013f, 0.084f, 0.077f, 0.168f, 0.174f, 0.234f, 0.293f, 0.306f, 0.377f, 0.460f, 0.435f, 0.466f, 0.561f, 0.542f, 0.605f, 0.656f, 0.705f, 0.813f, 0.848f, 0.905f, 0.941f, 0.989f},
    {0.025f, 0.011f, 0.039f, 0.104f, 0.132f, 0.163f, 0.243f, 0.260f, 0.311f, 0.325f, 0.385f, 0.398f, 0.475f, 0.532f, 0.598f, 0.603f, 0.659f, 0.687f, 0.766f, 0.830f, 0.914f, 0.961f, 0.977f},
    {0.025f, 0.039f, 0.054f, 0.079f, 0.134f, 0.168f, 0.206f, 0.260f, 0.285f, 0.318f, 0.388f, 0.415f, 0.427f, 0.508f, 0.551f, 0.560f, 0.641f, 0.692f, 0.758f, 0.841f, 0.912f, 0.942f, 0.976f},
};
static const float MTP_CHANCE[5][23] = {
    {0.025f, 0.006f, 0.066f, 0.135f, 0.072f, 0.155f, 0.158f, 0.194f, 0.235f, 0.307f, 0.318f, 0.370f, 0.422f, 0.401f, 0.489f, 0.439f, 0.524f, 0.611f, 0.684f, 0.718f, 0.810f, 0.892f, 0.979f},
    {0.025f, 0.005f, 0.034f, 0.092f, 0.096f, 0.096f, 0.184f, 0.195f, 0.207f, 0.300f, 0.324f, 0.373f, 0.399f, 0.398f, 0.439f, 0.489f, 0.515f, 0.614f, 0.670f, 0.744f, 0.801f, 0.858f, 0.964f},
    {0.025f, 0.006f, 0.023f, 0.093f, 0.052f, 0.094f, 0.213f, 0.265f, 0.250f, 0.236f, 0.346f, 0.399f, 0.395f, 0.371f, 0.489f, 0.442f, 0.515f, 0.623f, 0.659f, 0.675f, 0.703f, 0.864f, 0.962f},
    {0.025f, 0.006f, 0.021f, 0.102f, 0.100f, 0.110f, 0.162f, 0.125f, 0.256f, 0.266f, 0.326f, 0.454f, 0.395f, 0.368f, 0.409f, 0.536f, 0.609f, 0.571f, 0.603f, 0.700f, 0.732f, 0.834f, 0.951f},
    {0.025f, 0.006f, 0.059f, 0.055f, 0.139f, 0.074f, 0.096f, 0.210f, 0.245f, 0.277f, 0.298f, 0.461f, 0.313f, 0.445f, 0.446f, 0.477f, 0.599f, 0.475f, 0.631f, 0.665f, 0.779f, 0.780f, 0.946f},
};
static_assert(RCOST == MTPR);
constexpr float MTP_NEXT = 0.6f;                         // chance of a draft that is not made yet
static float draft_chance(int depth, float conf, bool noisy) { return (noisy ? MTP_CHANCE_S : MTP_CHANCE)[std::min(depth, 4)][std::upper_bound(MTP_BIN, MTP_BIN + 22, conf) - MTP_BIN]; }
struct Depth {                                           // of one step
    const RoundCosts& c; int pos; bool noisy; float rate;   // pos: of the step
    float P = 1.f;                                       // chance that all drafts so far hold
    float gain = 0.f, best = 0.f; int d = 0, use = 0;    // expected tokens less their cost, with d drafts; the best cut
    Depth(const RoundCosts& k, int p, bool s) : c(k), pos(p), noisy(s), rate(k.rate(p)) {}
    float row() const { return c.step(d + 2, pos) - c.step(d + 1, pos); }   // ms of one more draft
    void add(float conf) { add_p(draft_chance(d, conf, noisy)); }
    void add_p(float p) {                                // a draft that holds with chance p when the ones before it held
        P *= p;
        gain += P - rate * row(), d++;
        if (gain > best) best = gain, use = d;
    }
    bool more() const { return d + 1 < MTPR && gain + P * MTP_NEXT - rate * (c.pass() + row()) > best; }
};

void Engine::feed(int seq, const std::vector<int>& toks, int next) {
    Impl& e = *m;
    MCHECK(e.cfg.mtp && e.tab, "feed() needs Config::mtp");
    const int N = std::min(e.cfg.rows, MTPR);
    for (size_t i = 0; i < toks.size(); i += N) {
        std::vector<Row> rows;
        std::vector<MtpRow> mr;
        const int p = e.spos[seq];
        for (size_t j = i; j < std::min(toks.size(), i + N); j++) rows.push_back({seq, p + (int)(j - i), toks[j]});
        step(rows), commit({{seq, (int)rows.size()}});
        if (e.sbad[seq]) check_bad(e.sbad[seq], seq, "the prompt");
        for (size_t j = 0; j < rows.size(); j++) mr.push_back({rows[j].pos, i + j + 1 < toks.size() ? toks[i + j + 1] : next, e.last.at[j]});
        e.mtp_wait(e.mtp_launch(mr, seq, rows.back().pos));
    }
}

// feed() for several sequences together: steps of up to 8 rows of each, as many sequences as Config::rows has places for, then one fill pass of the batch drafter for their MTP rows.
// Per piece 0, or where a NaN or Inf was (as bad_at): that sequence stops there, the others go on
std::vector<unsigned> Engine::feed_multi(const std::vector<Feed>& v) {
    Impl& e = *m;
    MCHECK(e.cfg.mtp && e.tab, "feed_multi() needs Config::mtp and steps with several rows");
    std::vector<size_t> at(v.size(), 0);
    std::vector<unsigned> bad(v.size(), 0);
    for (;;) {
        std::vector<Row> rows;
        std::vector<int> size, who;
        for (size_t i = 0; i < v.size(); i++) {
            if (bad[i] || at[i] >= v[i].toks.size()) continue;
            const int k = (int)std::min<size_t>(8, v[i].toks.size() - at[i]), p = e.spos[v[i].seq];
            size.push_back(k);
            if (!place_rows(size, e.cfg.rows).n) { size.pop_back(); continue; }
            who.push_back((int)i);
            for (int j = 0; j < k; j++) rows.push_back({v[i].seq, p + j, v[i].toks[at[i] + j]});
        }
        if (rows.empty()) break;
        step(rows);
        std::vector<std::pair<int, int>> acc;
        for (size_t w = 0; w < who.size(); w++) acc.push_back({v[who[w]].seq, size[w]});
        commit(acc);
        std::vector<BatchRow> in;
        for (size_t w = 0, o = 0; w < who.size(); o += size[w], w++) {
            const Feed& f = v[who[w]];
            size_t& a = at[who[w]];
            if ((bad[who[w]] = e.sbad[f.seq])) continue;
            for (int j = 0; j < size[w]; j++) in.push_back({f.seq, rows[o + j].pos, a + j + 1 < f.toks.size() ? f.toks[a + j + 1] : f.next, e.last.at[o + j]});
            a += size[w];
        }
        if (!in.empty()) e.batch_launch(in, SIZES[size_for((int)in.size())], true);   // ordered with the steps on the cards' streams: nobody waits for it
    }
    return bad;
}

// One round of decoding with drafts: a step, what counts of it, the commit, the passes for the next step. The text is that of plain steps: a draft only decides how many rows a step has.
// The tokens go to g.out right after the commit, before the passes, so that nobody waits for those. False: the text has ended (g.stop)
bool Engine::round(Gen& g) {
    Impl& e = *m;
    e.alive();
    MCHECK(e.cfg.mtp && e.tab, "decoding with drafts needs Config::mtp");
    MCHECK(g.seq >= 0 && g.seq < e.cfg.seqs && g.tok >= 0 && g.tok < VOCAB, "sequence %d or its token %d", g.seq, g.tok);
    int pos = e.spos[g.seq];
    if (g.left <= 0) { g.stop = Stop::length; return false; }
    if (pos >= e.cfg.ctx) { g.stop = Stop::context; return false; }
    const int D = std::min({g.o.depth, e.cfg.rows - 1, MTPR - 1});
    std::vector<int>& dr = g.drafts;
    LkSeq* lk = e.lks(g.seq);                                // lookup drafts (Config::lookup); 0: off
    if (lk && g.masks) lk->n = 0;                            // the caller's planned drafts
    const int lkn = lk ? lk->n : 0;                          // this step's drafts are copies
    auto mask = [&](size_t row) { return g.masks ? g.masks + row * (VOCAB / 32) : nullptr; };
    std::vector<Row> rows{{g.seq, pos, g.tok, true, mask(0)}};
    const int room = std::min(g.left, e.cfg.ctx - pos) - 1;   // rows that can still give a token
    if ((int)dr.size() > std::min(room, e.cfg.rows - 1)) dr.resize(std::max(std::min(room, e.cfg.rows - 1), 0));
    for (int x : dr) rows.push_back({g.seq, pos + (int)rows.size(), x, false, mask(rows.size())});
    const double t0 = now_s(), h0 = e.host_secs;
    const auto a = step(rows);
    const double ts = now_s();                               // the step's tokens are here
    const volatile u64* pst = pass_stamps(0);
    RoundCosts& rc = e.costs();
    rc.stepped((int)rows.size(), pos, (now_s() - t0) * 1e3);
    g.st.worst = std::max(g.st.worst, now_s() - t0), g.st.host += e.host_secs - h0;
    int n = 1;                                               // rows that count
    while (n < (int)rows.size() && a[n - 1] == rows[n].tok) n++;
    if (g.o.log && !lkn) for (int i = 1; i <= n && i < (int)rows.size(); i++) g.o.log->push_back({i, i < n, g.conf[i - 1]});
    bool end = false;
    for (int i = 0; i < n && !end; i++) if (a[i] < 0 || (g.o.eos >= 0 && a[i] == g.o.eos)) n = i + 1, end = true;   // a stop inside the accepted rows
    commit({{g.seq, n}});
    g.st.steps++, g.st.rows += rows.size(), g.st.hist[n - 1]++;
    const bool lost = a[n - 1] < 0;                          // NaN or Inf: the tokens before it are good
    g.out.insert(g.out.end(), a.begin(), a.begin() + n - lost);
    g.st.tokens += n - lost, g.left -= n - lost;
    if (lk) {
        if (lkn && rows.size() > 1) g.st.lk_steps++, g.st.lk_drafts += rows.size() - 1, g.st.lk_held += n - 1;
        lk_after(*lk, (int)rows.size() - 1, n);
        lk->h.add(a.data(), n - lost);                       // the history ends with the token the next step goes on with
    }
    if (g.ready) g.ready(g);
    if (lost) check_bad(e.sbad[g.seq], g.seq, "position " + std::to_string(pos + n - 1));
    // the rows that count enter the MTP cache with their true head inputs; the last one drafts
    std::vector<MtpRow> mr;
    for (int i = 0; i < n; i++) mr.push_back({pos + i, a[i], e.last.at[i]});
    pos += n, g.tok = a[n - 1];
    dr.clear(), g.conf.clear();
    double tl = now_s();
    unsigned tag = e.mtp_launch(mr, g.seq, pos - 1);
    g.st.passes++;
    if (end || g.left <= 0 || pos >= e.cfg.ctx) {
        e.mtp_wait(tag);
        g.stop = end ? Stop::eos : g.left <= 0 ? Stop::length : Stop::context;
        return false;
    }
    const bool noisy = e.noisy(g.seq);
    Depth dp(rc, pos, noisy);
    const LkCand lc = lk && D > 0 && !g.masks ? lk_cand(*lk, e.cfg, std::min(e.cfg.rows - 1, MTPR - 1)) : LkCand{};
    double tp = 0, tp0 = 0;
    for (int j = 0; j < D; j++) {
        const Draft d = e.mtp_wait(tag);
        const double tw = now_s();
        if (g_dlog) g_dlog->push_back({g.seq, pos, j, d.tok, (int)lroundf(d.conf * 16383.f)});
        pass_note(0, j ? 1 : 0, j ? 1 : n, (tw - tl) * 1e3, stamp_ms(pst, tag, {0}), (tl - (j ? tp0 : ts)) * 1e3);
        tp0 = tw;
        if (j) rc.passed((tw - tp) * 1e3);
        if (!j && lk_take(lc, d.tok)) {                      // copies in place of the chain, as many as pay by their running chance
            Depth dl(rc, pos, noisy);
            for (size_t i = 0; i < lc.dr.size(); i++) dl.add_p(i ? lk->p : std::max(lk->p, lc.dr[0] == d.tok ? draft_chance(0, d.conf, noisy) : 0.f));
            const int use = g.o.adapt ? dl.use : (int)lc.dr.size();
            if (use > 0) {
                dr.assign(lc.dr.begin(), lc.dr.begin() + use), g.conf.assign(use, LK_CONF), lk->n = use;
                break;
            }
        }
        dr.push_back(d.tok), g.conf.push_back(d.conf), dp.add(d.conf);
        if (j + 1 == D || pos + j + 1 >= e.cfg.ctx || (g.o.adapt && !dp.more())) break;
        tp = tl = now_s();
        tag = e.mtp_launch({}, g.seq, pos + j), g.st.passes++;
    }
    rc.round(n, (int)rows.size(), pos, (now_s() - t0) * 1e3);
    if (g.o.adapt && !(lk && lk->n)) dr.resize(dp.use);
    e.promo_pass(n);
    return true;
}

void Engine::lookup(int seq, const int* toks, int n, bool on) {
    const bool rest = !getenv("M5_LK_REST") || atoi(getenv("M5_LK_REST"));   // 0: the index of the copied drafts is made anew at every turn, as in 2.7.1 (1: kept between the turns of a conversation)
    Impl& e = *m;
    MCHECK(seq >= 0 && seq < e.cfg.seqs && n >= 0 && (toks || !n), "sequence %d, %d tokens", seq, n);
    LkSeq* l = e.lks(seq);
    if (!l) return;
    e.lk_rest.on = rest;
    if (n) e.lk_rest.begin(e.lk, seq, toks, n); else e.lk_rest.end(e.lk, seq);
    l->on = on && n;
}

std::vector<int> Engine::generate(int seq, int gen, const SpecOpt& o, SpecStats* st) {
    Gen g;
    g.seq = seq, g.tok = o.tok, g.left = gen, g.o = o;
    const double t0 = now_s();
    while (round(g)) {}
    g.st.secs = now_s() - t0, g.st.stop = g.stop;
    if (st) *st = g.st;
    return std::move(g.out);
}
