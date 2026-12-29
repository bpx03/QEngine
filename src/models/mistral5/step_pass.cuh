// The launches of the MTP passes: over the rows of one sequence (mtp_pass, step_mtp.cuh) and of many (batch_pass, step_batch.cuh). Piece of engine_cards.cuh.
// the launches of a pass with R rows, the last of them (at) drafts
void CardsImpl::mtp_pass(Card& d, int R, int cap, int form) {
    const Card& k = c[d.r];
    const Layer& l = d.L[0];
    const Mtp& q = mx[d.r];
    const int r = d.r, at = R - 1, Er = ER[r], nh = NHQ[r], fq = cfg.fp8_act, na = Ar::blocks;
    d.labs.clear(), d.nr = R, d.mr = R > 1;
    int ns = 0;
    auto sig = [&] { return d.sig + ns++ * 32; };
    auto dep = [&](const auto& j, unsigned* wc, int wn, unsigned* dc) { return Dep<std::decay_t<decltype(j)>>{j, wc, dc, ctl(d), wn}; };
    auto one = [&](const auto& j) { return One<std::decay_t<decltype(j)>>{j, at}; };
    // exchanges of the one-row jobs: in the receive slots of row 0, whatever `at` is, so that every pass uses them
    auto ex = [&](u64 off, int idx, int slot, int row) { Ex e{}; for (int g = 0; g < NG; g++) e.wr[g] = mt[g].recv + off - row * RBT; e.rd = d.recv + off - row * RBT, e.ctl = ctl(d), e.cnt = &d.ctl->step - row, e.rank = r, e.idx = idx, e.slot = slot; return e; };
    const int np = d.spread(82);
    auto pf = [&](const char* m) { return Pf{m, 3 << 20, np}; };
    // all-reduce number idx of a pass: partials p0 (+ p1) into stream 0 (new: in place of what it holds), then the reads
    auto ar = [&](int idx, const float* p0, const float* p1, bool fresh, const Read& r1, const Read* r2, bool ln) {
        ArP a{};
        a.where = a.next = 1, a.e = ex(RB0, idx, idx, fresh ? 0 : at), a.e.cnt = fresh ? ctl(d)->cnt : a.e.cnt, a.flags = AR_X | AR_W | AR_R1 | (r2 ? AR_R2 : 0) | (ln ? AR_LN : 0);
        a.p0 = p0, a.p1 = p1, a.np = 1, a.ps = p0 == d.psh ? NPS * RS : RS, a.R = d.R;
        a.ret[0] = fresh ? 0.f : 1.f, a.wc[0] = 1.f;       // streams 1 and 2 stay zero
        a.r1 = {r1.nw, d.x1, d.ss1, {r1.c[0], r1.c[1], r1.c[2]}};
        if (r2) a.r2 = {r2->nw, d.x2, d.ss2, {r2->c[0], r2->c[1], r2->c[2]}};
        return a;
    };

    // ---- inputs, mtp_linear
    {
        const MtpBegin b{ctl(d), mtab, d.sig, MSIG, emb, k.x1, q.h, k.ss1, d.sso, q.ne, q.nh, q.in, R, fq, r == 0 ? stamps[0] : nullptr};
        launch(d, "P0 begin", 384, jobs(b, MtpBegin::blocks(R), one(Pf{q.lin.p, 2 << 20, d.spread(41)}), d.spread(41)), 0);
        using W = TcR<F8, MTL_CH, MTL_NW, E_RAW, IN_RAW>;
        const int T = 128, nw = grid<W>(H, T), nar = ArR::blocks(R, T);
        unsigned *rW = sig(), *cW = sig();
        GemvP g = gemv(q.lin, q.in + r * MTC, MXS, d.pwo, RS, nullptr, 1);
        g.nr = R, g.fq = fq, g.ctl = ctl(d);
        W w{};
        w.p = g, w.rc = rW;
        launch(d, "P1 lin>ar|pf", T, jobs(dep(w, nullptr, 0, cW), nw, ArR{ar(0, d.pwo, nullptr, true, l.mix, &l.sc, true), R, rW, 8}, nar, dep(one(pf(l.gdp.p)), cW, nw, nullptr), np), q.lin.bytes(), nw, {{"lin", 0, nw}, {"ar", nw, nar}});
    }
    // ---- mixer, routed experts beside it
    auto mqa = [&](auto form, auto spl) {
        constexpr int F = decltype(form)::value;
        constexpr int SPL = decltype(spl)::value;
        using Q = TcR<F8, 1, 12, E_RAW>; using P = Prep<F8, IN_RMS>; using PL = Prep<F8, IN_LN>;
        const bool scan = cap > cfg.topk && !d.lastk, own = cap > cfg.topk || d.ram;
        const float* yq = d.y + nh * 256 + 512;
        unsigned *cP = sig(), *cQ = sig(), *cX = sig(), *cG = sig();
        GemvP g1 = gemv(l.gdp, d.x1, RS, d.y, YS, d.ss1, H), gdb = gemv(l.db, d.x1, RS, d.ydb, DBS, d.ss1, H), giq = gemv(l.iq, d.x1, RS, (void*)yq, YS, d.ss1, H);
        for (GemvP* g : {&g1, &gdb, &giq}) g->nr = R, g->fq = fq, g->ctl = ctl(d);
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
                  s3 = scan ? (cap / Scan<>::rpw + T1 / 32 - 1) / (T1 / 32) : 0, b3 = np1 + np2 + n3 + 1 + d3;
        const Scan<true> sc{{l.ik, yq, d.ydb, l.kw, l.kb, ctl(d), d.isc, fq, d.pages(), cap}};
        const SplitJobs<F, SPL> sj = d.split ? split_jobs<F, SPL>(mt, d, k, l, nh, cap, cfg, &d.ctl->step - at, 250, at, 1) : SplitJobs<F, SPL>{};
        unsigned* cS = cX + 8;
        if (q1) {
            launch(d, "P2 qkv|rd>gat", T1, jobs(dep(BfRowR{rd}, nullptr, 0, cG), n3, dep(one(gat), cG, n3, nullptr), 1, dep(BfRowR{gdb}, nullptr, 0, cX), d3, dep(Q1{g1}, nullptr, 0, cX), q3, dep(one(sj.qa), cX, d3 + q3, nullptr), QAll::blocks(T1)),
                   l.gdp.bytes() + l.db.bytes() + l.rd.bytes(), n3, {{"rd", 0, n3}, {"gather", n3, 1}, {"qkv", n3 + 1 + d3, q3}, {"q all", n3 + 1 + d3 + q3, 1}});
        } else if (d.split) {
            auto in = sj.in;
            const int s4 = scan ? (split_scan(d, cap) / 8 + T1 / 32 - 1) / (T1 / 32) : 0, sn = in.nblk = scan ? in.blocks(1, split_words(d, cap), T1) : 0;
            launch(d, "P2 qkv>scan|rd>gat", T1, jobs(prep(P{}, g1, d.xp, cP), np1, prep(PL{}, giq, d.xq, cQ), np2, dep(BfRowR{rd}, nullptr, 0, cG), n3, dep(one(gat), cG, n3, nullptr), 1, dep(BfRowR{gdb}, nullptr, 0, cX), d3,
                   dep(rows(g1, d.xp, cP, np1), nullptr, 0, cX), q3, dep(rows(giq, d.xq, cQ, np2), nullptr, 0, cX), i3, dep(one(Scan<true, SPL>{sj.sc}), cX, d3 + q3 + i3, nullptr), s4, dep(one(sj.qa), cX, d3 + q3 + i3, nullptr), QAll::blocks(T1), in, sn),
                   l.gdp.bytes() + l.db.bytes() + l.rd.bytes() + (scan ? l.iq.bytes() + (double)cap / NG * KvI::ixb : 0), np1 + np2 + n3, {{"prep", 0, np1 + np2}, {"rd", np1 + np2, n3}, {"gather", np1 + np2 + n3, 1}, {"qkv", b3, q3 + i3}, {"scan", b3 + q3 + i3, s4}, {"q all", b3 + q3 + i3 + s4, 1}, {"scores in", b3 + q3 + i3 + s4 + 1, sn}});
        } else launch(d, "P2 qkv>scan|rd>gat", T1, jobs(prep(P{}, g1, d.xp, cP), np1, prep(PL{}, giq, d.xq, cQ), np2, dep(BfRowR{rd}, nullptr, 0, cG), n3, dep(one(gat), cG, n3, nullptr), 1, dep(BfRowR{gdb}, nullptr, 0, cX), d3,
               dep(rows(g1, d.xp, cP, np1), nullptr, 0, cX), q3, dep(rows(giq, d.xq, cQ, np2), nullptr, 0, cX), i3, dep(one(sc), cX, d3 + q3 + i3, nullptr), s3),
               l.gdp.bytes() + l.db.bytes() + l.rd.bytes() + (scan ? l.iq.bytes() + (double)cap * KvI::ixb : 0), np1 + np2 + n3, {{"prep", 0, np1 + np2}, {"rd", np1 + np2, n3}, {"gather", np1 + np2 + n3, 1}, {"qkv", b3, q3 + i3}, {"scan", b3 + q3 + i3, s3}});

        using E1 = Tc<F4, 3, 1, E_ACT>; using E2 = Col<F4, 4, 4>; using W = Tc<F8, WOM_CH, 2, E_RAW>;
        GemvP e1 = gemv(l.ew1, d.lat, LAT, d.a1, A1S, nullptr, 1), e2 = gemv(l.ew2, d.a1, A1S, d.w2p, W2S, nullptr, 1), gwo = gemv(l.wo, d.xo, XOS, d.pwo, RS, nullptr, GV);
        gwo.fq = fq, e1.ids = XTAB ? d.xn(0) : d.ids, e2.ids = XTAB ? d.xn(1) : d.ids, e1.ew = d.ew, e1.rpe = Er, e1.estride = l.ew1.bytes(), e1.rows = TOPK * Er, e2.estride = l.ew2.bytes(), e2.xstride = Er * 2;
        const double be1 = (double)TOPK * l.ew1.bytes(), be2 = (double)TOPK * l.ew2.bytes();
        const int T = 128, nsel = scan ? (cap + 4095) / 4096 : 0, ne1 = grid<E1>(e1.rows, T), ne2 = E2::blocks(LAT, 0, TOPK), nwo = grid<W>(H, T), nl = LatAr::threads / T, nb1 = nsel > 1 ? d.spread(82) : ne1;
        const Select sl{{d.isc, d.sel, d.selg - at * SEL_G, ctl(d), cap, nsel, cfg.topk, 0, &d.ctl->step - at}};
        const KvPut<F> put{{l.kv, l.ik, d.y, d.ydb, l.kw, l.kb, ctl(d), nh, d.pages()}};
        const bool nf = (form & 1) && d.split && d.ram && own;   // the rows from host memory behind the put and the list of rows, in their launch
        if (nf) {
            unsigned* cN = sig();
            auto nd = sj.need;
            nd.nb = 16;
            launch(d, "P3 sel|kv>need|e1", T, jobs(dep(one(sl), nullptr, 0, cS), nsel, dep(sj.put, nullptr, 0, cN), 1, Dep<One<decltype(sj.own)>>{one(sj.own), cS, cN, ctl(d), nsel}, 1, dep(one(nd), cN, R + 1, nullptr), nd.nb, one(Lp<E1>{{e1}, ne1, nb1}), nb1), be1, -1,
                   {{"select", 0, nsel}, {"kv", nsel, R}, {"need", nsel + R + 1, nd.nb}, {"e1", nsel + R + 1 + nd.nb, nb1}}, nsel);
        } else if (d.split) launch(d, "P3 sel|kv|e1", T, jobs(dep(one(sl), nullptr, 0, cS), nsel, sj.put, 1, dep(one(sj.own), cS, nsel, nullptr), own ? 1 : 0, one(Lp<E1>{{e1}, ne1, nb1}), nb1), be1, -1, {{"select", 0, nsel}, {"kv", nsel, R}, {"e1", nsel + R + own, nb1}}, nsel);
        else launch(d, "P3 sel|kv|e1", T, jobs(one(sl), nsel, put, 1, one(Lp<E1>{{e1}, ne1, nb1}), nb1), be1, -1, {{"select", 0, nsel}, {"kv", nsel, R}, {"e1", nsel + R, nb1}}, nsel);
        if (d.split && d.ram && !nf) launch(d, "P3n need", 256, jobs(one(sj.need), Need::NB), 0);
        unsigned *cM = sig(), *cW = sig();
        const AttnP ap{l.kv, scan ? d.sel : nullptr, d.y, d.part, d.xo, ctl(d), nh, cfg.topk, fq, d.pages(), 1};
        constexpr int na4 = NGRP * Attn<F>::blocks;
        if (d.split) launch(d, "P4 attn>mrg|e2", T, jobs(dep(sj.attn(na4), nullptr, 0, cM), na4, dep(one(sj.mg), cM, na4, nullptr), sj.mg.blocks, one(E2{e2, TOPK}), ne2), (double)std::min(cfg.topk, cap) * KvF<F>::kvb + be2, -1,
                            {{"attn", 0, na4}, {"merge", na4, sj.mg.blocks}, {"e2", na4 + sj.mg.blocks, ne2}});
        else launch(d, "P4 attn>mrg|e2", T, jobs(dep(one(Attn<F>{ap}), nullptr, 0, cM), Attn<F>::blocks, dep(one(Merge{ap}), cM, Attn<F>::blocks, nullptr), Merge::blocks, one(E2{e2, TOPK}), ne2), (double)std::min(cfg.topk, cap) * KvF<F>::kvb + be2, -1,
               {{"attn", 0, 64}, {"merge", 64, 24}, {"e2", 88, ne2}});
        launch(d, "P5 wo>ar|lat_ar|pf", T, jobs(dep(one(W{gwo}), nullptr, 0, cW), nwo, one(LatAr{{ex(RB2, 0, 0, at), d.w2p, l.lnw, d.latn, d.ssl}}), nl, dep(one(Ar{ar(1, d.pwo, nullptr, false, l.ffn, nullptr, false)}), cW, nwo, nullptr), na, dep(one(pf(l.s1.p)), cW, nwo, nullptr), np),
               l.wo.bytes(), nwo + nl, {{"wo", 0, nwo}, {"ar", nwo + nl, na}});
    };
    split_pick(d, mqa);
    if (d.probe) return;                                  // on paper: no selection from here on
    // ---- shared expert and latent up; the head input goes to a place of its own
    {
        using S1 = Tc<F8, 2, 6, E_ACT, IN_RMS>; using S2 = W2Shared; using U = BfG<M5_UPG>;
        GemvP s1 = gemv(l.s1, d.x1, RS, d.as, ASS, d.ss1, H), s2 = gemv(l.s2, d.as, ASS, d.psh, NPS * RS, nullptr, 1), up = gemv(l.up, d.latn + LATR * r, LAT, d.pup, RS, d.ssl, LAT);
        s1.fq = s2.fq = fq, s2.w = l.s2c, s2.ctl = ctl(d);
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
            launch(d, "P7 proj>screen", 128, jobs(dep(one(DraftProj{(const char*)q.u, q.h, d.ub}), nullptr, 0, cZ), nz, one(DraftScreen8{q.low, d.ub, d.best, ctl(d), cZ, nz, VR[r], nb * 4}), nb), (double)VR[r] / 8 * DT8 + DR * 6144.0, -1, {{"proj", 0, nz}, {"screen", nz, nb}});
        } else launch(d, "P7 screen", 128, jobs(one(DraftScreen{h, d.ub}), nb), (double)VR[r] / 4 * HT4);
        HeadP p{};
        p.e = ex(RB3, 0, 0, 0), p.best = d.best, p.base = VR0[r], p.rows = VR[r], p.head = k.head.p, p.x = q.h, p.sc = d.cand, p.top = d.top, p.ctl = ctl(d), p.outr = r == 0 ? mout : nullptr;
        const int n = DraftRescore::blocks;
        MCHECK(ns * 32 <= MSIG, "counters of a pass");
        launch(d, "P8 draft", 128, jobs(Dep<One<DraftRescore>>{{{p, nb * 4}, 0}, nullptr, cH, ctl(d), 0}, n, Dep<DraftEnd>{{p, q.u ? nullptr : d.ub, d.sso, nb * 4, at, r == 0 ? stamps[0] : nullptr}, cH, nullptr, ctl(d), n}, 1), DC * 6144.0, n, {{"rescore", 0, n}, {"end", n, 1}});
    }
}

void CardsImpl::batch_pass(Card& d, int cap, bool fill) {
    const Layer& l = d.L[0];
    const Mtp& q = mx[d.r];
    const int R = d.nr, r = d.r;
    static const Write fresh{{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}};
    d.labs.clear();
    unsigned *rW = d.sig, *cW = d.sig + 32, *cP = d.sig + 64, *cZ = d.sig + 2 * SIGB * 32, *cH = cZ + 32;
    auto dep = [&](const auto& j, unsigned* wc, int wn, unsigned* dc) { return Dep<std::decay_t<decltype(j)>>{j, wc, dc, ctl(d), wn}; };
    launch(d, "B0 rows", 128, jobs(RowsIn{ctl(d), btab, d.sig, 3 * SIGB * 32, R, !fill}, RowsIn::blocks(3 * SIGB * 32, 128), CountFull{q.full, fill ? 0 : R}, 1), 0);
    launch(d, "B1 in|pf", 384, jobs(MtpInR{ctl(d), bsrc, emb, c[r].x1, d.x1, c[r].ss1, d.ss1, q.ne, q.nh, q.inb, cfg.fp8_act, r == 0 ? stamps[1] : nullptr}, 2, One<Pf>{{q.lin.p, 2 << 20, d.spread(41)}, 0}, d.spread(41)), 0);
    {
        using W = TcR<F8, MTL_CH, MTL_NW, E_RAW, IN_RAW>;
        const int T = 128, nw = grid<W>(H, T), nar = ArR::blocks(R, T), uw = units<W>(R);
        W w{};
        w.p = gemv(q.lin, q.inb + r * MTC, MXS, d.pwo, RS, nullptr, 1), w.p.nr = R, w.p.fq = cfg.fp8_act, w.p.ctl = ctl(d), w.rc = rW;
        ArP a0 = ar(d, 0, d.pwo, nullptr, &fresh, &l.mix, fill ? nullptr : &l.sc, true);
        a0.e.cnt = ctl(d)->cnt;                             // the one exchange that fill passes run too
        launch(d, "B2 lin>ar|pf", T, jobs(dep(w, nullptr, 0, cW), nw, ArR{a0, R, rW, 8 * uw}, nar, dep(One<Pf>{{l.gdp.p, 2 << 20, d.spread(82)}, 0}, cW, nw * uw, nullptr), d.spread(82)), q.lin.bytes(), nw * uw,
               {{"lin", 0, nw * uw}, {"ar", nw * uw, nar}});
    }
    if (fill) {                                            // q, k, v and the index key of every row, as in rows_block
        auto kv = [&](auto form, auto spl) {
            constexpr int F = decltype(form)::value;
            using P = Prep<F8, IN_RMS>; using Q = TcR<F8, 1, 12, E_RAW>;
            GemvP g1 = gemv(l.gdp, d.x1, RS, d.y, YS, d.ss1, H), gdb = gemv(l.db, d.x1, RS, d.ydb, DBS, d.ss1, H);
            for (GemvP* g : {&g1, &gdb}) g->nr = R, g->fq = cfg.fp8_act, g->ctl = ctl(d);
            P p; p.p = {g1, d.xp, d.xs, d.rout};
            Q z{}; z.p = g1, z.xp = d.xp, z.xs = d.xs, z.rout = d.rout, z.wc = cP, z.wn = P::blocks(R, 96, 384);
            launch(d, "F1 kv", 384, jobs(dep(p, nullptr, 0, cP), z.wn, BfRowR{gdb}, grid<BfRowR>(l.db.rows, 384), z, grid<Q>(l.gdp.rows, 384)), l.gdp.bytes() + l.db.bytes());
            if (d.split) launch(d, "F2 put", 128, jobs(split_jobs<F, decltype(spl)::value>(mb, d, c[r], l, NHQ[r], cfg.topk, cfg, cnt(d), 251, -1, 1).put, 1), 0);
            else launch(d, "F2 put", 128, jobs(KvPut<F>{{l.kv, l.ik, d.y, d.ydb, l.kw, l.kb, ctl(d), NHQ[r], d.pages()}}, 1), 0);
        };
        split_pick(d, kv);
        return;
    }
    rows_block(d, 1, cap);
    HeadP p{};
    for (int g = 0; g < NG; g++) p.e.wr[g] = mb[g].recv + RB3;
    p.e.rd = d.recv + RB3, p.e.ctl = ctl(d), p.e.cnt = ctl(d)->cnt, p.e.rank = r, p.e.idx = 200;
    p.best = d.best, p.base = VR0[r], p.rows = VR[r], p.head = c[r].head.p, p.x = d.x1, p.sc = d.cand, p.ctl = ctl(d), p.outr = r == 0 ? bout : nullptr;
    const int ns = d.spread(164, HWARPS / 4);
    const int T = 128;
    int nwarps = ns * 4;
    if (q.u) {
        Mat u; u.p = (char*)q.u, u.rows = DR, u.nb = H / 32, u.fmt = BF;
        GemvP g = gemv(u, d.x1, RS, q.z, DR, d.ss1, H);
        g.nr = R, g.ctl = ctl(d);
        const int nz = d.spread(82);
        launch(d, "B7 proj>screen", 256, jobs(dep(BfW<>{g, nz}, nullptr, 0, cZ), nz), DR * 6144.0);
        launch(d, "B8 screen", T, jobs(DraftScreenR{q.low, q.z, d.best, ctl(d), cH + 32, 0, VR[r], R, ns}, ns), (double)VR[r] / 8 * DT8);
    } else {                                               // the full head's screen, with the bounds as scores
        GemvP h{};
        h.w = c[r].head4, h.x = d.x1, h.xr = RS, h.y = d.best, h.yr = HWARPS, h.rows = VR[r], h.ust = ns * 4, h.nr = R;
        launch(d, "B8 screen", T, jobs(ScreenR<MAXR / 8>{h, d.ub}, ns), (double)VR[r] / 4 * HT4);
    }
    launch(d, "B9 draft", T, jobs(dep(DraftRescoreR{p, nwarps}, nullptr, 0, cH), DraftRescoreR::blocks, dep(DraftEndR{p, d.ss1, r == 0 ? stamps[1] : nullptr}, cH, DraftRescoreR::blocks * R, nullptr), 1), DC * 6144.0 * R);
}
