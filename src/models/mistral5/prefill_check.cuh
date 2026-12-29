// Measurements and checks of the prefill: the parts alone, and the state after a prompt against the token-by-token path.
// Piece of engine.cu.
// What the parts can do alone, on the real weights: each GEMM at a full lane, the links with all cards pulling
void Engine::Impl::Prefill::bench() {
    const int T = cap, b = 4;                            // block 4: GDP and MoE, the shape most blocks have
    Card& k = e.c[0]; PfCard& p = c[0];
    double ms_tok = 0;                                   // of one token on one card, all GEMMs
    auto time = [&](const char* name, double gmac, double count, auto f) {
        k.use();
        f(); CU(cudaStreamSynchronize(k.s));
        const double t0 = now_s();
        for (int i = 0; i < 8; i++) f();
        CU(cudaStreamSynchronize(k.s));
        const double ms = (now_s() - t0) / 8 * 1e3;
        ms_tok += ms / T * count;
        printf("  %-28s %8.3f ms  %6.1f TFLOP/s  x %2.0f per token\n", name, ms, 2 * gmac / ms, count);
    };
    std::vector<int> ids(chunk + 1);
    for (int i = 0; i <= chunk; i++) ids[i] = (i * 7919) % 100000;
    need_part();
    if (xfown) cards([&](int, Card& c, PfCard& q) { q.xf = c.seen<bf16>((u64)chunk * H); }), xfown = false;   // the bench puts inputs of whole lanes there
    if (!p.ry[0]) k.use(), p.ry[0] = k.mal<float>((u64)chunk * RTR[0]), p.rz[0] = k.mal<bf16>((u64)chunk * LATR);   // the owner form has none
    start(chunk, ids.data());
    for (auto& n : lanes()) coll(n, nullptr, 0, 2, b);
    for (auto& n : lanes()) coll(n, nullptr, 0, 1, b);
    sync();
    k.use();
    const Layer& L = k.L[b];
    printf("GEMMs alone, card 0, %d tokens\n", T);
    PfCut a = cut(0);
    float* Y = a.get<float>((u64)T * YS);
    bf16* as = a.get<bf16>((u64)T * std::max(DFR, ER[0]));
    const double t = T * 1e-9;
    auto g = [&](const PfG& q) { if (e.cfg.gdp8) gemm<I8, P_RAW>(k, q); else gemm<BF, P_RAW>(k, q); };
    time("GDP q k v gate", t * (4 * GQR + 4 * GOR) * H, 32, [&] { g(mk(L.gdp, p.xm, H, T, Y, YS)); });
    if (e.cfg.gdp8) {                                    // normal inputs, the error against the bf16 form
        std::mt19937 rng(1);
        std::normal_distribution<float> nd;
        std::vector<bf16> v((size_t)T * H);
        for (bf16& z : v) { const float f = nd(rng); unsigned u; memcpy(&u, &f, 4); z = (bf16)(u >> 16); }
        CU(cudaMemcpy(p.xf, v.data(), v.size() * 2, cudaMemcpyHostToDevice));
        char* x8 = (char*)p.part;
        k_pf_x8<<<T, 384, 0, k.s>>>(p.xf, x8);
        std::vector<float> y0((size_t)T * YS), y1(y0.size());
        gemm<I8, P_RAW>(k, mk(L.gdp, p.xf, H, T, Y, YS));
        CU(cudaMemcpy(y0.data(), Y, y0.size() * 4, cudaMemcpyDeviceToHost));
        time("GDP q k v gate, INT8 inputs", t * (4 * GQR + 4 * GOR) * H, 0, [&] { dense8(k, mk(L.gdp, nullptr, H, T, Y, YS), x8); });
        CU(cudaMemcpy(y1.data(), Y, y1.size() * 4, cudaMemcpyDeviceToHost));
        double d = 0, n = 0;
        for (size_t i = 0; i < y0.size(); i++) d += (y1[i] - y0[i]) * (double)(y1[i] - y0[i]), n += (double)y0[i] * y0[i];
        printf("  INT8 against bf16 inputs: relative error %.2e\n", std::sqrt(d / n));
    }
    const bool of = e.own & OWN_FFN && e.own & OWN_DENSE && e.own & OWN_WO;
    if (of) for (int m : {T / NG, 604 / NG}) {           // the owner's products: its third of the tokens, whole matrices
        const double u = m * 1e-9, x = m == T / NG;
        PfG w = mk(L.wo, nullptr, GOR, m, p.part, H);
        w.w = L.fwo, w.nb *= NG;
        for (int i = 0; i < NG; i++) w.xg[i] = p.xm + (u64)i * m * GOR;
        printf(" the owner's, %d tokens\n", m);
        [&]<size_t... I>(std::index_sequence<I...>) { (time(("wo in blocks of " + std::to_string(PF_I8W[I].wb) + " x " + std::to_string(PF_I8W[I].n)).c_str(), u * H * 1536, 0, [&] { gemm_as<I8S, P_RAW, false, PF_I8W[I].wb, PF_I8W[I].n>(k, w, nullptr); }), ...); }(std::make_index_sequence<std::size(PF_I8W)>());
        time("GDP wo", u * H * 1536, 31 * x, [&] { gemm<I8S, P_RAW>(k, w); });
        time("shared w1", u * 4096 * H, 28 * x, [&] { gemm<F8, P_FP8>(k, mk(L.fs1, p.xm, H, m, as, 4096)); });
        PfG v = mk(L.fs2, as, 4096, m, p.part, H);
        v.ts[0] = p.ss[0], v.tn = LAT, v.w2 = L.fup, v.nb2 = LAT / 32, v.x2 = p.lx;
        time("shared w2, latent up", u * (4096 + LAT) * H, 28 * x, [&] { gemm<F8, P_RAW, true>(k, v); });
    } else {
    MCHECK(!(e.own & OWN_FFN), "--pf-bench knows the forms M5_OWN_FFN=0 and 2, this start has %d", e.own);   // (the slices of w2 are gone)
    time("GDP wo", t * H * GOR, 31, [&] { g(mk(L.wo, p.xm, H, T, p.part, H)); });
    time("shared w1", t * ER[0] * H, 28, [&] { gemm<F8, P_FP8>(k, mk(L.s1, p.xf, H, T, as, ER[0])); });
    time("shared w2", t * ER[0] * H, 28, [&] { gemm<F8, P_RAW>(k, mk(L.s2, as, ER[0], T, p.part, H)); });
    }
    const Layer& D = k.L[0];
    if (of) {
        const int m = T / NG;
        const double u = m * 1e-9;
        time("dense w1", u * 12288 * H, 3, [&] { gemm<F8, P_FP8>(k, mk(D.fs1, p.xm, H, m, as, 12288)); });
        time("dense w2", u * 12288 * H, 3, [&] { gemm<F8, P_RAW>(k, mk(D.fs2, as, 12288, m, p.part, H)); });
    } else {
        time("dense w1", t * DFR * H, 3, [&] { gemm<F8, P_FP8>(k, mk(D.s1, p.xf, H, T, as, DFR)); });
        time("dense w2", t * DFR * H, 3, [&] { PfG q = mk(D.s2, as, DFR, T, p.part, H); q.rows = H; gemm<F8, P_RAW>(k, q); q.w += D.s2.bytes() / 2, q.x += DFR / 2; gemm<F8, P_ADD>(k, q); });
    }
    time("router, latent down", t * (RTR[0] + LATR) * H, 28, [&] { PfG q = mk(L.rd, p.xf, H, T, p.ry[0], RTR[0]); q.y2 = p.rz[0], q.nr = RTR[0]; gemm<BR, P_RD>(k, q); });
    if (!of) time("latent up", t * LATR * H, 28, [&] { gemm<BR, P_ADD>(k, mk(L.up, p.lx, LATR, T, p.part, H)); });
    PfCut a2 = cut(0);                                   // experts: every expert as often as any other
    bf16 *lat = a2.get<bf16>((u64)T * LAT), *a1 = a2.get<bf16>((u64)T * TOPK * ER[0]);
    float *o2 = a2.get<float>((u64)T * TOPK * LAT), *w = a2.get<float>(T * TOPK), *ew = a2.get<float>(T * TOPK), *ls = a2.get<float>(T);
    unsigned char* ye = a2.get<unsigned char>((u64)T * TOPK * 8);
    std::vector<char> x8((size_t)T * LAT);
    int *rid = a2.get<int>(T * TOPK), *row = a2.get<int>(T * TOPK), *inv = a2.get<int>(T * TOPK), *ul = a2.get<int>(3 * (T * TOPK / PF_TOK + NEXP)), *nu = a2.get<int>(1);
    std::vector<int> ri(T * TOPK);
    for (int i = 0; i < T * TOPK; i++) ri[i] = i % NEXP;
    CU(cudaMemcpy(rid, ri.data(), ri.size() * 4, cudaMemcpyHostToDevice));
    std::vector<float> we(T * TOPK, RSCALE / TOPK), mx(T);
    std::vector<bf16> la((size_t)T * LAT);               // normal inputs, for the comparison below
    std::mt19937 rng(1);
    std::normal_distribution<float> nd;
    std::vector<float> lv(la.size());
    for (size_t i = 0; i < la.size(); i++) { const float v = nd(rng); unsigned u; memcpy(&u, &v, 4); la[i] = (bf16)(u >> 16), u &= 0xffff0000u; memcpy(&lv[i], &u, 4); mx[i / LAT] = std::max(mx[i / LAT], std::fabs(lv[i]) / 127.f); }
    for (size_t n = 0; n < (size_t)T; n++) for (int c = 0; c < LAT; c++) x8[n * LAT + xl8(c)] = (char)std::lrintf(lv[n * LAT + xperm(c)] / mx[n]);
    CU(cudaMemcpy(ew, we.data(), we.size() * 4, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(lat, la.data(), la.size() * 2, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(ls, mx.data(), mx.size() * 4, cudaMemcpyHostToDevice));
    k_pf_plan<<<1, 1024, 0, k.s>>>(rid, ew, T * TOPK, row, w, inv, ul, nu, PF_TOK, nullptr, nullptr, NEXP M5_PROMO_HITS(1, k.L[0]));
    PfG g1 = mk(L.ew1, lat, LAT, 0, a1, ER[0]), g2 = mk(L.ew2, a1, ER[0], 0, o2, LAT);
    g1.estride = L.ew1.bytes(), g2.estride = L.ew2.bytes(), g1.xi = row, g1.ew = w;
    if constexpr (XTAB) g1.am = g2.am = (const char*)L.xt, g1.a0 = 0, g2.a0 = 1;
    for (PfG* q : {&g1, &g2}) q->ul = ul, q->nu = nu, q->units = T * TOPK / PF_TOK + NEXP;
    time("expert w1", t * TOPK * ER[0] * LAT, 28, [&] { gemm<F4, P_EXP>(k, g1); });
    time("expert w2", t * TOPK * ER[0] * LAT, 28, [&] { gemm<F4C, P_RAW>(k, g2); });
    if (L.lo1) bench8(b);
    printf("all GEMMs (without the 8 MQA blocks' own): %.2f us per token and card = %.0f tok/s\n", ms_tok * 1e3, 1e3 / ms_tok);
    const u64 bytes = std::min<u64>((u64)cap * H * 2, 64 << 20);
    const auto link = [&](bool both) {
        sync();
        const double t0 = now_s();
        for (int i = 0; i < 8; i++) cards([&](int r, Card&, PfCard& q) { for (int j = 1; j < NG; j++) { const int s = (r + (both ? j : 1)) % NG; pull(q.cs[0], q.xm, r, c[s].xf, s, bytes); } });
        sync();
        return 16 * bytes / (now_s() - t0) * 1e-9;
    };
    printf("links: every card pulls from its neighbour %.1f GB/s, from both in turn %.1f GB/s in per card\n", link(false), link(true));
}

// The INT8 expert GEMMs with Q tokens, on normal inputs: rates, and the error of w2's output against the bf16 form
void Engine::Impl::Prefill::bench8(int b) {
    Card& k = e.c[0];
    const Layer& L = k.L[b];
    for (int Q : {cap, chunk}) {
        const int N = Q * TOPK, B = std::min(Q, cap), M = B * TOPK;   // B: tokens the bf16 form has room for
        std::mt19937 rng(1);
        std::normal_distribution<float> nd;
        std::vector<int> ri(N);
        for (int i = 0; i < N; i++) ri[i] = i % NEXP;
        std::vector<bf16> la((size_t)Q * LAT);
        std::vector<char> x8(la.size());
        std::vector<float> st(Q), we(N, RSCALE / TOPK), y0, v(LAT);
        for (int n = 0; n < Q; n++) {
            float m = 0;
            for (int c = 0; c < LAT; c++) { const float z = nd(rng); unsigned u; memcpy(&u, &z, 4); u &= 0xffff0000u, la[(size_t)n * LAT + xperm(c)] = (bf16)(u >> 16), memcpy(&v[c], &u, 4), m = std::max(m, std::fabs(v[c])); }
            st[n] = m / 127.f;
            for (int c = 0; c < LAT; c++) x8[(size_t)n * LAT + xl8(c)] = (char)std::lrintf(v[c] / st[n]);
        }
        std::vector<int> inv0(N), inv1(N);
        auto plan = [&](PfCut& a, int n, int*& row, float*& w, int*& ul, int*& nu, std::vector<int>& iv, const float* ls = nullptr, float2** fu = nullptr) {   // fu: lists by unit
            const u64 nu8 = ls ? (u64)(n / PF_TOK + NEXP) * PF_TOK : n;
            int *rid = a.get<int>(n), *inv = a.get<int>(n); float* ew = a.get<float>(n);
            row = a.get<int>(nu8), w = ls ? nullptr : a.get<float>(n), ul = a.get<int>(3 * (n / PF_TOK + NEXP)), nu = a.get<int>(1);
            if (ls) *fu = a.get<float2>(nu8);
            CU(cudaMemcpy(rid, ri.data(), (size_t)n * 4, cudaMemcpyHostToDevice));
            CU(cudaMemcpy(ew, we.data(), (size_t)n * 4, cudaMemcpyHostToDevice));
            k_pf_plan<<<1, 1024, 0, k.s>>>(rid, ew, n, row, w, inv, ul, nu, PF_TOK, ls, ls ? *fu : nullptr, NEXP M5_PROMO_HITS(1, k.L[0]));
            CU(cudaMemcpy(iv.data(), inv, (size_t)n * 4, cudaMemcpyDeviceToHost));
        };
        auto pair = [&](int n, int* row, float* w, int* ul, int* nu) {
            PfG g1 = mk(L.ew1, nullptr, LAT, 0, nullptr, ER[0]), g2 = mk(L.ew2, nullptr, ER[0], 0, nullptr, LAT);
            g1.estride = L.ew1.bytes(), g2.estride = L.ew2.bytes(), g1.xi = row, g1.ew = w;
    if constexpr (XTAB) g1.am = g2.am = (const char*)L.xt, g1.a0 = 0, g2.a0 = 1;
            for (PfG* q : {&g1, &g2}) q->ul = ul, q->nu = nu, q->units = n / PF_TOK + NEXP;
            return std::pair<PfG, PfG>(g1, g2);
        };
        int *row, *ul, *nu; float* w;
        {
            PfCut a = cut(0);
            bf16 *lat = a.get<bf16>((u64)B * LAT), *a1 = a.get<bf16>((u64)M * ER[0]);
            float* o2 = a.get<float>((u64)M * LAT);
            plan(a, M, row, w, ul, nu, inv0);
            CU(cudaMemcpy(lat, la.data(), (size_t)B * LAT * 2, cudaMemcpyHostToDevice));
            auto [g1, g2] = pair(M, row, w, ul, nu);
            g1.x = lat, g1.y = a1, g2.x = a1, g2.y = o2;
            gemm<F4, P_EXP>(k, g1), gemm<F4C, P_RAW>(k, g2);
            y0.resize((size_t)M * LAT);
            CU(cudaMemcpy(y0.data(), o2, y0.size() * 4, cudaMemcpyDeviceToHost));
        }
        PfCut a = cut(0);
        char *l8 = a.get<char>((u64)Q * LAT), *a8 = a.get<char>((u64)N * EX8);
        bf16* o2 = a.get<bf16>((u64)N * LAT);
        float* ls = a.get<float>(Q);
        unsigned char* ye = a.get<unsigned char>((u64)N * 16);
        CU(cudaMemcpy(l8, x8.data(), x8.size(), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(ls, st.data(), (size_t)Q * 4, cudaMemcpyHostToDevice));
        float2* fu;
        plan(a, N, row, w, ul, nu, inv1, ls, &fu);
        auto [g1, g2] = pair(N, row, w, ul, nu);
        g1.fu = fu, g2.y = o2;
        double ms[2];
        for (int both = 1; both >= 0; both--) {
            CU(cudaStreamSynchronize(k.s));
            const double t0 = now_s();
            for (int i = 0; i < 8; i++) experts8(0, k, g1, g2, L, N, l8, a8, ye, both);
            CU(cudaStreamSynchronize(k.s));
            ms[both] = (now_s() - t0) / 8 * 1e3;
        }
        const double t = 2e-9 * N * ER[0] * LAT;
        std::vector<bf16> y1((size_t)N * LAT);
        CU(cudaMemcpy(y1.data(), o2, y1.size() * 2, cudaMemcpyDeviceToHost));
        double d = 0, n = 0;
        for (int i = 0; i < M; i++) for (int c = 0; c < LAT; c++) {
            const unsigned u = (unsigned)y1[(size_t)inv1[i] * LAT + c] << 16; float z; memcpy(&z, &u, 4);
            const double r = y0[(size_t)inv0[i] * LAT + c];
            d += (z - r) * (z - r), n += r * r;
        }
        printf("  INT8 experts, %5d tokens: w1 %.3f ms %.1f TFLOP/s, w2 %.3f ms %.1f TFLOP/s; output against the bf16 form %.2e\n", Q, ms[1] - ms[0], t / (ms[1] - ms[0]), ms[0], t / ms[0], std::sqrt(d / n));
    }
}

// The prefill's selection for the last rows below n (first MQA layer, card 0) against a sort on the host. Overwrites their cache rows
bool Engine::Impl::Prefill::check_select(int n) {
    const int K = e.cfg.topk, T = std::min({score_rows(e.cfg.ctx) / 2, n - 1 - K, (24 << 20) / n}) / GC * GC, pos = (n - 1 - T) / GC * GC, cp = (pos + T + 1023) / 1024 * 1024;
    if (T <= 0) return true;
    share = false, look = true;
    have.b = -1;
    s1(whole(T, pos, 0), 3);
    share = true;
    sync();
    e.c[0].use();
    std::vector<float> s((size_t)T * cp);
    std::vector<unsigned> k((size_t)T * cp / 32);
    CU(cudaMemcpy(s.data(), c[0].sc, s.size() * 4, cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(k.data(), c[0].mask, k.size() * 4, cudaMemcpyDeviceToHost));
    std::atomic<int> same = 0;
    par(16, [&](int th) {
        std::vector<unsigned> q(cp);
        for (int t = th; t < T; t += 16) {
            const int N = pos + t + 1;
            const float *a = &s[(size_t)t * cp], lo = *std::min_element(a, a + N), hi = *std::max_element(a, a + N), f = 16777215.f / (hi - lo);
            std::vector<int> id(N);
            for (int i = 0; i < N; i++) id[i] = i, q[i] = std::min((unsigned)((a[i] - lo) * f), 0xffffffu);
            std::stable_sort(id.begin(), id.end(), [&](int x, int y) { return q[x] > q[y]; });
            std::vector<unsigned> w(cp / 32);
            for (int i = 0; i < K; i++) w[id[i] / 32] |= 1u << (id[i] & 31);
            same += std::equal(w.begin(), w.end(), &k[(size_t)t * cp / 32]);
        }
    });
    printf("prefill selection of %d among %d..%d rows: %d of %d tokens equal to a sort on the host\n", K, pos + 1, pos + T, (int)same, T);
    bool ok = same == T;
    // the shared selection: the mask bytes of the three cards against the one that a card finds alone; then the same with equal scores
    // everywhere, as each group of 4 cache rows gets the index keys of group 0
    for (int ties = 0; ties < 2 && pos + T > SHARE_N; ties++) {
        if (ties) {
            const u64 gb = 4 * e.c[0].ixb();
            std::vector<char> g0(gb);                      // through host memory: two ranks on one card (step_rank.cuh) cannot copy from each other
            e.c[0].use();
            CU(cudaMemcpy(g0.data(), e.c[0].L[3].ik, gb, cudaMemcpyDeviceToHost));
            cards([&](int, Card& c, PfCard&) { for (int i = c.split && c.turn ? 0 : 1; i < c.held(pos) / 4; i++) CU(cudaMemcpyAsync(c.L[3].ik + i * gb, g0.data(), gb, cudaMemcpyHostToDevice, c.s)); });
        }
        std::vector<unsigned> m[2][NG];
        for (int sh = 0; sh < 2; sh++) {
            share = sh;
            have.b = -1;
            s1(whole(T, pos, 0), 3);
            sync();
            cards([&](int r, Card&, PfCard& p) { m[sh][r].resize(k.size()); CU(cudaMemcpy(m[sh][r].data(), p.mask, k.size() * 4, cudaMemcpyDeviceToHost)); });
        }
        share = true;
        int good = 0, bits = 0;
        for (int r = 0; r < NG; r++) good += m[1][r] == m[0][0];
        for (int w = 0; w < cp / 32; w++) bits += __builtin_popcount(m[0][0][w]);
        printf("shared selection%s, %d tokens, %s: mask bytes of %d of %d cards equal to a card's own selection, %d rows of the first token\n", ties ? " with ties" : "", T, pos >= gs ? "packed" : "masks", good, NG, bits);
        ok &= good == NG && bits == K;
    }
    look = false;
    return ok;
}

static std::vector<u64> state_words(Engine::Impl& e, int s) {   // hashes of what sequence s holds, per card and layer, the MTP layer last
    std::vector<u64> v;
    u64 h = 1469598103934665603ull;
    e.sync_all();
    auto addv = [&](const std::vector<char>& x) { for (size_t i = 0; i + 8 <= x.size(); i += 8) { u64 q; memcpy(&q, &x[i], 8), h = (h ^ q) * 1099511628211ull, h ^= h >> 29; } };
    auto add = [&](Card& k, const void* p, u64 n) { std::vector<char> v(n); k.use(); CU(cudaMemcpy(v.data(), p, n, cudaMemcpyDeviceToHost)); addv(v); };
    const int n = e.spos[s];
    for (Card& k : e.c) {
        for (const Layer& l : k.L) {
            if (l.S) {                               // of the ring only the rows that the conv reads: the others depend on the split
                add(k, e.gdp_state(k, l, s), SBYTES);
                for (int i = 1; i <= 3 && n - i >= 0; i++) add(k, e.ring(k, l, s) + (size_t)((n - i) & (HRING - 1)) * NCONV, NCONV * 4);
            } else addv(e.rows(k, l, s, k.held(n), false)), addv(e.rows(k, l, s, k.held(n) / 4 * 4, true));
            v.push_back(h), h = 1469598103934665603ull;
        }
        if (e.cfg.mtp) {                         // the rows that the drafter reads; older ones need not be there (Prefill::set_tail)
            auto x = e.rows(k, e.mt[k.r].L[0], s, k.held(n), false);
            x.erase(x.begin(), x.begin() + k.held(std::max(n - KSEL, 0)) * k.kvb()), addv(x);
        }
        v.push_back(h), h = 1469598103934665603ull;
    }
    return v;
}
// Several prompts through prefill_multi, in pieces of different sizes, against each alone (one prefill_more of all its tokens): the state of every sequence bit for bit (recurrent
// states, conv rings, K/V and index rows, MTP rows) and its next token. Then the same with a NaN put into the second sequence after its first piece: only it is reported, a piece of it is
// refused from then on, the others are as alone
bool Engine::check_multi(const std::vector<std::vector<int>>& ids, int piece) {
    Impl& e = *m;
    const int S = (int)ids.size();
    MCHECK(S >= 2 && S == e.cfg.seqs && e.pf && !e.cfg.pool && e.tab && piece >= 32, "--check-multi: two prompts or more, prefill buffers and pieces of at least 32 tokens");
    auto hash = [&](int s) { return state_words(e, s); };
    auto next = [&](int s) { const int p = e.spos[s]; const int t = step({{s, p, ids[s][p]}})[0]; commit({{s, 1}}); return t; };
    std::vector<std::vector<u64>> ha(S);
    std::vector<int> ta(S), tb(S);
    for (int s = 0; s < S; s++) {
        const int n = (int)ids[s].size() - 1;
        begin(s), prefill_more(s, ids[s].data(), n, ids[s][n]);
        ha[s] = hash(s), ta[s] = next(s);
    }
    int bad = 0, calls = 0;
    auto together = [&](int poisoned) {                  // poisoned: the sequence that gets a NaN after its first piece, -1: none
        for (int s = 0; s < S; s++) begin(s);
        std::vector<bool> out(S, false);
        int refused = 0;
        for (bool more = true; more;) {
            std::vector<Piece> v;
            int rows = 0;
            more = false;
            for (int s = 0; s < S; s++) {
                const int n = (int)ids[s].size() - 1, at = e.spos[s], want = std::min(n - at, piece * (1 + s % 3));
                if (at >= n || out[s]) continue;
                if (rows + want > e.pf->chunk) { more = true; continue; }
                v.push_back({s, ids[s].data() + at, want, ids[s][at + want]}), rows += want, more |= at + want < n;
            }
            if (v.empty()) break;
            const auto r = prefill_multi(v);
            calls++;
            for (size_t i = 0; i < v.size(); i++) {
                if (r[i]) out[v[i].seq] = true;
                if (r[i] && v[i].seq != poisoned) { printf("  sequence %d: NaN or Inf without a cause\n", v[i].seq); bad++; }
                if (v[i].seq == poisoned && !r[i] && e.spos[poisoned] > piece * 2) { printf("  sequence %d: its NaN was not reported\n", poisoned); bad++; }
            }
            if (poisoned >= 0 && e.spos[poisoned] && !out[poisoned]) poison(poisoned);   // after its first piece, before every later one
            if (poisoned >= 0 && out[poisoned]) {
                try { const int at = e.spos[poisoned]; prefill_multi({{poisoned, ids[poisoned].data() + at, 32, ids[poisoned][at + 32]}}); } catch (const std::exception&) { refused++; }
            }
        }
        if (poisoned >= 0 && (!out[poisoned] || !refused)) { printf("  sequence %d: reported %d, refused afterwards %d\n", poisoned, (int)out[poisoned], refused); bad++; }
        for (int s = 0; s < S; s++) if (s != poisoned) {
            const auto h = hash(s);
            const int t = next(s);
            size_t d = 0;
            while (d < h.size() && h[d] == ha[s][d]) d++;
            if (d < h.size() || t != ta[s]) { printf("  sequence %d: state %s (first: card %zu, layer %zu), next token %d against %d alone\n", s, d == h.size() ? "equal" : "differs", d / (e.blocks.size() + 1), d % (e.blocks.size() + 1), t, ta[s]); bad++; }
        }
    };
    together(-1);
    const int c1 = calls;
    together(1);
    printf("multi: %d prompts in %d + %d joint calls, pieces of %d..%d tokens; %s\n", S, c1, calls - c1, piece, piece * 3, bad ? "FAILED" : "states and next tokens as alone, the NaN stayed in its sequence");
    return !bad;
}

// The state behind a prompt that follows a reply must not depend on how the server cuts it. Sequence s gets its first tokens as a chunk and as rows of steps (the reply), so that its prompt starts inside a
// group of 32 tokens (at an odd position for an odd hist). Then its prompt goes in alone for several budgets (piece_end) and in one or two lanes, and beside the other prompts in joint chunks as Handle::prompt_multi cuts them: the state after
// each bit for bit as after one call, and the same next token
bool Engine::check_cuts(const std::vector<std::vector<int>>& ids, int hist) {
    Impl& e = *m;
    const int S = (int)ids.size();
    MCHECK(S == e.cfg.seqs && e.pf && !e.cfg.pool && e.tab, "--check-cuts: prefill buffers");
    std::vector<int> from(S), n(S), t0(S);
    std::vector<std::vector<u64>> h0(S);
    int bad = 0, runs = 0;
    auto reply = [&](int s) {
        n[s] = (int)ids[s].size() - 1, from[s] = std::min(n[s] - 40, hist + 71 * s);
        const int a = from[s] - 19 - s;
        MCHECK(a > 0, "a prompt of %d tokens is too short", n[s] + 1);
        const auto at = ids[s].begin();
        begin(s), prefill_more(s, &*at, a, at[a]);
        if (e.cfg.mtp) feed(s, {at + a, at + from[s]}, at[from[s]]);
        else for (int p = a; p < from[s]; p++) step({{s, p, at[p]}}), commit({{s, 1}});
    };
    auto look = [&](int s, const std::string& what, bool ref = false) {
        const auto h = state_words(e, s);
        const int p = e.spos[s], t = step({{s, p, ids[s][p]}})[0];
        commit({{s, 1}});
        if (ref) { h0[s] = h, t0[s] = t; return; }
        size_t d = 0, w = 0;
        for (size_t i = h.size(); i-- > 0;) if (h[i] != h0[s][i]) d = i, w++;
        runs++, bad += w || t != t0[s];
        printf("  %5d tokens from %5d, %-34s %s", n[s] - from[s], from[s], what.c_str(), w || t != t0[s] ? "FAILED: " : "ok\n");
        if (w || t != t0[s]) printf("%zu of %zu layers differ, first card %zu layer %zu; next token %d, in one call %d\n", w, h.size(), d / (e.blocks.size() + 1), d % (e.blocks.size() + 1), t, t0[s]);
        fflush(stdout);
    };
    for (int s = 0; s < S; s++) reply(s), prefill_more(s, &ids[s][from[s]], n[s] - from[s], ids[s][n[s]]), look(s, "", true);
    auto alone = [&](int s, int b, const std::string& what) {
        reply(s);
        for (int at = from[s], to; at < n[s]; at = to) to = piece_end(at, n[s], b), prefill_more(s, &ids[s][at], to - at, ids[s][to]);
        look(s, what);
    };
    for (int s = 0; s < S; s++) for (int b : {8192, 4096, 1536, 480}) if (b < n[s] - from[s]) alone(s, b, "alone, budget " + std::to_string(b));
    const int lm = e.pf->lane_min;
    for (int m : {256, 1 << 20}) { e.pf->lane_min = m; for (int s = 0; s < S; s++) alone(s, 4096, m == 256 ? "alone, two lanes from 512 rows on" : "alone, one lane"); }
    e.pf->lane_min = lm;
    for (int B : {8192, 4096, 1000}) if (S > 1) {
        for (int s = 0; s < S; s++) reply(s);
        for (;;) {
            std::vector<Piece> v;
            JointRoom jr(prefill_room(), split_map());
            int rows = 0;
            for (int s = 0; s < S && rows < B; s++) {
                const int at = e.spos[s], want = n[s] - at, k = rows + want <= B ? want : (at + B - rows) / 32 * 32 - at;
                if (k <= 0 || (k < 32 && k < want) || !jr.fits(at, k)) continue;
                v.push_back({s, &ids[s][at], k, ids[s][at + k]}), rows += k, jr.add(at, k);
            }
            if (v.empty()) break;
            prefill_multi(v);
        }
        for (int s = 0; s < S; s++) look(s, "beside the others, budget " + std::to_string(B));
    }
    printf("cuts: %d of %d states and next tokens as in one call; %s\n", runs - bad, runs, bad ? "FAILED" : "ok");
    return !bad;
}

// State after the same prompt on two ways in: token by token, in chunks, and in smaller chunks (what another split alone does)
void Engine::check_paths(const std::vector<int>& ids) {
    Impl& e = *m;
    MCHECK(e.pf && e.cfg.seqs == 1 && ids.size() > 1, "one prompt of at least two tokens and prefill buffers");
    const int n = (int)ids.size(), nb = (int)e.blocks.size();
    using Snap = std::vector<std::vector<float>>;        // per block: state, conv history | K/V, index keys; then the head input
    auto snap = [&] {
        Snap s;
        e.sync_all();
        auto get = [&](Card& k, const void* p, u64 b) { k.use(); std::vector<char> v(b); CU(cudaMemcpy(v.data(), p, b, cudaMemcpyDeviceToHost)); return v; };
        for (int b = 0; b < nb; b++) {
            std::vector<float> x, y;
            if (!e.blocks[b].mqa) for (Card& k : e.c) {
                const auto S = get(k, e.gdp_state(k, k.L[b], 0), SBYTES), h = get(k, e.ring(k, k.L[b], 0), RBYTES);
                x.insert(x.end(), (const float*)S.data(), (const float*)(S.data() + S.size()));
                for (int o = std::max(0, n - 3); o < n; o++) { const float* f = (const float*)h.data() + (size_t)(o & (HRING - 1)) * NCONV; y.insert(y.end(), f, f + NCONV); }   // all the conv needs
            } else {
                Card& k = e.c[0];
                const u64 rb = k.kvb(), ib = k.ixb();
                const auto a = e.cache(e.c, b, 0, n, false), i = e.cache(e.c, b, 0, n, true);
                auto f8 = [](unsigned char c, int s) { const int ex = c >> 3 & 15, mn = c & 7; const float v = ex ? std::ldexp(1 + mn / 8.f, ex - 7) : std::ldexp(mn / 8.f, -6); return (c & 128 ? -v : v) * std::ldexp(1.f, s - 127); };
                auto bf = [](const char* p, int j) { uint16_t u; memcpy(&u, p + 2 * j, 2); const uint32_t z = (uint32_t)u << 16; float v; memcpy(&v, &z, 4); return v; };
                for (int t = 0; t < n; t++) {
                    const char *p = a.data() + t * rb, *q = i.data() + (u64)(t / 4) * 4 * ib;
                    const unsigned char *u = (const unsigned char*)p, *w = (const unsigned char*)q;
                    for (int j = 0; j < 512; j++) x.push_back(k.raw ? bf(p, j) : f8(u[j], u[512 + (j % 256) / 128 * 4 + j / 256]));
                    for (int j = 0; j < 128; j++) y.push_back(k.raw ? bf(q, (t & 3) * 128 + j) : f8(w[(t & 3) * 128 + j], w[512 + (t & 3) * 4]));
                }
            }
            s.push_back(std::move(x)), s.push_back(std::move(y));
        }
        const auto h = get(e.c[0], e.c[0].x1, H * 2);
        std::vector<float> x(H);
        for (int j = 0; j < H; j++) { const uint32_t z = (uint32_t)((const uint16_t*)h.data())[j] << 16; memcpy(&x[j], &z, 4); }
        s.push_back(std::move(x));
        return s;
    };
    const int full = e.pf->chunk;
    reset({ids});
    run(n);
    const int t0 = token(0, n - 1);
    const Snap A = snap();
    prefill_prompts({ids});
    run(1);
    const int t1 = token(0, n - 1);
    const Snap B = snap();
    e.pf->chunk = std::min(full, 1024);
    prefill_prompts({ids});
    run(1);
    const int t2 = token(0, n - 1);
    const Snap C = snap();
    e.pf->chunk = full;
    e.pf->check_select(n);
    auto rel = [](const std::vector<float>& a, const std::vector<float>& b) { double d = 0, q = 0; for (size_t i = 0; i < a.size(); i++) d += ((double)a[i] - b[i]) * ((double)a[i] - b[i]), q += (double)b[i] * b[i]; return q > 0 ? std::sqrt(d / q) : 0.; };
    printf("%d tokens, FP8 activations %s: relative L2 against token by token | chunks of %d against chunks of 1024\n", n, e.cfg.fp8_act ? "on" : "off", full);
    std::array<std::vector<double>, 4> x, y;
    for (int b = 0; b < nb; b++) for (int j = 0; j < 2; j++) {
        const int c = (e.blocks[b].mqa ? 2 : 0) + j;
        x[c].push_back(rel(B[2 * b + j], A[2 * b + j])), y[c].push_back(rel(B[2 * b + j], C[2 * b + j]));
    }
    const char* const name[4] = {"GDP state", "conv history", "K/V", "index keys"};
    for (int c = 0; c < 4; c++) {
        printf("  %-14s first block %.1e, last %.1e", name[c], x[c].front(), x[c].back());
        std::sort(x[c].begin(), x[c].end()), std::sort(y[c].begin(), y[c].end());
        printf(", median %.1e, max %.1e | median %.1e, max %.1e\n", x[c][x[c].size() / 2], x[c].back(), y[c][y[c].size() / 2], y[c].back());
    }
    printf("  %-14s %.1e | %.1e\n  next token     %d token by token, %d prefill, %d chunks of 1024\n", "head input", rel(B.back(), A.back()), rel(B.back(), C.back()), t0, t1, t2);
}
// Chunks behind `hist` tokens of history, and one of 8,014 without, by the forms of the exchanges (Prefill::xmode), in turn, so that all forms see the same machine. Every chunk starts from an
// empty recurrent state and writes the same rows: the state behind it has to be the same in every form, bit for bit
void Engine::prefill_turns(const std::vector<int>& text, int hist, const std::vector<int>& modes, int n) {
    Impl& e = *m;
    MCHECK(e.pf && e.cfg.seqs == 1 && hist >= 1024 && !text.empty(), "one prompt, prefill buffers and a history");
    std::vector<int> ids;
    while ((int)ids.size() < hist + 8192) ids.insert(ids.end(), text.begin(), text.end());
    ids.resize(hist + 8192);
    reset({ids});
    printf("history of %d tokens: %.1f s\n", hist, prefill(0, std::vector<int>(ids.begin(), ids.begin() + hist), 0, ids[hist]));
    std::vector<std::array<int, 2>> cases = {{hist, 604}, {hist, 1804}, {hist, 5004}, {0, 8014}};
    if (const char* ts = getenv("M5_PF_TURN_SIZES")) {       // other lengths behind the history, e.g. 25,64,128 (short turns [m5-pf-small])
        cases.clear();
        std::stringstream ss(ts);
        for (std::string f; std::getline(ss, f, ',');) if (const int T = atoi(f.c_str()); T > 0 && T <= 8192) cases.push_back({hist, T});
    }
    const int was = e.pf->xmode;
    for (int x : modes) MCHECK(e.pf->flex || !((x ^ was) & (4 | 512 | 1024 | 2048)), "forms 4, 512, 1024 and 2048 can be switched only if the start had bit 8 (M5_PF_X=4095)");
    for (int x : modes) MCHECK(!(x & ~was & PFX_AHEAD), "form %d needs the place that a start with bit %d makes", x, PFX_AHEAD);
    auto wipe = [&](u64* h) {                            // the recurrent states: their hash, then zeros
        for (Card& k : e.c) {
            k.use();
            for (int b = 0; b < (int)e.blocks.size(); b++) if (!e.blocks[b].mqa) {
                if (h) { std::vector<u64> v(SBYTES / 8); CU(cudaMemcpy(v.data(), e.gdp_state(k, k.L[b], 0), SBYTES, cudaMemcpyDeviceToHost)); for (u64 x : v) *h = (*h ^ x) * 1099511628211ull, *h ^= *h >> 29; }
                CU(cudaMemset(e.gdp_state(k, k.L[b], 0), 0, SBYTES + RBYTES));
            }
        }
    };
    for (auto [pos, T] : cases) {
        std::vector<std::vector<double>> t(modes.size());
        std::vector<u64> h(modes.size(), 1469598103934665603ull);
        const std::vector<int> piece(ids.begin() + pos, ids.begin() + pos + T);
        for (int i = 0; i <= n; i++) for (size_t j = 0; j < modes.size(); j++) {
            e.pf->xmode = modes[j];
            wipe(nullptr);
            const double at = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(), s = prefill(0, piece, pos, ids[pos + T]);
            if (i == n) printf("at %.6f form %d tokens %d seconds %.6f\n", at, modes[j], T, s);   // for a trace: the last round
            if (i) t[j].push_back(s * 1e3); else wipe(&h[j]);   // the first round is warm-up and check
        }
        for (size_t j = 0; j < modes.size(); j++) {
            std::sort(t[j].begin(), t[j].end());
            printf("%5d tokens behind %6d, M5_PF_X=%2d: median %7.1f ms, fastest %7.1f, state %016llx%s\n", T, pos, modes[j], t[j][t[j].size() / 2], t[j][0], h[j], h[j] == h[0] ? "" : " DIFFERS");
        }
        if (!pos) break;
    }
    e.pf->xmode = was;
}
