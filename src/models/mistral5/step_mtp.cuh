// MTP drafter: launches of a pass, and greedy decoding with drafts. Piece of engine.cu. Kernels: kernels/drafter.cuh.
//   begin: rows, counters, inputs    linear>ar    qkv>scan|rd>gather    select|kv|e1    attn>merge|e2    wo>ar|lat_ar|pf    sh1>sh2|up>ar|pf    screen    draft
// Rules
// - The passes have a control block, counters, receive buffers and work vectors of their own (Impl::mt, a Card that shares the stream and the weights). They only read the
//   head inputs of the main step (Card::x1, ss1), so a pass may not run beside a main step.
// - Row i of the MTP cache belongs to the main step's row at position i and the token after it. A pass over the accepted rows with their true head inputs fills it and drafts from the
//   last one; the passes of a chain write rows of drafts, which the next first pass overwrites.
// - A pass takes tokens, positions and the source of the head input from a table in host memory (MtpTab, a ring by tag), or goes on from the pass before (n = 0).
// - Drafts of a sampled reply are chosen with the noise that the main step will use for the same token (draft_score, sample_rule.h) and have chances of their own (MTP_CHANCE_S). Greedy: as before
constexpr int MTP_SLOTS = 8;                             // results the host can read back (by tag)
static bool draft_noise_on() { static const bool on = !getenv("M5_DRAFT_NOISE") || atoi(getenv("M5_DRAFT_NOISE")); return on; }   // 0: a draft is the drafter's most likely token in sampled replies too
bool Engine::Impl::noisy(int seq) const {
    if (samp.empty() || !draft_noise_on()) return false;
    const Sampling& s = samp[seq];
    return noise_helps(s.temp, s.top_p, s.top_k, s.min_p);
}

void Engine::Impl::mtp_buffers(int r) {
    Card &k = c[r], &d = mt[r];
    const u64 R = MTPR;
    d.shape = &sh, d.r = r, d.sm = k.sm, d.seqs = k.seqs, d.rows = MTPR, d.ctx = k.ctx, d.form = k.form, d.s = k.s;
    d.L.resize(1);
    d.ctl = (CtlHead*)k.mal<char>(ctl_bytes(sh.SPG), true), d.sig = k.mal<unsigned>(MSIG, true), d.recv = k.rx(R * sh.RBT);
    d.R = k.mal<float>(R * RREC, true);
    d.ss1 = k.mal<float>(R * sh.SSS, true), d.ss2 = k.mal<float>(R * sh.SSS, true), d.ssl = k.mal<float>(R * sh.SSS, true), d.sso = k.mal<float>(sh.SSS, true);   // sso: the head input of a draft
    d.y = k.mal<float>(R * sh.YS), d.ydb = k.mal<float>(R * DBS), d.yrd = k.mal<float>(R * sh.RDS + 4, true), d.w2p = k.mal<float>(R * W2S);
    d.pwo = k.mal<float>(R * RS, true), d.psh = k.mal<float>(R * sh.NPS * RS, true), d.pup = k.mal<float>(R * RS, true);
    if ((d.split = k.split)) d.turn = k.turn, d.km = k.km, d.rsc = k.rsc, d.hx = k.rx(sh.HXB), d.lastk = mtp_window();   // of one row, the rest is the main step's
    d.isc = k.counts ? k.isc : k.mal<float>(R * k.ctx, true), d.part = k.split ? k.part : k.mal<float>(R * PTS * 4), d.ew = k.mal<float>(R * ISS);
    d.x1 = k.mal<bf16>(R * RS, true), d.x2 = k.mal<bf16>(R * RS, true), d.xo = k.mal<bf16>(R * sh.XOS), d.lat = k.mal<bf16>(R * LAT), d.latn = k.mal<bf16>(R * LAT);
    d.a1 = k.mal<bf16>(R * sh.A1S), d.as = k.mal<bf16>(R * sh.ASS);
    d.ids = k.mal<int>(places ? 3 * MAXR * ISS : R * ISS), d.sel = k.mal<int>((u64)R * KSEL * (M5_CHK + 1)), d.selg = k.mal<unsigned>(R * SEL_G + M5_CHK * 64, true);
    d.best = k.mal<float2>(HWARPS), d.cand = k.mal<float2>(DC), d.ub = k.mal<float>(HWARPS), d.top = k.mal<float>(ng);   // ub: the sums of the screen
    d.xp = k.mal<unsigned>(8 * H / 2), d.xq = k.mal<unsigned>(8 * H / 2), d.xs = k.mal<float>(12 * 32), d.rout = k.mal<float>(R);
    mx[r].in = k.mal<bf16>(R * MXS, true), mx[r].h = k.mal<bf16>(RS, true);
#ifdef M5_PROF
    d.plog = k.mal<u64>((u64)PROF_S * PROF_L * PROF_B * PROF_E, true);
#endif
}
void Engine::Impl::mtp_init(int r) {
    mtp_buffers(r);
    Card& d = mt[r];
    if (r == 0) stamps[0] = pass_stamps(0), stamps[1] = pass_stamps(1);              // host memory, before any graph is captured
    const std::vector<float2> lowest(HWARPS, float2{-1e30f, 0.f});
    CU(cudaMemcpy(d.best, lowest.data(), lowest.size() * 8, cudaMemcpyHostToDevice));
    CtlHead z{};
    z.step = mstep, z.base = mstep - 1;
    CU(cudaMemcpy(d.ctl, &z, sizeof z, cudaMemcpyHostToDevice));
}

static std::array<int, 3> pass_key(int ng, int rows, int b) { return {rows, b, pass_forms(ng).form & 3}; }
void Engine::Impl::mtp_capture(int rows, int b) {
    const std::array<int, 3> key = pass_key(ng, rows, b);
    if (made(mt, key)) return;
    par(ng, [&](int r) { make_graph(mt[r], key, [&] { mtp_pass(mt[r], rows, b, key[2]); }); g_plabs[0][r][key] = mt[r].labs; });
}

// Starts a pass over rows (empty: the chain goes on from the pass before); its tag
unsigned Engine::Impl::mtp_launch(const std::vector<MtpRow>& rows, int seq, int last) {
    const int R = std::max(1, (int)rows.size()), b = pass_bucket(last + 1);
    const std::array<int, 3> key = pass_key(ng, R, b);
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
    MCHECK(e.tab, "feed() needs steps with several rows");
    const int N = std::min(e.cfg.rows, MTPR);
    for (size_t i = 0; i < toks.size(); i += N) {
        std::vector<Row> rows;
        std::vector<MtpRow> mr;
        const int p = e.spos[seq];
        for (size_t j = i; j < std::min(toks.size(), i + N); j++) rows.push_back({seq, p + (int)(j - i), toks[j]});
        step(rows), commit({{seq, (int)rows.size()}});
        if (e.sbad[seq]) check_bad(e.sbad[seq], seq, "the prompt");
        if (!e.cfg.mtp) continue;                          // no MTP layer: nothing to keep whole
        for (size_t j = 0; j < rows.size(); j++) mr.push_back({rows[j].pos, i + j + 1 < toks.size() ? toks[i + j + 1] : next, e.last.at[j]});
        e.mtp_wait(e.mtp_launch(mr, seq, rows.back().pos));
    }
}

// feed() for several sequences together: steps of up to 8 rows of each, as many sequences as Config::rows has places for, then one fill pass of the batch drafter for their MTP rows.
// Per piece 0, or where a NaN or Inf was (as bad_at): that sequence stops there, the others go on
std::vector<unsigned> Engine::feed_multi(const std::vector<Feed>& v) {
    Impl& e = *m;
    MCHECK(e.tab, "feed_multi() needs steps with several rows");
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
        if (e.cfg.mtp && !in.empty()) e.batch_launch(in, SIZES[size_for((int)in.size())], true);   // ordered with the steps on the cards' streams: nobody waits for it
    }
    return bad;
}

// One round of decoding with drafts: a step, what counts of it, the commit, the passes for the next step. The text is that of plain steps: a draft only decides how many rows a step has.
// The tokens go to g.out right after the commit, before the passes, so that nobody waits for those. False: the text has ended (g.stop)
// Config::mtp 0: the MTP layer is not loaded, so there are no passes and no drafts of any kind; planned drafts of the caller (g.drafts under g.masks) are verified all the same
bool Engine::round(Gen& g) {
    Impl& e = *m;
    e.alive();
    MCHECK(e.tab, "round() needs steps with several rows");
    const bool layer = e.cfg.mtp != 0;
    MCHECK(g.seq >= 0 && g.seq < e.cfg.seqs && g.tok >= 0 && g.tok < VOCAB, "sequence %d or its token %d", g.seq, g.tok);
    int pos = e.spos[g.seq];
    if (g.left <= 0) { g.stop = Stop::length; return false; }
    if (pos >= e.cfg.ctx) { g.stop = Stop::context; return false; }
    const int D = layer ? std::min({g.o.depth, e.cfg.rows - 1, MTPR - 1}) : 0;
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
    unsigned tag = layer ? e.mtp_launch(mr, g.seq, pos - 1) : 0;
    g.st.passes += layer;
    if (end || g.left <= 0 || pos >= e.cfg.ctx) {
        if (layer) e.mtp_wait(tag);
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
