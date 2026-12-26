// DSV4 engine: speculative decode. Lines 13417-13729 of src/dsv4/dsv4.cu before the R5 split.
// Holds: ds_after_plain, prompt lookup, ds_judge, decode_spec.
// A piece of engine.cu, included there inside namespace dsv4 after memory_guard.cuh; not a standalone header.
// R17: after a one-row decode() step: with the step graph, the drafter's main-hidden row (d_mh row 0, written by the
// graph) is position pos - 1; the next step's capture (enqueue thread) must be done before the drafter launches on the
// eager streams (the capture swaps them), and every card's graph done before the drafter's head split uses them
static void ds_after_plain(Engine* E) {
    if (!E->graph) return;
    cap_wait(E);
    for (auto& c : E->cards) {
        DevGuard dg(c.dev);
        DCK(cudaStreamSynchronize(c.est));
    }
    E->mh_pos0 = E->pos - 1;
    E->mh_n = 1;
}
// R17 prompt lookup beside DSpark (ideas: the 27B / QFN n-gram drafts, Maya's suffix drafts): the longest recent
// earlier occurrence (>= DSV4_LOOKUP tokens, at most 32) of the history's suffix (toks + the pending token t); its
// following tokens are the drafts. 0 = no match.
static int g_lk_min = getenv("DSV4_LOOKUP") ? atoi(getenv("DSV4_LOOKUP")) : 0;
static int lk_min() { return g_lk_min; }
void set_lookup(Engine* E, int n) { (void)E; g_lk_min = n; }
static int lookup_find(Engine* E, int t, int* out, int maxd) {
    const int Lmin = lk_min();
    if (Lmin <= 0 || maxd <= 0) return 0;
    const std::vector<int>& h = E->toks;
    const int N = (int)h.size() + 1;   // h + t
    auto at = [&](int i) { return i == N - 1 ? t : h[i]; };
    if (N < Lmin + 2) return 0;
    int bj = -1, bl = 0;
    const int jlo = std::max(Lmin - 1, N - 1 - 65536);
    for (int j = N - 3; j >= jlo; j--) {   // R18 (review r17 L3): j <= N - 3: at least one following token
        if (h[j] != t) continue;
        int L = 1;
        while (L < 32 && j - L >= 0 && h[j - L] == at(N - 1 - L)) L++;
        if (L > bl) { bl = L; bj = j; if (L >= 32) break; }
    }
    if (bl < Lmin) return 0;
    const int nd = std::min(maxd, std::max(2, bl));
    int k = 0;
    for (int i = bj + 1; i < N - 1 && k < nd && h[i] < IMG_TOKEN; i++) out[k++] = h[i];
    return k;
}
// R8 adaptive DSpark after 8 passes: plain steps when the passes' running ms/token loses; R19: no plain rate yet (spec
// start, first sequence): 8 plain measuring steps, then the same comparison (ds_probe)
// R19 [dsv4-r19-judge]: the passes' rate is their total ms / total tokens over the window (the per-pass EMA let a short
// run of 1-token passes win; code lost 32-token plain runs at ~16.9 ms against passes at ~12 ms / token) and must lose
// by 10 %
static void ds_judge(Engine* E) {
    E->ds_cnt = 0;
    const double wr = E->ds_wtok > 0 ? E->ds_wms / E->ds_wtok : 0;
    E->ds_wms = E->ds_wtok = 0;
    if (wr > 0) E->ds_ms_spec = wr;
    if (E->ds_ms_plain <= 0) {
        E->ds_plain = true;
        E->ds_probe = true;   // ds_ms_spec keeps the passes' rate for the judgement after the probe
        return;
    }
    if (E->ds_ms_spec > E->ds_ms_plain * 1.10) {
        E->ds_plain = true;
        E->ds_ms_spec = 1;   // marks "lost": the next probe after 32 plain tokens
    }
}
static long g_lk[3];   // R17 lookup passes, drafts verified, drafts accepted
static int decode_i(Engine* E, int t, StepTimes* tm, bool from_spec);
static long g_conf[10][2];   // DSpark confidence calibration: drafts tested / accepted per sigmoid bucket
int decode_spec(Engine* E, int t, std::vector<int>& out, StepTimes* tm, int cap) {
    xcone_flush(E, "decode");   // [dsv4-xcall]
    kv_reserve(E, E->pos + MAXR);   // [dsv4-rel4-p2]
    if (!E->dspark) {   // DSpark off (not requested, or switched off at load for lack of VRAM): plain steps
        cap_wait(E);
        out.push_back(decode(E, t, tm));
        return 1;
    }
    if (g_dacc) E->o.dspark_adapt = 0;   // R22 acceptance gate: no plain runs, no lookup
    int lk[MAXR];
    int nlk = (E->lk_hold > 0 ? (E->lk_hold--, 0) : lookup_find(E, t, lk, MAXR - 1));   // (host only)
    if (g_dacc) nlk = 0;
    if (E->pos + nlk + 1 + 5 > E->o.maxctx) nlk = 0;
    if (E->cap_spec) {   // R19 [dsv4-r19-gahead]: the capture kicked in draft_block is kept only for a one-row graph step
        bool one = E->o.dspark_adapt && E->ds_plain && !nlk;
        if (!one && E->have_draft && !nlk) {   // the same gate as below: no confident draft = a one-row step
            const int n0 = std::max(1, std::min(5, E->o.dspark_n));
            float cp = 1.f;
            int k = 0;
            if (E->o.dspark_tau > 0)
                while (k < n0 && (cp *= 1.f / (1.f + expf(-E->dconf[k]))) >= E->o.dspark_tau) k++;
            else k = n0;
            one = k == 0;
        }
        if (!one) E->cap_cancel.store(true, std::memory_order_release);
        E->cap_spec = false;
    }
    cap_wait(E);
    if (E->o.dspark_adapt && E->ds_plain && !nlk) {   // R8: plain steps (measured), the drafter's window kept current
        auto ta = clk::now();
        out.push_back(decode(E, t, tm));
        ds_after_plain(E);
        draft_window(E);
        E->have_draft = false;
        double ms = ms_since(ta);
        E->ds_ms_plain = E->ds_ms_plain > 0 ? 0.75 * E->ds_ms_plain + 0.25 * ms : ms;
        // first 8 steps measure the plain rate; after a loss, 32 plain tokens before the next probe
        if (E->ds_probe && E->ds_cnt + 1 >= 8) {   // R19: the measuring steps after a spec start: judge the passes now
            E->ds_probe = false;
            if (E->ds_ms_spec <= E->ds_ms_plain) {   // passes win: back to them
                E->ds_plain = false;
                E->ds_cnt = 0;
                E->ds_ms_spec = 0;
                return 1;
            }
            E->ds_ms_spec = 1;   // lost: the plain run continues to 32 tokens
        }
        if (++E->ds_cnt >= (E->ds_ms_spec > 0 ? 32 : 8)) {
            E->ds_plain = false;
            E->ds_cnt = 0;
            E->ds_ms_spec = 0;
        }
        return 1;
    }
    mem_guard(E, false);
    DCHECK(t >= 0 && t < V, "token id %d", t);
    ns_tick();
    NvR nv_pass("spec pass");
    int nd = std::max(1, std::min(5, E->o.dspark_n));
    if (E->pos + nd + 1 + 5 > E->o.maxctx) {   // no room for a block: plain steps (the draft window goes stale)
        out.push_back(decode_i(E, t, tm, true));   // R19 (review r18 N2): mem_guard / ns_tick ran above
        E->have_draft = false;
        return 1;
    }
    auto t0 = clk::now();
    const bool plain_mode = E->o.dspark_adapt && E->ds_plain;   // here only with a lookup match
    float pc[8] = {};
    if (!plain_mode) {
        if (!E->have_draft) {
            draft_window(E);
            draft_block(E, E->pos, t);
        }
        for (int j = 0; j < nd; j++) pc[j] = 1.f / (1.f + expf(-E->dconf[j]));
        if (E->o.dspark_tau > 0) {   // confidence-gated block length
            float cp = 1.f;
            int k = 0;
            while (k < nd && (cp *= pc[k]) >= E->o.dspark_tau) k++;
            nd = k;
        }
        if (g_dacc) nd = 0;   // R22: one-row steps, a full block at every position
    } else {
        nd = 0;
        if (E->mh_n) draft_window(E);
    }
    // R17: the lookup's drafts instead of DSpark's when they are longer and agree on the first token
    const bool use_lk = nlk > nd && (nd == 0 || lk[0] == E->drafts[0]);
    const int* dd = use_lk ? lk : E->drafts;
    if (use_lk) nd = nlk;
    if (cap > 0) nd = std::min(nd, cap - 1);   // [dsv4-dec3-cap] (review dec3 L1): a shorter block, honest statistics
    if (nd == 0 && E->graph) {   // R17: nothing to verify: a one-row step through the step graph
        const int r = decode_i(E, t, tm, true);   // (R18 L2: mem_guard / ns_tick already done above)
        out.push_back(r);
        ds_after_plain(E);
        auto t3 = clk::now();
        draft_window(E);
        draft_block(E, E->pos, r);
        if (tm) tm->draft += ms_since(t3), tm->total += ms_since(t3);
        if (E->o.dspark_adapt) {   // R18 (review r17 L1): measured as a pass of one token (as the eager R = 1 pass was)
            const double mt = ms_since(t0);
            E->ds_ms_spec = E->ds_ms_spec > 0 ? 0.75 * E->ds_ms_spec + 0.25 * mt : mt;
            E->ds_wms += mt;
            E->ds_wtok += 1;
            if (++E->ds_cnt >= 8) ds_judge(E);
        }
        return 1;
    }
    E->tm = tm;
    const int R = nd + 1, s = E->pos;
    E->toks.push_back(t);
    for (int j = 0; j < nd; j++) E->toks.push_back(dd[j]);
    E->seq++;
    if (E->o.dyn) {
        E->spec_ids.resize(NL);
        E->spec_defer = true;
    }
    if (E_dprof && !g_pe[0][0])
        for (int l = 0; l < NL; l++) {
            DevGuard dg(E->cards[E->L[l].card].dev);
            for (int k = 0; k < NPP; k++) DCK(cudaEventCreate(&g_pe[l][k]));
        }
    g_pon = E_dprof && (E->pass_clock % 2 == 0);   // R20: per-phase GPU profile of verify passes (owner streams)
    forward(E, s, R);
    if (g_pon) {
        g_pon = false;
        const std::string lk = qe_ledger::on() ? qe_ledger::get().k("R" + std::to_string(R)) : std::string();   // [r3-ledger]
        for (int l = 0; l < NL; l++) {
            DevGuard dg(E->cards[E->L[l].card].dev);
            if (cudaEventSynchronize(g_pe[l][NPP - 1]) != cudaSuccess) { cudaGetLastError(); continue; }
            for (int k = 1; k < NPP; k++) {
                float ms = 0.f;
                if (cudaEventElapsedTime(&ms, g_pe[l][k - 1], g_pe[l][k]) != cudaSuccess) { cudaGetLastError(); continue; }
                g_paccR[R][k] += ms;
                if (!lk.empty()) led_pass(E, lk, l, k, ms);
            }
        }
        g_pnR[R]++;
        if (!lk.empty()) qe_ledger::get().sampled(lk);
    }
    E->spec_defer = false;
    auto t1 = clk::now();
    int g[MAXR];
    int a = 0;
    if (E->samp_on) {   // [dsv4-rel-sample]: exact speculative sampling (deterministic drafts), EOS ends the run
        head_rows(E, 0, R, nullptr, nullptr, nullptr);   // logits of rows 0..nd on the last card
        Card& lc = E->cards.back();
        int in[MAXR + 1];
        in[0] = t;
        for (int j = 0; j < nd; j++) in[j + 1] = dd[j];
        samp_accept(E->samp, lc.d_logits, V, in, nd, s, EOS, -1, E->h_emit, lc.st);
        DCK(cudaStreamSynchronize(lc.st));
        a = E->h_emit[0] - 1;
        DCHECK(a >= 0 && a <= nd, "sampled acceptance %d of %d", a, nd);
        for (int j = 0; j <= a; j++) g[j] = E->h_emit[1 + j];
    } else {
    head_rows(E, 0, R, g, nullptr, nullptr);
    while (a < nd && dd[a] == g[a]) a++;
    }
    auto t2 = clk::now();
    if (use_lk) {
        g_lk[0]++; g_lk[1] += nd; g_lk[2] += a;
        if (a == 0) E->lk_hold = 8;   // a miss: no lookup for the next 8 calls
    }
    for (int j = 0; j < nd && j <= a && !use_lk; j++) {   // calibration: draft j tested (all before it accepted)
        int b = std::min(9, (int)(pc[j] * 10));
        g_conf[b][0]++;
        g_conf[b][1] += a > j;
    }
    for (int j = 0; j < a; j++)   // review r6 H1: stop at the first EOS (nothing after it is output or kept)
        if (g[j] == EOS) { a = j; break; }
    for (int j = 0; j <= a; j++) out.push_back(g[j]);
    if (E->o.dyn) {   // rows 0..a are real positions; the rejected rows never feed the tier
        const auto tcm = clk::now();
        spec_commit(E, a + 1);
        if (tm) tm->commit += ms_since(tcm);   // advisor H1: the tier's host work after the head, timed directly
    }
    if (g_fut) {
        int rt[MAXR];
        rt[0] = t;
        for (int j = 0; j < nd; j++) rt[j + 1] = dd[j];
        fut_commit(E, R, a + 1, rt, g, use_lk);
    }
    rollback(E, s + a + 1);
    E->sv_pass = E->pos;   // [dsv4-srv-stop] sv holds this pass's compressor input rows
    for (int si = 0; si < 4; si++) E->sv_pb[si] = E->sv_base[si], E->sv_pm[si] = E->sv_m[si];
    E->dyn_clock += a + 1;
    E->pass_clock += 1;
    // next block: the drafter's window gets the accepted positions s .. s + a, then drafts from g[a] at s + a + 1
    E->mh_pos0 = s;
    E->mh_n = a + 1;
    auto t3 = clk::now();
    draft_window(E);
    if (plain_mode) E->have_draft = false;   // R17: a lookup pass in the plain mode: the window only
    else draft_block(E, s + a + 1, g[a]);
    if (tm) {
        tm->head += ms_since(t1) - ms_since(t2);
        tm->draft += ms_since(t3);
        tm->total += ms_since(t0);
        tm->npass += 1;
        tm->nacc += a;
        tm->rows = R;
        tm->plain = use_lk ? 2 : 0;
    }
    E->tm = nullptr;
    if (E->o.dspark_adapt && !plain_mode) {   // R8: per-token cost of this pass (incl. its draft) vs the plain steps' running cost
        double mt = ms_since(t0) / (a + 1);
        E->ds_ms_spec = E->ds_ms_spec > 0 ? 0.75 * E->ds_ms_spec + 0.25 * mt : mt;
        E->ds_wms += ms_since(t0);
        E->ds_wtok += a + 1;
        if (++E->ds_cnt >= 8) ds_judge(E);
    }
    return a + 1;
}

