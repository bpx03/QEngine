// Flash-Next / Qwen4 C API: decode steps. Lines 7401-8606 of flash_capi.cpp before the R5 split.
// Holds: next_step, qe_spec_step, spec_step_impl; batch tier: ppb_step, brows, bahead, qe_step_batch, qe_release.
// Piece of capi.cpp, included inside extern "C" after capi_prefill.inc.
// the next step's shape: lookup drafts (found on the device by the last step) or an MTP step; false: no room
static bool next_step(FE* e, int& ks, bool& lk, bool ahead = false) {
    lk = e->k > 0 && e->lk_next > 0 && !e->S().nolk;
    // after a lookup step the chain ran on the device when needed; [qfn-mtp-conf] after an MTP step: the drafts its
    // confidence-limited chain kept
    const Worker* wd = e->W[0];
    // [q35-dflash-build] DFlash2: the drafts the worker holds (block or MTP chain), capped below like the MTP count
    const int kd = wd->dfl_on() ? std::max(1, wd->dfl_kv()) : e->S().ck > 0 ? e->S().ck : e->k;
    ks = lk ? e->lk_next : kd;
    const int hn = e->S().hist.size();
    if (lk && hn + ks + 2 > e->ctx) { lk = false; ks = kd; }
    // the reply's limit (qe_set_limit): a step emits at most its drafts + 1 tokens, so it verifies at most remain - 1
    // drafts (an MTP step: fewer drafts than the chain made are verified, the rest never counts). Before, a step near
    // the limit could emit up to k tokens past it (QFN TP: max_tokens N gave N + 1)
    if (const int rem = e->S().remain; rem > 0 && ks > rem - 1) { lk = false; ks = std::min(kd, rem - 1); }  // (review L4: the kept count)
    // rows a step writes: an MTP step's chain writes the draft layer's K/V up to hn + ks + kc - 1, kc = max(ks, kmax) on
    // a confidence step (spec_launch's rule), ks otherwise (qfn_confk review M1 / re-review R1); a lookup step as before
    const Worker* w0 = e->W[0];
    auto need = [&](int s) {
        if (lk) return hn + s + 2;
        const bool cf = w0->conf_on() && s >= w0->conf_kmin();
        if (w0->dfl_on()) return hn + s + std::max({2, s, e->k});  // (an MTP-picked step's chain: e->k rows past them)
        return hn + s + std::max(2, cf ? std::max(s, w0->conf_kmax()) : s);
    };
    // near the context limit an MTP step that does not fit verifies fewer drafts (below kmin: no confidence chain)
    // instead of ending the reply up to kmax - ks tokens early (qfn_confk review L1)
    if (!lk) while (ks > 1 && need(ks) > e->ctx) ks--;
    const int nr = need(ks);
    if (nr > e->ctx) return false;
    // the step's rows must lie in the slot's region (grows / moves / evicts idle slots; nothing is in flight here);
    // a step launched ahead never pauses another sequence
    return ahead ? e->ensure_region(e->cs, nr, {e->cs}) : e->room_or_pause(e->cs, nr, {e->cs});
}

static int spec_step_impl(void* p, int* out);
int qe_trim(void* p, int slot, int pos);
static bool cut_tail(FE* e, int slot, const int* out, int& cnt);  // [q4-tc-batch]
void qe_step_batch(void* p, const int* slots, int n, int* out, int* cnt);
static void force_took(FE* e, Slot& q, int slot, const int* t, int n);  // [forced-batch]
// mode B, a grammar-constrained slot (structured output, the thinking budget's forced close): one step alone through the
// stages, the caller's drafts (spec_io[16..]) verified with its mask rows (qe_mask_buffer) on the last stage, accept limit
// = those drafts (the drafts never cross the forced boundary), no rounds ahead; the model's next drafts to spec_io[0..]
static int ppb_con_step(FE* e, int slot, int* out) {
    Slot& q = e->sl.at(slot);
    if (q.pending < 0 || q.fault) return 0;
    if (q.paused && !e->unpause_slot(slot, {slot})) {
        if (!e->paused_forever(q)) return 0;
        out[0] = EOS;
        return 1;
    }
    if (e->cs != slot) e->bind(slot);
    int* io = e->sio(slot);
    const unsigned* mhb = e->mh(slot);
    const int W = Worker::MASK_WORDS;
    if (e->k == 0) {  // plain decoding: the host-driven forward, mask row 0 on the last stage (the bound slot's head)
        const int hn = q.hist.size();
        if (hn + 2 > e->ctx || !e->room_or_pause(slot, hn + 2, {slot})) return 0;
        e->job = [&](int r) { if (e->W[r]->plan().last()) e->W[r]->upload_mask(mhb, 1); };  // (every head rank masks its slice)
        e->run("ppb_con_step");
        const int t = e->forward({q.pending}, hn);  // (pushes the pending token to the history)
        if (e->take_nf()) { e->fault(slot, "constrained step (pipeline)", hn); return 0; }
        if (q.pen) {
            e->job = [&](int r) { e->W[r]->pen_host(&t, 1, hn + 1); };
            e->run("ppb_con_step");
        }
        q.pending = t;
        q.synced = false;
        q.rb_pos = -1;
        if (q.remain >= 0) q.remain = std::max(0, q.remain - 1);
        out[0] = t;
        q.count_step(false, 0, 1);
        return 1;
    }
    const int kb = std::max(1, std::min({e->k, (int)Worker::MASK_ROWS - 1, MAXM - 1}));
    const int kv = std::max(0, std::min({io[16], kb, 15}));
    const int hn = q.hist.size();
    if (hn + kb + 2 > e->ctx || !e->room_or_pause(slot, hn + kb + 2, {slot})) return 0;
    // mask rows of every row of the step (kb + 1): the caller's kv + 1, the rows past the accept limit repeat row kv
    // (never emitted; a valid token keeps the MTP rows of the step in range)
    e->conmask.resize((size_t)(kb + 1) * W);
    for (int r = 0; r <= kb; r++) memcpy(e->conmask.data() + (size_t)r * W, mhb + (size_t)std::min(r, kv) * W, (size_t)W * 4);
    std::vector<int> bases(e->sl.size());
    for (size_t s = 0; s < e->sl.size(); s++) bases[s] = e->sl[s].base;
    std::vector<int> em;
    auto cont = [&](int, const int* t, int c, int*) { em.assign(t, t + c); return false; };
    PpEngine::SrvCon con;
    con.drafts = io + 17;
    con.nd = kv;
    con.mask = e->conmask.data();
    con.mrows = kb + 1;
    std::vector<char> bad(1, 0);
    e->ppb->srv_decode({slot}, bases, {kv}, kb, 1, cont, &con, &bad);
    if (bad[0]) { e->fault(slot, "constrained step (pipeline)", hn); return 0; }
    const int cnt = (int)em.size();
    if (cnt == 0) return 0;
    q.lk_stale = true; q.ck = -1;
    q.rb_pos = hn;
    q.rb_rows = cnt;
    q.hist.push_back(q.pending);
    for (int i = 0; i + 1 < cnt; i++) q.hist.push_back(em[i]);
    q.pending = em[cnt - 1];
    q.synced = false;
    q.bhist = -1;
    for (int i = 0; i < cnt; i++) out[i] = em[i];
    if (q.remain >= 0) q.remain = std::max(0, q.remain - cnt);
    q.count_step(false, kv, cnt);
    std::vector<int> row;  // the model's drafts for the next step (the last stage's row after this step)
    io[0] = 0;
    if (e->ppb->relay_row(slot, row)) {
        io[0] = std::min(e->k, 15);
        for (int i = 0; i < io[0]; i++) io[1 + i] = row[1 + i];
    }
    return cnt;
}
int qe_spec_step(void* p, int* out) {
    FE* e = (FE*)p;
    CpHostHold cp_hold(e, -1, "a step");  // [win-d3-excl]
    e->pp_idle_polls = 0;
    if (e->bin) e->drain();  // [qfn-bdec4-ahead] a batched step launched ahead: dropped before a single step
    if (e->S().fault) return 0;
    // idle conversations out of VRAM for the expert cache on the single-sequence path too (club-3090 #1928: after a
    // soak, c=1 decode at 8 slots ran with 2,158 of 9,022 cache slots, -21 %; only the batched step reclaimed)
    if (!e->ppb && !e->prefilling(e->cs)) e->reclaim_idle();
    if (!e->ppb && !e->prefilling(e->cs)) e->pre_archive();  // [dyn-slots-r1fix] (review M3)
    // the bound slot must belong to a running reply: not released, its prompt not still being prefilled (a step there
    // would continue another conversation and hand its tokens to the caller's request)
    if (e->prefilling(e->cs) || !e->S().active) {
        static long long n_bug = 0;
        static double t_bug = 0;
        n_bug++;
        if (FE::now_ms() - t_bug > 1000) {  // at most one line per second, with the count
            t_bug = FE::now_ms();
            fprintf(stderr, "[qflash] BUG: single step on slot %d (%s): no tokens; the caller must qe_resume its running "
                            "sequence first (%lld refused steps)\n", e->cs, e->prefilling(e->cs) ? "its prompt is being prefilled" : "not active", n_bug);
            fflush(stderr);
        }
        return 0;
    }
    if (e->ppb) {  // mode B: the bound slot as a batch of one (batched steps through the stages)
        const int s = e->cs;  // (a constrained slot: qe_step_batch steps it alone, after any tokens filed for it)
        int c = 0;
        qe_step_batch(p, &s, 1, out, &c);
        return c;
    }
    Slot& qf = e->S();
    const bool forced = !qf.fz.empty() && !qf.con && e->k > 0;
    if (forced) {
        // [forced-batch] a forced slot stepped alone: the constrained step the server used to plan (one-token mask rows,
        // the forced tokens as drafts, kv = min(forced left - 1, k, 7, reply limit - 1)), so its tokens and rows are the same
        const int s = e->cs, W = Worker::MASK_WORDS;
        int kv = std::max(0, std::min({(int)qf.fz.size() - qf.fi - 1, e->k, 7}));
        if (qf.remain >= 0) kv = std::max(0, std::min(kv, qf.remain - 1));
        unsigned* M = e->mh(s);
        for (int r = 0; r <= kv; r++) {
            const int t = qf.fz[qf.fi + r];
            memset(M + (size_t)r * W, 0, (size_t)W * 4);
            M[(size_t)r * W + (t >> 5)] = 1u << (t & 31);
        }
        int* io = e->sio(s);
        io[16] = kv;
        for (int i = 0; i < kv; i++) io[17 + i] = qf.fz[qf.fi + i];
        qf.con = true;
        e->job = [&](int r) { e->W[r]->set_constrained(s, true); };
        e->run("qe_spec_step");
    }
    const int n = spec_step_impl(p, out);
    if (forced) {
        Slot& q2 = e->sl[e->cs];
        q2.con = false;
        const int s = e->cs;
        e->job = [&](int r) { e->W[r]->set_constrained(s, false); };
        e->run("qe_spec_step");
    }
    if (e->take_nf()) {  // the step's rows (the bound slot's) had non-finite values: no tokens, the request fails
        e->fault(e->cs, "decode step", (int)e->S().hist.size());
        return 0;
    }
    if (forced) {
        Slot& q3 = e->S();
        // (review L2) a slot paused for good / without room ends with EOS alone: the reply ends, no forced-token mismatch
        if (n == 1 && out[0] == EOS && !q3.fz.empty() && q3.fz[q3.fi] != EOS) q3.fz.clear(), q3.fi = 0;
        else force_took(e, q3, e->cs, out, n);
    }
    return n;
}
// [q4-stop-ahead] FLASH_STOP_AHEAD=0 (review L3): a slot with stop strings is never launched ahead and a launched step is
// dropped once a stop risk is found (the take test), no drafts are taken at a step's finish, qe_set_limit drops nothing for
// such a slot (master behaviour)
static bool stop_ahead() {
    static const bool on = env_int("FLASH_STOP_AHEAD", 1) != 0;
    return on;
}
static int spec_step_impl(void* p, int* out) {
    FE* e = (FE*)p;
    Slot& q = e->S();
    if (q.pending < 0) return 0;
    q.lp_bstep = false;  // [q4-logprobs-batch] (a single step: its logits, if any, are the per-slot rows of qe_logits_read)
    if (q.paused && !e->unpause_slot(e->cs, {e->cs})) {  // stepped alone: resumes as soon as its region fits
        if (!e->paused_forever(q)) return 0;
        out[0] = EOS;
        return 1;
    }
    q.synced = false;
    if (e->k == 0) {
        if ((int)q.hist.size() + 2 > qe_max_context(p) || !e->room_or_pause(e->cs, (int)q.hist.size() + 2, {e->cs})) return 0;
        // constrained (structured output without MTP): this step's mask row 0, which the caller rewrites every step
        const unsigned* mh0 = q.con ? e->mh(e->cs) : nullptr;
        e->job = [&](int r) { e->W[r]->ws_ensure(); if (mh0) e->W[r]->upload_mask(mh0, 1); };
        e->run("spec_step_impl");
        const int pos = q.hist.size();
        const int t = e->forward({q.pending}, pos);
        if (q.pen) {
            e->job = [&](int r) { e->W[r]->pen_host(&t, 1, pos + 1); };
            e->run("spec_step_impl");
        }
        q.pending = t;
        out[0] = t;
        q.count_step(false, 0, 1);
        return 1;
    }
    if (q.con) {  // grammar-constrained: the caller's drafts (spec_io[16..]) verified with its masks, no lookahead / lookup
        e->drain();
        int* io = e->sio(e->cs);
        const unsigned* mhb = e->mh(e->cs);
        const int kv = std::max(0, std::min({io[16], e->k, 15}));
        const int hn = q.hist.size(), kk = std::max(kv, e->k);
        if (hn + kk + 2 > e->ctx || !e->room_or_pause(e->cs, hn + kk + 2, {e->cs})) return 0;
        e->job = [&](int r) {
            e->W[r]->sv_load();
            e->W[r]->upload_mask(mhb, kv + 1);
            e->W[r]->upload_drafts(io + 17, kv);
            e->W[r]->spec_launch_con(kv, e->k);
        };
        e->run("spec_step_impl");
        std::vector<int> em(MAXM + 1);
        int cnt = 0;
        e->job = [&](int r) {
            std::vector<int> v(MAXM + 1);
            const int c = e->W[r]->spec_finish(v.data());
            if (r == 0) { em = v; cnt = c; io[0] = e->W[0]->next_drafts(e->cs, e->k, io + 1); }
        };
        e->run("spec_step_impl");
        e->prev_lk = false;
        e->lk_next = 0;
        q.lk_stale = true; q.ck = -1;
        q.rb_pos = (int)q.hist.size();
        q.rb_rows = cnt;
        q.hist.push_back(q.pending);
        for (int i = 0; i + 1 < cnt; i++) q.hist.push_back(em[i]);
        q.pending = em[cnt - 1];
        for (int r = 0; r < e->ng; r++) e->W[r]->set_prev_m(cnt);
        for (int i = 0; i < cnt; i++) out[i] = em[i];
        if (q.remain >= 0) q.remain = std::max(0, q.remain - cnt);
        q.count_step(false, kv, cnt);
        return cnt;
    }
    if (!e->inflight) {  // the slot's speculative state may be in its stash (batched steps / a switch)
        e->job = [&](int r) { e->W[r]->sv_load(); };
        e->run("spec_step_impl");
        if (q.lk_stale) {
            q.lk_stale = false;
            e->lk_next = 0;
            e->prev_lk = false;
            if (e->W[0]->lookup_on()) {
                std::vector<int> h = q.hist;
                h.push_back(q.pending);
                e->job = [&](int r) { e->W[r]->set_history(h.data(), (int)h.size(), e->k); };
                e->run("spec_step_impl");
                e->lk_next = e->W[0]->lookup_drafts();
            }
        }
    }
    int ks;
    bool lk;
    if (e->inflight) {  // launched ahead by the previous call
        ks = e->ahead_ks;
        lk = e->ahead_lk;
    } else {
        if (!next_step(e, ks, lk)) return 0;
        e->job = [&](int r) { e->W[r]->spec_launch(ks, lk); };
        e->run("spec_step_impl");
    }
    e->inflight = false;
    std::vector<int> em(MAXM + 1);
    int cnt = 0;
    // [q4-stop-ahead] stop strings: the next step's drafts read with the finish (the stream is idle then), so qe_drafts
    // answers for a step launched ahead without waiting for it (and with its drafts, not those of the step after it)
    const bool wd = q.want_drafts && stop_ahead();
    const int hw = e->hw();
    std::vector<int> drb(MAXM - 1);  // (vtok_ holds MAXM ints: the pending token + MAXM - 1 drafts)
    e->job = [&](int r) {
        std::vector<int> v(MAXM + 1);
        const int c = e->W[r]->spec_finish(v.data());
        if (r == 0) { em = v; cnt = c; }
        if (wd && r == hw) e->W[r]->next_drafts(e->cs, MAXM - 1, drb.data());
    };
    e->run("spec_step_impl");
    q.ck = e->W[0]->conf_next(-1);  // [qfn-mtp-conf] (-1: not a confidence step)
    e->prev_lk = lk;
    e->lk_next = e->W[0]->lookup_drafts();
    // processed now: the previous pending token + the accepted drafts (all emitted tokens but the last)
    q.rb_pos = (int)q.hist.size();
    q.rb_rows = cnt;
    q.hist.push_back(q.pending);
    for (int i = 0; i + 1 < cnt; i++) q.hist.push_back(em[i]);
    q.pending = em[cnt - 1];
    for (int r = 0; r < e->ng; r++) e->W[r]->set_prev_m(cnt);
    for (int i = 0; i < cnt; i++) out[i] = em[i];
    if (q.remain >= 0) q.remain = std::max(0, q.remain - cnt);  // 0: exhausted (-1: no limit)
    // [q4-tc-batch] the slot's cut token (qe_cut_after): the step's tokens end there; the caller changes the slot's
    // decoding next (nothing launched ahead)
    const int cnt0 = cnt;
    const bool cut = q.cut >= 0 && q.fz.empty() && cut_tail(e, e->cs, out, cnt);
    // (review L5: after the cut; [q4-dfl-adapt] review L1: a DFlash2-managed step's verified count, which can be 0 while ks is 1)
    q.count_step(lk, e->W[0]->dfl_on() && !lk ? e->W[0]->dfl_lkv() : ks, cnt);
    if (wd && cnt == cnt0) {  // [q4-stop-ahead] (review M1: as many as the next step may verify: lookup, DFlash, MTP chain)
        q.dr = drb, q.dr_h = (int)q.hist.size(), q.dr_p = q.pending;
        const Worker* w0 = e->W[0];
        // [q4-lk-dfl] (review M1) a lookup step next: its drafts are the lookup result (they reach vtok_ only inside
        // that step), read from the host-mapped copy of the finished step
        if (e->lk_next > 0 && !q.nolk) w0->lookup_draft_rows(e->lk_next, q.dr.data());
        q.dr_n = std::min(MAXM - 1, std::max({e->k, e->lk_next, w0->dfl_on() ? w0->dfl_kv() : 0, q.ck}));
    }
    // lookahead: queue the next step now, so the GPU runs it while the caller handles these tokens. Not after an
    // end token, past the reply's limit, near a stop string (qe_set_no_ahead) or while a prefill waits.
    bool eos = cut;
    for (int i = 0; i < cnt; i++) eos |= out[i] == EOS || out[i] == EOS + 2;
    static const bool la_env = env_int("FLASH_LOOKAHEAD", 1);
    if (la_env && e->lookahead && !e->no_ahead && !eos && q.remain != 0 && pf_ahead_ok(e)) {
        int ks2;
        bool lk2;
        if (next_step(e, ks2, lk2, true)) {
            e->job = [&](int r) { e->W[r]->ahead_save(); e->W[r]->spec_launch(ks2, lk2); };
            e->run("spec_step_impl");
            e->inflight = true;
            e->ahead_ck = q.ck;
            e->ahead_ks = ks2;
            e->ahead_lk = lk2;
        }
    }
    return cnt;
}

// ---- batch tier: several slots in one step
// mode B: the slots in groups through the stages (PpEngine::srv_decode), up to FLASH_PPB_ROUNDS (default 4; one slot:
// FLASH_PPB_ROUNDS1, default 2) steps per call while no prompt is being prefilled, so the pipeline fills and drains once
// per call instead of once per step. A slot stops early at an end token, its limit (qe_set_limit), a stop risk
// (qe_set_no_ahead: one step, the last is undoable as in TP), 64 tokens, or when its region has no room for more rows.
static int brows(FE* e, const Slot& q, int kb, int& lim, int nrun);
static void brows_fit(std::vector<int>& rows, std::vector<int>& lims, int kb, int n);

namespace {
struct LkStats {
    unsigned long long steps = 0, lookup_steps = 0, drafts_offered = 0, drafts_accepted = 0;
    unsigned long long rows = 0, match_sum = 0, match_max = 0, uploads = 0, upload_bytes = 0;
};
LkStats g_lkst;
void lkstats_maybe_log(FE* e) {
    static const int every = env_int("FLASH_LK_STATS_EVERY", 256);
    static const bool on = env_int("FLASH_LK_STATS", 0) != 0;
    static unsigned long long last_print = 0;
    if (!on || every <= 0 || g_lkst.steps < last_print + (unsigned long long)every) return;
    last_print = g_lkst.steps;
    static LkStats prev;
    LkStats w;
    w.steps = g_lkst.steps - prev.steps;
    w.lookup_steps = g_lkst.lookup_steps - prev.lookup_steps;
    w.drafts_offered = g_lkst.drafts_offered - prev.drafts_offered;
    w.drafts_accepted = g_lkst.drafts_accepted - prev.drafts_accepted;
    w.rows = g_lkst.rows - prev.rows;
    w.match_sum = g_lkst.match_sum - prev.match_sum;
    w.uploads = g_lkst.uploads - prev.uploads;
    w.upload_bytes = g_lkst.upload_bytes - prev.upload_bytes;
    prev = g_lkst;
    const double share = w.steps ? (double)w.lookup_steps / w.steps : 0.0;
    const double acc = w.drafts_offered ? (double)w.drafts_accepted / w.drafts_offered : 0.0;
    const double rows_per_step = w.steps ? (double)w.rows / w.steps : 0.0;
    const double match_mean = w.lookup_steps ? (double)w.match_sum / w.lookup_steps : 0.0;
    const int ch = e ? e->W[0]->corpus_head() : 0;
    unsigned long long cpk = 0;
    long long pk = 0;
    int chh = 0;
    if (e)
        for (int r = 0; r < e->ng; r++) {
            cpk += e->W[r]->batch_corpus_picks();
            pk += e->W[r]->batch_picks();
            if (r + 1 == e->ng) chh = e->W[r]->corpus_head();
        }
    static unsigned long long last_cpk = 0;
    const unsigned long long wcpk = cpk - last_cpk;
    last_cpk = cpk;
    fprintf(stderr, "[lkstats] corpus=%d corpusf=%d picks=%lld corpus_picks=%llu steps=%llu lookup_share=%.3f offered=%llu accepted=%llu accept_rate=%.3f "
                    "rows/step=%.2f match_mean=%.1f match_max=%llu uploads=%llu upload_mb=%.1f\n",
            ch, chh, pk, wcpk, w.steps, share, w.drafts_offered, w.drafts_accepted, acc,
            rows_per_step, match_mean, g_lkst.match_max, w.uploads, w.upload_bytes / 1048576.0);
}
}
static void ppb_step(FE* e, const std::vector<int>& run, std::vector<int> lims, const std::vector<int>& idx, int kb, const int* slots, int n,
                     int* out, int* cnt) {
    const int nr = run.size();
    static const bool pplk = env_int("FLASH_PP_LOOKUP", 0) != 0;
    e->ppb_kb = kb;
    if (kb == 0) {  // no drafts (k = 0): host-driven forwards through the stages, one slot at a time
        for (int j = 0; j < nr; j++) {
            Slot& q = e->sl[run[j]];
            if (e->cs != run[j]) e->bind(run[j]);
            if ((int)q.hist.size() + 2 > e->ctx) { out[idx[j] * 64] = EOS; cnt[idx[j]] = 1; continue; }
            const int pos = q.hist.size();
            const int t = e->forward({q.pending}, pos);
            if (q.pen) {
                e->job = [&](int r) { e->W[r]->pen_host(&t, 1, pos + 1); };
                e->run("ppb_step");
            }
            q.pending = t;
            q.synced = false;
            q.rb_pos = -1;
            if (q.remain >= 0) q.remain = std::max(0, q.remain - 1);
            out[idx[j] * 64] = t;
            cnt[idx[j]] = 1;
            q.count_step(false, 0, 1);
        }
        return;
    }
    // persistent pipeline (no prompt in flight; FLASH_PPB_PERSIST=0: rounds per call as before)
    static const bool persist = env_int("FLASH_PPB_PERSIST", 1) != 0;
    if (persist && e->pfs.empty()) {
        // the slots' region room first (a move settles the pipeline: its steps go to ppb_out, returned below)
        static const int AH = std::max(1, env_int("FLASH_PPB_AHEAD", 4));
        const int ahmax = std::max(1, std::min(AH, 64 / (kb + 1) - 1));
        const std::vector<int> prot(slots, slots + n);
        std::vector<PpEngine::BgReq> req(nr);
        std::vector<char> hold(nr);
        for (int j = 0; j < nr; j++) {
            Slot& q = e->sl[run[j]];
            hold[j] = q.noahead || q.want_drafts;  // stop strings: one step per call (the server checks the drafts first)
            const int ah = hold[j] ? 1 : ahmax;
            const int dp = std::max((int)q.hist.size(), e->ppb->bg_pos(run[j]));
            const int rw = pplk ? std::max(kb + 1, e->W[0]->blk_lmax() + 1) : kb + 1;
            const int need = std::min(e->ctx, dp + (ah + 1) * rw + 2);
            e->ensure_region(run[j], need, prot);
        }
        std::vector<int> bases(e->sl.size());
        for (size_t s = 0; s < e->sl.size(); s++) bases[s] = e->sl[s].base;
        std::vector<int> rows(nr, kb + 1);
        if (pplk && kb > 0 && e->W[0]->batch_lookup()) {
            static const int lkctx0 = env_int("FLASH_PP_LK_CTX", 0);
            for (int j = 0; j < nr; j++) {
                const int s = run[j];
                Slot& q = e->sl[s];
                if (q.bhist == (int)q.hist.size() + 1 || !e->ppb->bg_at_host(s)) continue;
                std::vector<int> h = q.hist;
                h.push_back(q.pending);
                if (lkctx0 > 0 && (int)h.size() > lkctx0) h.erase(h.begin(), h.end() - lkctx0);
                e->job = [&](int r) { e->W[r]->set_bhist(s, h.data(), (int)h.size()); };
                e->run("ppb_step");
                q.bhist = (int)q.hist.size() + 1;
                q.blk = 0;
                g_lkst.uploads++;
                g_lkst.upload_bytes += (unsigned long long)h.size() * sizeof(int) * (unsigned long long)e->ng;
            }
            for (int j = 0; j < nr; j++) rows[j] = brows(e, e->sl[run[j]], kb, lims[j], nr);
            brows_fit(rows, lims, kb, 0);  // (mode B: DECM rows)
        }
        for (int j = 0; j < nr; j++) {
            Slot& q = e->sl[run[j]];
            PpEngine::BgReq& r = req[j];
            r.slot = run[j];
            r.rem = q.remain;
            r.lim = lims[j];
            r.rows = rows[j];
            r.ahead = hold[j] ? 1 : ahmax;
            r.pos = (int)q.hist.size();
            r.room = std::min(e->ctx, q.cap * e->period - e->reserve);
        }
        if (!e->ppb->bg_run(req, kb, bases)) {  // k or a base changed under running members: settle, start again
            e->ppb_settle();
            for (int j = 0; j < nr; j++) req[j].pos = (int)e->sl[run[j]].hist.size(), req[j].rem = e->sl[run[j]].remain;
            CHECK(e->ppb->bg_run(req, kb, bases), "flash pipeline: persistent decode refused after a settle");
        }
        std::vector<int> em(nr, 0);
        for (int j = 0; j < nr; j++) {
            Slot& q = e->sl[run[j]];
            const int i = idx[j];
            if (!q.ppb_out.empty()) {  // filed at a settle: these first (the slot already runs again)
                cnt[i] = std::min<int>(64, q.ppb_out.size());
                std::copy(q.ppb_out.begin(), q.ppb_out.begin() + cnt[i], out + i * 64);
                q.ppb_out.erase(q.ppb_out.begin(), q.ppb_out.begin() + cnt[i]);
                continue;
            }
            PpEngine::BgTake t;
            {
                FE::WaitMon wm(e, "mode B decode wait (bg_take)");
                t = e->ppb->bg_take(run[j], hold[j]);
            }
            e->ppb_apply(run[j], t, out + i * 64, &cnt[i]);
            if (q.fault) cnt[i] = 0;
            em[j] = cnt[i];
        }
        if (pplk) {
            g_lkst.steps += e->ppb_lk.steps;
            g_lkst.lookup_steps += e->ppb_lk.lookup;
            g_lkst.drafts_offered += e->ppb_lk.offered;
            g_lkst.drafts_accepted += e->ppb_lk.accepted;
            g_lkst.rows += e->ppb_lk.rows;
            g_lkst.match_sum += e->ppb_lk.match;
            if (e->ppb_lk.match_max > g_lkst.match_max) g_lkst.match_max = e->ppb_lk.match_max;
            e->ppb_lk = FE::PpbLk();
            lkstats_maybe_log(e);
        }
        return;
    }
    static const int R0 = std::max(1, env_int("FLASH_PPB_ROUNDS", 4)), R1 = std::max(1, env_int("FLASH_PPB_ROUNDS1", 2));
    const int R = e->pfs.empty() ? (nr == 1 ? R1 : R0) : 1;
    std::vector<int> rmax(nr, 1);
    const std::vector<int> prot(slots, slots + n);
    for (int j = 0; j < nr && R > 1; j++) {
        Slot& q = e->sl[run[j]];
        const int need = (int)q.hist.size() + R * (kb + 1) + 2;
        if (!q.noahead && need <= e->ctx && e->ensure_region(run[j], need, prot)) rmax[j] = std::min(R, 64 / (kb + 1));
    }
    std::vector<int> bases(e->sl.size());
    for (size_t s = 0; s < e->sl.size(); s++) bases[s] = e->sl[s].base;
    std::vector<std::vector<int>> toks(nr), steps(nr);
    std::vector<int> rem(nr);
    for (int j = 0; j < nr; j++) rem[j] = e->sl[run[j]].remain;
    auto cont = [&](int j, const int* t, int c, int* lim) {  // (the last stage's thread)
        for (int i = 0; i < c; i++) toks[j].push_back(t[i]);
        steps[j].push_back(c);
        bool eos = false;
        for (int i = 0; i < c; i++) eos |= t[i] == EOS || t[i] == EOS + 2;
        if (rem[j] >= 0) rem[j] = std::max(0, rem[j] - c);
        *lim = rem[j] > 0 ? std::min(kb, rem[j] - 1) : kb;
        return !eos && rem[j] != 0 && (int)steps[j].size() < rmax[j] && (int)toks[j].size() + kb + 1 <= 64;
    };
    std::vector<char> bad(nr, 0);
    std::vector<int> rows(nr, kb + 1), lkm(nr, 0);
    static const int lkctx = env_int("FLASH_PP_LK_CTX", 0);
    if (pplk && kb > 0 && e->W[0]->batch_lookup()) {
        for (int s : run) {
            Slot& q = e->sl[s];
            const int want = (int)q.hist.size() + 1;
            if (q.bhist == want) continue;
            std::vector<int> h = q.hist;
            h.push_back(q.pending);
            if (lkctx > 0 && (int)h.size() > lkctx) h.erase(h.begin(), h.end() - lkctx);
            e->job = [&](int r) { e->W[r]->set_bhist(s, h.data(), (int)h.size()); };
            e->run("ppb_step");
            q.bhist = want;
            q.blk = 0;
            g_lkst.uploads++;
            g_lkst.upload_bytes += (unsigned long long)h.size() * sizeof(int) * (unsigned long long)e->ng;
        }
        for (int j = 0; j < nr; j++) rows[j] = brows(e, e->sl[run[j]], kb, lims[j], nr);
        brows_fit(rows, lims, kb, 0);  // (mode B: DECM rows)
    }
    e->ppb->srv_decode(run, bases, lims, kb, R, cont, nullptr, &bad, pplk ? &rows : nullptr, pplk ? &lkm : nullptr);
    for (int j = 0; j < nr; j++)  // non-finite rows: only their slots fail
        if (bad[j]) e->fault(run[j], "batch step (pipeline)", (int)e->sl[run[j]].hist.size());
    if (pplk) lkstats_maybe_log(e);
    for (int j = 0; j < nr; j++) {
        Slot& q = e->sl[run[j]];
        const int i = idx[j];
        if (q.fault) { cnt[i] = 0; continue; }
        const bool lkrows = pplk && kb > 0 && lkm[j] > kb;
        size_t at = 0;
        for (int m : steps[j]) {
            q.rb_pos = (int)q.hist.size();
            q.rb_rows = m;
            q.hist.push_back(q.pending);
            for (int t = 0; t + 1 < m; t++) q.hist.push_back(toks[j][at + t]);
            q.pending = toks[j][at + m - 1];
            q.count_step(lkrows, lims[j], m);
            if (lkrows) {
                q.blk_last = lims[j];
                q.blk_full = m - 1 >= lims[j];
            }
            at += m;
        }
        q.synced = false;
        q.lk_stale = true; q.ck = -1;
        q.bhist = (pplk && kb > 0 && e->W[0]->batch_lookup() && q.bhist >= 0) ? q.bhist + (int)toks[j].size() : -1;
        q.blk = pplk ? lkm[j] : 0;
        q.remain = rem[j];
        if (pplk) {
            g_lkst.steps++;
            g_lkst.rows += (unsigned long long)rows[j];
            g_lkst.match_sum += (unsigned long long)lkm[j];
            if ((unsigned long long)lkm[j] > g_lkst.match_max) g_lkst.match_max = (unsigned long long)lkm[j];
            if (lkrows) {
                g_lkst.lookup_steps++;
                g_lkst.drafts_offered += (unsigned long long)(rows[j] - 1);
                {
                    const unsigned long long off = (unsigned long long)(rows[j] - 1);
                    const unsigned long long em  = (unsigned long long)(toks[j].size() - 1);
                    g_lkst.drafts_accepted += em < off ? em : off;
                }
            }
        }
        for (size_t t = 0; t < toks[j].size(); t++) out[i * 64 + t] = toks[j][t];
        cnt[i] = (int)toks[j].size();
    }
}
void qe_set_concurrent(void*, int) {}
void qe_resume(void* p, int slot) {
    FE* e = (FE*)p;
    if (e->cs != slot) e->bind(slot);
}
// one speculative step of n active slots together: out[i * 64 ..] gets cnt[i] tokens of slots[i]
// FLASH_PROF_STEPS=a,b: cudaProfilerStart before batched step a, Stop before step b (nsys capture range); every batched
// launch counts, also one launched ahead ([qfn-bdec4-ahead] review L4)
static void prof_steps_tick() {
    static long long bstep = 0, pa = -1, pb = -1;
    static bool init = false;
    if (!init) { init = true; if (const char* v = env_str("FLASH_PROF_STEPS")) sscanf(v, "%lld,%lld", &pa, &pb); }
    if (bstep == pa || bstep == pb) {
        if (bstep == pa) cudaProfilerStart(); else cudaProfilerStop();
    }
    bstep++;
}
// the tokens of one finished batched launch (nr segments) into the slots' histories and the caller's arrays
// [forced-batch] a forced segment's accept limit: never past its forced tokens (nor the reply's limit)
static void fcap(FE*, const Slot& q, int& lim) {
    if (q.fz.empty()) return;
    lim = std::max(0, std::min(lim, (int)q.fz.size() - q.fi - 1));
    if (q.remain > 0) lim = std::min(lim, q.remain - 1);
}
// [forced-batch] per row of a launch: the forced output token (-1: none); rows past a segment's accept limit repeat its
// last forced token (never emitted; valid ids). Returns false when no segment is forced (fo unused)
static bool bfo(FE* e, const int* sl, int n, const int* rows, const int* lims, std::vector<int>& fo) {
    fo.clear();
    bool any = false;
    for (int j = 0; j < n; j++) {
        const Slot& q = e->sl[sl[j]];
        for (int i = 0; i < rows[j]; i++) fo.push_back(q.fz.empty() ? -1 : q.fz[q.fi + std::min(i, lims[j])]);
        any |= !q.fz.empty();
    }
    return any;
}
// [forced-batch] a step's tokens of a forced slot: they must be its next forced tokens; the sequence ends when all came
static void force_took(FE* e, Slot& q, int slot, const int* t, int n) {
    if (q.fz.empty()) return;
    for (int i = 0; i < n; i++) {
        if (q.fi < (int)q.fz.size() && t[i] == q.fz[q.fi]) { q.fi++; continue; }
        fprintf(stderr, "[qflash] BUG: forced tokens of slot %d: token %d where %d was forced (%d of %zu); forcing ends\n", slot,
                t[i], q.fi < (int)q.fz.size() ? q.fz[q.fi] : -1, q.fi, q.fz.size());
        q.fz.clear(), q.fi = 0;
        return;
    }
    if (q.fi >= (int)q.fz.size()) q.fz.clear(), q.fi = 0;
    (void)e;
}
// returns true when a slot's cut token ended its tokens ([q4-tc-batch]: no step launched ahead then)
static bool bapply(FE* e, const int* grun, const int* glim, const int* gidx, int nr, const std::vector<int>& o,
                   const std::vector<int>& c, int* out, int* cnt) {
    if (const unsigned long long bad = e->take_nf()) {  // rows with non-finite values: their sequences fail, the others go on
        for (int j = 0; j < nr; j++) {
            const int r0 = e->W[0]->batch_row0(j);
            const unsigned long long rows = guard_rows(r0, glim[j]);  // ([scale-m64] 64-bit: up to 64 rows)
            if (bad & rows) e->fault(grun[j], "batch step", (int)e->sl[grun[j]].hist.size());
        }
    }
    const int kb = e->W[0]->batch_rps() - 1;
    bool cut = false;
    for (int j = 0; j < nr; j++) {
        Slot& q = e->sl[grun[j]];
        const int i = gidx[j], m = c[j];
        if (q.fault) { cnt[i] = 0; continue; }
        const bool forced = !q.fz.empty();
        q.rb_pos = (int)q.hist.size();
        q.rb_rows = m;
        q.hist.push_back(q.pending);
        for (int t = 0; t + 1 < m; t++) q.hist.push_back(o[(size_t)j * 64 + t]);
        q.pending = o[(size_t)j * 64 + m - 1];
        q.synced = false;
        q.lk_stale = true; q.ck = -1;
        // the devices appended the emitted tokens (lookup on and k > 0); [q4int2-review M6] at k = 0 they do not (F3):
        // the next k > 0 step uploads the history again
        q.bhist = (kb > 0 && e->W[0]->batch_lookup() && q.bhist >= 0) ? q.bhist + m : -1;
        if (q.remain >= 0) q.remain = std::max(0, q.remain - m);
        for (int t = 0; t < m; t++) out[i * 64 + t] = o[(size_t)j * 64 + t];
        cnt[i] = m;
        // [q35-lookup] a segment with more rows than k + 1 verified long lookup drafts (counted as lookup)
        const bool lkrows = q.fz.empty() && e->W[0]->batch_row0(j + 1) - e->W[0]->batch_row0(j) > kb + 1;
        force_took(e, q, grun[j], out + i * 64, m);
        q.blk = e->W[0]->batch_lk(j);
        q.blk_last = lkrows ? glim[j] : 0;
        q.blk_full = lkrows && m - 1 >= glim[j];
        if (!forced && q.cut >= 0) cut |= cut_tail(e, grun[j], out + i * 64, cnt[i]);  // [q4-tc-batch]
        q.count_step(lkrows, glim[j], cnt[i]);  // (review L5: after the cut, the undone rows are not counted)
        q.lp_bstep = q.lpb && !q.con;  // [q4-logprobs-batch] (its rows: Worker::lp_top)
        // [q4-stop-ahead] the next step's drafts (this step's copy of the speculative row; not after a cut undid rows)
        if (q.want_drafts && cnt[i] == m && e->W[0]->fin_rows()) {
            const int* row = e->W[0]->fin_row(grun[j]);
            q.dr.assign(row + 1, row + MAXM);  // (as the single path: MAXM - 1 drafts)
            q.dr_h = (int)q.hist.size(), q.dr_p = q.pending;
            // (review M1) the next segment verifies up to its long lookup drafts (brows: q.blk, never more), else kb
            q.dr_n = std::min(MAXM - 1, std::max({e->k, kb, q.blk}));
        }
        if (q.con) {  // [q4-grammar-batch] a constrained segment: the model's next drafts for the caller's plan (spec_io[0..])
            int* io = e->sio(grun[j]);
            // (review L4) a cut that undid rows: the device's drafts follow the dropped tokens (qe_trim reset the state)
            io[0] = kb > 0 && cnt[i] == m ? e->W[0]->next_drafts(grun[j], std::min(kb, 15), io + 1) : 0;
            io[16] = 0;  // (the caller plans the next step's drafts)
        }
    }
    return cut;
}
// [q35-lookup] rows of a slot's next batched segment: 1 + kb, or 1 + its long lookup drafts (FLASH_BLK_HI > 0) while the
// devices' batched history is current; lim: its accept limit
static void fcap(FE* e, const Slot& q, int& lim);
static int brows(FE* e, const Slot& q, int kb, int& lim, int nrun) {
    lim = q.remain > 0 ? std::min(kb, q.remain - 1) : kb;
    if (!q.fz.empty()) {  // [forced-batch] a forced segment: as many forced tokens as a constrained step verifies (k + 1, at most 8)
        // (review L3: 7 rows whatever k is tried; QFN k = 3, club N=8: round 3 TTFT 533 -> 806..839 ms, agg 870 -> 674..681
        // tok/s, likely the extra batch graph shapes (forced 8 rows next to 4-row segments); Qwen4 TP2 N=8 only +0.6 %)
        const int full = std::max(kb, std::min(e->k, 7));
        lim = full;
        fcap(e, q, lim);
        // (review L4) the last chunk keeps the full row count (rows past lim repeat the last forced token, never
        // accepted): no extra batch graph shapes; fewer only at the context end
        return 1 + std::max(lim, std::min(full, e->ctx - (int)q.hist.size() - 2));
    }
    if (e->W[0]->blk_hi() <= 0 || q.blk <= kb || q.nolk || q.bhist != (int)q.hist.size() + 1) return kb + 1;
    // FLASH_BLK_L0 > 0: the first long-lookup step of a run verifies L0 drafts, each fully accepted one doubles it (up
    // to what the match found): a copy that breaks off early costs few rows (every row pulls experts for the batch)
    static const int l0 = env_int("FLASH_BLK_L0", 0);
    int L = q.blk;
    if (e->ppb) {
        const int cap = lkb::cap(DECM, nrun, kb);
        if (L > cap) L = cap;
    }
    if (l0 > 0) L = std::min(L, q.blk_full ? std::max(l0, 2 * q.blk_last) : l0);
    if (q.remain > 0) L = std::min(L, q.remain - 1);
    L = std::min(L, e->ctx - (int)q.hist.size() - 2);  // (near the context end: fewer drafts, never an early end)
    // (review M1) draft counts in steps of 4: few total-row shapes, so few cached batch graphs (the copy continues
    // past the cut almost always; the next step takes the rest)
    static const int lq = std::max(1, env_int("FLASH_BLK_Q", 4));  // (1: any count)
    L = L / lq * lq;
    if (L <= kb) return kb + 1;
    lim = L;
    return 1 + std::max(kb, L);
}
// [scale-m64] rows of one batched launch of n sequences: DECM (the decode kernels) up to DECM / 2 sequences, so steps of
// <= 16 sequences keep their shapes (lookup drafts included); more sequences: FLASH_BATCH_ROWS (default MAXM: the rows
// past DECM run on the row-generic kernels; [qfn-hiconc-def] Flash-Next 3 cards, 32 slots: c=32 +24.3 % vs 16 slots)
static int brows_max(int n) {
    // (review M2) the batch-invariant mode (FLASH_MOE_DN_FX / FLASH_ATTN_CHUNK: a row's result must not depend on the
    // step's row count) keeps DECM rows: the wide path's gathered MoE and pf2 HC are not batch-invariant
    static const bool binv = env_int("FLASH_MOE_DN_FX", env_int("FLASH_ATTN_CHUNK", 0)) != 0;
    static const int br = binv ? DECM : std::clamp(env_int("FLASH_BATCH_ROWS", MAXM), DECM, MAXM);
    return n > DECM / 2 ? br : DECM;
}
// the rows of all segments within the launch's budget: the longest lookup segments shrink first (down to kb + 1)
static void brows_fit(std::vector<int>& rows, std::vector<int>& lims, int kb, int n) { lkb::fit(rows, lims, kb, brows_max(n)); }
// [qfn-bdec4-ahead] after a batched step of every listed slot in one launch: queue the next one now, so the GPU runs it
// while the caller handles these tokens (the c=1 lookahead of spec_step_impl for batched steps). Not after an end token,
// at a reply's limit, when a stop string may begin in this step (qe_set_no_ahead; [q4-stop-ahead]: a slot with stop
// strings goes ahead otherwise, its next drafts already on the host for qe_drafts), with a prompt being prefilled, without
// room for the next rows, or after a fault. The next qe_step_batch with the same slot list takes it; anything else drops it
// (drain). FLASH_BLOOKAHEAD=0: off
static void bahead(FE* e, const int* slots, int n, int kb, const int* out, const int* cnt) {
    static const bool on = env_int("FLASH_BLOOKAHEAD", 1) != 0;
    // (the per-slot stop-string flag only: the engine-wide no_ahead belongs to the single-sequence path, review L3)
    if (!on || !e->lookahead || e->ppb || kb <= 0 || !pf_ahead_ok(e) || n > brows_max(n) / (kb + 1)) return;
    // every decoding slot is in this list: another slot's single step would drop the launched batch each round (review M2)
    for (size_t s = 0; s < e->sl.size(); s++) {
        const Slot& q = e->sl[s];
        if (q.active && q.pending >= 0 && !q.paused && !e->prefilling((int)s) && std::find(slots, slots + n, (int)s) == slots + n) return;
    }
    std::vector<int> lims(n), rows(n);
    for (int i = 0; i < n; i++) {
        const Slot& q = e->sl.at(slots[i]);
        if (cnt[i] <= 0 || q.fault || q.con || q.paused || q.noahead || q.pending < 0 || q.remain == 0) return;
        if (q.want_drafts && !stop_ahead()) return;  // (FLASH_STOP_AHEAD=0: as before the branch)
        // [q4-stop-ahead] stop strings: the drafts the launched step verifies must be the ones qe_drafts returns (taken at
        // this step's finish: the speculative row; not forced tokens)
        if (q.want_drafts && (q.dr_h != (int)q.hist.size() || q.dr_p != q.pending || !q.fz.empty())) return;
        for (int t = 0; t < cnt[i]; t++) if (out[i * 64 + t] == EOS || out[i * 64 + t] == EOS + 2) return;
        if (e->W[0]->batch_lookup() && q.bhist != (int)q.hist.size() + 1) return;
        rows[i] = brows(e, q, kb, lims[i], n);
        if (rows[i] > kb + 1 && !e->fits_now(slots[i], (int)q.hist.size() + rows[i] + 1)) {  // (review L2: k + 1 rows instead)
            rows[i] = kb + 1;
            lims[i] = q.remain > 0 ? std::min(kb, q.remain - 1) : kb;
            fcap(e, q, lims[i]);
        }
    }
    brows_fit(rows, lims, kb, n);
    // [q4-stop-ahead] a slot with stop strings: its next drafts to the host with the step. (review M1 / L4) long lookup
    // rows go ahead too: qe_drafts returns all the drafts its next step may verify (dr_n)
    bool bw = false;
    for (int i = 0; i < n; i++) bw |= e->sl[slots[i]].want_drafts;
    std::vector<int> fo;
    const bool forced = bfo(e, slots, n, rows.data(), lims.data(), fo);
    e->reclaim_idle();  // (as the next call would, before its launch)
    const std::vector<int> all(slots, slots + n);
    for (int i = 0; i < n; i++) {
        const Slot& q = e->sl[slots[i]];
        const int hn = q.hist.size();
        if (hn + rows[i] + 1 > e->ctx || !e->ensure_region(slots[i], hn + rows[i] + 1, all)) return;
    }
    std::vector<int> bases(e->sl.size());
    for (size_t s = 0; s < e->sl.size(); s++) bases[s] = e->sl[s].base;
    e->job = [&](int r) {
        if (bw) e->W[r]->set_bwatch(true);
        e->W[r]->batch_launch_ahead(slots, bases.data(), lims.data(), n, kb, rows.data(), forced ? fo.data() : nullptr);
    };
    e->run("qe_step_batch");
    e->bin = true;
    e->bin_kb = kb;
    e->bin_slots = all;
    e->bin_lims = lims;
    e->bin_rows = rows;
}

// [scale-wide] default of FLASH_BATCH_WIDE (qe_step_batch)
#ifdef QE_Q35
constexpr int kBatchWideDefault = 1;
#else
constexpr int kBatchWideDefault = 0;
#endif
void qe_step_batch(void* p, const int* slots, int n, int* out, int* cnt) {
    FE* e = (FE*)p;
    CpHostHold cp_hold(e, -1, "a batched step");  // [win-d3-excl]
    e->pp_idle_polls = 0;
    bool take = e->bin && !e->ppb && n == (int)e->bin_slots.size() && std::equal(slots, slots + n, e->bin_slots.begin());
    for (int i = 0; take && i < n; i++) {  // (a slot constrained, paused or faulted since the launch: dropped, review M1)
        const Slot& q = e->sl.at(slots[i]);
        // [q4-stop-ahead] a stop risk found since the launch concerns the launched step itself: it is taken (it stays
        // undoable: nothing is launched after it); a limit lowered since the launch dropped it (qe_set_limit)
        take = !q.con && !q.paused && !q.fault && (stop_ahead() || (!q.noahead && !q.want_drafts));
    }
    if (take) {
        prof_steps_tick();
        // [qfn-bdec4-ahead] the step launched ahead for this slot list: its tokens, then maybe the next one ahead
        e->bin = false;
        const int nr = n, kb = e->bin_kb;
        const std::vector<int> lims = e->bin_lims;
        std::vector<int> o((size_t)nr * 64), c(nr), idx(nr);
        for (int i = 0; i < nr; i++) idx[i] = i;
        e->job = [&](int r) {
            std::vector<int> oo((size_t)nr * 64), cc(nr);
            e->W[r]->batch_finish(oo.data(), cc.data());
            if (r == 0) { o = oo; c = cc; }
        };
        e->run("qe_step_batch");
        if (!bapply(e, slots, lims.data(), idx.data(), nr, o, c, out, cnt)) bahead(e, slots, n, kb, out, cnt);
        return;
    }
    if (!e->ppb) e->drain();  // (mode B: the persistent pipeline goes on; whatever needs the stages settles it)
    CHECK(n >= 1 && n <= kMaxSlots, "flash step_batch: %d slots", n);  // ([scale-m64] review L4: segments, not rows)
    {  // a slot listed twice: it steps once (its tokens at its first entry, the repeats get none) instead of reaching
       // batch_launch's one-segment-per-slot CHECK (rel136_fixes review L1: refuse at the API, keep the CHECK as a backstop)
        bool dup = false;
        for (int i = 0; i < n && !dup; i++)
            for (int j = i + 1; j < n; j++) if (slots[i] == slots[j]) { dup = true; break; }
        if (dup) {
            static std::atomic<bool> said{false};
            if (!said.exchange(true)) fprintf(stderr, "[qflash] step_batch: a slot listed twice: it steps once\n");
            std::vector<int> u, at;
            for (int i = 0; i < n; i++) {
                cnt[i] = 0;
                if (std::find(u.begin(), u.end(), slots[i]) == u.end()) { u.push_back(slots[i]); at.push_back(i); }
            }
            std::vector<int> o(u.size() * 64), c(u.size());
            qe_step_batch(p, u.data(), (int)u.size(), o.data(), c.data());
            for (size_t k = 0; k < u.size(); k++) {
                cnt[at[k]] = c[k];
                std::copy(o.begin() + k * 64, o.begin() + k * 64 + std::min(64, std::max(0, c[k])), out + (size_t)at[k] * 64);
            }
            return;
        }
    }
    // drafts per sequence: as the single path, at most rmax rows in all ([scale-m64] brows_max) (FLASH_BATCH_K caps them). [qfn-ttft-seats32] more
    // than rmax / 2 sequences (TP): groups of <= rmax / 2 sequences, one batched launch each, so that every sequence keeps
    // a draft row (one launch of n > rmax / 2 sequences would have none)
    static const int kcap = env_int("FLASH_BATCH_K", 64);
    // [scale-wide] more than rmax / 2 sequences (only with FLASH_BATCH_ROWS=32 on Qwen4: 32 slots, 64 rows by default): one
    // launch of n <= rmax rows without drafts instead of groups of rmax / 2 sequences with one draft each. FLASH_BATCH_WIDE=0:
    // the groups as before
    static const bool wide = env_int("FLASH_BATCH_WIDE", kBatchWideDefault) != 0;
    const int rmax = e->ppb ? DECM : brows_max(n);  // [scale-m64] rows of one launch
    const bool wide1 = wide && e->k > 0 && !e->ppb && n > rmax / 2;
    const int ngrp = !wide1 && e->k > 0 && !e->ppb && n > rmax / 2 ? (n + rmax / 2 - 1) / (rmax / 2) : 1;
    const int gmax = (n + ngrp - 1) / ngrp;
#ifdef QE_Q35
    // [q35-bk1] Qwen4-35B on 1 card: one draft per sequence from 4 decoding sequences (n=4 k=1 +3.2 %, n=8 +1.6 %,
    // n=2 k=2 better; the step's expert bytes grow with the rows). FLASH_BATCH_K1_N=0: off
    static const int k1n = env_int("FLASH_BATCH_K1_N", 4);
#else
    static const int k1n = env_int("FLASH_BATCH_K1_N", 0);
#endif
    const int kc1 = k1n > 0 && n >= k1n ? 1 : kcap;
    const int kb = e->k > 0 ? std::max(0, std::min({e->k, rmax / gmax - 1, kc1})) : 0;
    std::vector<int> run, lims, idx;
    // [q4-grammar-batch] grammar-constrained slots step in the batched launch: their segment verifies the caller's planned
    // drafts (spec_io[16..]) with its mask rows (mask_buffer) applied per row in the batch head; the slot is never launched
    // ahead (bahead), so the caller's buffers are read by this step only. Alone as before: mode B, no drafts in this
    // batch (kb = 0), logprobs (per-slot logits copy), FLASH_CON_BATCH=0
    static const bool conb_on = env_int("FLASH_CON_BATCH", 1) != 0;
    auto conb = [&](const Slot& q) { return q.con && conb_on && !e->ppb && kb > 0 && !q.lp && q.fz.empty(); };
    auto conlim = [&](int s) {
        const Slot& q = e->sl[s];
        int l = std::max(0, std::min({e->sio(s)[16], kb, (int)Worker::MASK_ROWS - 1}));
        if (q.remain > 0) l = std::min(l, q.remain - 1);
        return l;
    };
    for (int i = 0; i < n; i++)  // grammar-constrained slots step alone (their masks / drafts are per step)
        if (e->sl.at(slots[i]).con && e->sl[slots[i]].pending >= 0 && !conb(e->sl[slots[i]])) {
            if (e->sl[slots[i]].paused) { cnt[i] = 0; continue; }  // waits like any paused slot (resume_paused below)
            if (e->cs != slots[i]) e->bind(slots[i]);
            Slot& qc = e->sl[slots[i]];
            if (e->ppb && !qc.ppb_out.empty()) {  // (steps filed at a settle before it was constrained: those first)
                cnt[i] = std::min<int>(64, qc.ppb_out.size());
                std::copy(qc.ppb_out.begin(), qc.ppb_out.begin() + cnt[i], out + i * 64);
                qc.ppb_out.erase(qc.ppb_out.begin(), qc.ppb_out.begin() + cnt[i]);
                continue;
            }
            cnt[i] = e->ppb ? ppb_con_step(e, slots[i], out + i * 64) : qe_spec_step(p, out + i * 64);
            if (cnt[i] == 0 && !e->sl[slots[i]].fault) {
                // no tokens: paused itself for room (room_or_pause picked it), or the room is held by prompts being
                // prefilled: it waits, no tokens (review server F2: an EOS here ended a forced close as "reasoning
                // only"). Only a sequence that does not fit even alone ends.
                const Slot& qc2 = e->sl[slots[i]];
                const int need = (int)qc2.hist.size() + e->k + 2;
                if (qc2.paused || (!e->pfs.empty() && need <= e->ctx && need <= e->np * e->period)) continue;
                out[i * 64] = EOS;
                cnt[i] = 1;
            }
        }
    e->resume_paused(slots, n);
    e->reclaim_idle();  // idle conversations out of VRAM for the expert cache (KV in VRAM, archive on)
    e->pre_archive();  // [dyn-slots-r1fix] (review M3) the next reuse's archive write in idle time
    for (int i = 0; i < n; i++) {
        Slot& q = e->sl.at(slots[i]);
        if (q.con && !conb(q)) continue;
        cnt[i] = 0;
        if (q.pending >= 0 && e->paused_forever(q)) {
            out[i * 64] = EOS;
            cnt[i] = 1;
            continue;
        }
        if (q.pending < 0 || q.paused) continue;
        const int hn = q.hist.size();
        // [q35-lookup] a long lookup segment's rows only where its region already holds them (nothing grows, moves or
        // is evicted for drafts; else k + 1 rows)
        int lim0;
        const int r0 = brows(e, q, kb, lim0, n);
        if (r0 > kb + 1 && !e->fits_now(slots[i], hn + r0 + 1)) q.blk = 0;
        const int need = hn + (q.blk || !q.fz.empty() ? r0 : kb + 1) + 1;
        if (need > e->ctx || !e->room_or_pause(slots[i], need, std::vector<int>(slots, slots + n))) {
            if (q.paused) continue;  // paused for a sequence worth more: no tokens until it resumes
            // the room is held by prompts being prefilled (never paused): wait for them (no tokens yet)
            if (!e->pfs.empty() && hn + kb + 2 <= e->ctx && hn + kb + 2 <= e->np * e->period) continue;  // fits the pool alone (ensure_region caps the reserve)
            out[i * 64] = EOS;  // no room even alone (longer than the pool / the context): the sequence ends
            cnt[i] = 1;
            continue;
        }
    }
    std::vector<int> rows;
    for (int i = 0; i < n; i++) {  // (a later slot may have paused an earlier one)
        Slot& q = e->sl.at(slots[i]);
        if ((q.con && !conb(q)) || q.pending < 0 || q.paused || cnt[i]) continue;
        run.push_back(slots[i]);
        int lim;
        rows.push_back(brows(e, q, kb, lim, n));
        lims.push_back(lim);
        idx.push_back(i);
    }
    if (run.empty()) return;
    // [q35-lookup] uneven rows only in one launch (several groups: every segment k + 1 rows, as before)
    if ((int)run.size() > std::max(1, rmax / (kb + 1)) || e->ppb)
        for (size_t j = 0; j < run.size(); j++) {
            rows[j] = kb + 1;
            const Slot& q = e->sl[run[j]];
            lims[j] = q.remain > 0 ? std::min(kb, q.remain - 1) : kb;
            fcap(e, q, lims[j]);
        }
    else brows_fit(rows, lims, kb, n);
    for (size_t j = 0; j < run.size(); j++)  // [q4-grammar-batch] a constrained segment: k + 1 rows, its planned drafts
        if (e->sl[run[j]].con) { rows[j] = kb + 1; lims[j] = conlim(run[j]); }
    if (kb > 0 && e->W[0]->batch_lookup())  // batched lookup: the histories of slots whose tokens changed outside batched steps ([k0-batch-bug] F3: not at k = 0)
        for (int s : run) {
            Slot& q = e->sl[s];
            const int want = (int)q.hist.size() + 1;
            if (q.bhist == want) continue;
            std::vector<int> h = q.hist;
            h.push_back(q.pending);
            e->job = [&](int r) { e->W[r]->set_bhist(s, h.data(), (int)h.size()); };
            e->run("qe_step_batch");
            q.bhist = want;
            q.blk = 0;
        }
    // [k0-batch-bug] no drafts (--mtp-k 0): the single path is host-driven (forward), so nothing kept the slots' stash rows
    // (token, position, commit rows, n-gram pair) current and the batched k = 0 step started from stale / zero rows
    // (eb357d34b worked around it with one plain step per slot). Every k = 0 batched step now starts from the host's view.
    // FLASH_K0_SINGLE=1: the old per-slot path (temporary, for the A/B)
    static const bool k0_single = env_int("FLASH_K0_SINGLE", 0) != 0;
    if (!e->ppb && kb == 0 && k0_single) {
        // no drafts (--mtp-k 0): one plain step per slot on the single-sequence path. The batched step with k = 0 lost
        // replies next to another sequence (master: a 300-token greedy reply alone vs 131 tokens next to another)
        for (size_t j = 0; j < run.size(); j++) {
            if (e->cs != run[j]) e->bind(run[j]);
            if (!e->sl[run[j]].fz.empty()) { cnt[idx[j]] = qe_spec_step(p, out + idx[j] * 64); continue; }  // (review L1: forced tokens)
            const int c = spec_step_impl(p, out + idx[j] * 64);
            if (e->take_nf()) { e->fault(run[j], "decode step", (int)e->sl[run[j]].hist.size()); cnt[idx[j]] = 0; continue; }
            cnt[idx[j]] = c;
        }
        return;
    }
    if (!e->ppb && kb == 0 && e->k == 0) {  // (FLASH_BATCH_K=0 with MTP on: the spec single path keeps the rows current)
        // [q4int2-review M7] one upload + one scatter kernel per card for all slots (no sync per slot)
        std::vector<int> rr;
        for (int s : run) {
            const Slot& q = e->sl[s];
            const int hn = (int)q.hist.size();
            rr.insert(rr.end(), {s, q.pending, hn, hn >= 1 ? q.hist[hn - 1] : EOS, hn >= 2 ? q.hist[hn - 2] : EOS});
        }
        e->job = [&](int r) { e->W[r]->slots_spec_reset_k0(rr.data(), (int)run.size()); };
        e->run("qe_step_batch");
    }
    if (e->ppb) {
        // tokens a settle filed for a slot (steps the persistent pipeline made before something else used the stages)
        // go out first, whatever path steps the others now (with a prompt in flight the rounds path does not see them)
        std::vector<int> run2, lims2, idx2;
        for (size_t j = 0; j < run.size(); j++) {
            Slot& q = e->sl[run[j]];
            if (q.ppb_out.empty()) { run2.push_back(run[j]); lims2.push_back(lims[j]); idx2.push_back(idx[j]); continue; }
            const int i = idx[j];
            cnt[i] = std::min<int>(64, q.ppb_out.size());
            std::copy(q.ppb_out.begin(), q.ppb_out.begin() + cnt[i], out + i * 64);
            q.ppb_out.erase(q.ppb_out.begin(), q.ppb_out.begin() + cnt[i]);
        }
        if (!run2.empty()) ppb_step(e, run2, lims2, idx2, kb, slots, n, out, cnt);
        return;
    }
    e->keep_wide();  // [park-lossless] (the launch takes the workspace from an idle bound slot)
    std::vector<int> bases(e->sl.size());
    for (size_t s = 0; s < e->sl.size(); s++) bases[s] = e->sl[s].base;
    prof_steps_tick();
    // one launch of at most MAXM / (kb + 1) sequences ([qfn-ttft-seats32]: more run as groups of near-equal size, in order)
    const int per = std::max(1, rmax / (kb + 1));
    const int nall = run.size(), ng2 = (nall + per - 1) / per;
    bool cut = false;  // [q4-tc-batch] a slot's tokens ended at its cut token: nothing launched ahead
    for (int g = 0, j0 = 0; g < ng2; g++) {
        const int nr = (nall - j0 + (ng2 - g) - 1) / (ng2 - g);
        const int* grun = run.data() + j0;
        const int* glim = lims.data() + j0;
        std::vector<int> o((size_t)nr * 64), c(nr);
        std::vector<int> fo;
        const bool forced = bfo(e, grun, nr, rows.data() + j0, glim, fo);
        std::vector<Worker::BCon> bc;  // [q4-grammar-batch] its constrained segments
        for (int j = 0, r0 = 0; j < nr; r0 += rows[j0 + j], j++)
            if (e->sl[grun[j]].con) bc.push_back({grun[j], r0, glim[j] + 1, glim[j], e->mh(grun[j]), e->sio(grun[j]) + 17});
        bool bw = false;  // [q4-stop-ahead] a slot with stop strings: its next drafts to the host with the step
        for (int j = 0; j < nr && stop_ahead(); j++) bw |= e->sl[grun[j]].want_drafts;
        e->job = [&](int r) {
            std::vector<int> oo((size_t)nr * 64), cc(nr);
            if (!bc.empty()) e->W[r]->set_bcon(bc.data(), (int)bc.size());
            if (bw) e->W[r]->set_bwatch(true);
            e->W[r]->batch_launch(grun, bases.data(), glim, nr, kb, rows.data() + j0, forced ? fo.data() : nullptr);
            e->W[r]->batch_finish(oo.data(), cc.data());
            if (r == 0) { o = oo; c = cc; }
        };
        e->run("qe_step_batch");
        cut |= bapply(e, grun, glim, idx.data() + j0, nr, o, c, out, cnt);
        j0 += nr;
    }
    if (ng2 == 1 && nall == n && !cut) bahead(e, slots, n, kb, out, cnt);  // (every listed slot stepped in this one launch)
}

// draft statistics of a slot since it was created: {steps, MTP drafted, MTP accepted, lookup drafted, lookup accepted}
// (the server takes the difference over a request)
void qe_draft_stats(void* p, int slot, long long* out) {
    FE* e = (FE*)p;
    const Slot& q = e->batch_api ? e->sl.at(slot) : e->S();
    for (int i = 0; i < 5; i++) out[i] = q.ds[i];
}

// expert cache counters since the last start (all cards): {decode steps, cold reads, of them misses (host), copies,
// resident groups, cold groups, live slots, slots, prefill cold reads, prefill misses, p90 misses/step}
void qe_expert_cache_stats(void* p, long long* out) {
    FE* e = (FE*)p;
    e->drain();
    long long v[11] = {};
    std::vector<int> per;
    for (int r = 0; r < e->ng; r++) {
        const Worker::EcStats& s = e->W[r]->ec_stats();
        v[0] = std::max(v[0], s.dec_steps); v[1] += s.dec_touch; v[2] += s.dec_miss; v[3] += s.copies; v[4] += s.resident;
        v[5] += s.ncold; v[6] += s.live_slots; v[7] += s.slots; v[8] += s.pf_touch; v[9] += s.pf_miss;
        if (per.size() < s.step_miss.size()) per.resize(s.step_miss.size(), 0);
        for (size_t i = 0; i < s.step_miss.size(); i++) per[i] += s.step_miss[i];
    }
    std::sort(per.begin(), per.end());
    v[10] = per.empty() ? 0 : per[per.size() * 9 / 10];
    memcpy(out, v, sizeof v);
}

int qe_last_reused(void* p) { return ((FE*)p)->last_reused; }
int qe_last_slot(void* p) { FE* e = (FE*)p; return e->batch_api ? e->last_pf_slot : 0; }
// [logit-bias] slot's bias table on every card with the head (null: none); false: a card had no memory for it (then none
// has it). The caller drained: no step of the slot in flight
static bool bias_set(FE* e, int slot, const std::shared_ptr<const Worker::BiasMap>& m) {
    std::atomic<bool> ok{true};  // (pipeline stages: one thread each)
    e->each([&](Worker* w) { if (!w->set_bias(slot, m)) ok = false; }, "logit_bias");
    if (!ok) e->each([&](Worker* w) { w->set_bias(slot, nullptr); }, "logit_bias");
    e->sl[slot].bias = ok ? m : nullptr;
    return ok;
}
void qe_release(void* p, int slot) {
    FE* e = (FE*)p;
    e->drain();
    // FLASH_EC_VERIFY=2 (debug): every live expert-cache slot (the lent slot-state blocks too) against its host group at
    // every reply end
    static const int ecv2 = env_int("FLASH_EC_VERIFY", 0);
    if (ecv2 >= 2 && !e->ppb) e->each([&](Worker* w) { w->ec_verify("reply end"); }, "ec_verify");
    Slot& q = e->sl.at(e->batch_api ? slot : e->cs);
    const int sid = e->batch_api ? slot : e->cs;
    if (e->pph && e->pph->st && e->pph->slot == sid) e->pp_drop();  // its pipelined prefill (waits for the driver)
    // [srv-disconnect] review M2: mode B, a prompt still in the stage queues (its client left): cut consistently (the
    // micro-batches stage 0 took run through every stage, the rest are skipped by all), then its rows done become the
    // slot's history: the slot's live end is the restored part + those rows (as TP's per-chunk history), so a retry of
    // the prompt resumes there. (Cancelling per stage left the stages at different rows: no valid live end)
    int ppb_row = -1, ppb_i0 = -1;
    if (e->ppb)
        for (auto& x : e->pfs)
            if (x.slot == sid && (x.job || x.pp_no_room)) {
                if (!x.job) {  // its job is gone, its rows are missing and are no history: the slot has no live end (the
                    // same end qe_start_finish_slot fails the request with)
                    ppb_row = -2;
                    break;
                }
                ppb_i0 = x.i;
                int row = x.n;  // (a job done in the stage threads, not filed yet: all its rows ran; review2 H1)
                if (!x.job->done.load()) {
                    row = e->ppb->srv_cancel(x.job.get());
                    e->ppb_quiesce(sid, false);  // (waits for the taken micro-batches)
                }
                if ((row >= x.n && x.job->nf.load()) || x.job->no_room.load()) {  // its last row had non-finite values (review2
                                                                                  // L1), or rows are missing: no live end
                    ppb_row = -2;
                } else if (row >= x.n) {
                    ppb_finish(e, x);  // the whole prompt: rows into hist, its checkpoints registered
                    ppb_row = x.n;
                } else if ((int)q.hist.size() == x.i && row <= (int)x.ids.size()) {
                    for (int t = x.i; t < row; t++) q.hist.push_back(x.ids[t]);
                    ppb_row = row;
                } else {
                    ppb_row = -2;  // (never expected: its history is not at the job's start)
                }
                break;
            }
    e->ppb_quiesce(sid, true);  // mode B: its prompt's micro-batches still queued are skipped, the running ones finish
    e->pfs.remove_if([&](const FE::Pf& x) { return x.slot == sid; });  // a prompt abandoned in flight
    if (ppb_row == -2 && !q.fault) {  // no consistent live end: the slot goes without an archive write (the archive keeps its earlier state)
        q.active = false;
        if (q.con) {
            q.con = false;
            e->job = [&](int r) { e->W[r]->set_constrained(sid, false); };
            e->run("qe_release");
        }
        if (q.ban) {
            q.ban = false;
            e->each([&](Worker* w) { w->set_ban(sid, nullptr, 0); }, "qe_release");
        }
        if (q.bias) bias_set(e, sid, nullptr);
        e->evict_slot(sid, false, "its prompt was cancelled in the pipeline");
        e->update_top();
        e->rebind();
        return;
    }
    if (ppb_row >= 0 && e->log)
        fprintf(stderr, "[qflash] PP: slot %d prompt cancelled in the pipeline at row %d (from %d)\n", sid, ppb_row, ppb_i0);
    if (q.fault && q.fault_keep) {  // [pause-room] a prefill batch had no room: the request fails, but its rows are missing and not wrong, so its conversation stays in the archive with its earlier state and the slot goes without a write (as for a prompt cut in the pipeline): the client's retry resumes from it
        q.active = false;
        if (q.con) {
            q.con = false;
            e->job = [&](int r) { e->W[r]->set_constrained(sid, false); };
            e->run("qe_release");
        }
        if (q.ban) {
            q.ban = false;
            e->each([&](Worker* w) { w->set_ban(sid, nullptr, 0); }, "qe_release");
        }
        if (q.bias) bias_set(e, sid, nullptr);
        e->evict_slot(sid, false, "no room in the KV pool for a prefill batch (the archive keeps its rows)");
        e->update_top();
        e->rebind();
        return;
    }
    if (q.fault) {  // failed by the NaN guard: its conversation is gone, the slot and its region are freed
        q.active = false;
        if (q.con) {
            e->job = [&](int r) { e->W[r]->set_constrained(sid, false); };
            e->run("qe_release");
        }
        if (q.conv) e->forget(q.conv);  // never a source again (the next turn recomputes it)
        {
            auto st = std::move(q.f_st);
            auto segs = std::move(q.f_segs);
            e->drop_source(st, segs);  // [q4-archive-nan] nor what it resumed from
        }
        e->evict_slot(sid, true, "fault (NaN guard)");
        e->update_top();
        e->rebind();
        return;
    }
    if (q.conv) {  // last use: the one order is least recently used, not least recently started
        q.used = q.conv->used = ++e->tick;
        q.conv->t_used = FE::now_ms() / 1e3;
    }
    if (q.paused) {  // released while paused (finished / cancelled): its rows are archived already, its end state now;
        // the conversation stays archive-only (a next turn resumes it from there)
        q.paused = false;
        q.active = false;
        e->evict_slot(sid, true, "released while paused");
        e->update_top();
        e->rebind();
        return;
    }
    q.active = false;
    q.idle_ms = FE::now_ms();
    if (e->W[0]->kv_stream()) e->update_top();  // KV in RAM: its block-cache entries back to the expert cache
    q.remain = -1;
    q.want_drafts = false;
    q.ppb_out.clear();
    q.fz.clear(), q.fi = 0;  // [forced-batch]
    q.cut = -1, q.lp = false;  // [q4-tc-batch]
    q.lpb = q.lp_bstep = false, q.dr_h = -1;  // [q4-logprobs-batch] [q4-stop-ahead]
    if (q.con) {
        q.con = false;
        const int s = e->batch_api ? slot : e->cs;
        e->job = [&](int r) { e->W[r]->set_constrained(s, false); };
        e->run("qe_release");
    }
    if (q.ban) {
        q.ban = false;
        const int s = e->batch_api ? slot : e->cs;
        e->each([&](Worker* w) { w->set_ban(s, nullptr, 0); }, "qe_release");
    }
    if (q.bias) bias_set(e, sid, nullptr);  // [logit-bias]
}
