// Flash-Next / Qwen4 C API: start and chunked prefill. Lines 6227-7400 of flash_capi.cpp before the R5 split.
// Holds: steering / sampling setters (by order), acquire_slot, start_begin, qe_prefill_more / _multi, start_finish.
// Piece of capi.cpp, included inside extern "C" after capi_load.inc.

// activation steering of the next start (QE_STEER / QE_STEER_DIR): vector, scale, mode and layers. Sticky until the
// next call; the server calls it before every start. A conversation keeps the key it started with (prefix reuse,
// checkpoints and the archive never mix KV of different (vector, mode, layers, scale): a changed request starts a
// fresh KV). vec: index in qe_steer_info's list, -1 off, -2 the server default (its defaults, scale 1); scale
// multiplies the mode's sidecar scale; mode -1 / 0 add / 1 project and lo, hi (-1, -1: the mode's default range;
// else inside the vector's file layers). Returns 0, or -1 for a bad value (nothing changed).
int qe_set_steering_ex(void* p, int vec, float scale, int mode, int lo, int hi) {
    FE* e = (FE*)p;
    if (vec == -2) { vec = e->steer_def; scale = 1.f; mode = -1; lo = hi = -1; }
    if (vec < -1 || vec >= (int)e->steer.size() || !std::isfinite(scale)) return -1;
    if (vec < 0) {
        e->steer_vec = -1; e->steer_mode = 0; e->steer_lo = 0; e->steer_hi = -1; e->steer_scale = 1.f;
        return 0;
    }
    if (!steer_resolve(e->steer[vec], mode, lo, hi).empty()) return -1;
    e->steer_vec = vec;
    e->steer_mode = mode;
    e->steer_lo = lo;
    e->steer_hi = hi;
    e->steer_scale = scale;
    return 0;
}
int qe_set_steering(void* p, int vec, float scale) { return qe_set_steering_ex(p, vec, scale, -1, -1, -1); }
const char* qe_steer_info(void* p) { return ((FE*)p)->steer_json.c_str(); }

void qe_set_sampling(void* p, float temperature, float top_p, int top_k, float min_p, unsigned long long seed) {
    FE* e = (FE*)p;
    e->drain();
    // the bound slot's parameters (the server calls this right after start_begin, which binds the request's slot);
    // every slot keeps its own (per-slot sampling in batched steps, reloaded when a slot is bound)
    e->each([&](Worker* w) { w->set_sampling(temperature, top_p, top_k, min_p, seed); }, "qe_set_sampling");
    if (e->cs >= 0) e->S().pen = false;
}

// presence / frequency penalty of the bound slot (call after qe_set_sampling, which turns it off): the counts
// restart with the distinct seed tokens (the server's loop guard: the repeated reply), then follow the reply
void qe_set_penalty(void* p, float presence, float frequency, const int* seed, int n) {
    FE* e = (FE*)p;
    e->drain();
    e->each([&](Worker* w) { w->set_penalty(presence, frequency, seed, n); }, "qe_set_penalty");
    if (e->cs >= 0) e->S().pen = presence != 0.f || frequency != 0.f;
}

// lookup drafts off / on for the slot's reply (reset by the next start of the slot)
void qe_set_no_lookup(void* p, int slot, int off) {
    FE* e = (FE*)p;
    e->drain();
    if (slot < 0 || slot >= (int)e->sl.size()) return;
    e->sl[slot].nolk = off != 0;
    e->each([&](Worker* w) { w->set_no_lookup(slot, off != 0); }, "qe_set_no_lookup");
}

// qe_start_begin refusals (the server requeues NO_ROOM / BUSY while sequences run, fails the others at once)
enum { QE_START_NO_ROOM = -1, QE_START_BAD_INPUT = -2, QE_START_TOO_LONG = -3, QE_START_BUSY = -4, QE_START_DISK = -5 };
// the first id that would read past the embedding table (outside [0, VOCAB); image rows >= kImgToken allowed when
// img), else -1
static int check_ids(const int* ids, int n, bool img = true) {
    for (int i = 0; i < n; i++)
        if (ids[i] < 0 || (ids[i] >= VOCAB && (!img || ids[i] < kImgToken))) return i;
    return -1;
}
// a slot for a new sequence of n tokens (free, or the least valuable idle one evicted to the archive), with its region
static int acquire_slot(FE* e, int n, const std::vector<int>& protect) {
    // the region can fit at all (next to the active and protected slots, which are never evicted)? Else refuse before
    // evicting anything: a refused start that waits for a running sequence must not push the idle ones out on every try
    e->refresh_np();
    if (n > e->np * e->period) return -1;
    {
        long long fixed = 0;
        for (int i = 0; i < (int)e->sl.size(); i++)
            if (e->sl[i].cap && (e->sl[i].active || std::find(protect.begin(), protect.end(), i) != protect.end()))
                fixed += e->sl[i].cap;
        if (fixed + std::min(e->np, e->periods_for(n + e->reserve)) > e->np) return -1;
    }
    int y = -1;
    static const bool dyn = env_int("FLASH_DYN_SLOTS", 1) != 0;
    // [dyn-slots-r1fix] (review L2) counters and the grow line only for a conversation pick while serving (not the start-up
    // calibration, not a steering capture's scratch run), and only once ensure_region succeeded; queued requests are counted
    // once per request by qe_start_begin
    const bool count = e->dyn_serving && !e->pick_scratch;
    long long* ctr = nullptr;
    char gline[320] = "";
    if (!dyn) {  // 2.0: the lowest slot without a conversation (lent or not), else the LRU idle one
        y = e->free_slot();
        if (y < 0) {
            y = e->idle_victim(-1, protect, true);
            if (y < 0) return -1;
            e->evict_slot(y, true, "a new conversation needed the slot");
            ctr = &e->n_dreuse;
        } else {
            ctr = e->slot_claimed(y) ? &e->n_dfree : &e->n_dgrow;
        }
    } else {
        // [dyn-slots-r1] grow / reuse / queue (kv_slots.h): a claimed free slot, else grow while the cache is not short or
        // no idle conversation is cold, else reuse the LRU cold idle one (no claim: the cache keeps its blocks)
        // FLASH_DYN_WARM_S: how long a returning or long idle conversation is warm (default: the state-block reclaim's wait,
        // FLASH_EC_RECLAIM_SS_S 10 s, so a grow for it lasts no longer than that); FLASH_DYN_WARM_TOKENS: long from (4096)
        static const double t_warm = env_double("FLASH_DYN_WARM_S", env_double("FLASH_EC_RECLAIM_SS_S", 10.0));
        static const long long warm_tok = env_int("FLASH_DYN_WARM_TOKENS", 4096);
        const int M = (int)e->sl.size();
        const double now_s = FE::now_ms() / 1e3;
        const std::vector<slotp::SlotView> sv = e->slot_views(protect, now_s);
        const slotp::Scan c = slotp::scan(sv, t_warm, warm_tok);
        slotp::In in;
        in.claimed = e->claimed_n();
        in.max = M;
        in.claimed_free = c.cfree >= 0;
        in.lent_free = c.lfree >= 0;
        in.idle_any = c.v_any >= 0;
        in.idle_cold = c.v_cold >= 0;
        in.grow_free = c.lfree >= 0 && in.claimed < M && e->grow_free();
        // [dyn-slots-r1fix] (review H1 / L4 / L2) below the max a cold idle conversation leaves only whole: archive on, KV in
        // VRAM, not for a scratch run, and its archive write evicts nothing (below)
        // [dyn-slots-r2] KV in RAM reuses too (measured: #86 burst 5.4 ms writes, live cache slots 10,650 -> 15,040); FLASH_DYN_KVRAM=0:
        // 2.0's keep-below-the-max there
        static const bool kvram = env_int("FLASH_DYN_KVRAM", 1) != 0;
        in.no_reuse = slotp::no_reuse_for(e->budget != 0, e->W[0]->kv_stream(), kvram, e->pick_scratch);
        slotp::Out o = slotp::decide(in);
        double ms_write = -1;  // the reuse's archive write on this request's path (-1: none, the copy was made in idle time)
        if (o.pick == slotp::Pick::REUSE && o.reuse_cold_only) {
            Slot& q = e->sl[c.v_cold];
            auto whole = [&] { return q.synced && q.conv && q.conv->end && q.conv->toks.size() == q.hist.size(); };
            // ... and the copy must not be the archive's next victim: below the max 2.0 kept the conversation in VRAM, so the
            // archive keeps room for one more copy of its size after it (a tiny archive: the next conversation's own
            // checkpoints pushed every copy out, 14 of 14 lost at FLASH_KV_ARCHIVE_GB=0.25)
            // [dyn-slots-r2fix] (review M2 / M3 / M1) all of it checked BEFORE the write: the write it still needs (estimated as
            // sync writes it), room for one more copy of its size or for the incoming prompt's own checkpoints (and rows with KV
            // in VRAM), whichever is larger, and a write above FLASH_DYN_WRITE_MB per card is not taken on this request's path:
            // the new conversation grows, the idle one leaves later through pre_archive's chunks / the reclaim
            size_t need = 0, need_card = 0;
            if (e->arch_skip(q)) {
                // short idle conversation below FLASH_ARCHIVE_MIN_TOKENS: reuse its slot directly without an archive write
            } else {
                if (!whole()) e->write_need(c.v_cold, need, need_card);
                const bool fits = slotp::copy_fits(e->aused(), q.conv ? FE::copy_have(*q.conv) : 0, need, e->incoming_bytes(n), e->eff_budget());
                const slotp::Why pre = slotp::reuse_precheck(fits, whole() ? 0 : (long long)need_card, e->write_cap());
                if (pre != slotp::Why::NONE) {
                    in.no_reuse = pre;
                    o = slotp::decide(in);
                } else if (!whole()) {
                    const double t0 = FE::now_ms();
                    if (c.v_cold == e->cs) e->drain();
                    e->sync(c.v_cold, 1 << 30, true, FE::ROOM_NONE);  // (rows written before a refused state stay archived)
                    ms_write = FE::now_ms() - t0;
                    if (!whole()) {
                        in.no_reuse = slotp::Why::WRITE_REFUSED;
                        o = slotp::decide(in);
                    }
                }
            }
            if (ms_write >= 0 && count) {  // (review L3) the on-path write time
                const long long us = (long long)(ms_write * 1e3);
                e->n_dwrite_us += us;
                e->n_dwrite_max_us = std::max(e->n_dwrite_max_us, us);
            }
        }
        switch (o.pick) {
            case slotp::Pick::TAKE_FREE: y = c.cfree; ctr = &e->n_dfree; break;
            case slotp::Pick::GROW: {
                y = c.lfree;
                ctr = &e->n_dgrow;
                char wb[96] = "";
                const int v = o.why == slotp::Why::WARM ? c.v_any : o.why == slotp::Why::WRITE_REFUSED || o.why == slotp::Why::ARCHIVE_OFF || o.why == slotp::Why::ARCHIVE_TIGHT ||
                              o.why == slotp::Why::KV_RAM || o.why == slotp::Why::WRITE_ON_PATH ? c.v_cold : -1;
                if (v >= 0) {
                    const Slot& q = e->sl[v];
                    snprintf(wb, sizeof wb, ": conversation %d idle %.1f s, %d turns, %zu tokens", q.conv->id, sv[v].idle_s, q.conv->turns,
                             q.hist.size());
                }
                if (count)
                    snprintf(gline, sizeof gline, "[qflash] slots: grow to %d of %d (slot %d, %d cache groups in its block; %s%s)\n", in.claimed + 1, M, y,
                             c.lres, slotp::why_text(o.why), wb);
                break;
            }
            case slotp::Pick::REUSE: {
                y = o.reuse_cold_only ? c.v_cold : c.v_any;
                char why[160] = "a new conversation needed the slot";
                if (o.reuse_cold_only) {
                    if (ms_write >= 0) snprintf(why, sizeof why, "dynamic slots: a new conversation reuses the slot, the expert cache is short; archive write %.1f ms on its path", ms_write);
                    else snprintf(why, sizeof why, "dynamic slots: a new conversation reuses the slot, the expert cache is short; archived in idle time");
                }
                e->evict_slot(y, true, why);
                ctr = &e->n_dreuse;
                break;
            }
            case slotp::Pick::QUEUE: return -1;
        }
    }
    // [dyn-slots-r3] a lazy block is backed now on every card or on none; none: the least recently used idle conversation's
    // slot (backed: it held one) is taken as at the max, else the request queues (refused like a full engine). Never an abort
    // [dyn-slots-r3fix] (review L5) the R2 safeguards hold here too: a whole (archived) idle conversation first, then one whose reuse
    // passes reuse_precheck (copy_fits + the request-path write cap), least recently used first; with the archive off the LRU one
    // as at the max; else the request queues (slotp::lazy_fallback_pick)
    if (!e->back_slot(y)) {
        std::vector<int> cand;  // (idle_victim also returns slots without a conversation: here only idle conversations' backed slots)
        for (int i = 0; i < (int)e->sl.size(); i++) {
            const Slot& q = e->sl[i];
            if (i == y || !q.conv || q.active || q.paused || std::find(protect.begin(), protect.end(), i) != protect.end()) continue;
            bool backed = true;
            for (Worker* w : e->W) backed = backed && w->ss_backed(i);
            if (backed) cand.push_back(i);
        }
        std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return kve::goes_first(FE::rank_of(*e->sl[a].conv), FE::rank_of(*e->sl[b].conv)); });
        std::vector<slotp::FbCand> fc;
        for (int i : cand) {
            const Slot& q = e->sl[i];
            slotp::FbCand f;
            f.slot = i;
            f.whole = e->budget != 0 && q.synced && q.conv->end && q.conv->toks.size() == q.hist.size();
            if (e->budget != 0 && !f.whole) {
                size_t need = 0, need_card = 0;
                e->write_need(i, need, need_card);
                const bool fits = slotp::copy_fits(e->aused(), FE::copy_have(*q.conv), need, e->incoming_bytes(n), e->eff_budget());
                f.precheck = slotp::reuse_precheck(fits, (long long)need_card, e->write_cap()) == slotp::Why::NONE;
            }
            fc.push_back(f);
        }
        const int v = slotp::lazy_fallback_pick(fc, e->budget != 0);
        if (v < 0) return -1;
        if (v == e->cs) e->drain();
        e->evict_slot(v, true, "a lazy slot could not be backed (no VRAM): a new conversation needed the slot");
        y = v;
        ctr = &e->n_dreuse;
        gline[0] = 0;
    }
    const bool grow = !e->slot_claimed(y);
    std::vector<int> pr = protect;
    pr.push_back(y);
    if (!e->ensure_region(y, n, pr)) return -1;
    if (count) {
        if (ctr) (*ctr)++;
        if (gline[0]) fputs(gline, stderr);
        e->a_peak = std::max(e->a_peak, e->claimed_n() + (grow ? 1 : 0));
    }
    return y;
}

// Prompt start, phase 1: pick the cached start (the live end of a resident sequence, a checkpoint of any
// conversation, an archived end state), get a slot + KV region for it, copy / restore what is not in place, plan
// the prefill of the rest. Returns the slot (0 with one exposed slot) or a refusal code (QE_START_*: no room, bad
// input, too long, prompts in flight; the server requeues only no room / in flight). The refusals before drain() leave
// the engine exactly as it was.
static int start_begin(void* p, const int* ids, int n, int k, unsigned long long affinity, int hint, const void* img,
                       int img_rows, const int* rope3, int delta);
// [dyn-slots-r1fix] (review L2) a request refused NO_ROOM is queued by the server and retried until room appears: the
// queued counter counts it once (keyed by its tokens' hash, its length and its affinity), whatever refused it
int qe_start_begin(void* p, const int* ids, int n, int k, unsigned long long affinity, int hint, const void* img,
                   int img_rows, const int* rope3, int delta) {
    FE* e = (FE*)p;
    const int y = start_begin(p, ids, n, k, affinity, hint, img, img_rows, rope3, delta);
    // [dyn-slots-r2fix] (review L3) distinct prompts (same tokens, length and affinity count once: two clients sending one
    // prompt at once are one entry); a parked reply's resume (qe_unpark) is not a queued request
    if (!e->dyn_serving || e->resume_mode || (y != QE_START_NO_ROOM && y < 0)) return y;
    uint64_t key = 1469598103934665603ull ^ (uint64_t)n * 0x9E3779B97F4A7C15ull ^ affinity;
    for (int i = 0; i < n && i < 4096; i++) key = (key ^ (uint32_t)ids[i]) * 1099511628211ull;
    if (y >= 0) {
        e->q_keys.erase(key);
    } else if (e->q_keys.insert(key).second) {
        e->n_dqueue++;
        if (e->q_keys.size() > 4096) e->q_keys.clear();  // (keys of requests that were cancelled while queued)
    }
    return y;
}
static int start_begin(void* p, const int* ids, int n, int k, unsigned long long affinity, int hint, const void* img,
                       int img_rows, const int* rope3, int delta) {
    FE* e = (FE*)p;
    if ((int)e->pfs.size() >= e->max_pf) return QE_START_BUSY;  // prompts in flight
    if (n <= 0) return QE_START_BAD_INPUT;
    if (n + 2 > qe_max_context(p)) return QE_START_TOO_LONG;
    if (int b = check_ids(ids, n); b >= 0) {  // would read past the embedding table
        fprintf(stderr, "[qflash] start: prompt token %d is %d, outside the vocabulary [0, %d)\n", b, ids[b], VOCAB);
        return QE_START_BAD_INPUT;
    }
    int img_cnt = 0;
    for (int i = 0; i < n; i++) img_cnt += ids[i] >= kImgToken;
    if (img_cnt && e->ppb && e->ppb->nstage() != e->ng) {
        fprintf(stderr, "[qflash] start: image prompts are not supported with FLASH_PAR=pptp; run with FLASH_PAR=tp or pp\n");
        return QE_START_BAD_INPUT;
    }
    if (img_cnt != img_rows || (img_cnt && (!img || !rope3))) {
        fprintf(stderr, "[qflash] start: %d image rows in the prompt, %d embeddings%s\n", img_cnt, img_rows,
                img_cnt && !rope3 ? ", no positions" : "");
        return QE_START_BAD_INPUT;
    }
    const double ts0 = FE::now_ms();  // phases of a slow start (log line below)
    if (e->dk && e->dk_prepare(ids, n)) return QE_START_DISK;  // (a conversation being read back: nothing changed here)
    e->drain();
    const double ts_drain = FE::now_ms();
    e->no_ahead = false;
    const long long sk = e->steer_key();  // qe_set_steering before the start (the server sets it for every request)
    // the request asks for k, FLASH_MTP_K caps it, a verify step holds <= MAXP rows (re-review R3)
    const int mtp_cap = std::min(e->kmax, MAXP - 1);
    e->k = flash::mtp_k_eff(k, mtp_cap);
    if (k > 0 && e->k < k && !e->mtp_k_logged) {  // say it once when the env is quietly costing drafts
        e->mtp_k_logged = true;
        fprintf(stderr, "[qflash] MTP drafts: k=%d requested, k=%d used (the cap: FLASH_MTP_K=%d, at most %d)\n", k, e->k, e->kmax, MAXP - 1);
    }
    if (e->k > 0) for (int r = 0; r < e->ng; r++) e->W[r]->dfl_set_mtp_k(e->k);  // [q35-dflash-build] (host-side value)
    FE::Pf pf;
    pf.t_begin = FE::now_ms();
    FE::Src s = e->best(ids, n, false);
    if (!e->budget && s.c && !s.live) s = FE::Src{};  // archive off: only a live sequence is reused
    const double ts_best = FE::now_ms();
    const char* src = "new";  // where the start resumed (slow-start log)
    bool l_ck = false;         // the resume point L is a checkpoint the conversation keeps ([qfn-ck-near])
    double ms_save = 0, ms_pin = 0;
    e->hold = s.c;
    int L = 0, y = -1;
    e->last_copied = 0;
    e->last_from_archive = false;
    auto new_conv = [&](const FE::Src* from) -> Conv* {
        Conv d;
        d.id = e->next_id++;
        d.steer = sk;
        if (from) {
            kve::fork_from(d, *from->c, ids, from->L);
            // [dyn-slots-r1fix] (review M2) the turn count follows the lineage (a client that edits history forks every turn);
            // [dyn-slots-r2fix] (review M4) only its own lineage: a fork past the system end (hint) that keeps at least half of
            // the source's conversation part. A one-shot sharing another conversation's system prompt starts at 0 (else a burst
            // of them all looked warm and grew); the affinity cannot tell them apart (it is the system prompt's hash)
            const Conv& fc = *from->c;
            const long long src_tok = fc.slot >= 0 ? (long long)e->sl[fc.slot].hist.size() : (long long)fc.toks.size();
            d.turns = slotp::inherit_turns(from->L, hint, src_tok, fc.turns);
        }
        e->convs.push_back(std::move(d));
        return &e->convs.back();
    };
    Conv* target = nullptr;
    if (s.c && s.live) {  // the live end of a resident sequence: in place
        y = s.c->slot;
        L = s.L;
        target = s.c;
        src = "live end";
        {
            const double tp = FE::now_ms();
            if (!e->ensure_region(y, n, {y})) return e->hold = nullptr, -1;
            pf.ms_pool = FE::now_ms() - tp;
        }
        // [park-lossless] another slot or a batched step took the workspace since: the fp32 end state keep_wide saved goes back
        // (an fp16 one is the storage's own bytes: nothing to load)
        const bool away = (!e->W[0]->state_wide(y) || e->W[0]->ws_from16()) && e->end_is_now(y);
        e->bind(y);
        if (away && s.c->end->n[0] - s.c->end->tail == e->state_bytes(0, true, 1, s.c->end->prev_m) && e->state_bytes(0, true, 0, 0) != e->state_bytes(0, true, 1, 0)) e->load_state(*s.c->end, y, false);
        // the live end before the turn extends it stays a checkpoint (a later fork of the same history, e.g. Claude
        // Code's progress summary, or the conversation's own next turn after such a fork, resumes from it): the end
        // state archived in idle time when there is one, else saved now (~70 MB per card); not for a parked reply's resume
        if (e->budget && !e->resume_mode) {
            Slot& q0 = e->sl[y];
            std::shared_ptr<State> st;
            const double tv = FE::now_ms();
            if ((q0.synced && s.c->end && s.c->end->pos == (int)q0.hist.size()) || e->end_is_now(y)) st = s.c->end;
            else st = e->save_state(y, true, 4);
            ms_save = FE::now_ms() - tv;
            if (st) {
                st->kind = 4;
                e->add_ck(s.c, st);
                l_ck = true;
            }
        }
    } else if (s.c && s.c->slot >= 0) {  // a checkpoint of a resident sequence: its KV rows copied D2D into a new slot
        const int x = s.c->slot;
        const double t0 = FE::now_ms();
        y = acquire_slot(e, n, {x});
        pf.ms_pool = FE::now_ms() - t0;  // (may evict + archive another slot)
        L = s.L;
        src = y < 0 ? "same slot" : "other slot";
        l_ck = true;  // (s.st: a checkpoint of s.c, forked into the new conversation)
        bool skip_old = false;
        if (y < 0) {  // no other slot (e.g. FLASH_MAX_SEQS=1): in place, the slot's conversation stays archived only
            if (e->sl[x].active) return e->hold = nullptr, -1;
            skip_old = e->arch_skip(e->sl[x]);
            if (e->budget && !e->sl[x].synced && !skip_old) e->sync(x);
            y = x;
            if (!e->ensure_region(y, n, {y})) return e->hold = nullptr, -1;
            e->bind(y);
        } else {
            const int fb = e->sl[x].base, tb = e->sl[y].base;
            e->bind(y);
            e->job = [&](int r) { e->W[r]->kv_claim(L); e->W[r]->kv_move(fb, tb, L); if (!s.st->dctx) e->W[r]->dfl_copy(x, y); };  // ([q35-dfl-ctx] + the drafter ring)
            e->run("acquire_slot");
        }
        e->load_state(*s.st, y);
        if (y == x) e->sl[y].hist.resize(L);
        else e->sl[y].hist.assign(e->sl[x].hist.begin(), e->sl[x].hist.begin() + L);
        target = new_conv(&s);
        if (y == x) {  // the old conversation left the slot
            Conv* old = s.c;
            old->slot = -1;
            // (states past its archived rows serve no restore now, as in evict_slot; KV in RAM after drop_rows: none at all)
            if (!e->sl[x].synced) kve::cut(*old, old->kv_n);
            if (skip_old || !kve::reachable(*old) || !e->budget) e->forget(old);
            e->sl[y].conv = nullptr;
        }
        e->last_copied = L;
        e->n_restore++;
        pf.ms_restore = FE::now_ms() - t0 - pf.ms_pool;
    } else if (s.c) {  // archived: KV segments + state from host memory
        const double t0 = FE::now_ms();
        y = acquire_slot(e, n, {});
        if (y < 0) return e->hold = nullptr, -1;
        pf.ms_pool = FE::now_ms() - t0;
        L = s.L;
        e->bind(y);
        std::vector<Seg*> use;
        for (auto& g : s.c->segs)
            if (g->t0 < L) use.push_back(g.get());
        e->job = [&](int r) { e->W[r]->kv_claim(L); e->W[r]->dfl_forget(y); };  // ([q35-dfl-ctx]; [park-lossless] the state brings its rows)
        e->run("acquire_slot");
        const int b = e->sl[y].base;
        // only the positions < L: a segment can reach far past them (a conversation archived at 138K, a 25K prompt
        // resuming at its system-end checkpoint) and the new region is sized for this prompt only; the whole segment
        // wrote past the region's end into the next slot's KV / live expert-cache slots (or past the pool)
        for (Seg* g : use) e->xfer_part(*g, b, g->t0, g->t1, L);
        e->load_state(*s.st, y);
        e->sl[y].hist.assign(s.c->toks.begin(), s.c->toks.begin() + L);
        if (s.st == s.c->end) {  // the whole conversation continues
            target = s.c;
            // (a refused write leaves states and rows past its last end: they belong to the old branch, this turn may differ)
            kve::cut(*s.c, L);
            // as on the live path: the end before this turn extends it stays a checkpoint (a reply cut by the caller
            // before the engine's last step leaves an end state that is not a prefix of the next turn; the next turn
            // then resumes here instead of from scratch)
            if (s.st->kind != 4 && s.st->kind != 6 && !e->resume_mode) {  // (a parked reply's resume: no turn end)
                s.st->kind = 4;
                e->add_ck(s.c, s.st);
            }
            // (a kind 4 / 6 end read back from disk is not in the checkpoint list: keep the old stops then, review L1)
            l_ck = std::find(s.c->ck.begin(), s.c->ck.end(), s.st) != s.c->ck.end();
        } else {
            target = new_conv(&s);
            l_ck = true;
        }
        src = "archive";
        e->last_copied = L;
        e->last_from_archive = true;
        e->n_restore++;
        pf.ms_restore = FE::now_ms() - t0 - pf.ms_pool;
    } else if (s.pin) {  // a pinned system prefix: its KV rows + state from host memory, a new conversation shares them
        const double t0 = FE::now_ms();
        // acquire_slot may evict a slot -> sync -> new_blob -> mem_guard -> drop_pin under host-memory pressure: the
        // pin is held until the start has copied it (issue #3 D1: s.pin was read after it could have been erased)
        e->hold_pin = s.pin;
        struct Unhold { FE* e; ~Unhold() { e->hold_pin = nullptr; } } unhold{e};
        y = acquire_slot(e, n, {});
        if (y < 0) return e->hold = nullptr, -1;
        pf.ms_pool = FE::now_ms() - t0;
        Pin& pn = *s.pin;
        L = s.L;
        src = "pinned prefix";
        l_ck = true;
        e->bind(y);
        e->job = [&](int r) { e->W[r]->kv_claim(L); e->W[r]->dfl_forget(y); };  // ([q35-dfl-ctx])
        e->run("acquire_slot");
        e->xfer_part(*pn.kv, e->sl[y].base, 0, L, L);
        e->load_state(*pn.st, y);  // (a committed state)
        e->sl[y].hist.assign(pn.toks.begin(), pn.toks.end());
        target = new_conv(nullptr);
        target->segs.push_back(pn.kv);
        target->kv_n = L;
        target->ck.push_back(pn.st);
        pn.used = ++e->tick;
        e->n_pin_hit++;
        e->last_copied = L;
        e->last_from_archive = true;
        e->n_restore++;
        pf.ms_restore = FE::now_ms() - t0 - pf.ms_pool;
        if (e->log) fprintf(stderr, "[qflash] archive: slot %d starts from the pinned system prefix (%d tokens, %.1f ms)\n", y, L,
                            pf.ms_restore);
    } else {
        y = acquire_slot(e, n, {});
        if (y < 0) return e->hold = nullptr, -1;
        e->bind(y);
        e->job = [&](int r) { e->W[r]->reset_slot(y); e->W[r]->dfl_forget(y); };  // ([q35-dfl-ctx])
        e->run("acquire_slot");
        e->sl[y].hist.clear();
        target = new_conv(nullptr);
    }
    e->hold = nullptr;
    // [q35-dfl-rev M4] the drafter choice (DFlash2 / MTP picker) belongs to the conversation: kept only for the live end of
    // the slot's own conversation, reset for every other start (a new conversation from a pinned prefix / checkpoint /
    // another slot's rows, or a conversation read back into a slot another one held); every rank at the same point
    if (!(s.c && s.live) && e->W[0]->dfl_on()) e->each([&](Worker* w) { w->dfl_new_conv(y); }, "dfl_new_conv");
    const double ts_src = FE::now_ms();
    Slot& q = e->sl[y];
    if (q.conv != target) q.synced = false;
    q.conv = target;
    target->slot = y;
    q.dirty = false;
    q.bhist = -1;
    q.synced = false;
    q.used = target->used = ++e->tick;
    e->last_idle_s = target->t_used > 0 ? FE::now_ms() / 1e3 - target->t_used : -1;
    target->t_used = FE::now_ms() / 1e3;
    if (!e->resume_mode) target->turns++;  // [dyn-slots-r1]
    target->affinity = affinity;
    if (!e->budget) {  // archive off: forget the conversations without a slot
        for (auto it = e->convs.begin(); it != e->convs.end();)
            it = it->slot < 0 ? e->convs.erase(it) : std::next(it);
        target->ck.clear();
    }
    // a start resumed exactly at its system end from a conversation's checkpoint: that prefix is pinned if it is not yet
    // (the pin was dropped, or the checkpoint predates it)
    if (e->pin_budget && hint == L && L > 0 && !s.pin && !s.live && s.st && !s.st->pend) {
        const double tq = FE::now_ms();
        e->pin_prefix(y, L, s.st);
        ms_pin = FE::now_ms() - tq;
    }
    e->last_reused = L;
    pf.src_kind = src;
    pf.src_conv = s.c ? s.c->id : -1;
    pf.src_st = s.live ? nullptr : s.st;
    if (!strcmp(src, "archive")) {  // (the archived segments it read; target may be s.c itself: its own copy)
        for (auto& g : s.c->segs) if (g->t0 < L) pf.src_segs.push_back(g);
    } else if (s.pin) {
        pf.src_segs.push_back(s.pin->kv);
    }
    pf.reused = L;
    pf.copied = e->last_copied;
    pf.from_archive = e->last_from_archive;
    pf.idle_s = e->last_idle_s;
    pf.on = true;
    pf.slot = y;
    q.rb_pos = -1;
    q.want_drafts = false;
    // a new request starts unconstrained, also on the devices (evict_slot / qe_reset clear only the host flag)
    q.con = false;
    q.fz.clear(), q.fi = 0;  // [forced-batch]
    q.ppb_out.clear();
    q.pen = false;  // set_sampling (next) turns the penalty off; qe_set_penalty after it
    q.ban = false;  // a new request starts without a token ban (qe_ban_tokens after start_begin sets it again)
    q.bias.reset();  // [logit-bias] nor a bias (qe_logit_bias sets it; the device side below, as the ban's)
    q.cut = -1;     // [q4-tc-batch] (qe_cut_after after start_begin sets it again)
    q.lp = false;
    q.lpb = q.lp_bstep = false;  // [q4-logprobs-batch]
    q.dr_h = -1;                 // [q4-stop-ahead]
    if (q.nolk) {
        q.nolk = false;
        e->each([&](Worker* w) { w->set_no_lookup(y, false); }, "set_no_lookup");
    }
    // the slot's steering flag follows its conversation's key (device flag at a fixed address: no graph changes)
    int sv, smd, slo, shi;  // the slot's steering follows its conversation's key
    float ssc;
    FE::steer_unkey(target->steer, sv, smd, slo, shi, ssc);
    // (the device ban row is cleared here whatever the host flag says: evict_slot / qe_reset / a faulted or paused
    // release reset only the host flag, review tool_choice_ban H1; a no-op until the first ban of the process)
    e->job = [&](int r) {
        e->W[r]->set_constrained(y, false);
        e->W[r]->set_steer_slot(y, sv, smd, slo, shi, ssc);
        e->W[r]->set_ban(y, nullptr, 0);
        e->W[r]->set_bias(y, nullptr);
    };
    e->run("acquire_slot");
    q.active = true;  // taken (not evicted by another start) until released
    q.paused = false;
    if (e->W[0]->kv_stream()) e->update_top();  // KV in RAM: block-cache entries sized to the active regions
    q.admit = ++e->admit_tick;
    pf.ids.assign(ids, ids + n);
    pf.n = n;
    pf.i = L;
    pf.hint = hint;
    // multimodal prompt: image rows into the image table (in the first gap the other image prompts in flight leave), device
    // ids, positions; the slot's RoPE shift (0: text) and no chunk table of an earlier prompt
    if (img_cnt) {
        std::vector<std::pair<int, int>> used;
        for (auto& x : e->pfs)
            if (x.img_n) used.push_back({x.img0, x.img_n});
        const int base = qe_img::first_gap(std::move(used), img_cnt);
        if ((size_t)(base + img_cnt) > e->img_cap) {
            // (mode B: the micro-batches of other prompts in the stage queues read the old table until it is replaced)
            if (e->ppb)
                for (auto& x : e->pfs) e->ppb_quiesce(x.slot, false);
            qe_img::grow(e->img, e->img_cap, base + img_cnt, base, H, e->devs[0], [&](bf16* t) {
                e->job = [&](int r) { e->W[r]->set_image_table(t); };
                e->run("acquire_slot");
            });
        }
        memcpy(e->img + (size_t)base * H, img, (size_t)img_cnt * H * sizeof(bf16));
        qe_img::dev_ids(ids, n, base, pf.dev);
        pf.r3.assign(rope3, rope3 + 3 * (size_t)n);
        pf.img0 = base;
        pf.img_n = img_cnt;
    } else {
        delta = 0;
    }
    e->job = [&](int r) { e->W[r]->set_rope_slot(y, delta); e->W[r]->set_rope_chunk(y, 0, 0, nullptr); };
    e->run("acquire_slot");
    if (e->budget) {  // checkpoints of the committed state: the system end (hint), every ckpt_every, the prompt end - 1
        std::vector<int> c;
        if (hint > L && hint < n && hint >= e->ckpt_min) c.push_back(hint);
        // the divergence point from a known sequence (a third prompt sharing it resumes there)
        if (s.maxm > L + e->ckpt_min && s.maxm < n - 1) c.push_back(s.maxm);
        // ([qfn-ck-near]) not one within ckpt_min rows past a resumed start L > 0: L is a checkpoint already (the live end
        // kept above, the archived end, the copied checkpoint or the pinned prefix), and such a stop would cut a short
        // append into a few-row batch (a whole weight read) + the rest (90K + 1,024: 13 + 1,012 rows, TTFT 180 -> 211 ms).
        // A later prompt that diverges there resumes at most ckpt_min rows earlier. FLASH_CKPT_NEAR=1: the old stops
        static const bool near_ok = env_int("FLASH_CKPT_NEAR", 0);
        if (e->ckpt_every > 0)
            for (int q2 = (L / e->ckpt_every + 1) * e->ckpt_every; q2 < n - 1; q2 += e->ckpt_every)
                if (near_ok || !l_ck || L == 0 || q2 >= L + e->ckpt_min) c.push_back(q2);
        if (n - 1 - L >= e->end_cut) c.push_back(n - 1);  // a shorter rest is cheaper to redo than to split off
        // [qfn-ttft-pe] the prompt end itself: the state after all n rows is the slot's state when the prefill ends (no
        // batch cut), saved as a checkpoint. The next turn of a client that sends another assistant text than the reply
        // (or drops its reasoning) resumes here; before, a turn of fewer than end_cut new rows left no state past its
        // start and the next turn recomputed it (agent replay: 283 old rows per turn at 1 in flight, 335 at 16).
        // A conversation keeps only its latest such state (kind 7; kve::add_ck). FLASH_CKPT_PE=0: off
        static const bool pe = env_int("FLASH_CKPT_PE", 1) != 0;
        if (pe && n > L) c.push_back(n);
        // [ckpt-tail] the last ckpt_tail message starts past L + ckpt_min ([qfn-ck-near]: no short split of an append; a
        // later prompt that changes such a message resumes at most ckpt_min rows earlier, at L)
        pf.marks.clear();
        // (review M3: where every prefill batch restages the host-backed experts, > 10 GB of them on a card (2 cards), a stop
        // costs a batch: 2 cards TP, cold 67K multi-message prompt 10.9 -> 11.6 s (a tail turn 10.3 -> 0.95 s); there the
        // states are planned only with FLASH_CKPT_TAIL_SNAP=1; 3 cards (3-6 GB) +50-80 ms per stop: on)
        bool tail_on = e->ckpt_tail > 0 && (e->tail_snap || e->tail_cheap());
        if (e->ckpt_tail > 0 && (int)tail_on != e->tail_state) {  // (review2 Low 3: the 10 GB rule switched at runtime, e.g. VRAM pressure)
            fprintf(stderr, "[qflash] message-start checkpoints %s (host-backed experts per card %s 10 GB)\n", tail_on ? "on again" : "off",
                    tail_on ? "<=" : ">");
            e->tail_state = tail_on;
        }
        for (int i = n - 1 - e->tail_skip; tail_on && i > L + e->ckpt_min && (int)pf.marks.size() < e->ckpt_tail; i--)
            if (ids[i] == e->ckpt_mark && i != hint) { pf.marks.push_back(i); c.push_back(i); }
        std::sort(c.begin(), c.end());
        c.erase(std::unique(c.begin(), c.end()), c.end());
        pf.cks = c;
    }
    {  // expert cache: per-request summary of the previous generation (server log), then fresh counters (here, on a
       // start that goes ahead: a refused start retried while others decode neither prints nor resets them)
        if (!e->ppb) {
            if (e->W[0]->ec_stats().dec_steps > 0) fprintf(stderr, "[qflash] %s\n", ec_summary(e->W).c_str());
        } else {  // (stats read on the stage threads: prompts in flight use the workers)
            long long ds = 0;
            e->each([&](Worker* w) { if (w == e->W[0]) ds = w->ec_stats().dec_steps; }, "ec_stats");
            if (ds > 0) {
                std::string sm;
                e->each([&](Worker* w) { if (w == e->W[0]) sm = ec_summary(e->W); }, "ec_stats");
                fprintf(stderr, "[qflash] %s\n", sm.c_str());
            }
        }
        e->each([](Worker* w) { w->ec_reset_stats(); }, "ec_reset");
    }
    {  // a start that held the caller (the server's scheduler loop) long: where the time went
        static const double slow = env_double("FLASH_START_SLOW_MS", 200.0);
        const double t1 = FE::now_ms();
        if (slow > 0 && t1 - ts0 >= slow)
            fprintf(stderr, "[qflash] slow start: slot %d, %d tokens, %d reused (%s): %.0f ms = disk check + drain %.0f, lookup %.0f, "
                    "slot + copy %.0f (pool %.0f, restore %.0f, live-end save %.0f), setup %.0f (prefix pin %.0f)\n", y, n, L, src,
                    t1 - ts0, ts_drain - ts0, ts_best - ts_drain, ts_src - ts_best, pf.ms_pool, pf.ms_restore, ms_save, t1 - ts_src,
                    ms_pin);
    }
    e->pfs.push_back(std::move(pf));
    e->last_pf_slot = y;
    return e->batch_api ? y : 0;
}

static void take_ck(FE* e, const FE::Pf& pf, int pos) {
    const int kind = ck_kind(e, pf, pos);
    // a conversation keeps one prompt-end state, its latest: the older one goes before the new one is written (with a
    // full archive the write would otherwise evict another conversation for a state that is dropped right after)
    if (kind == 7 && e->sl[pf.slot].conv) kve::drop_kind(*e->sl[pf.slot].conv, 7);
    // [ckpt-tail] review L1: likewise the oldest message start beyond ckpt_tail - 1 goes before the new one is written
    if (kind == 8 && e->sl[pf.slot].conv) kve::drop_oldest_kind(*e->sl[pf.slot].conv, 8, e->ckpt_tail - 1);
    auto st = e->save_state(pf.slot, false, kind);
    e->add_ck(e->sl[pf.slot].conv, st);  // (the prompt's slot: qe_prefill_multi)
    if (kind == 1) e->pin_prefix(pf.slot, pos, st);  // the system end of an agent kind: pinned outside the LRU
}

// debug, off by default: FLASH_PF_PASS_LOG=1 prints every prefill pass (rows, prompts, wall ms); FLASH_PROF_PF=a,b:
// cudaProfilerStart before pass a, Stop after pass b (1-based, nsys --capture-range=cudaProfilerApi)
struct PfPassMark {
    static long long& count() { static long long c = 0; return c; }
    static const std::pair<long long, long long>& range() {  // FLASH_PROF_PF=a,b (parsed once)
        static const std::pair<long long, long long> r = [] {
            long long a = -1, b = -1;
            if (const char* v = env_str("FLASH_PROF_PF")) sscanf(v, "%lld,%lld", &a, &b);
            return std::make_pair(a, b);
        }();
        return r;
    }
    double t0 = 0;
    const FE* e;
    int rows, nprompts;
    PfPassMark(const FE* fe, int r, int np) : e(fe), rows(r), nprompts(np) {
        ++count();
        if (count() == range().first) { sync_all(); cudaProfilerStart(); }
        if (log_on()) t0 = now_s();
    }
    ~PfPassMark() {
        if (log_on()) fprintf(stderr, "[pfpass] %lld: %d rows, %d prompts, %.1f ms\n", count(), rows, nprompts, (now_s() - t0) * 1e3);
        if (count() == range().second) { sync_all(); cudaProfilerStop(); }
    }
    // issue #79: a pass's work is still queued when its job returns; Start / Stop after every card finished (as
    // main.cpp FLASH_PROF_BATCHES), else the capture ends at the launch frontier (a fixed head of the pass)
    void sync_all() const {
        int cur = -1;
        cudaGetDevice(&cur);
        for (int d : e->devs) { cudaSetDevice(d); cudaDeviceSynchronize(); }
        if (cur >= 0) cudaSetDevice(cur);
    }
    static bool log_on() { static const bool l = env_int("FLASH_PF_PASS_LOG", 0) != 0; return l; }
    static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
};

// Prompt start, phase 2: prefill up to `budget` more tokens (batches); 1 when the prompt is done
int qe_prefill_more_slot(void* p, int slot, int budget) {
    FE* e = (FE*)p;
    FE::Pf* pp = e->pf_of(slot);
    if (!pp) return 1;
    auto& pf = *pp;
    if (e->ppb) return ppb_more(e, pf, budget >= (1 << 30));
    if (e->pph) {
        // [q4-d3poll] the pipeline / D3 driver still runs this prompt: answered without a bind (the decode slot stays
        // bound, a step launched ahead stays in flight); as pp_step: nothing decoded since the last poll -> wait a little
        if (pp_running(e, pf.slot)) {
            PpHy& h = *e->pph;
            std::unique_lock<std::mutex> lk(h.mu);
            if (e->pp_idle_polls++ > 0) h.cv.wait_for(lk, std::chrono::milliseconds(20), [&] { return h.st != 1; });
            if (h.st == 1) return 0;
        }
        e->drain();  // the start / hand-over / TP rows below: nothing launched ahead in flight (pf_ahead_ok)
    }
    CpHostHold cp_hold(e, pf.slot, "another prompt's TP prefill");  // [win-d3-excl]
    if (e->cs != pf.slot) e->bind(pf.slot);
    {
        const unsigned* mh = e->S().con ? e->mh(e->cs) : nullptr;  // constrained: mask 0 serves the prompt's last chunk
        e->job = [&](int r) { e->W[r]->ws_ensure(); if (mh) e->W[r]->upload_mask(mh, 1); };  // after batched steps the slot's state is in its storage
        e->run("qe_prefill_more_slot");
    }
    if (e->pph) {  // FLASH_PAR=pp_prefill: a long prompt prefills in the pipeline
        const int r = pp_step(e, pf);
        if (r >= 0) return r;
    }
    const int n = pf.n;
    const int* ids = pf.ids.data();
    const int* dids = pf.dev.empty() ? ids : pf.dev.data();  // what the devices embed (image rows: table rows)
    const int* r3 = pf.r3.empty() ? nullptr : pf.r3.data();
    const int pslot = pf.slot;
    auto& hist = e->S().hist;
    static const bool pfb = !(env_int("FLASH_PFB", 1) == 0);
    // big batches (past pf_batch_base(), buffers borrowed from the expert cache) only when the chunk budget asks for
    // them: the server's 2048-token chunks keep the base batch
    const bool big = pfb && budget > e->W[0]->pf_batch_base() - PFM;
    if (big && !pf.pack_tried) {  // [q4-d3-nan-rev M1] once per prompt: pack the regions down if that frees the KV tails
        pf.pack_tried = true;
        if (e->pack_for_big(pslot) && e->cs != pslot) e->bind(pslot);
    }
    // [q4-d3-nan-rev L4] bounded by the prompt's own end too (prefill_batch's CHECK counts the same position)
    const int B = pfb ? (big ? pf_batch_all(e->W, (long long)e->sl[pslot].base * e->period + n) : e->W[0]->pf_batch_base()) : 0;
    int done_tok = 0;
    while (pf.i < n && done_tok < budget) {
        const int i = pf.i;
        int m;
        if (pfb) m = e->W[0]->pf_batch_rows(n - i, B);  // nominal batch B - PFM; a tail of <= PFM rows joins the last one
        else m = std::min(PFM, n - i);
        while (!pf.cks.empty() && pf.cks.front() <= i) pf.cks.erase(pf.cks.begin());
        if (!pf.cks.empty() && pf.cks.front() < i + m) m = pf.cks.front() - i;  // a batch ends at the next checkpoint
        for (int j = 0; j < m; j++) hist.push_back(ids[i + j]);
        const bool lastb = i + m >= n;
        int o = 0, d = 0;
        if (pfb && flash_ng::RowsAhead::enabled()) ra_make(e);
        // [qfn-pf-bgap] rows from the helper (built during the previous batch from the same token window, else now),
        // then the next batch's rows start on the helper while this one runs; pinned: the ranks copy them directly
        const bf16* rws = pfb && e->ra && flash_ng::RowsAhead::enabled() ? (const bf16*)e->ra->take((int)hist.size() - m, m, hist) : nullptr;
        if (rws) {
            const bool pin = e->ra->host_pinned(rws);
            if (!lastb) {  // the next batch as this loop would cut it (same budget; another one is checked by take)
                const int i2 = i + m;
                int m2 = e->W[0]->pf_batch_rows(n - i2, B);
                for (int c : pf.cks) if (c > i2) { if (c < i2 + m2) m2 = c - i2; break; }
                const int h2 = (int)hist.size(), s0 = std::max(0, h2 - 2);  // (window: hist's last 2 + the next batch's prompt tokens)
                std::vector<int> win(hist.begin() + s0, hist.end());
                win.insert(win.end(), ids + i2, ids + i2 + m2);
                e->ra->ahead_win(h2, m2, std::move(win));
            }
            std::vector<int> mt;
            if (e->k > 0)
                for (int j = 0; j < m; j++) mt.push_back(i + j + 1 < n ? dids[i + j + 1] : -1);  // last: the sampled token (device)
            e->job = [&](int r) {
                int oo, dd = -2;
                if (r3) e->W[r]->set_rope_chunk(pslot, i, m, r3);
                e->W[r]->prefill_batch(dids + i, i, m, rws, &oo, e->k > 0 ? mt.data() : nullptr, lastb, &dd, pin);
                if (r == 0) { o = oo; d = dd; }
            };
            {
                PfPassMark pm(e, m, 1);
                e->run("qe_prefill_more_slot");
            }
            if (e->k > 0) {
                if (d == -2) {  // MTP fill not in the batch (one chunk): separate pass
                    if (lastb) mt[m - 1] = o;
                    e->job = [&](int r) { int dd; e->W[r]->prefill_batch_mtp(mt.data(), i, m, &dd); if (r == 0) d = dd; };
                    e->run("qe_prefill_more_slot");
                }
                if (lastb) pf.drafts = {d};
            }
            pf.nxt = o;
            pf.i = i + m;
            done_tok += m;
            if (!pf.cks.empty() && pf.cks.front() == pf.i) {
                take_ck(e, pf, pf.i);
                pf.cks.erase(pf.cks.begin());
            }
            continue;
        }
        std::vector<bf16> rows((size_t)m * H);
        ngram_rows(e->ht, hist, (int)hist.size() - m, m, rows.data());
        if (pfb) {  // batched prefill (MoE half over the whole batch), then the MTP fill
            std::vector<int> mt;
            if (e->k > 0)
                for (int j = 0; j < m; j++) mt.push_back(i + j + 1 < n ? dids[i + j + 1] : -1);  // last: the sampled token (device)
            e->job = [&](int r) {
                int oo, dd = -2;
                if (r3) e->W[r]->set_rope_chunk(pslot, i, m, r3);
                e->W[r]->prefill_batch(dids + i, i, m, rows.data(), &oo, e->k > 0 ? mt.data() : nullptr, lastb, &dd);
                if (r == 0) { o = oo; d = dd; }
            };
            {
                PfPassMark pm(e, m, 1);
                e->run("qe_prefill_more_slot");
            }
            if (e->k > 0) {
                if (d == -2) {  // MTP fill not in the batch (one chunk): separate pass
                    if (lastb) mt[m - 1] = o;
                    e->job = [&](int r) { int dd; e->W[r]->prefill_batch_mtp(mt.data(), i, m, &dd); if (r == 0) d = dd; };
                    e->run("qe_prefill_more_slot");
                }
                if (lastb) pf.drafts = {d};
            }
        } else {  // prefill chunks (rows committed at once), MTP KV in the same pass
            std::vector<int> ch(dids + i, dids + i + m);
            std::vector<int> mt;
            for (int j = 0; j < m; j++) mt.push_back(i + j + 1 < n ? dids[i + j + 1] : -1);
            if (e->k > 0 && !lastb) {
                e->job = [&](int r) { if (r3) e->W[r]->set_rope_chunk(pslot, i, m, r3); int oo, dd; e->W[r]->prefill(ch.data(), i, m, rows.data(), &oo, mt.data(), &dd); if (r == 0) { o = oo; d = dd; } };
                e->run("qe_prefill_more_slot");
            } else {
                e->job = [&](int r) { if (r3) e->W[r]->set_rope_chunk(pslot, i, m, r3); int oo; e->W[r]->prefill(ch.data(), i, m, rows.data(), &oo, nullptr, nullptr); if (r == 0) o = oo; };
                e->run("qe_prefill_more_slot");
                if (e->k > 0) {  // the last row's MTP token is the first generated one
                    mt[m - 1] = o;
                    e->job = [&](int r) { int dd; e->W[r]->prefill_mtp(mt.data(), i, m, &dd); if (r == 0) d = dd; };
                    e->run("qe_prefill_more_slot");
                }
            }
            if (lastb && e->k > 0) pf.drafts = {d};
        }
        pf.nxt = o;
        pf.i = i + m;
        done_tok += m;
        if (!pf.cks.empty() && pf.cks.front() == pf.i) {
            take_ck(e, pf, pf.i);
            pf.cks.erase(pf.cks.begin());
        }
    }
    return pf.i >= n ? 1 : 0;
}
int qe_prefill_more(void* p, int budget) { return qe_prefill_more_slot(p, -1, budget); }  // the newest prompt

// Several prompts in flight, one batch (batched-prefill): rows of the prompts on `slots` (in that order: the first get their
// rows first) up to `budget` rows (big batches as qe_prefill_more_slot when the budget asks for them). Each prompt's rows
// end at its next checkpoint, as on its own; a long prompt takes whole PFM chunks of what is left. The mixer runs per
// prompt, the MoE half once for all (each expert group read once per batch instead of once per prompt). Text prompts
// only (image rows / a RoPE shift, constrained requests: their own batches). done[i] = 1: prompt i is complete
// (qe_start_finish_slot next). Returns how many prompts got rows; 0 = no shared batch (fewer than 2 prompts fit, or
// FLASH_PF_MULTI=0): the caller prefills them one by one.
// 1: prefill passes are bound by copying the host-backed experts (the copies of one pass take longer than a base batch
// computes: > ~8 GB per card at ~25 GB/s, 2 cards; 3 cards hold <= ~5 GB host-backed): the server then runs the large
// batch whenever nothing decodes, also while requests wait (2 GPUs, 8 x 16K burst: +45 %; 3 GPUs: -2 % on average)
int qe_prefill_pass_bound(void* p) {
    FE* e = (FE*)p;
    if (e->ppb) return 0;  // (mode B: the pipeline sizes its own micro-batches)
    long long mx = 0;
    for (int r = 0; r < e->ng; r++) mx = std::max(mx, e->W[r]->cold_bytes());
    return mx > (8LL << 30) ? 1 : 0;
}

int qe_prefill_multi_caps(void* p, const int* slots, int nslots, int budget, int* done, const int* caps);
int qe_prefill_multi(void* p, const int* slots, int nslots, int budget, int* done) {
    return qe_prefill_multi_caps(p, slots, nslots, budget, done, nullptr);
}

// caps (may be null): caps[i] > 0 bounds the rows prompt i takes in this batch (whole PFM chunks, >= PFM; the server's
// row share of a long prompt that leads a shared batch, the rest of the batch goes to the prompts after it)
int qe_prefill_multi_caps(void* p, const int* slots, int nslots, int budget, int* done, const int* caps) {
    FE* e = (FE*)p;
    for (int i = 0; i < nslots; i++) done[i] = 0;
    if (e->ppb) {  // mode B: the prompts flow through the stage queues together (cross-request pipelining)
        int any = 0;
        for (int i = 0; i < nslots; i++) {
            FE::Pf* pf = e->pf_of(slots[i]);
            if (!pf) continue;
            any++;
            if (pf->job && pf->job->done.load()) { ppb_finish(e, *pf); done[i] = 1; }
            else if (!pf->job && pf->i >= pf->n) done[i] = 1;
        }
        if (!any) return 0;
        bool fin = false;
        for (int i = 0; i < nslots; i++) fin |= done[i] != 0;
        if (!fin) {  // nothing done yet: submit, wait a little for the first one
            FE::Pf* pf = e->pf_of(slots[0]);
            if (pf && ppb_more(e, *pf, false)) done[0] = 1;
            for (int i = 1; i < nslots; i++)
                if (FE::Pf* x = e->pf_of(slots[i]); x && x->job && x->job->done.load()) { ppb_finish(e, *x); done[i] = 1; }
        }
        return any;
    }
    static const bool on = env_int("FLASH_PF_MULTI", 1) != 0;
    static const bool pfb = !(env_int("FLASH_PFB", 1) == 0);
    if (!on || !pfb || !e->batch_api || nslots < 2) return 0;
    if (e->pph)  // a prompt the pipeline has or would take: one by one (qe_prefill_more_slot picks)
        for (int i = 0; i < nslots; i++)  // (pf2c2 review L3: "would take" by pp_step's own checks, the band take aside)
            if (FE::Pf* pf = e->pf_of(slots[i])) {
                long long thr;
                if ((e->pph->st && e->pph->slot == pf->slot) || pp_may_take(e, *pf, &thr)) return 0;
            }
    CpHostHold cp_hold(e, -1, "a shared TP prefill pass");  // [win-d3-excl]
    Worker& w0 = *e->W[0];
    const int B = budget > w0.pf_batch_base() - PFM ? pf_batch_all(e->W) : w0.pf_batch_base();
    const int T = std::min(budget, B - PFM);  // nominal rows; a prompt that ends within B may take its tail too
    static const bool bound = qe_prefill_pass_bound(p) != 0;
    struct Pick { FE::Pf* pf; int idx, m; };
    std::vector<Pick> pk;
    int used = 0;
    // FLASH_PF_MULTI_MIN: a piece of fewer rows is prefilled on its own, now, not in the shared batch. Alone a piece
    // below FLASH_PF_SP_MIN rows takes the plain trunk, inside a shared batch the sequence-parallel one, so it is computed
    // differently with and without company ([qfn-boot-det] M1). Default 0 (every piece may share a batch: a burst of 8
    // short prompts TTFT about 183 vs 310 ms); with FLASH_ATTN_CHUNK=1 (full batch invariance) it defaults to FLASH_PF_SP_MIN
    static const int mmin = env_int("FLASH_PF_MULTI_MIN", env_int("FLASH_ATTN_CHUNK", 0) ? w0.pf_sp_min() : 0);
    std::vector<char> solo(nslots, 0);
    int nsolo = 0, solo_rows = 0;
    for (int i = 0; i < nslots && mmin > 0 && solo_rows < budget; i++) {  // (within the row budget: decoders wait)
        FE::Pf* pf = e->pf_of(slots[i]);
        if (!pf || pf->i >= pf->n) continue;
        while (!pf->cks.empty() && pf->cks.front() <= pf->i) pf->cks.erase(pf->cks.begin());
        int want = pf->n - pf->i;
        if (!pf->cks.empty() && pf->cks.front() < pf->i + want) want = pf->cks.front() - pf->i;
        if (want >= mmin) continue;
        done[i] = qe_prefill_more_slot(p, slots[i], want) ? 1 : 0;
        solo[i] = 1;
        nsolo++;
        solo_rows += want;
    }
    for (int i = 0; i < nslots && (int)pk.size() < Worker::PFSEG_MAX; i++) {
        FE::Pf* pf = e->pf_of(slots[i]);
        if (solo[i]) continue;
        if (!pf || pf->i >= pf->n || !pf->r3.empty() || pf->img_n || w0.rope_shift(pf->slot) || e->sl[pf->slot].con) continue;
        while (!pf->cks.empty() && pf->cks.front() <= pf->i) pf->cks.erase(pf->cks.begin());
        int want = pf->n - pf->i;
        if (!pf->cks.empty() && pf->cks.front() < pf->i + want) want = pf->cks.front() - pf->i;  // ends at the checkpoint
        if (caps && caps[i] > 0) want = std::min(want, std::max(PFM, caps[i] / PFM * PFM));
        const bool ends = pf->i + want >= pf->n;
        int m;
        if (used + want <= T || (ends && used + want <= B && want <= PFM + std::max(0, T - used))) m = want;
        else m = std::min(want, (T - used) / PFM * PFM);  // a part of a long prompt: whole chunks
        // a long prompt cut by the batch budget joins others only where passes are copy-bound (2 cards: packing saves
        // a whole pass); elsewhere it runs alone on its graph-cached batch (a shared batch with a cut part has a new
        // layout almost every time and runs eagerly: 3 GPUs 8 x 4K bursts -5..-9 %)
        if (m < want && !pk.empty() && !bound) continue;
        if (m <= 0) continue;
        pk.push_back({pf, i, m});
        used += m;
        if (used >= T) break;
    }
    // the layout must suit the collectives (units of >= 3 x cards rows ...): drop prompts from the end until it does
    while (pk.size() >= 2) {
        std::vector<int> sn;
        for (auto& x : pk) sn.push_back(x.m);
        if (w0.pf_multi_ok(sn.data(), (int)sn.size())) break;
        if (env_int("FLASH_PF_MULTI_LOG", 0)) {
            std::string d;
            for (int x : sn) d += " " + std::to_string(x);
            fprintf(stderr, "[qflash] prefill batch layout refused:%s\n", d.c_str());
        }
        pk.pop_back();
    }
    static const bool lg = env_int("FLASH_PF_MULTI_LOG", 0) != 0;
    if (pk.size() < 2) {
        if (lg) fprintf(stderr, "[qflash] prefill batch: %zu of %d prompts fit (budget %d, B %d)\n", pk.size(), nslots, budget, B);
        if (nsolo > 0 && pk.size() == 1 && solo_rows < budget) {
            // short pieces ran alone above: the one prompt left goes on alone too, in this call (else a long prompt
            // could wait as long as short pieces keep arriving: the caller prefills order[0] only on a 0 return)
            done[pk[0].idx] = qe_prefill_more_slot(p, slots[pk[0].idx], budget - solo_rows) ? 1 : 0;
            return nsolo + 1;
        }
        return nsolo;  // (the short pieces run alone above count as progress)
    }
    e->drain();
    e->keep_wide();  // [park-lossless]
    e->no_ahead = false;
    const int ns = (int)pk.size();
    int n = 0;
    for (auto& x : pk) n += x.m;
    std::vector<Worker::PfSeg> sg(ns);
    std::vector<int> toks(n), mt;
    if (e->ra) e->ra->drop();  // ([qfn-pf-bgap] a single prompt's prefetch would hold the row workers: cancelled)
    std::vector<bf16> rows((size_t)n * H);
    if (e->k > 0) mt.resize(n);
    int r0 = 0;
    for (int j = 0; j < ns; j++) {
        FE::Pf& pf = *pk[j].pf;
        const int i = pf.i, m = pk[j].m;
        auto& hist = e->sl[pf.slot].hist;
        for (int t = 0; t < m; t++) hist.push_back(pf.ids[i + t]);
        ngram_rows(e->ht, hist, (int)hist.size() - m, m, rows.data() + (size_t)r0 * H);
        for (int t = 0; t < m; t++) {
            toks[r0 + t] = pf.ids[i + t];
            if (e->k > 0) mt[r0 + t] = i + t + 1 < pf.n ? pf.ids[i + t + 1] : -1;  // last: the sampled token (device)
        }
        sg[j] = {pf.slot, e->sl[pf.slot].base, i, m, e->W[0]->slot_prev_m(pf.slot), i + m >= pf.n};
        r0 += m;
    }
    std::vector<int> outs(ns, -1), drs(ns, -1);
    e->job = [&](int r) {
        std::vector<int> o(ns), d(ns);
        e->W[r]->prefill_multi(sg.data(), ns, toks.data(), rows.data(), e->k > 0 ? mt.data() : nullptr, o.data(), d.data());
        if (r == 0) { outs = o; drs = d; }
    };
    {
        PfPassMark pm(e, n, ns);
        e->run("qe_prefill_multi");
    }
    int k = 0;
    for (int j = 0; j < ns; j++) {
        FE::Pf& pf = *pk[j].pf;
        pf.i += pk[j].m;
        pf.n_multi++;
        if (sg[j].end) {
            pf.nxt = outs[k];
            if (e->k > 0) pf.drafts = {drs[k]};
            pf.multi_end = true;
            k++;
            done[pk[j].idx] = 1;
        }
        if (!pf.cks.empty() && pf.cks.front() == pf.i) {
            take_ck(e, pf, pf.i);
            pf.cks.erase(pf.cks.begin());
        }
    }
    if (lg) {
        std::string d;
        for (auto& x : pk) d += " " + std::to_string(x.pf->slot) + ":" + std::to_string(x.m);
        fprintf(stderr, "[qflash] prefill batch of %d prompts, %d rows (slot:rows%s)\n", ns, n, d.c_str());
    }
    return ns + nsolo;
}

// device speculative state of the bound slot from its host state (after a prefill: nothing pending)
static void spec_start(FE* e, int nxt, const std::vector<int>& first_drafts, const int* ids, int n) {
    e->sl[e->cs].ck = -1;  // [qfn-mtp-conf] the prompt end's chain: e->k drafts
    if (e->k > 0) {
        std::vector<int> drafts = first_drafts;
        if (e->ppb) drafts = e->ppb->mtp_chain(e->cs, e->sl[e->cs].base, first_drafts.at(0), n, e->k);  // (one task: chain row + chain)
        else
            for (int j = 1; j < e->k; j++) drafts.push_back(e->mtp({drafts.back()}, n + j - 1, true));
        e->each([&](Worker* w) {  // prefill committed its rows: nothing pending
            w->spec_init(nxt, drafts.data(), e->k, n, 0, ids[n - 1], n >= 2 ? ids[n - 2] : EOS);
            w->sv_set_live();
            w->lk_adapt_reset();  // [q4-lk-dfl-adapt] (review M1) a reply start: no back-off carried over
        }, "spec_start");
        if (e->ppb) e->ppb->relay_drop(e->cs);  // every stage holds this state now
        e->lk_next = 0;
        e->prev_lk = false;
        if (e->W[0]->lookup_on()) {  // history = prompt + the pending token
            std::vector<int> h(ids, ids + n);
            h.push_back(nxt);
            e->job = [&](int r) { e->W[r]->set_history(h.data(), (int)h.size(), e->k); };
            e->run("spec_start");
            e->lk_next = e->W[0]->lookup_drafts();
        }
    }
}

// Prompt start, phase 3: the first token (and the drafts of the first step)
int qe_start_finish_slot(void* p, int slot) {
    FE* e = (FE*)p;
    FE::Pf* pp = e->pf_of(slot);
    if (!pp) return -1;
    auto& pf = *pp;
    if (pf.i < pf.n) qe_prefill_more_slot(p, slot, 1 << 30);
    if (e->cs != pf.slot) e->bind(pf.slot);
    const int n = pf.n;
    bool nf;
    if (e->ppb) {
        nf = pf.pp_nf;  // (the stages' last launches belong to other slots by now)
    } else {
        e->each([&](Worker* w) { w->nf_check("prefill", n); }, "nf_check");
        nf = e->take_nf() != 0;
    }
    {  // [q4-archive-nan] test only, off: FLASH_ARCHIVE_FAULT_TEST=n fails the n-th prompt resumed from the archive as if
       // its forward were non-finite (the fault path and the source drop without a real NaN)
        static const int inj = env_int("FLASH_ARCHIVE_FAULT_TEST", 0);
        static int seen = 0;
        if (inj > 0 && !strcmp(pf.src_kind, "archive") && ++seen == inj) {
            fprintf(stderr, "[qflash] FLASH_ARCHIVE_FAULT_TEST: prompt %d of the archive-resumed ones fails as non-finite\n", inj);
            nf = true;
        }
    }
    if (pf.pp_no_room) {  // [pause-room] rows are missing: this request fails, and not as a NaN fault (no FLASH_GUARD_MAX count); its conversation stays in the archive (qe_release evicts the slot without a write), so the retry resumes from it
        e->fail_slot(pf.slot, "no room in the KV pool for a prefill batch of the prompt; send the request again", true);  // (keep: the archive keeps its earlier state, the retry resumes from it)
        e->last_pf_slot = pf.slot;
        e->pfs.remove_if([&](const FE::Pf& x) { return &x == pp; });
        return -2;
    }
    if (nf) {  // the prompt's forward is garbage: this request fails (qe_slot_fault), the slot is freed on release
        fprintf(stderr, "[qflash] FAULT source: the prompt resumed at %d of %d tokens (%s, conversation %d, state %s pos %d kind %d%s, "
                "%zu segments)\n", pf.reused, n, pf.src_kind, pf.src_conv, pf.src_st ? "at" : "none", pf.src_st ? pf.src_st->pos : -1,
                pf.src_st ? pf.src_st->kind : -1, pf.src_st && pf.src_st->pend ? " pend" : "", pf.src_segs.size());
        if (arch_check_on()) {
            if (pf.src_st) e->arch_verify(*pf.src_st, "fault source state", -1);
            for (auto& g : pf.src_segs) e->arch_verify(*g, "fault source segment", g->t0, g->t1);
        }
        e->fault(pf.slot, "prefill", n);
        e->sl[pf.slot].f_st = pf.src_st;
        e->sl[pf.slot].f_segs = pf.src_segs;
        e->last_pf_slot = pf.slot;
        for (auto it = e->pfs.begin(); it != e->pfs.end(); ++it)
            if (&*it == pp) { e->pfs.erase(it); break; }
        return -2;
    }
    if (pf.multi_end && e->k > 0) {  // the MTP chain continues from its prompt end (kept per slot by the shared batch)
        e->job = [&](int r) { e->W[r]->rmin_load(pf.slot); };
        e->run("qe_start_finish_slot");
    }
    spec_start(e, pf.nxt, pf.drafts, pf.ids.data(), n);
    Slot& q = e->S();
    q.pending = pf.nxt;
    if (q.pen) {  // the first token (sampled at the prompt end) sits at position n
        const int t = pf.nxt;
        e->job = [&](int r) { e->W[r]->pen_host(&t, 1, n); };
        e->run("qe_start_finish_slot");
    }
    q.active = true;
    q.remain = -1;
    if (q.con) {  // the drafts made at the prompt end, for the caller to check
        int* io = e->sio(e->cs);
        io[16] = 0;
        io[0] = std::min<int>(pf.drafts.size(), 15);
        for (int i = 0; i < io[0]; i++) io[1 + i] = pf.drafts[i];
    }
    q.lk_stale = false;
    q.synced = false;
    if (pf.from_archive) {  // (default) one line per conversation restored from the host archive
        char it[24] = "n/a";
        if (pf.idle_s >= 0) snprintf(it, sizeof it, "%.1f s", pf.idle_s);
        fprintf(stderr, "[qflash] slot %d restored from archive: conversation %d, %d tokens (%d of them reused), idle %s\n", e->cs,
                q.conv ? q.conv->id : -1, n, pf.reused, it);
    }
    static const bool pft = env_str("FLASH_PFT") || (env_int("FLASH_SLOT_LOG", 0));
    if (pft)
        fprintf(stderr, "[qflash] start: %d tokens (reused %d, %s) in %.1f ms (pool %.1f, restore %.1f), slot %d [%d, %d), conversation %d, %zu known, %.2f GB host\n",
                n, pf.reused, pf.from_archive ? "archive" : pf.copied ? "checkpoint" : pf.reused ? "live" : "none",
                FE::now_ms() - pf.t_begin, pf.ms_pool, pf.ms_restore, e->cs, q.base, q.base + q.cap, q.conv->id, e->convs.size(),
                e->hpool.used() / 1e9);
    const int nxt = pf.nxt;
    e->last_pf_slot = pf.slot;  // qe_last_slot / qe_last_reused / source after a finish: that prompt's
    e->last_reused = pf.reused;
    e->last_copied = pf.copied;
    e->last_from_archive = pf.from_archive;
    for (auto it = e->pfs.begin(); it != e->pfs.end(); ++it)
        if (&*it == pp) { e->pfs.erase(it); break; }
    // an idle conversation that must leave VRAM for this reply leaves here, before its first token: at the first decode
    // step the move would stall the reply (20-26 ms after a 90K prompt)
    if (!e->ppb) e->reclaim_idle();
    return nxt;
}
int qe_start_finish(void* p) { return qe_start_finish_slot(p, -1); }
int qe_num_prefills(void* p) { return (int)((FE*)p)->pfs.size(); }
int qe_prefill_pos(void* p, int slot) { FE* e = (FE*)p; const FE::Pf* x = e->pf_of(slot); return x ? x->i : -1; }
// [q4-d3poll] 1: the slot's prompt is in the D3 driver's hands (no TP work for it until the hand-over): steps may be
// queued ahead beside it (qe_set_lookahead), its polls bind nothing
int qe_prefill_piped(void* p, int slot) { return d3_ahead_beside((FE*)p, slot) ? 1 : 0; }

// a prompt with image rows (qe_start_begin + qe_start_finish): ids >= kImgToken are image rows (content-derived ids:
// the prefix cache / archive tell images apart), img their embeddings [img_rows][2560] bf16 in prompt order, rope3 the
// (t, h, w) M-RoPE position of every prompt row, delta the position shift of the text after the prompt
int qe_start_mm(void* p, const int* ids, int n, int k, unsigned long long affinity, int hint, const void* img, int img_rows,
                const int* rope3, int delta) {
    const int y = qe_start_begin(p, ids, n, k, affinity, hint, img, img_rows, rope3, delta);
    if (y < 0) return y;  // the refusal code
    return qe_start_finish_slot(p, y);
}
int qe_start3(void* p, const int* ids, int n, int k, unsigned long long affinity, int hint) {
    const int y = qe_start_begin(p, ids, n, k, affinity, hint, nullptr, 0, nullptr, 0);
    if (y < 0) return y;  // the refusal code
    return qe_start_finish_slot(p, y);  // the slot this start took (with several slots exposed: not always 0)
}

