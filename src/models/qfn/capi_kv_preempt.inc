// Flash-Next / Qwen4 C API: preemption, dynamic slots. Lines 2987-3308 of flash_capi.cpp before the R5 split.
// Holds: FE: pause / unpause / resume, dynamic slots; struct FE closes; pf_batch_all, ra_make.
// Piece of capi.cpp, included inside struct FE after capi_kv_disk.inc.
    // ---- preemption: active sequences that do not all fit the pool
    bool prefilling(int s) const {
        for (auto& x : pfs)
            if (x.slot == s) return true;
        return false;
    }
    // region periods a running slot needs for its next step (+ the reserve: its floor)
    int floor_of(const Slot& q) const { return std::min(np, periods_for((int)q.hist.size() + MAXP + 2 + reserve)); }
    // slot v leaves the pool: its KV rows -> its conversation's archive (synced up to its tokens), region freed
    bool pause_slot(int v) {
        Slot& q = sl[v];
        if (q.paused || !q.active || !q.conv || !q.cap || q.pending < 0 || prefilling(v) || !budget) return false;
        // mode B: a member of the persistent decode runs up to FLASH_PPB_AHEAD steps past hist; settle them into hist
        // before hn is read, so the archive covers every row the device wrote (review pp H1)
        const int hn0 = q.hist.size();
        ppb_settle();
        if (v == cs) drain();
        if (bin) bdrop();  // [qfn-bdec4-ahead] a batched step launched ahead may write this slot's region (review H1)
        const int hn = q.hist.size();
        if (!sync(v, hn, false) || q.conv->kv_n < hn) {
            if (log) fprintf(stderr, "[qflash] pool: slot %d (%d tokens) cannot be paused: no archive room\n", v, hn);
            return false;
        }
        if (log)
            fprintf(stderr, "[qflash] pool: slot %d paused at %d tokens (prio %d; %d of them from steps run ahead), region [%d, %d) freed\n",
                    v, hn, prio_of(v), hn - hn0, q.base, q.base + q.cap);
        q.cap = 0;
        q.paused = true;
        q.pause_t = ++pause_tick;
        q.bhist = -1;
        n_pause++;
        update_top();
        rebind();
        return true;
    }
    // a paused slot comes back (same rows, same state): only when the room left keeps every running sequence's floor
    bool unpause_slot(int v, const std::vector<int>& protect) {
        Slot& q = sl[v];
        if (!q.paused) return true;
        const int hn = q.hist.size();
        int held = 0, deficit = 0;
        for (int j = 0; j < (int)sl.size(); j++) {
            const Slot& x = sl[j];
            if (!x.active || x.paused) continue;
            held += x.cap;
            if (!prefilling(j)) deficit += std::max(0, floor_of(x) - x.cap);
        }
        if (held + deficit + floor_of(q) > np) return false;
        std::vector<int> pr = protect;
        pr.push_back(v);
        if (!ensure_region(v, hn + MAXP + 2, pr)) return false;
        const int b = q.base;
        Conv* c = q.conv;
        if (c->kv_n < hn)  // every row up to hn must come back from the archive (review pp H1: steps run ahead of a pause)
            fprintf(stderr, "[qflash] BUG: slot %d resumes at %d tokens but its archive holds %d: the rows past it are lost\n", v, hn,
                    c->kv_n);
        job = [&](int r) { W[r]->kv_claim(hn); };
        run("unpause_slot");
        for (auto& g : c->segs) xfer_part(*g, b, g->t0, g->t1, hn);
        q.paused = false;
        n_resume++;
        if (log) fprintf(stderr, "[qflash] pool: slot %d resumed at %d tokens in [%d, %d)\n", v, hn, q.base, q.base + q.cap);
        return true;
    }
    // a slot paused with a context too long for the whole pool never resumes: it ends like a sequence that has no room alone,
    // instead of waiting with no deadline (review Low 8)
    bool paused_forever(const Slot& q) const { return q.paused && (long long)q.hist.size() + MAXP + 2 > (long long)np * period; }
    // room for slot s's next step (tokens positions); when the active sequences do not all fit, the most recently admitted
    // one pauses, every conversation alike (user decision 2026-11-12: no prio order; never a prompt being prefilled). False: s has no
    // room (paused itself: q.paused; prompts being prefilled hold it: q.waits; else it is alone and does not fit the pool)
    bool room_or_pause(int s, int tokens, const std::vector<int>& protect) {
        if (ensure_region(s, tokens, protect)) return true;
        const auto held = [&] {  // prompts being prefilled (never paused) hold the room: it goes on in what is left of its reserve, then it waits
            if (pfs.empty() || tokens > std::min(ctx, np * period)) return false;
            if (tokens + MAXP <= sl[s].cap * period) return true;  // (MAXP: the draft layer's chain writes past the rows of the step)
            return !(sl[s].waits = true);
        };
        while (true) {
            int v = -1, others = 0;
            for (int j = 0; j < (int)sl.size(); j++) {
                const Slot& x = sl[j];
                if (!x.active || x.paused || !x.cap || x.pending < 0 || prefilling(j)) continue;
                if (j != s) others++;
                if (v < 0 || qe_pool::pauses_first(x.admit, sl[v].admit)) v = j;
            }
            if (others == 0 || v < 0 || !pause_slot(v)) return held();
            if (v == s) return false;
            if (ensure_region(s, tokens, protect)) return true;
        }
    }
    // paused slots of `slots` back in pause order (first paused first, no prio order), strictly head-of-line
    void resume_paused(const int* slots, int n) {
        std::vector<int> pz;
        for (int i = 0; i < n; i++)
            if (sl.at(slots[i]).paused) pz.push_back(slots[i]);
        std::stable_sort(pz.begin(), pz.end(), [&](int a, int b) {
            return qe_pool::resumes_first(sl[a].pause_t, sl[b].pause_t);
        });
        for (int v : pz)
            if (!unpause_slot(v, std::vector<int>(slots, slots + n))) break;
    }
    int free_slot() const {
        for (int i = 0; i < (int)sl.size(); i++)
            if (!sl[i].conv && !sl[i].active) return i;
        return -1;
    }
    // ---- [dyn-slots-r0/r1] dynamic slots (src/common/kv_slots.h): the user's max is sl.size; a slot
    // is claimed while its state block is not lent to the expert cache ([qfn-bdec-lend]); lending off (PP, 1 slot,
    // FLASH_SS_LEND=0, no expert cache): every slot counts as claimed, so the pick is 2.0's
    // [dyn-slots-r1fix] (review L1) the bound slot is claimed too: ss_release sets its bit, but ec_tick never lends it while bound
    bool slot_claimed(int i) const { return W.empty() || i == cs || !W[0]->ss_lent(i); }
    int claimed_n() const {
        int a = 0;
        for (int i = 0; i < (int)sl.size(); i++) a += slot_claimed(i);
        return a;
    }
    // a claim costs the expert cache nothing on every rank (published every 64 launches by each worker: a heuristic)
    bool grow_free() const {
        const int a = claimed_n();
        for (Worker* w : W)
            if (w->ec_enabled() && w->ss_lending() && !slotp::grow_free_rank(w->ec_spare_pub_.load(), w->ec_ss_per_pub_.load(), a))
                return false;
        return true;
    }
    long long n_dgrow = 0, n_dreuse = 0, n_dqueue = 0, n_dfree = 0;  // slot picks by kind (qe_slot_counters)
    long long n_dwrite_us = 0, n_dwrite_max_us = 0;  // [dyn-slots-r2fix] (review L3) reuse archive writes on a request's path
    long long n_map_refused = 0;  // [dyn-slots-r3] lazy blocks no card could back (the start reused an idle slot or queued)
    // [dyn-slots-r3] slot y's lazy state block backed on every rank, or on none. true: backed (or not lazy)
    // [dyn-slots-r3fix] (review M2) two phases: every rank first says whether it could back the block (ss_can_back: free +
    // movable resident groups >= block + low mark, no side effects); only when all say yes do the ranks move groups and map. A
    // map that still fails (the estimate was off) is undone on every rank (slotp::back_all_or_none). (review L6) the refusal
    // line: the first one, then at most one per minute with the count since
    std::vector<double> map_refused_t;  // per slot: when its block was last refused (a retry waits FLASH_SLOT_MAP_RETRY_S, 2 s)
    double map_refused_log_t = -1e18;
    long long map_refused_logged = 0;
    bool back_slot(int y) {
        bool all = true;
        for (Worker* w : W) all = all && w->ss_backed(y);
        if (all) return true;
        static const double retry_ms = env_double("FLASH_SLOT_MAP_RETRY_S", 2.0) * 1e3;
        if ((int)map_refused_t.size() < (int)sl.size()) map_refused_t.assign(sl.size(), -1e18);
        if (now_ms() - map_refused_t[y] < retry_ms) return false;  // (refused a moment ago: no new check per start)
        const double t0 = now_ms();
        const long long mv0 = W[0]->ss_map_moved_.load();
        int phase = 0;
        const int bad = slotp::back_all_or_none(
            ng,
            [&](std::vector<char>& ok) { job = [&](int r) { ok[r] = W[r]->ss_can_back(y); }; run("back_slot"); },
            [&](std::vector<char>& ok) { job = [&](int r) { ok[r] = W[r]->ss_map(y); }; run("back_slot"); },
            [&] { job = [&](int r) { W[r]->ss_unmap(y); }; run("back_slot"); }, &phase);
        if (bad < 0) {  // (one line per block, at most once per slot and process)
            fprintf(stderr, "[qflash] slots: slot %d's state block backed on %d card%s (%.1f ms, %.0f MB of expert groups moved to host on GPU%d)\n", y,
                    ng, ng > 1 ? "s" : "", now_ms() - t0, (W[0]->ss_map_moved_.load() - mv0) / 1048576.0, W[0]->device());
            return true;
        }
        n_map_refused++;
        map_refused_t[y] = now_ms();
        if (map_refused_logged == 0 || now_ms() - map_refused_log_t >= 60e3) {
            char since[96] = "";
            if (map_refused_logged > 0) snprintf(since, sizeof since, "; %lld refusals since the last line", n_map_refused - map_refused_logged);
            fprintf(stderr, "[qflash] slots: grow refused on GPU%d (%s for slot %d's state block): an idle slot is reused, else the request "
                            "waits%s\n", W[bad]->device(), phase == 1 ? "no movable VRAM" : "the map failed after the moves, undone on every card", y, since);
            map_refused_log_t = now_ms();
            map_refused_logged = n_map_refused;
        }
        return false;
    }
    int a_peak = 1;
    bool dyn_serving = false;  // the load is done: the start-up calibration's starts are neither logged nor counted
    bool pick_scratch = false;  // [dyn-slots-r1fix] (review L2) acquire_slot for a steering capture's scratch run: not counted
    // [dyn-slots-r1fix] (review L2) requests refused NO_ROOM (the server queues and retries them): counted once per request
    std::unordered_set<uint64_t> q_keys;
    // acquire_slot's view of the slots (kv_slots.h scan): conversation, taken, claimed, protected, parked, idle, turns,
    // tokens, LRU tick, resident cache groups in a lent block
    std::vector<slotp::SlotView> slot_views(const std::vector<int>& protect, double now_s) const {
        std::vector<slotp::SlotView> v(sl.size());
        for (int i = 0; i < (int)sl.size(); i++) {
            const Slot& q = sl[i];
            slotp::SlotView& x = v[i];
            x.conv = q.conv != nullptr;
            x.active = q.active;
            x.claimed = slot_claimed(i);
            x.protect = std::find(protect.begin(), protect.end(), i) != protect.end();
            if (!x.claimed)
                for (Worker* w : W) x.res += i < 64 ? w->ss_res_pub_[i].load(std::memory_order_relaxed) : 0;
            for (Worker* w : W) x.backed = x.backed && w->ss_backed(i);  // [dyn-slots-r3]
            if (!q.conv) continue;
            x.parked = q.conv->parked;
            x.idle_s = q.idle_ms > 0 ? now_s - q.idle_ms / 1e3 : now_s - q.conv->t_used;
            x.turns = q.conv->turns;
            x.tokens = (long long)q.hist.size();
            x.used = rank_of(*q.conv).used;
        }
        return v;
    }
    // [dyn-slots-r2fix] (review M2) the bytes slot s's archive write still needs: rows [kv_n, hist) and its end state, page-
    // rounded as new_blob rounds them; in all and on the busiest card (the cards write in parallel)
    void write_need(int s, size_t& all, size_t& card) {
        all = card = 0;
        const Slot& q = sl[s];
        if (!q.conv) return;
        const int hn = (int)q.hist.size(), t0 = std::min(q.conv->kv_n, hn), b = q.base;
        std::vector<size_t> per(ng, 0);
        auto add = [&](const std::vector<size_t>& v) { for (int r = 0; r < ng; r++) per[r] += (v[r] + 4095) / 4096 * 4096; };
        if (hn > t0) add(sizes_of([&](int r, std::vector<Worker::Piece>& ps) { W[r]->kv_pieces_at(b, t0, hn, ps); }));
        if (!q.dirty && !end_is_now(s)) {
            add(sizes_of([&](int r, std::vector<Worker::Piece>& ps) { W[r]->state_sizes_of(s, true, ps); }));
            per[0] += dfl_room(hn);
        }
        for (size_t x : per) { all += x; card = std::max(card, x); }
    }
    // the bytes c's archive copy holds now (rows, end state, checkpoints: copy_bytes without the KV-in-RAM spare rule)
    static size_t copy_have(const Conv& c) {
        size_t n = 0;
        for (auto& g : c.segs) n += blob_bytes(*g);
        if (c.end) n += blob_bytes(*c.end);
        for (auto& x : c.ck) n += blob_bytes(*x);
        return n;
    }
    // (review M3) what a new prompt of n tokens writes into the archive with ROOM_REQUIRED soon after its start: its checkpoint
    // states (slotp::incoming_states) and, with KV in VRAM, its rows
    size_t incoming_bytes(int n) {
        size_t st = 0, rows = 0;
        for (size_t x : sizes_of([&](int r, std::vector<Worker::Piece>& ps) { W[r]->state_sizes_of(0, false, ps, ckpt_fp16_env() ? 0 : 1); })) st += (x + 4095) / 4096 * 4096;
        if (!ckpt_fp16_env()) st += dfl_room(n);
        if (!W[0]->kv_stream() && n > 0)
            for (size_t x : sizes_of([&](int r, std::vector<Worker::Piece>& ps) { W[r]->kv_pieces_at(0, 0, n, ps); })) rows += (x + 4095) / 4096 * 4096;
        return (size_t)slotp::incoming_states(n, ckpt_every, ckpt_keep, end_cut, ckpt_tail) * st + rows;
    }
    // (review M1) the largest archive write a new request's path takes for a reuse, per card: FLASH_DYN_WRITE_MB (default 256,
    // ~20K tokens with KV in RAM on Qwen4; < 0: no cap); a larger one grows instead and leaves later through pre_archive's chunks
    static long long write_cap() {
        static const long long c = env_int("FLASH_DYN_WRITE_MB", 256) < 0 ? -1 : (long long)env_int("FLASH_DYN_WRITE_MB", 256) << 20;
        return c;
    }
    // [dyn-slots-r1fix] (review M3) the idle-time archive of the idle conversation the next new one would reuse: while the
    // expert cache is short (a grow is not free), the LRU candidate without a whole archive copy is written (ROOM_NONE: nothing
    // else is evicted, a refused write leaves it as it is) and stays resident; acquire_slot / the reclaim then find it synced
    // and skip the write. The server's idle archiver (qe_archive_more) covers a fully idle server; this covers the gaps while
    // other sequences decode. FLASH_DYN_PREARCHIVE=0: off
    // [dyn-slots-r2fix] (review M1 / M2) in chunks, as qe_archive_more: FLASH_DYN_PREARCHIVE_MB per card (default 32) at most
    // every FLASH_DYN_PREARCHIVE_MS (default 30 ms), so a decode step or a request arriving meanwhile waits for one chunk (a few
    // ms), not the whole write (161 ms at 60K before). Candidates (slotp::prearch_pick): cold ones, and long ones (>= the warm
    // tokens) from half the warm time on, so a long conversation is synced before it turns cold. A new candidate is picked at
    // most once a second, and only when its copy survives (slotp::copy_fits: room for one more of its size, checked before)
    double pre_last = 0, pre_chunk_t = 0;
    int pre_slot = -1, pre_conv = -1;
    long long n_prearch = 0;
    void pre_archive() {
        static const bool dyn = env_int("FLASH_DYN_SLOTS", 1) != 0, on = env_int("FLASH_DYN_PREARCHIVE", 1) != 0;
        static const bool kvram = env_int("FLASH_DYN_KVRAM", 1) != 0;  // [dyn-slots-r2]
        static const double chunk_ms = env_double("FLASH_DYN_PREARCHIVE_MS", 30.0);
        static const long long chunk_b = (long long)std::max(1, env_int("FLASH_DYN_PREARCHIVE_MB", 32)) << 20;
        if (!dyn || !on || !dyn_serving || !budget || ppb || !pfs.empty() || W.empty() || (W[0]->kv_stream() && !kvram) || !W[0]->ec_enabled() ||
            !W[0]->ss_lending())
            return;
        const double t = now_ms();
        int s = pre_slot;
        if (s >= 0 && (s >= (int)sl.size() || !sl[s].conv || sl[s].conv->id != pre_conv || sl[s].synced || sl[s].active || sl[s].paused ||
                       sl[s].idle_ms <= 0))
            s = pre_slot = -1;  // (taken, finished or gone meanwhile)
        if (s >= 0 && t - pre_chunk_t < chunk_ms) return;
        if (s < 0 && t - pre_last < 1000.0) return;
        if (qe_hostmem::deficit() || qe_memp::holding()) return;  // (as qe_archive_more: no optional copies under host pressure)
        if (s < 0) {
            pre_last = t;
            int lent = 0;
            for (int i = 0; i < (int)sl.size(); i++) lent += !slot_claimed(i) && !sl[i].conv && !sl[i].active;
            if (!lent || grow_free()) return;  // a new conversation would grow: nothing to prepare
            static const double t_warm = env_double("FLASH_DYN_WARM_S", env_double("FLASH_EC_RECLAIM_SS_S", 10.0));
            static const long long warm_tok = env_int("FLASH_DYN_WARM_TOKENS", 4096);
            std::vector<slotp::SlotView> v = slot_views({}, t / 1e3);
            for (int i = 0; i < (int)sl.size(); i++)  // (whole copies and paused / un-released / short slots are not candidates)
                if (sl[i].synced || sl[i].paused || sl[i].idle_ms <= 0 || arch_skip(sl[i])) v[i].active = true;
            s = slotp::prearch_pick(v, t_warm, warm_tok);
            if (s < 0) return;
            size_t need = 0, need_card = 0;
            write_need(s, need, need_card);
            if (!slotp::copy_fits(aused(), copy_have(*sl[s].conv), need, 0, eff_budget())) return;  // (it would not survive: no write)
            pre_slot = s;
            pre_conv = sl[s].conv->id;
        }
        pre_chunk_t = t;
        Slot& q = sl[s];
        if (s == cs) drain();
        const int hn = (int)q.hist.size(), id = q.conv->id;
        bool ok = true, done = false;
        if (q.conv->kv_n < hn) {  // rows: one chunk of whole periods (as qe_archive_more)
            size_t per = 0;
            for (int r = 0; r < ng; r++) {
                std::vector<Worker::Piece> ps;
                W[r]->kv_pieces_at(0, 0, period, ps);
                per = std::max(per, bytes_of(ps));
            }
            const long long np2 = std::max<long long>(1, chunk_b / (long long)std::max<size_t>(per, 1));
            const int upto = (int)std::min<long long>(hn, ((long long)q.conv->kv_n / period + np2) * period);
            ok = sync(s, upto, false, ROOM_NONE);
        } else {  // the end state: the copy is whole
            ok = sync(s, 1 << 30, true, ROOM_NONE);
            done = ok;
        }
        if (!ok) pre_slot = -1;
        if (done) {
            pre_slot = -1;
            n_prearch++;
        }
        if ((log && done) || !ok)
            fprintf(stderr, "[qflash] slots: idle conversation %d (slot %d, %d tokens) %s in idle time\n", id, s, hn,
                    ok ? "archived" : "not archived (the archive cannot take it without evicting)");
    }
};
// [q4-d3-nan] the prefill batch every TP rank can take: the ranks' KV pools differ by a few periods ([q35-kvauto]), so
// their big-batch tails start at different rows and al_room() may say yes on one rank and no on another; batches are
// sized once for all ranks, so the smallest limit (pf_batch() of rank 0 alone let the other rank's CHECK abort)
// ctx_end ([q4-d3-nan-rev L4]): the absolute end of the coming batches when known (the prompt's region offset + its
// length, as prefill_batch's CHECK counts it); 0: the pool top (kv_top_), which bounds every region (ensure_region ->
// update_top runs before a prompt's first batch, and nothing in the prefill loops raises it)
static int pf_batch_all(const std::vector<Worker*>& W, long long ctx_end = 0) {
    int b = INT_MAX;
    for (Worker* w : W) b = std::min(b, w->pf_batch(ctx_end));
    return b;
}


// [qfn-pf-bgap] the engine's n-gram rows helper (next batch's rows during the current batch)
static void ra_make(FE* e) {
    if (e->ra) return;
    const HostTables* ht = &e->ht;
    e->ra.reset(new flash_ng::RowsAhead((size_t)H * 2, [ht](const std::vector<int>& w, int t, int mm, unsigned short* o,
                                                            const std::atomic<bool>* cancel) { ngram_rows(*ht, w, t, mm, (bf16*)o, cancel); }));
}
