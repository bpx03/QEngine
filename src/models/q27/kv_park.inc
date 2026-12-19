// 27B engine (Engine: scheduler, slots, archive): pause and park. Lines 1336-1617 of engine.cpp before the q27 split.
// Holds: room_or_pause, pause_slot, unpause_slot, park, unpark, park_drop.
// Piece of engine.cpp, included there at file scope in the old order; not a standalone file.
// ---------------------------------------------------------------- preemption (pause / resume)
// Two or more conversations decoding in a pool too small for all of them: instead of squeezing
// regions step by step (a re-place per step) or ending one with its end token, one is paused:
// its KV and delta-net state go to a held archive in host memory, its region is freed and its
// steps return no tokens (the caller's stream stalls). It resumes where it stopped (same rows,
// same state, no prefill) once its region fits again without trimming a running sequence.
bool Engine::room_or_pause(int s, int need) {
    if (ensure_cap(s, need, {}, FLOOR)) return true;
    while (true) {
        // contenders: decoding sequences (prompts being prefilled were admitted with their room)
        int v = -1, others = 0;
        for (size_t j = 0; j < seqs_.size(); j++) {
            const Seq& x = seqs_[j];
            if (!x.active || x.paused || x.max_t <= 0 || pf_of(j)) continue;
            if ((int)j != s) others++;
            if (v < 0 || qe_pool::pauses_first(x.admit, seqs_[v].admit)) v = j;  // the most recently admitted, no prio order
        }
        if (others == 0 || v < 0 || !pause_slot(v)) break;  // alone (or not archivable): squeeze
        if (v == s) return false;
        if (ensure_cap(s, need, {}, FLOOR)) return true;
    }
    return ensure_cap(s, need);
}

bool Engine::pause_slot(int v) {
    finish();
    Seq& q = seqs_[v];
    if (q.paused || !q.active || q.pos <= q.split) return false;
    const int keep_cur = cur_;
    use_slot(v);
    archive_slot(v, true);
    KvArchive* arch = nullptr;
    for (auto& a : archives_)
        if (a.ram && a.sk == q.sk && a.n == q.pos && a.split == q.split &&
            std::equal(q.seq.begin(), q.seq.begin() + q.pos, a.toks.begin()))
            arch = &a;
    if (keep_cur >= 0 && keep_cur != v) use_slot(keep_cur);
    if (!arch) {
        if (pool_log_) printf("pool: slot %d (%d tokens) cannot be paused: no archive room\n", v, q.pos), fflush(stdout);
        return false;
    }
    arch->hold++;
    if (pool_log_)
        printf("pool: slot %d paused at %d tokens (prio %d), region [%zu +%d) freed\n", v, q.pos, q.prio, q.off, q.max_t),
            fflush(stdout);
    // the rows are gone: nothing may copy them (q.seq / q.pos describe the region's contents).
    // The slot's device tokens, drafts and lookup history live outside the pool and stay: it
    // resumes with the same step it would have taken (greedy replies equal an undisturbed run)
    paused_[v] = Paused{arch, q.pos, std::move(q.seq), (long long)(n_release_ + n_room_), ++tick_};  // (MSVC: no narrowing in {})
    q.seq.clear();
    q.pos = 0;
    place(v, q.off, 0);
    q.paused = true;
    q.rb_epoch = -1;
    n_pause_++;
    return true;
}

bool Engine::unpause_slot(int v) {
    Seq& q = seqs_[v];
    auto it = paused_.find(v);
    if (!q.paused || it == paused_.end()) return true;
    Paused& p = it->second;
    p.seen = n_release_ + n_room_;
    const int need = std::min(p.pos + 2 * (kMaxSpecK + 1) + 1, max_ctx_);
    // hysteresis: only when the room left keeps every running sequence's floor (min_cap) too, so
    // that none of them has to pause a conversation again right away. Idle conversations and
    // unread prefixes count as room (ensure_cap archives / drops them).
    {
        size_t held = 0, deficit = 0;
        for (size_t j = 0; j < seqs_.size(); j++) {
            const Seq& x = seqs_[j];
            if (!x.active || x.max_t <= 0) continue;
            held += units_of(x);
            if (!x.paused && !pf_of(j)) {
                const size_t fl = units(min_cap(std::min(x.pos + 2 * kMaxSpecK + 4, max_ctx_)) - x.split);
                if (fl > units_of(x)) deficit += fl - units_of(x);
            }
        }
        for (auto& pr : pres_)
            if (pr.refs > 0) held += units(pr.n);
        // a pool shrunk under VRAM pressure grows back first, as far as memory is free (review N-H1)
        if (held + deficit + units(min_cap(need) - q.split) > pool_tokens_ && pool_tokens_ < pool_tokens0_)
            pool_regrow_now(held + deficit + units(min_cap(need) - q.split));
        // (a pool shrunk under VRAM pressure keeps it paused: a VRAM wait, the reply's deadline applies, review R5-M2)
        // (a VRAM wait only when the shrink is what keeps it out: it would fit the pool at its start size; replies
        // worth more holding the room is a preemption wait without a deadline, review R6-L1)
        const size_t want = held + deficit + units(min_cap(need) - q.split);
        if (want > pool_tokens_) return q.vwait = pool_tokens_ < pool_tokens0_ && want <= pool_tokens0_, false;
    }
    if (!ensure_cap(v, need, {}, FREE)) return q.vwait = pool_tokens_ < pool_tokens0_, false;  // (room held by the shrink)
    finish();
    const int keep_cur = cur_;
    use_slot(v);
    KvArchive* a = p.arch;
    pool_->run([&](int r) {
        void* b = a->ram->at(r).get();
        workers_[r]->lsa_set_keep(a->n);  // the same conversation back into its own slot: its LSA index stays valid
        workers_[r]->archive_xfer(v, q.split, a->n, a->n, &b, kArchiveChunk, false, true);
        workers_[r]->lsa_set_keep(0);
    });
    if (keep_cur >= 0 && keep_cur != v) use_slot(keep_cur);
    a->hold--;
    a->used = ++tick_;
    a->last_s = mono_s();
    q.pos = p.pos;
    q.seq = std::move(p.seq);
    paused_.erase(it);
    q.paused = false;
    q.vwait = false;
    q.rb_epoch = -1;
    n_unpause_++;
    if (pool_log_) printf("pool: slot %d resumed at %d tokens in [%zu +%d)\n", v, q.pos, q.off, q.max_t), fflush(stdout);
    return true;
}

// ---------------------------------------------------------------- park / unpark ([q27-park-c])
// A request beyond the decode seats gets its first token from a prefill seat and is parked: the pause path's copy (KV rows
// and the recurrent state at pos to a held archive), its slot's sampling / penalty state and host fields to a record, and
// the slot released. unpark restores all of it into any free slot through start_begin's restore (its own slot without a
// copy while that still holds the rows) and skips the prefill: the next step starts from the same state, position and
// pending token as an unparked one (drafts start empty; they never change the tokens).
int Engine::park(int slot) {
    if (slot < 0 || slot >= (int)seqs_.size()) return -1;
    Seq& q = seqs_[slot];
    if (!q.active || q.paused || q.full || pf_of(slot) || q.constrained || q.banned || q.sk >= 0 || q.pos <= q.split ||
        workers_[0]->lsa_on())
        return -1;
    // (an attached conversation resumes only through its prefix's pinned host copy: held with it, review M2)
    const KvArchive* pre = nullptr;
    if (q.split > 0) {
        KvArchive probe;
        probe.split = q.split;
        probe.sk = q.sk;
        probe.toks.assign(q.seq.begin(), q.seq.begin() + q.split);
        if (!(pre = prefix_host(probe))) return -1;
    }
    // parked archives cannot be freed under host-memory pressure (held): at most half of the archive budget (review M5)
    {
        size_t held = 0, need = 0;
        for (auto& kv : parked_) held += kv.second.arch->total;
        for (auto& w : workers_) need += w->archive_bytes(q.split, q.pos);
        if (held + need > ram_budget() / 2) return -1;
    }
    finish();
    const int keep_cur = cur_;
    use_slot(slot);
    arch_nosubs_ = true;
    archive_slot(slot, true);
    arch_nosubs_ = false;
    KvArchive* arch = nullptr;
    for (auto& a : archives_)
        if (a.ram && a.sk == q.sk && a.n == q.pos && a.split == q.split &&
            std::equal(q.seq.begin(), q.seq.begin() + q.pos, a.toks.begin()))
            arch = &a;
    if (!arch) {
        if (keep_cur >= 0 && keep_cur != slot) use_slot(keep_cur);
        if (pool_log_) printf("pool: slot %d (%d tokens) cannot be parked: no archive room\n", slot, q.pos), fflush(stdout);
        return -1;
    }
    arch->hold++;
    if (pre) pre->hold++;
    ParkRec r;
    r.arch = arch;
    r.pre = pre;
    r.seq.assign(q.seq.begin(), q.seq.begin() + q.pos);
    r.pos = q.pos, r.pending = q.pending, r.last_tok = q.last_tok, r.plen = q.plen, r.hint = q.hint;
    r.end = q.end, r.rlim = q.rlim, r.prio = q.prio, r.affinity = q.affinity;
    r.pen = q.pen, r.no_lookup = q.no_lookup, r.want_drafts = q.want_drafts, r.no_ahead = q.no_ahead;
    r.dev.resize(workers_.size());
    const bool spec_ok = !q.stale && q.k_avail >= 0 && q.k_avail <= kMaxSpecK;
    if (spec_ok) r.k_avail = q.k_avail, r.k_blk = q.k_blk, r.spec.resize(workers_.size());
    pool_->run([&](int w) {
        r.dev[w].resize(workers_[w]->slot_small_bytes());
        workers_[w]->slot_small_save(slot, r.dev[w].data());
        if (spec_ok) {
            r.spec[w].resize(r.k_avail + 1);
            workers_[w]->spec_save(slot, r.spec[w].data(), r.k_avail + 1);
        }
    });
    if (keep_cur >= 0 && keep_cur != slot) use_slot(keep_cur);
    release(slot);  // (its rows stay as an idle conversation: a resume into this slot copies nothing)
    const int h = park_next_++;
    parked_[h] = std::move(r);
    n_park_++;
    if (pool_log_) printf("pool: slot %d parked at %d tokens (handle %d)\n", slot, parked_[h].pos, h), fflush(stdout);
    return h;
}

// -4: a resume whose held state did not serve is prefilled in pieces of QE_UNPARK_CHUNK rows (4096), one per call, so the
// other requests run between them (as Flash-Next, qfn_park_review M2); the caller calls again with the same handle
int Engine::unpark(int h, int k, int* extra) {
    *extra = -1;
    auto it = parked_.find(h);
    if (it == parked_.end()) return -2;
    ParkRec& r = it->second;
    auto done = [&](int slot, bool exact) {  // the reply goes on in `slot`
        Seq& q = seqs_[slot];
        q.end = r.end, q.rlim = r.rlim;
        r.arch->hold--;
        if (r.pre) r.pre->hold--;
        r.arch->used = ++tick_;
        r.arch->last_s = mono_s();
        if (pool_log_) printf("pool: handle %d resumed in slot %d at %d tokens%s\n", h, slot, r.pos, exact ? "" : " (prefilled)"),
            fflush(stdout);
        parked_.erase(it);
        n_unpark_++;
        return slot;
    };
    auto prefill_rest = [&](int slot) {  // one piece; then the first token
        static const int chunk = std::max(256, env_int("QE_UNPARK_CHUNK", 4096));
        if (!prefill_more_slot(slot, chunk)) return -4;
        r.pf_slot = -1;
        *extra = start_finish_slot(slot);
        return done(slot, false);
    };
    if (r.pf_slot >= 0) return prefill_rest(r.pf_slot);  // the next piece of a resume in progress
    if ((int)pfs_.size() >= kMaxPrefills) return -1;
    if (std::all_of(seqs_.begin(), seqs_.end(), [](const Seq& q) { return q.active; })) return -1;  // (no slot free now)
    // no room next to the running ones (and the paused ones, which resume first): no start_begin and its side effects
    // (undone step ahead, archiving, evictions) on every retry (review M3)
    if (!can_admit(it->second.pos + 2 * (kMaxSpecK + 1) + 1)) return -1;
    std::vector<int> ids = r.seq;
    ids.push_back(r.pending);
    // (unsteered, as it was parked: park refuses steered conversations; the caller's next selection is kept)
    const int sv = steer_vec_, sm = steer_mode_, sl = steer_lo_, sh = steer_hi_;
    const float ss = steer_scale_;
    set_steering(-1, 1.f, -1, -1, -1);
    resume_mode_ = true;
    static const bool test_miss = env_int("QE_TEST_UNPARK_MISS", 0) != 0;  // test: the held state does not serve
    no_reuse_ = test_miss;
    const int slot = start_begin(ids.data(), (int)ids.size(), k, r.affinity, r.hint, nullptr, 0, nullptr, 0);
    no_reuse_ = false;
    resume_mode_ = false;
    steer_vec_ = sv, steer_mode_ = sm, steer_lo_ = sl, steer_hi_ = sh, steer_scale_ = ss;
    if (slot < 0) return -1;
    PrefillState* pf = pf_of(slot);
    Seq& q = seqs_[slot];
    pool_->run([&](int w) { workers_[w]->slot_small_restore(slot, r.dev[w].data()); });
    q.plen = r.plen, q.hint = r.hint, q.prio = r.prio;
    q.pen = r.pen, q.no_lookup = r.no_lookup, q.want_drafts = r.want_drafts, q.no_ahead = r.no_ahead;
    const bool exact = pf && pf->i == r.pos;
    if (exact) {
        pfs_.erase(pfs_.begin() + (pf - pfs_.data()));
        q.pos = r.pos;
        q.seq = r.seq;
        q.last_tok = r.last_tok;
        q.pending = r.pending;
        if (r.k_avail >= 0 && r.spec.size() == workers_.size() && r.spec[0].size() == (size_t)r.k_avail + 1 &&
            r.spec[0][0] == r.pending) {
            // exact: the pending token, its drafts and the position as parked (review M1), no resync
            pool_->run([&](int w) { workers_[w]->spec_restore(slot, r.pos, r.spec[w].data(), r.k_avail + 1); });
            q.k_avail = r.k_avail, q.k_blk = r.k_blk;
            q.stale = false;
        } else {
            q.k_avail = 0, q.k_blk = false;
            q.stale = true;  // the next step writes the pending token and position to the cards (resync)
        }
        lk_slot_ = -1;
        lkb_inval(slot);
        last_reused_ = r.pos;
    } else {
        // the held state did not serve (never expected: the archive is held): the pending token's row is prefilled
        fprintf(stderr, "[qengine] unpark: slot %d resumed from %d of %d rows: the rest is prefilled\n", slot,
                pf ? pf->i : -1, r.pos);
        r.pf_slot = slot;
        return prefill_rest(slot);
    }
    return done(slot, true);
}

void Engine::park_drop(int h) {
    auto it = parked_.find(h);
    if (it == parked_.end()) return;
    const int s = it->second.pf_slot;  // a resume in progress (unpark -4): its slot goes too
    it->second.arch->hold--;
    if (it->second.pre) it->second.pre->hold--;
    parked_.erase(it);
    if (s >= 0) release(s);
}

