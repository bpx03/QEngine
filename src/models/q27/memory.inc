// 27B engine (Engine: scheduler, slots, archive): VRAM marks, pool shrink / regrow, lazy slots. Lines 5476-5914 of engine.cpp before the q27 split.
// Holds: vram_marks, total_for, vram_tick, pool_shrink, move_prefix, pool_regrow, lazy_slots_want, ceiling_for, slots_backed, back_slot, give_back, dyn_pick, slot_counters, emergency_release.
// Piece of engine.cpp, included there at file scope in the old order; not a standalone file.
// ---------------------------------------------------------------- VRAM pressure (other processes take memory)

void Engine::vram_marks(size_t* low, size_t* target) const {
    // (marks for the default 1.5 GB reserve, scaled down with a smaller one: the steady free memory sits below it)
    const double sc = std::min(1.0, (double)reserve_min_ / 1.5e9);
    static const size_t low0 = (size_t)env_int("QE_VRAM_LOW_MB", 384) << 20, target0 = (size_t)env_int("QE_VRAM_TARGET_MB", 1024) << 20;
    *low = env_set("QE_VRAM_LOW_MB") ? low0 : std::max<size_t>((size_t)32 << 20, (size_t)(low0 * sc));
    *target = env_set("QE_VRAM_TARGET_MB") ? target0 : std::max<size_t>(*low + ((size_t)64 << 20), (size_t)(target0 * sc));
}

// the pool total that gives slot s room for need positions (its region at its floor next to everything else)
size_t Engine::total_for(int s, int need) const {
    const Seq& q = seqs_[s];
    const size_t want = units(min_cap(need) - q.split), have = units_of(q);
    return pool_tokens_ + (want > have ? want - have : 0) + 1024;
}

void Engine::vram_tick() {
    if (!vram_adapt_ || workers_.empty() || !workers_[0]->pool_vmm() || pool_tokens0_ == 0) return;
    static const double every = env_int("QE_VRAM_CHECK_MS", 200) / 1e3;
    const double now = vnow_s();
    if (now - vlast_ < every) return;
    vlast_ = now;
    // what other processes took on each card (their growth since the start, gpu_others.h): only that is given back,
    // and all of it comes back once they give it up
    size_t low = 0, target = 0;
    vram_marks(&low, &target);
    if (vwatch_.size() != workers_.size()) vwatch_.assign(workers_.size(), qe_gpu_others::Watch{});
    if (vfree0_.size() != workers_.size()) {
        vfree0_.assign(workers_.size(), 0);
        vfree0p_.assign(workers_.size(), 0);
        vfree0t_.assign(workers_.size(), now);
    }
    size_t need_tok = 0, back_bytes = SIZE_MAX;
    long long og_max = 0;
    bool back = pool_tokens_ < pool_tokens0_;
    for (size_t r = 0; r < workers_.size(); r++) {
        auto& w = workers_[r];
        const size_t f = w->free_mem(), stb = w->slot_token_bytes();
        const long long own = (long long)(w->weight_bytes + w->cache_bytes);
        // (NVML on demand below the low mark; while the pool is shrunk every 2 s for the way back, else every 10 s)
        const long long og = vwatch_[r].growth_lazy(f < low, pool_tokens_ < pool_tokens0_ ? 2.0 : 10.0, vnow_s, w->device, f, own,
                                                     384LL << 20, "[qengine]");
        og_max = std::max(og_max, og);
        // (the minimum free at the full pool over a 300 s window: one transient dip of our own does not lower the way
        // back's floor for good, review R5-L6)
        if (pool_tokens_ >= pool_tokens0_ && og <= (64LL << 20)) {  // (per card, review R6-L6)
            if (now - vfree0t_[r] > 300.0) { vfree0p_[r] = vfree0_[r]; vfree0_[r] = 0; vfree0t_[r] = now; }
            vfree0_[r] = vfree0_[r] ? std::min(vfree0_[r], f) : f;
        }
        const long long given = (long long)((pool_tokens0_ - pool_tokens_) * stb);  // what this card gave up so far
        // give back what the others took at most (review N-M3), so that the target is free again
        if (f < low && og > (128LL << 20) && given < og + (64LL << 20)) {
            const long long want = std::min<long long>((long long)(target - f), og + (64LL << 20) - given);
            if (want > 0) need_tok = std::max(need_tok, ((size_t)want + stb - 1) / stb);
        }
        // back: what was given up beyond what the others still hold plus the 64 MB a shrink gives on top (no regrow
        // right after a capped shrink, review R4-L5); all of it once they are down to 64 MB, while this card keeps the
        // low mark + 16 MB free, or what it had free at the full pool less 32 MB when that is lower (a lowered reserve,
        // the desktop card: the way back reaches the start size, review N-M4)
        const long long keep_given = og > (64LL << 20) ? og + (64LL << 20) : 0;
        long long floor_f = (long long)low + (16LL << 20);
        // (the steady minimum: this window's, and the previous window's until this one is 60 s old)
        size_t f0 = vfree0_[r];
        if (vfree0p_[r] && (now - vfree0t_[r] < 60.0 || !f0)) f0 = f0 ? std::min(f0, vfree0p_[r]) : vfree0p_[r];
        if (f0 > (32u << 20))
            floor_f = std::max((long long)low / 2, std::min(floor_f, (long long)f0 - (32LL << 20)));
        const long long b2 = std::min<long long>(given - keep_given, (long long)f - floor_f);
        if (b2 <= 0) back = false;
        else back_bytes = std::min(back_bytes, (size_t)b2);
    }
    if (need_tok) {
        if (now < vback_) return;  // (a shrink that freed nothing: backoff, review M3)
        // hysteresis: right after a regrow, a shrink needs the others to have grown since (review N-M6)
        if (now - vregrow_t_ < 5.0 && og_max <= vregrow_og_ + (64LL << 20)) return;
        const size_t floor_tok = std::min(pool_tokens_, (size_t)16384 + slack_);
        const size_t c = pool_tokens_ > need_tok + 1024 ? (pool_tokens_ - need_tok - 1024) / 1024 * 1024 : 0;
        if (pool_shrink(std::max(c, floor_tok))) vback_step_ = 0.2;
        else {
            vback_ = now + vback_step_;
            vback_step_ = std::min(10.0, vback_step_ * 2);
        }
        return;
    }
    vog_last_ = og_max;
    if (back && back_bytes != SIZE_MAX && pool_regrow(std::min(back_bytes, (size_t)512 << 20))) {
        vregrow_t_ = now;
        vregrow_og_ = og_max;
    }
}

// The pool cannot go below `keep` (computed first, with no side effects: review H3 / M3): the active regions, each
// decoding one with its growth floor (min_cap: no running out of room right after a shrink, H2), plus the referenced
// prefixes (relocatable). Then idle regions are trimmed, compacted, prefixes moved down, idle conversations archived.
bool Engine::pool_shrink(size_t ceil_tokens) {
    if (ceil_tokens >= pool_tokens_) return false;
    size_t keep = 0;  // what stays whatever is evicted
    for (size_t j = 0; j < seqs_.size(); j++) {
        const Seq& x = seqs_[j];
        if (!x.active || x.max_t <= 0) continue;
        const bool decoding = !x.paused && !pf_of(j);
        keep += decoding ? std::max(units_of(x), units(min_cap(std::min(x.pos + 2 * kMaxSpecK + 4, max_ctx_)) - x.split)) : units_of(x);
    }
    for (auto& p : pres_)
        if (p.refs > 0) keep += units(p.n);
    ceil_tokens = std::max(ceil_tokens, (keep + 1023) / 1024 * 1024);
    if (ceil_tokens + 1024 > pool_tokens_) return false;  // (nothing to free: no side effects, the caller backs off)
    QeWdSlow slow;  // (region moves and releases: the peers' waits are not a dead GPU)
    const double t0 = vnow_s();
    finish();
    const size_t p0 = pool_tokens_;
    for (size_t j = 0; j < seqs_.size(); j++) {  // idle conversations: trimmed to their contents
        Seq& x = seqs_[j];
        const int keepr = x.pos ? std::min(x.max_t, (x.pos + 2 * kMaxSpecK + 4 + 1023) / 1024 * 1024) : 0;
        if (!x.active && x.max_t > keepr) place(j, x.off, keepr);
    }
    auto top = [&] {
        size_t t = 0;
        for (const Seq& x : seqs_)
            if (x.max_t > 0) t = std::max(t, x.off + units_of(x));
        for (auto& p : pres_) t = std::max(t, p.off + units(p.n));
        return t;
    };
    // referenced prefixes past the ceiling move down into a gap (the slots reading them are re-pointed), so a pinned
    // system prompt at the pool top no longer blocks the shrink (review H3)
    auto relocate = [&] {
        for (size_t i = 0; i < pres_.size(); i++) {
            GpuPrefix& p = pres_[i];
            if (p.refs == 0 || p.off + units(p.n) <= ceil_tokens) continue;  // (unreferenced ones are dropped, N-L6)
            std::vector<std::pair<size_t, size_t>> used;
            used_intervals(used);
            used.erase(std::remove_if(used.begin(), used.end(), [&](const std::pair<size_t, size_t>& u) { return u.first == p.off; }), used.end());
            used.push_back({ceil_tokens, ceil_tokens});
            std::sort(used.begin(), used.end());
            size_t cur = 0;
            for (auto& u : used) {
                if (u.first >= cur + units(p.n) && cur + units(p.n) <= ceil_tokens && cur < p.off) { move_prefix(i, cur); break; }
                cur = std::max(cur, u.second);
            }
        }
    };
    compact();
    relocate();
    int evicted = 0;
    while (top() > ceil_tokens) {  // unused prefix regions, then idle conversations to the archive (active ones stay)
        if (drop_lru_prefix() || (evict_one(-1, {}) && ++evicted)) { compact(); relocate(); continue; }
        break;
    }
    const size_t nc = std::min(p0, (std::max(top(), ceil_tokens) + 1023) / 1024 * 1024);
    if (nc >= p0) return false;
    size_t freed = 0;
    for (auto& w : workers_) freed = std::max(freed, w->pool_release_above(nc * w->slot_token_bytes()));
    pool_tokens_ = nc;
    if (shrink_why_)  // [dyn-slots-r5] a slot's state takes the room
        fprintf(stderr, "[qengine] slots: KV pool %zu -> %zu tokens for %s (%.0f MB per card freed, %d idle conversation%s archived, "
                "%.0f ms)\n", p0, nc, shrink_why_, freed / 1048576.0, evicted, evicted == 1 ? "" : "s", (vnow_s() - t0) * 1e3);
    else
        fprintf(stderr, "[qengine] VRAM pressure: KV pool %zu -> %zu tokens (%.0f MB per card freed, %d idle conversation%s archived, "
                "%.0f ms); grows back once the memory is free\n", p0, nc, freed / 1048576.0, evicted, evicted == 1 ? "" : "s",
                (vnow_s() - t0) * 1e3);
    return true;
}

bool Engine::move_prefix(size_t i, size_t noff) {
    GpuPrefix& p = pres_.at(i);
    if (noff >= p.off) return false;
    const size_t n = units(p.n), from = p.off;
    pool_->run([&](int r) { workers_[r]->move_pool_bytes(noff, from, n); });
    p.off = noff;
    for (size_t j = 0; j < seqs_.size(); j++)
        if (seqs_[j].pre == (int)i)
            pool_->run([&](int r) {
                workers_[r]->set_prefix((int)j, p.off, p.n);
                workers_[r]->clear_graphs((int)j);
            });
    if (pool_log_) printf("pool: prefix of %d tokens moved %zu -> %zu (VRAM pressure)\n", p.n, from, noff), fflush(stdout);
    return true;
}

bool Engine::pool_regrow(size_t max_add_bytes) {
    size_t stb = 0;
    for (auto& w : workers_) stb = std::max(stb, w->slot_token_bytes());
    const size_t add = std::max<size_t>(1024, max_add_bytes / std::max<size_t>(stb, 1) / 1024 * 1024);
    const size_t nc = std::min(pool_tokens0_, pool_tokens_ + add);
    if (nc <= pool_tokens_) return false;
    QeWdSlow slow;
    for (auto& w : workers_)
        if (!w->pool_map_upto(nc * w->slot_token_bytes())) {  // out of memory again: back to the old ceiling
            for (auto& x : workers_) x->pool_release_above(pool_tokens_ * x->slot_token_bytes());
            return false;
        }
    fprintf(stderr, "[qengine] VRAM free again: KV pool %zu -> %zu tokens (start size %zu)\n", pool_tokens_, nc, pool_tokens0_);
    pool_tokens_ = nc;
    n_room_++;  // (paused slots try again, review N-M5)
    return true;
}

// up to need_tokens of pool (a request or a decoding sequence waits for it): as far as every card keeps the low mark
// free now, without the hold of vram_tick (H1 / H2)
bool Engine::pool_regrow_now(size_t need_tokens) {
    if (!vram_adapt_ || pool_tokens_ >= pool_tokens0_ || need_tokens <= pool_tokens_) return false;
    size_t low = 0, target = 0;
    vram_marks(&low, &target);
    size_t tok = std::min(pool_tokens0_, (need_tokens + 1023) / 1024 * 1024) - pool_tokens_;
    for (auto& w : workers_) {  // (down to the target, not the low mark that shrinks: no back and forth, review N-M6)
        const size_t f = w->free_mem(), stb = w->slot_token_bytes();
        tok = std::min(tok, f > target ? (f - target) / stb / 1024 * 1024 : 0);
    }
    if (tok < 1024 || !pool_regrow(tok * workers_[0]->slot_token_bytes())) return false;
    vregrow_t_ = vnow_s();
    vregrow_og_ = vog_last_;  // (review R4-L5: the hysteresis compares against the growth at this regrow)
    return true;
}

// ---------------------------------------------------------------- [dyn-slots-r5] dynamic slots (lazy slot state)
// [dyn-slots-r45fix] (review M2) the decision in one place: plan_slots makes it, dfl_init's memory check charges one slot by it
bool Engine::lazy_slots_want(int nslots) const {
#ifdef _WIN32
    const bool win = true;   // (device VMM under WDDM untested for the slot state: as the Qwen4 lazy blocks)
#else
    const bool win = false;
#endif
    bool vmm = true;
    for (auto& w : workers_) vmm = vmm && qe_vmm::supported(w->device);
    return nslots > 1 && vram_adapt_ && vmm && !win && env_int("QE_SLOT_LAZY", 1) != 0 &&
           env_int("QE_DYN_SLOTS", env_int("FLASH_DYN_SLOTS", 1)) != 0;
}
size_t Engine::ceiling_for(int nb) const {
    if (!lazy_slots_) return pool_tokens0_;
    size_t c = pool_start_tokens_;
    for (size_t r = 0; r < workers_.size(); r++) {  // (whole chunks of the start's mapping, minus nb - 1 slots' state)
        const Worker& w = *workers_[r];
        c = std::min(c, slotp::pool_ceiling_card(pool_start_end_[r], nb, w.slot_lazy_bytes(), w.pool_chunk(), w.slot_token_bytes()));
    }
    return c / 1024 * 1024;
}
int Engine::slots_backed() const {
    int n = 0;
    for (size_t i = 0; i < seqs_.size(); i++) n += workers_[0]->slot_backed((int)i);
    return n;
}
bool Engine::back_slot(int s, const char* why) {
    if (!lazy_slots_ || workers_[0]->slot_backed(s)) return true;
    auto refuse = [&](const char* what) {
        n_dmap_refused_++;
        if (vnow_s() - dmap_refused_log_t_ >= 60) {
            fprintf(stderr, "[qengine] slots: grow refused for slot %d (%s): an idle slot is reused, else the request waits (%lld refusals so "
                    "far)\n", s, what, n_dmap_refused_);
            dmap_refused_log_t_ = vnow_s();
        }
        return false;
    };
    if (!workers_[0]->pool_vmm()) return refuse("the KV pool is one allocation");
    const int nb = slots_backed();
    const size_t c = ceiling_for(nb + 1), floor = std::min(pool_start_tokens_, (size_t)32768 + slack_);
    if (c < floor) return refuse("the pool would drop below 32K tokens");
    const double t0 = vnow_s();
    const size_t p0 = pool_tokens_;
    finish();
    std::vector<char> ok(workers_.size(), 0);
    static const int fail_n = env_int("QE_TEST_SLOT_MAP_FAIL", 0);  // (tests: every fail_n-th grow refused after the pool shrank)
    static int tries = 0;
    // [dyn-slots-r45fix] (review L10) when every card already has the slot's state free next to its reserve, the map goes
    // first: a refused map then costs no compaction or eviction (and no regrow that could fail); the shrink follows
    bool map_first = pool_tokens_ > c && fail_n == 0;
    for (size_t r = 0; r < workers_.size() && map_first; r++)
        map_first = workers_[r]->free_mem() >= workers_[r]->slot_lazy_bytes() + reserve_min_;
    if (map_first) {
        pool_->run([&](int r) { ok[r] = workers_[r]->slot_map(s); });
        if (std::find(ok.begin(), ok.end(), 0) != ok.end()) {  // all cards or none (the pool is untouched)
            pool_->run([&](int r) { workers_[r]->slot_unmap(s); });
            return refuse("no card memory for its state");
        }
    }
    if (pool_tokens_ > c) {
        shrink_why_ = "a slot's state";
        const bool sh = pool_shrink(c);
        shrink_why_ = nullptr;
        if (!sh || pool_tokens_ > c) {
            if (map_first) pool_->run([&](int r) { workers_[r]->slot_unmap(s); });
            if (pool_tokens_ < p0) pool_regrow((p0 - pool_tokens_) * workers_[0]->slot_token_bytes() * 2);
            return refuse("the pool's top holds running conversations");
        }
    }
    const bool test_fail = !map_first && fail_n > 0 && ++tries % fail_n == 0;
    if (!map_first && !test_fail) pool_->run([&](int r) { ok[r] = workers_[r]->slot_map(s); });
    if (!map_first && (test_fail || std::find(ok.begin(), ok.end(), 0) != ok.end())) {  // all cards or none
        pool_->run([&](int r) { workers_[r]->slot_unmap(s); });
        if (pool_tokens_ < p0) pool_regrow((p0 - pool_tokens_) * workers_[0]->slot_token_bytes() * 2);
        return refuse(test_fail ? "test hook" : "no card memory for its state");
    }
    pool_tokens0_ = c;  // (VRAM pressure regrows up to here: the slot's state keeps its memory)
    const long long us = (long long)((vnow_s() - t0) * 1e6);
    n_dgrow_++;
    n_dmaps_++;
    dmap_us_ += us;
    dmap_max_us_ = std::max(dmap_max_us_, us);
    dmap_pool_mb_ += (long long)((p0 > pool_tokens_ ? p0 - pool_tokens_ : 0) * workers_[0]->slot_token_bytes() >> 20);
    dpeak_ = std::max(dpeak_, nb + 1);
    fprintf(stderr, "[qengine] slots: grow to %d of %zu (slot %d; %s; KV pool %zu -> %zu tokens, %.1f ms)\n", nb + 1, seqs_.size(), s, why, p0,
            pool_tokens_, us / 1e3);
    return true;
}
bool Engine::give_back(int keep) {
    if (!lazy_slots_) return false;
    int nb = slots_backed(), given = 0;
    const size_t p0 = pool_tokens_;
    std::string list;
    // [dyn-slots-r45fix] (review H1) slot 0 goes back too when it is empty and not selected (a lazy range since the fix; the
    // warm-up graphs use its fixed addresses, slot_map re-initialises it); never the selected slot or `keep`
    auto may = [&](int j) {
        const Seq& x = seqs_[j];
        bool rel = true;
        for (auto& w : workers_) rel = rel && w->slot_releasable(j);
        return slotp::give_back_may(j == keep, j == cur_, workers_[0]->slot_backed(j), rel,
                                    x.active || x.paused || x.pos > 0 || !x.seq.empty() || pf_of(j) || bg_.slot == j);
    };
    {   // (review L7) nothing in flight touches a slot whose state goes back (a batch it was dropped from included)
        bool any = false;
        for (int j = 0; j < (int)seqs_.size() && !any && nb > 1; j++) any = may(j);
        if (!any) return false;
        finish();
    }
    for (int j = (int)seqs_.size() - 1; j >= 0 && nb > 1; j--) {
        Seq& x = seqs_[j];
        if (!may(j)) continue;
        if (x.max_t > 0 || x.pre >= 0) {  // (an empty slot's region holds nothing)
            detach(j);
            place(j, x.off, 0);
        }
        pool_->run([&](int r) { workers_[r]->slot_unmap(j); });
        nb--, given++;
        n_dshrink_++;
        list += (list.empty() ? "" : ", ") + std::to_string(j);
    }
    if (!given) return false;
    pool_tokens0_ = ceiling_for(nb);
    if (pool_tokens_ < pool_tokens0_) pool_regrow((pool_tokens0_ - pool_tokens_) * workers_[0]->slot_token_bytes() * 2);
    fprintf(stderr, "[qengine] slots: back to %d of %zu (empty slot%s %s: state to the KV pool; pool %zu -> %zu tokens)\n", slots_backed(),
            seqs_.size(), given > 1 ? "s" : "", list.c_str(), p0, pool_tokens_);
    return pool_tokens_ > p0;
}
// a conversation that reuses nothing of its own (pick_slot after its own-state steps): src/common/kv_slots.h steps 1-6. A backed
// slot without a conversation is taken; a grow while the pool keeps every resident conversation (or every idle one is busy /
// warm / would be lost); else -1: 2.0's overwrite order among the backed slots (the cheapest context first)
int Engine::dyn_pick(int n, int k) {
    static const double warm_s = env_double("QE_DYN_WARM_S", 10.0);
    static const long long warm_tok = env_ll("QE_DYN_WARM_TOKENS", 4096);
    const int S = (int)seqs_.size(), nb = slots_backed();
    const double t = mono_s();
    std::vector<slotp::SlotView> v(S);
    size_t held = 0;
    for (int j = 0; j < S; j++) {
        const Seq& q = seqs_[j];
        slotp::SlotView& x = v[j];
        x.conv = q.pos > 0;
        x.active = q.active || pf_of(j);
        x.claimed = x.backed = workers_[0]->slot_backed(j);
        x.idle_s = q.last_s > 0 ? t - q.last_s : 1e9;
        x.turns = q.turns;
        x.tokens = q.pos;
        x.used = q.used;
        if (q.max_t > 0) held += units_of(q);
    }
    size_t held_keep = held;  // (review M3) what a grow's pool shrink cannot drop: prefixes nobody reads go first
    for (auto& p : pres_) {
        held += units(p.n);
        if (p.refs > 0) held_keep += units(p.n);
    }
    const slotp::Scan sc = slotp::scan(v, warm_s, warm_tok);
    const size_t want = units(std::min<size_t>((size_t)n + k + 4096, max_ctx_)), ceil1 = ceiling_for(nb + 1);
    slotp::In in;
    in.claimed = nb;
    in.max = S;
    in.claimed_free = sc.cfree >= 0;
    in.lent_free = sc.lfree >= 0;
    in.grow_free = sc.lfree >= 0 && slotp::grow_keeps_all(held, want, ceil1);
    in.idle_any = sc.v_any >= 0;
    in.idle_cold = sc.v_cold >= 0;
    if (sc.v_cold >= 0 && nb < S) {
        in.no_reuse = slotp::no_reuse_for(archive_budget_ > 0, false, true, false);
        // [dyn-slots-r45fix] (review L9) below the max the cold one leaves only when its copy survives in the archive (as R4 /
        // Flash: copy_fits); else the new conversation grows
        if (in.no_reuse == slotp::Why::NONE) {
            const Seq& q = seqs_[sc.v_cold];
            size_t need = 0;
            for (auto& w : workers_) need += w->archive_bytes(q.split, q.pos);
            if (!slotp::copy_fits(archive_used_, 0, need, 0, ram_budget())) in.no_reuse = slotp::Why::ARCHIVE_TIGHT;
        }
    }
    const slotp::Out d = slotp::decide(in);
    if (d.pick == slotp::Pick::TAKE_FREE) {
        n_dfree_++;
        return sc.cfree;
    }
    // [dyn-slots-r45fix] (review M3) every grow reason: only when the pool's ceiling with one more slot keeps every resident
    // conversation and the new one; else the grow's shrink would evict one (lost with the archive off): reuse / 2.0's order
    if (d.pick == slotp::Pick::GROW && slotp::grow_keeps_all(held_keep, want, ceil1)) {
        const char* why = d.why == slotp::Why::NOT_SHORT ? "the KV pool keeps every resident conversation" : slotp::why_text(d.why);
        if (back_slot(sc.lfree, why)) return sc.lfree;
    }
    if (d.pick == slotp::Pick::QUEUE) n_dqueue_++;
    else n_dreuse_++;
    return -1;
}
int Engine::slot_counters(long long* out, int n) const {
    const int nb = slots_backed();
    const long long v[] = {(long long)seqs_.size(), nb, std::max(dpeak_, nb), n_dgrow_, n_dreuse_, n_dfree_, n_dqueue_, n_dshrink_,
                           lazy_slots_ ? 1 : 0, n_dmaps_, dmap_us_, dmap_max_us_, 0, 0, 0, 0, n_dmaps_, dmap_us_, n_dmap_refused_,
                           dmap_pool_mb_};
    const int m = std::min<int>(n, (int)(sizeof v / sizeof v[0]));
    for (int i = 0; i < m; i++) out[i] = v[i];
    return m;
}

// a worker's out-of-memory while the engine thread waits for the step (no region moves now): the chunks past every
// region and prefix on that card go back; the pool's ceiling drops to that top on every card's view (the other cards
// keep their chunks mapped; vram_tick releases or regrows them later). Review M4
size_t Engine::emergency_release(int r, size_t need) {
    std::lock_guard<std::mutex> lk(vemerg_mu_);
    size_t t = 0;
    for (const Seq& x : seqs_)
        if (x.max_t > 0) t = std::max(t, x.off + units_of(x));
    for (auto& p : pres_) t = std::max(t, p.off + units(p.n));
    Worker& w = *workers_[r];
    // (only what the allocation needs, + 25 %, review N-L3; never into a region)
    const size_t need_tok = (need + need / 4) / std::max<size_t>(w.slot_token_bytes(), 1) + 1024;
    const size_t want = pool_tokens_ > need_tok ? (pool_tokens_ - need_tok) / 1024 * 1024 : 0;
    const size_t nc = std::max({(t + 1023) / 1024 * 1024, std::min(pool_tokens_, (size_t)16384 + slack_), want});
    if (nc >= pool_tokens_) return 0;
    const size_t freed = w.pool_release_above(nc * w.slot_token_bytes());
    if (freed) {
        pool_tokens_ = nc;
        fprintf(stderr, "[qengine] GPU%d out of memory while serving: KV pool tail released (%.0f MB, pool %zu tokens) for a %.0f MB "
                "allocation\n", w.device, freed / 1048576.0, nc, need / 1048576.0);
    }
    return freed;
}

