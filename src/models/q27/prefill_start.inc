// 27B engine (Engine: scheduler, slots, archive): slot choice and prompt start. Lines 3840-4596 of engine.cpp before the q27 split.
// Holds: pick_slot, observe / observe_time, next_k, start / start_mm, image table, start_begin (cached-part source, slot layout, room, cached-part restore), prefill_more, start_finish.
// Piece of engine.cpp, included there at file scope in the old order; not a standalone file.
// Slot choice: (1) a slot whose live state the prompt extends, (2) the slot with the longest
// reusable snapshot, unless that would overwrite a different conversation's much longer cache,
// (3) the slot that last served the same conversation key, (4) an empty slot (largest first),
// else the slot with the least cached context (prefixes held by other slots are copied over). Slots must have room for the prompt plus a reasonable answer.
int Engine::pick_slot(const int* ids, int n, int k, unsigned long long affinity) {
    // any idle slot fits: regions grow on demand (the pool decides what is evicted). [dyn-slots-r5] lazy: a backed slot only
    // (an unbacked one is taken only by dyn_pick's grow)
    auto fits = [&](const Seq& q, int) {
        return !q.active && n + k + 1 <= max_ctx_ && (!lazy_slots_ || workers_[0]->slot_backed((int)(&q - seqs_.data())));
    };
    pick_own_ = true;  // (steps 1-3: the conversation's own slot)
    const long long sk = steer_key();  // cached states of another steering key are not reusable
    int best = -1;
    for (int i = 0; i < (int)seqs_.size(); i++) {
        const Seq& q = seqs_[i];
        if (q.sk == sk && q.pos > 0 && q.pos < n && fits(q, 0) && lcp_of(q.seq, ids, n) == q.pos &&
            (best < 0 || q.pos > seqs_[best].pos))
            best = i;
    }
    if (best >= 0) return best;
    int best_r = 0;
    for (int i = 0; i < (int)seqs_.size(); i++) {
        const Seq& q = seqs_[i];
        if (!fits(q, 0)) continue;
        const bool same = (affinity && q.affinity == affinity) || q.affinity == 0;
        const int kv_ok = lcpk(q.seq, q.sk, sk, ids, n);
        for (auto& sn : snaps_)
            if (sn.slot == i && sn.sk == sk && sn.pos <= kv_ok && sn.pos < n && sn.pos > best_r &&
                sn.pos >= 256 && (same || 2 * sn.pos >= q.pos) && lcp_of(sn.toks, ids, n) >= sn.pos) {
                best_r = sn.pos;
                best = i;
            }
    }
    if (best >= 0) return best;
    if (lazy_slots_) {  // [dyn-slots-r5] its key's last slot as below, else the dynamic-slot rule, else the overwrite order below
        if (affinity)
            for (int i = 0; i < (int)seqs_.size(); i++)
                if (seqs_[i].affinity == affinity && fits(seqs_[i], 0) && (best < 0 || seqs_[i].used > seqs_[best].used)) best = i;
        if (best >= 0) return best;
        pick_own_ = false;
        const int d = dyn_pick(n, k);
        if (d >= 0) return d;
    }
    pick_own_ = false;
    for (int extra : {4096, 0}) {
        if (affinity)
            for (int i = 0; i < (int)seqs_.size(); i++)
                if (seqs_[i].affinity == affinity && fits(seqs_[i], extra) &&
                    (best < 0 || seqs_[i].used > seqs_[best].used))
                    best = i;
        if (best >= 0) return best;
        for (int i = 0; i < (int)seqs_.size(); i++)
            if (seqs_[i].used == 0 && fits(seqs_[i], extra) &&
                (best < 0 || seqs_[i].max_t > seqs_[best].max_t))
                best = i;
        if (best >= 0) return best;
        // overwrite the slot whose cached context is cheapest to lose (fewest tokens; ties: least
        // recently used; no prio order, user decision 2026-11-12), so e.g. a waiting agent's long
        // context survives short parallel ones
        for (int i = 0; i < (int)seqs_.size(); i++) {
            const Seq &q = seqs_[i];
            if (!fits(q, extra)) continue;
            const Seq* b = best < 0 ? nullptr : &seqs_[best];
            if (!b || qe_pool::overwrite_first(q.pos, q.used, b->pos, b->used))
                best = i;
        }
        if (best >= 0) return best;
    }
    if (lazy_slots_) return -1;  // [dyn-slots-r5] every backed slot runs and no slot could be backed: the request waits
    CHECK(false, "prompt of %d tokens does not fit any slot", n);
    return 0;
}

void Engine::observe(int kv, int a) {
    if (adapt_ == 2 && kv > 0) {  // all drafts accepted -> longer, early rejection -> shorter
        if (a == kv) k_heur_ = std::min(k_heur_ + 1, k_);
        else if (a + 2 <= kv) k_heur_ = std::max(k_heur_ - 1, 2);
        return;
    }
    // depth i is tried only if drafts 1..i-1 were accepted; only tried depths decay, so the
    // estimates of depths not explored lately stay at their last value instead of the prior
    for (int i = 1; i <= kv; i++) {
        acc_num_[i] *= 0.95;
        acc_den_[i] *= 0.95;
        if (i <= a) {
            acc_num_[i] += 1;
            acc_den_[i] += 1;
        } else {
            acc_den_[i] += 1;
            break;
        }
    }
}

void Engine::observe_time(int buf) {
    float ms = 0.f;
    if (cudaEventElapsedTime(&ms, tstart_[buf], emit_ev_[buf]) != cudaSuccess || ms <= 0.f) {
        cudaGetLastError();
        return;
    }
    const double x = buf_kv_[buf], y = ms, d = 0.97;
    // a step whose graph was being captured includes host time: skip it (and other outliers)
    if (buf_captured_[buf]) return;
    double c0 = cost0_, c1 = cost1_;
    if (rs_[0] > 8) {
        const double mx = rs_[1] / rs_[0], my = rs_[3] / rs_[0], var = rs_[2] / rs_[0] - mx * mx;
        if (var > 0.25) c1 = std::min(3.0, std::max(0.2, (rs_[4] / rs_[0] - mx * my) / var));
        c0 = std::max(1.0, my - c1 * mx);
    }
    if (y > 2.0 * (c0 + c1 * x) + 2.0) return;
    for (auto& v : rs_) v *= d;
    rs_[0] += 1; rs_[1] += x; rs_[2] += x * x; rs_[3] += y; rs_[4] += x * y;
}

int Engine::next_k() {
    if (!adapt_ || k_ <= 1) return k_;
    if (adapt_ == 2) return std::min(std::max(k_heur_, 1), k_);
    double c0 = cost0_, c1 = cost1_;
    if (rs_[0] > 8) {  // the measured step-time model (the fixed cost0_ / cost1_ only until 9 samples)
        const double mx = rs_[1] / rs_[0], my = rs_[3] / rs_[0];
        const double var = rs_[2] / rs_[0] - mx * mx;
        if (var > 0.25) c1 = std::min(3.0, std::max(0.2, (rs_[4] / rs_[0] - mx * my) / var));
        c0 = std::max(1.0, my - c1 * mx);
    }
    double best = 0, prod = 1, e = 1;
    int bk = 1;
    for (int k = 1; k <= k_; k++) {
        // prior: optimistic, slowly decaying with depth, so unexplored depths get tried
        const double prior = 0.9 * pow(0.97, k - 1), w0 = 3.0;
        prod *= (acc_num_[k] + w0 * prior) / (acc_den_[k] + w0);
        e += prod;
        const double score = e / (c0 + c1 * k);
        if (score > best) {
            best = score;
            bk = k;
        }
    }
    return bk;
}

int Engine::start(const int* ids, int n, int k, unsigned long long affinity, int hint) {
    return start_mm(ids, n, k, affinity, hint, nullptr, 0, nullptr, 0);
}

int Engine::start_mm(const int* ids, int n, int k, unsigned long long affinity, int hint,
                     const bf16* img, int img_rows, const int* rope3, int delta) {
    if (start_begin(ids, n, k, affinity, hint, img, img_rows, rope3, delta) < 0) return -1;
    while (!prefill_more(INT_MAX)) {
    }
    return start_finish();
}

// [kb-q27-imgtab] the first gap of img_rows rows of the image table the prefills in flight leave
size_t Engine::img_range(int img_rows, size_t* keep) const {
    std::vector<std::pair<size_t, size_t>> used;
    for (auto& o : pfs_)
        if (o.img_n > 0) used.push_back({(size_t)o.img_base, (size_t)o.img_base + o.img_n});
    std::sort(used.begin(), used.end());
    size_t base = 0;
    for (auto& [a, b] : used) {
        if (base + img_rows <= a) break;
        base = std::max(base, b);
    }
    *keep = 0;  // rows of the table in use by the others
    for (auto& u : used) *keep = std::max(*keep, u.second);
    return base;
}

bool Engine::grow_img_table(size_t cap, size_t keep) {
    bf16* t = nullptr;
    const cudaError_t err = cudaHostAlloc(&t, cap * cfg_.hidden * 2, cudaHostAllocMapped | cudaHostAllocPortable);
    if (err != cudaSuccess) {
        cudaGetLastError();  // (reset the last-error state of the failed call)
        fprintf(stderr, "[qengine] image table: pinning %.1f MB failed: %s\n", cap * cfg_.hidden * 2 / 1e6,
                cudaGetErrorString(err));
        return false;
    }
    if (img_table_ && keep) memcpy(t, img_table_, keep * cfg_.hidden * 2);
    bf16* old = img_table_;
    img_table_ = t;
    img_cap_ = cap;
    pool_->run([&](int r) {
        CUDA_CHECK(cudaSetDevice(workers_[r]->device));
        set_image_table(img_table_);
        set_image_table_spec(img_table_);
    });
    // (after the switch, and once nothing queued on the cards can still read the old table: chunks of the other
    // prefill read the copy; only when the table grows)
    if (old) {
        pool_->run([&](int r) {
            CUDA_CHECK(cudaSetDevice(workers_[r]->device));
            CUDA_CHECK(cudaDeviceSynchronize());
        });
        CUDA_CHECK(cudaFreeHost(old));
    }
    return true;
}

// Prompt prefill in three parts so that a server can run decode steps of other sequences
// between its chunks: start_begin (slot, prompt cache, chunk plan), prefill_more (next chunks),
// start_finish (first token). Returns the slot, -1 if the pool cannot hold the prompt.
int Engine::start_begin(const int* ids, int n, int k, unsigned long long affinity, int hint,
                        const bf16* img, int img_rows, const int* rope3, int delta) {
    // a batched step queued ahead for the running sequences stays: it finishes before this
    // prompt's chunks on the same streams and the next step_batch returns its tokens
    finish_single();
    CHECK((int)pfs_.size() < kMaxPrefills, "start_begin: %zu prefills already in progress", pfs_.size());
    {
        int cnt = 0;
        for (int i = 0; i < n; i++) cnt += ids[i] >= kImgToken;
        CHECK(cnt == img_rows && (!cnt || (img && rope3)), "image rows %d, embeddings %d", cnt,
              img_rows);
    }
    CHECK(k >= 0 && k <= kMaxSpecK, "k=%d (max %d)", k, kMaxSpecK);
    CHECK(n >= 1, "empty prompt");
    if (img_rows > 0) {  // [kb-q27-imgtab] (q27-engine-small review L2): a failed pin fails this start, not the process
        size_t keep = 0;
        const size_t need = img_range(img_rows, &keep) + img_rows;
        if (need > img_cap_ && !grow_img_table(std::max<size_t>(need, 2 * img_cap_), keep) &&
            !grow_img_table(need, keep)) {
            fprintf(stderr, "[qengine] image prompt refused: no pinned host memory for its %d image rows (%.1f MB)\n",
                    img_rows, need * cfg_.hidden * 2 / 1e6);
            return -1;
        }
    }
    if (!has_mtp()) k = 0;
    k_ = k;
    last_copied_ = 0;
    last_from_archive_ = false;
    std::vector<char> was_active(seqs_.size());  // (restored when the start fails for room: review comm F3)
    for (size_t i = 0; i < seqs_.size(); i++) was_active[i] = seqs_[i].active;
    if (!concurrent_)
        for (auto& q : seqs_) q.active = false;
    const int kstart = next_k();  // drafts produced at the end of the prompt
    // QE_TIMING=1: one line per start with the time of each phase (slot choice, archiving the
    // slot's previous context, pool room, cache search, restore copy)
    static const bool timing = env_int("QE_TIMING", 0);
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    const auto t0 = now();
    const long long sk = steer_key();  // this request's steering (set_steering): its cached states only
    const int slot = pick_slot(ids, n, k, affinity);
    if (slot < 0) {  // [dyn-slots-r5] (lazy slots: none free and none could be backed) the server retries
        if (!concurrent_)
            for (size_t i = 0; i < seqs_.size(); i++) seqs_[i].active = was_active[i];
        return -1;
    }
    if (pf_of(slot)) {  // never expected (release drops an abandoned prompt): its stale prompt must not serve this one
        fprintf(stderr, "[qengine] BUG: slot %d still had a prompt in flight at a new start: dropped\n", slot);
        pfs_.erase(pfs_.begin() + (pf_of(slot) - pfs_.data()));
        seqs_[slot].seq.clear();
        seqs_[slot].pos = 0;
    }
    finish_for(slot);
    const int prev_cur = cur_;
    if (slot != cur_) use_slot(slot);
    const auto t1 = now();
    const int victim = seqs_[slot].pos;
    const int old_plen = seqs_[slot].plen;  // (the slot's last prompt: demote_spent keeps a repeat's resume state)
    {
        // the prompt leaves the slot's content: archive it first. Not when it leaves only inside the reply of the slot's
        // own last prompt (the next turn of the conversation whose client sent another assistant text, or dropped the
        // reasoning): the rows up to there stay in the slot and the prompt-end state is a snapshot, so the copy (the whole
        // conversation, ~45 ms per turn at 5K rows on 2 cards) would only keep the old reply's rows.
        // QE_ARCH_REPLY=0: archive in that case too, as before
        static const bool skip_reply = env_int("QE_ARCH_REPLY", 1) != 0;
        const Seq& v = seqs_[slot];
        const int l = lcpk(v.seq, v.sk, sk, ids, n);
        // (same steering key; review M1: an identical prompt of another conversation that took this slot loses at most
        // that conversation's reply rows, which its next turn recomputes from the shared prompt-end state)
        const bool own = v.sk == sk;
        if (l < v.pos && !(skip_reply && own && v.plen > 1 && l >= v.plen - 1 && v.pos > v.plen)) archive_slot(slot);
    }
    const auto t2 = now();
    for (auto& w : workers_) w->set_sampling(samp_, samp_on_);
    Seq& q = seqs_[slot];
    q.pen = q.no_lookup = false;  // per reply (set_penalty / set_no_lookup after this start)
    if (q.sk != sk) {  // another key: the old content is archived (above) and not reused
        if (workers_[0]->lsa_on() && workers_[0]->lsa_owner() == slot) {  // LSA: the index waits for its key's tokens
            lsa_toks_ = q.seq;
            lsa_sk_ = q.sk;
            for (auto& w : workers_) w->lsa_detach();
        }
        q.pos = 0;
        q.seq.clear();
        q.sk = sk;
    }
    steer_slot(slot);  // the slot's device steering = its conversation's key (stream-ordered, no graph change)
    const unsigned long long prev_aff = q.affinity;
    q.hint = hint;
    q.plen = n;
    q.turns = pick_own_ && victim > 0 ? std::max(1, q.turns) + 1 : 1;  // [dyn-slots-r5] (its own slot again: it came back)
    q.used = ++tick_;
    q.last_s = mono_s();
    q.affinity = affinity;
    q.active = true;
    q.admit = ++tick_;
    q.stale = false;
    q.end = 0;
    q.rlim = 0;
    q.want_drafts = q.no_ahead = false;
    q.drafts.clear();
    q.rb_epoch = -1;
    epoch_++;

    // Prompt cache: the slot's KV caches hold q.seq at positions [0, q.pos). Resume from the
    // live state if the prompt extends it, else from the longest snapshot of this slot still
    // consistent with both the prompt and the KV contents; at least one prompt token is always
    // recomputed for logits.
    const int kv_ok = no_reuse_ ? 0 : lcp_of(q.seq, ids, n);
    int from = 0;
    // slots holding a prefix of the prompt keep their rows while room is made (unless a pinned
    // prefix / archive in host memory covers about as much of it)
    std::vector<int> protect;
    {
        const int covered = archive_coverage(ids, n);
        for (size_t y = 0; y < seqs_.size(); y++)
            if ((int)y != slot && lcpk(seqs_[y].seq, seqs_[y].sk, sk, ids, n) >= std::max(256, covered + 4096)) protect.push_back(y);
    }
    const int need = std::min(n + 2 * kMaxSpecK + 4, max_ctx_);
    pool_->run([&](int r) { workers_[r]->set_rope_delta(delta); });
    // ---- the source of the prompt's cached part (decided before the room is made: the slot's
    // layout - attached to a shared prefix or not - depends on it)
    enum { LIVE, SNAP, OTHER, ATTACH, ARCH, NONE } mode = NONE;
    Snapshot* best = nullptr;
    // cost: 0 this slot / a shared prefix (no copy), 1 other slot, 2 archive in memory, 3 disk
    int best_src = -1, best_pos = 0, best_cost = 0, best_sub = -1, pre = -1;
    KvArchive* best_arch = nullptr;
    const KvArchive* host_pre = nullptr;  // pinned host copy of the archive's prefix rows
    // the archives restored from stay until the copy is done: materialize_prefix / ensure_cap
    // may evict other slots, whose archiving makes room by dropping (or superseding) archives
    struct Hold {
        const KvArchive* a[2] = {nullptr, nullptr};
        void add(const KvArchive* x) { x->hold++; (a[0] ? a[1] : a[0]) = x; }
        ~Hold() { for (auto x : a) if (x) x->hold--; }
    } held;
    const char* src = "live";
    const auto t3 = now();
    if (kv_ok == q.pos && q.pos > 0 && q.pos < n) {
        from = q.pos;
        mode = LIVE;
        // The state at the live end (prompt + reply) before this turn extends it: a fork of the
        // conversation (Claude Code's subagent-progress summary: the same history plus a short
        // question, arriving right after the reply) or the conversation's own next turn when
        // the fork took this slot first resumes from here instead of recomputing the reply.
        if (!resume_mode_) take_snapshot(ids, from, 1);  // kept like a prompt end (the conversation's next turn)
    } else if (!no_reuse_) {
        // Longest snapshot (of any slot) of a prefix of the prompt whose KV entries some slot
        // still holds: this slot itself (no copy), or another one (KV prefix copied over, e.g.
        // parallel subagents sharing the system prompt and tools); else an archive.
        auto consider = [&](int pos, int cost, Snapshot* sn, int src, KvArchive* ar, int sub = -1) {
            if (pos <= 0 || pos >= n) return;
            if (pos < best_pos || (pos == best_pos && cost >= best_cost && (best || best_arch))) return;
            best_pos = pos; best_cost = cost; best = sn; best_src = src; best_arch = ar; best_sub = sub;
        };
        auto arch_cost = [&](const KvArchive& a) { return a.pinned && share_prefix_ ? 0 : a.ram ? 2 : 3; };
        for (auto& sn : snaps_) {
            if (sn.sk != sk || sn.pos >= n || lcp_of(sn.toks, ids, n) < sn.pos) continue;
            // this slot's rows (unless they end inside its shared prefix: see the ARCH case)
            if (sn.pos <= kv_ok && sn.pos >= q.split) { consider(sn.pos, 0, &sn, slot, nullptr); continue; }
            int y0 = -1;
            for (int y = 0; y < (int)seqs_.size() && y0 < 0; y++)
                if (y != slot && seqs_[y].sk == sk && seqs_[y].pos >= sn.pos && lcp_of(seqs_[y].seq, ids, n) >= sn.pos) y0 = y;
            if (y0 >= 0) { consider(sn.pos, 1, &sn, y0, nullptr); continue; }
            for (auto& a : archives_)
                if (a.sk == sk && a.n >= sn.pos && (!a.split || prefix_host(a)) && lcp_of(a.toks, ids, n) >= sn.pos)
                    consider(sn.pos, a.ram ? 2 : 3, &sn, -1, &a);
        }
        for (auto& a : archives_) {  // the archive's own state at its end, or a checkpoint in it
            if (a.sk != sk || (a.split && !prefix_host(a))) continue;
            const int l = lcp_of(a.toks, ids, n), c = arch_cost(a);
            if (a.n < n && l >= a.n) consider(a.n, c, nullptr, -1, &a);
            else
                for (size_t si = 0; si < a.subs.size(); si++)
                    if (a.subs[si] <= l) consider(a.subs[si], c, nullptr, -1, &a, si);
        }
        if (best_arch && !archive_load(*best_arch)) {  // unreadable file: forget it, recompute
            for (auto it = archives_.begin(); it != archives_.end(); ++it)
                if (&*it == best_arch) { drop_archive(it); break; }
            best = nullptr;
            best_arch = nullptr;
        }
        if (best_arch) {
            from = best_pos;
            best_arch->used = ++tick_;
            // [q27-park-arch] the next turn of the archived conversation that replaced its last reply (a client that sends
            // another assistant text, or drops the reasoning): past this start the slot holds everything of the archive but
            // that reply's rows, and the slot's own archive later carries the prompt-end state. The old one goes first
            // when room is needed instead of being refreshed: with more conversations than the budget holds, refreshing
            // it pushed out the archive of a conversation that comes back next (64 sessions on 32 slots: 1.4K old
            // tokens recomputed per turn). Only the eviction order changes. QE_ARCH_DEMOTE=0: refresh as before
            static const bool demote = env_int("QE_ARCH_DEMOTE", 1) != 0;
            const int al = lcp_of(best_arch->toks, ids, n);
            if (demote && !best_arch->pinned && best_arch->plen > 1 && best_arch->n > best_arch->plen &&
                al >= best_arch->plen - 1 && al < best_arch->n)
                best_arch->last_s = 0;
            else if (2 * best_pos >= best_arch->n) best_arch->last_s = mono_s();  // (not a short shared prefix of another conversation)
            held.add(best_arch);
            if (best_arch->pinned && share_prefix_ && !best && best_sub < 0) {
                // the whole prefix: attach to its shared region (materialized if needed)
                pre = materialize_prefix(*best_arch, protect);
                mode = pre >= 0 ? ATTACH : ARCH;
            } else {
                mode = ARCH;
                if (best_arch->split) {
                    host_pre = prefix_host(*best_arch);
                    held.add(host_pre);
                    // attach only if the prompt resumes at or past the prefix end: a slot
                    // attached to a prefix longer than its restored part would read the prefix's
                    // rows past `from` and write keys below split at negative own rows; else
                    // the prefix rows [0, from) are copied into the own region (below)
                    pre = share_prefix_ && from >= host_pre->n ? materialize_prefix(*host_pre, protect) : -1;
                }
            }
        } else if (best) {
            from = best_pos;
            mode = best_src == slot ? SNAP : OTHER;
        }
    }
    // ---- the slot's layout for the new content. Its old tokens are forgotten now (they were
    // archived above): until the prefill ends, q.seq / q.pos describe only the rows restored
    // below, so no other request copies rows that are being overwritten.
    // a background archive of this slot still copying its old rows: complete it before they
    // are rewritten (archive_slot above only runs when the prompt does not extend the slot,
    // e.g. not for a retry of the identical prompt, whose restore may change the layout)
    if (mode != LIVE && bg_.slot == slot) bg_finish(true);
    // LSA: the index belongs to a conversation (its tokens and steering key), not to a slot. The owner's slot getting
    // other content detaches it (the tokens kept); a request of the same key that repeats at least half of the
    // detached tokens and one complete block (the conversation coming back, in any slot) takes it again, valid up to
    // the common prefix. lsa_keep: how far the index stays valid for this request
    // Decided here, while q.seq still holds the slot's tokens; applied after the layout step and the room check (a
    // shared prefix attached or dropped by the layout would wipe an attached index; a prompt without room keeps the
    // index waiting with its tokens and counts untouched). The owner's own index waits too in between (host only).
    int lsa_keep = 0, lsa_re = -1;  // lsa_re: the reattach's keep (-1: none)
    bool lsa_own = false;           // the owner's slot itself (a new turn): no "returning conversation" line
    if (workers_[0]->lsa_on()) {
        if (workers_[0]->lsa_owner() == slot) {  // the owner's slot: its index waits with the slot's tokens and key
            lsa_toks_ = q.seq;
            lsa_sk_ = q.sk;
            for (auto& w : workers_) w->lsa_detach();
            lsa_own = true;
        }
        if (!workers_[0]->lsa_detached()) lsa_toks_.clear();  // (a bind dropped the waiting index: nothing to match)
        if (workers_[0]->lsa_owner() < 0 && !lsa_toks_.empty()) {
            const int k = lcpk(lsa_toks_, lsa_sk_, sk, ids, n);
            if (2 * (size_t)k >= lsa_toks_.size() && k >= kLsaBlk) lsa_re = k;
        }
    }
    if (mode == SNAP) {
        q.pos = from;
        q.seq.resize(from);
    } else if (mode != LIVE) {
        q.pos = 0;
        q.seq.clear();
    }
    if (mode == OTHER) {
        detach(slot);
        const Seq& y = seqs_[best_src];
        if (y.pre >= 0 && y.split <= from) attach(slot, y.pre);
    } else if (mode == ATTACH || mode == ARCH) {
        detach(slot);
        if (pre >= 0) attach(slot, pre);
    } else if (mode == NONE) {
        detach(slot);
    }
    const auto t4 = now();
    // ---- room for the prompt and the first steps. Protected slots (copy sources of a shared
    // prefix) may be all there is to evict: then evict them too (the prefix comes back from the
    // archive) rather than refusing a prompt can_admit accepted
    // the slot whose rows are copied (OTHER) is protected too; if it still has to go (the second
    // attempt), the prompt is recomputed instead of copying rows of a region that was dropped
    if (mode == OTHER && std::find(protect.begin(), protect.end(), best_src) == protect.end()) protect.push_back(best_src);
    bool room = ensure_cap(slot, need, protect) || ensure_cap(slot, need, {});
    if (room && mode == OTHER && seqs_[best_src].pos < from) {
        if (pool_log_) printf("pool: copy source slot %d evicted: slot %d recomputes from 0\n", best_src, slot), fflush(stdout);
        detach(slot);
        mode = NONE;
        best = nullptr;
        from = 0;
        room = ensure_cap(slot, need, {});
    }
    if (!room) {
        // the pool cannot hold it next to the running sequences: leave the engine as it was
        // (a caller stepping its single running sequence relies on the current slot). The old
        // content of this slot is in the archive (if it was worth it); its rows are dropped.
        if (mode != LIVE && mode != SNAP) {
            detach(slot);
            q.pos = 0;
            q.seq.clear();
        }
        q.active = false;
        q.affinity = prev_aff;
        if (!concurrent_)  // the running sequences go on (non-concurrent callers step their single sequence)
            for (size_t i = 0; i < seqs_.size(); i++)
                if ((int)i != slot) seqs_[i].active = was_active[i];
        // [dyn-slots-r45fix] (review M1) ensure_cap's give_back may have returned prev_cur's state (it was empty): then slot 0
        // when backed, else this start's slot stays selected (restore_pick); never a slot without its state
        const int back = slotp::restore_pick(prev_cur, slot, !lazy_slots_ || workers_[0]->slot_backed(prev_cur),
                                             !lazy_slots_ || workers_[0]->slot_backed(0));
        if (back != slot) {
            use_slot(back);
            if (back == prev_cur) resync(seqs_[prev_cur], prev_cur);
        }
        return -1;
    }
    // LSA: the decided reattach, now that the layout is final (not onto a shared prefix: LSA runs dense there, and the
    // index keeps waiting for a slot of its own); the keep covers every restore / copy below (reset after them)
    if (lsa_re >= 0 && q.split == 0) {
        pool_->run([&](int r) { workers_[r]->lsa_reattach(slot, lsa_re, !lsa_own); });  // each card's counts (R4-M1)
        lsa_toks_.clear();
        lsa_keep = lsa_re;
    }
    if (workers_[0]->lsa_on())
        for (auto& w : workers_) w->lsa_set_keep(lsa_keep);
    // ---- bring the cached part in
    if (mode == SNAP || mode == OTHER) {
        best->used = ++tick_;
        if (mode == OTHER) copy_rows(slot, best_src, 0, from);
        pool_->run([&](int r) { workers_[r]->snapshot_restore(best->bufs[r]); });
        src = mode == OTHER ? "other slot" : "snapshot";
    } else if (mode == ATTACH) {
        best_arch->used = ++tick_;
        KvArchive* a = best_arch;
        pool_->run([&](int r) { workers_[r]->snapshot_restore(a->ram->at(r).get()); });  // its delta-net state
        src = "attached";
    } else if (mode == ARCH) {
        best_arch->used = ++tick_;
        if (best) best->used = ++tick_;
        KvArchive* a = best_arch;
        const bool dn_end = best == nullptr && best_sub < 0;
        const int own0 = a->split;  // first key in the archive's own rows
        pool_->run([&](int r) {
            char* base = a->ram->at(r).get();
            void* b = base;
            if (host_pre && q.split == 0) {  // no shared region: the prefix rows into the own region
                void* hb = host_pre->ram->at(r).get();
                workers_[r]->region_xfer(q.off, rows_of(q), 0, 0, host_pre->n, std::min(from, host_pre->n), &hb,
                                         kArchiveChunk, false, false);
            }
            workers_[r]->region_xfer(q.off, rows_of(q), q.split, own0, a->n, std::max(own0, from), &b,
                                     kArchiveChunk, false, dn_end);
            if (best_sub >= 0)
                workers_[r]->snapshot_restore(base + workers_[r]->archive_bytes(own0, a->n) +
                                              best_sub * workers_[r]->snapshot_bytes());
        });
        if (best) pool_->run([&](int r) { workers_[r]->snapshot_restore(best->bufs[r]); });
        src = best_arch->pinned ? "pinned" : "archive";
    } else if (mode == NONE) {
        reset_slot();
        src = "none";
    }
    if (workers_[0]->lsa_on())
        for (auto& w : workers_) w->lsa_set_keep(0);
    if (mode == OTHER || mode == ATTACH || mode == ARCH) {  // rows [0, from) now hold the prompt's prefix
        q.pos = from;
        q.seq.assign(ids, ids + from);
    }
    // [gh47] a resume from an archive at exactly the system-prompt end (after a restart: every file of that kind keeps
    // the state there) pins it again, as a prefill through the hint would; the next conversations of that kind attach
    if (mode == ARCH && hint > 0 && from == hint && hint < n && !best_arch->pinned) pin_prefix(slot, from, affinity);
    last_copied_ = (mode == OTHER || mode == ATTACH || mode == ARCH) ? from : 0;
    last_from_archive_ = mode == ATTACH || mode == ARCH;
    const auto t5 = now();
    last_reused_ = from;
    if (timing)
        printf("timing: start slot %d n %d from %d (%s): pick %.1f ms, archive previous %d tok %.1f ms, "
               "search + layout %.1f ms, pool room + restore %.1f ms\n", slot, n, from, src, ms(t0, t1), victim,
               ms(t1, t2), ms(t3, t4), ms(t4, t5)), fflush(stdout);
    // Checkpoints besides every 8K tokens and the prompt end: the caller's hint (end of the
    // system prompt) and the point where this prompt leaves the longest known prefix (another
    // conversation diverging at the same place, e.g. a per-project path, can resume there).
    std::vector<int> marks;
    // the hint state (end of the system part) is pinned (pin_prefix) and, with sharing on, its
    // rows become the shared region of that kind of agent
    const int pin = hint;
    PrefillState pf;
    // [q27-snap-demote2] kept by demote_spent: the LIVE resume point (a fork and the conversation's own next turn both
    // resume there) and the state a repeat of the slot's last prompt (regenerate, retry, best-of: n <= its length)
    // resumed from, which the next repeat needs again (q27_rel150_review M1); an unpark demotes nothing (review L1)
    pf.keep_from = mode == LIVE || (mode == SNAP && n <= old_plen) ? from : -1;
    pf.resume = resume_mode_;
    if (pin > from && pin < n) {
        marks.push_back(pin);
        pf.pin = pin;
    }
    // the prompt-end state is saved at n - 1 (the last token prefilled in a pass of its own): a
    // state at n cannot serve the identical prompt again (at least one token is recomputed for
    // the logits), so a repeat used to fall back to the last checkpoint. Only for long prefills and new
    // images (snap_end_cut): the extra one-token pass costs about one decode step.
    pf.tail_from = tail_ckpt_ > 0 ? n - tail_ckpt_ : n;
    pf.last_ck = from;
    const bool new_img = img_rows > 0 && std::any_of(ids + from, ids + n, [](int t) { return t >= kImgToken; });
    pf.end_snap = snap_end_cut(n, from, end_cut_, new_img);
    if (pf.end_snap) marks.push_back(pf.end_snap);
    {
        int div = 0;
        for (auto& q2 : seqs_) div = std::max(div, lcpk(q2.seq, q2.sk, sk, ids, n));
        for (auto& sn : snaps_) div = std::max(div, lcpk(sn.toks, sn.sk, sk, ids, n));
        if (div > from + 512 && div < n) marks.push_back(div);
    }
    std::sort(marks.begin(), marks.end());
    // image rows: the device-side ids index the image table (rows [from, n) filled from img). Each prefill in flight
    // has its own range (kMaxPrefills: two image prompts may prefill at once): the first gap of the table that the
    // others' ranges leave, which a grown table keeps (their rows copied before the old table is freed)
    std::vector<int> dev_ids;
    size_t img_base = 0;
    if (img_rows > 0) {
        size_t keep = 0;  // rows of the table in use by the others
        img_base = img_range(img_rows, &keep);
        // (grown at the top of start_begin, before anything moved: a failed pin failed the start there)
        CHECK(img_base + img_rows <= img_cap_, "image table: %zu rows past its %zu (grown at the top)", img_base + img_rows,
              img_cap_);
        (void)keep;
        dev_ids.assign(ids, ids + n);
        for (int i = 0, j = 0; i < n; i++)
            if (ids[i] >= kImgToken) {
                if (i >= from)
                    memcpy(img_table_ + (img_base + j) * cfg_.hidden, img + (size_t)j * cfg_.hidden, (size_t)cfg_.hidden * 2);
                dev_ids[i] = kImgToken + (int)img_base + j++;
            }
    }
    pf.slot = slot;
    pf.n = n;
    pf.i = from;
    pf.kstart = kstart;
    pf.dfl = kstart > 0 && use_block(slot) && !resume_mode_;
    if (pf.dfl) dfl_bind(slot, mode == LIVE || mode == SNAP, from);  // (ring selected with the first chunk)
    else if (dfl_on_) dfl_gap(slot, mode == LIVE || mode == SNAP ? from : 0);  // no block steps: its ring rows go stale (review M1)
    pf.affinity = affinity;
    pf.reused = last_reused_;
    pf.copied = last_copied_;
    pf.from_archive = last_from_archive_;
    pf.ids.assign(ids, ids + n);
    pf.dev_ids = std::move(dev_ids);
    pf.img_base = (int)img_base;
    pf.img_n = img_rows;
    if (img_rows) pf.rope3.assign(rope3, rope3 + 3 * (size_t)n);
    pf.marks = std::move(marks);
    pfs_.push_back(std::move(pf));
    if (seqs_[slot].constrained) constrain(slot, false);  // a new request: unconstrained unless set again
    if (seqs_[slot].banned) ban(slot, nullptr, 0);        // (and without a token ban)
    return slot;
}

// Prefills up to `budget` more prompt tokens (whole chunks: <= kChunk, cut at the marks and at
// every 8192 tokens, where snapshots are taken). true once the prompt is done.
bool Engine::prefill_more(int budget) {
    return prefill_more_slot(pfs_.empty() ? -1 : pfs_.back().slot, budget);
}

bool Engine::prefill_more_slot(int slot, int budget) {
    vram_tick();
    PrefillState* pp = pf_of(slot);
    if (!pp || pp->i >= pp->n) return true;
    epoch_++;  // the chunks overwrite the step buffers (trim)
    PrefillState& pf = *pp;
    finish_for(pf.slot);  // a single step queued ahead (a batched one of other sequences stays)
    if (cur_ != pf.slot) use_slot(pf.slot);
    const int* pids = pf.dev_ids.empty() ? pf.ids.data() : pf.dev_ids.data();
    const int* r3 = pf.rope3.empty() ? nullptr : pf.rope3.data();
    int done = 0;
    while (pf.i < pf.n && done < budget) {
        const int i = pf.i, n = pf.n;
        int m = std::min(std::min(kChunk, n - i), std::max(budget - done, 1));
        m = std::min(m, (i / ckpt_every_ + 1) * ckpt_every_ - i);
        for (int mk : pf.marks)
            if (mk > i && mk < i + m) m = mk - i;
        // a chunk just past a multiple of 256 rows costs a whole extra block of the prefill
        // GEMMs (1036 tokens: 309 ms; 1024 + 12 in a small pass of their own: 275 ms)
        static const int tail = env_int("QE_PREFILL_TAIL", 32);
        if (m > 256 && m % 256 > 0 && m % 256 <= tail) m -= m % 256;
        pf.last_m = m;
        static const int prof_at = env_int("QE_PROF_AT", -1);  // debug: nsys --capture-range=cudaProfilerApi on one chunk
        const bool prof = prof_at >= i && prof_at < i + m;
        if (prof) CUDA_CHECK(cudaProfilerStart());
        const bool dfl = pf.dfl && !seqs_[pf.slot].constrained;  // (a grammar set after start_begin: MTP drafts)
        const int dsel = dfl ? dring_of_[pf.slot] : -1, dinv = dsel >= 0 ? drings_[dsel].pinv : -1;
        if (dsel >= 0) drings_[dsel].pinv = -1, drings_[dsel].used = ++tick_;  // (a prompt in flight keeps its ring: review L8)
        pool_->run([&](int r) {
            Worker& w = *workers_[r];
            w.dfl_pf_ = dfl && dsel >= 0;
            if (w.dfl_pf_) {
                w.dfl_ring_select(dsel);
                if (dinv >= 0) w.dfl_ring_inval(dinv);
            }
            w.prefill_chunk(pids, i, m, n, pf.kstart, r3);
            w.dfl_pf_ = false;
        });
        if (prof) CUDA_CHECK(cudaProfilerStop());
        pf.i += m;
        done += m;
        const bool mark = std::find(pf.marks.begin(), pf.marks.end(), pf.i) != pf.marks.end();
        if (pf.i < n && (mark || pf.i % ckpt_every_ == 0 || (pf.i >= pf.tail_from && pf.i - pf.last_ck >= kChunk))) {
            if (mark) {
                take_snapshot(pf.ids.data(), pf.i, pf.i == pf.end_snap ? 1 : 0);
                if (pf.i == pf.end_snap) demote_spent(pf, pf.i);
            } else {  // periodic / tail: rolling, at most ckpt_keep_ per prefill
                int rep = 0;
                if ((int)pf.rolling.size() >= ckpt_keep_) {
                    rep = pf.rolling.front();
                    pf.rolling.erase(pf.rolling.begin());
                }
                take_snapshot(pf.ids.data(), pf.i, 0, rep);
                pf.rolling.push_back(pf.i);
            }
            pf.last_ck = pf.i;
        }
        if (pf.i == pf.pin) pin_prefix(pf.slot, pf.i, pf.affinity);
    }
    return pf.i >= pf.n;
}

int Engine::start_finish() {
    CHECK(!pfs_.empty(), "start_finish: no prefill in progress");
    return start_finish_slot(pfs_.back().slot);
}

int Engine::start_finish_slot(int slot) {
    PrefillState* pp = pf_of(slot);
    CHECK(pp && pp->i >= pp->n, "start_finish before the prompt is done");
    PrefillState& pf = *pp;
    if (cur_ != pf.slot) use_slot(pf.slot);
    Seq& q = seqs_[pf.slot];
    const int n = pf.n, last_m = pf.last_m;
    last_rows_ = last_m <= kMaxGemvTokens ? last_m : 1;
    q.pos = n;
    q.seq = pf.ids;
    int tok;
    CUDA_CHECK(cudaSetDevice(workers_[0]->device));
    // (read before the snapshot: [q27-snapasync] its device-to-host copy queues on the copy engine ahead of later reads)
    CUDA_CHECK(cudaMemcpy(&tok, workers_[0]->out_tok_ + last_m - 1, 4, cudaMemcpyDeviceToHost));
    if (!pf.end_snap) take_snapshot(pf.ids.data(), n, 1);  // else saved at n - 1 (start_begin)
    if (!pf.end_snap) demote_spent(pf, n);
    q.last_tok = q.pending = tok;
    if (q.pen) pool_->run([&](int r) { workers_[r]->pen_host(&tok, 1, n); });  // the first token sits at n
    q.k_avail = pf.dfl && !q.constrained && dring_of_[pf.slot] >= 0 ? kDflDrafts : pf.kstart;
    q.k_blk = false;  // ([q27-bdfl] set only by a block-drafting batched launch)
    if (pf.kstart == 0) q.stale = true;  // no drafts: the prompt's end left no token and position on the cards (resync)
    if (pf.dfl && q.constrained) dfl_gap(pf.slot, n);
    lk_slot_ = -1;
    lkb_inval(pf.slot);
    if (q.constrained) {  // the drafts made at the prompt end, for the caller to check
        int* io = spec_io(pf.slot);
        io[16] = 0;
        io[0] = has_mtp() ? pf.kstart : 0;
        if (io[0] > 0)
            CUDA_CHECK(cudaMemcpy(io + 1, workers_[0]->spec_.tokens + 1, io[0] * 4, cudaMemcpyDeviceToHost));
    }
    last_reused_ = pf.reused;
    last_copied_ = pf.copied;
    last_from_archive_ = pf.from_archive;
    pfs_.erase(pfs_.begin() + (pp - pfs_.data()));
    return tok;
}

