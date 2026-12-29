// 27B engine (Engine: scheduler, slots, archive): decode, batch and spec steps. Lines 4597-5475 of engine.cpp before the q27 split.
// Holds: launch_step, finish_* , mkv_catch_up, resync, release, prefill_cancel, trim, resume, launch_batch, step_batch, spec_step, debug_hidden, logits.
// Piece of engine.cpp, included there at file scope in the old order; not a standalone file.
void Engine::launch_step(int buf, int base, int lk) {
    // a grammar-constrained sequence verifies the caller's drafts (spec_io) with per-row masks;
    // the drafts the step makes go back to the caller. lk > 0: a lookup step verifying lk device lookup drafts.
    const bool con = seqs_[cur_].constrained;
    const bool blk = !con && use_block(cur_);  // DFlash2 block step: 7 drafts from the block drafter
    const int kv0 = con ? con_kv(cur_, k_) : lk > 0 ? lk : seqs_[cur_].k_avail, kd = blk ? kDflDrafts : next_k();
    // an MTP step of a slot with a drafter ring still writes the ring (no gap in the window of its next block steps)
    const bool ring = !blk && dfl_on_ && cur_ < (int)dring_of_.size() && dring_of_[cur_] >= 0;
    int dsel = -1, dinv = -1;
    if (blk || ring) {
        dfl_bind(cur_, true, INT_MAX);
        dsel = dring_of_[cur_], dinv = drings_[dsel].pinv;
        drings_[dsel].pinv = -1;
    } else if (dfl_on_) {
        dfl_gap(cur_, seqs_[cur_].pos);
    }
    buf_blk_[buf] = blk;
    // [q27-mtpkv-defer] a step that is not a block step (MTP drafts read the slot's MTP cache): every deferred row first;
    // a block step whose ring holds >= kMkvFlush rows of finished steps fills those first (exact: committed rows)
    bool mkv_flush = false;
    const bool mkv = std::all_of(workers_.begin(), workers_.end(), [](const auto& w) { return w->mkv_on(); });
    if (!blk || !mkv) {
        if (mkv_slot_ == cur_) {
            if (inflight_) mkv_sync_ahead_++;  // (review q27_mtpkv_defer L6: a host sync behind the in-flight step; QE_AHEAD_LOG)
            mkv_catch_up();
        }
        buf_mkv_[buf] = false;
    } else {
        if (mkv_slot_ >= 0 && mkv_slot_ != cur_) mkv_catch_up();
        mkv_flush = mkv_n_ >= Worker::kMkvFlush;
        if (mkv_flush) mkv_n_ -= Worker::kMkvFlush;
        mkv_slot_ = cur_;
        buf_mkv_[buf] = true;
    }
    int kv = clamp_kv(seqs_[cur_], kv0, base);
    const bool look = lk > 0 && kv > 0;
    if (lk > 0 && !look) kv = 0;
    buf_lk_[buf] = look;
    buf_kv_[buf] = kv;
    buf_clamped_[buf] = kv < kv0;
    buf_kd_[buf] = kd;
    epoch_++;
    seqs_[cur_].launches++;
    const bool wd = seqs_[cur_].want_drafts && kd > 0;
    seqs_[cur_].k_avail = kd;
    seqs_[cur_].k_blk = false;
    if (workers_[0]->lsa_on())  // LSA: the graph's mode bit from host state (the catch-up runs in the step's job)
        for (auto& w : workers_) w->lsa_mode(cur_, seqs_[cur_].pos);
    const unsigned* mh = con ? mask_buffer(cur_) : nullptr;
    int* io = con ? spec_io(cur_) : nullptr;
    if (io) io[0] = kd;
    // decode attention row split (bit-identical): one sequence while its keys (with the launch-ahead slack)
    // stay in the ~38-split region
    const bool rs = seqs_[cur_].pos + 2 * (kMaxSpecK + 1) + 8 <= dec38_max();
    for (auto& wp : workers_) wp->attn_rs_ = rs;
    // [q27-sib] no tree steps while the host reads the drafts (stop sequences: Seq::drafts / stop_risk; review L1)
    // and below QE_DF_SIB_MAXPOS keys (the leaf pass redoes a decode-attention split, which grows with the context)
    static const int sib_maxpos = env_int("QE_DF_SIB_MAXPOS", 1 << 30);
    for (auto& wp : workers_) wp->sib_ok_ = !seqs_[cur_].want_drafts && seqs_[cur_].pos < sib_maxpos;
    // [q27-plain] block steps that verify the drafter's drafts (not lookup drafts) take the graph without the conditional
    // node: a graph with an IF node makes cudaGraphLaunch wait for the previous step graph on the host, and these are the
    // steps queued ahead. The drafter then always runs (its drafts are overridden when the step's lookup scan found some).
    // Lookup steps keep the IF node (they are not queued ahead; the drafter is skipped while text is copied). QE_DF_PLAIN=0: off
    const bool plain = blk && !look && df_plain(*workers_[0]);
    buf_captured_[buf] = !workers_[0]->has_spec_graph(kv, kd, look, blk, ring, plain);
    pool_->run([&](int r) {
        Worker& w = *workers_[r];
        if (io) {
            w.upload_mask(cur_, mh, kv + 1);
            w.upload_drafts(cur_, io + 17, kv);
        }
        if (r == 0) CUDA_CHECK(cudaEventRecord(tstart_[buf], w.stream));
        w.lsa_step(cur_, seqs_[cur_].pos);  // LSA: blocks before the committed position (eager, before the graph)
        if (dsel >= 0) {
            w.dfl_ring_select(dsel);
            if (dinv >= 0) w.dfl_ring_inval(dinv);
        }
        if (mkv_flush) w.mkv_fill(Worker::kMkvFlush, w.stream);  // (review M1: eager, before the step's graph; no graph variant)
        w.run_spec(kv, kd, true, look, blk, ring, plain);
        if (r == 0) {
            CUDA_CHECK(cudaMemcpyAsync(emit_host_ + buf * 64, w.spec_.emit, (w.lk_on() ? 32 : kv + 2) * 4,
                                       cudaMemcpyDeviceToHost, w.stream));
            if (wd)  // the next step's drafts (stop sequences: Seq::drafts)
                CUDA_CHECK(cudaMemcpyAsync(emit_host_ + buf * 64 + 32, w.spec_.tokens + 1, kd * 4,
                                           cudaMemcpyDeviceToHost, w.stream));
            if (io && kd > 0)
                CUDA_CHECK(cudaMemcpyAsync(io + 1, w.spec_.tokens + 1, kd * 4, cudaMemcpyDeviceToHost, w.stream));
            CUDA_CHECK(cudaEventRecord(emit_ev_[buf], w.stream));
        }
    });
}

void Engine::finish_single() {
    if (inflight_) {
        pool_->run([&](int r) { workers_[r]->undo_spec(); });
        inflight_ = false;
        seqs_[cur_].stale = true;
        lk_slot_ = -1;  // the undone step appended its tokens to the device history
    }
    mkv_catch_up();
}

void Engine::mkv_catch_up() {
    if (mkv_slot_ < 0) return;
    CHECK(mkv_slot_ == cur_, "mkv rows of slot %d, current slot %d", mkv_slot_, cur_);
    pool_->run([&](int r) { workers_[r]->mkv_catch_up(); });
    mkv_slot_ = -1;
    mkv_n_ = 0;
    buf_mkv_[0] = buf_mkv_[1] = false;
}

void Engine::finish_batch() {  // undo the batched step queued ahead
    if (!binflight_) return;
    std::vector<int> live;
    for (int sl : bslots_)
        if (batch_live(sl)) live.push_back(sl);
    pool_->run([&](int r) {
        for (int sl : live) workers_[r]->undo_slot(sl);
    });
    for (int sl : live) {
        seqs_[sl].stale = true;
        if (lkb_on_) lkb_dirty_[sl] = 1;  // the undone step appended its tokens to the slot's history
    }
    binflight_ = false;
    bdrop_.clear();
}

void Engine::finish() {
    finish_single();
    finish_batch();
}

bool Engine::batch_live(int slot) const {
    return binflight_ && std::find(bslots_.begin(), bslots_.end(), slot) != bslots_.end() &&
           std::find(bdrop_.begin(), bdrop_.end(), slot) == bdrop_.end();
}

void Engine::finish_for(int slot) {
    finish_single();
    if (batch_live(slot)) finish_batch();
}

void Engine::resync(Seq& q, int slot) {
    if (!q.stale || q.paused) return;
    pool_->run([&](int r) { workers_[r]->spec_resync(slot, q.pos, q.pending); });
    q.k_avail = 0, q.k_blk = false;
    q.stale = false;
    if (slot == cur_) lk_slot_ = -1;
}

void Engine::release(int slot) {
    if (slot == cur_) finish_single();
    if (batch_live(slot)) {  // undo the queued batched step for this sequence only
        pool_->run([&](int r) { workers_[r]->undo_slot(slot); });
        seqs_[slot].stale = true;
        bdrop_.push_back(slot);
    }
    lkb_inval(slot);
    if (seqs_.at(slot).active) n_release_++, seqs_[slot].last_s = mono_s();  // room may have freed: paused slots try to resume
    if (seqs_[slot].paused) {  // released while paused: its archive stays (the next turn resumes from it)
        auto it = paused_.find(slot);
        it->second.arch->hold--;
        paused_.erase(it);
        seqs_[slot].paused = false;
        detach(slot);
    }
    // a prompt abandoned in flight (its request failed or was cancelled before start_finish): drop it, else the next
    // request on this slot would be prefilled / answered from it. A failed one: its rows past
    // the restored prefix and its recurrent state are partial, the slot keeps no reusable content. [srv-disconnect] one
    // whose client left (prefill_cancel): the scheduler releases it between two chunks, so the slot's rows and state are
    // those of the prompt's first p.i tokens (the restored part + the chunks done): that is its live end now, and a
    // retry of the prompt resumes there (an edited one from the snapshot at the old live end, taken by start_begin).
    // Before, a cancel of a turn that extended the conversation in place lost the whole conversation
    for (size_t i = 0; i < pfs_.size();)
        if (pfs_[i].slot == slot) {
            PrefillState& p = pfs_[i];
            Seq& q = seqs_[slot];
            if (!p.keep) {
                q.seq.clear();
                q.pos = 0;
            } else {
                if (p.i > q.pos && p.i <= p.n) {
                    q.seq.assign(p.ids.begin(), p.ids.begin() + p.i);
                    q.pos = p.i;
                }
                q.plen = q.pos;  // (no reply rows past it; review2 L3)
            }
            pfs_.erase(pfs_.begin() + i);
        } else {
            i++;
        }
    seqs_.at(slot).active = false;
    seqs_[slot].full = false;
    seqs_[slot].vwait = false;  // (review R4-L3: an idle slot / the next request does not report a VRAM wait)
    seqs_[slot].vtry = 0;
    seqs_[slot].end = 0;
    seqs_[slot].rlim = 0;
    seqs_[slot].want_drafts = seqs_[slot].no_ahead = false;
    seqs_[slot].drafts.clear();
    if (seqs_[slot].constrained) constrain(slot, false);
    if (seqs_[slot].banned) ban(slot, nullptr, 0);
}

void Engine::prefill_cancel(int slot) {
    if (PrefillState* p = pf_of(slot)) p->keep = true;
}

bool Engine::trim(int slot, int pos) {
    Seq& q = seqs_.at(slot);
    if (pos >= q.pos) return true;  // the slot holds no token past pos (the last one is pending)
    if (slot == mkv_slot_ && !(slot == cur_ && inflight_)) mkv_catch_up();  // [q27-mtpkv-defer] (rows past pos: unread)
    // the rows of a single-sequence step are in buffers every launch overwrites; a batched step's
    // stash is the slot's own (only its own next step changes it)
    const bool valid = q.rb_batched ? q.rb_epoch >= 0 && q.rb_launch == q.launches : q.rb_epoch == epoch_;
    if (!valid || pos < q.rb_pos || pos >= q.rb_pos + q.rb_rows || (q.active && batch_live(slot)))
        return false;
    // batched steps and deferred single steps stash their rows; with QE_DN_DEFER=0 a batched
    // step's rows are gone (its replay buffers are shared)
    const bool stash = q.rb_batched || dn_defer1_on();
    if (q.rb_batched && !dn_defer_on()) return false;
    if (slot == cur_ && inflight_) return false;  // (a step queued ahead: rb_epoch says so too)
    const int r = pos - q.rb_pos;
    pool_->run([&](int w) { workers_[w]->trim_slot(slot, r, stash); });
    q.pending = q.seq[pos];
    q.seq.resize(pos);
    q.pos = pos;
    q.stale = true;
    if (slot == cur_) lk_slot_ = -1;
    lkb_inval(slot);
    q.k_avail = 0, q.k_blk = false;
    q.rb_epoch = -1;
    return true;
}

void Engine::resume(int slot) {
    if (slot != cur_) {
        finish();
        use_slot(slot);
    }
    resync(seqs_[slot], slot);
}

static constexpr int kMaxBatch = kMaxSegs;  // sequences per batched step

void Engine::launch_batch(int buf, bool ahead) {
    lk_slot_ = -1;  // batched steps do not keep the lookup history
    const int n = bslots_.size();
    // no drafts (--mtp-k 0, no MTP file): one row a sequence, no lookup rows, no MTP pass (run_spec_batch: kd < 0)
    const bool off = k_ == 0;
    boff_[buf] = off;
    if (off && lkb_on_)  // the cards' histories do not follow such a step: uploaded whole before the next lookup
        for (int s : bslots_) lkb_inval(s);
    const int vcap = off ? 0 : bcap_;
    int kvs[kMaxBatch];
    // grammar-constrained sequences: (index, masks, spec_io) - the caller's drafts and masks
    std::vector<std::tuple<int, const unsigned*, int*>> con;
    for (int i = 0; i < n; i++) {
        Seq& q = seqs_[bslots_[i]];
        const int kv0 = q.constrained ? con_kv(bslots_[i], vcap) : std::min(q.k_avail, vcap);
        // a step queued ahead runs after the one in flight: the slot's position then is at most
        // q.pos + that step's drafts + 1 (step_batch keeps a slot out unless a token fits)
        int base = q.pos;
        if (ahead) {
            const auto& f = bstep_[buf ^ 1];
            const auto it = std::find(f.begin(), f.end(), bslots_[i]);
            if (it != f.end()) base += bkvs_[buf ^ 1][it - f.begin()] + 1;
        }
        // (the room left after a lookup step in flight: its rows may exceed the drafts step_batch made room for)
        kvs[i] = bkvs_[buf][i] = std::min(clamp_kv(q, kv0, base), std::max(0, q.max_t - base - 1));
        bclamp_[buf][i] = kvs[i] < kv0;
        if (q.constrained) con.emplace_back(i, mask_buffer(bslots_[i]), spec_io(bslots_[i]));
    }
    // lookup drafts (QE_LKB): slots in lookup mode verify the drafts their history found at the end of their last
    // step (on the cards: no host round trip, the step queued ahead keeps its lookahead) within a row budget
    int lkr[kMaxBatch] = {}, kav[kMaxBatch] = {};
    bool any_lkr = false;
    if (lkb_on_ && !off) {
        // histories of the slots not in the step in flight: the host's tokens are exact, upload what the cards lack
        // the tail goes through a pinned per-slot buffer: a pageable copy may block the host thread behind the
        // step in flight (no blocking host calls in a unit whose cards run collectives)
        std::vector<std::pair<int, int>> sync;  // (slot, tail tokens), from = lkb_len_ before
        std::vector<int> from;
        for (int i = 0; i < n; i++) {
            const int s = bslots_[i];
            const auto& f = bstep_[buf ^ 1];
            if (ahead && std::find(f.begin(), f.end(), s) != f.end()) continue;  // in flight: its history follows
            Seq& q = seqs_[s];
            const int hn = (int)q.seq.size() + 1;
            int fr = lkb_len_[s];
            if (fr < 0 || fr > hn) fr = 0;
            if (fr == hn && !lkb_dirty_[s] && lkb_len_[s] >= 0) {
                static const bool chk = env_int("QE_LKB_CHECK", 0);
                if (chk) {  // debug: the cards' history of a slot that needs no upload equals the host's tokens
                    Worker& w0 = *workers_[0];
                    CUDA_CHECK(cudaSetDevice(w0.device));
                    CUDA_CHECK(cudaStreamSynchronize(w0.stream));
                    const LookupDev& d = w0.slot_lk(s);
                    int dn = 0;
                    CUDA_CHECK(cudaMemcpy(&dn, d.hn, 4, cudaMemcpyDeviceToHost));
                    std::vector<int> h(std::max(dn, 1));
                    if (dn > 0) CUDA_CHECK(cudaMemcpy(h.data(), d.hd, (size_t)dn * 4, cudaMemcpyDeviceToHost));
                    bool ok = dn == hn && h[hn - 1] == q.pending;
                    for (int j = 0; ok && j + 1 < hn; j++) ok = h[j] == lk_tok(q.seq[j]);
                    CHECK(ok, "QE_LKB_CHECK: slot %d device history %d tokens != host %d", s, dn, hn);
                }
                continue;
            }
            if ((int)lkb_pin_.size() <= s) lkb_pin_.resize(seqs_.size(), nullptr);
            if (!lkb_pin_[s]) CUDA_CHECK(cudaHostAlloc((void**)&lkb_pin_[s], (size_t)(cfg_.max_pos + 64) * 4, cudaHostAllocPortable));
            int nt = 0;
            for (int j = fr; j < hn && j < cfg_.max_pos + 64; j++) lkb_pin_[s][nt++] = j + 1 < hn ? lk_tok(q.seq[j]) : q.pending;
            sync.emplace_back(s, nt);
            from.push_back(fr);
            lkb_len_[s] = hn;
            lkb_dirty_[s] = 0;
        }
        if (!sync.empty())
            pool_->run([&](int r) {
                for (size_t j = 0; j < sync.size(); j++)
                    workers_[r]->lkb_sync(sync[j].first, lkb_pin_[sync[j].first], from[j], from[j] + sync[j].second);
            });
        // row budget: the step may grow to lkb_rows_ rows (never past kMaxBatchRows / kMaxSegs segments)
        int rows = 0, nlk = 0, base_lk = 0;
        for (int i = 0; i < n; i++) rows += kvs[i] + 1;
        bool cand[kMaxBatch] = {};
        for (int i = 0; i < n; i++) {
            const Seq& q = seqs_[bslots_[i]];
            if (!lkb_mode_[bslots_[i]] || q.constrained || q.want_drafts || q.no_lookup) continue;
            cand[i] = true;
            nlk++;
            base_lk += kvs[i] + 1;
        }
        // grammar-constrained slots with more planned drafts than the step's cap (forced tokens, the server's lookup
        // drafts: the model's own drafts never exceed the cap) take them from the same budget first
        {
            const int target = std::min(kMaxBatchRows, std::max(rows, lkb_rows_));
            int spare = target - rows;
            for (int i = 0; i < n && spare > 0; i++) {
                Seq& q = seqs_[bslots_[i]];
                if (!q.constrained) continue;
                int base = q.pos;
                {
                    const auto& f = bstep_[buf ^ 1];
                    const auto it = std::find(f.begin(), f.end(), bslots_[i]);
                    if (ahead && it != f.end()) base += bkvs_[buf ^ 1][it - f.begin()] + 1;
                }
                const int want = std::min(clamp_kv(q, con_kv(bslots_[i], kMaxSpecK), base),
                                          std::max(0, q.max_t - base - 1));
                if (want <= kvs[i]) continue;
                const int add = std::min(want - kvs[i], spare);
                kvs[i] = bkvs_[buf][i] = kvs[i] + add;
                spare -= add;
                rows += add;
            }
        }
        if (nlk > 0) {
            // greedy by the slots' recent lookup acceptance: each lookup slot replaces its kv drafts by Li, the extra
            // rows come from the budget (target - rows); slots that do not fit keep their MTP drafts
            const int target = std::min(kMaxBatchRows, std::max(rows, lkb_rows_));
            int spare = target - rows;
            static const float lkb_mul = env_double("QE_LKB_MUL", 1.5f);
            static const bool lkq = env_int("QE_LKB_Q", 1);
            std::vector<int> order;
            for (int i = 0; i < n; i++)
                if (cand[i]) order.push_back(i);
            std::stable_sort(order.begin(), order.end(), [&](int x, int y) {
                return lkb_ema_[bslots_[x]] > lkb_ema_[bslots_[y]];
            });
            int segs = n;
            for (int i : order) {
                Seq& q = seqs_[bslots_[i]];
                int base = q.pos;
                {
                    const auto& f = bstep_[buf ^ 1];
                    const auto it = std::find(f.begin(), f.end(), bslots_[i]);
                    if (ahead && it != f.end()) base += bkvs_[buf ^ 1][it - f.begin()] + 1;
                }
                int Li = clamp_kv(q, std::min(kMaxLookupK, q.max_t - base - (kMaxSpecK + 1) - 2), base);
                // rows as the slot's recent lookup steps accepted (EMA x 1.5 + 2: room for a longer run)
                if (lkb_mul > 0) Li = std::min(Li, (int)(lkb_ema_[bslots_[i]] * lkb_mul + 2.f));
                Li = std::min(Li, kvs[i] + spare);
                if (Li + 1 > kMaxGemvTokens && segs + 1 > kMaxSegs) Li = kMaxGemvTokens - 1;
                // few distinct shapes (every new combination of rows is a graph capture + instantiation, ~20 ms):
                // 4, 7 (8 rows: one attention segment) or 12 drafts (QE_LKB_Q=0: any count)
                if (lkq) Li = Li >= 12 ? 12 : Li >= 7 ? 7 : Li >= 4 ? 4 : 0;
                if (Li < lkb_min_ || Li <= kvs[i]) continue;
                if (Li + 1 > kMaxGemvTokens) segs++;
                spare -= Li - kvs[i];
                lkr[i] = Li;
                kav[i] = q.k_avail;
                kvs[i] = bkvs_[buf][i] = Li;
                bclamp_[buf][i] = false;
                any_lkr = true;
            }
        }
    }
    for (int i = 0; i < n; i++) blkr_[buf][i] = lkr[i];
    bstep_[buf] = bslots_;
    epoch_++;
    for (int s : bslots_) seqs_[s].launches++;
    // [q27-bdfl] sequences that draft their next step with the DFlash2 block: unconstrained, a ring of their own (never one
    // another sequence of this step holds); the ring's stale rows dropped eagerly before the step
    std::vector<int> dring(n, -1), dinv(n, -1);
    bool any_blk = false;
    if (dfl_on_ && drafter_ != 0 && n <= df_batch_) {
        if ((int)dring_of_.size() < (int)seqs_.size()) dring_of_.resize(seqs_.size(), -1);
        std::vector<char> held(drings_.size(), 0);
        for (int s : bslots_)
            if (dring_of_[s] >= 0) held[dring_of_[s]] = 1;
        for (int i = 0; i < n; i++) {
            const int s = bslots_[i];
            if (!use_block(s)) continue;
            if (dring_of_[s] < 0) {  // a ring no sequence of this step holds, no prompt in flight: free first, else least recently used
                int fr = -1;
                for (int r = 0; r < (int)drings_.size(); r++) {
                    const int o = drings_[r].owner;
                    if (held[r] || (o >= 0 && pf_of(o))) continue;
                    if (fr < 0 || ((o < 0) != (drings_[fr].owner < 0) ? o < 0 : drings_[r].used < drings_[fr].used)) fr = r;
                }
                if (fr < 0) continue;  // (more block sequences than rings: this one drafts with MTP)
                if (drings_[fr].owner >= 0) dring_of_[drings_[fr].owner] = -1, drings_[fr].owner = -1;
            }
            dfl_bind(s, true, INT_MAX);  // (a ring without owner now exists: it takes a free one, never one held here)
            const int r = dring_of_[s];
            held[r] = 1;
            dring[i] = r;
            dinv[i] = drings_[r].pinv;
            drings_[r].pinv = -1;
            any_blk = true;
        }
    }
    // MTP drafts (when every sequence drafts with the block: only the MTP pass that keeps their MTP caches current)
    const bool all_blk = any_blk && std::count(dring.begin(), dring.end(), -1) == 0;
    const int kd = all_blk ? std::min(1, bcap_) : std::min(next_k(), bcap_);
    bkd_[buf] = kd;
    if (dfl_on_ && df_batch_ > 0)  // (review M1 / L1) a ring of a sequence that drafts with MTP here falls behind from its base
        for (int i = 0; i < n; i++)
            if (dring[i] < 0) {
                int base = seqs_[bslots_[i]].pos;
                const auto& f = bstep_[buf ^ 1];
                const auto it = std::find(f.begin(), f.end(), bslots_[i]);
                if (ahead && it != f.end()) base += bkvs_[buf ^ 1][it - f.begin()] + 1;
                dfl_gap(bslots_[i], base);
            }
    for (int i = 0; i < n; i++) {
        Seq& q = seqs_[bslots_[i]];
        bblk_[buf][i] = q.k_blk;  // the drafts this step verifies (made by the slot's last step)
        bkdn_[buf][i] = dring[i] >= 0 ? kDflDrafts : kd;
        q.k_avail = bkdn_[buf][i];
        q.k_blk = dring[i] >= 0;
    }
    for (auto& c : con) std::get<2>(c)[0] = kd;
    const std::vector<int> kv(kvs, kvs + n), lkv(lkr, lkr + n), kavv(kav, kav + n);
    pool_->run([&](int r) {
        Worker& w = *workers_[r];
        for (auto& [i, mh, io] : con) {
            w.upload_mask(bslots_[i], mh, kvs[i] + 1);
            w.upload_drafts(bslots_[i], io + 17, kvs[i]);
        }
        for (int i = 0; i < n; i++)  // [q27-bdfl] (eager, before the step's graph, as launch_step)
            if (dring[i] >= 0 && dinv[i] >= 0) {
                w.dfl_ring_select(dring[i]);
                w.dfl_ring_inval(dinv[i]);
            }
        w.run_spec_batch(bslots_, kv, off ? -1 : kd, any_lkr ? &lkv : nullptr, any_lkr ? &kavv : nullptr, any_blk ? &dring : nullptr);
        if (r == 0) {
            for (int i = 0; i < n; i++)
                CUDA_CHECK(cudaMemcpyAsync(batch_host_ + (buf * kMaxBatch + i) * 64,
                                           w.slot_spec(bslots_[i]).emit, (lkb_on_ ? 32 : kvs[i] + 2) * 4,
                                           cudaMemcpyDeviceToHost, w.stream));
            for (int i = 0; i < n; i++)
                if (bkdn_[buf][i] > 0 && seqs_[bslots_[i]].want_drafts && !seqs_[bslots_[i]].constrained)
                    CUDA_CHECK(cudaMemcpyAsync(batch_host_ + (buf * kMaxBatch + i) * 64 + 32,
                                               w.slot_spec(bslots_[i]).tokens + 1, bkdn_[buf][i] * 4,
                                               cudaMemcpyDeviceToHost, w.stream));
            for (auto& [i, mh, io] : con)
                if (kd > 0)
                    CUDA_CHECK(cudaMemcpyAsync(io + 1, w.slot_spec(bslots_[i]).tokens + 1, kd * 4,
                                               cudaMemcpyDeviceToHost, w.stream));
            CUDA_CHECK(cudaEventRecord(bev_[buf], w.stream));
        }
    });
}

void Engine::step_batch(const int* slots, int n, int* out, int* cnt) {
    vram_tick();
    CHECK(n >= 1 && n <= kMaxBatch, "step_batch n=%d", n);
    finish_single();  // the single-sequence step queued ahead, if any
    // batched steps draft with MTP (QE_DF_BATCH: up to that many sequences with the block drafter, launch_batch): the
    // rings of MTP-drafting slots fall behind from here
    // (rows only: launch_batch decides per launched set; review L5: no growth when no sequence can block, e.g. all constrained)
    const bool bdf = dfl_on_ && drafter_ != 0 && n <= df_batch_ && std::any_of(slots, slots + n, [&](int s) { return use_block(s); });
    if (dfl_on_ && df_batch_ == 0)  // (with QE_DF_BATCH, launch_batch records the gaps of the sequences it launches with MTP)
        for (int i = 0; i < n; i++) dfl_gap(slots[i], seqs_[slots[i]].pos);
    if (!batch_host_) {
        CUDA_CHECK(cudaSetDevice(workers_[0]->device));
        CUDA_CHECK(cudaMallocHost(&batch_host_, 2 * kMaxBatch * 64 * 4));
        for (auto& e : bev_) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    }
    // rows per batched step (up to 8 sequences): 24 = 2 MTP drafts each at 8 sequences, +14% tok/s
    // over 16 rows (1 draft) at ctx 0 and +15% at 19K, +28-32% at 6 sequences; 32 rows (3 drafts at
    // 8) costs 0.7 ms per extra row and loses at ctx 0
    static const int rows = env_int("QE_BATCH_ROWS", 24);
    const std::vector<int> sl(slots, slots + n);
    // drafts per sequence. More than 8 sequences: as many rows per sequence as at 8 (rows / 8, at
    // least 2 = one draft each) while they fit in kMaxBatchRows: 2 drafts up to 10 sequences with 24
    // rows (9 x 19K: 27 rows 990 tok/s vs 878 with 18), 1 draft up to 16, none beyond
    // QE_BATCH_MAXROWS caps the rows of a step (32 = the policy before the wide GEMV: no drafts beyond 16
    // sequences); 33..64 rows run the wide kernel (gemv_w4hx)
    static const int maxrows = std::max(8, std::min(kMaxBatchRows, env_int("QE_BATCH_MAXROWS", 64)));
    // beyond 10 sequences one draft each (2 rows): 2 drafts at 16 sequences (48 rows) measured -13 %, one draft
    // at 24 / 32 sequences (48 / 64 rows) +13 / +24 % over none
    int brows = std::min(maxrows, n <= 8 ? rows : n * (n <= 10 ? std::max(2, rows / 8) : 2));
    // [q27-bdfl] block-drafting steps verify the whole block per sequence (8 rows) up to QE_DF_BROWS rows (GEMV path)
    static const int df_brows = env_int("QE_DF_BROWS", 32);
    if (bdf) brows = std::max(brows, std::min(n * (kDflDrafts + 1), std::min(df_brows, maxrows)));
    const int cap = k_ == 0 ? 0 : std::max(0, std::min(kMaxSpecK, brows / n - 1));  // (k_ 0: no drafts, one row each)
    // index of each sequence in the step queued ahead (-1: not in it). The set changed: the queued
    // step stays if every sequence still in it is in the new set (released ones were undone alone
    // in release(), new ones get their first tokens from the next step); else it is undone.
    std::vector<int> from(n, -1);
    if (binflight_) {
        bool keep = true;
        for (size_t j = 0; j < bslots_.size() && keep; j++) {
            if (!batch_live(bslots_[j])) continue;
            const auto it = std::find(sl.begin(), sl.end(), bslots_[j]);
            if (it == sl.end()) keep = false;
            else from[it - sl.begin()] = j;
        }
        for (int i = 0; i < n && keep; i++) {
            const Seq& q = seqs_.at(sl[i]);
            if (from[i] < 0 && !q.full && !q.paused && q.pos + 2 * (cap + 1) + 1 > q.max_t) keep = false;  // needs to grow
            if (q.paused && paused_.at(sl[i]).seen != n_release_ + n_room_) keep = false;  // room may have freed: try to resume
        }
        if (!keep) {
            finish_batch();
            std::fill(from.begin(), from.end(), -1);
        } else {
            std::vector<int> live;  // the new set without the sequences that have no room (or are paused)
            for (int i = 0; i < n; i++)
                if (!seqs_[sl[i]].full && !seqs_[sl[i]].paused) live.push_back(sl[i]);
            if (live != bslots_) {
                bslots_ = live;
                bdrop_.clear();
                bcap_ = cap;
                for (int i = 0; i < n; i++)
                    if (from[i] < 0 && !seqs_[sl[i]].full && !seqs_[sl[i]].paused) {
                        Seq& q = seqs_[sl[i]];
                        CHECK(q.active, "slot %d not active", sl[i]);
                        resync(q, sl[i]);
                    }
            }
        }
    }
    // sequences without room (Seq::full, set here once and cleared by release): their end token on
    // this and every later call that still passes them, never in a launched step
    std::vector<char> full(n, 0);
    if (!binflight_) {
        std::vector<int> run;
        // paused sequences resume first (in admission order) when room may have freed: a slot was
        // released since they last tried, or every other one of the set is paused / ended
        bool lone = true;
        for (int i = 0; i < n; i++) lone &= seqs_[sl[i]].paused || seqs_[sl[i]].full;
        std::vector<int> order(n);
        for (int i = 0; i < n; i++) order[i] = i;
        // resume queue: in pause order (FIFO, no prio order); strictly in that order (a later one
        // never overtakes the head, so none starves), as many as fit
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            const Seq &x = seqs_[sl[a]], &y = seqs_[sl[b]];
            if (x.paused != y.paused) return x.paused;
            if (!x.paused) return false;
            return qe_pool::resumes_first(paused_.at(sl[a]).at, paused_.at(sl[b]).at);
        });
        bool blocked = false;  // (while the pool is shrunk a head that did not fit blocks nothing behind it, R4-L4)
        for (int i : order) {
            Seq& q = seqs_.at(sl[i]);
            CHECK(q.active, "slot %d not active", sl[i]);
            if (q.paused) {
                Paused& p = paused_.at(sl[i]);
                // (retried after the next release or pool regrow, review N-M5; while the pool is shrunk a head that does
                // not fit does not block the ones behind it)
                if (!blocked && (lone || p.seen != n_release_ + n_room_) && !unpause_slot(sl[i]) && pool_tokens_ >= pool_tokens0_)
                    blocked = true;
                if (q.paused) p.seen = n_release_ + n_room_;
            }
            if (!q.full && !q.paused) {
                resync(q, sl[i]);
                const int need = std::min(q.pos + 2 * (cap + 1) + 1, max_ctx_);
                if (q.pos + 2 * (cap + 1) + 1 > q.max_t && !room_or_pause(sl[i], need) && !q.paused) {
                    // a pool shrunk under VRAM pressure: never an early end (review H2): back as far as memory is free
                    // (a pool total, N-H1), else the sequence pauses (held archive) or, without archive room, waits
                    if (pool_tokens_ < pool_tokens0_ && pool_regrow_now(total_for(sl[i], need)) && room_or_pause(sl[i], need))
                        continue;
                    if (pool_tokens_ < pool_tokens0_) {
                        q.vwait = true;
                        const double tn = vnow_s();
                        // (one pause try per second, N-L1; the time is that of the last try, review R4-M2)
                        if (tn - q.vtry < 1.0) q.waiting = true;
                        else if (q.vtry = tn, !pause_slot(sl[i])) q.waiting = true;
                    } else {
                        q.full = true;  // no room left even alone at the full pool: this sequence ends, the others step without it
                    }
                } else if (!q.paused) {
                    q.vwait = false;
                }
            }
        }
        // (a sequence may pause another one of the set that was checked before it)
        for (int i = 0; i < n; i++) {
            Seq& q = seqs_[sl[i]];
            if (q.full || q.paused || q.waiting) {
                full[i] = 1;
                cnt[i] = q.paused || q.waiting ? 0 : 1;  // paused / waiting for room: no tokens (the stream stalls), ended: its end token
                if (!q.paused && !q.waiting) out[i * 64] = cfg_.eos;
                q.waiting = false;  // (tried again next step)
                continue;
            }
            CHECK(q.pos + cap + 1 <= q.max_t, "context full");
            from[i] = run.size();
            run.push_back(sl[i]);
        }
        if (run.empty()) return;
        bslots_ = run;
        bdrop_.clear();
        bcap_ = cap;
        launch_batch(bbuf_, false);
        binflight_ = true;
    } else {
        for (int i = 0; i < n; i++)
            if (seqs_[sl[i]].full || seqs_[sl[i]].paused) {
                full[i] = 1;
                cnt[i] = seqs_[sl[i]].paused ? 0 : 1;
                if (!seqs_[sl[i]].paused) out[i * 64] = cfg_.eos;
            }
    }
    // queue the next step before waiting for this one (if two steps still fit every slot)
    bool ahead = lookahead_;
    for (int i = 0; i < n; i++)
        if (!full[i]) ahead &= seqs_[sl[i]].pos + 2 * (bcap_ + 1) <= seqs_[sl[i]].max_t;
    if (ahead) {
        // a grammar-constrained sequence in the step waited for now has no mask for its next token
        // yet: it stays out of the step queued ahead (and joins the one after), so the other
        // sequences keep their lookahead and the constrained one advances every other step
        std::vector<int> nxt;
        // a slot whose reply limit (set_limit) might be reached by the step in flight stays out
        // too: it ends now or steps again from its exact position
        for (int i = 0; i < n; i++) {
            const Seq& q = seqs_[sl[i]];
            const bool room = q.end == 0 || q.pos + (from[i] >= 0 ? bkvs_[bbuf_][from[i]] + 1 : 0) < q.end;
            if (!full[i] && room && !((q.constrained || q.no_ahead) && from[i] >= 0)) nxt.push_back(sl[i]);
        }
        if (nxt.empty()) {
            ahead = false;
        } else if (nxt != bslots_) {
            bslots_ = nxt;
            bdrop_.clear();
        }
    }
    if (ahead) launch_batch(bbuf_ ^ 1, true);
    CUDA_CHECK(cudaSetDevice(workers_[0]->device));
    CUDA_CHECK(cudaEventSynchronize(bev_[bbuf_]));
    for (int i = 0; i < n; i++) {
        Seq& q = seqs_[sl[i]];
        if (from[i] < 0) {  // joined after the queued step was launched (or ended: no room)
            if (!full[i]) cnt[i] = 0;
            continue;
        }
        const int* em = batch_host_ + (bbuf_ * kMaxBatch + from[i]) * 64;
        const int c = em[0];
        cnt[i] = c;
        for (int j = 0; j < c; j++) out[i * 64 + j] = em[1 + j];
        const bool lkstep = blkr_[bbuf_][from[i]] > 0;
        q.count_step(lkstep, lkstep ? blkr_[bbuf_][from[i]] : bkvs_[bbuf_][from[i]], c);
        // [q27-bdfl] drafts made by a block-drafting batched launch: not MTP statistics (review M1: recorded per launch;
        // drafts of single-sequence block steps count as on master)
        const bool bstep = bblk_[bbuf_][from[i]] && !lkstep;
        if (!q.constrained && !bclamp_[bbuf_][from[i]] && !lkstep && !bstep) observe(bkvs_[bbuf_][from[i]], c - 1);
        if (bstep) df_steps_++, df_tok_ += c;
        if (lkb_on_ && !boff_[bbuf_]) {
            const int s = sl[i];
            if (lkb_len_[s] >= 0) lkb_len_[s] += c;
            static const float ema_min = env_double("QE_LKB_EMA_MIN", 2.f);
            if (lkstep) {
                lkb_ema_[s] = 0.7f * lkb_ema_[s] + 0.3f * (c - 1);
                if (lkb_ema_[s] < ema_min) lkb_mode_[s] = 0, lkb_cool_[s] = 16, lkb_ema_[s] = 3.5f;  // no better than MTP
            }
            if (lkb_cool_[s] > 0) lkb_cool_[s]--;
            else if (em[31] > 0) lkb_mode_[s] = 1, lkb_miss_[s] = 0;
            else if (++lkb_miss_[s] >= lkb_hold_) lkb_mode_[s] = 0;
            lkb_slotsteps_++;
            if (lkstep) lkb_steps_++, lkb_rows_sum_ += blkr_[bbuf_][from[i]], lkb_tok_ += c;
        }
        if (q.want_drafts) q.drafts.assign(em + 32, em + 32 + bkdn_[bbuf_][from[i]]);
        q.rb_pos = q.pos;
        q.rb_rows = c;
        q.rb_batched = true;
        q.rb_epoch = ahead && std::find(bslots_.begin(), bslots_.end(), sl[i]) != bslots_.end() ? -1 : epoch_;
        q.rb_launch = q.rb_epoch < 0 ? -1 : q.launches;
        q.pos += c;
        q.seq.push_back(q.pending);
        for (int j = 0; j + 1 < c; j++) q.seq.push_back(out[i * 64 + j]);
        q.pending = out[i * 64 + c - 1];
        q.used = ++tick_;
    }
    bbuf_ ^= 1;
    binflight_ = ahead;
    static const int lks = env_int("QE_LKB_STATS", 0);
    if (lkb_on_ && lks > 0 && ++lkb_bsteps_ % lks == 0)
        fprintf(stderr, "[lkb] %lld batched steps, %lld slot-steps, lookup %lld (%.1f%%), %.2f rows %.2f tok per lookup step\n",
                lkb_bsteps_, lkb_slotsteps_, lkb_steps_, 100.0 * lkb_steps_ / std::max(1LL, lkb_slotsteps_),
                (double)lkb_rows_sum_ / std::max(1LL, lkb_steps_), (double)lkb_tok_ / std::max(1LL, lkb_steps_));
}

int Engine::spec_step(int* out) {
    vram_tick();
    // the current slot must belong to a running reply: not released, its prompt not still being prefilled (a step there
    // would continue another conversation and hand its tokens to the caller's request)
    if (pf_of(cur_) || !seqs_[cur_].active) {
        static long long n_bug = 0;
        static auto t_bug = std::chrono::steady_clock::time_point{};
        n_bug++;
        const auto now = std::chrono::steady_clock::now();
        if (now - t_bug > std::chrono::seconds(1)) {  // at most one line per second, with the count
            t_bug = now;
            fprintf(stderr, "[qengine] BUG: single step on slot %d (%s): no tokens; the caller must qe_resume its running "
                            "sequence first (%lld refused steps)\n", cur_, pf_of(cur_) ? "its prompt is being prefilled" : "not active", n_bug);
            fflush(stderr);
        }
        return 0;
    }
    Seq& q = seqs_[cur_];
    if (q.paused) {  // stepped alone: resume as soon as its region fits (else no tokens yet)
        if (!unpause_slot(cur_)) return 0;
        resync(q, cur_);
    }
    const int kr = std::max(k_, use_block(cur_) ? kDflDrafts : 0);  // drafts a step may verify (room)
    if (binflight_) {  // switching from batched steps: undo the queued one
        finish_batch();
        resync(q, cur_);
    }
    if (!inflight_ && q.pos + 2 * (kr + 1) + 1 > q.max_t &&  // room for this step and the next
        !room_or_pause(cur_, std::min(q.pos + 2 * (kr + 1) + 1, max_ctx_))) {
        if (q.paused) return 0;  // paused for a sequence worth more: no tokens until it resumes
        const int need = std::min(q.pos + 2 * (kr + 1) + 1, max_ctx_);
        if (pool_tokens_ < pool_tokens0_) {  // shrunk under VRAM pressure: never an early end (review H2)
            if (!(pool_regrow_now(total_for(cur_, need)) && room_or_pause(cur_, need))) {
                q.vwait = true;
                const double tn = vnow_s();
                if (!q.paused && tn - q.vtry >= 1.0) {  // (held archive; else no tokens, retried after a second, R4-M2)
                    q.vtry = tn;
                    pause_slot(cur_);
                }
                return 0;
            }
        } else {
            out[0] = cfg_.eos;  // no room left even alone at the full pool: the sequence ends here (like reaching max tokens)
            return 1;
        }
    }
    q.vwait = false;
    CHECK(q.pos + kr + 1 <= q.max_t, "context full");
    if (k_ == 0) {  // no drafts: one row from the host's token and position
        q.seq.push_back(q.pending);
        out[0] = q.last_tok = q.pending = decode(q.pending);
        if (q.pen) {
            const int t = out[0], at = q.pos;  // decode advanced pos to the new token's
            pool_->run([&](int r) { workers_[r]->pen_host(&t, 1, at); });
        }
        q.count_step(false, 0, 1);
        q.stale = true;  // a batched step reads token and position on the cards: written before it (resync)
        q.k_avail = 0, q.k_blk = false;
        epoch_++;
        q.rb_epoch = -1;  // trim: the rows of an earlier batched step are not the last ones any more
        return 1;
    }
    // lookup drafts (QE_LOOKUP): the device history must be this sequence's; a lookup step is launched once the
    // previous step's result is known (no step queued ahead while the text is being copied)
    const bool lk_ok = lk_on_ && !q.constrained && !q.want_drafts && !q.no_lookup;
    if (lk_ok && !inflight_ && lk_slot_ != cur_) {
        std::vector<int> h(q.seq.size() + 1);
        for (size_t j = 0; j < q.seq.size(); j++) h[j] = lk_tok(q.seq[j]);
        h.back() = q.pending;
        pool_->run([&](int r) { workers_[r]->lk_set_history(h.data(), (int)h.size()); });
        CUDA_CHECK(cudaSetDevice(workers_[0]->device));
        lk_next_ = *workers_[0]->lk_cnt_h_;  // (written by lk_set_history's stream before its sync)
        lk_slot_ = cur_;
    }
    const bool lk_live = lk_ok && lk_slot_ == cur_;
    if (!inflight_) {
        int L = lk_live ? lk_next_ : 0;
        if (L > 0) {  // room for the lookup rows and a following MTP step
            const int need = q.pos + L + 2 * (kr + 1) + 1;
            if (need > q.max_t) ensure_cap(cur_, std::min(need, max_ctx_));
            L = std::min(L, std::max(0, q.max_t - q.pos - 2 * (kr + 1) - 1));
        }
        launch_step(buf_, q.pos, L);
        inflight_ = true;
    }
    // queue the next step before waiting for this one (if two steps still fit the slot, and the
    // reply's limit leaves room for a token even if every draft of this one is accepted)
    const int worst = q.pos + buf_kv_[buf_] + 1;  // the slot's position after this step, at most
    ahead_ = lookahead_ && !q.constrained && !q.no_ahead && q.pos + 2 * (kr + 1) <= q.max_t &&
             (q.end == 0 || worst < q.end) && !(lk_live && (lk_next_ > 0 || buf_lk_[buf_]));
    if (ahead_) launch_step(buf_ ^ 1, worst, 0);
    static const bool alog = env_int("QE_AHEAD_LOG", 0) != 0;  // (q27_1card: why a single step is not queued ahead)
    if (alog) {
        static long long n = 0, na = 0, nlk = 0, nlkb = 0, nroom = 0, ncon = 0, nend = 0;
        n++;
        if (ahead_) na++;
        else if (q.constrained || q.no_ahead || !lookahead_) ncon++;
        else if (!(q.pos + 2 * (kr + 1) <= q.max_t)) nroom++;
        else if (!(q.end == 0 || worst < q.end)) nend++;
        else if (lk_live && lk_next_ > 0) nlk++;
        else nlkb++;
        if (n % 200 == 0)
            fprintf(stderr, "[ahead] steps %lld queued ahead %lld | not: lookup found %lld, lookup step %lld, room %lld, end %lld, constrained/off %lld"
                    " | MTP-cache syncs behind a block step %lld\n", n, na, nlk, nlkb, nroom, nend, ncon, mkv_sync_ahead_);
    }
    CUDA_CHECK(cudaSetDevice(workers_[0]->device));
    CUDA_CHECK(cudaEventSynchronize(emit_ev_[buf_]));
    const int* em = emit_host_ + buf_ * 64;
    const int cnt = em[0];
    for (int i = 0; i < cnt; i++) out[i] = em[1 + i];
    q.count_step(buf_lk_[buf_] != 0, buf_kv_[buf_], cnt);
    if (buf_blk_[buf_]) df_steps_++, df_tok_ += cnt;
    if (buf_mkv_[buf_]) {  // [q27-mtpkv-defer] this block step left cnt rows (anchor + accepted drafts) in the ring
        mkv_n_ += cnt;
        buf_mkv_[buf_] = false;
    }
    if (!q.constrained && !buf_lk_[buf_] && !buf_blk_[buf_]) {  // kd = 0 / lookup / block steps would skew the MTP statistics / step-time model
        if (!buf_clamped_[buf_]) observe(buf_kv_[buf_], cnt - 1);  // capped drafts: biased
        observe_time(buf_);
    }
    if (lk_live) {
        lk_next_ = em[31];  // the lookup drafts this step found for the next one
        lk_steps_ += buf_lk_[buf_];
        lk_rows_ += buf_lk_[buf_] ? buf_kv_[buf_] : 0;
        lk_tok_ += buf_lk_[buf_] ? cnt : 0;
        steps_all_++;
    }
    if (q.want_drafts) q.drafts.assign(em + 32, em + 32 + buf_kd_[buf_]);
    q.rb_pos = q.pos;
    q.rb_rows = cnt;
    q.rb_epoch = ahead_ ? -1 : epoch_;
    q.rb_batched = false;
    buf_ ^= 1;
    inflight_ = ahead_;
    q.pos += cnt;
    // processed inputs this step: the pending token and the accepted drafts out[0..cnt-1)
    q.seq.push_back(q.pending);
    for (int i = 0; i + 1 < cnt; i++) q.seq.push_back(out[i]);
    q.pending = out[cnt - 1];
    return cnt;
}

void Engine::debug_hidden(const int* ids, int n, float* out) {
    CHECK(n <= kMaxGemvTokens, "debug_hidden n");
    reset();
    std::vector<float*> bufs(workers_.size());
    for (size_t r = 0; r < workers_.size(); r++) {
        CUDA_CHECK(cudaMallocHost(&bufs[r], (size_t)cfg_.layers * n * cfg_.hidden * 4));
        workers_[r]->debug_hidden = bufs[r];
    }
    step(ids, n, true);
    memcpy(out, bufs[0], (size_t)cfg_.layers * n * cfg_.hidden * 4);
    for (size_t r = 0; r < workers_.size(); r++) {
        workers_[r]->debug_hidden = nullptr;
        cudaFreeHost(bufs[r]);
    }
}

void Engine::logits(float* out, int m) {
    // m == 1: the last row (the prompt end / last token), whatever the last forward's row count
    const int first = m == 1 ? last_rows_ - 1 : 0;
    for (size_t r = 0; r < workers_.size(); r++) {
        const CardPlan& p = plan_[r];
        CUDA_CHECK(cudaSetDevice(workers_[r]->device));
        CUDA_CHECK(cudaMemcpy2D(out + p.vocab.b, (size_t)cfg_.vocab * 4,
                                workers_[r]->logits_ + (size_t)first * p.vocab.size(),
                                (size_t)p.vocab.size() * 4, (size_t)p.vocab.size() * 4, m,
                                cudaMemcpyDeviceToHost));
    }
}

