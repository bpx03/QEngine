// 27B engine (Engine: scheduler, slots, archive): single-sequence API, steering, sampling, snapshots. Lines 3605-3839 of engine.cpp before the q27 split.
// Holds: step / prefill / decode, steer_key / steer_unkey / set_steering / steer_slot, capture, set_sampling / set_penalty / set_no_lookup, take_snapshot, demote_spent, snap_host_wait.
// Piece of engine.cpp, included there at file scope in the old order; not a standalone file.
void Engine::step(const int* ids, int m, bool want_logits) {
    if (mkv_slot_ == cur_) mkv_catch_up();  // [q27-mtpkv-defer] (review L2: qe_decode / qe_prefill advance pos)
    Seq& q = seqs_[cur_];
    if (q.pos + m > q.max_t) CHECK(ensure_cap(cur_, std::min(q.pos + m + 1, max_ctx_)), "KV pool full");
    CHECK(q.pos + m <= q.max_t, "context full");
    const int pos = q.pos;
    const unsigned* mh = q.constrained ? mask_buffer(cur_) : nullptr;
    pool_->run([&](int r) {
        Worker& w = *workers_[r];
        if (mh) w.upload_mask(cur_, mh);
        CUDA_CHECK(cudaMemcpyAsync(w.tokens_, ids, m * 4, cudaMemcpyHostToDevice, w.stream));
        CUDA_CHECK(cudaMemcpyAsync(w.pos_, &pos, 4, cudaMemcpyHostToDevice, w.stream));
        w.set_pf_p0(pos);
        w.lsa_step(cur_, pos);  // (no stale LSA bit from another slot's request)
        if (m <= kMaxGemvTokens) w.run(m, want_logits);
        else w.forward(m, want_logits);
        CUDA_CHECK(cudaStreamSynchronize(w.stream));
    });
    q.pos += m;
    last_rows_ = m <= kMaxGemvTokens ? m : 1;
}

int Engine::prefill(const int* ids, int n) {
    pool_->run([&](int r) { workers_[r]->set_in_pf(true); });  // (the exchange: the device set, as prefill_chunk)
    for (int i = 0; i < n; i += kChunk) {
        const int m = std::min(kChunk, n - i);
        step(ids + i, m, i + m == n);
    }
    pool_->run([&](int r) { workers_[r]->set_in_pf(false); });
    const int m = (n - 1) % kChunk + 1;
    int tok;
    CUDA_CHECK(cudaSetDevice(workers_[0]->device));
    CUDA_CHECK(cudaMemcpy(&tok, workers_[0]->out_tok_ + m - 1, 4, cudaMemcpyDeviceToHost));
    return tok;
}

int Engine::decode(int tok) {
    step(&tok, 1, true);
    int out;
    CUDA_CHECK(cudaSetDevice(workers_[0]->device));
    CUDA_CHECK(cudaMemcpy(&out, workers_[0]->out_tok_, 4, cudaMemcpyDeviceToHost));
    return out;
}

// ---------------------------------------------------------------- activation steering
long long Engine::steer_key() const {
    if (steer_vec_ < 0) return -1;
    uint32_t b;
    memcpy(&b, &steer_scale_, 4);
    return ((((((long long)steer_vec_ * 2 + steer_mode_) * 64 + steer_lo_) * 64 + steer_hi_)) << 32) | b;
}

void Engine::steer_unkey(long long k, int& vec, int& mode, int& lo, int& hi, float& scale) {
    if (k < 0) { vec = -1; mode = 0; lo = 0; hi = -1; scale = 0.f; return; }
    const uint32_t b = (uint32_t)(k & 0xffffffffu);
    memcpy(&scale, &b, 4);
    long long h = k >> 32;
    hi = (int)(h % 64); h /= 64;
    lo = (int)(h % 64); h /= 64;
    mode = (int)(h % 2);
    vec = (int)(h / 2);
}

int Engine::set_steering(int vec, float scale, int mode, int lo, int hi) {
    if (vec == -2) { vec = steer_def_; scale = 1.f; mode = -1; lo = hi = -1; }
    if (vec < -1 || vec >= (int)steer_.size() || !std::isfinite(scale)) return -1;
    if (vec < 0) {
        steer_vec_ = -1; steer_mode_ = 0; steer_lo_ = 0; steer_hi_ = -1; steer_scale_ = 1.f;
        return 0;
    }
    if (!qsteer::steer_resolve(steer_[vec], mode, lo, hi).empty()) return -1;
    steer_vec_ = vec;
    steer_mode_ = mode;
    steer_lo_ = lo;
    steer_hi_ = hi;
    steer_scale_ = scale;
    return 0;
}

void Engine::steer_slot(int slot) {
    if (steer_.empty() || !workers_[0]->steer_loaded()) return;
    int v, md, lo, hi;
    float sc;
    steer_unkey(seqs_.at(slot).sk, v, md, lo, hi, sc);
    pool_->run([&](int r) { workers_[r]->set_steer_slot(slot, v, md, lo, hi, sc); });  // no-op when unchanged
}

int Engine::capture(const int* ids, int n, int r0, float* out) {
    if (!pfs_.empty() || n <= 0 || r0 < 0 || r0 >= n || n + 2 > max_ctx_) return -1;
    finish();
    const int sv = steer_vec_, sm = steer_mode_, sl = steer_lo_, sh = steer_hi_;
    const float ss = steer_scale_;
    set_steering(-1, 1.f, -1, -1, -1);  // unsteered: the point the vectors will act on
    no_reuse_ = true;
    const bool off = k_ == 0;  // (no drafts: the replies that run go on without them)
    const int slot = start_begin(ids, n, has_mtp() ? 1 : 0, 0, 0, nullptr, 0, nullptr, 0);
    no_reuse_ = false;
    if (off) k_ = 0;
    steer_vec_ = sv, steer_mode_ = sm, steer_lo_ = sl, steer_hi_ = sh, steer_scale_ = ss;
    if (slot < 0) return -1;
    pool_->run([&](int r) { workers_[r]->cap_begin(r0); });
    while (!prefill_more_slot(slot, INT_MAX)) {
    }
    start_finish_slot(slot);
    pool_->run([&](int r) { workers_[r]->cap_end(r == 0 ? out : nullptr); });
    release(slot);
    const size_t L = (size_t)cfg_.layers * cfg_.hidden;
    for (size_t k = 0; k < L; k++) out[k] /= (float)(n - r0);
    return 0;
}

void Engine::set_sampling(float temperature, float top_p, int top_k, float min_p,
                          unsigned long long seed) {
    const bool on = temperature > 0.f;
    SampleParams p{on ? temperature : 1.f, top_p > 0.f && top_p <= 1.f ? top_p : 1.f,
                   top_k > 0 && top_k <= kTopK ? top_k : kTopK, min_p, seed, 0};
    // applied to whichever slot the next start() picks (and to the current one now)
    samp_ = p;
    samp_on_ = on;
    for (auto& w : workers_) w->set_sampling(p, on);
    seqs_[cur_].pen = false;
}

void Engine::set_penalty(float presence, float frequency, const int* seed, int n) {
    pool_->run([&](int r) { workers_[r]->set_penalty(presence, frequency, seed, n); });
    seqs_[cur_].pen = presence != 0.f || frequency != 0.f;
}

void Engine::set_no_lookup(int slot, bool off) {
    if (slot >= 0 && slot < (int)seqs_.size()) seqs_[slot].no_lookup = off;
}

void Engine::take_snapshot(const int* ids, int pos, int kind, int replace) {
    const long long sk = seqs_[cur_].sk;  // the state's steering key: the slot's conversation's
    for (auto& s : snaps_)
        if (s.slot == cur_ && s.sk == sk && s.pos == pos && std::equal(s.toks.begin(), s.toks.end(), ids)) {
            s.used = ++tick_;
            s.kind = std::max(s.kind, kind);
            return;
        }
    Snapshot* s = nullptr;
    // a long prompt's rolling checkpoints: overwrite its own oldest one (position `replace`)
    if (replace > 0)
        for (auto& x : snaps_)
            if (x.slot == cur_ && x.sk == sk && x.pos == replace && x.kind == 0 && std::equal(x.toks.begin(), x.toks.end(), ids)) {
                s = &x;
                break;
            }
    if (s) {
    } else if ((int)snaps_.size() < max_snaps_) {
        std::vector<void*> b;
        {
            std::lock_guard<std::mutex> lk(snap_mu_);
            if (!free_bufs_.empty()) {
                b = std::move(free_bufs_.back());
                free_bufs_.pop_back();
            }
        }
        if (b.empty()) {
            // past the first kSnapBase entries only while the host has room for it (the host-RAM plan does not shrink the
            // store); a failed pin keeps the store at its size instead of ending the process (review H1 / M1)
            size_t tot = 0;
            for (auto& w : workers_) tot += w->snapshot_bytes();
            const bool held = (int)snaps_.size() >= kSnapBase && qe_memp::holding();  // (pressure: no growth now, later again)
            bool ok = (int)snaps_.size() < kSnapBase || (!held && qe_hostmem::headroom() >= 2 * tot);
            for (size_t r = 0; ok && r < workers_.size(); r++) {
                void* p;
                if (cudaHostAlloc(&p, workers_[r]->snapshot_bytes(), cudaHostAllocPortable) != cudaSuccess) {
                    cudaGetLastError();
                    ok = false;
                } else {
                    b.push_back(p);
                }
            }
            if (!ok && held) {
                b.clear();  // (an entry is reused below; the store's size limit is kept for after the pressure, review F3)
            } else if (!ok) {
                for (void* p : b) cudaFreeHost(p);
                b.clear();
                if (max_snaps_ > (int)snaps_.size())
                    printf("snapshots: host memory short, the store stays at %zu of %d entries\n", snaps_.size(), max_snaps_), fflush(stdout);
                max_snaps_ = (int)snaps_.size();
                // (checkpoints keep at most half of the store that is left: prompt-end states still get entries)
                snap_reserve0_ = std::min(snap_reserve0_, max_snaps_ / 2);
            }
        }
        if (!b.empty()) {
            snaps_.emplace_back();
            s = &snaps_.back();
            s->bufs = std::move(b);
            snap_n_ = (int)snaps_.size();
        }
    }
    if (!s) {  // evict: LRU of the kind at or over its quota (kv_snap_policy.h)
        if (snaps_.empty()) return;  // (a store held at 0 by a failed pin: no state saved)
        s = &snaps_[snap_victim(snaps_, kind, snap_reserve0_, [&](const Snapshot& x) {
            const bool ok = x.slot >= 0 && x.slot < (int)seqs_.size();
            const int end = ok ? std::max(seqs_[x.slot].pos, x.slot == cur_ && pf_of(cur_) ? pf_of(cur_)->n : 0) : 0;
            return (int)(ok && x.pos >= 32768 && x.pos + 8192 >= end);
        })];
    }
    s->slot = cur_;
    s->pos = pos;
    s->kind = kind;
    s->sk = sk;
    s->toks.assign(ids, ids + pos);
    s->used = ++tick_;
    // [q27-snapasync] the copy runs beside the next step of this slot (QE_SNAP_ASYNC=0: synchronous, as before)
    static const bool async = env_int("QE_SNAP_ASYNC", 1) != 0;
    pool_->run([&](int r) {
        if (async) workers_[r]->snapshot_save_async(s->bufs[r]);
        else workers_[r]->snapshot_save(s->bufs[r]);
    });
}

// [q27-snap-demote] a new prompt-end state of a slot: the slot's older prompt-end states that are prefixes of this prompt
// past its system part (the conversation's earlier turns: the old prompt end a replaced reply resumed from, the live end
// and the prompt end before it of a turn that extended its reply) have served and go first when the prompt-end quota is
// full, instead of aging with the live ones. Refreshed / aging, a conversation held two or three recent prompt-end
// states, so 16 conversations on 16 slots filled the 32-entry quota and a turn queued behind ~30 others lost its own
// state (re-prefilled 0.2-7K rows). Kept: PrefillState::keep_from (start_begin); an
// unpark's prefill demotes nothing. Only the eviction order changes.
// QE_SNAP_DEMOTE=0: off
void Engine::demote_spent(const PrefillState& pf, int pos) {
    static const bool on = env_int("QE_SNAP_DEMOTE", 1) != 0;
    if (!on || pf.resume) return;
    const Seq& q = seqs_[pf.slot];
    for (auto& x : snaps_)
        if (x.slot == pf.slot && x.kind == 1 && x.sk == q.sk && x.pos < pos && x.pos > q.hint && x.pos != pf.keep_from &&
            (size_t)x.pos <= pf.ids.size() && std::equal(x.toks.begin(), x.toks.end(), pf.ids.begin()))
            x.used = 0;
}

void Engine::snap_host_wait() {
    for (auto& w : workers_) w->snap_host_wait();
}

