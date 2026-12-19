// 27B engine (Engine: scheduler, slots, archive): slot plan and KV pool placement. Lines 688-1335 of engine.cpp before the q27 split.
// Holds: default_slots, plan_slots, round_cap / min_cap, free_after, used_intervals, place / compact / place_in_gap, try_grow, pack_up_above, ensure_cap, evict_one.
// Piece of engine.cpp, included there at file scope in the old order; not a standalone file.
// Main slot: as much context as fits up to main_cap (the model maximum by default); the rest
// of the free memory becomes subagent slots. QE_SLOTS="262144,65536,..." overrides.
// KV pool: every GPU allocates the same number of tokens once; sequence slots (logical, up to
// kMaxBatch decoding together) get regions of it on demand (ensure_cap), so one long
// conversation can use most of the memory and many short ones share it.
// default sequence slots: 16 (user 11-19: the 32-slot pool cost two long conversations on 2 cards; park beyond the seats
// serves many agents); QE_MAX_SEQS=32 is the opt-in for many agents with short context
static int default_slots(size_t) { return 16; }

void Engine::plan_slots(int main_cap) {
    int nslots = env_int("QE_MAX_SEQS", default_slots(workers_.size()));
    size_t cap_tokens = env_ll("QE_POOL_TOKENS", SIZE_MAX);
    if (const char* e = env_str("QE_SLOTS")) {  // legacy: "a,b,c" = 3 slots sharing a+b+c tokens
        std::stringstream ss(e);
        size_t sum = 0;
        nslots = 0;
        for (std::string x; std::getline(ss, x, ',');) sum += std::stoll(x), nslots++;
        cap_tokens = sum;
    }
    CHECK(nslots >= 1 && nslots <= kMaxSegs, "slots %d (max %d)", nslots, kMaxSegs);
    // the slots' recurrent state (~110 / 164 MB per slot and card on 3 / 2 cards) before the pool: on a small card the
    // count is lowered to what leaves a 32K-token pool and a 0.5 GB reserve (a smaller card starts with fewer
    // concurrent conversations instead of stopping); measured on the first slot
    // [q27-snapasync] the staged conv rings of the snapshot copy (n_lin x 16 x channels bf16 per card): before the slot
    // measurement (review L5), only when the copy runs asynchronously
    if (env_int("QE_SNAP_ASYNC", 1) != 0) pool_->run([&](int r) { workers_[r]->snap_init(); });
    std::vector<size_t> c0(workers_.size()), f0(workers_.size());
    for (size_t r = 0; r < workers_.size(); r++) c0[r] = workers_[r]->cache_bytes, f0[r] = workers_[r]->free_bytes();
    // [dyn-slots-r5] lazy slot state: slots 1..n-1 cost nothing at load (no slot-count fit); their state comes from the pool's
    // top on first use. Needs the VMM pool (QE_VRAM_ADAPT); QE_SLOT_LAZY=0 / QE_DYN_SLOTS=0 (or FLASH_DYN_SLOTS=0): 2.0
    // [dyn-slots-r45fix] (review H1) slot 0 is a lazy range too, mapped now: give_back may return it when it is empty and not
    // selected (a conversation in another slot then reaches the one-slot context)
    lazy_slots_ = lazy_slots_want(nslots);
    pool_->run([&](int r) {
        workers_[r]->add_slot(lazy_slots_);
        if (lazy_slots_) CHECK(workers_[r]->slot_map(0), "slot 0's state: out of memory");  // (as 2.0's allocation at load)
    });
    seqs_.push_back(Seq{});
    size_t slot_each = 0;
    int fit_n = nslots;
    {
        for (size_t r = 0; r < workers_.size(); r++) {
            // (the device's cost: the free memory a slot takes, allocation rounding of its small buffers included)
            const size_t fr = workers_[r]->free_bytes();
            const size_t per = std::max<size_t>({1, workers_[r]->cache_bytes - c0[r], f0[r] > fr ? f0[r] - fr : 0});
            // (the 4-bit cache: the slot count the fp8 cache would get, so its smaller rows become context, not slots)
            const size_t keep = (size_t)0.5e9 + (size_t)(32768 + 4096) *
                                (workers_[r]->kv4() ? std::max(workers_[r]->fp8_token_bytes(),
                                                               workers_[r]->slot_token_bytes() + workers_[r]->kv4_stage_bytes_per_key())
                                                    : workers_[r]->slot_token_bytes());
            fit_n = std::min<long long>(fit_n, 1 + (long long)((fr > keep ? fr - keep : 0) / per));
            slot_each = std::max(slot_each, per);
            if (env_int("QE_SLOT_FIT_LOG", 0))
                printf("slot fit GPU%d: %.2f GB free after one slot, %.2f GB kept (reserve + 32K pool at %zu B/token), %.0f MB per slot -> %d\n",
                       workers_[r]->device, fr / 1e9, keep / 1e9, workers_[r]->slot_token_bytes(), per / 1048576.0, fit_n);
        }
        if (fit_n < nslots && vram_adapt_ && !lazy_slots_) {
            printf("sequence slots: %d -> %d to fit the cards' memory (%.0f MB of state per slot and card; QE_MAX_SEQS sets it)\n",
                   nslots, std::max(1, fit_n), slot_each / 1048576.0);
            nslots = std::max(1, fit_n);
        }
    }
    for (int i = 1; i < nslots; i++) {
        pool_->run([&](int r) { workers_[r]->add_slot(lazy_slots_); });
        seqs_.push_back(Seq{});
    }
    if (lazy_slots_) {  // (a card without a reserve allocated them: every slot backed now, as 2.0)
        bool all = true;
        for (auto& w : workers_) all = all && w->slot_lazy_bytes() > 0;
        if (!all) {
            // [dyn-slots-r45fix] (review L8a) as 2.0's fit: the slots that fit (fit_n) and map; the first refusal ends the count
            int n = 1;
            for (int i = 1; i < std::min(nslots, std::max(1, fit_n)); i++, n++) {
                std::vector<char> ok(workers_.size(), 0);
                pool_->run([&](int r) { ok[r] = workers_[r]->slot_map(i); });
                if (std::find(ok.begin(), ok.end(), 0) != ok.end()) {
                    pool_->run([&](int r) { workers_[r]->slot_unmap(i); });
                    break;
                }
            }
            if (n < nslots) {
                printf("sequence slots: %d -> %d to fit the cards' memory (a card has no VMM reserve for the slot state; QE_MAX_SEQS "
                       "sets it)\n", nslots, n);
                nslots = n;
                seqs_.resize(nslots);
            }
            lazy_slots_ = false;
        } else
            printf("dynamic slots: %d slots, slot 0's state allocated, the others (%.0f MB per card each) backed from the KV pool's "
                   "top on first use (QE_SLOT_LAZY=0: all at load)\n", nslots, workers_[0]->slot_lazy_bytes() / 1048576.0);
    }
    // VRAM left outside the KV pool, per card in worker order: "1.5" for every card or a list
    // "1.5,3,1.5" (more room on the card driving the desktop); a short list repeats its last value
    std::vector<size_t> reserve(workers_.size(), (size_t)1.5e9);
    if (const char* e = env_str("QE_RESERVE_GB")) {
        std::stringstream ss(e);
        size_t r = 0;
        double last = 1.5;
        for (std::string x; std::getline(ss, x, ',') && r < reserve.size();) reserve[r++] = (size_t)((last = atof(x.c_str())) * 1e9);
        for (; r < reserve.size(); r++) reserve[r] = (size_t)(last * 1e9);
    }
    // pool tokens every card fits with its free memory past the reserve: the cards hold the same
    // token offsets, so the smallest (free_r - reserve_r) / bytes per token_r
    auto pool_fit = [&]() {
        size_t fit = SIZE_MAX;
        for (size_t r = 0; r < workers_.size(); r++) {
            const size_t fr = workers_[r]->free_bytes(), res = reserve[r];
            fit = std::min(fit, (fr > res ? fr - res : 0) / workers_[r]->slot_token_bytes());
        }
        return fit;
    };
    size_t fit_fresh = 0, fit_used = 0;
    if (kvs_auto_) {
        // shares from the free memory after the weights: with x = GPU0's share of kv1 and y =
        // GPU2's of kv2 the cards hold 1 + x, 2 - x - y, 1 + y heads per token; every card's pool
        // fills when f_r / (heads_r) are equal: per = (f0 + f1 + f2) / 4 head-tokens; x = f0 / per - 1
        std::vector<double> f(workers_.size());
        for (size_t r = 0; r < workers_.size(); r++) {  // (without the released load scratch: the shares master picks)
            const size_t fr = workers_[r]->free_bytes() - std::min(workers_[r]->free_bytes(), scratch_freed_[r]), res = reserve[r];
            f[r] = fr > res ? (double)(fr - res) : 0.0;
        }
        const double per = (f[0] + f[1] + f[2]) / 4;
        const double x = std::min(0.55, std::max(0.25, f[0] / per - 1)), y = std::min(0.55, std::max(0.25, f[2] / per - 1));
        // the shares move in steps of 32 / period: of the neighbours of the exact shares (within the
        // same [0.25, 0.55] bounds) take the pair whose pool is the largest (the cards' bytes per token)
        const int alo = kvs_.to_a(0.55), ahi = kvs_.to_a(0.25);
        auto try_split = [&](int a, int b) {
            kvs_.a01 = a;
            kvs_.a12 = b;
            kv_split_maps(plan_, kvs_);
            pool_->run([&](int r) { workers_[r]->set_plan(plan_[r]); });
            size_t fit = SIZE_MAX;  // (pool_fit without the released load scratch, as above)
            for (size_t r = 0; r < workers_.size(); r++) {
                const size_t fr = workers_[r]->free_bytes() - std::min(workers_[r]->free_bytes(), scratch_freed_[r]), res = reserve[r];
                fit = std::min(fit, (fr > res ? fr - res : 0) / workers_[r]->slot_token_bytes());
            }
            return fit;
        };
        int best_a = kvs_.to_a(x), best_b = kvs_.to_a(y);
        const int a0 = best_a, b0 = best_b;
        for (int da = -64; da <= 64; da += 32)
            for (int db = -64; db <= 64; db += 32) {
                const int a = a0 + da, b = b0 + db;
                if (a < alo || a > ahi || b < alo || b > ahi) continue;
                const size_t t = try_split(a, b);
                if (t > fit_fresh) fit_fresh = t, best_a = a, best_b = b;
            }
        kvs_.a01 = best_a;
        kvs_.a12 = best_b;
        fit_used = fit_fresh;
        // reproducible across restarts: the free memory moves with the desktop on GPU1, so the
        // shares chosen once are kept (QE_KV_SPLIT_FILE, default $QE_DISK_CACHE or
        // ~/.cache/qengine: kv_split_<model>_<gpus>.txt) while their pool stays within 1 % of the
        // fresh choice's; a larger loss (other reserves, other weights, other cards) picks and stores anew
        const char* home = env_str("HOME");
        std::string dir = env_str("QE_DISK_CACHE") && *env_str("QE_DISK_CACHE") ? env_str("QE_DISK_CACHE")
                          : home ? std::string(home) + "/.cache/qengine" : std::string();
        std::string file = env_str("QE_KV_SPLIT_FILE") ? env_str("QE_KV_SPLIT_FILE") : "";
        if (file.empty() && !dir.empty()) {
            std::string base = model_dir_;
            while (!base.empty() && base.back() == '/') base.pop_back();
            base = base.substr(base.find_last_of('/') + 1);
            file = dir + "/kv_split_" + base + "_g" + std::to_string(workers_.size()) + ".txt";
        }
        bool stored = false;
        if (!file.empty()) {
            int p = 0, a = 0, b = 0;
            if (FILE* fh = fopen(file.c_str(), "r")) {
                if (fscanf(fh, "%d %d %d", &p, &a, &b) == 3 && p == kvs_.period && a % 32 == 0 && b % 32 == 0 &&
                    a >= alo && b >= alo && a <= ahi && b <= ahi) {
                    const size_t t = try_split(a, b);
                    if ((double)t >= 0.99 * (double)fit_fresh) stored = true, best_a = a, best_b = b, fit_used = t;
                }
                fclose(fh);
            }
            kvs_.a01 = best_a;
            kvs_.a12 = best_b;
            if (!stored) {
                if (!dir.empty()) mkdir(dir.c_str(), 0755);
                if (FILE* fh = fopen(file.c_str(), "w")) {
                    fprintf(fh, "%d %d %d\n", kvs_.period, kvs_.a01, kvs_.a12);
                    fclose(fh);
                }
            }
        }
        kv_split_maps(plan_, kvs_);
        pool_->run([&](int r) { workers_[r]->set_plan(plan_[r]); });
        printf("KV split: GPU0 holds %.3f of kv1, GPU2 %.3f of kv2 (free past the reserve %.2f / %.2f / %.2f GB, "
               "pool %zu tokens, fresh choice %zu)%s\n",
               1.0 - (double)kvs_.a01 / kvs_.period, 1.0 - (double)kvs_.a12 / kvs_.period, f[0] / 1e9, f[1] / 1e9, f[2] / 1e9,
               fit_used, fit_fresh, stored ? " [shares kept from the previous run]" : "");
    }
    // every card holds the same token offsets; its bytes per token follow its share of the kv
    // heads (kv-pos-split), so the pool is the smallest (free / bytes per token)
    // lookup drafts on the GPU (QE_LOOKUP=1): the current sequence's history on every card (1 MB), before the pool
    lk_on_ = has_mtp() && (env_int("QE_LOOKUP", 1));  // QE_LOOKUP=0: off
    // a small card: the default reserve (1.5 GB per card outside the pool) is lowered, down to 0.5 GB, until the pool
    // holds a 32K context (the runtime buffers then grow into less room; VRAM pressure: vram_tick). QE_RESERVE_GB set or
    // QE_VRAM_ADAPT=0: kept as given. Before the YaRN reach, which sizes with the reserve too (review L6)
    for (auto& w : workers_) slack_ = std::max(slack_, w->region_slack());
    // 4-bit cache (QE_KV_BITS=4): the prefill's fp8 staging takes ~sb bytes per key of the context one conversation
    // reaches, beside the pool's tb per token: per card P tb + C sb <= F with C = min(want, P - slack - 2048). kv4_fit(want)
    // = that C (the served context with the staging counted); every context decision below uses it (review M2)
    const bool kv4 = workers_[0]->kv4();
    auto kv4_fit = [&](size_t want) {
        size_t c = want;
        for (size_t r = 0; r < workers_.size(); r++) {
            const size_t fr = workers_[r]->free_bytes(), res = reserve[r];
            const double F = fr > res ? (double)(fr - res) : 0.0, tb = (double)workers_[r]->slot_token_bytes(),
                         sb = (double)workers_[r]->kv4_stage_bytes_per_key() + 1.0;
            if ((double)want * sb + (double)(want + slack_ + 2048) * tb <= F) continue;
            const double pt = (F + (double)(slack_ + 2048) * sb) / (tb + sb);  // P with C = P - slack - 2048
            c = std::min(c, pt > (double)(slack_ + 4096) ? (size_t)(pt - slack_ - 2048) : (size_t)2048);
        }
        return c;
    };
    auto small_pool = [&]() { return kv4 ? kv4_fit(32768) < 32768 : pool_fit() < 32768 + slack_; };
    if (vram_adapt_ && !env_set("QE_RESERVE_GB") && small_pool()) {
        for (double gb : {1.0, 0.5}) {
            for (auto& r : reserve) r = std::min(r, (size_t)(gb * 1e9));
            if (!small_pool()) break;
        }
        printf("KV pool: the cards' memory past the 1.5 GB reserve held fewer than 32K tokens: reserve lowered to %.1f GB per card "
               "(QE_RESERVE_GB sets it)\n", reserve[0] / 1e9);
    }
    if (cfg_.max_pos > cfg_.native_ctx) {
        // a context above the native one (YaRN): what one conversation can reach in the pool, with the buffers sized
        // by the context (K-scale scratch, lookup histories) counted per position. A smaller reach lowers the context
        // and, when the factor was derived from it, the factor (static YaRN rescales every position: no larger than
        // needed); then the buffers are sized for the reach
        // (the bytes per position follow the LSA mode of the context: a smaller reach can switch D-LSA to block, which
        // needs more per position, so the reach is checked again for the lowered context)
        auto reach_of = [&](int ctx) {
            size_t reach = SIZE_MAX, slack = 0;
            for (size_t r = 0; r < workers_.size(); r++) {
                const size_t fx = reserve[r] + workers_[r]->ctx_fixed_bytes(ctx), fr = workers_[r]->free_bytes();
                const size_t per = workers_[r]->slot_token_bytes() + workers_[r]->ctx_bytes_per_pos(ctx) +
                                   (lk_on_ ? 4 * (nslots + 1) : 0);
                reach = std::min(reach, (fr > fx ? fr - fx : 0) / per);
                slack = std::max(slack, workers_[r]->region_slack());
            }
            reach = std::min(reach, cap_tokens);
            // (4-bit cache: kv4_fit keeps 2048 tokens past the slack, re-review N3)
            const size_t mg = slack + (kv4 ? 2048 : 0);
            return reach > mg + 1024 ? (reach - mg) / 1024 * 1024 : 0;
        };
        size_t reach = reach_of(cfg_.max_pos);
        if (reach < (size_t)cfg_.max_pos && reach > (size_t)cfg_.native_ctx) reach = std::min(reach, reach_of((int)reach));
        if (reach < (size_t)cfg_.max_pos) {
            const int ctx = std::max(cfg_.native_ctx, (int)reach);
            const double f = ctx > cfg_.native_ctx ? (double)ctx / cfg_.native_ctx : 0;
            printf("qengine: context %d does not fit the KV pool (one conversation reaches %zu tokens): context %d%s",
                   cfg_.max_pos, reach, ctx, yarn_auto_ ? "" : "\n");
            if (yarn_auto_) printf(", YaRN factor %.3f -> %.3f\n", cfg_.yarn, f);
            cfg_.max_pos = ctx;
            main_cap = std::min(main_cap, ctx);
            if (yarn_auto_ && f != cfg_.yarn) {
                cfg_.yarn = f;
                pool_->run([&](int r) { workers_[r]->set_rope(); });
            }
        }
        if (cfg_.max_pos > cfg_.native_ctx) pool_->run([&](int r) { workers_[r]->size_ctx(cfg_.max_pos); });
        else workers_[0]->lsa_unsized(reach);  // (LSA's buffers never sized: off, said once)
    }
    if (lk_on_) {
        const int mmin = env_int("QE_LK_MIN", 24);  // shorter matches: MTP drafts as well (k up to 7)
        const int lmax = env_set("QE_LK_LMAX") ? std::max(1, std::min(kMaxLookupK, env_int("QE_LK_LMAX", kMaxLookupK))) : kMaxLookupK;
        pool_->run([&](int r) { workers_[r]->lk_init(cfg_.max_pos + 64, mmin, lmax); });
        lkb_on_ = workers_[0]->lkb_on();
        lkb_rows_ = env_int("QE_LKB_ROWS", lkb_rows_);  // rows a batched step may grow to
        lkb_hold_ = env_int("QE_LKB_HOLD", lkb_hold_);  // steps without a find before MTP again
        lkb_min_ = env_int("QE_LKB_MIN", lkb_min_);     // fewest lookup drafts worth a step
        lkb_len_.assign(nslots, -1);
        lkb_miss_.assign(nslots, 0);
        lkb_dirty_.assign(nslots, 0);
        lkb_mode_.assign(nslots, 0);
        lkb_ema_.assign(nslots, 6.f);
        lkb_cool_.assign(nslots, 0);
    }
    if (dfl_on_ && dfl_req_ > 0) {  // auto (review M5): the drafter only if the requested context still fits after every term
        const size_t f = std::min(pool_fit(), cap_tokens) / 1024 * 1024;
        int ctx = (int)std::min<size_t>(std::min<size_t>(main_cap, cfg_.max_pos), f > slack_ ? f - slack_ : 0);
        if (kv4) {  // with the staging and the pool cap as the staging sizes them (re-review N3)
            ctx = (int)std::min<size_t>((size_t)ctx, kv4_fit((size_t)ctx));
            ctx = (int)std::min<size_t>((size_t)ctx, cap_tokens > slack_ + 2048 ? cap_tokens - slack_ - 2048 : 2048);
        }
        if (ctx < dfl_req_) {
            pool_->run([&](int r) { workers_[r]->dfl_unload(); });
            dfl_free_host();
            dfl_on_ = false;
            printf("DFlash2 drafter unloaded (QE_DRAFTER=auto): with it the context would be %d tokens, below the requested %d: "
                   "MTP drafts (QE_DRAFTER=dflash2 keeps it)\n", ctx, dfl_req_);
            fflush(stdout);
        }
    }
    // 4-bit cache (QE_KV_BITS=4): the prefill's fp8 staging of the keys is sized to the context one conversation can
    // reach: per card the pool P and the staging C keys share what is free, P tb + C sb <= F, C = min(want, P - slack)
    int kv4_cap = 0;
    if (kv4) {
        // (QE_POOL_TOKENS / QE_SLOTS cap the pool: no staging past what it can hold, review L8)
        const size_t want = std::min<size_t>((size_t)std::min<int>(main_cap, cfg_.max_pos),
                                             cap_tokens > slack_ + 2048 ? cap_tokens - slack_ - 2048 : 2048);
        const size_t c = kv4_fit(want);
        kv4_cap = (int)((c + 1023) / 1024 * 1024 + 1024);  // (a prefill chunk never reaches past the served context)
        pool_->run([&](int r) { workers_[r]->kv4_stage_alloc(kv4_cap); });
        printf("KV cache 4 bits: prefill staging for %d keys (%.0f MB per card)\n", kv4_cap,
               (double)workers_[0]->kv4_stage_bytes_per_key() * kv4_cap / 1048576.0);
    }
    const size_t fit = pool_fit();
    reserve_min_ = *std::min_element(reserve.begin(), reserve.end());
    pool_tokens_ = std::min(fit, cap_tokens) / 1024 * 1024;
    // If the model can load, the user may run it (user decision 2026-11-05): a small pool is a warning. The stop is only
    // where nothing can run: the workers' run-ahead slack plus one prefill chunk
    {
        size_t fmin = SIZE_MAX;
        for (auto& w : workers_) fmin = std::min(fmin, w->free_bytes());
        const size_t hard = slack_ + kChunk;
        if (pool_tokens_ < hard) {  // a clear stop, no abort
            fprintf(stderr, "qengine: not enough GPU memory for a KV cache: %.2f GB free on the smallest card after the weights and %d "
                    "sequence slots, %.1f GB of it kept as reserve; the pool would hold %zu tokens (at least %zu needed). Use fewer slots "
                    "(QE_MAX_SEQS, about %.0f MB of state each per card), more cards, or cards with more memory\n", fmin / 1e9, nslots,
                    reserve[0] / 1e9, pool_tokens_, hard, slot_each / 1048576.0);
            fflush(stderr);
            fflush(stdout);
            _exit(3);
        }
        if (pool_tokens_ < 8192 + slack_)
            fprintf(stderr, "qengine: WARNING: little GPU memory for a KV cache: the context is about %zu tokens (%.2f GB free on the "
                    "smallest card, %d sequence slots); fewer slots (QE_MAX_SEQS) or more cards leave room for more\n",
                    pool_tokens_ - slack_, fmin / 1e9, nslots);
    }
    max_ctx_ = (int)std::min<size_t>(std::min<size_t>(main_cap, cfg_.max_pos), pool_tokens_ - slack_);
    if (kv4_cap > 0) max_ctx_ = std::min(max_ctx_, kv4_cap - 1024);
    if (dfl_on_ && dfl_req_ > 0 && max_ctx_ < dfl_req_)  // auto's estimate missed (review M5): say so, with the way back
        printf("qengine: WARNING: with the DFlash2 drafter the context is %d tokens, below the requested %d: QE_DRAFTER=mtp "
               "serves the requested context\n", max_ctx_, dfl_req_);
    pool_->run([&](int r) { workers_[r]->alloc_pool(pool_tokens_); });
    pool_tokens0_ = pool_tokens_;
    if (lazy_slots_) {  // [dyn-slots-r5] the budget: the pool as mapped now (with one slot backed)
        pool_start_tokens_ = pool_tokens_;
        pool_start_end_.assign(workers_.size(), 0);
        bool vmm = true;
        for (size_t r = 0; r < workers_.size(); r++) {
            pool_start_end_[r] = workers_[r]->pool_vr_.mapped_bytes();
            vmm = vmm && workers_[r]->pool_vmm();
        }
        if (!vmm) {
            // [dyn-slots-r45fix] (review L8b) no grow can shrink a plain pool: lazy off; the slots that still map while every card
            // keeps its reserve are backed now, the count is cut there (the server sees the real count, as 2.0's fit)
            lazy_slots_ = false;
            int n = 1;
            for (; n < nslots; n++) {
                bool room = true;
                for (size_t r = 0; r < workers_.size(); r++)
                    room = room && workers_[r]->free_bytes() >= workers_[r]->slot_lazy_bytes() + reserve[r];
                std::vector<char> ok(workers_.size(), 0);
                if (room) pool_->run([&](int r) { ok[r] = workers_[r]->slot_map(n); });
                if (!room || std::find(ok.begin(), ok.end(), 0) != ok.end()) {
                    pool_->run([&](int r) { workers_[r]->slot_unmap(n); });
                    break;
                }
            }
            printf("dynamic slots off: the KV pool is one plain allocation (no VMM chunks to give back): %d of %d sequence slots backed "
                   "from the memory left\n", n, nslots);
            if (n < nslots) seqs_.resize(nslots = n);
        } else
            printf("dynamic slots: KV pool %zu tokens with 1 slot backed, %zu with all %d\n", pool_tokens_, ceiling_for(nslots), nslots);
    }
    if (vram_adapt_) {
        // out of memory on a worker thread (a GEMM workspace, a buffer, a graph) while the engine thread waits for the step:
        // the cached graphs of that card first, then the KV pool's chunks past every region (VRAM taken by others)
        g_pool_emergency = [this](Worker* w, size_t need) {
            for (size_t r = 0; r < workers_.size(); r++)
                if (workers_[r].get() == w) return emergency_release((int)r, need) > 0;
            return false;
        };
        pool_->run([&](int r) {
            gemm_set_oom_hook([](void* c) -> int {
                Worker* w = static_cast<Worker*>(c);
                cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(w->stream, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) { (void)cudaGetLastError(); return -1; }
                if (w->drop_graphs_count() > 0) return 1;
                return g_pool_emergency && g_pool_emergency(w, (size_t)256 << 20) ? 1 : 0;  // (0: nothing freed, stop retrying)
            }, workers_[r].get());
        });
    }
    use_slot(0);
    // the first conversation lands in slot 0: a region now keeps the warm-up graphs valid
    CHECK(ensure_cap(0, std::min<int>(65536, max_ctx_)), "KV pool");
    printf("KV pool: %zu tokens shared by %d sequence slots (max context %d)%s\n", pool_tokens_, nslots, max_ctx_,
           kvs_.on() ? " (kv heads split by position)" : "");
    if (kvs_.on())
        for (auto& w : workers_)
            printf("GPU%d: %zu B per pool token, regions take +%zu tokens\n", w->device, w->slot_token_bytes(),
                   w->region_slack());
}

int Engine::round_cap(int need) const {  // headroom so that a growing conversation moves rarely
    static const size_t head = env_ll("QE_POOL_HEADROOM", 4096);  // 16384 left 32 regions larger than a 2-GPU pool
    static const double frac = env_double("QE_POOL_GROW_FRAC", 0.25);
    const size_t want = ((size_t)need + head + (size_t)(need * frac) + 255) / 256 * 256;
    return (int)std::max<size_t>(need, std::min<size_t>(want, max_ctx_));
}

// The least a region grows to when the pool is tight: need plus a floor of headroom (QE_POOL_MIN_HEAD,
// default 2048, or need / 16 for long contexts). Growing by exactly need re-places the region on
// the next step again: every place() rewrites all its rows (the layout depends on the capacity, in
// chunks no longer than the growth) and drops its CUDA graphs (an agent session fell from 150 to 10 tok/s at 75K).
int Engine::min_cap(int need) const {
    static const size_t head = env_ll("QE_POOL_MIN_HEAD", 2048);
    const size_t want = ((size_t)need + std::max<size_t>(head, (size_t)need / 16) + 255) / 256 * 256;
    return (int)std::max<size_t>(need, std::min<size_t>(want, max_ctx_));
}

size_t Engine::free_after(int s) const {
    const Seq& q = seqs_[s];
    size_t nxt = pool_tokens_;
    for (size_t j = 0; j < seqs_.size(); j++)
        if ((int)j != s && seqs_[j].max_t > 0 && seqs_[j].off >= q.off) nxt = std::min(nxt, seqs_[j].off);
    for (auto& p : pres_)
        if (p.off >= q.off) nxt = std::min(nxt, p.off);
    return nxt - (q.off + units_of(q));
}

// occupied [begin, end) intervals of the pool: conversation regions and prefix regions
void Engine::used_intervals(std::vector<std::pair<size_t, size_t>>& out) const {
    out.clear();
    for (auto& x : seqs_)
        if (x.max_t > 0) out.push_back({x.off, x.off + units_of(x)});
    for (auto& p : pres_) out.push_back({p.off, p.off + units(p.n)});
    std::sort(out.begin(), out.end());
}

// KV rows of slot s that hold data: [0, pos), or for the prompt being prefilled also the rows
// written so far ([0, i) of its prefill state; pos and seq are only set when it finishes).
int Engine::held_rows(int s) const {
    const PrefillState* p = pf_of(s);
    return p ? std::max(seqs_[s].pos, p->i) : seqs_[s].pos;
}

// Moves / resizes slot s's region to (off, cap) keeping its rows, on every GPU.
void Engine::place(int s, size_t off, int cap) {
    Seq& q = seqs_[s];
    static const bool log = env_int("QE_POOL_LOG", 0);
    if (log)
        printf("pool: slot %d [%zu +%d) -> [%zu +%d), %d rows%s\n", s, q.off, q.max_t, off, cap, held_rows(s),
               q.active ? " (active)" : ""), fflush(stdout);
    // the region holds the own rows [split, cap): cap is the logical capacity
    const int rows_old = rows_of(q), rows_new = cap > 0 ? cap - q.split : 0;
    CHECK(rows_new >= 0, "place: capacity %d below the shared prefix %d", cap, q.split);
    if (q.max_t > 0 && cap > q.max_t) n_grow_++;
    else if (q.max_t > 0 && q.off != off) n_move_++;
    if (q.max_t > 0 && (q.off != off || q.max_t != cap)) {
        const int rows = std::min(std::min(rows_old, rows_new), std::max(0, held_rows(s) - q.split) + 2 * kMaxSpecK + 4);
        pool_->run([&](int r) { workers_[r]->move_region(q.off, rows_old, off, rows_new, q.split, rows); });
    }
    q.off = off;
    q.max_t = cap;
    pool_->run([&](int r) {
        workers_[r]->set_region(s, off, rows_new);
        workers_[r]->clear_graphs(s);
    });
}

// Regions packed from offset 0, address order kept: every move goes down behind the regions
// already packed, so no region's rows are overwritten before they move.
void Engine::compact() {
    std::vector<int> order;
    for (size_t j = 0; j < seqs_.size(); j++)
        if (seqs_[j].max_t > 0) order.push_back(j);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return seqs_[a].off < seqs_[b].off; });
    std::vector<std::pair<size_t, size_t>> fixed;  // prefix regions stay where they are
    for (auto& p : pres_) fixed.push_back({p.off, p.off + units(p.n)});
    std::sort(fixed.begin(), fixed.end());
    size_t cur = 0;
    for (int j : order) {
        const size_t rows = units_of(seqs_[j]);
        for (auto& f : fixed)
            if (cur < f.second && cur + rows > f.first) cur = f.second;
        if (seqs_[j].off != cur) place(j, cur, seqs_[j].max_t);
        cur += rows;
    }
}

// First gap that holds `want` tokens without overlapping any region, slot s's own included (its
// rows move there): s is placed in it.
bool Engine::place_in_gap(int s, int want) {
    std::vector<std::pair<size_t, size_t>> used;
    used_intervals(used);
    used.push_back({pool_tokens_, pool_tokens_});
    const size_t rows = units(want - seqs_[s].split);
    size_t cur = 0;
    for (auto& u : used) {
        if (u.first >= cur + rows) {
            place(s, cur, want);
            return true;
        }
        cur = std::max(cur, u.second);
    }
    return false;
}

bool Engine::try_grow(int s, int want) {
    Seq& q = seqs_[s];
    // pool units the region grows by: its own rows cost rows + slack (kv-pos-split), so a region
    // that holds no own rows yet (max_t == split: everything read from the prefix) needs the slack too
    const size_t grow = units(want - q.split) - units_of(q);
    if (q.max_t > 0 && free_after(s) >= grow) {  // room right behind it
        place(s, q.off, want);
        return true;
    }
    if (place_in_gap(s, want)) return true;
    compact();
    if (q.max_t > 0 && free_after(s) >= grow) {
        place(s, q.off, want);
        return true;
    }
    if (place_in_gap(s, want)) return true;
    // s holds rows and the free room is split around regions above it (e.g. a prompt resuming
    // from an idle slot's snapshot low in the pool with an active sequence above it, or that
    // sequence growing below the prompt's region): after compact() the room below s is gone;
    // move the regions above s up to the pool end, the room gathers right behind s
    if (q.max_t <= 0) return false;
    std::vector<std::pair<size_t, size_t>> used;
    used_intervals(used);
    size_t total = grow;
    for (auto& u : used) total += u.second - u.first;
    if (total > pool_tokens_) return false;
    pack_up_above(s);
    if (free_after(s) >= grow) {
        place(s, q.off, want);
        return true;
    }
    return false;
}

// Regions above slot s move up as far as they go (from the top, address order kept: each move
// goes up into room already vacated, so no rows are overwritten before they move); prefix
// regions stay where they are.
void Engine::pack_up_above(int s) {
    const size_t off_s = seqs_[s].off;
    std::vector<int> order;
    for (size_t j = 0; j < seqs_.size(); j++)
        if ((int)j != s && seqs_[j].max_t > 0 && seqs_[j].off > off_s) order.push_back(j);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return seqs_[a].off > seqs_[b].off; });
    std::vector<std::pair<size_t, size_t>> fixed;
    for (auto& p : pres_) fixed.push_back({p.off, p.off + units(p.n)});
    size_t lim = pool_tokens_;
    for (int j : order) {
        const size_t rows = units_of(seqs_[j]);
        size_t end = lim;
        for (bool moved = true; moved;) {
            moved = false;
            for (auto& f : fixed)
                if (end > f.first && end < f.second + rows) {
                    end = f.first;
                    moved = true;
                }
        }
        if (end >= rows && end - rows > seqs_[j].off) place(j, end - rows, seqs_[j].max_t);
        lim = seqs_[j].off;
    }
}

// Slot s gets room for `need` positions: grows in place, else moves to a free gap (compacting the
// pool first if needed); else inactive conversations give back their unused room, active ones
// their headroom, and the least recently used inactive ones are archived (host memory / disk) and
// dropped from the GPU. Never evicts `protect` slots. false: the pool cannot hold it.
bool Engine::ensure_cap(int s, int need, const std::vector<int>& protect, Room mode) {
    if (need > max_ctx_) return false;
    if (seqs_[s].max_t >= need) return true;
    finish();
    const int want = round_cap(need), floor = min_cap(need);
    if (try_grow(s, want)) return true;
    // inactive slots: trim to their contents
    for (size_t j = 0; j < seqs_.size(); j++) {
        Seq& x = seqs_[j];
        const int keep = x.pos ? std::min(x.max_t, (x.pos + 2 * kMaxSpecK + 4 + 1023) / 1024 * 1024) : 0;
        if ((int)j != s && !x.active && x.max_t > keep) place(j, x.off, keep);
    }
    if (try_grow(s, want) || try_grow(s, floor)) return true;
    // active slots: trim their headroom down to the floor (min_cap: below it they would grow again
    // within a few steps); the prompt being prefilled keeps room for all of it
    auto trim_active = [&](bool tight) {
        for (size_t j = 0; j < seqs_.size(); j++) {
            Seq& x = seqs_[j];
            if ((int)j == s || !x.active || pf_of(j)) continue;
            const int end = x.pos + 2 * kMaxSpecK + 4;
            const int keep = std::min(x.max_t, tight ? (end + 255) / 256 * 256 : min_cap(end));
            if (keep > x.pos && x.max_t > keep) place(j, x.off, keep);
        }
    };
    if (mode != FREE) trim_active(false);
    // shared prefix regions nobody reads go first (cheap: they come back from their host copy;
    // evicting a conversation detaches it, so they are retried after every eviction); then
    // inactive conversations, least recently used first, every conversation alike (user decision
    // 2026-11-12; the evicted context goes to the archive). They go before s grows by
    // less than the floor: a region squeezed to exactly need is re-placed on every step.
    while (true) {
        if (try_grow(s, want) || try_grow(s, floor)) return true;
        if (drop_lru_prefix()) continue;
        if (give_back(s)) continue;  // [dyn-slots-r5] empty slots' state back to the pool first
        if (!evict_one(s, protect)) break;
    }
    // nothing left to evict: the active slots give back their floor too, and s takes the most
    // headroom that fits (halving from the floor down to exactly need). Decode steps pause a
    // conversation instead (room_or_pause): this is for a sequence alone in the pool.
    if (mode != SQUEEZE) return false;
    trim_active(true);
    for (int h = floor - need; h >= 256; h /= 2)
        if (try_grow(s, std::min(max_ctx_, (need + h + 255) / 256 * 256))) return true;
    if (try_grow(s, need)) return true;
    // (rate-limited: a caller that keeps stepping a sequence without room asks again every call)
    static long n_full = 0;
    const long k = ++n_full;
    if (k <= 10 || k % 1000 == 0)
        fprintf(stderr, "KV pool full: %d tokens needed for slot %d (pool %zu)%s\n", need, s, pool_tokens_,
                k == 10 ? " (further messages every 1000th)" : "");
    return false;
}

// Archive and drop the least recently used idle conversation (see ensure_cap); false: none left.
bool Engine::evict_one(int keep_slot, const std::vector<int>& protect) {
    int v = -1;
    for (size_t j = 0; j < seqs_.size(); j++) {
        const Seq& x = seqs_[j];
        if ((int)j == keep_slot || x.active || x.max_t == 0) continue;
        if (std::find(protect.begin(), protect.end(), (int)j) != protect.end()) continue;
        if (v < 0 || x.used < seqs_[v].used) v = j;
    }
    if (v < 0) return false;
    const int keep_cur = cur_;
    use_slot(v);
    archive_slot(v);  // host memory / disk: a later request resumes it from there
    n_evict_++;
    if (workers_[0]->lsa_on() && workers_[0]->lsa_owner() == v) {  // LSA: the index waits for this conversation
        lsa_toks_ = seqs_[v].seq;
        lsa_sk_ = seqs_[v].sk;
        for (auto& w : workers_) w->lsa_detach();
    }
    seqs_[v].pos = 0;
    seqs_[v].seq.clear();
    use_slot(keep_cur);
    detach(v);
    place(v, seqs_[v].off, 0);
    return true;
}

