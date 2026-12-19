// 27B engine (Engine: scheduler, slots, archive): decode calibration. Lines 5915-6138 of engine.cpp before the q27 split.
// Holds: decode_calibrate (QE_DECODE_COMM=auto and the comm probe).
// Piece of engine.cpp, included there at file scope in the old order; not a standalone file.
// QE_DECODE_COMM=auto (club-3090 #1926), as Flash-Next's (flash_capi.cpp decode_calibrate): real decode steps of this
// model, P2P SM stores into the peers vs pinned host memory, single sequence and 4 batched sequences separately; the
// faster path per mode (host only when faster by QE_DECODE_CAL_MARGIN), both timings logged. Dummy prompt, greedy,
// lookup off; both paths give bit-identical tokens. reset() afterwards; P2P everywhere frees the host candidates.
void Engine::decode_calibrate() {
    // its reset()s must not forget the disk cache found at start (only files then: nothing in host memory or pinned)
    struct KeepDisk {
        Engine& e;
        std::list<KvArchive> a;
        size_t used;
        explicit KeepDisk(Engine& x) : e(x), a(std::move(x.archives_)), used(x.disk_used_) { e.archives_.clear(); }
        ~KeepDisk() { e.archives_ = std::move(a); e.disk_used_ = used; }
    } keep_disk(*this);
    if (!comm_.dcal) {  // (comm_free_p2p clears it: no peer access, nothing to time, review L3)
        if (comm_.p2p && comm_.dhost)  // forced QE_DECODE_COMM=host: the same set_dpath rules
            pool_->run([&](int r) { workers_[r]->set_dpath(comm_.dxfer, comm_.dxfer); });
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    // the background pinning (archive pool slabs, snapshot buffers) held while the steps run: their memset + register
    // made the 27B c=1 legs swing ~30 % (host faster in 2 of 4 rounds by chance); resumed on every exit
    struct Hold {
        Engine* e;
        bool timed_out = false;  // (review round 3 R8: then the result is not cached)
        explicit Hold(Engine* x) : e(x) {
            timed_out = !e->hpool_.pause(true);
            e->snap_pause_ = true;
            const int n = std::max(0, env_int("QE_DECODE_CAL_PAUSE_MS", 3000)) / 10;
            for (int i = 0; i < n && e->snap_busy_; i++) usleep(10000);
            if (e->snap_busy_) {
                timed_out = true;
                fprintf(stderr, "[comm] decode calibration: snapshot pinning still busy after %d ms (timings may be noisy)\n",
                        n * 10);
            }
        }
        ~Hold() { e->hpool_.pause(false); e->snap_pause_ = false; }
    };
    std::unique_ptr<Hold> hold;
    const int steps = std::max(4, env_int("QE_DECODE_CAL_STEPS", 12)), warm = std::max(2, env_int("QE_DECODE_CAL_WARM", 3));
    const double margin = env_double("QE_DECODE_CAL_MARGIN", 0.05);
    // QE_DECODE_CAL_ROUNDS (4) interleaved rounds of a P2P leg and a host leg, the median per path; host only when its
    // median is faster by the margin AND it won at least 3 of 4 rounds: 27B c=1 on our box runs in phases (whole
    // runs at ~9.3 or ~12 ms/step on either path), so a single or best-of-two leg could flip the pick; a board where
    // one path is far faster wins every round
    const int rounds = std::max(1, env_int("QE_DECODE_CAL_ROUNDS", 4));
    auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        const size_t n = v.size();
        return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    };
    int hwins[2] = {0, 0};
    const int k = std::max(0, env_int("QE_DECODE_CAL_K", 3));
    const int nb = num_slots() >= 4 ? 4 : 0;
    const std::string dkey = comm_decode_key(devs_.data(), (int)workers_.size(), comm_.p2p, "27B", model_dir_, k, nb, steps, warm, margin,
                                             "slots " + std::to_string(num_slots()) + " ctx " + std::to_string(req_ctx_));
    {  // the start-up cache (comm_cache.h): the same cards, links, driver, build and model measured before
        DecodeCal dc;
        if (!comm_.dcal_fresh && comm_decode_cache_get(dkey, dc)) {
            pool_->run([&](int r) { workers_[r]->set_dpath(dc.x[0], dc.x[1]); });
            if (dc.x[0] == kXferP2P && dc.x[1] == kXferP2P) {
                pool_->run([&](int r) { workers_[r]->free_dhost(); });
                comm_free_decode_host(comm_);
            }
            comm_.dxfer = dc.x[0];
            comm_decode_cache_log(dc);
            return;
        }
    }
    hold.reset(new Hold(this));  // (measuring: the background pinning waits)
    // nothing of the calibration stays (review M1): the legs run with a fixed draft count (adapt_ 0: no spec graph is
    // captured inside a timed window, the dummy prompt's acceptance never reaches the adaptive draft count), and the
    // adaptive-k statistics, the step-time model and the counters go back to their values from before
    struct Keep {
        Engine* e;
        double an[kMaxSpecK + 2], ad[kMaxSpecK + 2], rs[5], c0, c1;
        int adapt, kh;
        long long lks, lkr, lkt, sa, n[6], lb[5];
        std::vector<std::array<long long, 5>> ds;
        explicit Keep(Engine* x) : e(x) {
            memcpy(an, e->acc_num_, sizeof an), memcpy(ad, e->acc_den_, sizeof ad), memcpy(rs, e->rs_, sizeof rs);
            c0 = e->cost0_, c1 = e->cost1_, adapt = e->adapt_, kh = e->k_heur_;
            lks = e->lk_steps_, lkr = e->lk_rows_, lkt = e->lk_tok_, sa = e->steps_all_;
            const long long* m[6] = {&e->n_grow_, &e->n_move_, &e->n_evict_, &e->n_pause_, &e->n_unpause_, &e->n_release_};
            for (int i = 0; i < 6; i++) n[i] = *m[i];
            for (auto& q : e->seqs_) ds.push_back({q.ds[0], q.ds[1], q.ds[2], q.ds[3], q.ds[4]});
            const long long* l[5] = {&e->lkb_steps_, &e->lkb_rows_sum_, &e->lkb_tok_, &e->lkb_bsteps_, &e->lkb_slotsteps_};
            for (int i = 0; i < 5; i++) lb[i] = *l[i];
            e->adapt_ = 0;
        }
        ~Keep() {
            memcpy(e->acc_num_, an, sizeof an), memcpy(e->acc_den_, ad, sizeof ad), memcpy(e->rs_, rs, sizeof rs);
            e->cost0_ = c0, e->cost1_ = c1, e->adapt_ = adapt, e->k_heur_ = kh;
            e->lk_steps_ = lks, e->lk_rows_ = lkr, e->lk_tok_ = lkt, e->steps_all_ = sa;
            long long* m[6] = {&e->n_grow_, &e->n_move_, &e->n_evict_, &e->n_pause_, &e->n_unpause_, &e->n_release_};
            for (int i = 0; i < 6; i++) *m[i] = n[i];
            for (size_t i = 0; i < ds.size() && i < e->seqs_.size(); i++)
                for (int j = 0; j < 5; j++) e->seqs_[i].ds[j] = ds[i][j];
            long long* l[5] = {&e->lkb_steps_, &e->lkb_rows_sum_, &e->lkb_tok_, &e->lkb_bsteps_, &e->lkb_slotsteps_};
            for (int i = 0; i < 5; i++) *l[i] = lb[i];
        }
    };
    std::unique_ptr<Keep> keep(new Keep(this));
    const bool conc0 = concurrent_;
    std::vector<int> ids(96);
    for (int i = 0; i < (int)ids.size(); i++) ids[i] = 1000 + (int)((i * 7919u + 13u) % 60000u);
    std::vector<int> out(64 * 4), cnt(4);
    CommBusyWatch bwatch(devs_.data(), (int)workers_.size());  // (other processes' GPU use, polled after every leg: comm_cache.h)
    bwatch.start(comm_now_us());
    auto leg = [&](int x, bool batched, int xh = -1) -> double {  // xh: attention exchanges (-1: with x)
        const unsigned long long ls = comm_now_us();
        struct Poll { CommBusyWatch& w; unsigned long long t; ~Poll() { w.poll(t); } } poll{bwatch, ls};
        pool_->run([&](int r) { workers_[r]->set_dpath(x, x, xh); });
        set_concurrent(batched);
        std::vector<int> slots;
        for (int i = 0; i < (batched ? nb : 1); i++) {
            std::vector<int> q = ids;
            q[0] += i;
            if (start(q.data(), (int)q.size(), k) < 0) return -1.0;
            slots.push_back(last_slot());
            set_no_lookup(slots.back(), true);
        }
        auto one = [&] {
            if (batched) step_batch(slots.data(), (int)slots.size(), out.data(), cnt.data());
            else spec_step(out.data());
        };
        for (int i = 0; i < warm; i++) one();
        const auto a = std::chrono::steady_clock::now();
        for (int i = 0; i < steps; i++) one();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count() / steps;
        for (int sl : slots) set_no_lookup(sl, false);  // (lookup back on for the slots: nothing of the calibration stays)
        reset();
        return ms;
    };
    double tp[2] = {-1, -1}, th[2] = {-1, -1};
    int pick[2] = {kXferP2P, kXferP2P};
    const unsigned long long t0us = comm_now_us();  // (the busy check: GPU use by other processes since here)
    bool noisy = false;  // not cached: the pinning wait timed out (27B) or an extra leg failed
    noisy = hold && hold->timed_out;
    bool ok = true;
    for (int b = 0; b < (nb ? 2 : 1) && ok; b++) {
        std::vector<double> vp, vh;
        for (int r = 0; r < rounds && ok; r++) {
            const double p2 = leg(kXferP2P, b), h2 = leg(kXferHost, b);
            if (p2 < 0 || h2 < 0) ok = false;
            vp.push_back(p2), vh.push_back(h2);
            hwins[b] += h2 < p2;
        }
        if (!ok) break;
        tp[b] = median(vp), th[b] = median(vh);
        pick[b] = th[b] < (1.0 - margin) * tp[b] && hwins[b] >= rounds - rounds / 4 ? kXferHost : kXferP2P;
    }
    if (!ok) pick[0] = pick[1] = kXferP2P;
    if (!nb) pick[1] = pick[0];
    // a mixed pick runs the host mode's collectives with the attention exchanges on P2P (one flag set per run): a
    // combination the legs did not time; two more rounds time it, and the mode goes back to P2P unless it still wins
    // by the margin (review round 2 N5)
    char mixed[200] = "";
    if (ok && nb && pick[0] != pick[1]) {
        const int b = pick[0] == kXferHost ? 0 : 1;
        // two interleaved pairs (P2P leg, mixed leg); the mixed pick stays only when it wins both by the margin
        // (review round 3 R6: a single fast-phase pair against an older median could keep it)
        std::vector<double> vm, vq;
        int mw = 0;
        for (int r = 0; r < 2 && ok; r++) {
            const double q2 = leg(kXferP2P, b), m2 = leg(kXferHost, b, 0);
            if (q2 < 0 || m2 < 0) ok = false;
            vq.push_back(q2), vm.push_back(m2);
            mw += m2 < (1.0 - margin) * q2;
        }
        const double mm = ok ? median(vm) : -1.0, mq = ok ? median(vq) : -1.0;
        const bool keep = ok && mw == 2;
        if (ok)
            snprintf(mixed, sizeof mixed, "; mixed pick: %s host memory with P2P attention exchanges %.2f ms/step vs P2P %.2f "
                     "(won %d/2): %s", b ? "batched" : "single sequence", mm, mq, mw, keep ? "kept" : "back to P2P");
        else  // (#22: a leg that did not run prints n/a, not -1.00 ms/step)
            snprintf(mixed, sizeof mixed, "; mixed pick: %s host memory with P2P attention exchanges n/a (a leg failed): back "
                     "to P2P", b ? "batched" : "single sequence");
        if (!keep) pick[b] = kXferP2P;
        if (!ok) pick[0] = pick[1] = kXferP2P, ok = true, noisy = true;  // (a failed extra leg: P2P, not cached)
    }
    pool_->run([&](int r) { workers_[r]->set_dpath(pick[0], pick[1]); });
    if (pick[0] == kXferP2P && pick[1] == kXferP2P) {
        pool_->run([&](int r) { workers_[r]->free_dhost(); });
        comm_free_decode_host(comm_);
    }
    comm_.dxfer = pick[0];
    set_concurrent(conc0);
    reset();
    if (lazy_slots_) {  // [dyn-slots-r5] the calibration's batched slots give their state back (slot 0 selected again first)
        use_slot(0);
        give_back(-1);
    }
    if (ok) {
        // not cached (measured again at the next start): rounds that disagree, or another compute process on the cards
        // (review M2)
        // review round 2 (N3): only a host pick that was not unanimous is refused (the risky direction); a P2P pick
        // (host median not faster by the margin) is cached whatever the round count
        bool split = false;
        for (int b = 0; b < (nb ? 2 : 1); b++) split |= pick[b] == kXferHost && hwins[b] != rounds;
        std::string why;
        if (split || noisy || comm_cache_busy(devs_.data(), (int)workers_.size(), why, t0us, &bwatch)) {
            fprintf(stderr, "[comm] decode collectives: calibration not cached (%s)\n",
                    split ? "host pick not unanimous" : noisy ? "noisy: background pinning or a failed extra leg" : why.c_str());
        } else {
            DecodeCal dc;
            dc.x[0] = pick[0], dc.x[1] = pick[1];
            for (int b = 0; b < 2; b++) dc.tp[b] = tp[b], dc.th[b] = th[b];
            comm_decode_cache_put(dkey, dc);
        }
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    auto nm = [](int x) { return x == kXferHost ? "pinned host memory" : "P2P SM stores"; };
    char bl[420] = "";
    if (nb) snprintf(bl, sizeof bl, "; batched (%d sequences): %s (P2P %.2f, host memory %.2f ms/step, host faster in %d/%d)", nb,
                     nm(pick[1]), tp[1], th[1], hwins[1], rounds);
    if (*mixed) strncat(bl, mixed, sizeof bl - strlen(bl) - 1);
    if (ok)
        fprintf(stderr, "[comm] decode collectives (QE_DECODE_COMM=auto, real decode steps, median of %d interleaved rounds of %d): single "
                        "sequence: %s (P2P %.2f, host memory %.2f ms/step, host faster in %d/%d)%s; calibration %.0f ms\n", rounds, steps, nm(pick[0]), tp[0], th[0], hwins[0], rounds, bl, ms);
    else
        fprintf(stderr, "[comm] decode collectives (QE_DECODE_COMM=auto): calibration could not run a decode step, P2P SM stores "
                        "(%.0f ms)\n", ms);
}

