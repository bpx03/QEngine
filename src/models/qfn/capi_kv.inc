// Flash-Next / Qwen4 C API: KV pool and host archive. Lines 1137-2433 of flash_capi.cpp before the R5 split.
// Holds: FE: pool regions, eviction, NaN guard, reclaim, archive xfer, host-memory pressure, sync, pinned prefixes.
// Piece of capi.cpp, included inside struct FE after capi_state.inc.
    // ---- KV pool regions (periods of 1536 positions = 512 rows on every card)
    int periods_for(int tokens) const { return std::max(1, (tokens + period - 1) / period); }
    // KV in RAM (lazy pinning): the pool may grow to what the host can still pin; never below the regions in use
    void refresh_np() {
        int top = 0;
        for (auto& q : sl) if (q.cap) top = std::max(top, q.base + q.cap);
        int v = W[0]->periods();
        for (int r = 0; r < ng; r++) v = std::min(v, W[r]->kv_ram_periods());
        np = std::max(top, v);
        if (np_cap > 0) np = std::max(top, std::min(np, np_cap));
    }
    void update_top() {
        int top = 0;
        long long act = 0;
        for (auto& q : sl) {
            if (q.cap) top = std::max(top, q.base + q.cap);
            if (q.cap && q.active) act += (long long)q.cap * period;
        }
        const bool ram = W[0]->kv_stream();
        {  // debug FLASH_KV_TOP_LOG=1: the pool top (all regions) vs the regions' caps and the active ones
            static const bool lg = env_int("FLASH_KV_TOP_LOG", 0) != 0;
            static int last = -1;
            if (lg && top != last) {
                long long caps = 0;
                int ns = 0;
                for (auto& q : sl) if (q.cap) { caps += q.cap; ns++; }
                fprintf(stderr, "[kvtop] top %d periods (%.2fM positions), %d regions holding %.2fM positions, active %.2fM\n", top,
                        (double)top * period / 1e6, ns, (double)caps * period / 1e6, act / 1e6);
                last = top;
            }
        }
        job = [&](int r) {
            if (ram) W[r]->set_kv_active(act);
            W[r]->set_kv_top(top);
            W[r]->kv_claim(0);  // expert-cache slots below the top -> KV (KV in RAM: block-cache entries of the active ones)
        };
        run("update_top");
    }
    // valid KV positions of a slot (its tokens + the rows of a step past them)
    int kv_len(const Slot& q) const { return std::min(q.cap * period, (int)q.hist.size() + MAXP + 1); }
    // first gap of `need` periods not used by any slot but `skip`
    int find_gap(int need, int skip) const {
        std::vector<std::pair<int, int>> used;
        for (int i = 0; i < (int)sl.size(); i++)
            if (i != skip && sl[i].cap) used.push_back({sl[i].base, sl[i].base + sl[i].cap});
        std::sort(used.begin(), used.end());
        int at = 0;
        for (auto& [a, b] : used) {
            if (a - at >= need) return at;
            at = std::max(at, b);
        }
        return np - at >= need ? at : -1;
    }
    void move_region(int s, int to) {
        Slot& q = sl[s];
        if (q.base == to) return;
        ppb_settle();  // mode B: steps run ahead of hist write rows past kv_len (review pp L2)
        int n = kv_len(q);
        if (pph && pph->st && pph->slot == s) {  // a pipelined prompt writes this region: its rows past hist move too
            pp_quiesce();
            n = std::min(q.cap * period, std::max(n, pph->t1));
        }
        if (ppb)  // mode B: a prompt of this slot in the stage queues finishes first (its rows past hist move too)
            for (auto& x : pfs)
                if (x.slot == s && x.job) {
                    ppb_quiesce(s, false);
                    n = std::min(q.cap * period, std::max(n, x.n));
                }
        const int from = q.base;
        job = [&](int r) { W[r]->kv_move(from, to, n); };
        run("move_region");
        q.base = to;
        n_move++;
        if (log) fprintf(stderr, "[qflash] pool: slot %d moved %d -> %d (%d tokens)\n", s, from, to, n);
    }
    // pack the regions of all slots but `skip` from the bottom (moves go down only)
    void compact(int skip) {
        std::vector<int> ord;
        for (int i = 0; i < (int)sl.size(); i++)
            if (i != skip && sl[i].cap) ord.push_back(i);
        std::sort(ord.begin(), ord.end(), [&](int a, int b) { return sl[a].base < sl[b].base; });
        int at = 0;
        for (int i : ord) {
            if (sl[i].base > at) move_region(i, at);
            at = sl[i].base + sl[i].cap;
        }
    }
    // [q4-d3-nan-rev M1] the pool top reaches the big-batch tails of the KV arrays (TP prefill batches drop to
    // pf_batch_mid rows: 8192 -> 4096 on 2 cards), but the regions packed from the bottom would end below them: pack them
    // down before prompt s's first batch. Without the expert cache (the Qwen4 auto-sized pool: every group resident)
    // reclaim_idle never runs, so an idle conversation above the line kept the batches small until demand evicted it.
    // Only with no other prompt in flight, no pipeline / stage prompt and no D3 band lent (np_cap); D2D moves of the
    // regions below the top (idle ones and the starting prompt's own, kv_len rows each). FLASH_PF_PACK=0: off
    long long n_pack = 0;
    bool pack_for_big(int s) {
        static const bool on = env_int("FLASH_PF_PACK", 1) != 0;
        if (!on || ppb || np_cap > 0 || (pph && pph->st) || W[0]->kv_stream()) return false;
        for (auto& x : pfs)
            if (x.slot != s) return false;
        int top = 0, caps = 0;
        for (auto& q : sl)
            if (q.cap) { top = std::max(top, q.base + q.cap); caps += q.cap; }
        if (caps >= top) return false;  // packed already
        bool off = false, fits = true;
        for (Worker* w : W) {
            if (!w->pf_big_on()) return false;
            off |= !w->al_room_below((long long)top * period);
            fits &= w->al_room_below((long long)caps * period);
        }
        if (!off || !fits) return false;
        const double t = now_ms();
        drain();
        if (bin) bdrop();  // (a batched step launched ahead may write a region that moves)
        const int nm0 = (int)n_move;
        compact(-1);
        update_top();
        rebind();
        n_pack++;
        int top1 = 0;
        for (auto& q : sl) if (q.cap) top1 = std::max(top1, q.base + q.cap);
        fprintf(stderr, "[qflash] pool: regions packed down for the big prefill batches (%d moves), pool top %d -> %d of %d periods (%.1f ms)\n",
                (int)n_move - nm0, top, top1, np, now_ms() - t);
        return true;
    }
    // s grows in place to `need` periods by moving the idle regions in its way (not generating, not `protect`) to the
    // lowest gaps outside [s.base, s.base + need) and outside every current region, when that leaves the pool top no
    // higher than moving s to the first gap that fits. KV in VRAM: the expert cache only uses the pool above the top, and a growing main moved to the first gap
    // lands above every subagent region (top 238 of 256 periods for a 75-period main, until the
    // reclaim). Targets are free rows, so no copy lands on rows in use. false: nothing moved
    bool displace_above(int s, int need, const std::vector<int>& protect) {
        if (W[0]->kv_stream()) return false;  // KV in RAM: the top holds no expert cache; moving s is the smaller host copy
        const Slot& q = sl[s];
        if (q.base + need > np) return false;
        std::vector<int> blk;
        std::vector<std::pair<int, int>> used{{q.base, q.base + need}};
        int top_s = 0;  // the top when s moves instead
        for (int i = 0; i < (int)sl.size(); i++) {
            if (i == s || !sl[i].cap) continue;
            top_s = std::max(top_s, sl[i].base + sl[i].cap);
            if (sl[i].base < q.base + need && sl[i].base + sl[i].cap > q.base + q.cap) {
                if (sl[i].active || sl[i].paused || std::find(protect.begin(), protect.end(), i) != protect.end()) return false;
                blk.push_back(i);
            }
            used.push_back({sl[i].base, sl[i].base + sl[i].cap});  // (blockers too: no target overlaps current rows)
        }
        if (blk.empty()) return false;
        const int at_s = find_gap(need, s);
        top_s = at_s < 0 ? np : std::max(top_s, at_s + need);
        std::sort(blk.begin(), blk.end(), [&](int a, int b) { return sl[a].base < sl[b].base; });
        std::vector<int> to;
        int top = 0;
        for (int i : blk) {  // plan: the lowest gap for each, in order
            std::sort(used.begin(), used.end());
            int at = 0, g = -1;
            for (auto& [a, b] : used) {
                if (a - at >= sl[i].cap) { g = at; break; }
                at = std::max(at, b);
            }
            if (g < 0 && np - at >= sl[i].cap) g = at;
            if (g < 0) return false;
            to.push_back(g);
            used.push_back({g, g + sl[i].cap});
        }
        int after = q.base + need;  // the top once they moved (their old rows free)
        for (int i = 0; i < (int)sl.size(); i++)
            if (i != s && sl[i].cap && std::find(blk.begin(), blk.end(), i) == blk.end()) after = std::max(after, sl[i].base + sl[i].cap);
        for (size_t k = 0; k < blk.size(); k++) after = std::max(after, to[k] + sl[blk[k]].cap);
        if (after > top_s) return false;
        if (after == top_s && at_s >= 0) {  // a tie: the smaller copy moves (blockers only when they hold no more rows than s: review L2; s needs a gap of its own: qfn_fix136 review M1)
            long long bt = 0;
            for (int i : blk) bt += kv_len(sl[i]);
            if (bt > kv_len(q)) return false;
        }
        for (auto& [a, b] : used) top = std::max(top, b);
        job = [&](int r) { W[r]->set_kv_top(top); W[r]->kv_claim(0); };  // the target rows leave the expert cache first
        run("displace_above");
        for (size_t k = 0; k < blk.size(); k++) move_region(blk[k], to[k]);
        if (log) fprintf(stderr, "[qflash] pool: slot %d grows in place, %zu idle region%s moved out of its way (top %d, %d if it moved)\n", s,
                         blk.size(), blk.size() > 1 ? "s" : "", after, top_s);
        return true;
    }
    // region of slot s holds `tokens` positions (+ reserve): grows in place, moves to a gap, packs the others or
    // evicts idle slots (not `protect`); the slot bound to the single-sequence path is re-bound after any move
    // [q35-lookup] slot s's region holds `tokens` positions (+ reserve), growing only in place into free periods above
    // it: no other region moves and nothing is evicted for drafts
    bool fits_now(int s, int tokens) {
        refresh_np();
        if (tokens > np * period) return false;
        Slot& q = sl[s];
        const int need = std::min(np, periods_for(tokens + reserve));
        if (q.cap >= need) return true;
        if (!q.cap || q.base + need > np) return false;
        for (int i = 0; i < (int)sl.size(); i++)
            if (i != s && sl[i].cap && sl[i].base < q.base + need && sl[i].base + sl[i].cap > q.base + q.cap) return false;
        return ensure_region(s, tokens);  // (the in-place branch: free_above)
    }
    // ---- [q4-ondemand] admission-time placement (FLASH_EC_REFILL): a new region that would raise the pool top far enough to
    // make the expert cache short (live slots below the cold groups that want one) while it is not short now first sends
    // idle conversations to the archive, least recently used first (every conversation alike), each only when that lowers
    // the top the new region ends at, and only with a whole archive copy or a write within the request's bound (the larger
    // of FLASH_DYN_WRITE_MB and the incoming prompt's own bytes per card). Archive on, KV in VRAM;
    // no compaction here (ensure_region packs when it needs a gap). Before, an idle conversation left only by the timers
    // of reclaim_idle, after the new prompt's prefill had taken the expert cache's slots ([ondemand-m] M1)
    int p1_live[16] = {}, p1_dem[16] = {};
    long long n_admit_evict = 0;
    int place_top(int need, int s, int skip2) const {  // the pool top once s takes the lowest gap (or after packing), skip2 gone
        std::vector<std::pair<int, int>> used;
        for (int i = 0; i < (int)sl.size(); i++)
            if (i != s && i != skip2 && sl[i].cap) used.push_back({sl[i].base, sl[i].base + sl[i].cap});
        return kvplace::place_top(std::move(used), need, np);
    }
    bool cache_short_at(int top) {
        job = [&](int r) { p1_live[r] = W[r]->ec_live_at((long long)top * period); p1_dem[r] = W[r]->ec_demand(); };
        run("place_probe");
        for (int r = 0; r < ng && r < 16; r++)
            if (p1_live[r] < p1_dem[r]) return true;
        return false;
    }
    void admit_place(int s, int need, int tokens, const std::vector<int>& protect) {
        if (W.empty() || !W[0]->ec_refill_ || !budget || W[0]->kv_stream() || ng > 16) return;
        for (int guard = 0; guard < (int)sl.size(); guard++) {
            int top_now = 0;
            for (int i = 0; i < (int)sl.size(); i++)
                if (i != s && sl[i].cap) top_now = std::max(top_now, sl[i].base + sl[i].cap);
            const int top_new = place_top(need, s, -1);
            if (!kvplace::admit_probe(top_now, top_new, np)) return;  // (small or no rise: no round trip through the workers)
            const bool short_now = cache_short_at(top_now);
            const bool short_new = !short_now && cache_short_at(top_new);
            if (short_now || !short_new) return;  // (kvplace::admit_evict says no: skip the write-size probes)
            const int v = idle_victim(s, protect);
            if (v < 0 || !sl[v].conv || sl[v].paused) return;
            Slot& q = sl[v];
            auto whole = [&] { return q.synced && q.conv && q.conv->end && q.conv->toks.size() == q.hist.size(); };
            size_t all = 0, card = 0;
            bool fits = true;
            const size_t inc = incoming_bytes(tokens);
            const bool skip_short = arch_skip(q);
            if (!skip_short && !whole()) {
                write_need(v, all, card);
                // (review M1) the copy must fit without pushing anything out (as acquire_slot's reuse precheck)
                fits = slotp::copy_fits(aused(), copy_have(*q.conv), all, inc, eff_budget());
            }
            const long long cap = std::max<long long>(write_cap() < 0 ? (1LL << 62) : write_cap(), (long long)(inc / std::max(1, ng)));
            if (!kvplace::admit_evict(top_now, top_new, place_top(need, s, v), short_now, short_new, skip_short || whole(), (long long)card, cap, fits,
                                      q.conv->parked > 0))
                return;
            if (!skip_short && !whole()) {  // (review M1) the write evicts nothing (ROOM_NONE); a copy that is still not whole keeps it in VRAM
                if (v == cs) drain();
                sync(v, 1 << 30, true, ROOM_NONE);
                if (!whole()) return;
            }
            n_admit_evict++;
            evict_slot(v, !skip_short, "admission: the new prompt would raise the pool top into the expert cache");  // (synced or skipped: no write)
        }
    }
    bool ensure_region(int s, int tokens, const std::vector<int>& protect = {}) {
        refresh_np();
        Slot& q = sl[s];
        if (tokens > np * period) return false;
        const int need = std::min(np, periods_for(tokens + reserve));
        if (q.cap >= need) return true;
        {  // cannot fit next to the slots that are never evicted (active, protected): fail before evicting any
            long long fixed = 0;
            for (int i = 0; i < (int)sl.size(); i++)
                if (i != s && sl[i].cap && (sl[i].active || std::find(protect.begin(), protect.end(), i) != protect.end()))
                    fixed += sl[i].cap;
            if (fixed + need > np) return false;
        }
        const double t0 = now_ms();
        auto free_above = [&]() {
            if (q.base + need > np) return false;
            for (int i = 0; i < (int)sl.size(); i++)
                if (i != s && sl[i].cap && sl[i].base < q.base + need && sl[i].base + sl[i].cap > q.base + q.cap) return false;
            return true;
        };
        if (q.cap && free_above()) {
            n_grow++;
        } else if (q.cap && displace_above(s, need, protect)) {
            n_grow++;
        } else if (q.cap) {
            // s holds rows: packing the others from the bottom (compact) would copy them over s's region before s
            // moves (KV of the growing sequence overwritten). Either a gap anywhere (s's own space counts) takes s, or
            // the others move away around s: those below it down, s down after them, those above it up to the top
            while (true) {
                const int at = find_gap(need, s);
                if (at >= 0) {
                    if (at != q.base) {
                        int top = at + need;  // the target rows leave the expert cache before the copy
                        for (auto& o : sl) if (o.cap) top = std::max(top, o.base + o.cap);
                        job = [&](int r) { W[r]->set_kv_top(top); W[r]->kv_claim(0); };
                        run("ensure_region");
                        move_region(s, at);
                    }
                    break;
                }
                int others = 0;
                for (int i = 0; i < (int)sl.size(); i++)
                    if (i != s && sl[i].cap) others += sl[i].cap;
                if (others + need <= np) {
                    make_room_around(s, need);
                    n_grow++;
                    break;
                }
                const int v = idle_victim(s, protect);
                if (v < 0) return false;
                evict_slot(v, true, "a growing conversation needed its room");
            }
        } else {
            admit_place(s, need, tokens, protect);  // [q4-ondemand]
            int at = find_gap(need, s);
            if (at < 0) {
                compact(s);
                at = find_gap(need, s);
            }
            while (at < 0) {
                const int v = idle_victim(s, protect);
                if (v < 0) return false;
                evict_slot(v, true, "a growing conversation needed its room");
                compact(s);
                at = find_gap(need, s);
            }
            if (q.cap && at != q.base) {
                int top = at + need;  // the target rows leave the expert cache before the copy
                for (auto& o : sl) if (o.cap) top = std::max(top, o.base + o.cap);
                job = [&](int r) { W[r]->set_kv_top(top); W[r]->kv_claim(0); };
                run("ensure_region");
                move_region(s, at);
            }
            q.base = at;
        }
        q.cap = need;
        rebind();  // (before update_top: its ec_tick reads the bound slot's offset, review L4)
        update_top();
        if (log) fprintf(stderr, "[qflash] pool: slot %d region [%d, %d) periods for %d tokens (%.1f ms)\n", s, q.base, q.base + q.cap, tokens,
                         now_ms() - t0);
        return true;
    }
    // regions of the other slots out of the way of s growing to `need` periods in place (every move is safe for
    // overlapping regions: down in ascending, up in descending order; kv_move orders its chunks by direction)
    void make_room_around(int s, int need) {
        Slot& q = sl[s];
        job = [&](int r) { W[r]->set_kv_top(np); W[r]->kv_claim(0); };  // the whole pool leaves the expert cache first
        run("make_room_around");
        std::vector<int> lo, hi;
        for (int i = 0; i < (int)sl.size(); i++)
            if (i != s && sl[i].cap) (sl[i].base < q.base ? lo : hi).push_back(i);
        std::sort(lo.begin(), lo.end(), [&](int a, int b) { return sl[a].base < sl[b].base; });
        std::sort(hi.begin(), hi.end(), [&](int a, int b) { return sl[a].base > sl[b].base; });
        int at = 0;
        for (int i : lo) {
            if (sl[i].base > at) move_region(i, at);
            at = sl[i].base + sl[i].cap;
        }
        if (q.base > at) move_region(s, at);
        int top = np;
        for (int j : hi) {
            const int t = top - sl[j].cap;
            CHECK(t >= sl[j].base, "flash pool: region %d [%d, +%d) cannot move up to %d", j, sl[j].base, sl[j].cap, t);
            if (t > sl[j].base) move_region(j, t);
            top = t;
        }
        CHECK(q.base + need <= top, "flash pool: no room around slot %d (%d + %d > %d)", s, q.base, need, top);
    }
    void rebind() {
        const int b = sl[cs].base;
        job = [&](int r) { W[r]->use_slot(cs, b); };
        run("rebind");
    }
    int prio_of(int s) const { return sl[s].conv ? sl[s].conv->prio : 0; }
    // ---- the one eviction order (kv_evict.h): least recently used, every conversation alike (user decision 2026-11-12)
    static kve::Rank rank_of(const Conv& c) { return kve::Rank{c.used}; }
    // the idle slot that leaves VRAM next (a generating one never does; not s, not `protect`); -1: none
    int idle_victim(int s, const std::vector<int>& protect, bool any_region = false) const {
        int v = -1;
        auto rank = [&](int i) { return sl[i].conv ? rank_of(*sl[i].conv) : kve::Rank{0}; };
        for (int i = 0; i < (int)sl.size(); i++) {
            if (i == s || (!any_region && !sl[i].cap) || sl[i].active || std::find(protect.begin(), protect.end(), i) != protect.end()) continue;
            if (v < 0 || kve::goes_first(rank(i), rank(v))) v = i;
        }
        return v;
    }
    // ---- NaN guard (Worker::nf_check, FLASH_GUARD=1): a reply whose forward produced non-finite values fails alone
    // (the server returns an error for that request), its conversation and its archive are dropped (never reused,
    // the next turn recomputes it) and the other sequences go on. Repeated faults (more than FLASH_GUARD_MAX, default
    // 4, within 5 minutes) point at shared state (weights / expert cache): then the process ends as before. A repeat
    // of the same fault (same token history, position and step kind: one prompt re-sent, issue #2) counts once
    // (capi_guard.h).
    long long n_fault = 0;
    std::vector<std::string> fault_msg;  // per slot, until qe_slot_fault reads it
    std::vector<GuardEvent> fault_ev;
    unsigned long long take_nf() {
        unsigned long long m = 0;
        std::mutex mm;
        each([&](Worker* w) { const unsigned long long x = w->take_nf(); std::lock_guard<std::mutex> l(mm); m |= x; }, "take_nf");
        return m;
    }
    void fault(int s, const char* what, int pos) {
        Slot& q = sl[s];
        char b[640];
        snprintf(b, sizeof b, "non-finite values in the forward (%s, slot %d, position %d, %zu tokens, conversation %d, "
                 "steering %s)", what, s, pos, q.hist.size(), q.conv ? q.conv->id : -1,
                 q.conv && q.conv->steer >= 0 ? "on" : "off");
        std::string env;
        for (char** v = environ; v && *v; v++)
            if (!strncmp(*v, "FLASH_", 6) || !strncmp(*v, "QE_", 3)) env += std::string(" ") + *v;
        // the settings decided at start (variables since issue #11, no longer in the environment): a repro from this
        // line needs them too (fix_11_env_race review L3)
        char dec[160];
        snprintf(dec, sizeof dec, " | decided at start: lookup %s, mtp conf %s, pipeline hop %s, host link %.1f GB/s",
                 W.empty() || !W[0]->lookup_on() ? "off" : "on", W.empty() || !W[0]->conf_on() ? "off" : "on",
                 flash::pp_hop_p2p() ? "p2p" : "host", flash::pp_h2d_gbps(-1.0));
        fprintf(stderr, "[qflash] FAULT %s: the request fails, its conversation is dropped, the server goes on (env:%s%s)\n", b,
                env.c_str(), dec);
        fflush(stderr);
        n_fault++;
        static const int fmax = env_int("FLASH_GUARD_MAX", 4);
        const size_t nk = std::min(q.hist.size(), (size_t)std::max(0, pos));
        const uint64_t key = guard_key(q.hist.data(), nk, pos, what);
        const GuardVerdict v = guard_note(fault_ev, now_ms(), key, fmax);
        if (v.repeat)
            fprintf(stderr, "[qflash] GUARD: the same fault again (key %016llx: same %zu tokens, position %d, %s; %d times "
                            "within 5 minutes): counted once toward FLASH_GUARD_MAX (%d distinct of %d)\n",
                    (unsigned long long)key, nk, pos, what, v.hits, v.distinct, fmax);
        if (v.abort) {
            fprintf(stderr, "[flash] FATAL: %d distinct non-finite faults within 5 minutes (FLASH_GUARD_MAX %d): shared "
                            "state is likely corrupt; exiting\n", v.distinct, fmax);
            fflush(stderr);
            fflush(stdout);
            qe_log::drain();
            abort();
        }
        // its conversation (KV, states, archive) is forgotten on qe_release (here a caller may hold pointers into
        // convs); until then the slot emits nothing
        q.pending = -1;
        q.fault = true;
        q.synced = true;
        if ((int)fault_msg.size() < (int)sl.size()) fault_msg.resize(sl.size());
        fault_msg[s] = b;
    }
    // [q4-archive-nan] a prompt whose prefill faulted resumed from st (a checkpoint / end state) and the KV segments segs: every
    // holder lets go of them (a fork shares its parent's blobs, so dropping only the faulted conversation left the source to
    // every retry: 9 identical faults in the field). An archived conversation holding one of the segments goes whole (its rows
    // are the suspect bytes), one holding only the state loses that state; a resident one keeps its slot (its live rows are its
    // own) and loses its archive copy; a pinned prefix holding either goes. The retry then resumes from an unrelated source or
    // prefills from scratch; a fault that repeats on that is not about the reused bytes.
    void drop_source(const std::shared_ptr<State>& st, const std::vector<std::shared_ptr<Seg>>& segs) {
        if (!st && segs.empty()) return;
        const kve::DropCount d = kve::drop_source(convs, st, segs, [](const Conv& c) { return c.slot >= 0; },
            [&](const Conv& c) { return (c.slot >= 0 && sl[c.slot].paused) || c.parked > 0; },
            [&](const Conv& c) { sl[c.slot].synced = false; });
        int npins = 0;
        for (auto it = pins.begin(); it != pins.end();) {
            bool hit = it->st == st;
            for (auto& x : segs) hit |= it->kv == x;
            if (hit && &*it != hold_pin) {
                pin_used -= it->bytes;
                it = pins.erase(it);
                n_pin_drop++;
                npins++;
            } else {
                ++it;
            }
        }
        fprintf(stderr, "[qflash] FAULT: the reused prefix is dropped (%d archived conversations, %d archive copies of resident ones, "
                        "%d checkpoints, %d pinned prefixes; %d paused / parked kept): a retry does not resume from it\n", d.gone, d.copies, d.states, npins, d.kept);
    }
    // slot s becomes free: its conversation stays in the archive (synced first; required: this may evict others) or is
    // lost when the archive cannot take it (logged). write = false: the caller's own write was refused, no further try, so
    // it evicts nothing for this one
    // why: the reason in the default event line (nullptr: no line, a scratch slot)
    void evict_slot(int s, bool write = true, const char* why = "the pool needed its room") {
        Slot& q = sl[s];
        if (q.conv) {
            const double idle = q.conv->t_used > 0 ? (now_ms() / 1e3 - q.conv->t_used) : -1;
            const int pin_len = archive_min > 0 ? pinned_prefix_len(q) : 0;
            const bool skip_short = kve::skip_archive(archive_min, (int)q.hist.size(), pin_len, q.paused, q.conv->parked > 0);
            if (write && budget && !q.synced && !skip_short) sync(s);
            Conv* c = q.conv;
            c->slot = -1;
            const bool part = budget && !q.synced && !q.fault && !skip_short;
            // states past the archived rows serve no restore once it left the slot (ck_usable / end_usable need the rows):
            // KV in RAM, its rows may have been dropped while resident (drop_rows) and the write just failed
            if (part) kve::cut(*c, c->kv_n);
            const bool keep_it = budget && !skip_short && kve::reachable(*c);
            const int id = c->id, prio = c->prio, kept = c->kv_n;
            const size_t u0 = hpool.used();
            if (dk && keep_it && q.synced && !q.fault) dk_enqueue(*c, false);
            if (!keep_it) forget(c);
            if (part && keep_it)
                fprintf(stderr, "[qflash] archive: conversation %d (%zu tokens, prio %d) left VRAM, the archive could not take all of it: "
                                "a later turn resumes from an earlier state, %d tokens of rows kept (%.2f of %.2f GB used)\n", id, q.hist.size(), prio,
                        kept, aused() / 1e9, eff_budget() / 1e9);
            else if (part)
                fprintf(stderr, "[qflash] archive: lost conversation %d (%zu tokens, prio %d, %.1f MB freed, %.2f of %.2f GB used): it left VRAM "
                                "and the archive could not take it\n", id, q.hist.size(), prio, (u0 - hpool.used()) / 1e6, aused() / 1e9, eff_budget() / 1e9);
            // one line per release (default; qe_conv_list has the whole picture); a loss the archive lines above already
            // reported is not printed twice, and with the archive off a reused slot is no event
            if (why && budget && !(part && !keep_it)) {
                char it[24] = "n/a", tail_s[40] = "";
                if (idle >= 0) snprintf(it, sizeof it, "%.1f s", idle);
                if (skip_short && pin_len > 0)
                    snprintf(tail_s, sizeof tail_s, " (%zu past pin)", q.hist.size() > (size_t)pin_len ? q.hist.size() - (size_t)pin_len : 0);
                fprintf(stderr, "[qflash] slot %d released: conversation %d, %zu tokens%s, idle %s -> %s (%s)\n", s, id,
                        q.hist.size(), tail_s, it,
                        !keep_it ? (skip_short ? "skipped (< FLASH_ARCHIVE_MIN_TOKENS)" : "lost") : part ? "archive, earlier state only" : "archive",
                        why);
            }
        }
        n_slot_evict++;
        q = Slot{};
        for (Worker* w : W) w->ss_release(s);  // [qfn-bdec-lend] its state block to the expert cache until it is used again
    }
    // ---- KV in VRAM: the expert cache lives in the pool above the highest region (update_top), so an idle
    // conversation's region takes expert-cache slots from the sequences decoding next to it (2 GPUs, c=8 after 4 x 90K
    // bench prompts: 2,926 of 9,010 live slots, cold-group hit rate 27 vs 50 %, -15 % tok/s). So an idle conversation
    // leaves VRAM, least recently used first, through a complete archive write (under pressure it may evict what goes before it
    // in the order, without pressure nothing; without pressure a write that does not fit leaves the conversation in VRAM). A later
    // turn restores it from host memory (<= 0.12 s at 240K), never a new prefill. Under pressure the first
    // refused one of a pass leaves anyway, evicting nothing for it (kve::RefusedWrite). The other regions are then packed down and the expert
    // cache takes the freed rows. At most one check per second.
    // Threshold (-15): "pressure" = the cache holds less than 90 % of its slots, a sequence is decoding
    // now, and the idle regions are what keeps it short (they free >= 1/16 of the pool). Under pressure an idle conversation
    // leaves after FLASH_EC_RECLAIM_FAST_S seconds, else after 30 s. FLASH_EC_RECLAIM_S set: that fixed timer (0: off). Every
    // conversation alike, a session's main too (user decision 2026-11-12; FLASH_EC_RECLAIM_MAIN_S, its own 30 s wait, is gone:
    // #1928 after the soak, one idle main kept the pool top at 87 of 256 periods, 6,598 of 9,042 live slots).
    double reclaim_last = 0;
    long long n_reclaim = 0;
    void reclaim_idle() {
        static const bool fixed = env_set("FLASH_EC_RECLAIM_S");
        static const double Tfix = env_double("FLASH_EC_RECLAIM_S", 30.0), Tfast = env_double("FLASH_EC_RECLAIM_FAST_S", 2.0);
        // [dyn-slots-r2] KV in RAM: the rows live in the host pool, so an idle conversation costs the expert cache only its state
        // block; only the state-block rule below runs there (one per pass, ROOM_NONE, the archive keeps room for one more copy
        // of its size, else it stays). FLASH_DYN_KVRAM=0: 2.0 (nothing leaves below the max with KV in RAM)
        static const bool kvram = env_int("FLASH_DYN_KVRAM", 1) != 0 && env_int("FLASH_DYN_SLOTS", 1) != 0;
        const bool ram = W[0]->kv_stream();
        if ((fixed && Tfix <= 0) || !budget || !batch_api || !pfs.empty() || (ram && !kvram) || !W[0]->ec_enabled()) return;
        const double t = now_ms();
        if (t - reclaim_last < 1000.0) return;
        reclaim_last = t;
        long long live = 0, cap = 0;
        for (Worker* w : W) { live += w->ec_live_pub_.load(); cap += w->ec_cap_pub_.load(); }
        auto idle_slot = [&](const Slot& q) { return q.conv && q.cap && !q.active && !q.paused && q.idle_ms > 0; };
        int top0 = 0, keep_p = 0;
        bool decoding = false;
        for (auto& q : sl) {
            if (!q.cap) continue;
            top0 = std::max(top0, q.base + q.cap);
            if (!idle_slot(q)) keep_p += q.cap;
            decoding |= q.active && !q.paused;
        }
        // [i86-vision-decode] the cache is short (cold groups read from host memory even with every state block lent) and an
        // idle conversation's state block ([qfn-bdec-lend], ~117 MB Qwen4) is what it could have. Each new conversation takes a
        // never-used slot and claims its block; without this the blocks came back only after 30 s idle, so c=1 traffic held
        // up to every slot's block (16-slot 1 card: live slots 10,994 -> 7,177, -4 % decode, issue #86). cap counts no
        // claimed block (review M1 above), so the live / cap test cannot see them. FLASH_EC_RECLAIM_SS=0: off.
        // [fix201-ssreclaim] (review M3-M5) this rule only shortens the idle wait, to FLASH_EC_RECLAIM_SS_S (default 10 s:
        // an agent's 3-10 s tool pause keeps its conversation in VRAM); it is not "pressure": no older archived copy is
        // evicted for the write (ROOM_NONE), a refused write keeps the conversation in VRAM, no 0.5 s at-once leave; and a
        // pass moves out at most one conversation for it, besides those idle for the plain 30 s (short counts every block as
        // lent, so it does not fall after an eviction: ceil(short / per) would bound nothing on a 16 GB card; the pass
        // repeats every second)
        static const bool ss_rule = env_int("FLASH_EC_RECLAIM_SS", 1) != 0;
        static const double Tss = env_double("FLASH_EC_RECLAIM_SS_S", 10.0);
        bool ss_press = false;
        if (ss_rule && decoding && std::any_of(sl.begin(), sl.end(), idle_slot))
            for (Worker* w : W) {
                const int per = w->ec_ss_per_pub_.load();
                if (per > 0 && w->ec_short_pub_.load() >= per) { ss_press = true; break; }
            }
        const bool pressure = !ram && cap > 0 && live * 10 < cap * 9 && decoding && (top0 - keep_p) * 16 >= np;
        const bool ss_only = ss_press && !pressure && !fixed && Tss >= 0 && Tss < 30.0;
        if (ram && !ss_only) return;  // ([dyn-slots-r2] KV in RAM: the state-block rule only)
        // [dyn-slots-r2fix] (review L2) KV in RAM: the pool is pinned at start, so the copy is net extra host RAM: not while the
        // host-memory guard is giving memory back (as pre_archive / qe_archive_more)
        const bool host_press = ram && (qe_hostmem::deficit() || qe_memp::holding());
        if (host_press) return;
        const double T = fixed ? Tfix : pressure ? Tfast : ss_only ? Tss : 30.0;
        // under pressure an idle conversation above every generating one leaves before T (kve::at_once): its rows keep
        // the pool top, and with it the expert cache, above the sequences decoding now (a finished subagent above the main,
        //). FLASH_EC_RECLAIM_ABOVE_S: its wait (default 0.5, < 0: off), FLASH_EC_RECLAIM_ABOVE_MIN=1: only
        // regions of >= 1/16 of the pool
        static const double Tabove = env_double("FLASH_EC_RECLAIM_ABOVE_S", 0.5);  // 0.5 s: best turn time of 0 / 0.5 / min size
        static const bool above_min = env_int("FLASH_EC_RECLAIM_ABOVE_MIN", 0) != 0;
        int act_hi = -1;  // the end of the highest generating region (none: nothing is above one)
        for (auto& q : sl)
            if (q.cap && q.active && !q.paused) act_hi = std::max(act_hi, q.base + q.cap);
        if (act_hi < 0) act_hi = np + 1;
        std::vector<char> now1(sl.size(), 0);
        std::vector<kve::IdleSlot> idle;
        for (int i = 0; i < (int)sl.size(); i++)
            if (idle_slot(sl[i])) {
                kve::IdleSlot x{i, sl[i].cap, (t - sl[i].idle_ms) / 1000.0, rank_of(*sl[i].conv), !fixed && !ram && sl[i].base >= act_hi};
                now1[i] = x.idle_s < T && kve::at_once(x, pressure, Tabove, above_min, np);
                idle.push_back(x);
            }
        const std::vector<int> ord = kve::reclaim_order(idle, pressure, T, np, fixed ? -1.0 : Tabove, above_min);
        int n = 0, toks = 0, at_once = 0, n_ss = 0;
        kve::RefusedWrite refused;
        for (int i : ord) {  // each one leaves right after its write: a later writer may then evict it as older, not the other way round
            Slot& q = sl[i];
            const bool by_ss = ss_only && (ram || (t - q.idle_ms) / 1000.0 < 30.0);  // leaves only for the state-block rule (bounded)
            if (by_ss && n_ss >= 1) continue;
            const bool skip_short = arch_skip(q);
            if (ram && !skip_short) {  // [dyn-slots-r2fix] (review M2 / M1) checked before the write: the copy survives (room for one more of its
                // size), and a write above the request-path cap is left to pre_archive's chunks (it leaves on a later pass, synced)
                size_t need = 0, need_card = 0;
                write_need(i, need, need_card);
                const bool fits = slotp::copy_fits(aused(), copy_have(*q.conv), q.synced ? 0 : need, 0, eff_budget());
                if (!slotp::ram_reclaim_may(by_ss, n_ss, host_press, fits, q.synced, (long long)need_card, write_cap())) continue;
            }
            bool written = !skip_short && (q.synced || sync(i, 1 << 30, true, pressure ? ROOM_OLDER : ROOM_NONE));
            if (!q.conv) continue;
            if (!skip_short) {
                if (!written && now1[i]) continue;  // taken before its wait: it leaves only with its archive copy (review M1)
                if (!written && q.conv->parked > 0) continue;  // a parked reply leaves only with its copy (qfn_park_review M1)
                if (!written) {  // it does not fit: it stays in VRAM, or it is the first refused one and leaves anyway (any conversation)
                    if (!refused.leaves(pressure)) continue;
                } else if (!q.synced || !q.conv->end || q.conv->toks.size() != q.hist.size()) {
                    continue;  // (no end state)
                }
            }
            if (!n) drain();  // (the single-step path may have a step launched ahead: the compaction below can move its region)
            toks += (int)q.hist.size();
            at_once += now1[i];
            n_ss += by_ss;
            evict_slot(i, written, by_ss ? "reclaim: the expert cache wanted its state block" : "reclaim: the expert cache wanted its VRAM");
            n++;
        }
        if (!n) return;
        // [dyn-slots-r2fix] (review H1) KV in RAM: no packing. The pool top holds no expert cache there (displace_above /
        // pack_for_big skip it too), and compact(-1) memmoved every region above the freed one on the host, generating ones
        // included, inside their decode (prot side 86-117 ms per reclaim at 25K). The eviction alone gives the state block
        // back; the evicted slot was idle, so the active positions (set_kv_active) do not change
        if (!ram) {
            compact(-1);
            update_top();
        }
        rebind();
        n_reclaim += n;
        int top1 = 0;
        for (auto& q : sl) if (q.cap) top1 = std::max(top1, q.base + q.cap);
        char why_at[48] = "";
        if (at_once) snprintf(why_at, sizeof why_at, "; %d above a generating one at once", at_once);
        fprintf(stderr, "[qflash] pool: %d idle conversation%s (%d tokens, idle >= %.0f s%s) left VRAM for the expert cache "
                "(%s), pool top %d -> %d of %d periods (%.1f ms)\n", n, n > 1 ? "s" : "", toks, T, why_at,
                !refused.used ? "archived" : n > 1 ? "archived, one not: logged above" : "not archived: logged above", top0, top1, np, now_ms() - t);
    }
    void forget(Conv* c) {
        if (c->slot >= 0) { sl[c->slot].conv = nullptr; }
        for (auto it = convs.begin(); it != convs.end(); ++it)
            if (&*it == c) { convs.erase(it); return; }
    }

    // ---- archive plumbing
    static bool host_ptr(const void* p) {
        cudaPointerAttributes a{};
        if (cudaPointerGetAttributes(&a, p) != cudaSuccess) { cudaGetLastError(); return true; }
        return a.type != cudaMemoryTypeDevice && a.type != cudaMemoryTypeManaged;
    }
    static size_t bytes_of(const std::vector<Worker::Piece>& ps) {
        size_t s = 0;
        for (auto& p : ps) s += p.n;
        return s;
    }
    // copies between the pieces of every card and a blob (to_host: D2H), cards in parallel
    void xfer(HBlob& b, const std::function<void(int, std::vector<Worker::Piece>&)>& pieces, bool to_host) {
        CHECK(to_host || b.layout == layout, "flash archive: a blob of layout %d restored into layout %d (TP and pipeline "
              "stages never share archived state)", b.layout, layout);
        job = [&](int r) {
            CUDA_CHECK(cudaSetDevice(W[r]->device()));
            std::vector<Worker::Piece> ps;
            pieces(r, ps);
            const size_t want = b.n[r] - (to_host || r ? 0 : b.tail), got = bytes_of(ps);  // (a read: the drafter's rows go their own way, load_state)
            CHECK(got == want, "flash archive: blob size mismatch (%zu vs %zu)", got, want);  // (before any copy)
#if defined(QE_Q35) && defined(__linux__)
            static const bool prefault = env_int("FLASH_ARCHIVE_PREFAULT", 0) != 0;
            if (prefault && to_host && !b.pinned[r] && want >= (size_t(16) << 20) && ng == 1 &&
                W[r]->num_slots() == 1 && kmax == 0 && !W[r]->dfl_on() && !W[r]->lookup_on() &&
                !W[r]->cp_on() && !W[r]->views()) {
                cudaDeviceProp prop{};
                if (cudaGetDeviceProperties(&prop, W[r]->device()) != cudaSuccess) {
                    (void)cudaGetLastError();
                } else if (prop.major == 8 && prop.minor == 6) {
                    // Fault in fresh pageable destinations in parallel before the driver writes them serially.
                    const size_t span = (want < (size_t(256) << 20) ? size_t(2) : size_t(64)) << 20;
                    constexpr int nt = 6;
                    flash_ng::NgPool::get().run(nt, [&](int k) {
                        for (size_t base = k * span; base < want; base += nt * span)
                            for (size_t i = base; i < std::min(want, base + span); i += 4096)
                                b.p[r][i] = 0;
                    });
                    b.p[r][want - 1] = 0;
                }
            }
#endif
            size_t off = 0;
            const cudaStream_t s = W[r]->stream();
            for (auto& q : ps) {
                // (cudaMemcpyDefault: with KV streaming the K / V pieces are host rows)
                // KV in RAM: the K / V pieces are host rows: host copies after the stream's work (a pageable archive
                // blob next to registered rows is not a valid async copy)
                if (host_ptr(q.p)) {
                    CUDA_CHECK(cudaStreamSynchronize(s));
                    if (to_host) memcpy(b.p[r] + off, q.p, q.n);
                    else memcpy(q.p, b.p[r] + off, q.n);
                } else if (to_host) CUDA_CHECK(cudaMemcpyAsync(b.p[r] + off, q.p, q.n, cudaMemcpyDefault, s));
                else CUDA_CHECK(cudaMemcpyAsync(q.p, b.p[r] + off, q.n, cudaMemcpyDefault, s));
                off += q.n;
            }
            CUDA_CHECK(cudaStreamSynchronize(s));
        };
        if (arch_check_on() && !to_host) arch_verify(b, "state restore", -1);
        run("xfer");
        if (arch_check_on() && to_host) { b.sum = arch_sum(b); b.sealed = true; }
    }
    // [q4-archive-nan] FLASH_ARCHIVE_CHECK=1: a blob read back: its checksum (if sealed) and its non-finite values; seg_b >= 0: a
    // KV segment (region base for the piece sizes, any), else a state
    long long n_arch_bad = 0;
    void arch_report(const char* what, const HBlob& b, const char* why, size_t nf) {
        n_arch_bad++;
        static int said = 0;
        if (said++ < 400)
            fprintf(stderr, "[qflash] ARCHIVE CHECK: %s: blob %p (%.1f MB) %s%s%zu non-finite\n", what, (const void*)&b, b.bytes / 1e6,
                    why, *why ? ", " : "", nf);
    }
    size_t seg_nf(const HBlob& g, int a, int z) {
        size_t c = 0;
        const bool f8 = !kv4_mode();
        for (int r = 0; r < ng && r < (int)g.p.size(); r++) {
            if (!g.p[r]) continue;
            std::vector<Worker::Piece> ps;
            W[r]->kv_pieces_at(0, a, z, ps);
            size_t off = 0;
            for (size_t i = 0; i < ps.size() && off + ps[i].n <= g.n[r]; off += ps[i].n, i++) {
                const unsigned char* q = (const unsigned char*)g.p[r] + off;
                const int t = (int)(i % 5);
                if (t < 2) {
                    if (f8) for (size_t j = 0; j < ps[i].n; j++) c += (q[j] & 0x7f) == 0x7f;
                } else if (t < 4) {
                    const uint32_t* w = (const uint32_t*)q;
                    for (size_t j = 0; j < ps[i].n / 4; j++) c += (w[j] & 0x7f800000u) == 0x7f800000u;
                } else {
                    const uint16_t* w = (const uint16_t*)q;
                    for (size_t j = 0; j < ps[i].n / 2; j++) c += (w[j] & 0x7f80u) == 0x7f80u;
                }
            }
        }
        return c;
    }
    void arch_verify(const HBlob& b, const char* what, int seg_a, int seg_z = 0) {
        const bool bad_sum = b.sealed && arch_sum(b) != b.sum;
        size_t nf = 0;
        if (seg_a >= 0) nf = seg_nf(b, seg_a, seg_z);
        else for (int r = 0; r < (int)b.p.size(); r++) if (b.p[r]) nf += arch_nf_f32(b, r);
        if (bad_sum || nf) arch_report(what, b, bad_sum ? "CHECKSUM MISMATCH (host bytes changed while archived)" : "", nf);
    }
    // H2D of archived KV segment g (positions [a, z), region base b) limited to the positions < upto: the device pieces
    // of [a, min(z, upto)) are prefixes of those of [a, z) (same rows from r0, fewer rows / index blocks)
    void xfer_part(const HBlob& g, int b, int a, int z, int upto) {
        CHECK(g.layout == layout, "flash archive: a segment of layout %d restored into layout %d", g.layout, layout);
        const int z2 = std::min(z, upto);
        if (z2 <= a) return;
        job = [&](int r) {
            CUDA_CHECK(cudaSetDevice(W[r]->device()));
            std::vector<Worker::Piece> full, part;
            W[r]->kv_pieces_at(b, a, z, full);
            W[r]->kv_pieces_at(b, a, z2, part);
            CHECK(part.size() == full.size() || part.empty(), "flash archive: segment pieces %zu vs %zu", part.size(), full.size());
            size_t off = 0;
            const cudaStream_t s = W[r]->stream();
            for (size_t i = 0; i < part.size(); i++) {
                CHECK(part[i].p == full[i].p && part[i].n <= full[i].n, "flash archive: segment piece %zu", i);
                if (host_ptr(part[i].p)) { CUDA_CHECK(cudaStreamSynchronize(s)); memcpy(part[i].p, g.p[r] + off, part[i].n); }
                else CUDA_CHECK(cudaMemcpyAsync(part[i].p, g.p[r] + off, part[i].n, cudaMemcpyDefault, s));
                off += full[i].n;
            }
            W[r]->kv_inval(b, a, z2);  // KV streaming: cached copies of the restored rows are stale
            CHECK(off == g.n[r] || part.empty(), "flash archive: blob size mismatch (%zu vs %zu)", off, g.n[r]);
            CUDA_CHECK(cudaStreamSynchronize(s));
        };
        if (arch_check_on()) arch_verify(g, "segment restore", a, z);
        run("xfer_part");
    }
    std::vector<size_t> sizes_of(const std::function<void(int, std::vector<Worker::Piece>&)>& pieces) {
        std::vector<size_t> v(ng);
        for (int r = 0; r < ng; r++) {
            std::vector<Worker::Piece> ps;
            pieces(r, ps);
            v[r] = bytes_of(ps);
        }
        return v;
    }
    // the archive's byte limit now: the budget, capped by what the host can give (memory_host.h: the archive's free
    // pinned bytes + MemAvailable - margin on top of what it holds); logged while it caps the budget
    qe_hostmem::CapLog cap_log;
    size_t eff_budget() {
        size_t used = aused(), cap = std::min(budget, used + hpool.pinned_free() + qe_hostmem::headroom());
        if (qe_memp::holding() && press_cap != SIZE_MAX) cap = std::min(cap, press_cap);  // (pressure: no growth)
        if (cap < budget) {
            if (cap_log.due(cap / 1e9))
                fprintf(stderr, "[qflash] archive: host memory low, budget capped at %.1f of %.1f GB (%.1f GB used, "
                                "MemAvailable %.1f GB, margin %.1f GB)\n", cap / 1e9, budget / 1e9, used / 1e9,
                        qe_hostmem::available() / 1e9, qe_hostmem::margin() / 1e9);
        } else if (cap_log.last_gb >= 0) {
            fprintf(stderr, "[qflash] archive: host memory ok again, budget %.1f GB\n", budget / 1e9);
            cap_log.reset();
        }
        return cap;
    }
    // ---- the one eviction loop: evict one, measure, repeat
    enum Room { ROOM_REQUIRED, ROOM_OLDER, ROOM_NONE };
    // the conversation whose archive copy goes next: not `keep` (the one being written), not `hold` (a start's source), not a
    // paused slot's (its rows are only there), none without a copy
    bool copy_stays(const Conv& c, const Conv* keep) const {
        return &c == keep || &c == hold || (c.slot >= 0 && sl[c.slot].paused) || c.parked > 0;
    }
    // the rank in the archive's order: least recently used first, every conversation alike (no main tier, user decision
    // 2026-11-12). KV in RAM, a resident conversation (kve::Rank::spare) goes before: its archived rows first (they are in the host
    // pool too; its states stay), then its states but its last turn end (kve::drop_spare_states): 16 resident
    // copies took up to the whole archive the host left next to the 4M pool, and older archived conversations went
    kve::Rank copy_rank(const Conv& c) const {
        kve::Rank r{c.used};
        if (c.slot >= 0 && W[0]->kv_stream()) r.spare = !c.segs.empty() ? 2 : kve::spare_states(c) ? 1 : 0;
        return r;
    }
    Conv* copy_victim(const Conv* keep) {
        return kve::copy_victim(convs, [&](const Conv& c) { return copy_stays(c, keep); }, [&](const Conv& c) { return copy_rank(c); });
    }
    // the bytes evicting v frees at most: its own blobs (spare: its rows), whoever else holds them (the guard's count: an eviction
    // that frees nothing because a fork, a pinned prefix or a disk write shares its blobs still counts)
    size_t copy_bytes(const Conv& v) const {
        size_t n = 0;
        for (auto& g : v.segs) n += blob_bytes(*g);
        const int sp = copy_rank(v).spare;
        if (sp == 2) return n;
        if (v.end) n += blob_bytes(*v.end);
        const void* k = sp == 1 ? kve::last_turn_end(v) : nullptr;
        for (auto& x : v.ck)
            if (x.get() != k) n += blob_bytes(*x);
        return n;
    }
    // one eviction: a resident conversation loses only its copy (the slot holds the state, a generating one too), any
    // other is lost as a whole; both logged with what it freed
    void evict_copy(Conv* v, const char* why) {
        const size_t u0 = hpool.used();
        const int id = v->id, prio = v->prio;
        const size_t toks = v->slot >= 0 ? sl[v->slot].hist.size() : v->toks.size();
        const double idle = v->t_used > 0 ? now_ms() / 1e3 - v->t_used : -1;
        const int sp = copy_rank(*v).spare;
        const bool res = v->slot >= 0, rows = sp == 2;
        if (rows) {
            kve::drop_rows(*v);
            sl[v->slot].synced = false;
        } else if (sp == 1) {
            kve::drop_spare_states(*v);
            sl[v->slot].synced = false;
        } else if (res) {
            kve::drop_copy(*v);
            sl[v->slot].synced = false;
        } else {
            for (auto it = convs.begin(); it != convs.end(); ++it)
                if (&*it == v) { convs.erase(it); break; }
            n_evict++;
        }
        char it[24] = "n/a";
        if (idle >= 0) snprintf(it, sizeof it, "%.1f s", idle);
        fprintf(stderr, "[qflash] archive: %s conversation %d (%zu tokens, idle %s, prio %d, %.1f MB freed, %.2f GB used): %s\n",
                rows ? "archived rows dropped, still in the KV pool (states kept):" : sp == 1 ? "checkpoints dropped, still in the KV pool "
                "(its last turn end kept):" : res ? "copy dropped, still in VRAM:" : "lost", id, toks, it,
                prio, (u0 - hpool.used()) / 1e6, hpool.used() / 1e9, why);
    }
    // compaction under memory pressure: the blobs of the least used slabs move into free ranges of the others and the emptied
    // slabs go back to the host, nothing lost. Per slab: every byte in use must belong to a blob the archive or a pinned prefix
    // lists and nobody else touches now (a disk write holds its blobs; a disk read's and a pipelined prompt's checkpoint blobs
    // are not listed yet: their slab is skipped, never released), and every piece must fit (memory_slabs.h plan) before anything
    // is copied; a slab that cannot be emptied costs no copy and the next one is tried. A slab used as a destination is not
    // emptied in the same pass (no byte copied twice). At most FLASH_ARCHIVE_COMPACT_MB (2048) moved per pass, the next pass
    // (about a second later) goes on; the copies run on the scheduler thread outside the pool's lock (only this thread changes a
    // listed blob; the destination is claimed first, the source freed after). 1: at least one slab went back, -1: none, a slab
    // waits for a holder (kve::give_back then waits instead of evicting), 0: none.
    // (Pipelined prompts do not stop it: their driver and stage threads use device buffers and their own checkpoint blobs.)
    long long n_compact = 0, compact_mb = 0;
    // the copy budget: FLASH_ARCHIVE_COMPACT_MB per second, however many guard passes run in it (every new_blob is one: a
    // request allocating many blobs must not copy the budget on each, review N2); the wait for a holder: at most 30 s per
    // episode, then the guard evicts as for a slab that cannot be emptied (review N3: under steady load some prompt's
    // checkpoints always hold a slab)
    size_t pass_moved = 0;
    double pass_t0 = -1e18, wait_t0 = -1;
    int compact_archive(size_t want) {
        static const bool on = env_int("FLASH_ARCHIVE_COMPACT", 1);
        static const size_t cap = (size_t)std::max(64, env_int("FLASH_ARCHIVE_COMPACT_MB", 2048)) << 20;
        if (!on || !want) return 0;
        if (now_ms() - pass_t0 >= 1000) { pass_t0 = now_ms(); pass_moved = 0; }
        auto wait = [&] {
            if (wait_t0 < 0) wait_t0 = now_ms();
            return now_ms() - wait_t0 < 30000 ? -1 : 0;
        };
        if (pass_moved >= cap) return -1;  // (this second's copies are done: the next pass goes on)
        std::vector<const void*> busy;
        if (dk) dk->held(busy);
        std::sort(busy.begin(), busy.end());
        std::vector<HBlob*> blobs;
        auto add = [&](HBlob* b) {
            if (b && !std::binary_search(busy.begin(), busy.end(), (const void*)b)) blobs.push_back(b);
        };
        for (auto& c : convs) {
            for (auto& g : c.segs) add(g.get());
            add(c.end.get());
            for (auto& x : c.ck) add(x.get());
        }
        for (auto& x : pins) { add(x.kv.get()); add(x.st.get()); }
        std::sort(blobs.begin(), blobs.end());
        blobs.erase(std::unique(blobs.begin(), blobs.end()), blobs.end());
        std::vector<kve::Piece> pieces;
        for (HBlob* b : blobs)
            for (size_t i = 0; i < b->p.size(); i++)
                if (b->pinned[i] && b->p[i]) pieces.push_back(kve::Piece{&b->p[i], b->n[i]});
        const double t0 = now_ms();
        size_t moved = 0;
        int held = 0;
        const size_t got = kve::compact(hpool, pieces, want, cap - pass_moved, moved, &held);
        pass_moved += moved;
        if (moved) {
            n_compact++;
            compact_mb += moved >> 20;
        }
        if (got) {
            fprintf(stderr, "[qflash] archive: compacted %.2f GB of copies into other slabs, %.1f GB returned to the host, nothing "
                            "lost (%.0f ms)\n", moved / 1e9, got / 1e9, now_ms() - t0);
        } else if (moved) {
            static double last = -1e18;  // (copies that emptied no slab: rare after the plan; logged once a minute)
            if (now_ms() - last > 60000) {
                last = now_ms();
                fprintf(stderr, "[qflash] archive: compaction moved %.2f GB but returned no slab (a range was taken meanwhile)\n", moved / 1e9);
            }
        }
        return got ? 1 : held ? wait() : 0;
    }
    // memory pressure from outside (another process grew): below the margin the archive gives memory back: free pinned
    // slabs, then copies in the archive order (copy_rank), pinned prefixes when no copy is left
    // (kve::give_back). What this pressure episode evicted (copy_bytes) since the deficit was last gone: the guard's limit holds
    // for the episode, not for one pass (new_blob runs a pass per allocation). Deliberately not reset when a slab goes back:
    // that would allow another deficit + 1 GB per slab
    size_t ep_gone = 0;
    void mem_guard(const Conv* keep = nullptr) {
        if (!budget) return;
        size_t d = qe_hostmem::deficit();
        if (!d) { ep_gone = 0; wait_t0 = -1; return; }
        d = qe_hostmem::deficit(true);
        if (!d) { ep_gone = 0; wait_t0 = -1; return; }
        const size_t d0 = d, u0 = hpool.used(), p0 = hpool.pinned();
        // FLASH_ARCHIVE_GUARD_BOUND=0: no limit (evict until MemAvailable moved); with FLASH_ARCHIVE_COMPACT=0 too that is the
        // 1.3.5.9 loop except the ram-mode order (resident rows first)
        static const bool bounded = env_int("FLASH_ARCHIVE_GUARD_BOUND", 1);
        bool evicted = false;
        const size_t ua = aused();
        kve::give_back([] { return qe_hostmem::deficit(true); }, [&](size_t x) { hpool.release(x); },
            [&](size_t x) { return compact_archive(x); }, [&] { return hpool.pinned_free(); },
            [&](size_t& cost) {
                Conv* v = copy_victim(keep);
                const size_t pb = pin_used;
                if (!v && drop_pin("host memory low")) {  // (pinned prefixes: when no copy is left)
                    cost = pb - pin_used;
                } else if (v) {
                    cost = copy_bytes(*v);
                    evict_copy(v, "host memory low");
                } else {
                    return false;
                }
                evicted = true;
                return true;
            },
            ep_gone, (size_t)1 << 30, qe_hostmem::margin() / 2, bounded);
        if (evicted) { qe_drv::Reg g; malloc_trim(0); }  // pageable copies: the allocator's free pages back to the host (once per pass)
        // (host memory pressure holding: what the guard evicted is not written again; the cap goes down by it, not by the
        // archive's normal turnover; follow-up review F2)
        if (press_held && press_cap != SIZE_MAX) press_cap -= std::min(press_cap, ua > aused() ? ua - aused() : (size_t)0);
        static double last_log = -1e18;  // a persistent deficit (nothing left to give) is logged once a minute
        const double tnow = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        if (hpool.pinned() == p0 && hpool.used() == u0 && tnow - last_log < 60) return;
        last_log = tnow;
        fprintf(stderr, "[qflash] archive: host memory below the margin by %.1f GB (MemAvailable %.1f GB, margin %.1f GB): "
                        "archive %.1f -> %.1f GB used, %.1f -> %.1f GB pinned\n", d0 / 1e9, qe_hostmem::available(true) / 1e9,
                qe_hostmem::margin() / 1e9, u0 / 1e9, hpool.used() / 1e9, p0 / 1e9, hpool.pinned() / 1e9);
    }
    // ---- runtime host-memory pressure (memory_pressure.h): the staged response, stepped by qe_mem_guard and qe_archive_more
    // (~1/s, the scheduler thread between steps; never from inside a step: new_blob's mem_guard keeps only the deficit guard)
    using PR = qe_memp::Policy::Result;
    size_t host_held() const { return hpool.used() + hpool.pinned_free(); }  // the archive pool's host bytes (pinned + pageable)
    // give back `want` bytes of the pool through kve::give_back (free slabs, compaction, then `evict` one by one); the bytes
    // the host got back
    template <class Evict>
    size_t press_shed(size_t want, Evict evict) {
        const size_t h0 = host_held(), target = h0 > want ? h0 - want : 0;
        size_t ep = 0;
        bool evicted = false;
        kve::give_back([&] { return std::max(qe_hostmem::deficit(true), host_held() > target ? host_held() - target : (size_t)0); },
            [&](size_t x) { hpool.release(x); }, [&](size_t x) { return compact_archive(x); }, [&] { return hpool.pinned_free(); },
            [&](size_t& cost) { if (!evict(cost)) return false; evicted = true; return true; },
            ep, (size_t)1 << 30, (size_t)-1, true);
        if (evicted) { qe_drv::Reg g; malloc_trim(0); }
        const size_t h1 = host_held();
        return h0 > h1 ? h0 - h1 : 0;
    }
    bool ng_unpin_failed = false;  // (the staging buffers could not be allocated: the table stays pinned, no retry)
    bool ng_wait_logged = false;
    // stage 5: the pinned n-gram table to the page-cache path (the boot fallback: rows staged by a host thread from the file
    // mapping, same bytes, so outputs do not change). All ranks idle first; the pinned copy is given back by a background
    // thread, registration by registration in the scheduler's idle gaps (drv_gate.h). 1 done or under way, 0 not possible,
    // -1 not now (a prompt in flight: the next action)
    int ngram_unpin() {
        if (!ng_pinned || !ng_pin || ng_unpin_failed || ng_map.size() != 128 || ht.ngram8.size() != 128 || env_int("FLASH_NGRAM_HMM", 0))
            return 0;
        if (!pfs.empty()) return -1;
        if (pph) {
            std::lock_guard<std::mutex> l(pph->mu);
            if (pph->st != 0) return -1;
        }
        drain();
        if (ra) ra->drop();
        std::atomic<bool> ok{true};  // (mode B: the stage threads run the job in parallel)
        // the staging buffers first: the rows they read stay the pinned copy until every rank stages (a rank that staged
        // reads the same bytes through its stager); a failed allocation leaves the copy pinned and in use, for good. Graphs
        // are dropped only on a rank that switched now (they hold the old device-side table pointers)
        auto sw = [&](Worker* w) {
            if (w->ngram_staged()) return;
            if (!w->start_ngram_stage(&ht, true)) { ok = false; return; }
            w->drop_all_graphs(nullptr);
        };
        int dev = 0;
        cudaGetDevice(&dev);
        each(sw, "ngram_unpin");
        if (pph && pph->pp) pph->pp->all([&](int, Worker* w) { sw(w); });
        else if (pph) for (Worker* w : pph->S) sw(w);
        cudaSetDevice(dev);  // (the scheduler thread's device as before: in TP `each` runs on this thread; review L4)
        if (!ok) {
            ng_unpin_failed = true;
            fprintf(stderr, "[qflash] host memory pressure: the n-gram table stays pinned (no host memory for the staging buffers)\n");
            return 0;
        }
        for (int i = 0; i < 128; i++) ht.ngram8[i] = (const uint8_t*)ng_map[i];
        for (int i = 0; i < 128; i++) ngd.q8[i] = nullptr, ngd.shard[i] = nullptr;  // (nothing may read the pinned copy)
        // (the stager threads read ht.ngram8 per row: the stores are published before the next launch, which is a driver
        // call; the GPU's request flag and the stager's __sync_synchronize order it after them; review L7)
        std::atomic_thread_fence(std::memory_order_seq_cst);
        {
            uintptr_t lo = ~(uintptr_t)0, hi = 0;
            for (const char* m : ng_map) { lo = std::min(lo, (uintptr_t)m); hi = std::max(hi, (uintptr_t)m); }
            hi += (size_t)NGRAM_ROWS * ht.ngrb;
            if (env_int("FLASH_NGRAM_RANDOM", 1)) madvise((void*)(lo & ~(uintptr_t)4095), hi - (lo & ~(uintptr_t)4095), MADV_RANDOM);
        }
        ng_pinned = false;
        hb.ngram_pinned = false;
        ng_unpin_state = 1;
        const char* pin = ng_pin;
        ng_pin = nullptr;
        ng_unpin_th = std::thread([this, pin] {
            const double t0 = now_ms();
            for (int i = 0; i < 10 && !ng_unpin_stop; i++) std::this_thread::sleep_for(std::chrono::milliseconds(100));
            size_t n = 0;
            double piece_ms = 0;
            int bad = 0;
            const bool done = !ng_unpin_stop && unpin_host(pin, &ng_unpin_stop, &n, &piece_ms, &bad);
            ng_unpin_state = done ? 2 : 1;
            if (done)
                fprintf(stderr, "[qflash] host memory pressure: n-gram table unpinned, %.1f GB returned to the host in %.1f s "
                                "(longest unregister %.0f ms; rows from the page cache now, pinned again at the next start)\n",
                        n / 1e9, (now_ms() - t0) / 1e3, piece_ms);
            else if (!ng_unpin_stop)
                fprintf(stderr, "[qflash] host memory pressure: %d pieces of the n-gram table's pinned copy failed to unregister "
                                "and stay held (the others went back); rows come from the page cache\n", bad);
        });
        return 1;
    }
    size_t press_prev_held = SIZE_MAX;  // the pool's host bytes after the previous action
    bool droppable_pins() const {
        for (auto& x : pins)
            if (&x != hold_pin) return true;
        return false;
    }
    // one action of stage s
    PR press_act(int s, size_t step, std::string& what) {
        const PR r = press_act1(s, step, what);
        press_prev_held = host_held();
        return r;
    }
    PR press_act1(int s, size_t step, std::string& what) {
        char b[256];
        // nothing back from this action, but the pool shrank since the previous one (the deficit guard of the same call
        // compacted and released first, spending the compaction budget): the response works, no step on (follow-up F1)
        auto shrank = [&](const char* by) {
            const size_t h = host_held();
            if (press_prev_held == SIZE_MAX || h + ((size_t)64 << 20) >= press_prev_held) return false;
            snprintf(b, sizeof b, "%.1f GB returned to the host since the last action (%s)", (press_prev_held - h) / 1e9, by);
            what = b;
            return true;
        };
        switch (s) {
        case qe_memp::HOLD:
            if (press_held) return PR::EMPTY;
            press_held = true;
            press_cap = aused();
            snprintf(b, sizeof b, "archive held at %.1f GB, pinning and new pinned prefixes stopped", press_cap / 1e9);
            what = b;
            return PR::GAVE;
        case qe_memp::RELEASE: {
            const size_t p0 = hpool.pinned(), got = hpool.release((size_t)-1);
            if (!got) return PR::EMPTY;
            snprintf(b, sizeof b, "%.1f GB of free archive slabs returned (pinned %.1f -> %.1f GB)", got / 1e9, p0 / 1e9, hpool.pinned() / 1e9);
            what = b;
            return PR::GAVE;
        }
        case qe_memp::SHRINK: {
            const size_t u0 = aused();
            const size_t got = press_shed(step, [&](size_t& cost) {
                Conv* v = copy_victim(nullptr);
                if (!v) return false;
                cost = copy_bytes(*v);
                evict_copy(v, "host memory pressure");
                return true;
            });
            press_cap = std::min(press_cap, aused());
            // only memory the host got back counts: copies evicted while a holder keeps their slab (or compaction spent its
            // budget) return nothing yet: WAIT while copies are left (the next action tries again), EMPTY when none is
            if (!got) return shrank("the archive's guard") ? PR::GAVE : copy_victim(nullptr) ? PR::WAIT : PR::EMPTY;
            snprintf(b, sizeof b, "archive %.1f -> %.1f GB used, %.1f GB returned to the host", u0 / 1e9, aused() / 1e9, got / 1e9);
            what = b;
            return PR::GAVE;
        }
        case qe_memp::PREFIXES: {
            const size_t p0 = pin_used, n0 = pins.size();
            const size_t got = press_shed(step, [&](size_t& cost) {
                const size_t pb = pin_used;
                if (!drop_pin("host memory pressure")) return false;
                cost = pb - pin_used;
                return true;
            });
            // (#40) blobs of a dropped pin that a restored conversation shares now count in aused(): back under the budget
            if (pins.size() != n0) make_room(0, nullptr);
            if (!got) return shrank("the archive's guard") ? PR::GAVE : droppable_pins() ? PR::WAIT : PR::EMPTY;
            snprintf(b, sizeof b, "%zu pinned prefixes dropped (%.2f -> %.2f GB), %.1f GB returned to the host", n0 - pins.size(), p0 / 1e9,
                     pin_used / 1e9, got / 1e9);
            what = b;
            return PR::GAVE;
        }
        case qe_memp::NGRAM: {
            // the table goes only once the archive and the pinned prefixes are gone (stage 3 / 4 reached here by WAITs
            // in a row, or a copy written since: those go first; follow-up F1)
            if (copy_victim(nullptr)) {
                const PR r = press_act1(qe_memp::SHRINK, step, what);
                return r == PR::GAVE ? PR::GAVE : PR::WAIT;
            }
            if (droppable_pins()) {
                const PR r = press_act1(qe_memp::PREFIXES, step, what);
                return r == PR::GAVE ? PR::GAVE : PR::WAIT;
            }
            const int r = ngram_unpin();
            if (r == 0) return PR::EMPTY;
            if (r < 0) {
                if (!ng_wait_logged)
                    fprintf(stderr, "[qflash] host memory pressure: stage 5 waits for the prompts in flight\n");
                ng_wait_logged = true;
                return PR::WAIT;
            }
            what = "n-gram table to the page cache, its pinned copy goes back in the background";
            return PR::GAVE;
        }
        }
        return PR::EMPTY;
    }
    double press_last = -1e18;
    void mem_pressure() {
        const double now = qe_memp::now_s();
        if (now - press_last < 0.5) return;  // (qe_mem_guard and qe_archive_more both step it: at most twice a second)
        press_last = now;
        if (!mp.config().on) {
            std::lock_guard<std::mutex> l(press_mu);
            press_json = "{\"on\": false}";
            return;
        }
        qe_memp::Monitor::get().start();
        const qe_memp::Reading r = qe_memp::Monitor::get().last();
        const qe_memp::Policy::Event ev = mp.step(r, now);
        if (ev.to < ev.from) {
            fprintf(stderr, "[qflash] host memory pressure: calm for %.0f s, stage %d -> %d (%s)%s; %s\n",
                    mp.config().recover_s * mp.recover_mult(), ev.from, ev.to, qe_memp::stage_name(ev.to),
                    ev.to == 0 ? ": growth resumes" : "", qe_memp::describe(r).c_str());
            if (ev.to == 0) { press_held = false; press_cap = SIZE_MAX; ng_wait_logged = false; press_prev_held = SIZE_MAX; }
            if (ev.from == qe_memp::NGRAM && ng_unpin_state.load())
                fprintf(stderr, "[qflash] host memory pressure: the n-gram table stays in the page cache until the next start\n");
        }
        // a small deficit with no stalls and no swap-in: shed what it asks for, not a whole step (review L8)
        const size_t step = ev.f.deficit_only ? std::min((size_t)mp.config().step, (size_t)ev.f.deficit + ((size_t)1 << 30))
                                              : (size_t)mp.config().step;
        for (int guard = 0; mp.act_due() && guard < 8; guard++) {
            const int s = mp.stage();
            if (s > qe_memp::NONE) qe_memp::g_stage().store(std::max(qe_memp::g_stage().load(), s));  // (holding before the action)
            std::string what;
            const PR res = press_act(s, step, what);
            const bool was_exh = mp.exhausted();
            mp.acted(now, res);
            if (res == PR::GAVE)
                fprintf(stderr, "[qflash] host memory pressure: stage %d (%s): %s; %s\n", s, qe_memp::stage_name(s), what.c_str(),
                        qe_memp::describe(r).c_str());
            else if (mp.exhausted() && !was_exh)
                fprintf(stderr, "[qflash] host memory pressure: stage %d, nothing left to give back (%s)\n", s, qe_memp::describe(r).c_str());
        }
        qe_memp::g_stage().store(mp.stage());
        std::lock_guard<std::mutex> l(press_mu);
        press_json = qe_memp::json(mp, r);
        press_json.pop_back();  // (the object's "}")
        press_json += std::string(", \"ngram_pinned_now\": ") + (ng_pinned ? "true" : "false") + "}";
    }
    // room for `need` more bytes in the archive for `keep`'s write, false when it does not fit (keep is never touched).
    // ROOM_REQUIRED (a request needs it): evicts in the one order. ROOM_OLDER (the reclaim under pressure, user decision
    // 2026-11-05): the same, only what goes before the writer in the archive order, so never anything newer. ROOM_NONE (background archive, the reclaim without pressure): evicts nothing. Bigger than the whole
    // limit: nothing is evicted for it
    bool make_room(size_t need, const Conv* keep, Room mode = ROOM_REQUIRED) {
        auto may_go = [&](const Conv& c) {
            if (mode == ROOM_NONE || copy_stays(c, keep)) return false;
            return mode != ROOM_OLDER || (keep && kve::goes_first(copy_rank(c), copy_rank(*keep)));
        };
        return kve::make_room(need, eff_budget(), [&] { return aused(); },
            [&] {
                std::vector<const void*> pinned;  // (a pinned prefix keeps its blobs alive, a disk write in progress too)
                for (auto& x : pins) { pinned.push_back(x.kv.get()); pinned.push_back(x.st.get()); }
                if (dk) dk->held(pinned);
                return kve::freeable(convs, may_go, pinned, [](const HBlob& b) { return blob_bytes(b); });
            },
            [&]() -> Conv* {
                Conv* v = mode == ROOM_NONE ? nullptr : copy_victim(keep);
                return v && may_go(*v) ? v : nullptr;
            },
            [&](Conv* v) { evict_copy(v, "archive full"); });
    }
    template <class B>
    std::shared_ptr<B> new_blob(const std::vector<size_t>& sizes, const Conv* keep, Room mode = ROOM_REQUIRED) {
        size_t tot = 0;
        for (size_t s : sizes) tot += (s + 4095) / 4096 * 4096;
        mem_guard(keep);
        if (!make_room(tot, keep, mode)) return nullptr;
        auto b = std::make_shared<B>();
        b->layout = layout;
        if (!b->alloc(&hpool, sizes)) return nullptr;
        return b;
    }
    // committed / end state of slot s -> host
    // the drafter's rows a state of slot s at pos may hold (room estimates)
    size_t dfl_room(int pos) const { return k > 0 && W[0]->dfl_on() ? Worker::dfl_tail(pos) : 0; }
    std::shared_ptr<State> save_state(int s, bool pend, int kind, Room mode = ROOM_REQUIRED, bool rows = true) {
        // [park-lossless] with the drafter's context rows (card 0's; none without the DFlash2 drafter)
        const bool small = !pend && ckpt_fp16_env();  // (a prompt checkpoint under FLASH_CKPT_FP16)
        const int wide = small ? 0 : -1;
        int dctx = 0;
        if (rows && !small && k > 0 && W[0]->dfl_on()) {
            const int at = (int)sl[s].hist.size();
            each([&](Worker* w) { const int c = w->dfl_arch_ctx(s, at); if (w == W[0]) dctx = c; }, "dfl_arch_ctx");
        }
        auto pc = [&](int r, std::vector<Worker::Piece>& ps) {
            Worker::StateIo io;
            io.wide = wide;
            W[r]->state_pieces_of(s, pend, ps, io);
            if (r == 0) W[r]->dfl_arch_pieces(s, dctx, ps);
        };
        auto pcs = [&](int r, std::vector<Worker::Piece>& ps) { W[r]->state_sizes_of(s, pend, ps, wide); };  // ([scale-s16] review M1: no side effect)
        std::vector<size_t> sz = sizes_of(pcs);
        sz[0] += Worker::dfl_tail(dctx);
        auto st = new_blob<State>(sz, sl[s].conv, mode);
        if (!st) return nullptr;
        st->dctx = dctx;
        st->tail = Worker::dfl_tail(dctx);
        xfer(*st, pc, true);
        if (arch_check_on()) {
            size_t nf = 0;
            for (int r = 0; r < (int)st->p.size(); r++) if (st->p[r]) nf += arch_nf_f32(*st, r);
            if (nf) {
                char w[96];
                snprintf(w, sizeof w, "state save (slot %d, pos %zu, kind %d)", s, sl[s].hist.size(), kind);
                arch_report(w, *st, "", nf);
            }
        }
        st->pos = sl[s].hist.size();
        st->pend = pend;
        st->prev_m = 0;
        if (pend) {  // pending rows of the slot's last forward
            int pm = 0;
            each([&](Worker* w) { if (w == W[0]) pm = w->slot_prev_m(s); }, "save_state");
            st->prev_m = pm;
        }
        st->kind = kind;
        return st;
    }
    // bytes of a state on card r with S as fp16 (wide 0) or fp32 (1)
    size_t state_bytes(int r, bool pend, int wide, int rows) const {
        std::vector<Worker::Piece> ps;
        W[r]->state_sizes_of(0, pend, ps, wide, rows);
        return bytes_of(ps);
    }
    // state st -> slot y (bound), at the precision it was saved with
    // (rows: with the drafter's rows; a state without them leaves the slot's drafter context as it is)
    void load_state(State& st, int y, bool rows = true) {
        xfer(st, [&](int r, std::vector<Worker::Piece>& ps) { 
            Worker::StateIo io;
            io.write = true, io.bytes = st.n[r] - (r ? 0 : st.tail), io.rows = st.prev_m;
            W[r]->state_pieces_of(y, st.pend, ps, io);
        }, false);
        if (rows && st.dctx > 0 && W[0]->dfl_on())
            each([&](Worker* w) { w->dfl_arch_load(y, st.dctx, st.p[0] + st.n[0] - st.tail); }, "dfl_arch_load");
        each([&](Worker* w) { w->set_slot_prev_m(y, st.pend ? st.prev_m : 0); }, "set_prev_m");
    }
    // [park-lossless] the conversation's end state is slot s's state now (same tokens, same pending rows)
    bool end_is_now(int s) const {
        const Slot& q = sl[s];
        const Conv* c = q.conv;
        return c && !q.dirty && c->end && c->end->pend && c->end->pos == (int)q.hist.size() &&
               c->end->prev_m == W[0]->slot_prev_m(s) && c->toks == q.hist;
    }
    // [park-lossless] fp16 slot storage: the bound slot holds no running reply (idle or parked) and its state is fp32 in the
    // workspace, which the next bind / batched step takes over: its end state goes to the archive first (the idle archiver
    // writes the same one; a slot it already synced costs nothing). A parked reply's is required; an idle conversation's pushes
    // out only copies that go before its own, and is not written under host memory pressure (the fp16 copy is all that stays then)
    long long n_keep = 0, n_keep_us = 0, n_keep_miss = 0;
    void keep_wide() {
        Slot& q = sl[cs];
        if (q.active || !q.conv || !budget || q.dirty || q.fault || q.hist.empty() || !W[0]->state_wide(cs) || end_is_now(cs)) return;
        const double t0 = now_ms();
        const bool parked = q.conv->parked > 0;
        if (!parked && (qe_hostmem::deficit() || qe_memp::holding())) { n_keep_miss++; return; }
        auto st = save_state(cs, true, 0, parked ? ROOM_REQUIRED : ROOM_OLDER);
        if (!st) { n_keep_miss++; return; }
        q.conv->toks = q.hist;
        q.conv->end = st;
        n_keep++;
        n_keep_us += (long long)((now_ms() - t0) * 1e3);
    }
    // archive slot s's conversation: KV of [kv_n, min(hist, upto)); with `end`, then its end state
    bool sync(int s, int upto = 1 << 30, bool end = true, Room mode = ROOM_REQUIRED) {
        Slot& q = sl[s];
        Conv* c = q.conv;
        if (!c || !budget) return false;
        ppb_settle();  // mode B: the buffered steps become hist before it is read (review pp H1)
        const int hn = q.hist.size();
        const double t0 = now_ms();
        if (c->kv_n > hn) kve::cut(*c, hn);  // the sequence was cut: drop what lies beyond
        const int t1 = std::min(hn, upto);
        const int t0p = c->kv_n, b = q.base;
        auto pc = [&](int r, std::vector<Worker::Piece>& ps) { W[r]->kv_pieces_at(b, t0p, t1, ps); };
        if (mode == ROOM_OLDER) {  // rows and state fit together or nothing older goes: a state refused after the rows would lose both
            size_t need = 0;
            auto add = [&](const std::vector<size_t>& v) { for (size_t x : v) need += (x + 4095) / 4096 * 4096; };
            if (t1 > t0p) add(sizes_of(pc));
            if (t1 == hn && end && !q.dirty && !end_is_now(s)) {
                add(sizes_of([&](int r, std::vector<Worker::Piece>& ps) { W[r]->state_sizes_of(s, true, ps); }));
                need += dfl_room(hn);
            }
            if (need && !make_room(need, c, mode)) return false;
        }
        if (t1 > t0p) {
            auto sg = new_blob<Seg>(sizes_of(pc), c, mode);
            if (!sg) return false;
            xfer(*sg, pc, true);
            if (arch_check_on())
                if (const size_t nf = seg_nf(*sg, t0p, t1)) {
                    char w[96];
                    snprintf(w, sizeof w, "segment save (slot %d, conversation %d, [%d, %d))", s, c->id, t0p, t1);
                    arch_report(w, *sg, "", nf);
                }
            sg->t0 = t0p;
            sg->t1 = t1;
            c->segs.push_back(sg);
            c->kv_n = t1;
        }
        if (t1 < hn || !end) return true;
        if (!end_is_now(s)) {  // ([park-lossless] else keep_wide wrote it, at more precision than the storage has)
            c->toks = q.hist;
            c->end = nullptr;
            if (!q.dirty) {
                c->end = save_state(s, true, 0, mode);
                if (!c->end) return false;
            }
        }
        q.synced = true;
        n_sync++;
        if (log) fprintf(stderr, "[qflash] archive: conversation %d (slot %d) synced at %d tokens (%.1f ms, %.2f GB host, %.1f GB pinned)\n",
                         c->id, s, hn, now_ms() - t0, hpool.used() / 1e9, hpool.pinned() / 1e9);
        return true;
    }
    // ---- pinned prefixes (FLASH_PREFIX_GB)
    // drop the least recently used pinned prefix (no priority, user decision 2026-11-12); false: none
    bool drop_pin(const char* why) {
        auto v = pins.end();
        for (auto it = pins.begin(); it != pins.end(); ++it)
            if (&*it != hold_pin && (v == pins.end() || it->used < v->used)) v = it;
        if (v == pins.end()) return false;
        fprintf(stderr, "[qflash] archive: pinned prefix %zu tokens dropped (%s; %.2f GB, pinned %.2f of %.2f GB)\n",
                v->toks.size(), why, v->bytes / 1e9, (pin_used - v->bytes) / 1e9, pin_budget / 1e9);
        pin_used -= v->bytes;
        pins.erase(v);
        n_pin_drop++;
        return true;
    }
    Pin* find_pin(const int* ids, int pos, long long sk) {
        for (auto& x : pins)
            if (x.steer == sk && (int)x.toks.size() == pos && std::equal(x.toks.begin(), x.toks.end(), ids)) return &x;
        return nullptr;
    }
    // pin the system end of slot s at pos (its rows [0, pos) are in its region, st = its committed state at pos)
    void pin_prefix(int s, int pos, const std::shared_ptr<State>& st) {
        Slot& q = sl[s];
        Conv* c = q.conv;
        if (!pin_budget || !budget || !c || pos < ckpt_min || (int)q.hist.size() < pos) return;
        if (Pin* x = find_pin(q.hist.data(), pos, c->steer)) {
            x->used = ++tick;
            return;
        }
        if (qe_memp::holding()) return;  // (host memory pressure: no new pinned prefix)
        if (!st || st->pos != pos || st->pend) return;
        const double t0 = now_ms();
        const int b = q.base;
        auto pc = [&](int r, std::vector<Worker::Piece>& ps) { W[r]->kv_pieces_at(b, 0, pos, ps); };
        const std::vector<size_t> sizes = sizes_of(pc);
        size_t need = blob_bytes(*st);
        for (size_t x : sizes) need += (x + 4095) / 4096 * 4096;
        if (need > pin_budget) {
            fprintf(stderr, "[qflash] archive: system prefix %d tokens not pinned (%.2f GB > FLASH_PREFIX_GB %.2f)\n", pos,
                    need / 1e9, pin_budget / 1e9);
            return;
        }
        const long long nd = n_pin_drop;
        while (pin_used + need > pin_budget && drop_pin("pin budget")) {}
        // (#40) a dropped pin's blobs that a conversation restored from it still holds now count in aused(): back under the budget
        if (n_pin_drop != nd) make_room(0, c);
        if (pin_used + need > pin_budget) return;
        mem_guard();
        if (qe_hostmem::headroom() < need) return;  // the host is short of memory
        auto kv = std::make_shared<Seg>();
        kv->layout = layout;
        if (!kv->alloc(&hpool, sizes)) return;
        xfer(*kv, pc, true);
        kv->t0 = 0;
        kv->t1 = pos;
        Pin p;
        p.toks.assign(q.hist.begin(), q.hist.begin() + pos);
        p.steer = c->steer;
        p.kv = kv;
        p.st = st;
        p.bytes = need;
        p.used = ++tick;
        pins.push_back(std::move(p));
        pin_used += need;
        n_pin++;
        fprintf(stderr, "[qflash] archive: pinned system prefix %d tokens of slot %d (%.2f GB: KV %.2f + state %.2f; "
                        "pinned %.2f of %.2f GB, %zu prefixes, %.1f ms)\n", pos, s, need / 1e9, (need - blob_bytes(*st)) / 1e9,
                blob_bytes(*st) / 1e9, pin_used / 1e9, pin_budget / 1e9, pins.size(), now_ms() - t0);
    }
