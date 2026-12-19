// 27B engine (Engine: scheduler, slots, archive): host RAM budget and pressure. Lines 2465-2669 of engine.cpp before the q27 split.
// Holds: ram_budget, mem_guard, press_act, mem_pressure, ram_fits, ram_make_room, disk_make_room.
// Piece of engine.cpp, included there at file scope in the old order; not a standalone file.
size_t Engine::ram_budget() {
    size_t cap = std::min(archive_budget_, archive_used_ + hpool_.pinned_free() + qe_hostmem::headroom());
    if (qe_memp::holding() && press_cap_ != SIZE_MAX) cap = std::min(cap, press_cap_);  // (pressure: no growth)
    if (cap < archive_budget_) {
        if (cap_log_.due(cap / 1e9))
            printf("archive: host memory low, budget capped at %.1f of %.1f GB (%.1f GB used, MemAvailable %.1f GB, "
                   "margin %.1f GB)\n", cap / 1e9, archive_budget_ / 1e9, archive_used_ / 1e9,
                   qe_hostmem::available() / 1e9, qe_hostmem::margin() / 1e9), fflush(stdout);
    } else if (cap_log_.last_gb >= 0) {
        printf("archive: host memory ok again, budget %.1f GB\n", archive_budget_ / 1e9), fflush(stdout);
        cap_log_.reset();
    }
    return cap;
}

// memory pressure from outside (another process grew): below the margin, free pinned slabs go back to the host
// first, then archives in ram_make_room's order
void Engine::mem_guard(bool vram) {
    if (vram) vram_tick();  // (also when idle: the server calls this every second; a shrunk pool grows back without requests, H1)
    mem_pressure();
    if (!qe_hostmem::deficit()) return;
    {  // pre-pinned snapshot buffers not in use go back first (taken again on demand while the host has room, review M2)
        std::vector<std::vector<void*>> fb;
        {  // (only as many as cover the deficit: up to ~19 GB of them since [q27-snap-size], review try 5 L2)
            size_t tot = 0;
            for (auto& w : workers_) tot += w->snapshot_bytes();
            const size_t d = qe_hostmem::deficit(true);
            std::lock_guard<std::mutex> lk(snap_mu_);
            for (size_t got = 0; !free_bufs_.empty() && got < std::max<size_t>(d, 1); got += tot) {
                fb.push_back(std::move(free_bufs_.back()));
                free_bufs_.pop_back();
            }
        }
        for (auto& b : fb)
            for (void* p : b) cudaFreeHost(p);
        if (!fb.empty()) printf("snapshots: host memory below the margin: %zu unused snapshot buffers freed\n", fb.size()), fflush(stdout);
    }
    if (!archive_budget_) return;
    const size_t d = qe_hostmem::deficit(true);
    if (!d) return;
    const size_t u0 = archive_used_, p0 = hpool_.pinned_bytes();
    size_t got = hpool_.release(d);
    if (got < d) {
        ram_make_room(0, 2, u0 > d - got ? u0 - (d - got) : 0);
        got += hpool_.release(d - got);
    }
    // (while holding, what the guard evicted is not written again: the cap goes down by it, not by normal turnover; F2)
    if (press_held_ && press_cap_ != SIZE_MAX) press_cap_ -= std::min(press_cap_, u0 > archive_used_ ? u0 - archive_used_ : (size_t)0);
    static double last_log = -1e18;  // a persistent deficit (nothing left to give) is logged once a minute
    const double tnow = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    if (got == 0 && archive_used_ == u0 && tnow - last_log < 60) return;
    last_log = tnow;
    printf("archive: host memory below the margin by %.1f GB (MemAvailable %.1f GB, margin %.1f GB): archive %.1f -> "
           "%.1f GB used, %.1f -> %.1f GB pinned\n", d / 1e9, qe_hostmem::available(true) / 1e9, qe_hostmem::margin() / 1e9,
           u0 / 1e9, archive_used_ / 1e9, p0 / 1e9, hpool_.pinned_bytes() / 1e9), fflush(stdout);
}

// one action of stage s (host_pressure.h): GAVE, WAIT (nothing back yet, something left), EMPTY (nothing left)
qe_memp::Policy::Result Engine::press_act(int s, size_t step, std::string& what) {
    using PR = qe_memp::Policy::Result;
    char b[256];
    switch (s) {
    case qe_memp::HOLD:
        if (press_held_) return PR::EMPTY;
        press_held_ = true;
        press_cap_ = archive_used_;
        hpool_.wake();  // (a pinner waiting for an idle gap checks the hold before it registers, review M1)
        snprintf(b, sizeof b, "archive held at %.1f GB, pinning stopped", press_cap_ / 1e9);
        what = b;
        return PR::GAVE;
    case qe_memp::RELEASE: {
        size_t nb = 0;
        {  // pre-pinned snapshot buffers not in use first (not taken again while holding)
            std::vector<std::vector<void*>> fb;
            {
                std::lock_guard<std::mutex> lk(snap_mu_);
                fb.swap(free_bufs_);
            }
            for (auto& v : fb)
                for (void* p : v) cudaFreeHost(p), nb++;
        }
        const size_t p0 = hpool_.pinned_bytes(), got = hpool_.release((size_t)-1);
        if (!got && !nb) return PR::EMPTY;
        snprintf(b, sizeof b, "%.1f GB of free archive slabs returned (pinned %.1f -> %.1f GB), %zu unused snapshot buffers freed",
                 got / 1e9, p0 / 1e9, hpool_.pinned_bytes() / 1e9, nb);
        what = b;
        return PR::GAVE;
    }
    case qe_memp::SHRINK: {
        // archives go 1 GB at a time until `step` came back to the host (whole slabs released, pageable archives freed:
        // charged() falls) or step + one slab was evicted without it (no compaction here: a slab goes back only when every
        // archive in it went; evicting on would lose the archive for nothing; review M1)
        const size_t u0 = archive_used_, c0 = (size_t)qe_hostmem::charged().load();
        static const size_t slab = (size_t)(env_double("QE_ARCHIVE_SLAB_GB", 4.0) * (1ull << 30));
        size_t got = 0;
        while (archive_used_ > 0 && got < step && u0 - archive_used_ < step + slab) {
            const size_t u = archive_used_;
            ram_make_room(0, 2, u > ((size_t)1 << 30) ? u - ((size_t)1 << 30) : 0);
            hpool_.release((size_t)-1);
            const size_t c = (size_t)qe_hostmem::charged().load();
            got = c0 > c ? c0 - c : 0;
            if (archive_used_ == u) break;  // (nothing evictable)
        }
        press_cap_ = std::min(press_cap_, archive_used_);
        if (!got) {
            if (archive_used_ < u0 && !press_wait_logged_) {
                printf("host memory pressure: stage 3: %.1f GB of archives evicted, no slab returned yet\n", (u0 - archive_used_) / 1e9);
                fflush(stdout);
                press_wait_logged_ = true;
            }
            return archive_used_ > 0 && archive_used_ < u0 ? PR::WAIT : PR::EMPTY;
        }
        snprintf(b, sizeof b, "archive %.1f -> %.1f GB used, %.1f GB returned to the host", u0 / 1e9, archive_used_ / 1e9, got / 1e9);
        what = b;
        return PR::GAVE;
    }
    }
    return PR::EMPTY;
}

// runtime host-memory pressure (host_pressure.h): the staged response, stepped by the server's ~1/s check and archive_more
void Engine::mem_pressure() {
    const double now = qe_memp::now_s();
    if (now - press_last_ < 0.5) return;
    press_last_ = now;
    if (!mp_.config().on) {
        std::lock_guard<std::mutex> l(press_mu_);
        press_json_ = "{\"on\": false}";
        return;
    }
    qe_memp::Monitor::get().start();
    const qe_memp::Reading r = qe_memp::Monitor::get().last();
    const qe_memp::Policy::Event ev = mp_.step(r, now);
    if (ev.to < ev.from) {
        printf("host memory pressure: calm for %.0f s, stage %d -> %d (%s)%s; %s\n", mp_.config().recover_s * mp_.recover_mult(),
               ev.from, ev.to, qe_memp::stage_name(ev.to), ev.to == 0 ? ": growth resumes" : "", qe_memp::describe(r).c_str());
        fflush(stdout);
        if (ev.to == 0) { press_held_ = false; press_cap_ = SIZE_MAX; press_wait_logged_ = false; }
    }
    const size_t step = ev.f.deficit_only ? std::min((size_t)mp_.config().step, (size_t)ev.f.deficit + ((size_t)1 << 30))
                                          : (size_t)mp_.config().step;
    for (int guard = 0; mp_.act_due() && guard < 8; guard++) {
        const int s = mp_.stage();
        if (s > qe_memp::NONE) qe_memp::g_stage().store(std::max(qe_memp::g_stage().load(), s));
        std::string what;
        const qe_memp::Policy::Result res = press_act(s, step, what);
        const bool was_exh = mp_.exhausted();
        mp_.acted(now, res);
        if (res == qe_memp::Policy::GAVE)
            printf("host memory pressure: stage %d (%s): %s; %s\n", s, qe_memp::stage_name(s), what.c_str(), qe_memp::describe(r).c_str());
        else if (mp_.exhausted() && !was_exh)
            printf("host memory pressure: stage %d, nothing left to give back (%s)\n", s, qe_memp::describe(r).c_str());
        fflush(stdout);
    }
    qe_memp::g_stage().store(mp_.stage());
    std::lock_guard<std::mutex> l(press_mu_);
    press_json_ = qe_memp::json(mp_, r);
}

qe_arch::Rank Engine::arch_rank(const KvArchive& a) const { return {a.last_s, a.used}; }

// Whether a write of `need` bytes fits once everything it may evict is gone. older_than (an optional write): it may evict
// only what goes before the writer in the order.
bool Engine::ram_fits(size_t need, const qe_arch::Rank* older_than) {
    const size_t can = qe_arch::can_free(archives_, [&](const KvArchive& a) { return arch_rank(a); }, older_than);
    return archive_used_ - can + need <= ram_budget();
}

// Free host memory for `need` more bytes of an archive, in the one order (kv_archive_order.h): least recently used
// conversation first, every conversation alike. Pinned prefixes are not
// part of the budget. false: no room (the caller skips archiving). An archive that is also on disk only loses its memory copy.
bool Engine::ram_make_room(size_t need, int prio, size_t limit) {
    if (limit == (size_t)-1) limit = ram_budget();
    while (archive_used_ + need > limit) {
        auto rank = [&](const KvArchive& a) { return arch_rank(a); };
        auto lru = qe_arch::victim(archives_, rank);
        if (lru == archives_.end()) return false;
        if (pool_log_)
            printf("archive: drop %d tokens prio %d (%.2f GB) for %.2f GB of prio %d (used %.2f of %.2f GB)\n", lru->n,
                   lru->prio, lru->total / 1e9, need / 1e9, prio, archive_used_ / 1e9, limit / 1e9), fflush(stdout);
        bool on_disk = !lru->path.empty();
        if (on_disk) {
            std::lock_guard<std::mutex> l(lru->disk->mu);
            on_disk = !(lru->disk->done && !lru->disk->ok);  // a failed write is not a copy
        }
        if (on_disk) {
            arch_drop_ram(*lru);
        } else {
            drop_archive(lru);
        }
    }
    return true;
}

void Engine::disk_make_room(size_t need) {
    while (disk_used_ + disk_covered_ + need > disk_budget_) {  // (superseded files not yet deleted count: rereview L2)
        auto lru = archives_.end();
        for (auto it = archives_.begin(); it != archives_.end(); ++it)
            if (!it->path.empty() && !it->hold && (lru == archives_.end() || it->used < lru->used)) lru = it;
        if (lru == archives_.end()) return;
        if (lru->ram) disk_forget(*lru);
        else drop_archive(lru);
    }
}

