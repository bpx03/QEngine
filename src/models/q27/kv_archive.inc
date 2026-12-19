// 27B engine (Engine: scheduler, slots, archive): archive writes, pinned prefixes. Lines 2670-3176 of engine.cpp before the q27 split.
// Holds: drop_covered, archive_subs, stage_subs, archive_slot, bg_prepare / bg_finish, archive_more, pin_prefix, prefix_host, archive_coverage, probe_cached, disk_flush_covered.
// Piece of engine.cpp, included there at file scope in the old order; not a standalone file.
// Drop the archives that an archive of toks[0, n) covers. born_after: spare shorter ones created later than this tick
// (a background archive took its checkpoints at bg_prepare, so it does not hold theirs).
// keep_files (#14 rereview N1 corner): the covering archive gets no file of its own (attached to a shared prefix, or
// steered): a covered archive with a finished file stays as a disk-only entry instead of losing its file.
void Engine::drop_covered(long long sk, const int* toks, int n, unsigned long long born_after, bool keep_files) {
    for (auto it = archives_.begin(); it != archives_.end();) {
        auto nx = std::next(it);
        if (it->sk == sk && it->n <= n && !it->pinned && !it->hold && std::equal(it->toks.begin(), it->toks.begin() + it->n, toks) &&
            !(it->born > born_after && it->n < n)) {
            // its file (qe_disk::cover, kv_disk_eager.h): kept as a disk-only entry when the covering archive gets no file, carried
            // (deleted once the covering archive's file is written: drop_carried / disk_flush_covered), or dropped
            if (!it->path.empty() && it->disk) {
                bool running = false;
                if (disk_eager_) {
                    std::lock_guard<std::mutex> l(disk_mu_);
                    running = disk_cur_path_ == it->path;
                }
                qe_disk::Cover c;
                {
                    std::lock_guard<std::mutex> l(it->disk->mu);
                    c = qe_disk::cover(true, keep_files, it->disk->done, it->disk->ok, it->disk->cancel, running, disk_eager_);
                }
                if (c == qe_disk::Cover::KEEP) {  // its memory copy goes (as ram_make_room does), the file (or its write) stays
                    if (it->ram) arch_drop_ram(*it);
                    it = nx;
                    continue;
                }
                if (c == qe_disk::Cover::CARRY) {
                    const size_t fb = it->file_bytes();
                    covered_files_.push_back({it->path, fb});
                    disk_used_ -= fb;
                    disk_covered_ += fb;  // (rereview M1 / L2: still on the drive until deleted)
                    it->path.clear();
                    it->fsizes.clear();
                }
            }
            if (it->path.empty()) it->disk.reset();
            drop_archive(it);
        }
        it = nx;
    }
}

// The checkpoint states an archive of the first n positions of q keeps, newest first, at most kMaxSubs, and past the cap
// the longest at or below the system-prompt end (q.hint), so a new conversation of that kind still reuses it. They stay
// readable through ArchSub::hold after the archives they came from are gone.
std::vector<Engine::ArchSub> Engine::archive_subs(const Seq& q, int n) {
    const int ng = workers_.size();
    snap_host_wait();  // [q27-snapasync] the snapshot buffers are read on the host (stage_subs / the archive copies)
    // checkpoint states inside [0, n): live snapshots, and those of the archives this one
    // supersedes (e.g. the system-prompt state of a conversation restored after a restart)
    std::vector<ArchSub> subs;
    auto have = [&](int p) {
        for (auto& x : subs) if (x.pos == p) return true;
        return false;
    };
    for (auto& sn : snaps_)
        if (sn.sk == q.sk && sn.pos >= 512 && sn.pos < n && !have(sn.pos) &&
            std::equal(sn.toks.begin(), sn.toks.begin() + sn.pos, q.seq.begin())) {
            ArchSub x{sn.pos, {}, nullptr, false};
            for (int r = 0; r < ng; r++) x.src.push_back((const char*)sn.bufs[r]);
            subs.push_back(std::move(x));
        }
    std::vector<std::list<KvArchive>::iterator> superseded;
    for (auto it = archives_.begin(); it != archives_.end(); ++it)
        if (it->sk == q.sk && it->n <= n && !it->pinned && !it->hold &&
            std::equal(it->toks.begin(), it->toks.begin() + it->n, q.seq.begin()))
            superseded.push_back(it);
    auto add_sub = [&](std::list<KvArchive>::iterator it, size_t si) {  // false: its file cannot be read
        ArchSub x{it->subs[si], {}, it->ram, (bool)it->ram};
        if (!x.hold) {  // on disk only: read just this state
            bool ok = false;
            {
                std::unique_lock<std::mutex> l(it->disk->mu);
                it->disk->cv.wait(l, [&] { return it->disk->done; });
                ok = it->disk->ok;
            }
            const int fd = ok ? open(it->path.c_str(), O_RDONLY) : -1;
            if (fd < 0) return false;
            x.hold = std::make_shared<Bufs>(&hpool_);
            size_t o = it->data_off;
            bool bad = false;  // a checksum mismatch (not a read error)
            for (int r = 0; r < ng && ok; r++) {
                const size_t sb = workers_[r]->snapshot_bytes();
                x.hold->add(sb);
                ok = read_all(fd, x.hold->back().get(), sb,
                              o + workers_[r]->archive_bytes(0, it->n) + si * sb);
                const std::vector<uint64_t>& hs = it->disk->hash;  // (DK-L6; empty: a 0002 file)
                const size_t ns = it->subs.size();
                if (ok && hs.size() == it->sizes.size() * (1 + ns))
                    bad = !(ok = arch_hash(x.hold->back().get(), sb) == hs[r * (1 + ns) + 1 + si]);
                o += it->sizes[r];
            }
            close(fd);
            if (bad) {  // (review L2) the file is no copy any more: as a failed write (arch_present / drop paths skip it)
                {
                    std::lock_guard<std::mutex> l(it->disk->mu);
                    it->disk->ok = false;
                }
                unlink(it->path.c_str());
            }
            if (!ok) {
                fprintf(stderr, "disk cache: state unreadable or checksum mismatch: %s\n", it->path.c_str());
                return false;
            }
            for (int r = 0; r < ng; r++) x.src.push_back(x.hold->at(r).get());
        } else {
            for (int r = 0; r < ng; r++)
                x.src.push_back(it->ram->at(r).get() + workers_[r]->archive_bytes(it->split, it->n) +
                                si * workers_[r]->snapshot_bytes());
        }
        subs.push_back(std::move(x));
        return true;
    };
    for (auto it : superseded)
        for (size_t si = 0; si < it->subs.size(); si++)
            if (!have(it->subs[si]) && !add_sub(it, si)) break;
    // [q27-park-arch] and their end states (first in each GPU's buffer): a parked reply's archive ends at its prompt end,
    // the state the conversation's next turn resumes from when its client replaces the reply; without it that state went
    // with the covered archive once the snapshot store had dropped its copy (64 sessions: ~1 in 3 turns at 8-10K)
    for (auto it : superseded)
        if (it->ram && it->n < n && it->n >= 512 && !have(it->n)) {
            ArchSub x{it->n, {}, it->ram, true};
            for (int r = 0; r < ng; r++) x.src.push_back(it->ram->at(r).get());
            subs.push_back(std::move(x));
        }
    // the system-prompt state may only be in an archive this one does not cover (the conversation that was restored from
    // it, a branch of its own) or in the pinned prefix: it is a prefix of this conversation all the same. Only for what can
    // reach a file (split 0; an attached conversation resumes from the prefix itself). RAM before a file at one position.
    if (!q.split) {
        int sys_pos = 0;
        for (auto& x : subs)
            if (x.pos <= q.hint) sys_pos = std::max(sys_pos, x.pos);
        struct Cand { int pos; bool ram; std::list<KvArchive>::iterator it; int si; };
        std::vector<Cand> cands;
        auto usable = [&](std::list<KvArchive>::iterator it, int p) {
            return p > sys_pos && p <= q.hint && p < n && std::equal(it->toks.begin(), it->toks.begin() + p, q.seq.begin());
        };
        for (auto it = archives_.begin(); it != archives_.end(); ++it) {
            if (it->sk != q.sk) continue;
            if (!it->ram && !arch_file_ready(*it)) continue;  // (rereview L3: no wait on another conversation's write)
            if (it->pinned && it->ram && usable(it, it->n)) cands.push_back({it->n, true, it, -1});
            for (size_t si = 0; si < it->subs.size(); si++)
                if (usable(it, it->subs[si])) cands.push_back({it->subs[si], (bool)it->ram, it, (int)si});
        }
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.pos != b.pos ? a.pos > b.pos : a.ram > b.ram; });
        for (auto& c : cands) {
            if (c.si < 0) {  // a pinned prefix: its state comes first in its buffer
                ArchSub x{c.pos, {}, c.it->ram, false};
                for (int r = 0; r < ng; r++) x.src.push_back(c.it->ram->at(r).get());
                subs.push_back(std::move(x));
                break;
            }
            if (add_sub(c.it, c.si)) break;
        }
    }
    std::sort(subs.begin(), subs.end(), [](const ArchSub& a, const ArchSub& b) { return a.pos > b.pos; });
    // [q27-park-arch] an archive attached to a shared prefix restores only from that prefix's pinned host copy (it is
    // skipped without one), which holds the state at its end: a state at or below the split is a duplicate of it
    if (q.split > 0)
        subs.erase(std::remove_if(subs.begin(), subs.end(), [&](const ArchSub& x) { return x.pos <= q.split; }), subs.end());
    // the newest arch_subs_ (the prompt end of the last turn first); past the cap the system-prompt state (split 0) stays
    // too (in place of the last one at kMaxSubs, the file format's limit)
    if ((int)subs.size() > arch_subs_) {
        auto sys = q.split == 0 ? std::find_if(subs.begin(), subs.end(), [&](const ArchSub& x) { return x.pos <= q.hint; })
                                : subs.end();
        const bool keep_sys = sys != subs.end() && sys - subs.begin() >= arch_subs_;
        const int at = arch_subs_ < kMaxSubs ? arch_subs_ : kMaxSubs - 1;
        if (keep_sys && sys - subs.begin() > at) subs[at] = std::move(*sys);  // (at its place already: no self-move)
        subs.resize(keep_sys ? at + 1 : arch_subs_);
    }
    return subs;
}

// The archive budget is short, so making room may take an archive these states are in: copy them out, so that its memory
// really goes before the new archive is allocated.
void Engine::stage_subs(std::vector<ArchSub>& subs) {
    const int ng = workers_.size();
    for (auto& x : subs) {
        if (!x.whole) continue;
        auto own = std::make_shared<Bufs>(&hpool_);
        for (int r = 0; r < ng; r++) {
            const size_t sb = workers_[r]->snapshot_bytes();
            own->add(sb);
            memcpy(own->back().get(), x.src[r], sb);
            x.src[r] = own->back().get();
        }
        x.hold = std::move(own);
        x.whole = false;
    }
}

// Save the selected slot's context (KV of [0, pos) and the delta-net state at pos, plus the
// states of up to kMaxSubs checkpoints inside it) before the slot is overwritten.
void Engine::archive_slot(int slot, bool force) {
    Seq& q = seqs_[slot];
    const int n = q.pos;
    if (bg_.slot == slot && bg_.n == n) {  // partly archived in the background: finish it
        bg_finish(true);
        return;
    }
    if (bg_.slot == slot) {  // content changed since: start over
        archive_used_ -= bg_.a.total;
        bg_ = BgArchive{};
    }
    // force (pause_slot): any length, and only an archive ending exactly at pos holds its state
    if ((n < archive_min_ && !force) || archive_budget_ == 0 || (force && n <= q.split)) return;
    for (auto& a : archives_)  // (rereview L4: an archive without memory whose write failed holds nothing)
        if (a.sk == q.sk && (force ? a.n == n && a.split == q.split && a.ram : a.n >= n && arch_present(a)) &&
            std::equal(q.seq.begin(), q.seq.begin() + n, a.toks.begin())) {
            a.used = ++tick_;  // already archived
            a.last_s = std::max(a.last_s, q.last_s);
            return;
        }
    const int ng = workers_.size();
    std::vector<ArchSub> subs = arch_nosubs_ ? std::vector<ArchSub>{} : archive_subs(q, n);  // (park: the end state only)
    KvArchive a;
    a.sk = q.sk;
    a.split = q.split;  // rows [0, split) stay with the shared prefix (named by the tokens)
    for (int r = 0; r < ng; r++) {
        a.sizes.push_back(workers_[r]->archive_bytes(a.split, n) + subs.size() * workers_[r]->snapshot_bytes());
        a.total += a.sizes.back();
    }
    if (archive_used_ + a.total > ram_budget()) stage_subs(subs);
    if (a.total > archive_budget_ || !ram_fits(a.total) || !ram_make_room(a.total, q.prio)) {
        if (pool_log_) printf("archive: no room for %d tokens prio %d (%.2f GB)\n", n, q.prio, a.total / 1e9), fflush(stdout);
        return;
    }
    if (pool_log_)
    {
        std::string at;
        for (auto& x : subs) at += " " + std::to_string(x.pos);
        printf("archive: slot %d %d tokens prio %d, %zu checkpoints (at%s), %.2f GB (used %.2f of %.2f GB)\n", slot, n, q.prio,
               subs.size(), at.c_str(), a.total / 1e9, (archive_used_ + a.total) / 1e9, archive_budget_ / 1e9), fflush(stdout);
    }
    a.prio = q.prio;
    a.last_s = q.last_s;
    a.plen = q.plen;
    a.ram = std::make_shared<Bufs>(&hpool_);
    for (size_t sz : a.sizes) a.ram->add(sz);
    for (auto& x : subs) a.subs.push_back(x.pos);
    for (int r = 0; r < ng; r++)
        for (size_t si = 0; si < subs.size(); si++)
            memcpy(a.ram->at(r).get() + workers_[r]->archive_bytes(a.split, n) + si * workers_[r]->snapshot_bytes(),
                   subs[si].src[r], workers_[r]->snapshot_bytes());
    subs.clear();
    a.toks.assign(q.seq.begin(), q.seq.begin() + n);
    a.n = n;
    FilePlan fp;
    // this archive covers them (found again: ram_make_room may have dropped some of them)
    // (disk_review2 H1) the eager queue full: this archive gets no file now, so the covered ones keep theirs
    drop_covered(q.sk, q.seq.data(), n, ~0ull, !disk_dir_.empty() && (!file_plan(a, fp) || eager_full()));
    a.born = a.used = ++tick_;
    pool_->run([&](int r) {
        void* b = a.ram->at(r).get();
        workers_[r]->archive_xfer(slot, a.split, n, n, &b, kArchiveChunk, true, true);
    });
    archive_used_ += a.total;
    archives_.push_back(std::move(a));
    // (steered conversations stay in host memory: the disk cache has no steering key; one attached to a shared prefix is
    // written flat, gh47)
    if (!disk_dir_.empty()) disk_enqueue(archives_.back());
    disk_flush_covered();
}

// Prepare the archive of an idle slot for incremental copying (pieces copied by archive_more).
bool Engine::bg_prepare(int slot) {
    Seq& q = seqs_[slot];
    const int n = q.pos;
    const int ng = workers_.size();
    BgArchive b;
    b.slot = slot;
    b.n = n;
    // optional (the conversation stays in its slot): evicts only what goes before it, so never a newer conversation. The
    // rows alone must fit before any state is gathered or copied (review M2: a refusal costs nothing)
    const qe_arch::Rank me{q.last_s, tick_ + 1};
    {
        size_t rows = 0;
        for (int r = 0; r < ng; r++) rows += workers_[r]->archive_bytes(q.split, n);
        if (rows > archive_budget_ || !ram_fits(rows, &me)) return false;
    }
    // the checkpoints of what bg_finish will drop, too (as in archive_slot)
    std::vector<ArchSub> subs = archive_subs(q, n);
    b.born = tick_;
    KvArchive& a = b.a;
    a.sk = q.sk;
    a.split = q.split;
    for (int r = 0; r < ng; r++) {
        a.sizes.push_back(workers_[r]->archive_bytes(a.split, n) + subs.size() * workers_[r]->snapshot_bytes());
        a.total += a.sizes.back();
    }
    if (a.total > archive_budget_ || !ram_fits(a.total, &me)) return false;  // (with the states: still nothing copied)
    if (archive_used_ + a.total > ram_budget()) stage_subs(subs);
    if (!ram_make_room(a.total, q.prio)) return false;
    a.ram = std::make_shared<Bufs>(&hpool_);
    for (size_t sz : a.sizes) a.ram->add(sz);
    for (auto& x : subs) a.subs.push_back(x.pos);
    for (int r = 0; r < ng; r++)
        for (size_t si = 0; si < subs.size(); si++)
            memcpy(a.ram->at(r).get() + workers_[r]->archive_bytes(a.split, n) + si * workers_[r]->snapshot_bytes(),
                   subs[si].src[r], workers_[r]->snapshot_bytes());
    a.toks.assign(q.seq.begin(), q.seq.begin() + n);
    a.n = n;
    a.prio = q.prio;
    a.plen = q.plen;
    b.piece.assign(ng, 0);
    archive_used_ += a.total;  // reserved now (ram_make_room made room for it)
    bg_ = std::move(b);
    return true;
}

// Copy the remaining pieces (all of them, or about `budget` bytes per GPU) of the background
// archive; registers it when complete.
void Engine::bg_finish(bool all) {
    if (bg_.slot < 0) return;
    const size_t budget = ~(size_t)0;
    (void)all;
    const int keep = cur_;
    if (cur_ != bg_.slot) use_slot(bg_.slot);
    finish_for(bg_.slot);
    KvArchive& a = bg_.a;
    pool_->run([&](int r) {
        if (bg_.piece[r] < 0) return;
        void* b = a.ram->at(r).get();
        bg_.piece[r] = workers_[r]->archive_xfer(bg_.slot, a.split, a.n, a.n, &b, kArchiveChunk, true, true,
                                                 bg_.piece[r], budget);
    });
    if (keep != cur_) use_slot(keep);
    if (std::all_of(bg_.piece.begin(), bg_.piece.end(), [](int p) { return p < 0; })) {
        // archives this one covers go (as in archive_slot), but not one made since bg_prepare
        FilePlan fp;
        drop_covered(a.sk, a.toks.data(), a.n, bg_.born, !disk_dir_.empty() && (!file_plan(a, fp) || eager_full()));
        a.born = a.used = ++tick_;
        a.last_s = seqs_[bg_.slot].last_s;
        if (pool_log_)
            printf("archive: slot %d %d tokens prio %d in the background, %zu checkpoints, %.2f GB (used %.2f of %.2f GB)\n",
                   bg_.slot, a.n, a.prio, a.subs.size(), a.total / 1e9, archive_used_ / 1e9, archive_budget_ / 1e9), fflush(stdout);
        archives_.push_back(std::move(a));
        if (!disk_dir_.empty()) disk_enqueue(archives_.back());
        disk_flush_covered();
        bg_ = BgArchive{};
    }
}

bool Engine::archive_more(size_t budget) {
    mem_pressure();  // (the server archives while idle without calling mem_guard: the policy is stepped here too)
    // host memory pressure: no new optional copy (one already prepared goes on: its memory is taken); the C API says
    // "not now" (2) so the server asks again after the pressure (qe_archive_more)
    if (qe_memp::holding() && bg_.slot < 0) return true;
    static const size_t min_bytes = 1 << 20;
    if (budget < min_bytes) budget = min_bytes;
    if (bg_.slot < 0) {
        // the longest idle conversation (its eviction would block a request the longest; no prio
        // order, user decision 2026-11-12), skipping what is archived already; when its write is
        // refused (it may evict only what is older than itself), the next one (review M2)
        std::vector<int> cands;
        for (size_t j = 0; j < seqs_.size(); j++) {
            const Seq& q = seqs_[j];
            if (q.active || q.pos < archive_min_ || pf_of(j)) continue;
            bool have = false;
            for (auto& a : archives_)
                if (a.sk == q.sk && a.n >= q.pos && arch_present(a) &&
                    std::equal(q.seq.begin(), q.seq.begin() + q.pos, a.toks.begin())) { have = true; break; }
            if (have) continue;
            cands.push_back((int)j);
        }
        if (qe_pool::longest_accepted(cands, [&](int j) { return seqs_[j].pos; }, [&](int j) { return bg_prepare(j); }) < 0)
            return true;
    }
    const int slot = bg_.slot;
    const int keep = cur_;
    if (cur_ != slot) use_slot(slot);
    finish_for(slot);
    KvArchive& a = bg_.a;
    pool_->run([&](int r) {
        if (bg_.piece[r] < 0) return;
        void* b = a.ram->at(r).get();
        bg_.piece[r] = workers_[r]->archive_xfer(slot, a.split, a.n, a.n, &b, kArchiveChunk, true, true,
                                                 bg_.piece[r], budget);
    });
    if (keep != cur_) use_slot(keep);
    if (std::all_of(bg_.piece.begin(), bg_.piece.end(), [](int p) { return p < 0; })) bg_finish(true);
    return false;
}

// Pin the state of the selected slot at pos (a prefix shared by conversations of one kind: the
// end of the system prompt and tools) as a host copy outside the archive LRU. Within
// QE_PREFIX_GB: the least recently used pinned prefix gives way (no prio order, user decision 2026-11-12).
void Engine::pin_prefix(int slot, int pos, unsigned long long affinity) {
    Seq& q = seqs_[slot];
    if (pos < 256 || prefix_budget_ == 0 || q.split > 0) return;  // attached: its prefix exists
    const PrefillState* p = pf_of(slot);
    const int* ids = p ? p->ids.data() : q.seq.data();
    for (auto& a : archives_)
        if (a.pinned && a.sk == q.sk && a.n == pos && std::equal(ids, ids + pos, a.toks.begin())) {
            a.used = ++tick_;
            a.affinity = affinity;
            return;
        }
    const int ng = workers_.size();
    KvArchive a;
    for (int r = 0; r < ng; r++) {
        a.sizes.push_back(workers_[r]->archive_bytes(0, pos));
        a.total += a.sizes.back();
    }
    if (a.total > prefix_budget_) return;
    while (prefix_used_ + a.total > prefix_budget_) {
        auto v = archives_.end();
        for (auto it = archives_.begin(); it != archives_.end(); ++it)
            if (it->pinned && !it->hold && (v == archives_.end() || it->used < v->used))
                v = it;
        if (v == archives_.end()) return;
        prefix_gone(*v);
        prefix_used_ -= v->total;
        archives_.erase(v);
    }
    a.ram = std::make_shared<Bufs>(&hpool_);
    for (size_t sz : a.sizes) a.ram->add(sz);
    a.toks.assign(ids, ids + pos);
    a.n = pos;
    a.used = ++tick_;
    a.prio = q.prio;
    a.pinned = true;
    a.affinity = affinity;
    a.sk = q.sk;
    pool_->run([&](int r) {
        void* b = a.ram->at(r).get();
        workers_[r]->archive_xfer(slot, 0, pos, pos, &b, kArchiveChunk, true, true);
    });
    prefix_used_ += a.total;
    if (pool_log_)
        printf("archive: pinned prefix %d tokens of slot %d (%.2f GB, pinned %.2f of %.2f GB)\n", pos, slot, a.total / 1e9,
               prefix_used_ / 1e9, prefix_budget_ / 1e9), fflush(stdout);
    archives_.push_back(std::move(a));
    // the shared region: a copy of the rows on the GPU (other slots attach to it instead of
    // copying the prefix into their own regions)
    if (share_prefix_ && find_prefix(ids, pos, q.sk) < 0) {
        std::vector<int> protect = {slot};
        const size_t off = prefix_room(pos, protect);
        if (off == ~(size_t)0) return;
        GpuPrefix p;
        p.toks.assign(ids, ids + pos);
        p.n = pos;
        p.sk = q.sk;
        p.off = off;
        p.used = ++tick_;
        pool_->run([&](int r) { workers_[r]->copy_keys(q.off, rows_of(q), 0, off, pos, 0, 0, pos); });
        if (pool_log_) printf("pool: prefix %d tokens shared at %zu\n", pos, off), fflush(stdout);
        pres_.push_back(std::move(p));
    }
}

// the pinned archive holding the rows [0, split) an archive refers to (nullptr: none, so the
// archive cannot be restored)
const Engine::KvArchive* Engine::prefix_host(const KvArchive& a) const {
    if (!a.split) return &a;
    for (auto& x : archives_)
        if (x.pinned && x.ram && x.sk == a.sk && x.n == a.split && std::equal(x.toks.begin(), x.toks.end(), a.toks.begin())) return &x;
    return nullptr;
}

int Engine::archive_coverage(const int* ids, int n) const {
    int best = 0;
    const long long sk = steer_key();
    for (auto& a : archives_) {
        if (a.sk != sk || (!a.ram && a.path.empty())) continue;
        if (a.split && !prefix_host(a)) continue;
        const int l = lcp_of(a.toks, ids, n);
        if (a.n < n && l >= a.n) best = std::max(best, a.n);
        else
            for (int s : a.subs)
                if (s <= l && s < n) best = std::max(best, s);
    }
    return best;
}

// The position start() would resume this prompt from (see start_begin): the live state of a
// slot it extends, else the longest snapshot whose KV some slot holds, else an archive.
int Engine::probe_cached(const int* ids, int n) const {
    int best = 0;
    const long long sk = steer_key();  // (the selection set before this request's start, when the caller set it)
    for (auto& q : seqs_)
        if (q.sk == sk && q.pos > 0 && q.pos < n && !q.active && lcp_of(q.seq, ids, n) == q.pos) best = std::max(best, q.pos);
    if (best) return best;
    for (auto& s : snaps_) {
        if (s.sk != sk || s.pos >= n || s.pos <= best || lcp_of(s.toks, ids, n) < s.pos) continue;
        bool held = false;
        for (auto& q : seqs_)
            if (q.pos >= s.pos && lcpk(q.seq, q.sk, sk, ids, n) >= s.pos) { held = true; break; }
        if (!held)
            for (auto& a : archives_)
                if (a.n >= s.pos && lcpk(a.toks, a.sk, sk, ids, n) >= s.pos) { held = true; break; }
        if (held) best = s.pos;
    }
    return std::max(best, archive_coverage(ids, n));
}

// Write an archive to the disk cache in the background.
// No new file took them over (not written to disk, or too big): the covered files go now.
void Engine::disk_flush_covered() {
    for (auto& [p, sz] : covered_files_) {
        unlink(p.c_str());
        disk_covered_ -= sz;
    }
    covered_files_.clear();
}

