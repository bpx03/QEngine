// Flash-Next / Qwen4 C API: disk cache tier. Lines 2434-2986 of flash_capi.cpp before the R5 split.
// Holds: FE: the --disk-cache tier (dk_*); best() (longest cached prefix source) and add_ck, kept by order.
// Piece of capi.cpp, included inside struct FE after capi_kv.inc.
    // ---- the disk cache (--disk-cache, kv_disk.h): a tier under the host archive. Null: off,
    // and none of the code below runs. Only this thread (the scheduler's) touches the index; the writer gets immutable blobs and
    // returns results; a read runs on its own thread into blobs nobody else sees until dk_commit. A disk failure costs the cache,
    // never a request: a failed read means a normal prefill, a failed write a conversation that stays in memory only.
    struct DkEnt {
        std::string path;
        kvd::Meta m;
        bool own = false;      // false: a valid file of another configuration or a longer context: not loaded, counts in the LRU
        uint64_t bytes = 0;
        double last_s = 0;     // wall clock, the file's modification time: LRU across restarts
        double fail_ms = -1e18;  // a read failed: not tried again for a while
    };
    struct DkLoad {
        std::string path;
        kvd::Meta m;
        int L = 0;
        long long steer = -1;  // the key of the request it was read for: its steering, in this run's numbering (the same id)
        bool whole = false;
        std::vector<std::pair<size_t, std::shared_ptr<HBlob>>> items;  // the blob's index in m, its memory
        int fd = -1;
        std::thread th;
        std::atomic<bool> done{false};
        bool ok = false, damaged = false;
        double t0 = 0;
    };
    std::unique_ptr<kvd::Writer> dk;
    std::unique_ptr<DkLoad> dk_load;
    std::string dk_dir, dk_fp;
    std::list<DkEnt> dk_idx;
    uint64_t dk_budget = 0, dk_reserve = 0, dk_used = 0, dk_inflight = 0;  // dk_used: files + what queued writes will take
    int dk_min = 2048, dk_lock = -1;
    bool dk_eager = false;  // [disk-eager] FLASH_DISK_EAGER=1 (server --disk-eager): a file after every reply, once archived
    std::atomic<double> dk_end_s{0};      // > 0: the server ends (qe_disk_flush ran), the next save may wait so long for the writer
    std::vector<std::string> dk_keep;     // the files of that save: dk_room leaves them alone
    int dk_bad = 0;                       // writes that failed one after the other
    bool dk_keeps(const std::string& path) const { return std::find(dk_keep.begin(), dk_keep.end(), path) != dk_keep.end(); }
    double dk_min_ms = 60000, dk_load_ms = 30000, dk_retry_at = 0, dk_backoff = 60000, dk_room_log = -1e18;
    std::atomic<int> dk_n{0};
    std::atomic<long long> dk_b{0};
    static double wall_s() { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); }
    void dk_count() {
        int n = 0;
        long long b = 0;
        for (auto& x : dk_idx)
            if (x.own) { n++; b += (long long)x.bytes; }
        dk_n = n;
        dk_b = b;
    }
    void dk_drop(const std::string& path) {
        for (auto it = dk_idx.begin(); it != dk_idx.end(); ++it)
            if (it->path == path) {
                dk_used -= std::min(dk_used, it->bytes);
                dk_idx.erase(it);
                break;
            }
        unlink(path.c_str());
    }
    // room for `need` more bytes in the budget and on the disk (the LRU file goes first, also another configuration's), false
    // without deleting anything when even that would not make room
    bool dk_room(uint64_t need) {
        if (need > dk_budget) return false;
        auto disk_short = [&](uint64_t extra) {
            struct statvfs v;
            if (statvfs(dk_dir.c_str(), &v) != 0) return false;
            return (uint64_t)v.f_bavail * v.f_frsize + extra < need + dk_inflight + dk_reserve;
        };
        uint64_t files = 0;
        for (auto& x : dk_idx)
            if (!dk_keeps(x.path)) files += x.bytes;
        if (disk_short(files) || dk_used + need > dk_budget + files) return false;
        while (dk_used + need > dk_budget || disk_short(0)) {
            auto lru = dk_idx.end();
            for (auto it = dk_idx.begin(); it != dk_idx.end(); ++it)
                if (!dk_keeps(it->path) && (lru == dk_idx.end() || it->last_s < lru->last_s)) lru = it;
            if (lru == dk_idx.end()) return false;
            fprintf(stderr, "[qflash] disk cache: removed %s (%.2f GB, least recently used)\n", lru->path.c_str(), lru->bytes / 1e9);
            const std::string p = lru->path;
            dk_drop(p);
        }
        dk_count();
        return true;
    }
    // what a file of this conversation would hold, as a value: a new blob or length means a new file
    static uint64_t dk_sig(const Conv& c) {
        std::vector<uint64_t> v{(uint64_t)c.toks.size(), (uint64_t)c.kv_n, (uint64_t)(uintptr_t)c.end.get()};
        for (auto& g : c.segs) v.push_back((uint64_t)(uintptr_t)g.get());
        for (auto& x : c.ck) v.push_back((uint64_t)(uintptr_t)x.get());
        return kvd::hash_bytes(v.data(), v.size() * 8) | 1;
    }
    // [park-lossless] a state's kind on disk, with the position its drafter rows reach above bit 4 (0: none; kinds are < 16)
    static int dk_kind(const State& s) { return s.kind | s.dctx << 4; }
    std::string dk_file(const kvd::Meta& m) const {
        char name[64];
        // (the fingerprint in the name: the same text under another configuration is another file, never replaced by this one)
        snprintf(name, sizeof name, "/%016llx_%d.qfk", (unsigned long long)(kvd::hash_bytes(m.toks.data(), m.toks.size() * 4) ^ kvd::hash_bytes(dk_fp.data(), dk_fp.size()) ^
                                                                (m.steer.empty() ? 0 : kvd::hash_bytes(m.steer.data(), m.steer.size()))), (int)m.toks.size());
        return dk_dir + name;
    }
    // Queue a file of a conversation whose copy in host memory is whole: nothing is copied, the writer holds the blobs. Not a
    // short one. force: the idle save / shutdown; else (it left VRAM) at most one
    // file per conversation per FLASH_DISK_MIN_S, and not behind a slow disk: it stays in memory and the next save has it.
    // eager ([disk-eager], the idle archiver just made the copy whole after a reply): no FLASH_DISK_MIN_S, the same queue
    // bound (a skipped one is written by the next reply's or the idle save), and the conversation's write in flight finishes
    // (a newer one waits behind it and replaces only a queued one)
    void dk_enqueue(Conv& c, bool force, bool eager = false) {
        if (!dk || c.dk_no || (int)c.toks.size() < dk_min) return;
        const double t = now_ms();
        if (t < dk_retry_at) return;
        const uint64_t sig = dk_sig(c);
        if (sig == c.dk_sig || (!force && ((!eager && t - c.dk_ms < dk_min_ms) || dk->queued() >= 8))) return;
        kvd::Job j;
        j.key = c.id;
        j.m.fp = dk_fp;
        j.m.steer = dk_steer_id(c.steer);
        j.m.toks = c.toks;
        j.m.ng = ng;
        const int n = c.toks.size(), kv = std::min(c.kv_n, n);
        j.m.kv_n = kv;
        auto add = [&](const std::shared_ptr<HBlob>& b, int kind, int x, int y, int pend, int st_kind) {
            kvd::BlobMeta bm;
            bm.kind = kind; bm.a = x; bm.b = y; bm.pend = pend; bm.st_kind = st_kind;
            std::vector<const char*> ps;
            for (int r = 0; r < ng; r++) {
                bm.size.push_back(b->n[r]);
                ps.push_back(b->p[r]);
            }
            j.m.blobs.push_back(std::move(bm));
            j.ptr.push_back(std::move(ps));
            j.hold.push_back(b);
        };
        for (auto& g : c.segs)
            if (g->t0 < kv) add(g, kvd::KV_SEG, g->t0, g->t1, 0, 0);
        int states = 0;
        if (c.end && c.end->pos == n && kv >= n) {
            add(c.end, kvd::END_STATE, c.end->pos, c.end->prev_m, c.end->pend, dk_kind(*c.end));
            states++;
        }
        for (auto& x : c.ck)
            if (x != c.end && x->pos > 0 && x->pos <= kv) {
                add(x, kvd::CK_STATE, x->pos, x->prev_m, x->pend, dk_kind(*x));
                states++;
            }
        if (!states) return;
        const uint64_t need = kvd::data_bytes(j.m) + (uint64_t)n * 4 + j.m.blobs.size() * (uint64_t)(20 + 16 * ng) + dk_fp.size() + 64;
        if (!dk_room(need)) {
            if (t - dk_room_log > 60000) {
                dk_room_log = t;
                fprintf(stderr, "[qflash] disk cache: no room for conversation %d (%d tokens, %.2f GB; budget %.0f GB, %.2f GB used): it stays in memory only\n",
                        c.id, n, need / 1e9, dk_budget / (double)(1ull << 30), dk_used / 1e9);
            }
            return;
        }
        j.path = dk_file(j.m);
        j.old_path = c.dk_path;
        // (disk review L1) eager: a write of this conversation still running finishes; this one replaces its file too, so
        // that file goes when this one is collected even if the conversation is gone by then (its own old_path is c.dk_path)
        if (eager) {
            std::string rp = dk->running_path(c.id);
            if (!rp.empty()) j.old_path = rp;
        }
        c.dk_sig = sig;
        c.dk_ms = t;
        dk_used += need;
        dk_inflight += need;
        dk->push(std::move(j), need, !eager);
    }
    // finished writes into the index, a finished read into the archive
    void dk_reap() {
        if (!dk) return;
        if (dk_load && dk_load->done.load()) dk_commit();
        for (kvd::Done& d : dk->take_done()) {
            dk_used -= std::min(dk_used, d.reserved);
            dk_inflight -= std::min(dk_inflight, d.reserved);
            Conv* c = nullptr;
            for (auto& x : convs)
                if (x.id == d.key) c = &x;
            if (d.ok) {
                dk_drop_entry(d.path);
                DkEnt en;
                en.path = d.path;
                en.bytes = d.m.data_off + d.m.total;
                en.last_s = wall_s();
                en.own = true;
                en.m = std::move(d.m);
                dk_used += en.bytes;
                dk_idx.push_back(std::move(en));
                // the file it replaces, also when another write came between
                if (!d.old_path.empty() && d.old_path != d.path) dk_drop(d.old_path);
                if (c) {
                    if (!c->dk_path.empty() && c->dk_path != d.path) dk_drop(c->dk_path);
                    c->dk_path = d.path;
                }
                dk_backoff = 60000;
                dk_retry_at = 0;
                dk_bad = 0;
                fprintf(stderr, "[qflash] disk cache: saved %zu tokens, %.2f GB in %.1f s (%s)\n", dk_idx.back().m.toks.size(),
                        dk_idx.back().bytes / 1e9, d.ms / 1000.0, d.path.c_str());
            } else if (!d.cancelled) {
                if (c) c->dk_sig = 0;
                dk_bad++;
                dk_retry_at = now_ms() + dk_backoff;
                fprintf(stderr, "[qflash] disk cache: write failed (%s): %s; no new writes for %.0f s, the conversation stays in memory only\n",
                        strerror(d.err), d.path.c_str(), dk_backoff / 1000.0);
                dk_backoff = std::min(dk_backoff * 2, 600000.0);
            }
        }
        dk_count();
    }
    // (the index entry only: the file on disk was just replaced)
    void dk_drop_entry(const std::string& path) {
        for (auto it = dk_idx.begin(); it != dk_idx.end(); ++it)
            if (it->path == path) {
                dk_used -= std::min(dk_used, it->bytes);
                dk_idx.erase(it);
                return;
            }
    }
    // the engine's steering key as a file holds it (its index is valid only in this run); -1: empty
    std::string dk_steer_id(long long key) const {
        if (key < 0) return "";
        int vec, mode, lo, hi;
        float scale;
        steer_unkey(key, vec, mode, lo, hi, scale);
        return kvd::steer_id(steer[vec].name, steer_hash[vec], mode, lo, hi, scale);
    }
    // the longest start a file offers for this prompt: its end (the whole conversation continues), else the last state in the match.
    // Only files computed with this request's steering, as best() does for conversations
    struct DkPlan { DkEnt* e = nullptr; int L = 0; bool whole = false; };
    DkPlan dk_plan(const int* ids, int n) {
        DkPlan b;
        const double t = now_ms();
        const std::string want = dk_steer_id(steer_key());
        for (auto& x : dk_idx) {
            if (!x.own || t - x.fail_ms < 600000 || x.m.steer != want) continue;
            const std::vector<int>& k = x.m.toks;
            int M = 0;
            const int lim = std::min<int>(k.size(), n);
            while (M < lim && k[M] == ids[M]) M++;
            int L = 0;
            bool whole = false;
            for (auto& bl : x.m.blobs) {
                if (bl.kind == kvd::END_STATE && M == (int)k.size() && M < n && bl.a == M && x.m.kv_n >= M) { L = M; whole = true; }
                else if (bl.kind == kvd::CK_STATE && !whole && bl.a <= M && bl.a < n && bl.a <= x.m.kv_n) L = std::max(L, bl.a);
            }
            if (L > b.L || (L == b.L && L > 0 && b.e && x.last_s > b.e->last_s)) b = DkPlan{&x, L, whole};
        }
        return b;
    }
    // Read a file (all of it when the conversation continues, else the rows below L and the state at L) in the background.
    // Its blobs take archive room now, in the one eviction order; what they push out may be on disk too. false: not possible
    bool dk_begin(const DkPlan& pl) {
        auto l = std::make_unique<DkLoad>();
        l->path = pl.e->path;
        l->m = pl.e->m;
        l->L = pl.L;
        l->whole = pl.whole;
        l->steer = steer_key();
        const kvd::Meta& m = l->m;
        std::vector<size_t> use;
        uint64_t tot = 0;
        for (size_t i = 0; i < m.blobs.size(); i++) {
            const kvd::BlobMeta& b = m.blobs[i];
            const bool want = pl.whole || (b.kind == kvd::KV_SEG ? b.a < pl.L : b.kind == kvd::CK_STATE && b.a == pl.L);
            if (!want) continue;
            use.push_back(i);
            for (uint64_t x : b.size) tot += (x + 4095) / 4096 * 4096;
        }
        auto refuse = [&](const char* why) {
            pl.e->fail_ms = now_ms();
            fprintf(stderr, "[qflash] disk cache: %s not read back (%s, %.2f GB); the prompt prefills\n", l->path.c_str(), why, tot / 1e9);
            return false;
        };
        if (tot > eff_budget()) return refuse("larger than the archive allows");
        if ((l->fd = open(l->path.c_str(), O_RDONLY | O_CLOEXEC)) < 0) return refuse(strerror(errno));
        for (size_t i : use) {
            const kvd::BlobMeta& b = m.blobs[i];
            std::vector<size_t> sz(b.size.begin(), b.size.end());
            std::shared_ptr<HBlob> h;
            if (b.kind == kvd::KV_SEG) {
                auto g = new_blob<Seg>(sz, nullptr);
                if (g) { g->t0 = b.a; g->t1 = b.b; }
                h = g;
            } else {
                auto x = new_blob<State>(sz, nullptr);
                if (x) { x->pos = b.a; x->prev_m = b.b; x->pend = b.pend; x->kind = b.st_kind & 15; x->dctx = b.st_kind >> 4; x->tail = Worker::dfl_tail(x->dctx); }
                h = x;
            }
            if (!h) {
                close(l->fd);
                return refuse("no room in the archive");
            }
            l->items.emplace_back(i, std::move(h));
        }
        l->t0 = now_ms();
        DkLoad* p = l.get();
        try {
            p->th = std::thread([p] {
                bool ok = true, damaged = false;
                for (auto& it : p->items) {
                    for (size_t r = 0; ok && r < it.second->p.size(); r++) {
                        const uint64_t off = kvd::blob_off(p->m, it.first, (int)r), sz = p->m.blobs[it.first].size[r];
                        if (!kvd::read_all(p->fd, it.second->p[r], sz, off)) ok = false;
                        else if (kvd::hash_bytes(it.second->p[r], sz) != p->m.blobs[it.first].hash[r]) { ok = false; damaged = true; }
                    }
                }
#ifdef POSIX_FADV_DONTNEED
                posix_fadvise(p->fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
                close(p->fd);
                p->ok = ok;
                p->damaged = damaged;
                p->done = true;
            });
        } catch (const std::exception& ex) {
            close(l->fd);
            return refuse(ex.what());
        }
        dk_load = std::move(l);
        return true;
    }
    // the read is done: a conversation of the archive (slot -1), found by best() like any other, or the file refused
    void dk_commit() {
        std::unique_ptr<DkLoad> l = std::move(dk_load);
        l->th.join();
        const double ms = now_ms() - l->t0;
        DkEnt* en = nullptr;
        for (auto& x : dk_idx)
            if (x.path == l->path) en = &x;
        if (!l->ok) {
            fprintf(stderr, "[qflash] disk cache: %s refused (%s): the prompt prefills\n", l->path.c_str(),
                    l->damaged ? "checksum mismatch, file removed" : "read error");
            if (l->damaged) dk_drop(l->path);
            else if (en) en->fail_ms = now_ms();
            dk_count();
            return;
        }
        Conv d;
        d.id = next_id++;
        d.steer = l->steer;
        d.used = ++tick;
        const std::vector<int>& k = l->m.toks;
        d.toks.assign(k.begin(), l->whole ? k.end() : k.begin() + l->L);
        d.kv_n = l->whole ? l->m.kv_n : std::min(l->m.kv_n, l->L);
        size_t bytes = 0;
        for (auto& it : l->items) {
            const kvd::BlobMeta& b = l->m.blobs[it.first];
            bytes += it.second->bytes;
            if (b.kind == kvd::KV_SEG) d.segs.push_back(std::static_pointer_cast<Seg>(it.second));
            else if (b.kind == kvd::END_STATE) d.end = std::static_pointer_cast<State>(it.second);
            else d.ck.push_back(std::static_pointer_cast<State>(it.second));
        }
        d.dk_no = !l->whole;
        if (l->whole) {
            d.dk_path = l->path;
            d.dk_sig = dk_sig(d);
        }
        const int id = d.id;
        convs.push_back(std::move(d));
        utimensat(AT_FDCWD, l->path.c_str(), nullptr, 0);  // recently used
        if (en) en->last_s = wall_s();
        fprintf(stderr, "[qflash] disk cache: conversation %d read back, %d of %zu tokens, %.2f GB in %.2f s (%s)\n", id, l->whole ? (int)k.size() : l->L,
                k.size(), bytes / 1e9, ms / 1000.0, l->path.c_str());
    }
    // Before a start picks its source: a file that beats what memory offers by at least ckpt_min tokens comes into the archive
    // first. 0: go on (best() sees whatever is there now). 1: being read while other sequences run: the server tries again, they
    // keep generating. With nothing else running this waits here. Never longer than FLASH_DISK_LOAD_S, then the prompt prefills
    // and the read still ends in the archive.
    int dk_prepare(const int* ids, int n) {
        dk_reap();
        const DkPlan pl = dk_plan(ids, n);
        if (!pl.e || pl.L < best(ids, n, false).L + ckpt_min) return 0;
        if (dk_load) {
            if (dk_load->path != pl.e->path || dk_load->L != pl.L) return 0;  // one read at a time: this prompt does not wait for another's
        } else if (!dk_begin(pl)) {
            return 0;
        }
        bool busy = !pfs.empty();
        for (auto& q : sl) busy |= q.active;
        if (busy && now_ms() - dk_load->t0 < dk_load_ms) return 1;
        while (!dk_load->done.load() && now_ms() - dk_load->t0 < dk_load_ms) usleep(1000);
        if (dk_load->done.load()) dk_commit();
        else fprintf(stderr, "[qflash] disk cache: %s still being read after %.0f s: the prompt prefills\n", dk_load->path.c_str(), dk_load_ms / 1000.0);
        return 0;
    }
    // the idle save and shutdown (nothing generates): every conversation with a whole copy. Idle ones that still lack a copy get
    // one now, evicting in the one order: what they push out has its file already (or a write in the queue)
    void dk_persist() {
        if (dk_end_s > 0) return dk_persist_end();
        dk_reap();
        for (auto& c : convs)
            if (c.slot < 0 || (sl[c.slot].synced && !sl[c.slot].active && !sl[c.slot].fault)) dk_enqueue(c, true);
        for (int s = 0; s < (int)sl.size(); s++) {
            Slot& q = sl[s];
            if (!q.conv || q.synced || q.active || q.fault) continue;
            drain();
            if (sync(s) && q.synced) dk_enqueue(*q.conv, true);
        }
    }
    // The server ends and has waited for the writer once: every conversation that has no file of what it is now. The writer holds the archive's memory until a
    // file is written, so a full archive is no reason to give one up before the queue is empty. Which ones: by their last use, as many as --disk-cache-gb takes
    void dk_persist_end() {
        const double end = now_ms() + dk_end_s * 1000.0;
        constexpr int kDead = 3;  // so many failed writes in a row: the disk is full or dead, the rest is given up
        const auto left = [&] { return std::max(0.0, (end - now_ms()) / 1000.0); };
        struct Chat { int id; size_t n; unsigned long long used; uint64_t bytes; std::string path; const char* why; };
        std::vector<Chat> v;
        dk_reap();
        for (auto& c : convs) {
            const Slot* q = c.slot >= 0 ? &sl[c.slot] : nullptr;
            kvd::Meta m;
            m.toks = q ? q->hist : c.toks;
            if (c.dk_no || (q && q->fault) || (int)m.toks.size() < dk_min) continue;
            m.steer = dk_steer_id(c.steer);
            size_t need = 0, card = 0;
            if (q && !q->synced) write_need(c.slot, need, card);
            v.push_back({c.id, m.toks.size(), c.used, need + copy_have(c) + m.toks.size() * 4 + 65536, dk_file(m), nullptr});
        }
        std::sort(v.begin(), v.end(), [](const Chat& a, const Chat& b) { return a.used > b.used; });
        uint64_t sum = 0;
        for (auto& x : v)
            if (sum + x.bytes <= dk_budget) sum += x.bytes, dk_keep.push_back(x.path);
            else x.why = "conversations used later take all of --disk-cache-gb";
        const auto on_disk = [&](const Chat& x) { return std::any_of(dk_idx.begin(), dk_idx.end(), [&](const DkEnt& f) { return f.own && f.path == x.path; }); };
        dk_bad = 0;
        for (const bool copy : {true, false})  // first those with a whole copy: making one for the others may push it out
            for (auto& x : v) {
                dk_reap();
                Conv* c = nullptr;
                for (auto& y : convs)
                    if (y.id == x.id) c = &y;
                if (!c || x.why || on_disk(x)) continue;
                const int s = c->slot;
                if (s >= 0 && sl[s].active) { x.why = "a reply is still running"; continue; }
                if (copy != (s < 0 || sl[s].synced)) continue;
                while (!copy && !sl[s].synced && !x.why && dk_bad < kDead) {
                    const bool idle = !dk->queued();  // (before the try: a write that ends during it is worth another)
                    drain();
                    if (sync(s) && sl[s].synced) break;
                    if (idle) x.why = "the host archive (FLASH_KV_ARCHIVE_GB) has no room for it";
                    else if (!dk->wait_one(left())) x.why = "the disk took too long (QE_DISK_FLUSH_S)";
                    dk_reap();
                }
                if (!x.why && dk_bad >= kDead) x.why = "the disk refuses writes";
                if (x.why) continue;
                dk_retry_at = 0;  // (the last chance: a write that failed costs its own conversation only)
                c->dk_sig = 0;
                dk_enqueue(*c, true);
                x.why = "";  // (queued, or refused: the files tell)
            }
        dk->wait(left());
        dk_reap();
        size_t ok = 0;
        for (auto& x : v) {
            if (on_disk(x)) { ok++; continue; }
            fprintf(stderr, "[qflash] disk cache: conversation %d (%zu tokens) is NOT saved: %s\n", x.id, x.n, x.why && *x.why ? x.why : "its file was not written");
        }
        fprintf(stderr, "[qflash] disk cache: persisted %zu of %zu conversations\n", ok, v.size());
        dk_keep.clear();
    }
    // Everything that shapes a file's bytes: format, build (kernels and layouts change between builds), weights (path, every
    // safetensors file's size and date), card count and layout (TP / pipeline stages, bytes of a period and of a state per card),
    // KV in RAM or VRAM, YaRN, the n-gram table and the router. Files with anything else are refused.
    std::string dk_fingerprint(const std::string& model) {
        std::ostringstream fp;
        char rp[PATH_MAX];
        fp << "qfk3|build " << qe_internal_build_id() << "|" << (realpath(model.c_str(), rp) ? rp : model.c_str());
        std::vector<std::string> files;
        if (DIR* d = opendir(model.c_str())) {
            while (dirent* de = readdir(d)) {
                const std::string n = de->d_name;
                if (n.size() > 12 && n.compare(n.size() - 12, 12, ".safetensors") == 0) files.push_back(n);
            }
            closedir(d);
        }
        std::sort(files.begin(), files.end());
        for (auto& n : files) {
            struct stat st;
            if (stat((model + "/" + n).c_str(), &st) == 0) fp << "|" << n << ":" << st.st_size << ":" << st.st_mtime;
        }
        fp << "|g" << ng << "|layout " << layout << "|ctx-period " << period << "|kv " << (W[0]->kv_stream() ? "ram" : "vram");
        // the 4-bit format's version (rotation sign hash, groups of 32, half-offset levels, clip set, nibble order): FP8 and
        // 4-bit files never match (the FP8 string is unchanged)
        if (kv4_mode()) fp << "|kvfmt kv4.1 h2654435761 g32 l16h c1-.9-.8-.7 nlo";
        char y[48];
        snprintf(y, sizeof y, "|yarn %.17g", yarn_factor());
        fp << y;
        for (const char* v : {"FLASH_NGRAM", "FLASH_ROUTE", "FLASH_ROUTER8", "FLASH_MTP_FT"})
            if (const char* x = env_str(v)) fp << "|" << v << "=" << x;
        if (W[0]->dfl_on()) {  // [park-lossless] the states hold this drafter's rows: the file it was loaded from
            struct stat st;
            if (stat(W[0]->dfl_file_.c_str(), &st) == 0) fp << "|dfl " << st.st_size << ":" << st.st_mtime;
            else fp << "|dfl ? " << (long long)(wall_s() * 1e3);  // (unknown: matches no other run)
        }
        for (int r = 0; r < ng; r++) {
            std::vector<Worker::Piece> a, b, c;
            W[r]->kv_pieces_at(0, 0, period, a);
            W[r]->state_sizes_of(0, false, b, 0);  // (sizes only: slot 0's block stays lent, review L1)
            W[r]->state_sizes_of(0, true, c, 0, Worker::PEND_MAX);
            fp << "|" << bytes_of(a) << "," << bytes_of(b) << "," << bytes_of(c);
        }
        return fp.str();
    }
    // a file passed its header: are its pieces exactly what this engine would copy? (xfer stops the process on a mismatch)
    bool dk_fits(const kvd::Meta& m) {
        if (m.ng != ng) return false;
        for (auto& b : m.blobs) {
            // [park-lossless] a state holds S as fp16 or fp32 (its size tells), the same on every card
            auto fits = [&](int wide) {
                for (int r = 0; r < ng; r++) {
                    std::vector<Worker::Piece> ps;
                    if (b.kind == kvd::KV_SEG) W[r]->kv_pieces_at(0, b.a, b.b, ps);
                    else W[r]->state_sizes_of(0, b.pend != 0, ps, wide, b.b);  // (b.b: its pending rows)
                    if (bytes_of(ps) + (r || b.kind == kvd::KV_SEG ? 0 : Worker::dfl_tail(b.st_kind >> 4)) != b.size[r]) return false;
                }
                return true;
            };
            if (b.kind != kvd::KV_SEG && (b.st_kind < 0 || b.st_kind >> 4 > b.a || b.b < 0 || b.b > Worker::PEND_MAX)) return false;
            if (!fits(0) && !fits(1)) return false;
        }
        return true;
    }
    // At the end of the start (after the calibration, which drives the engine through the C API). Never stops the start
    void dk_init(const std::string& model) {
        const char* dir = env_str("FLASH_DISK_CACHE");
        if (!dir || !*dir) return;
        auto off = [&](const std::string& why) {
            fprintf(stderr, "[qflash] WARNING: disk cache off for this run: %s. Conversations do not survive a restart; everything else works as usual\n", why.c_str());
        };
        if (!budget) return off("it needs the host archive (FLASH_KV_ARCHIVE_GB or the host-RAM plan gave it 0)");
        dk_dir = dir;
        for (size_t i = 1; i <= dk_dir.size(); i++)  // (mkdir -p; an error shows at the lock file)
            if (i == dk_dir.size() || dk_dir[i] == '/') mkdir(dk_dir.substr(0, i).c_str(), 0755);
        dk_lock = open((dk_dir + "/.qfk.lock").c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
        if (dk_lock < 0) return off(dk_dir + " is not writable: " + strerror(errno));
        if (flock(dk_lock, LOCK_EX | LOCK_NB) != 0) return off(dk_dir + " is in use by another server");
        dk_budget = (uint64_t)(std::max(0.0, env_double("FLASH_DISK_CACHE_GB", 200.0)) * (1ull << 30));
        dk_reserve = (uint64_t)(std::max(0.0, env_double("FLASH_DISK_RESERVE_GB", 1.0)) * (1ull << 30));
        dk_min = env_int("FLASH_DISK_MIN_TOKENS", dk_min);
        dk_min_ms = env_double("FLASH_DISK_MIN_S", dk_min_ms / 1000.0) * 1000.0;
        dk_eager = env_int("FLASH_DISK_EAGER", 0) != 0;
        if (dk_eager) fprintf(stderr, "[qflash] disk cache: eager (--disk-eager): every conversation is written after each reply once archived\n");
        dk_load_ms = env_double("FLASH_DISK_LOAD_S", dk_load_ms / 1000.0) * 1000.0;
        dk_fp = dk_fingerprint(model);
        int other = 0, bad = 0, unfit = 0;
        if (DIR* d = opendir(dk_dir.c_str())) {
            while (dirent* de = readdir(d)) {
                const std::string nm = de->d_name, path = dk_dir + "/" + nm;
                auto ends = [&](const char* x) { const size_t k = strlen(x); return nm.size() > k && nm.compare(nm.size() - k, k, x) == 0; };
                if (ends(".qfk.part")) { unlink(path.c_str()); continue; }
                if (!ends(".qfk")) continue;
                DkEnt en;
                en.path = path;
                const char* why = "";
                const kvd::Read v = kvd::read_header(path, dk_fp, en.m, &why);
                if (v == kvd::RD_NOT_OURS) continue;
                if (v == kvd::RD_BAD) {
                    fprintf(stderr, "[qflash] disk cache: refused and removed %s: %s\n", path.c_str(), why);
                    unlink(path.c_str());
                    bad++;
                    continue;
                }
                struct stat st;
                if (stat(path.c_str(), &st) != 0) continue;
                en.bytes = (uint64_t)st.st_size;
                en.last_s = (double)st.st_mtime;
                en.own = v == kvd::RD_OK && (int)en.m.toks.size() <= ctx && dk_fits(en.m);
                if (v == kvd::RD_OTHER) other++;
                else if (!en.own) unfit++;
                if (!en.own) en.m = kvd::Meta{};
                dk_used += en.bytes;
                dk_idx.push_back(std::move(en));
            }
            closedir(d);
        }
        dk_room(0);
        dk_count();
#ifndef _WIN32  // [win] no SIGXFSZ (the UCRT's signal() aborts on an unknown signal number)
        std::signal(SIGXFSZ, SIG_IGN);  // (a file size limit is a failed write, not the end of the server)
#endif
        try {
            dk = std::make_unique<kvd::Writer>();
        } catch (const std::exception& ex) {
            return off(ex.what());
        }
        fprintf(stderr, "[qflash] disk cache %s: %d conversations, %.2f GB (budget %.0f GB); refused: %d of another build, model or layout (kept, removed when room is needed), "
                        "%d that do not fit this configuration, %d damaged (removed)\n",
                dk_dir.c_str(), dk_n.load(), dk_b.load() / 1e9, dk_budget / (double)(1ull << 30), other, unfit, bad);
    }
    // best cached start for ids[0, n): conversation, positions reused, state to load (null: the live end of a slot)
    // best cached start for ids[0, n): conversation, positions reused, state to load (null: the live end of a slot);
    // maxm: the longest common prefix with any known sequence (a divergence point worth a checkpoint)
    struct Src { Conv* c = nullptr; int L = 0; std::shared_ptr<State> st; bool live = false; int maxm = 0; Pin* pin = nullptr; };
    Src best(const int* ids, int n, bool any_slot) {
        const long long sk = steer_key();
        Src b;
        int brank = -1, maxm = 0;
        auto better = [&](int L, int rank) { return L > b.L || (L == b.L && L > 0 && rank > brank); };
        for (auto& c : convs) {
            if (c.steer != sk) continue;  // steered KV never serves an unsteered request, nor the reverse
            if (c.slot >= 0 && sl[c.slot].paused) continue;  // no rows on the device; its archive belongs to the slot
            if (c.slot >= 0 && sl[c.slot].fault) continue;  // failed by the NaN guard (dropped on its release)
            const bool res = c.slot >= 0;
            // a generating slot: its checkpoints (rows below them do not change), not its live end
            const bool busy = res && sl[c.slot].active && !any_slot;
            const std::vector<int>& t = res ? sl[c.slot].hist : c.toks;
            int M = 0;
            const int lim = std::min<int>(t.size(), n);
            while (M < lim && t[M] == ids[M]) M++;
            maxm = std::max(maxm, M);
            if (res && !busy && !sl[c.slot].dirty && M == (int)t.size() && M < n && better(M, 3)) {
                b = Src{&c, M, nullptr, true};
                brank = 3;
            }
            if (!res && kve::end_usable(c, M) && M < n && better(M, 1)) {
                b = Src{&c, M, c.end, false};
                brank = 1;
            }
            for (auto& s : c.ck)
                if (kve::ck_usable(c, *s, M, res) && s->pos < n && better(s->pos, res ? 2 : 0)) {
                    b = Src{&c, s->pos, s, false};
                    brank = res ? 2 : 0;
                }
        }
        // a pinned prefix (host copy, like an archived checkpoint): only when no conversation offers as much
        for (auto& x : pins) {
            const int P = x.toks.size();
            if (x.steer != sk || P >= n || P < b.L || (P == b.L && b.c)) continue;
            if (!std::equal(x.toks.begin(), x.toks.end(), ids)) continue;
            maxm = std::max(maxm, P);
            b = Src{nullptr, P, x.st, false};
            b.pin = &x;
            brank = -1;
        }
        b.maxm = maxm;
        return b;
    }
    void add_ck(Conv* c, std::shared_ptr<State> s) {
        if (s && c) kve::add_ck(*c, s, ckpt_keep, ckpt_tail);
    }
