// 27B engine (Engine: scheduler, slots, archive): disk tier. Lines 3177-3604 of engine.cpp before the q27 split.
// Holds: file_plan, eager_full, disk_enqueue, disk_writer, disk_wait_idle, archive_load, disk_init, persist.
// Piece of engine.cpp, included there at file scope in the old order; not a standalone file.
// [gh47] The file of an archive: an unsplit one as it is in memory; one attached to a shared prefix (split > 0) flat, as
// the unsplit archive of the same conversation would be (rows [0, split) from the pinned prefix's host copy, so the file
// alone restores it after a restart), with the state at the split (the system-prompt end, the pinned copy's state) as one
// more checkpoint within kMaxSubs, so a new conversation of that kind resumes from any of these files too. Same format.
bool Engine::file_plan(const KvArchive& a, FilePlan& p) const {
    if (a.sk >= 0) return false;  // (steered: the disk cache has no steering key)
    if (a.split > 0 && a.n <= a.split) return false;  // (review gh47-L2: no own rows; archive_flat needs split < n)
    p = FilePlan{};
    p.keep = (int)a.subs.size();
    p.subs = a.subs;
    if (a.split > 0) {
        if (!(p.pre = prefix_host(a)) || !p.pre->ram) return false;  // (its rows are gone: no restore either)
        if (std::find(a.subs.begin(), a.subs.end(), a.split) == a.subs.end()) {  // (archive_subs drops those <= split)
            p.keep = std::min(p.keep, kMaxSubs - 1);  // (the oldest own one gives way: the file format's limit)
            p.subs.resize(p.keep);
            p.subs.push_back(a.split);
        }
    }
    for (size_t r = 0; r < workers_.size(); r++) {
        p.sizes.push_back(a.split > 0 ? workers_[r]->archive_bytes(0, a.n) + p.subs.size() * workers_[r]->snapshot_bytes()
                                      : a.sizes[r]);
        p.total += p.sizes.back();
    }
    return p.total <= disk_budget_;
}

bool Engine::eager_full() {
    if (!disk_eager_ || persisting_) return false;
    size_t live = 0;
    std::lock_guard<std::mutex> l(disk_mu_);
    for (auto& q : disk_q_) {
        std::lock_guard<std::mutex> l2(q.st->mu);
        live += !q.st->cancel;
    }
    return qe_disk::full(live, eager_cap_);
}

void Engine::disk_enqueue(KvArchive& a) {
    FilePlan fp;
    if (!file_plan(a, fp)) return;
    if (eager_full()) {  // [disk-eager review M3] the queue cap (persist() writes the skipped ones)
        a.disk_skip = true;
        if (pool_log_) printf("disk cache: eager queue full (%zu), %d tokens not written until the persist\n", eager_cap_, a.n), fflush(stdout);
        return;
    }
    a.disk_skip = false;
    disk_make_room(fp.total);  // (files only: never the pinned prefix fp.pre)
    char name[64];
    snprintf(name, sizeof name, "/%016llx_%d.qkv", (unsigned long long)fnv64(a.toks.data(), a.n), a.n);
    a.path = disk_dir_ + name;
    a.disk = std::make_shared<DiskState>();
    disk_used_ += fp.total;
    DiskJob j;
    j.ram = a.ram;
    j.sizes = fp.sizes;
    j.path = a.path;
    if (fp.pre) {  // the file's sections as pieces of the two copies (the writer holds both: the prefix may go meanwhile)
        j.pre = fp.pre->ram;
        for (size_t r = 0; r < workers_.size(); r++) {
            std::vector<Worker::FlatPiece> v;
            workers_[r]->archive_flat(a.split, a.n, v);
            const size_t sb = workers_[r]->snapshot_bytes(), own = workers_[r]->archive_bytes(a.split, a.n);
            for (int si = 0; si < fp.keep; si++) v.push_back({false, own + si * sb, sb});
            if ((int)fp.subs.size() > fp.keep) v.push_back({true, 0, sb});  // the pinned copy's state (at split)
            j.flat.push_back(std::move(v));
        }
        a.fsizes = fp.sizes;
        a.fsubs = fp.subs;
        a.ftotal = fp.total;
    }
    j.st = a.disk;
    j.covered = std::move(covered_files_);
    covered_files_.clear();
    std::vector<char>& h = j.header;
    h.insert(h.end(), kArchMagic, kArchMagic + 8);
    put(h, (uint32_t)fingerprint_.size());
    h.insert(h.end(), fingerprint_.begin(), fingerprint_.end());
    put(h, (int32_t)a.n);
    put(h, (uint32_t)fp.subs.size());
    for (int p : fp.subs) put(h, (int32_t)p);
    put(h, (uint32_t)fp.sizes.size());
    for (size_t sz : fp.sizes) put(h, (uint64_t)sz);
    // checksums (filled by the writer): per GPU section, the KV rows, then each delta-net state (a state is read alone)
    const uint32_t nh = (uint32_t)(fp.sizes.size() * (1 + fp.subs.size()));
    put(h, nh);
    j.hash_off = h.size();
    h.resize(h.size() + (size_t)nh * 8, 0);
    j.ns = (int)fp.subs.size();
    for (auto& w : workers_) j.snb.push_back(w->snapshot_bytes());
    put(h, arch_hdr_hash(a.n, fp.subs, a.toks.data()));  // (review L5) the token ids / positions are checked at the index too
    const char* t = (const char*)a.toks.data();
    h.insert(h.end(), t, t + (size_t)a.n * 4);
    a.data_off = h.size();
    {
        std::lock_guard<std::mutex> l(disk_mu_);
        disk_q_.push_back(std::move(j));
    }
    disk_cv_.notify_all();
}

void Engine::disk_writer() {
    std::vector<std::pair<std::string, size_t>> covered;  // superseded files (bytes): deleted once a newer archive's file exists
    std::vector<char> stage;  // [gh47] staging of flat sections (allocated at the first one)
    while (true) {
        DiskJob j;
        {
            std::unique_lock<std::mutex> l(disk_mu_);
            disk_cv_.wait(l, [&] { return disk_stop_ || !disk_q_.empty(); });
            if (disk_q_.empty()) return;  // stopping with nothing left to write
            j = std::move(disk_q_.front());
            disk_q_.pop_front();
            disk_busy_++;
            disk_cur_path_ = j.path;
        }
        // (open_findings DK-CANCEL) a cancel (disk_forget: the archive was superseded or dropped) is seen between pieces
        // of kDiskPiece bytes, so a superseded file stops early and frees its memory and the queue
        auto cancelled = [&] { std::lock_guard<std::mutex> l(j.st->mu); return j.st->cancel; };
        constexpr size_t kDiskPiece = (size_t)64 << 20;
        covered.insert(covered.end(), j.covered.begin(), j.covered.end());
        auto drop_carried = [&] {  // the superseded files go (never the path just written: the same tokens and length)
            for (auto& [p, sz] : covered) {
                if (p != j.path) unlink(p.c_str());
                disk_covered_ -= sz;
            }
            covered.clear();
        };
        bool ok = false;
        const std::string tmp = j.path + ".tmp";
        std::vector<uint64_t> hs;
        bool stop = cancelled();
        for (size_t r = 0; r < j.sizes.size() && !stop && !j.pre; r++) {  // (open_findings DK-L6) payload checksums
            const char* p = j.ram->at(r).get();
            const size_t sb = j.snb[r], kv = j.sizes[r] - (size_t)j.ns * sb;
            if ((stop = cancelled())) break;
            hs.push_back(arch_hash(p, kv));
            for (int si = 0; si < j.ns; si++) hs.push_back(arch_hash(p + kv + si * sb, sb));
        }
        if (!stop && hs.size() * 8 + j.hash_off <= j.header.size())
            memcpy(j.header.data() + j.hash_off, hs.data(), hs.size() * 8);
        else
            stop = true;
        // [gh47] a split archive's file: each GPU section assembled from the two copies (archive_flat pieces) through a
        // staging buffer of kDiskPiece bytes (a multiple of 32, the checksum's block), each region (the KV rows, then each
        // state) hashed as it goes out; hs: the checksums in the header's order
        auto write_flat = [&](FILE* f) {
            if (stage.size() != kDiskPiece) stage.resize(kDiskPiece);
            hs.clear();
            for (size_t r = 0; r < j.sizes.size(); r++) {
                const size_t sb = j.snb[r];
                size_t fill = 0, done = 0, end = j.sizes[r] - (size_t)j.ns * sb;
                ArchHash hz;
                for (const Worker::FlatPiece& pc : j.flat[r]) {
                    const char* src = (pc.pre ? j.pre : j.ram)->at(r).get() + pc.off;
                    for (size_t o = 0; o < pc.len;) {
                        const size_t c = std::min(pc.len - o, stage.size() - fill);
                        memcpy(stage.data() + fill, src + o, c);
                        fill += c, o += c, done += c;
                        if (done == end) {  // a region ends: its checksum, the next region from a fresh hash
                            hs.push_back(hz.final(stage.data(), fill));
                            hz = ArchHash{};
                            end += sb;
                        } else if (fill == stage.size()) {
                            hz.update(stage.data(), fill);
                        } else {
                            continue;
                        }
                        if (cancelled() || fwrite(stage.data(), 1, fill, f) != fill) return false;
                        fill = 0;
                    }
                }
                if (done != j.sizes[r] || fill) return false;
            }
            return hs.size() == j.sizes.size() * (1 + (size_t)j.ns);
        };
        // one write: .tmp, synced, renamed under the state lock (a cancel after the rename leaves the archive's path to
        // disk_forget); last: the archive's state is final here
        auto attempt = [&](bool last) {
            bool w = false;
            if (FILE* f = stop ? nullptr : fopen(tmp.c_str(), "wb")) {
                w = fwrite(j.header.data(), 1, j.header.size(), f) == j.header.size();
                if (j.pre) {  // [gh47] flat: hashed as written, the checksums into the header after
                    w = w && write_flat(f) && hs.size() * 8 + j.hash_off <= j.header.size() &&
                        fseek(f, (long)j.hash_off, SEEK_SET) == 0 && fwrite(hs.data(), 8, hs.size(), f) == hs.size();
                } else {
                for (size_t r = 0; w && r < j.sizes.size(); r++)
                    for (size_t o = 0; w && o < j.sizes[r]; o += kDiskPiece) {
                        const size_t len = std::min(kDiskPiece, j.sizes[r] - o);
                        w = !cancelled() && fwrite(j.ram->at(r).get() + o, 1, len, f) == len;
                    }
                }
                // (DK-L6) on the drive before the rename: a power loss leaves the old file or a .tmp, never a short new file
                w = w && fflush(f) == 0 && fdatasync(fileno(f)) == 0;
                w = (fclose(f) == 0) && w;
            }
            std::lock_guard<std::mutex> l(j.st->mu);
            if (w && !j.st->cancel) w = rename(tmp.c_str(), j.path.c_str()) == 0;
            else w = false;
            if (w) {  // (review L9) the rename on the drive before drop_carried unlinks the superseded file
                const int dfd = open(disk_dir_.c_str(), O_RDONLY | O_DIRECTORY);
                if (dfd >= 0) {
                    fsync(dfd);
                    close(dfd);
                }
            }
            if (!w) unlink(tmp.c_str());
            if (w || last || j.st->cancel) {
                j.st->ok = w;
                if (w) j.st->hash = hs;
                j.st->done = true;
                if (!w && !j.st->cancel) fprintf(stderr, "disk cache: write failed: %s\n", j.path.c_str());
            }
            return w;
        };
        ok = attempt(covered.empty());
        // (fix_14_15_disk_rereview M1 / L1) a failed write (full drive, I/O error) drops the superseded files it carries, as
        // before the #14 change, which frees their space, and retries once
        if (!ok && !j.st->done) {
            drop_carried();
            ok = attempt(true);
        }
        j.ram.reset();
        j.pre.reset();
        if (ok) drop_carried();  // (a cancelled write passes them on; files left at exit are found at the next start)
        j.st->cv.notify_all();
        {
            std::lock_guard<std::mutex> l(disk_mu_);
            disk_busy_--;
            disk_cur_path_.clear();
        }
        disk_cv_.notify_all();
    }
}

void Engine::disk_wait_idle() {
    std::unique_lock<std::mutex> l(disk_mu_);
    disk_cv_.wait(l, [&] { return disk_q_.empty() && disk_busy_ == 0; });
}

// Bring a disk-only archive back into host memory. false: unreadable (the entry is dropped by
// the caller).
bool Engine::archive_load(KvArchive& a) {
    if (a.ram) return true;
    if (a.path.empty()) return false;
    {
        std::unique_lock<std::mutex> l(a.disk->mu);
        a.disk->cv.wait(l, [&] { return a.disk->done; });
        if (!a.disk->ok) return false;
    }
    const int fd = open(a.path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    auto bufs = std::make_shared<Bufs>(&hpool_);
    std::vector<size_t> off(a.sizes.size());
    for (size_t r = 0, o = a.data_off; r < a.sizes.size(); o += a.sizes[r], r++) {
        bufs->add(a.sizes[r]);
        off[r] = o;
    }
    std::atomic<bool> ok{true};
    const std::vector<uint64_t>& hs = a.disk->hash;  // (written before done; empty: a 0002 file)
    const size_t ns = a.subs.size();
    pool_->run([&](int r) {  // one reader per GPU section (parallel requests to the drive); each piece hashed as it arrives
        char* p = bufs->at(r).get();
        const bool chk = hs.size() == a.sizes.size() * (1 + ns);  // (empty: a 0002 file)
        const size_t sb = workers_[r]->snapshot_bytes(), kv = a.sizes[r] - ns * sb;
        constexpr size_t kPiece = (size_t)64 << 20;  // (a multiple of 32: the hash's block)
        for (size_t q = 0; q <= ns && ok; q++) {  // region q: the KV rows, then each delta-net state
            const size_t b0 = q == 0 ? 0 : kv + (q - 1) * sb, len = q == 0 ? kv : sb;
            ArchHash hz;
            for (size_t o = 0; o < len || len == 0; o += kPiece) {
                const size_t l = std::min(kPiece, len - o);
                if (l && !read_all(fd, p + b0 + o, l, off[r] + b0 + o)) { ok = false; break; }
                if (o + l >= len) {
                    if (chk && hz.final(p + b0 + o, l) != hs[r * (1 + ns) + q]) ok = false;
                    break;
                }
                if (chk) hz.update(p + b0 + o, l);
            }
        }
    });
    close(fd);
    if (!ok) {
        fprintf(stderr, "disk cache: unreadable or checksum mismatch, dropped: %s\n", a.path.c_str());
        return false;
    }
    utimensat(AT_FDCWD, a.path.c_str(), nullptr, 0);  // recently used (LRU across restarts)
    ram_make_room(a.total, a.prio);
    a.ram = bufs;
    archive_used_ += a.total;
    return true;
}

// Disk cache setup: identity of the model / split (archives of another configuration are
// ignored), index of the existing files (LRU order by modification time), writer thread.
void Engine::disk_init() {
    const char* d = env_str("QE_DISK_CACHE");
    if (!d || !*d) return;
    disk_dir_ = d;
    disk_budget_ = (size_t)((env_double("QE_DISK_CACHE_GB", 200.0)) *
                            (1ull << 30));
    mkdir(disk_dir_.c_str(), 0755);
    std::ostringstream fp;
    char rp[PATH_MAX];
    // v3: archives written before the KV-pool compaction fix (23781c9) may hold overwritten rows
    fp << "v3|" << (realpath(model_dir_.c_str(), rp) ? rp : model_dir_.c_str());
    if (env_str("QE_MTP_FILE")) fp << "|mtp:" << env_str("QE_MTP_FILE");
    if (env_str("QE_KV_SCALES")) fp << "|kvs:" << env_str("QE_KV_SCALES");  // FP8 KV scales from a side file
    for (const char* f : {"/model.safetensors", "/model_mtp.safetensors"}) {
        struct stat stt;
        if (stat((model_dir_ + f).c_str(), &stt) == 0) fp << "|" << stt.st_size << ":" << stt.st_mtime;
    }
    fp << "|g" << workers_.size() << "|" << (env_str("QE_SPLIT") ? env_str("QE_SPLIT") : "");
    if (kvs_.on()) fp << "|kvsplit" << kvs_.period << "," << kvs_.a01 << "," << kvs_.a12;
    // the 4-bit format's version: bump it on any change of the rotation signs, the levels / clip set or the nibble order
    // (the archive sizes below only tell the row bytes; review L3)
    if (workers_[0]->kv4()) fp << "|kv4v1";
    {   // RoPE scaling: keys rotated with YaRN (and the states computed under it) never meet native RoPE or another factor
        // (native: no token, so the archives written before keep matching)
        float t[33];
        rope_table_host(cfg_.yarn, cfg_.rope_theta, cfg_.rot_dim, cfg_.native_ctx, t);
        if (cfg_.yarn > 0) {
            char b[96];
            snprintf(b, sizeof b, "|yarn%.17g,%d,%.9g", cfg_.yarn, cfg_.native_ctx, (double)t[32]);
            fp << b;
        }
    }
    for (auto& w : workers_) fp << "|" << w->archive_bytes(0, 1) << "," << w->archive_bytes(0, 2) << "," << w->snapshot_bytes();
    fingerprint_ = fp.str();
    disk_eager_ = env_int("QE_DISK_EAGER", 0) != 0;
    eager_cap_ = (size_t)std::max(1, env_int("QE_DISK_EAGER_Q", 8));
    if (disk_eager_) printf("disk cache: eager (--disk-eager): every conversation is written once archived after a reply\n");

    struct Found { KvArchive a; time_t mt; };
    std::vector<Found> found;
    if (DIR* dir = opendir(disk_dir_.c_str())) {
        while (dirent* e = readdir(dir)) {
            const std::string nm = e->d_name, path = disk_dir_ + "/" + nm;
            if (nm.size() > 4 && nm.compare(nm.size() - 4, 4, ".tmp") == 0) { unlink(path.c_str()); continue; }
            if (nm.size() < 5 || nm.compare(nm.size() - 4, 4, ".qkv") != 0) continue;
            FILE* f = fopen(path.c_str(), "rb");
            if (!f) continue;
            KvArchive a;
            bool ok = false;
            do {
                char mg[8];
                uint32_t fl, ns, ngs;
                int32_t n;
                if (fread(mg, 1, 8, f) != 8) break;
                const bool v3 = memcmp(mg, kArchMagic, 8) == 0;
                if (!v3 && memcmp(mg, kArchMagicV2, 8) != 0) break;
                if (fread(&fl, 4, 1, f) != 1 || fl > 65536) break;
                std::string fps(fl, '\0');
                if (fread(&fps[0], 1, fl, f) != fl || fps != fingerprint_) break;
                if (fread(&n, 4, 1, f) != 1 || n <= 0) break;
                if (fread(&ns, 4, 1, f) != 1 || ns > kMaxSubs) break;
                a.subs.resize(ns);
                if (ns && fread(a.subs.data(), 4, ns, f) != ns) break;
                if (fread(&ngs, 4, 1, f) != 1 || ngs != workers_.size()) break;
                bool sz_ok = true;
                for (uint32_t r = 0; r < ngs; r++) {
                    uint64_t sz;
                    if (fread(&sz, 8, 1, f) != 1) { sz_ok = false; break; }
                    sz_ok &= sz == workers_[r]->archive_bytes(0, n) + ns * workers_[r]->snapshot_bytes();
                    a.sizes.push_back(sz);
                    a.total += sz;
                }
                if (!sz_ok) break;
                std::vector<uint64_t> hs;
                uint64_t hh = 0;
                if (v3) {
                    uint32_t nh;
                    if (fread(&nh, 4, 1, f) != 1 || nh != ngs * (1 + ns)) break;
                    hs.resize(nh);
                    if (fread(hs.data(), 8, nh, f) != nh) break;
                    if (fread(&hh, 8, 1, f) != 1) break;
                }
                a.toks.resize(n);
                if (fread(a.toks.data(), 4, n, f) != (size_t)n) break;
                if (v3 && arch_hdr_hash(n, a.subs, a.toks.data()) != hh) {  // (review L5) a flipped token id: not this prompt
                    fprintf(stderr, "disk cache: header checksum mismatch, skipped: %s\n", path.c_str());
                    break;
                }
                a.n = n;
                a.data_off = ftell(f);
                struct stat stt;
                if (stat(path.c_str(), &stt) != 0 || (size_t)stt.st_size != a.data_off + a.total) break;
                a.path = path;
                a.disk = std::make_shared<DiskState>();
                a.disk->done = a.disk->ok = true;
                a.disk->hash = std::move(hs);
                found.push_back({std::move(a), stt.st_mtime});
                ok = true;
            } while (false);
            fclose(f);
            (void)ok;
        }
        closedir(dir);
    }
    std::sort(found.begin(), found.end(), [](const Found& x, const Found& y) { return x.mt < y.mt; });
    for (auto& fa : found) {
        fa.a.used = ++tick_;
        disk_used_ += fa.a.total;
        archives_.push_back(std::move(fa.a));
    }
    disk_make_room(0);
    printf("disk cache %s: %zu archives, %.1f GB (budget %.0f GB)\n", disk_dir_.c_str(),
           archives_.size(), disk_used_ / 1e9, disk_budget_ / 1e9);
    disk_thread_ = std::thread([this] { disk_writer(); });
}

// Archive every live slot (e.g. before the server exits) and wait until the files are written.
void Engine::persist() {
    finish();
    persisting_ = true;  // [disk-eager] no eager queue cap while persisting
    const int keep = cur_;
    for (int sl = 0; sl < (int)seqs_.size(); sl++)
        if (seqs_[sl].pos >= archive_min_ && !pf_of(sl)) {  // (not a prompt in flight, e.g. a resume prefilled in pieces)
            use_slot(sl);
            archive_slot(sl);
        }
    use_slot(keep);
    if (!disk_dir_.empty()) {
        for (auto& a : archives_)  // [disk-eager] what the eager queue cap skipped
            if (a.disk_skip && a.ram && a.path.empty()) disk_enqueue(a);
        persisting_ = false;
        disk_wait_idle();
    }
    persisting_ = false;
}

