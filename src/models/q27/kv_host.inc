// 27B engine (Engine: scheduler, slots, archive): host archive pool. Lines 2006-2464 of engine.cpp before the q27 split.
// Holds: HostPool (start, alloc, release, free, pause), archive_wait, disk archive bookkeeping (num_disk_archives, drop_archive, arch_present, arch_file_ready, disk_forget, arch_drop_ram, prefix_gone).
// Piece of engine.cpp, included there at file scope in the old order; not a standalone file.
// ---------------------------------------------------------------- context archive
namespace {
uint64_t fnv64(const int* p, int n) {
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < n; i++) {
        uint32_t v = (uint32_t)p[i];
        for (int b = 0; b < 4; b++) { h ^= (v >> (8 * b)) & 0xff; h *= 1099511628211ull; }
    }
    return h;
}
// 0003: the header holds a payload checksum per GPU section part (open_findings DK-L6); 0002 files (no checksums) still load
constexpr char kArchMagic[8] = {'Q', 'K', 'V', 'A', '0', '0', '0', '3'};
constexpr char kArchMagicV2[8] = {'Q', 'K', 'V', 'A', '0', '0', '0', '2'};
// 64-bit payload checksum (4 independent multiply-rotate lanes over 8-byte words, then the tail): catches a file of the right
// size with wrong contents (a write cut by power loss), not an adversary
// streaming form of arch_hash for read-and-hash in pieces (review L4): update() takes multiples of 32 bytes, the last piece
// of a region goes to final(); the result equals arch_hash over the whole region
struct ArchHash {
    uint64_t h[4] = {0x9E3779B185EBCA87ull + 0xC2B2AE3D27D4EB4Full, 0xC2B2AE3D27D4EB4Full, 0, 0 - 0x9E3779B185EBCA87ull};
    size_t n = 0;
    void update(const char* p, size_t len) {  // len % 32 == 0
        constexpr uint64_t P1 = 0x9E3779B185EBCA87ull, P2 = 0xC2B2AE3D27D4EB4Full;
        auto rot = [](uint64_t x, int r) { return (x << r) | (x >> (64 - r)); };
        for (size_t i = 0; i + 32 <= len; i += 32)
            for (int k = 0; k < 4; k++) {
                uint64_t w;
                memcpy(&w, p + i + 8 * k, 8);
                h[k] = rot(h[k] + w * P2, 31) * P1;
            }
        n += len;
    }
    uint64_t final(const char* p, size_t len) {
        constexpr uint64_t P1 = 0x9E3779B185EBCA87ull, P2 = 0xC2B2AE3D27D4EB4Full;
        auto rot = [](uint64_t x, int r) { return (x << r) | (x >> (64 - r)); };
        const size_t full = len / 32 * 32;
        update(p, full);
        n += len - full;
        uint64_t t = (uint64_t)n;
        for (int k = 0; k < 4; k++) t = rot(t ^ h[k], 27) * P1 + P2;
        for (size_t i = full; i < len; i++) t = rot(t ^ (uint64_t)(uint8_t)p[i] * P1, 11) * P2;
        t ^= t >> 29;
        t *= P2;
        return t ^ (t >> 32);
    }
};
uint64_t arch_hash(const void* data, size_t n) {
    constexpr uint64_t P1 = 0x9E3779B185EBCA87ull, P2 = 0xC2B2AE3D27D4EB4Full;
    auto rot = [](uint64_t x, int r) { return (x << r) | (x >> (64 - r)); };
    uint64_t h[4] = {P1 + P2, P2, 0, 0 - P1};
    const char* p = (const char*)data;
    size_t i = 0;
    for (; i + 32 <= n; i += 32)
        for (int k = 0; k < 4; k++) {
            uint64_t w;
            memcpy(&w, p + i + 8 * k, 8);
            h[k] = rot(h[k] + w * P2, 31) * P1;
        }
    uint64_t t = (uint64_t)n;
    for (int k = 0; k < 4; k++) t = rot(t ^ h[k], 27) * P1 + P2;
    for (; i < n; i++) t = rot(t ^ (uint64_t)(uint8_t)p[i] * P1, 11) * P2;
    t ^= t >> 29;
    t *= P2;
    return t ^ (t >> 32);
}
template <typename T>
void put(std::vector<char>& b, const T& v) {
    const char* p = (const char*)&v;
    b.insert(b.end(), p, p + sizeof(T));
}
// (review L5) checksum of what indexes an archive: its length, checkpoint positions and token ids
uint64_t arch_hdr_hash(int32_t n, const std::vector<int>& subs, const int* toks) {
    std::vector<char> b;
    put(b, n);
    for (int p : subs) put(b, (int32_t)p);
    b.insert(b.end(), (const char*)toks, (const char*)toks + (size_t)n * 4);
    return arch_hash(b.data(), b.size());
}
bool read_all(int fd, void* dst, size_t n, size_t off) {
    char* d = (char*)dst;
    while (n) {
        const ssize_t r = pread(fd, d, std::min(n, (size_t)1 << 30), off);
        if (r <= 0) return false;
        d += r; off += r; n -= r;
    }
    return true;
}
}  // namespace

Engine::HostPool::~HostPool() {
    stop_ = true;
    wake_ = true;  // (the pinner stops waiting for an idle gap)
    if (th_.joinable()) th_.join();
    for (auto& sl : slabs_) {
        cudaHostUnregister(sl.base);
        ::free(sl.base);
    }
}

// Slabs are malloc'ed, pre-faulted on the CPU and then page-locked with cudaHostRegister
// (portable): ~15 GB/s and no stall of the GPUs, whereas cudaHostAlloc (2.3 GB/s) blocks every
// CUDA call of the other threads for the duration (a 4 GB slab: 0.6-2.4 s).
bool Engine::HostPool::pause(bool on) {  // true: no slab in flight (or released)
    pause_ = on;
    if (!on) return true;
    wake_ = true;  // (a pinner waiting for an idle gap gives up its wait)
    // the slab in flight (a 4 GB memset + register: 0.6-2.4 s), at most QE_DECODE_CAL_PAUSE_MS (3000)
    const int n = std::max(0, env_int("QE_DECODE_CAL_PAUSE_MS", 3000)) / 10;
    for (int i = 0; i < n && busy_; i++) usleep(10000);
    if (busy_) fprintf(stderr, "[comm] decode calibration: archive pinning still busy after %d ms (timings may be noisy)\n", n * 10);
    return !busy_;
}
void Engine::archive_wait() {
    struct Lazy { std::atomic<bool>& f; ~Lazy() { f = false; } } lazy{snap_eager_};  // (after it: the store grows as it fills)
    auto settled = [&] { return (!hpool_.started() || hpool_.settled()) && (snap_done_ || qe_memp::holding()); };
    if (settled()) return;
    const double max_s = std::max(0.0, env_double("QE_ARCHIVE_WAIT_S", 30.0));
    const auto t0 = std::chrono::steady_clock::now();
    double s = 0;
    while (!settled() && (s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()) < max_s)
        usleep(10000);
    if (max_s <= 0) return;  // (QE_ARCHIVE_WAIT_S=0: no wait, no line, review L2)
    int ns;
    {
        std::lock_guard<std::mutex> lk(snap_mu_);
        ns = snap_n_.load() + (int)free_bufs_.size();
    }
    printf("archive pool: start-up waited %.1f s for the pinning (%.1f GB pinned, %d of %d snapshot entries%s)\n", s,
           hpool_.pinned_locked() / 1e9, ns, max_snaps_,
           settled() ? "" : ", QE_ARCHIVE_WAIT_S reached: the rest is pinned while the engine is idle"), fflush(stdout);
}
void Engine::HostPool::start(size_t budget, size_t slab) {
    if (!budget || !slab) return;
    th_ = std::thread([this, budget, slab] {
        const auto t0 = std::chrono::steady_clock::now();
        size_t total = 0;
        bool held = false;
        int slow_n = 0;  // slow registrations in a row (the back-off below)
        size_t cur = slab;  // the slab size; 1 GB after a slow registration (one registration holds the jobs back less, review M2)
        struct Busy { std::atomic<bool>& f; ~Busy() { f = false; } } busy{busy_};
        struct Settled { std::atomic<bool>& f; ~Settled() { f = true; } } settled{settled_};  // (every way out)
        while (!stop_ && total < budget) {
            // (decode calibration) announce the slab, then check the pause (seq_cst: pause() sees busy_ or this sees
            // pause_), so no slab starts unseen
            for (;;) {
                busy_ = true;
                if (!pause_ || stop_) break;
                busy_ = false;
                usleep(20000);
            }
            const size_t sz = std::min(cur, budget - total);
            // never below the host's margin (host_mem.h): wait while it lacks two slabs (the archive's own
            // pressure release gives slabs back; re-pinning needs the extra slab, no ping-pong)
            // (host memory pressure, host_pressure.h stage >= 1: no growth either)
            if (qe_memp::holding() || qe_hostmem::headroom(true) < sz + slab) {
                if (!held)
                    printf("archive pool: pinning held at %.1f GB (MemAvailable %.1f GB, margin %.1f GB%s)\n", total / 1e9,
                           qe_hostmem::available() / 1e9, qe_hostmem::margin() / 1e9,
                           qe_memp::holding() ? ", host memory pressure" : ""), fflush(stdout);
                held = true;
                busy_ = false;  // (waiting for room, no pinning: a pause need not wait for it)
                settled_ = true;  // (archive_wait: the start-up does not wait for room)
                for (int i = 0; i < 20 && !stop_; i++) usleep(100000);
                std::lock_guard<std::mutex> l(mu_);
                total = pinned_;  // slabs released meanwhile
                continue;
            }
            if (held) printf("archive pool: pinning resumed at %.1f GB\n", total / 1e9), fflush(stdout);
            held = false;
            void* p = nullptr;
            if (posix_memalign(&p, 1 << 21, sz) != 0 || !p) {
                fprintf(stderr, "archive pool: out of host memory at %.1f GB\n", total / 1e9);
                return;
            }
            // 2 MB pages (THP is madvise-only on this host): 4 KB pages made the registration ~11M pages for
            // 43 GB and slowed every decode step by ~1.5 ms at n = 1; QE_ARCHIVE_THP=0: 4 KB
            static const bool thp = env_int("QE_ARCHIVE_THP", 1);
            if (thp) madvise(p, sz, MADV_HUGEPAGE);
            memset(p, 0, sz);  // fault the pages in without the driver
            if (stop_) { ::free(p); return; }
            // [q27-reg] one registration per slab under the driver gate (drv_gate.h, issue #32; as Flash-Next's pinner):
            // only in an idle gap of the engine (20 ms without a job), never next to a job's launches on the cards (a
            // registration slowed by host memory pressure holds the driver lock a rank's launch needs while the other
            // cards spin in a collective); under sustained decode the pool waits and new archives use pageable memory
            // (slower copies, same result); a job that starts meanwhile waits for the one registration. A decode
            // calibration (pause_) ends the wait; the slab stays faulted in and its turn comes after the pause.
            // (No QeWdSlow: a background registration, minutes long at boot, would keep the device watchdog from catching
            // a real hang; reviews Flash-Next M6 / 27B L5; the gate's own late mark covers a stalled one)
            cudaError_t rr = cudaErrorUnknown;
            double reg_ms = 0;
            bool done = false;
            for (;;) {
                wake_ = false;  // (before the checks: a later pause / pressure / release wakes the wait below)
                if (stop_) break;
                // the host-room check again (the wait may be long: a pressure hold or a deficit that started meanwhile
                // frees the slab instead of registering it, review M1)
                if (qe_memp::holding() || qe_hostmem::headroom(true) < slab) break;
                if (!pause_) {
                    qe_drv::Reg g(&wake_, 20, INT_MAX);
                    // (a pause / pressure / short host seen only now: not this time either, review L1, follow-up L-a; the
                    // cached MemAvailable: no /proc read while the gate is held)
                    if (g.ok() && !pause_ && !wake_ && !qe_memp::holding() && qe_hostmem::headroom() >= slab) {
                        const auto tr = std::chrono::steady_clock::now();
                        rr = cudaHostRegister(p, sz, cudaHostRegisterPortable);
                        reg_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr).count();
                        done = true;
                    }
                }
                if (done) break;
                for (;;) {  // (paused: announce again, as above)
                    busy_ = true;
                    if (!pause_ || stop_) break;
                    busy_ = false;
                    usleep(20000);
                }
            }
            if (!done) {
                ::free(p);
                if (stop_) return;
                // (the held path at the top of the loop logs and waits)
                continue;
            }
            if (rr != cudaSuccess) {
                cudaGetLastError();
                ::free(p);
                fprintf(stderr, "archive pool: pinning stopped at %.1f GB\n", total / 1e9);
                return;
            }
            {
                std::lock_guard<std::mutex> l(mu_);
                slabs_.push_back(Slab{(char*)p, sz, {{0, sz}}});
                pinned_ += sz;
                qe_hostmem::charged() += sz;
                total = pinned_;
            }
            // a slow registration (host memory pressure: issue #32 field data 6-16 s per GB instead of ~0.1 s): the next
            // one would hold the jobs back as long, so pinning pauses 30 s, doubling to 8 min (as Flash-Next's pinner;
            // the limit: 1 s per GB of slab, at least 1 s), only on a host that is short of memory ([q4-pinpause],
            // host_pressure.h slow_pin_is_pressure): on a host with room a slow one is contention, pinning goes on
            const bool slow = reg_ms > std::max(1000.0, sz / 1e6);
            if (slow && !qe_memp::slow_pin_is_pressure()) {
                printf("archive pool: a slab registration took %.1f s (MemAvailable %.1f GB, no host memory pressure): pinning "
                       "goes on\n", reg_ms / 1e3, qe_hostmem::available() / 1e9), fflush(stdout);
                slow_n = 0;
                cur = slab;
            } else if (slow) {
                const int pause_s = 30 << std::min(slow_n++, 4);
                cur = std::min(slab, (size_t)1 << 30);
                printf("archive pool: a slab registration took %.1f s (host memory pressure; MemAvailable %.1f GB): pinning "
                       "paused for %d s at %.1f GB (then %.1f GB slabs), new archive copies use pageable memory meanwhile\n",
                       reg_ms / 1e3, qe_hostmem::available() / 1e9, pause_s, total / 1e9, cur / 1e9), fflush(stdout);
                busy_ = false;  // (no slab in flight: a calibration need not wait for the pause)
                settled_ = true;  // (archive_wait: the start-up does not wait for the back-off)
                for (int i = 0; i < pause_s * 10 && !stop_; i++) usleep(100000);
            } else {
                slow_n = 0;
                cur = slab;  // (a fast registration again: full slabs, so long archives fit again; follow-up L-b)
            }
        }
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("archive pool: %.1f GB pinned in %.1f s\n", total / 1e9, secs);
        {  // 2 MB pages actually backing the slabs (4 KB pages cost ~1.5 ms per decode step, see above)
            size_t huge = 0;
            if (FILE* f = fopen("/proc/self/smaps", "r")) {
                char line[512];
                bool in = false;
                while (fgets(line, sizeof line, f)) {
                    unsigned long lo, hi;
                    if (sscanf(line, "%lx-%lx ", &lo, &hi) == 2 && strchr(line, '-') < strchr(line, ' ')) {
                        in = false;
                        std::lock_guard<std::mutex> l(mu_);
                        for (auto& sl : slabs_)
                            if ((char*)lo < sl.base + sl.size && (char*)hi > sl.base) in = true;
                        continue;
                    }
                    size_t kb;
                    if (in && sscanf(line, "AnonHugePages: %zu kB", &kb) == 1) huge += kb << 10;
                }
                fclose(f);
            }
            printf("archive THP: %.1f GB of %.1f GB on 2 MB pages%s\n", huge / 1e9, total / 1e9,
                   huge < total * 9 / 10 ? " (WARNING: < 90 %, decode steps may be slower)" : "");
        }
        fflush(stdout);
    });
}

char* Engine::HostPool::alloc(size_t bytes, bool& pinned) {
    bytes = (bytes + 4095) / 4096 * 4096;
    {
        std::lock_guard<std::mutex> l(mu_);
        for (auto& sl : slabs_)
            for (auto it = sl.free.begin(); it != sl.free.end(); ++it)
                if (it->second >= bytes) {  // first fit
                    char* p = sl.base + it->first;
                    const size_t off = it->first, len = it->second;
                    sl.free.erase(it);
                    if (len > bytes) sl.free[off + bytes] = len - bytes;
                    used_ += bytes;
                    pinned = true;
                    return p;
                }
    }
    pinned = false;
    qe_hostmem::charged() += bytes;
    return new char[bytes];
}

size_t Engine::HostPool::release(size_t want) {
    wake_ = true;  // (host memory short: a pinner waiting for an idle gap checks the room again, review M1)
    auto whole = [](const Slab& sl) { return sl.free.size() == 1 && sl.free.begin()->first == 0 && sl.free.begin()->second == sl.size; };
    {  // nothing to give back: no gate (a slow pinner registration would hold the pressure response for nothing, review L3)
        std::lock_guard<std::mutex> l(mu_);
        if (!want || std::none_of(slabs_.begin(), slabs_.end(), whole)) return 0;
    }
    qe_drv::Reg g;  // [q27-reg] the unregisters under the driver gate (before mu_: the gate, then the pool lock, everywhere)
    std::lock_guard<std::mutex> l(mu_);
    size_t got = 0;
    for (size_t i = slabs_.size(); i-- > 0 && got < want;) {
        Slab& sl = slabs_[i];
        if (!whole(sl)) continue;
        cudaHostUnregister(sl.base);
        cudaGetLastError();
        ::free(sl.base);
        got += sl.size;
        pinned_ -= sl.size;
        qe_hostmem::charged() -= sl.size;
        slabs_.erase(slabs_.begin() + i);
    }
    return got;
}

void Engine::HostPool::free(char* p, size_t bytes, bool pinned) {
    if (!p) return;
    if (!pinned) {
        delete[] p;
        qe_hostmem::charged() -= (bytes + 4095) / 4096 * 4096;
        return;
    }
    bytes = (bytes + 4095) / 4096 * 4096;
    std::lock_guard<std::mutex> l(mu_);
    for (auto& sl : slabs_) {
        if (p < sl.base || p >= sl.base + sl.size) continue;
        size_t off = p - sl.base, len = bytes;
        auto nx = sl.free.lower_bound(off);
        if (nx != sl.free.end() && nx->first == off + len) {  // merge with the next free range
            len += nx->second;
            sl.free.erase(nx);
        }
        if (!sl.free.empty()) {
            auto pv = sl.free.lower_bound(off);
            if (pv != sl.free.begin()) {
                --pv;
                if (pv->first + pv->second == off) {  // merge with the previous one
                    off = pv->first;
                    len += pv->second;
                    sl.free.erase(pv);
                }
            }
        }
        sl.free[off] = len;
        used_ -= bytes;
        return;
    }
    CHECK(false, "archive pool: foreign pointer");
}

int Engine::num_disk_archives() const {
    int c = 0;
    for (auto& a : archives_) c += !a.path.empty();
    return c;
}

// Remove an archive entirely (memory and file).
void Engine::drop_archive(std::list<KvArchive>::iterator it) {
    if (it->pinned) {
        prefix_gone(*it);
        prefix_used_ -= it->total;
    } else if (it->ram) archive_used_ -= it->total;
    disk_forget(*it);
    archives_.erase(it);
}

// A copy of the archive exists: in memory, or a file written or being written (a failed write is not one)
bool Engine::arch_present(const KvArchive& a) {
    if (a.ram) return true;
    if (a.path.empty() || !a.disk) return false;
    std::lock_guard<std::mutex> l(a.disk->mu);
    return !(a.disk->done && !a.disk->ok);
}
// Its file is written (readable now without waiting for the writer)
bool Engine::arch_file_ready(const KvArchive& a) {
    if (a.path.empty() || !a.disk) return false;
    std::lock_guard<std::mutex> l(a.disk->mu);
    return a.disk->done && a.disk->ok;
}

// Delete the archive's file (or cancel its pending write); the memory copy stays.
void Engine::disk_forget(KvArchive& a) {
    if (a.path.empty()) return;
    bool queued = false;
    {   // (disk_review2 M1) a write not started yet leaves the queue (its memory copy goes now); the files it superseded go
        // with the archive that covers this one (covered_files_), not with the next write of another conversation
        std::lock_guard<std::mutex> lq(disk_mu_);
        queued = qe_disk::take_queued(disk_q_, [&](const DiskJob& j) { return j.st == a.disk; }, covered_files_);
    }
    {
        std::lock_guard<std::mutex> l(a.disk->mu);
        if (queued) {  // never written: a failed write for whoever waits on it
            a.disk->cancel = true;
            a.disk->done = true;
            a.disk->ok = false;
        } else if (a.disk->done) {
            unlink(a.path.c_str());
        } else {
            a.disk->cancel = true;
        }
    }
    if (queued) {
        a.disk->cv.notify_all();
        disk_cv_.notify_all();  // (disk_wait_idle)
    }
    disk_used_ -= a.file_bytes();
    a.path.clear();
    a.disk.reset();
    a.fsizes.clear();  // (the memory copy stays: its own layout)
    a.fsubs.clear();
    a.ftotal = 0;
}

// [gh47] The memory copy goes, the file stays the copy. A split archive's file is flat (file_plan): the entry takes the
// file's layout, so a restore reads all its rows from the file and no longer needs the pinned prefix.
void Engine::arch_drop_ram(KvArchive& a) {
    a.ram.reset();
    archive_used_ -= a.total;
    if (a.fsizes.empty()) return;
    a.split = 0;
    a.sizes = std::move(a.fsizes);
    a.subs = std::move(a.fsubs);
    a.total = a.ftotal;
    a.fsizes.clear();
    a.fsubs.clear();
    a.ftotal = 0;
}

// [gh47] A pinned prefix goes (its LRU in QE_PREFIX_GB, a drop): the split archives attached to it cannot be restored
// from memory any more (prefix_host), but a file of theirs holds all rows: they keep only the file.
void Engine::prefix_gone(const KvArchive& p) {
    for (auto& a : archives_) {
        if (&a == &p || a.split != p.n || a.sk != p.sk || !a.ram || a.hold || a.fsizes.empty() || a.path.empty() || !a.disk ||
            !std::equal(p.toks.begin(), p.toks.end(), a.toks.begin()))
            continue;
        {   // (review gh47-L1) a failed write is no copy: the entry keeps its memory (arch_present is true with ram set)
            std::lock_guard<std::mutex> l(a.disk->mu);
            if (a.disk->done && !a.disk->ok) continue;
        }
        arch_drop_ram(a);
    }
}

