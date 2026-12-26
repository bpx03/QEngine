// Flash-Next / Qwen4 engine: setup: host pinning, row GEMVs, green contexts, the plan, load scratch, allocation, Worker(). Lines 85-1424 of flash.cu before the R5 split.
// Holds: g_lookup_off, host_register_wait, pin_host* / unpin_host, gemv_w16_rows / gemv_w8_rows, Worker::pf8 / qsa_proj / rows8, KCHK, green contexts (green_ctx_for, cp_green_ctx), mkstream, cp_part, k_nf_rows / k_nf_site, make_plan / make_stage_plans, load Scratch / HostScratch, dalloc*, vmm_map, k_csum / checksum, YaRN table, probe_host_link, Worker::Worker, test_hog, free_bytes.
// A piece of engine.cu, included there inside namespace flash (first); not a standalone file.
// a kernel's dynamic shared-memory limit on this card, only ever raised: the card's workers share it (common/smem_limit.h).
// For sizes that depend on the worker (its context); constant sizes set the attribute directly
template <class F>
static cudaError_t smem_raise(int dev, F* k, int bytes) {
    static auto* lim = new SmemLimits;
    return lim->raise(dev, reinterpret_cast<const void*>(k), bytes,
                      [&] { return cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes); });
}
std::atomic<bool> g_lookup_off{false};
static thread_local bool g_load_oom_throw = false;  // [q4-hogfix] (set_load_oom_throw)
// [q4-two-small-r2fix] (review L1) two small cards: the other rank ran out (g_small_abort): this load stops here, between whole
// steps of its load, with a QeDevOom like any of its own allocations (the same release path); only where the load throws
static void small_abort_point() {
    if (g_load_oom_throw && g_small_abort().load(std::memory_order_relaxed)) throw QeLoadAbort();
}

// cudaHostRegister of the startup tables (embeddings, n-gram table, host experts): out of memory is retried for up
// to FLASH_PIN_WAIT_S (60) seconds, logged, before it is fatal: a restart right after a crash finds the previous
// process's memory still held while its core is written (10-28 00:25: "pin_host: cudaHostRegister: out of memory")
// Startup RLIMIT_MEMLOCK pre-check before large pinned allocations (cudaHostRegister): warns clearly when memlock
// is capped below the requested pin size (e.g. Docker launched without --ulimit memlock=-1). Tracks the largest
// warned requirement so an exact total-config pre-check still prints even if embed_tokens warned earlier.
void check_memlock_limit(size_t need, const char* what) {
    static std::atomic<size_t> max_warned{0};
    struct rlimit rl{};
    if (getrlimit(RLIMIT_MEMLOCK, &rl) != 0) return;
    if (rl.rlim_cur != RLIM_INFINITY && (size_t)rl.rlim_cur < need) {
        size_t prev = max_warned.load(std::memory_order_relaxed);
        while (need > prev && !max_warned.compare_exchange_weak(prev, need, std::memory_order_relaxed)) {}
        if (need > prev)
            fprintf(stderr, "[flash] WARNING: RLIMIT_MEMLOCK is %.2f GB (< %.2f GB needed by %s); pinning may fail — "
                            "raise with `ulimit -l unlimited` or `docker run --ulimit memlock=-1`\n",
                    (double)rl.rlim_cur / 1e9, (double)need / 1e9, what);
    }
}

static std::vector<int> qfn_numa_node_ids() {
    std::vector<int> v;
    if (DIR* d = opendir("/sys/devices/system/node")) {
        while (dirent* e = readdir(d))
            if (!strncmp(e->d_name, "node", 4) && e->d_name[4] >= '0' && e->d_name[4] <= '9') v.push_back(atoi(e->d_name + 4));
        closedir(d);
    }
    std::sort(v.begin(), v.end());
    return v;
}

static const std::vector<int>& qfn_numa_forced() {
    static const std::vector<int> v = [] {
        std::vector<int> r;
        const char* e = env_str("QE_NUMA");
        for (const char* p = e; p && *p;) {
            char* end = nullptr;
            const long x = strtol(p, &end, 10);
            const char* q = end;
            while (*q == ' ') q++;
            if (end == p || x < 0 || x > 127 || (*q && *q != ',')) {
                q = strchr(p, ',');
                if (!q) break;
            } else {
                r.push_back((int)x);
            }
            p = *q ? q + 1 : q;
        }
        return r;
    }();
    return v;
}

void qfn_numa_place(void* p, size_t n, const std::vector<int>& want) {
    static const std::vector<int> all = qfn_numa_node_ids();
    if (want.empty() || all.size() < 2 || !p || !n) return;
    if (!env_int("FLASH_NUMA_INTERLEAVE", 1)) {
        static std::atomic<bool> off_told{false};
        if (!off_told.exchange(true))
            fprintf(stderr, "[flash] NUMA placement disabled (FLASH_NUMA_INTERLEAVE=0)\n");
        return;
    }
    const std::vector<int> nodes = numa_pick(want, qfn_numa_forced(), all);
    unsigned long mask[2] = {0, 0};
    for (int x : nodes)
        if (x >= 0 && x < 128) mask[x / 64] |= 1ul << (x % 64);
    if (!mask[0] && !mask[1]) return;
    constexpr int kPreferred = 1, kInterleave = 3;  // MPOL_PREFERRED, MPOL_INTERLEAVE
    const int mode = nodes.size() == 1 ? kPreferred : kInterleave;
    const long pg = sysconf(_SC_PAGESIZE);
    const uintptr_t a = (uintptr_t)p & ~(uintptr_t)(pg - 1), e = (uintptr_t)p + n;
    if (syscall(SYS_mbind, (void*)a, (unsigned long)(e - a), mode, mask, 129ul, 0u) != 0) {
        const int err = errno;
        if (err == EPERM || err == EACCES) {
            static std::atomic<bool> seccomp_warned{false};
            if (!seccomp_warned.exchange(true))
                fprintf(stderr, "[flash] WARNING: NUMA mbind blocked by container seccomp/permissions (%s) on %.1f MB; "
                                "for optimal multi-socket bandwidth pass `--cap-add=SYS_NICE` or "
                                "`--security-opt seccomp=unconfined` (Docker), or `numactl --interleave=all` (bare metal); "
                                "FLASH_NUMA_INTERLEAVE=0 silences\n", strerror(err), n / 1e6);
        } else {
            fprintf(stderr, "[flash] NUMA: mbind of %.1f MB failed (%s), default placement\n", n / 1e6, strerror(err));
        }
    }
}

void rollback_partial_p2p(const std::vector<int>& devs) {
    int prev = 0;
    (void)cudaGetDevice(&prev);
    for (size_t i = 0; i < devs.size(); i++) {
        if (cudaSetDevice(devs[i]) != cudaSuccess) continue;
        for (size_t j = 0; j < devs.size(); j++) {
            if (i == j || devs[i] == devs[j]) continue;
            (void)cudaDeviceDisablePeerAccess(devs[j]);
        }
    }
    (void)cudaGetLastError();
    (void)cudaSetDevice(prev);
}
static cudaError_t host_register_wait(void* p, size_t n, unsigned flags, const char* what) {
    check_memlock_limit(n, what);
    static const int wait_s = env_int("FLASH_PIN_WAIT_S", 60);
    cudaError_t e = cudaHostRegister(p, n, flags);
    for (int i = 0; e == cudaErrorMemoryAllocation && i < wait_s; i++) {
        cudaGetLastError();
        if (i == 0)
            fprintf(stderr, "[flash] %s: cudaHostRegister of %.2f GB: out of memory (MemAvailable %.1f GB); retrying for up "
                            "to %d s; largest processes: %s\n", what, n / 1e9, qe_hostmem::available(true) / 1e9, wait_s,
                    qe_hostmem::top_rss().c_str());
        sleep(1);
        e = cudaHostRegister(p, n, flags);
    }
    if (e == cudaErrorMemoryAllocation)
        fprintf(stderr, "[flash] %s: still out of memory after %d s (MemAvailable %.1f GB); largest processes: %s\n", what,
                wait_s, qe_hostmem::available(true) / 1e9, qe_hostmem::top_rss().c_str());
    return e;
}
// [wddm-pin] Registered host memory reaches the GPU at its host address only where the driver says so
// (cudaDevAttrCanUseHostPointerForRegisteredMem, 1 on Linux). Under WSL2 and native Windows (WDDM) it is 0: each
// cudaHostRegister gets its own device range, and ranges registered by concurrent threads are not contiguous on the
// device, so a device pointer taken at one spot (a table shard) must not run into the next registration (wrong data
// or an illegal address: pintest, 2026-12-06). There a pinned buffer is registered in one piece (21 GB: 0.1-0.7 s).
static bool host_ptr_is_dev_ptr() {
    static const bool v = [] {
        int dev = 0, hp = 0;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&hp, cudaDevAttrCanUseHostPointerForRegisteredMem, dev) != cudaSuccess) {
            cudaGetLastError();
            hp = 0;
        }
        if (!hp) fprintf(stderr, "[flash] registered host memory is not reachable at its host address (WSL2 / WDDM): "
                                 "pinned buffers are registered in one piece\n");
        return hp != 0;
    }();
    return v;
}

// the registrations of every pin_host / pin_host_file buffer (by the address they returned): unpin_host gives one back
namespace {
struct PinRec {
    const char* ret = nullptr;
    char* base = nullptr;
    size_t cap = 0;
    std::vector<std::pair<char*, size_t>> regs;
};
std::mutex& pin_mu() { static std::mutex* m = new std::mutex; return *m; }
std::vector<PinRec>& pin_recs() { static auto* v = new std::vector<PinRec>; return *v; }
void pin_note(const char* ret, char* base, size_t cap, std::vector<std::pair<char*, size_t>> regs) {
    std::lock_guard<std::mutex> l(pin_mu());
    pin_recs().push_back(PinRec{ret, base, cap, std::move(regs)});
}
}  // namespace

bool unpin_host(const void* ret, const std::atomic<bool>* stop, size_t* bytes, double* piece_ms, int* bad) {
    PinRec r;
    {
        std::lock_guard<std::mutex> l(pin_mu());
        auto& v = pin_recs();
        auto it = std::find_if(v.begin(), v.end(), [&](const PinRec& x) { return x.ret == (const char*)ret; });
        if (it == v.end()) return false;
        r = std::move(*it);
        v.erase(it);
    }
    // one registration at a time, each in an idle gap of the scheduler (drv_gate.h: never next to a step's launches; a
    // step that starts meanwhile waits for the one piece), then its pages go back in 256 MB pieces with MADV_DONTNEED (a
    // single free of the whole buffer would hold the process's mmap lock for seconds: every page fault and driver mapping
    // of the engine waits on it); the emptied mapping is freed at the end, unless a piece is still registered
    int nbad = 0;
    double worst = 0;
    for (auto& [p, n] : r.regs) {
        cudaError_t e;
        {
            qe_drv::Reg g(stop, 20, 2000);
            if (!g.ok()) return false;  // (shutdown: the memory stays; the process ends)
            const auto t0 = std::chrono::steady_clock::now();
            e = cudaHostUnregister(p);
            cudaGetLastError();
            worst = std::max(worst, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        if (e != cudaSuccess) { nbad++; continue; }  // (still pinned: its pages stay)
        constexpr size_t PIECE = (size_t)256 << 20;
        for (size_t o = 0; o < n; o += PIECE) {
            madvise(p + o, std::min(PIECE, n - o), MADV_DONTNEED);
            std::this_thread::yield();
        }
    }
    if (piece_ms) *piece_ms = worst;
    if (bad) *bad = nbad;
    if (nbad) return false;
    ::free(r.base);
    if (bytes) *bytes = r.cap;
    return true;
}

char* pin_host_file(const std::string& path, size_t off, size_t n, const void* src, int threads, const std::vector<int>& numa) {
    constexpr size_t PG = (size_t)2 << 20, BLK = (size_t)8 << 20, AL = 4096;
    const size_t lead = off % AL, foff = off - lead;  // the buffer starts at file offset foff (O_DIRECT alignment)
    const size_t tot = lead + n, cap = (tot + PG - 1) / PG * PG;
    char* p = nullptr;
    // load time: the buffer is touched in full right away; on a host short of memory that is where the kernel's OOM
    // killer would end the process: a clear stop instead (memory_host.h: MemAvailable; of the other load threads' pins in
    // flight only the part they have not touched yet counts, MemAvailable already lacks the rest: L9, review H1)
    qe_hostmem::PinCharge charge(cap);
    if (const size_t av = qe_hostmem::pin_available(); !qe_hostmem::pin_fits(av, cap, charge.others())) {
        fprintf(stderr, "qflash: not enough host RAM: %.1f GB of pinned host memory needed now (+ %.1f GB still to come from "
                "other load threads), %.1f GB available. Free host RAM, add RAM, or use more cards (they keep more experts in "
                "VRAM). Largest processes: %s\n", cap / 1e9, charge.others() / 1e9, av / 1e9, qe_hostmem::top_rss(4).c_str());
        fflush(stderr);
        // ([small-fix] not where a device out-of-memory throws: a host-RAM stop is no case for a lower VRAM fit)
        if (!g_load_oom_throw) qe_load_oom_fallback();  // (FLASH_PAR=auto on 4 cards picked tp: restart in pp)
        qe_load_oom_exit("not enough host RAM at load");  // ([small-fix] review L7: reason + exit hook, exit 3)
    }
    CHECK(posix_memalign((void**)&p, PG, cap) == 0 && p, "pin_host_file: out of host memory (%.1f GB)", cap / 1e9);
    // 4 KB pages by default (as cudaHostAlloc gives): 2 MB pages (FLASH_PIN_THP=1) fault with direct compaction
    // under memory pressure (sys time 70-80 %, the fill dropped to ~1 GB/s next to a 31 GB process)
    static const bool thp = env_int("FLASH_PIN_THP", 0);
    if (thp) madvise(p, cap, MADV_HUGEPAGE);
    qfn_numa_place(p, cap, numa);  // before the first touch
    const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    CHECK(fd >= 0, "pin_host_file: cannot open %s", path.c_str());
    const char* msrc = (const char*)src - lead;  // mapping address of file offset foff
    const long pgsz = sysconf(_SC_PAGESIZE);
    threads = (int)std::max<size_t>(1, std::min<size_t>(threads, cap / PG));
    const bool split = host_ptr_is_dev_ptr();  // [wddm-pin] false: one registration after the fill
    std::vector<std::thread> th;
    std::vector<cudaError_t> err(threads, cudaSuccess);
    std::vector<size_t> hit(threads, 0);
    for (int t = 0; t < threads; t++)
        th.emplace_back([&, t] {
            const size_t c0 = cap / PG * t / threads * PG, c1 = cap / PG * (t + 1) / threads * PG;
            std::vector<unsigned char> vec(BLK / pgsz + 1);
            for (size_t b = c0; b < c1; b += BLK) {
                const size_t e = std::min(c1, b + BLK), ve = std::min(e, tot);
                if (ve <= b) { memset(p + b, 0, e - b); charge.touched(e - b); continue; }
                // the mapping address must be page aligned for mincore: msrc + b is (foff, b multiples of 4 KB)
                bool res = mincore((void*)(msrc + b), ve - b, vec.data()) == 0;
                for (size_t i = 0; res && i < (ve - b + pgsz - 1) / pgsz; i++) res = vec[i] & 1;
                if (res) {
                    memcpy(p + b, msrc + b, ve - b);
                    hit[t] += ve - b;
                } else {
                    const size_t rl = (ve - b + AL - 1) / AL * AL;  // whole 4 KB units (the buffer extends to cap)
                    for (size_t o = 0; o < rl;) {
                        ssize_t r = pread(fd, p + b + o, rl - o, foff + b + o);
                        {  // test: FLASH_TEST_PREAD_FAIL=n makes the n-th read fail (EIO) once
                            static const long fail_at = env_ll("FLASH_TEST_PREAD_FAIL", 0);
                            static std::atomic<long> nread{0};
                            if (fail_at > 0 && ++nread == fail_at) { r = -1; errno = EIO; }
                        }
                        if (r < 0 && (errno == EINTR || errno == EAGAIN)) continue;
                        // a failed read must not leave the table silently wrong (it used to be zero-filled as if it
                        // were the end of the file)
                        CHECK(r >= 0, "pin_host_file: read of %s at %zu failed: %s", path.c_str(), (size_t)(foff + b + o),
                              strerror(errno));
                        if (r == 0) {  // end of the file: the rest of the last block is padding
                            CHECK(b + o >= tot, "pin_host_file: %s ended at %zu, expected %zu bytes", path.c_str(),
                                  (size_t)(foff + b + o), (size_t)(foff + tot));
                            memset(p + b + o, 0, rl - o);
                            break;
                        }
                        o += r;
                    }
                }
                if (e > ve) memset(p + ve, 0, e - ve);
                charge.touched(e - b);
            }
            if (split) err[t] = host_register_wait(p + c0, c1 - c0, cudaHostRegisterMapped | cudaHostRegisterPortable, "pin_host_file");
        });
    for (auto& x : th) x.join();
    if (!split) err[0] = host_register_wait(p, cap, cudaHostRegisterMapped | cudaHostRegisterPortable, "pin_host_file");
    for (auto e : err) {
        if (e != cudaSuccess && e != cudaErrorMemoryAllocation) qe_diag::explain_start_failure("pin_host_file: cudaHostRegister", e);
        CHECK(e == cudaSuccess, "pin_host_file: cudaHostRegister: %s", cudaGetErrorString(e));
    }
    {
        std::vector<std::pair<char*, size_t>> regs;
        if (!split) regs.push_back({p, cap});
        else
            for (int t = 0; t < threads; t++) {
                const size_t c0 = cap / PG * t / threads * PG, c1 = cap / PG * (t + 1) / threads * PG;
                regs.push_back({p + c0, c1 - c0});
            }
        pin_note(p + lead, p, cap, std::move(regs));
    }
    size_t h = 0;
    for (size_t x : hit) h += x;
    posix_fadvise(fd, foff, tot, POSIX_FADV_DONTNEED);
    ::close(fd);
    fprintf(stderr, "[flash] pinned %.1f GB of %s: %.1f GB from the page cache, the rest read directly\n", n / 1e9,
            path.c_str(), h / 1e9);
    return p + lead;
}

// [qwen4-replica] the n-gram table shared by the replica processes: the router holds a memfd (no name: nothing is left
// behind when it is killed, no collision between servers or containers) with a byte copy of the whole n-gram file,
// fills it while the workers load, then seals it against growing / shrinking (F_SEAL_GROW = "complete"). A worker waits
// for the seal, checks the size against its own file (a different checkpoint or a failed fill (size 0): nullptr, the
// caller pins its own copy), maps the table's range and registers it (Mapped | Portable, 1 GB pieces, 16 threads).
// Never unpinned (the other replicas read the same pages).
char* pin_host_memfd(int fd, const std::string& path, size_t off, size_t n) {
    constexpr size_t AL = 4096;
    const size_t lead = off % AL, foff = off - lead, len = lead + n;
    const auto t0 = std::chrono::steady_clock::now();
    static const double wait_s = env_double("FLASH_NGRAM_FD_WAIT_S", 900.0);
    auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    int seals = 0;
    while (((seals = fcntl(fd, F_GET_SEALS)) >= 0) && !(seals & F_SEAL_GROW) && secs() < wait_s)
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    struct stat sf, sm;
    if (seals < 0 || !(seals & F_SEAL_GROW) || ::stat(path.c_str(), &sf) != 0 || fstat(fd, &sm) != 0 || sm.st_size != sf.st_size ||
        (size_t)sm.st_size < foff + len) {
        fprintf(stderr, "[flash] shared n-gram table (fd %d) not usable (%s): this replica pins its own copy\n", fd,
                seals < 0 ? strerror(errno) : !(seals & F_SEAL_GROW) ? "not filled in time" : "size differs from the file");
        return nullptr;
    }
    const double wait = secs();
    char* p = (char*)mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t)foff);
    if (p == MAP_FAILED) {
        fprintf(stderr, "[flash] shared n-gram table: mmap: %s: this replica pins its own copy\n", strerror(errno));
        return nullptr;
    }
    const size_t piece = host_ptr_is_dev_ptr() ? (size_t)1 << 30 : len;  // [wddm-pin]
    const int nreg = (int)((len + piece - 1) / piece);
    std::vector<cudaError_t> err(nreg, cudaSuccess);
    {
        std::vector<std::thread> th;
        std::atomic<int> next{0};
        for (int t = 0; t < std::min(nreg, 16); t++)
            th.emplace_back([&] {
                for (int i; (i = next++) < nreg;) {
                    const size_t o = (size_t)i * piece;
                    err[i] = host_register_wait(p + o, std::min(piece, len - o), cudaHostRegisterMapped | cudaHostRegisterPortable,
                                                "pin_host_memfd");
                }
            });
        for (auto& x : th) x.join();
    }
    for (auto e : err) CHECK(e == cudaSuccess, "pin_host_memfd: cudaHostRegister: %s", cudaGetErrorString(e));
    fprintf(stderr, "[flash] n-gram table shared with the other replicas (memfd): %.1f GB, waited %.1f s for the fill, "
            "registered in %.1f s\n", n / 1e9, wait, secs() - wait);
    return p + lead;
}


char* pin_host(const void* src, size_t n, int threads, bool chunked, const std::vector<int>& numa) {
    constexpr size_t PG = (size_t)2 << 20;
    const size_t cap = (n + PG - 1) / PG * PG;
    char* p = nullptr;
    // load time: the buffer is touched in full right away; on a host short of memory that is where the kernel's OOM
    // killer would end the process: a clear stop instead (memory_host.h: MemAvailable; of the other load threads' pins in
    // flight only the part they have not touched yet counts, MemAvailable already lacks the rest: L9, review H1)
    qe_hostmem::PinCharge charge(cap);
    // (FLASH_TEST_TP_RAM_STOP=1, test only: this stop with the auto fallback armed)
    static const bool test_ram_stop = env_int("FLASH_TEST_TP_RAM_STOP", 0) != 0;
    if (const size_t av = qe_hostmem::pin_available(); !qe_hostmem::pin_fits(av, cap, charge.others()) || (test_ram_stop && qe_load_oom_fallback_armed())) {
        fprintf(stderr, "qflash: not enough host RAM: %.1f GB of pinned host memory needed now (+ %.1f GB still to come from "
                "other load threads), %.1f GB available. Free host RAM, add RAM, or use more cards (they keep more experts in "
                "VRAM). Largest processes: %s\n", cap / 1e9, charge.others() / 1e9, av / 1e9, qe_hostmem::top_rss(4).c_str());
        fflush(stderr);
        // ([small-fix] not where a device out-of-memory throws: a host-RAM stop is no case for a lower VRAM fit)
        if (!g_load_oom_throw) qe_load_oom_fallback();  // (FLASH_PAR=auto on 4 cards picked tp: restart in pp)
        qe_load_oom_exit("not enough host RAM at load");  // ([small-fix] review L7: reason + exit hook, exit 3)
    }
    CHECK(posix_memalign((void**)&p, PG, cap) == 0 && p, "pin_host: out of host memory (%.1f GB)", cap / 1e9);
    chunked = chunked && host_ptr_is_dev_ptr();  // [wddm-pin]
    // 4 KB pages by default, as in pin_host_file: with 2 MB pages (FLASH_PIN_THP=1) a host whose RAM is fragmented by
    // page cache and other pinned buffers runs direct compaction on every fault and falls back to 4K anyway; the
    // host-backed expert pin then crawled at ~17 MB/s (a 4M / 6M FLASH_KV=ram start looked hung for 25+ min)
    static const bool thp = env_int("FLASH_PIN_THP", 0);
    if (thp) madvise(p, cap, MADV_HUGEPAGE);
    qfn_numa_place(p, cap, numa);  // before the first touch
    threads = (int)std::max<size_t>(1, std::min<size_t>(threads, cap / PG));
    std::vector<std::thread> th;
    std::vector<cudaError_t> err(threads, cudaSuccess);
    for (int t = 0; t < threads; t++)
        th.emplace_back([&, t] {
            const size_t c0 = cap / PG * t / threads * PG, c1 = cap / PG * (t + 1) / threads * PG;
            const size_t z = src ? std::max(c0, std::min(c1, n)) : c0;  // [c0, z) copied, [z, c1) zeroed
            constexpr size_t BLK = (size_t)64 << 20;  // (per block: the charge follows what is touched)
            for (size_t b = c0; b < c1; b += BLK) {
                const size_t e = std::min(c1, b + BLK), m = std::min(e, z);
                if (m > b) memcpy(p + b, (const char*)src + b, m - b);
                if (e > m) memset(p + m, 0, e - m);
                charge.touched(e - b);
            }
            if (chunked) err[t] = host_register_wait(p + c0, c1 - c0, cudaHostRegisterMapped | cudaHostRegisterPortable, "pin_host");
        });
    for (auto& x : th) x.join();
    if (!chunked) err[0] = host_register_wait(p, cap, cudaHostRegisterMapped | cudaHostRegisterPortable, "pin_host");
    for (auto e : err) {
        if (e != cudaSuccess && e != cudaErrorMemoryAllocation) qe_diag::explain_start_failure("pin_host: cudaHostRegister", e);
        CHECK(e == cudaSuccess, "pin_host: cudaHostRegister: %s", cudaGetErrorString(e));
    }
    {
        std::vector<std::pair<char*, size_t>> regs;
        if (!chunked) regs.push_back({p, cap});
        else
            for (int t = 0; t < threads; t++) {
                const size_t c0 = cap / PG * t / threads * PG, c1 = cap / PG * (t + 1) / threads * PG;
                regs.push_back({p + c0, c1 - c0});
            }
        pin_note(p, p, cap, std::move(regs));
    }
    return p;
}
// launch KERNEL<NT> with NT = 8-token tiles of m rows
#define NT_LAUNCH(m, KERNEL, GRID, BLOCK, ...)                                                    \
    do {                                                                                          \
        const int nt_ = ((m) + 7) / 8;                                                            \
        if (nt_ == 1) KERNEL<1><<<GRID, BLOCK, 0, st_>>>(__VA_ARGS__);                            \
        else if (nt_ == 2) KERNEL<2><<<GRID, BLOCK, 0, st_>>>(__VA_ARGS__);                       \
        else if (nt_ == 3) KERNEL<3><<<GRID, BLOCK, 0, st_>>>(__VA_ARGS__);                       \
        else KERNEL<4><<<GRID, BLOCK, 0, st_>>>(__VA_ARGS__);                                     \
    } while (0)
// decode attention: key tiles per used split (FLASH_ATTN_DMIN; 0: always all dec_split_ splits). Only for launches of
// more than one wave (NKV x rows x splits blocks > 2 per SM: batched steps, lookup steps): there the unused splits of
// short key lists are overhead; a one-wave launch (c=1 MTP, 64 blocks) keeps every split (measured: DMIN on c=1 at
// 32K / 128K was 1-2 % slower). Depends only on launch constants (graph-safe).
// [qfn-kv1-dec] decode / verify launches of > 16 rows (batched steps of >= 5 sequences, several waves) take the KV1 attention layout too
// (same tiles, same sums: bit-identical); FLASH_QD_KV1_DEC=0: prefill rows only, 2: every decode launch (other values:
// logged once, then 1)
static int kv1_dec_mode() {
    static const int v = [] {
        int x = env_int("FLASH_QD_KV1_DEC", 1);
        if (x < 0 || x > 2) {
            fprintf(stderr, "[flash] FLASH_QD_KV1_DEC=%d is not 0, 1 or 2: using 1 (decode launches of > 16 rows on KV1)\n", x);
            x = 1;
        }
        return x;
    }();
    return v;
}
static bool kv1_dec(int rows) {
    const int kv1d = kv1_dec_mode();
    return kv1d == 2 || (kv1d == 1 && rows > 16);  // 16 rows (c=4 MTP): KV1 +0.5 %, 32 rows at 16K: -1.6 %
}
static int qd_mint(int rows, int splits) {
    static const int v = env_int("FLASH_ATTN_DMIN", 16);
    static int nsm = 0;
    if (!nsm) { int d; CUDA_CHECK(cudaGetDevice(&d)); CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, d)); }
    // FLASH_ATTN_CHUNK=1 (opt-in, [qfn-boot-det] M1, [qfn-n8-md5]): fewer blocks with the keys still cut into the `splits` ranges of
    // a one-wave launch (negative mint: k_qsa_dec chunks), so a row's attention does not depend on the launch size
    // (full batch invariance; n=8 +2.6 % ms/step, server agent c=8 -8.6 % tok/s, user decision 2026-11-06: off by default, on in the md5 gates)
    static const bool chunk = env_int("FLASH_ATTN_CHUNK", 0);
    return NKV * rows * splits > 2 * nsm ? (chunk ? -v : v) : 0;
}
// W16 GEMV over any row count (<= 64 rows per call; ksplit: partial slices at y + s * ystride)
static const bool g_rows_gemm = env_int("FLASH_ROWS_GEMM", 1);  // smem-staged GEMM (N % 64 == 0)
constexpr int g_rows_min = DECM + 1;  // [scale-m64] the row GEMMs above the decode kernels
static void gemv_w16_rows(const W16& w, const bf16* x, int ldx, float* y, int ldy, int m, cudaStream_t st, int ksplit = 1,
                          size_t ystride = 0) {
    if (m >= g_rows_min && ksplit == 1) {
        if (g_rows_gemm && w.n % 64 == 0 && w.k % 128 == 0 && ldx % 8 == 0) {
            k_rows_gemm<false><<<dim3(w.n / 64, (m + 31) / 32), 128, 0, st>>>(w.w, nullptr, w.k, w.n, x, ldx, y, ldy, m);
            return;
        }
        if (w.n / 16 < 8)  // few tiles (DeltaNet a/b: 2): 8-row groups, 8 warps over K
            k_rows_gemv<false, 1, 8><<<dim3(w.n / 16, (m + 7) / 8), 256, 0, st>>>(w.w, nullptr, w.k, x, ldx, y, ldy, m);
        else
            k_rows_gemv<false><<<dim3(w.n / 16, (m + 31) / 32), 128, 0, st>>>(w.w, nullptr, w.k, x, ldx, y, ldy, m);
        return;
    }
    for (int r0 = 0; r0 < m; r0 += kMaxBatchRows)
        gemv_w16(w, x + (size_t)r0 * ldx, ldx, y + (size_t)r0 * ldy, ldy, std::min(kMaxBatchRows, m - r0), st, ksplit, ystride);
}
// W8 GEMV over any row count (<= 64 rows per call)
static void gemv_w8_rows(const W8& w, const bf16* x, int ldx, float* y, int ldy, int m, cudaStream_t st) {
    if (m >= g_rows_min) {
        if (g_rows_gemm && w.n % 16 == 0 && w.n >= 256 && w.k % 128 == 0 && ldx % 8 == 0) {
            if (w.n >= 4096)  // wide (QSA qkv): 64-row blocks halve the weight re-reads
                k_rows_gemm<true, 64><<<dim3((w.n + 63) / 64, (m + 63) / 64), 128, 0, st>>>(w.q, w.s, w.k, w.n, x, ldx, y, ldy, m);
            else
                k_rows_gemm<true><<<dim3((w.n + 63) / 64, (m + 31) / 32), 128, 0, st>>>(w.q, w.s, w.k, w.n, x, ldx, y, ldy, m);
            return;
        }
        k_rows_gemv<true><<<dim3(w.n / 16, (m + 31) / 32), 128, 0, st>>>(w.q, w.s, w.k, x, ldx, y, ldy, m);
        return;
    }
    for (int r0 = 0; r0 < m; r0 += kMaxBatchRows)
        gemv_w8(w, x + (size_t)r0 * ldx, ldx, y + (size_t)r0 * ldy, ldy, std::min(kMaxBatchRows, m - r0), st);
}

// W8A8 row GEMM (prefill-r3): activations quantized per (row, 128-k group) into the MoE activation buffer (idle
// outside the MoE gate_up -> down window, every user on st_), then k_rows_q
W8 Worker::pf8(const W4& w) {
    if (!w48_ || !w.q || w.glu || w.bits != 4) return W8{};
    const W8 o = w4_to_w8(w, w48_, st_);
    static int chk = env_int("FLASH_W4PF8_CHK", 0);  // debug: GEMV of the expansion vs the INT4 GEMV on one bf16 row
    if (chk > 0) {
        chk--;
        std::vector<bf16> hx(w.k);
        for (int i = 0; i < w.k; i++) hx[i] = __float2bfloat16((float)((i * 7919 % 2001) - 1000) / 1000.f);
        bf16* dx = (bf16*)dalloc((size_t)w.k * 2);
        float* dy = (float*)dalloc((size_t)w.n * 8);
        CUDA_CHECK(cudaMemcpyAsync(dx, hx.data(), (size_t)w.k * 2, cudaMemcpyHostToDevice, st_));
        gemv_w4(w, dx, w.k, dy, w.n, 1, st_);
        gemv_w8(o, dx, w.k, dy + w.n, w.n, 1, st_);
        std::vector<float> hy((size_t)w.n * 2);
        CUDA_CHECK(cudaMemcpyAsync(hy.data(), dy, hy.size() * 4, cudaMemcpyDeviceToHost, st_));
        CUDA_CHECK(cudaStreamSynchronize(st_));
        double md = 0, mx = 0;
        for (int i = 0; i < w.n; i++) { md = std::max(md, (double)fabsf(hy[i] - hy[w.n + i])); mx = std::max(mx, (double)fabsf(hy[i])); }
        fprintf(stderr, "[flash] W4PF8_CHK n %d k %d: max |int4 - int8 expansion| %.3e (max |y| %.3e)\n", w.n, w.k, md, mx);
    }
    return o;
}
void Worker::qsa_proj(const W8& w8, const W4& w4, const bf16* x, const __half* xh, int ldx, float* y, int ldy, int m) {
    if (!w4.q) { rows8(w8, x, ldx, y, ldy, m, st_); return; }
    if (pf_) {
        const W8 e = pf8(w4);
        if (e.q) rows8(e, x, ldx, y, ldy, m, st_);
        else gemm_w4(w4, x, ldx, y, ldy, m, st_);
    } else if (!xh) gemm_w4(w4, x, ldx, y, ldy, m, st_);
    else gemv_w4h(w4, xh, ldx, y, ldy, m, st_);
}
int8_t* Worker::rows8_ws(const W8& w, int ldx, int m, cudaStream_t st) {
    const size_t need = (size_t)m * w.k + (size_t)m * (w.k / 128) * 8;
    if (!pf_ || m < 64 || st != st_ || w.k % 128 || w.k > RQ_KMAX || ldx % 8 || need > pfact_bytes_ || (qsa_split_ && need > ((size_t)4 << 20)))
        return nullptr;
    return reinterpret_cast<int8_t*>(pfact_);
}
void Worker::rows8(const W8& w, const bf16* x, int ldx, float* y, int ldy, int m, cudaStream_t st, bool preq) {
    const size_t need = (size_t)m * w.k + (size_t)m * (w.k / 128) * 8;
    if (!rows8_ws(w, ldx, m, st)) {
        if (preq) { fprintf(stderr, "rows8: preq without a workspace\n"); abort(); }
        gemv_w8_rows(w, x, ldx, y, ldy, m, st);
        return;
    }
    if (!rq_attr_) {
        CUDA_CHECK(cudaFuncSetAttribute(k_rows_qt<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)rq_smem<4>()));
        CUDA_CHECK(cudaFuncSetAttribute(k_rows_qt<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)rq_smem<3>()));
        CUDA_CHECK(cudaFuncSetAttribute(k_rows_qt<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)rq_smem<2>()));
        CUDA_CHECK(cudaDeviceGetAttribute(&rq_sms_, cudaDevAttrMultiProcessorCount, dev_));
    }
    rq_attr_ = true;
    int8_t* xq = reinterpret_cast<int8_t*>(pfact_);
    float2* xs = reinterpret_cast<float2*>(xq + (size_t)m * w.k);
    if (!preq) {
        lend_use(xq, need, "row GEMM workspace (pfact_)");
        k_x_to_r8<<<m, w.k / 16, 0, st>>>(x, ldx, w.k, xq, xs);
    }
    // weight-block width ([fp-rq]): TA weight tiles per warp (32 TA rows per block, one block per SM). Model: waves x
    // wave time, a wave of TA-blocks ~ TA + 0.75 units (fit 5504 x 2560, 512 rows: 42.9 / 35.5 / 25.0 us per wave for
    // TA 4 / 3 / 2). A narrower block only when the model gains >= 5 % and m >= 128 (m < 128 is slower for every TA,
    // repeated clamped rows). Checked against the measured winner of every rows8 shape (tools/mb/mb_rows_sweep.sh, N 528
    // / 2560 / 5120 / 5504 / 7168 / 8240, m 64-2048): it picks the fastest TA or keeps TA 4
    // everywhere, e.g. router N 528 at 512 rows 41.1 -> 24.2 us (TA 2), 3-card dn_in 127.2 -> 105.4 us (TA 3). Outputs
    // are bit-identical for every TA. FLASH_RQ_TA = 2 / 3 / 4 forces one (0: pick)
    static const int ta_env = env_int("FLASH_RQ_TA", 0);
    const int tb = (m + RQ_TB - 1) / RQ_TB;
    int ta = ta_env;
    if (ta < 2 || ta > 4) {
        auto cost = [&](int t) { const long blocks = (long)tb * ((w.n + 32 * t - 1) / (32 * t)); return (blocks + rq_sms_ - 1) / rq_sms_ * (4 * t + 3); };
        ta = 4;
        const long c4 = cost(4);
        long best = c4;
        if (m >= 128)
            for (int t = 3; t >= 2; t--)
                if (cost(t) * 100 <= c4 * 95 && cost(t) < best) { best = cost(t); ta = t; }
    }
    const dim3 grid(tb, (w.n + 32 * ta - 1) / (32 * ta));
    // [q4g-rqmb] the 128 x 128 block on the mbarrier ring (bit-identical to k_rows_qt<4>); FLASH_RQ_MB=0 off. Default
    // on in both builds (QFN since [qfn4-pfq], measured TP3 10K / 90K)
#ifdef QE_Q35
    static const bool rq_mb = env_int("FLASH_RQ_MB", 1) != 0;
#else
    // [qfn4-pfq] QFN TP3 10K -0.5 %, 90K -0.3 %, bit-identical
    static const bool rq_mb = env_int("FLASH_RQ_MB", 1) != 0;
#endif
    if (ta == 4 && rq_mb && !rm_off_) {
        if (!rm_attr_) {  // (review2 L1) the opt-in refused: fall back to k_rows_qt<4> (bit-identical), not a fatal error
            const cudaError_t e = cudaFuncSetAttribute(k_rows_qm<0, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)RM_SMEM);
            if (e != cudaSuccess) {
                cudaGetLastError();
                rm_off_ = true;
                fprintf(stderr, "[flash] k_rows_qm: %zu B shared memory refused (%s): row GEMMs take k_rows_qt<4>\n", RM_SMEM,
                        cudaGetErrorString(e));
            }
        }
        rm_attr_ = true;
    }
    if (ta == 4 && rq_mb && !rm_off_) {
        k_rows_qm<0, 2><<<grid, 256, RM_SMEM, st>>>(w.q, w.s, w.k, w.n, xq, xs, y, ldy, m);
    } else if (ta == 4) k_rows_qt<4><<<grid, 256, rq_smem<4>(), st>>>(w.q, w.s, w.k, w.n, xq, xs, y, ldy, m);
    else if (ta == 3) k_rows_qt<3><<<grid, 256, rq_smem<3>(), st>>>(w.q, w.s, w.k, w.n, xq, xs, y, ldy, m);
    else k_rows_qt<2><<<grid, 256, rq_smem<2>(), st>>>(w.q, w.s, w.k, w.n, xq, xs, y, ldy, m);
}
static const bool g_kchk = env_int("FLASH_KCHK", 0);
#define KCHK(name) do { if (g_kchk) { cudaError_t e_ = cudaDeviceSynchronize(); if (e_ != cudaSuccess) { fprintf(stderr, "kernel %s: %s\n", name, cudaGetErrorString(e_)); exit(1); } } } while (0)

// Several workers whose kernels wait on each other on one card (TP ranks sharing a card: a TP4 test on 3 cards,
// devices 0,1,2,2): a spin-waiting kernel of one rank can hold every SM while the peer rank's producer kernel waits for
// one (seen: deadlock in the first all-reduce). Each such worker gets a green context with its share of the SMs and
// creates its streams in it (set_card_ranks before the workers; workers take the partitions in construction order).
// The green-context API is resolved from the driver at run time (cudaGetDriverEntryPointByVersion), never linked: a
// CUDA 13.0 runtime loaded first in the process (torch cu130 under --vision 1) has no cudaGreenCtx* symbols and a
// link-time reference made libqflash fail to load. Only the shared-card layout needs it; without it that layout is
// refused (FLASH_GREEN_SPLIT=0 runs it without green contexts, at the risk of the spin-wait deadlock above).
static std::mutex g_green_mu;
static std::map<int, int> g_green_k, g_green_next;
static std::map<int, std::vector<CUgreenCtx>> g_green_ctx;
struct GreenApi {
    PFN_cuDeviceGetDevResource_v12040 dev_res = nullptr;
    PFN_cuDevSmResourceSplitByCount_v12040 split = nullptr;
    PFN_cuDevResourceGenerateDesc_v12040 desc = nullptr;
    PFN_cuGreenCtxCreate_v12040 create = nullptr;
    PFN_cuGreenCtxGetDevResource_v12040 ctx_res = nullptr;
    PFN_cuGreenCtxStreamCreate_v12050 stream = nullptr;
    std::string err;
};
static const GreenApi& green_api() {
    static const GreenApi a = [] {
        GreenApi g;
        auto get = [&g](const char* name, void** fn) {
            if (!g.err.empty()) return;
            cudaDriverEntryPointQueryResult q = cudaDriverEntryPointSymbolNotFound;
            const cudaError_t e = cudaGetDriverEntryPointByVersion(name, fn, 12050, cudaEnableDefault, &q);
            if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || !*fn) {
                g.err = std::string(name) + " not available (" + cudaGetErrorString(e) + ", query " + std::to_string((int)q) + ")";
                *fn = nullptr;
                (void)cudaGetLastError();
            }
        };
        get("cuDeviceGetDevResource", reinterpret_cast<void**>(&g.dev_res));
        get("cuDevSmResourceSplitByCount", reinterpret_cast<void**>(&g.split));
        get("cuDevResourceGenerateDesc", reinterpret_cast<void**>(&g.desc));
        get("cuGreenCtxCreate", reinterpret_cast<void**>(&g.create));
        get("cuGreenCtxGetDevResource", reinterpret_cast<void**>(&g.ctx_res));
        get("cuGreenCtxStreamCreate", reinterpret_cast<void**>(&g.stream));
        return g;
    }();
    return a;
}
#define CU_GREEN(call) do { const CUresult r_ = (call); if (r_ != CUDA_SUCCESS) { const char* n_ = nullptr; cuGetErrorName_fn(r_, &n_); \
    throw std::runtime_error(std::string("flash: green contexts: ") + #call + ": " + (n_ ? n_ : std::to_string((int)r_))); } } while (0)
static void cuGetErrorName_fn(CUresult r, const char** n) {
    static PFN_cuGetErrorName_v6000 f = [] {
        void* fn = nullptr;
        cudaDriverEntryPointQueryResult q;
        if (cudaGetDriverEntryPointByVersion("cuGetErrorName", &fn, 6000, cudaEnableDefault, &q) != cudaSuccess) { (void)cudaGetLastError(); fn = nullptr; }
        return reinterpret_cast<PFN_cuGetErrorName_v6000>(fn);
    }();
    if (f) f(r, n);
}
void set_card_ranks(const std::vector<int>& devs) {
    std::lock_guard<std::mutex> lk(g_green_mu);
    g_green_k.clear();
    for (int d : devs) g_green_k[d]++;
}
static CUgreenCtx green_ctx_for(int dev, int* sms) {
    std::lock_guard<std::mutex> lk(g_green_mu);
    const int k = g_green_k.count(dev) ? g_green_k[dev] : 1;
#ifdef _WIN32  // [win-green] WDDM: TP ranks sharing a card stall in the first prefill, with green contexts and without
               // (FLASH_GREEN_SPLIT=0): the watchdog traps it after 20 s (unspecified launch failure). Refused up front.
    if (k >= 2 && !env_int("FLASH_WIN_SHARED_CARD", 0))
        throw std::runtime_error("flash: GPU" + std::to_string(dev) + " holds " + std::to_string(k) +
                                 " TP ranks (a card listed twice): on Windows (WDDM) such ranks stall in their first step, with "
                                 "green contexts or without. List each card once (FLASH_WIN_SHARED_CARD=1 tries it anyway)");
#endif
    // [fix201-arcap] test only: FLASH_TEST_GREEN_SMS=N runs a card's only rank in a green context of N SMs (a smaller card's
    // SM count, issue #93: 36); the kernel tile picks then see N SMs too (gsms_)
    static const int test_sms = env_int("FLASH_TEST_GREEN_SMS", 0);
    if (k < 2 && test_sms > 0) {
        static std::map<int, CUgreenCtx> made;
        if (auto it = made.find(dev); it != made.end()) {
            CUdevResource r{};
            CU_GREEN(green_api().ctx_res(it->second, &r, CU_DEV_RESOURCE_TYPE_SM));
            if (sms) *sms = (int)r.sm.smCount;
            return it->second;
        }
        const GreenApi& api = green_api();
        if (!api.err.empty()) throw std::runtime_error("flash: FLASH_TEST_GREEN_SMS needs green contexts: " + api.err);
        CUdevice cd;
        CU_GREEN(cuDeviceGet(&cd, dev));
        CUdevResource in{}, res{}, rem{};
        CU_GREEN(api.dev_res(cd, &in, CU_DEV_RESOURCE_TYPE_SM));
        unsigned ng = 1;
        CU_GREEN(api.split(&res, &ng, &in, &rem, 0, (unsigned)test_sms));
        CHECK(ng == 1, "flash: FLASH_TEST_GREEN_SMS: %u partitions on GPU%d", ng, dev);
        CUdevResourceDesc desc;
        CU_GREEN(api.desc(&desc, &res, 1));
        CUgreenCtx c;
        CU_GREEN(api.create(&c, desc, cd, CU_GREEN_CTX_DEFAULT_STREAM));
        made[dev] = c;
        if (sms) *sms = (int)res.sm.smCount;
        fprintf(stderr, "[flash] test: GPU%d runs in a green context of %u of %u SMs (FLASH_TEST_GREEN_SMS=%d)\n", dev, res.sm.smCount,
                in.sm.smCount, test_sms);
        return c;
    }
    if (k < 2 || !env_int("FLASH_GREEN_SPLIT", 1)) return nullptr;
    const GreenApi& api = green_api();
    if (!api.err.empty())
        throw std::runtime_error("flash: GPU" + std::to_string(dev) + " holds " + std::to_string(k) +
                                 " TP ranks (a card listed twice), which needs green contexts (driver >= 12.5): " + api.err +
                                 ". List each card once, or set FLASH_GREEN_SPLIT=0 to run without them (may deadlock).");
    std::vector<CUgreenCtx>& v = g_green_ctx[dev];
    if (v.empty()) {
        CUdevice cd;
        CU_GREEN(cuDeviceGet(&cd, dev));
        CUdevResource in{};
        CU_GREEN(api.dev_res(cd, &in, CU_DEV_RESOURCE_TYPE_SM));
        const unsigned per = (in.sm.smCount / k) & ~1u;
        std::vector<CUdevResource> res(k);
        unsigned ng = k;
        CUdevResource rem{};
        CU_GREEN(api.split(res.data(), &ng, &in, &rem, 0, per));
        CHECK((int)ng == k, "flash: green contexts: %u of %d SM partitions on GPU%d", ng, k, dev);
        for (int i = 0; i < k; i++) {
            CUdevResourceDesc desc;
            CU_GREEN(api.desc(&desc, &res[i], 1));
            CUgreenCtx c;
            CU_GREEN(api.create(&c, desc, cd, CU_GREEN_CTX_DEFAULT_STREAM));
            v.push_back(c);
        }
        fprintf(stderr, "[flash] GPU%d holds %d TP ranks: green contexts of %u SMs each (FLASH_GREEN_SPLIT=0: off)\n", dev, k, per);
    }
    if (sms) {
        CUdevResource r{};
        CU_GREEN(api.ctx_res(v[g_green_next[dev] % k], &r, CU_DEV_RESOURCE_TYPE_SM));
        *sms = (int)r.sm.smCount;
    }
    return v[g_green_next[dev]++ % k];
}
int Worker::s_tp_st_prio = 0;
int Worker::s_cp_res = 0;
// [q4cp-smres] a green context of the card's SMs minus `reserve` (rounded to whole TPCs) for the D3 C workers: their
// kernels never occupy the reserved SMs, so the TP ranks' decode kernels (highest stream priority, primary context, all
// SMs) always find free SMs while a long prompt prefills. Kernel tile picks keep the device's SM count (gsms_ unset):
// the same launches as without it, bitwise the same results (one-wave grids sized for 82 SMs get a second-wave tail
// inside the partition: part of the TTFT cost). Null (with a log line) when green contexts are missing or fail.
static CUgreenCtx cp_green_ctx(int dev, int reserve) {
    std::lock_guard<std::mutex> lk(g_green_mu);
    static std::map<std::pair<int, int>, CUgreenCtx> made;
    if (auto it = made.find({dev, reserve}); it != made.end()) return it->second;
    CUgreenCtx c = nullptr;
    const GreenApi& api = green_api();
    if (!api.err.empty()) {
        fprintf(stderr, "[flash] D3: FLASH_CP_SMRES=%d ignored on GPU%d: %s\n", reserve, dev, api.err.c_str());
    } else {
        try {
            CUdevice cd;
            CU_GREEN(cuDeviceGet(&cd, dev));
            CUdevResource in{};
            CU_GREEN(api.dev_res(cd, &in, CU_DEV_RESOURCE_TYPE_SM));
            const unsigned want = (in.sm.smCount - std::min<unsigned>((unsigned)reserve, in.sm.smCount / 2)) & ~1u;
            CUdevResource res{}, rem{};
            unsigned ng = 1;
            CU_GREEN(api.split(&res, &ng, &in, &rem, 0, want));
            if (ng != 1) throw std::runtime_error("SM split gave " + std::to_string(ng) + " groups");  // (review L1: fall back, never abort)
            CUdevResourceDesc desc;
            CU_GREEN(api.desc(&desc, &res, 1));
            CU_GREEN(api.create(&c, desc, cd, CU_GREEN_CTX_DEFAULT_STREAM));
            fprintf(stderr, "[flash] D3: the C worker on GPU%d runs on %u of %u SMs while TP ranks decode, %u kept for them (FLASH_CP_SMRES=%d)\n", dev,
                    res.sm.smCount, in.sm.smCount, in.sm.smCount - res.sm.smCount, reserve);
        } catch (const std::exception& e) {
            fprintf(stderr, "[flash] D3: FLASH_CP_SMRES=%d ignored on GPU%d: %s\n", reserve, dev, e.what());
            c = nullptr;
        }
    }
    made[{dev, reserve}] = c;
    return c;
}
void Worker::mkstream(cudaStream_t* s, unsigned flags, int prio) {
    if (gctx_) {
        CUstream cs;
        CU_GREEN(green_api().stream(&cs, static_cast<CUgreenCtx>(gctx_), flags, prio));
        *s = cs;
        comm_stream_sms(cs, gsms_);  // [fix201-arcap] (review L1: the all-reduce grid cap sees the partition)
    } else CUDA_CHECK(cudaStreamCreateWithPriority(s, flags, prio));
    mk_streams_.push_back(*s);  // [q4-i59] (release_failed_load)
}
// [q4cp-smres] the partition's streams (main + push) and the hand-off event, made with the worker (review M1: nothing
// lazy while serving); any failure leaves the worker without a partition (log line), never aborts
void Worker::cp_part_init() {
    if (!gpart_) return;
    CUstream a = nullptr, b = nullptr;
    cudaEvent_t ev = nullptr;
    const GreenApi& api = green_api();
    const bool ok = api.stream(&a, static_cast<CUgreenCtx>(gpart_), CU_STREAM_NON_BLOCKING, 0) == CUDA_SUCCESS &&
                    api.stream(&b, static_cast<CUgreenCtx>(gpart_), CU_STREAM_NON_BLOCKING, 0) == CUDA_SUCCESS &&
                    cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess;
    if (!ok) {
        (void)cudaGetLastError();
        fprintf(stderr, "[flash] D3: GPU%d: the partition's streams could not be made: the C worker keeps every SM (FLASH_CP_SMRES ignored)\n", dev_);
        gpart_ = nullptr;  // (the streams made, if any, stay unused)
        return;
    }
    st_part_ = a;
    cpst_part_ = b;
    if (CUdevResource r{}; api.ctx_res(static_cast<CUgreenCtx>(gpart_), &r, CU_DEV_RESOURCE_TYPE_SM) == CUDA_SUCCESS) {
        comm_stream_sms(a, (int)r.sm.smCount);  // [fix201-arcap] (review L1)
        comm_stream_sms(b, (int)r.sm.smCount);
    }
    part_ev_ = ev;
    st_main_ = st_;
    g_cp_part_live.store(true, std::memory_order_relaxed);
}
// moves the main stream (and the push stream) into / out of the partition. The event hand-off is a safety net
// (prefill_batch ends with a sync of st_ today); nothing here can throw: a failing call keeps the current streams.
void Worker::cp_part(bool on) {  // [q4cp-smres]
    on = on && gpart_ && st_part_;
    if (on == part_on_) return;
    if (cudaSetDevice(dev_) != cudaSuccess) { (void)cudaGetLastError(); return; }
    cudaStream_t to = on ? st_part_ : st_main_;
    if (cudaEventRecord(part_ev_, st_) != cudaSuccess || cudaStreamWaitEvent(to, part_ev_, 0) != cudaSuccess) { (void)cudaGetLastError(); return; }
    if (cpst_) {  // (review L6) k_cp_push into the partition too; ordered behind the old push stream's work
        if (!cpst_main_) cpst_main_ = cpst_;
        cudaStream_t pto = on ? cpst_part_ : cpst_main_;
        if (cudaEventRecord(part_ev_, cpst_) == cudaSuccess && cudaStreamWaitEvent(pto, part_ev_, 0) == cudaSuccess) cpst_ = pto;
        else (void)cudaGetLastError();
    }
    st_ = to;
    part_on_ = on;
}

// FLASH_NF_LAYERS=1: flag a layer whose residual rows hold a non-finite value (debug; one tiny kernel per layer)
__global__ void k_nf_rows(const float* __restrict__ r, size_t n, unsigned* __restrict__ flag) { QE_IDLE_PROBE_SITE;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        if (!isfinite(r[i])) { *flag = 1u; return; }
}
// [i73-sm120] FLASH_NF_SITES=1: first non-finite (layer, site) of the forward (rec[0] = code + 1 via CAS, rec[1] hits)
__global__ void k_nf_site(const void* __restrict__ p, size_t n, int kind, unsigned code, unsigned* __restrict__ rec) { QE_IDLE_PROBE_SITE;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const float v = kind == 0 ? reinterpret_cast<const float*>(p)[i]
                      : kind == 1 ? __bfloat162float(reinterpret_cast<const bf16*>(p)[i])
                                  : __half2float(reinterpret_cast<const __half*>(p)[i]);
        if (!isfinite(v)) { atomicCAS(rec, 0u, code + 1u); atomicAdd(rec + 1, 1u); return; }
    }
}
std::vector<Plan> make_plan(int ngpu, const std::vector<double>& wts) {
    // 1 rank: a pipeline stage (whole layers, make_stage_plans); TP: 2 to kMaxTp (4) ranks (the comm / exchange buffers
    // hold 4 ranks, k_idx_select gathers kMaxTp ranks' keys)
    if (ngpu < 1 || ngpu > kMaxTp || (int)wts.size() != ngpu)
        throw std::runtime_error("flash: 1 (pipeline stage), 2 to 4 tensor-parallel ranks and as many expert-group weights expected");
#ifdef QE_Q35
    // [qwen4-35b] 16 q heads / 32 value heads: 2 or 4 ranks split evenly; 3 ranks unevenly ([q35-tp3]: q 5 / 5 / 6, value
    // heads 10 / 11 / 11 with a key head shared at a boundary, the extra heads on the last ranks: qbeg / qown)
    static_assert(NQ % 4 == 0 && LNV % 4 == 0 && LNV % LNK == 0, "head splits over 2 cards");
#else
    static_assert(NQ % 6 == 0 && LNV % 6 == 0 && LNV % LNK == 0, "head splits over 2 and 3 cards");
#endif
    static_assert(NQ % 4 == 0 && LNV % 4 == 0 && (LNV / 4) % (LNV / LNK) == 0, "head splits over 4 cards (whole key heads per card)");
    // expert groups (e * NGRP + g, e = 0..NE with NE the shared expert; Flash-Next 5 groups / NE 512, QE_Q35 4 / 256)
    // spread by a largest-deficit interleave in proportion to the weights: consecutive groups of one expert land on
    // different cards (per-token balance)
    const int ng = (NE + 1) * NGRP;
    double tot = 0;
    for (double w : wts) tot += w;
    std::vector<int> card(ng), cnt(ngpu, 0);
    for (int k = 0; k < ng; k++) {
        int best = 0;
        double bd = -1e30;
        for (int c = 0; c < ngpu; c++) {
            const double d = wts[c] / tot * (k + 1) - cnt[c];
            if (d > bd + 1e-12) { bd = d; best = c; }
        }
        card[k] = best;
        cnt[best]++;
    }
    std::vector<Plan> v(ngpu);
    for (int r = 0; r < ngpu; r++) {
        Plan& p = v[r];
        p.rank = r;
        p.ngpu = ngpu;
        p.gcard = card;
        // DeltaNet: LNV / ngpu value heads, the key heads they use (3 value heads per key head; 3 cards: shared
        // key heads at the boundaries); QSA: NQ / ngpu q heads (gate / o_proj / combine)
#ifdef QE_Q35
        {
            auto beg = [ngpu](int n, int r) { const int b = n / ngpu, x = n % ngpu; return r * b + (r > ngpu - x ? r - (ngpu - x) : 0); };
            p.v0 = beg(LNV, r);
            p.v1 = beg(LNV, r + 1);
            p.k0 = p.v0 / (LNV / LNK);
            p.k1 = (p.v1 - 1) / (LNV / LNK) + 1;
            p.q0 = beg(NQ, r);
            p.q1 = beg(NQ, r + 1);
        }
#else
        p.v0 = r * (LNV / ngpu);
        p.v1 = (r + 1) * (LNV / ngpu);
        p.k0 = p.v0 / (LNV / LNK);
        p.k1 = (p.v1 - 1) / (LNV / LNK) + 1;
        p.q0 = r * (NQ / ngpu);
        p.q1 = (r + 1) * (NQ / ngpu);
#endif
        const int g = VOCAB / 128, a = g * r / ngpu, b = g * (r + 1) / ngpu;
        p.voc0 = a * 128;
        p.voc1 = b * 128;
        p.period = 512 * ngpu;
        p.own0 = 512 * r;
        p.own = 512;
    }
    return v;
}

static void pp_link_emul(size_t bytes, cudaStream_t st);
// FLASH_TEST_LINK_HOST=1 (test, with FLASH_TEST_LINK_GBPS): the host link is slowed too: the staging ring's expert copies
// wait for the emulated rate like the pipeline hop (zero-copy reads inside kernels cannot be slowed: reported, not
// emulated). Off by default: the earlier TP emulation rows (registry) slowed only the card-to-card exchanges.
static bool link_host_emul() {
    static const bool on = env_int("FLASH_TEST_LINK_HOST", 0) && env_double("FLASH_TEST_LINK_GBPS", 0.0) > 0;
    return on;
}
static_assert(flash_pp::kLayers == LAYERS && flash_pp::kPleLayer == PLE_LAYER && flash_pp::kRW == RW, "pp_plan.h model shape");
std::vector<Plan> make_stage_plans(const std::vector<int>& b, const std::vector<int>& tps) {
    const int n = (int)b.size() - 1;
    if (n < 1 || b.front() != 0 || b.back() != LAYERS)
        throw std::runtime_error("flash: pipeline stage bounds must start at 0 and end at the layer count");
    if (!tps.empty() && (int)tps.size() != n) throw std::runtime_error("flash: one rank count per pipeline stage expected");
    // PP x TP: one KV period for every stage (the server's pool regions are counted in periods): 512 x T positions with
    // T the TP group size; a 1-rank stage owns the whole period (own = period). Groups of two different sizes > 1 would
    // need another ownership layout: refused (review H2)
    int T = 1;
    for (int t : tps) T = std::max(T, t);
    for (int t : tps)
        if (t != 1 && t != T) throw std::runtime_error("flash: PP x TP stages must be TP groups of one size (or single cards)");
    std::vector<Plan> v;
    for (int s = 0; s < n; s++) {
        if (b[s + 1] <= b[s]) throw std::runtime_error("flash: every pipeline stage needs at least one layer");
        const int t = tps.empty() ? 1 : tps[s];
        // (PP x TP groups: equal expert-group weights; the desktop card's 176,160,176 is a 3-card TP-only default)
        for (const Plan& q : make_plan(t, std::vector<double>(t, 1.0))) {
            Plan p = q;
            p.l0 = b[s];
            p.l1 = b[s + 1];
            p.stage = s;
            p.nstage = n;
            p.wid = (int)v.size();
            if (t == 1 && T > 1) {
                p.period = 512 * T;
                p.own = p.period;
                p.own0 = 0;
            }
            v.push_back(p);
        }
    }
    return v;
}

std::vector<double> default_group_weights(int ngpu) {
    return std::vector<double>(std::max(ngpu, 1), 1.0);
}

int plan_groups(const Plan& p) {
    int n = 0;
    for (int c : p.gcard) n += c == p.rank;
    return n;
}

namespace {
const std::string P = "model.language_model.";

struct Scratch {  // device scratch for loading (freed after load)
    void* p = nullptr;
    size_t n = 0;
    void* get(size_t b) {
        if (b > n) {
            if (p) CUDA_CHECK(cudaFree(p));
            p = nullptr;
            n = 0;
            if (const cudaError_t r = cudaMalloc(&p, b); r == cudaErrorMemoryAllocation && g_load_oom_throw) {  // [q4-i59 M2] a D3 C worker: TP2 fallback
                (void)cudaGetLastError();
                p = nullptr;
                throw QeDevOom();
            } else if (r == cudaErrorMemoryAllocation) {  // [small-vram] a clear stop at load, as dalloc (was a CUDA_CHECK abort + core dump)
                (void)cudaGetLastError();
                size_t f = 0, t = 0;
                (void)cudaMemGetInfo(&f, &t);
                const int ns = std::clamp(max_seqs_env(), 1, kMaxSlots);
                fprintf(stderr, "[flash] out of device memory at load: %.1f MB of load scratch requested, %.1f MB free. The settings need "
                        "more VRAM than this card has: %sthe context (--max-ctx)%s\n",
                        b / 1048576.0, f / 1048576.0, ns > 1 ? "lower FLASH_MAX_SEQS, " : "", kv_ram_mode() ? "" : ", or use FLASH_KV=ram (KV in host RAM)");
                fflush(stderr);
                qe_load_oom_fallback();  // ([small-vram] small mode: restart one fit step lower, review M2)
                qe_load_oom_exit("out of device memory at load (load scratch)");
            } else {
                CUDA_CHECK(r);
            }
            n = b;
        }
        return p;
    }
    void release() {
        if (p) CUDA_CHECK(cudaFree(p));
        p = nullptr;
        n = 0;
    }
    // [q35-dfl-rev M2] at least b bytes without the fatal check (false: no memory; later get(<= n) never allocates)
    bool reserve(size_t b) {
        if (b <= n) return true;
        release();
        if (cudaMalloc(&p, b) != cudaSuccess) { (void)cudaGetLastError(); p = nullptr; return false; }
        n = b;
        return true;
    }
};
thread_local Scratch g_s1, g_s2, g_s3;
struct HostScratch {  // pinned host staging for loading (freed after load)
    char* p = nullptr;
    size_t n = 0;
    char* get(size_t b) {
        if (b > n) {
            if (p) CUDA_CHECK(cudaFreeHost(p));
            p = nullptr;  // ([small-fix] review L1: a failed alloc below must not leave the freed pointer to release())
            n = 0;
            CUDA_CHECK(cudaHostAlloc((void**)&p, b, cudaHostAllocPortable));
            n = b;
        }
        return p;
    }
    void release() {
        if (p) CUDA_CHECK(cudaFreeHost(p));
        p = nullptr;
        n = 0;
    }
};
thread_local HostScratch g_hs;
thread_local double g_tg = 0, g_tw = 0, g_tl = 0;  // load profile: gather, wait for the buffer, launches (s)
static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

const TensorInfo& T(const SafeTensors& st, const std::string& n) { return st.get(n); }

struct RowSel {
    std::string name;  // base name (without .weight_packed)
    int r0, r1;
};
}  // namespace
LoadDrop g_load_drop;  // load-time page cache of the layer files (engine.h)

void* Worker::dalloc_try(size_t bytes) {
    if (!bytes) return nullptr;  // ([small-vram] review L9: a zero-size buffer is no allocation, never an out-of-memory stop)
    void* p;
    if (const cudaError_t r = cudaMalloc(&p, bytes); r == cudaErrorMemoryAllocation) {
        (void)cudaGetLastError();
        return nullptr;
    } else {
        CUDA_CHECK(r);
    }
    // on the work stream + wait: a legacy-stream cudaMemset is asynchronous and does not order with the
    // non-blocking stream, so it could land after the repack kernels that fill the buffer
    CUDA_CHECK(cudaMemsetAsync(p, 0, bytes, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    wbytes_ += bytes;
    allocs_.push_back({p, bytes});
    return p;
}

void Worker::set_load_oom_throw(bool on) {
    g_load_oom_throw = on;
    qe_ws_oom_throw(on);  // [q4-i59 M2] the GEMM / DeltaNet workspace reservations of the same load (gemm.cu tl_reserve)
}
bool Worker::load_oom_throw_on() { return g_load_oom_throw; }

void* Worker::dalloc(size_t bytes) {
    if (!bytes) return nullptr;  // ([small-vram] review L9; readers of such buffers are count-gated)
    void* p = dalloc_try(bytes);
    // (FLASH_TEST_TP_LOAD_OOM=<GB>, test only: the armed auto fallback, #9, with that much on this card already)
    static const int test_oom_gb = env_int("FLASH_TEST_TP_LOAD_OOM", 0);
    if (test_oom_gb && !vready_ && wbytes_ >= test_oom_gb * 1e9 && qe_load_oom_fallback_armed()) { if (p) cudaFree(p); p = nullptr; }
    // [q4-i59] (FLASH_TEST_CP_LOAD_OOM=<MB>, test only: a D3 C worker runs out of memory at load once it holds that many MB,
    // the 2 x 16 GB case of issue #59 on larger cards)
    static const long long test_cp_oom_mb = env_ll("FLASH_TEST_CP_LOAD_OOM", 0);
    if (test_cp_oom_mb > 0 && g_load_oom_throw && p && (long long)wbytes_ >= (test_cp_oom_mb << 20)) {
        allocs_.pop_back();  // (review L4: undone as a real failure leaves it: not in allocs_, not counted)
        wbytes_ -= bytes;
        cudaFree(p);
        p = nullptr;
    }
    // serving (lazily sized buffers): the cached graphs first, then resident expert groups to host memory (in steps) until
    // the buffer fits or nothing more moves
    if (!p && vready_ && drop_all_graphs(nullptr) > 0) p = dalloc_try(bytes);
    for (int i = 0; !p && vready_ && i < 64; i++) {
        if (!vram_reclaim(bytes + ((size_t)64 << 20), "a buffer allocated while serving")) break;
        if (free_bytes() >= bytes) p = dalloc_try(bytes);
    }
    if (!p) dalloc_oom(bytes);
    return p;
}

// an allocation that does not fit: the message, then the load's stop (retry / fallback / exit 3) or, while serving, an abort
void Worker::dalloc_oom(size_t bytes) {
    // load time (weights, state, slots, KV pool, rings): the settings ask for more than the card holds
    const int ns = num_slots() ? num_slots() : std::clamp(max_seqs_env(), 1, kMaxSlots);
    char sl[160] = "";  // ([small-vram] review L7: the slot advice only with more than one slot)
    if (ns > 1) snprintf(sl, sizeof sl, "lower FLASH_MAX_SEQS (%d slots, ~103 MB of state per slot and card on 2 GPUs), ", ns);
    // [disk-tier-r5bfix] (review M2) set batch sizes size the prefill buffers: name them
    char pb[200] = "";
    if (!vready_ && (env_set("FLASH_PFB_BIG") || env_set("FLASH_PFB")))
        snprintf(pb, sizeof pb, "; FLASH_PFB / FLASH_PFB_BIG are set (prefill batches of %d rows, ~79 KB per row): lower them", pfbn_);
    fprintf(stderr, "[flash] GPU%d: out of device memory %s: %.1f MB requested, %.1f MB free, %.2f GB loaded so far. "
            "The settings need more VRAM than this card has: %sthe context (--max-ctx)%s; "
            "FLASH_EC_MARGIN_MB applies only to the expert cache%s\n", dev_, vready_ ? "while serving" : "at load", bytes / 1048576.0,
            free_bytes() / 1048576.0, wbytes_ / 1e9, sl, kv_ram_mode() ? "" : ", or use FLASH_KV=ram (KV in host RAM)", pb);
    if (!vready_) {  // at load: a clear stop (no abort, no core dump); the context fit before the load makes it rare
        fflush(stderr);
        if (g_load_oom_throw) throw QeDevOom();  // [q4-hogfix] a D3 C worker: the caller falls back to plain TP2
        qe_load_oom_fallback();  // (FLASH_PAR=auto on 4 cards picked tp: restart in pp, #9; [small-vram] one fit step lower)
        qe_load_oom_exit("out of device memory at load");
    }
    CHECK(false, "flash: out of device memory at load (see above)");
}

// FLASH_PFB_ALIAS (see engine.h al_*): one VA range = an own physical head of own_bytes (rounded up to the VMM
// granularity) + al_chunks chunks of al_gran_ bytes, created here and appended to al_pool_ (to_pool: a KV array, its
// tail) or taken from al_pool_ in order (a big-batch buffer, its rows past pfbn_mid_). Mapped read / write for this
// card and its P2P peers (the prefill exchanges write the peers' x / xh / R rows). nullptr if any VMM call fails.
char* Worker::vmm_map(size_t own_bytes, size_t al_chunks, bool to_pool) {
    const size_t g = al_gran_;
    const size_t head = (own_bytes + g - 1) / g * g, total = head + al_chunks * g;
    if (!to_pool && al_next_ + al_chunks > al_pool_.size()) return nullptr;
    CUdevice cd;
    if (cuDeviceGet(&cd, dev_) != CUDA_SUCCESS) return nullptr;
    CUmemAllocationProp pr = {};
    pr.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    pr.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    pr.location.id = cd;
    CUdeviceptr va = 0;
    if (cuMemAddressReserve(&va, total, g, 0, 0) != CUDA_SUCCESS) return nullptr;
    auto map1 = [&](size_t off, size_t sz, CUmemGenericAllocationHandle h) { return cuMemMap(va + off, sz, 0, h, 0) == CUDA_SUCCESS; };
    if (head) {
        CUmemGenericAllocationHandle h;
        if (cuMemCreate(&h, head, &pr, 0) != CUDA_SUCCESS) return nullptr;
        if (!map1(0, head, h)) return nullptr;
        cuMemRelease(h);  // the mapping keeps it
    }
    for (size_t i = 0; i < al_chunks; i++) {
        CUmemGenericAllocationHandle h;
        if (to_pool) {
            if (cuMemCreate(&h, g, &pr, 0) != CUDA_SUCCESS) return nullptr;
            al_pool_.push_back((unsigned long long)h);  // kept (not released): mapped again into a buffer
        } else {
            h = (CUmemGenericAllocationHandle)al_pool_[al_next_++];
        }
        if (!map1(head + i * g, g, h)) return nullptr;
    }
    std::vector<CUmemAccessDesc> ad(al_ndev_);
    for (int i = 0; i < al_ndev_; i++) {
        ad[i].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        ad[i].location.id = al_devs_[i];
        ad[i].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    }
    if (cuMemSetAccess(va, total, ad.data(), ad.size()) != CUDA_SUCCESS) return nullptr;
    void* p = (void*)(uintptr_t)va;
    CUDA_CHECK(cudaMemsetAsync(p, 0, total, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    wbytes_ += head + (to_pool ? al_chunks * g : 0);
    allocs_.push_back({p, total});
    {  // [q4-i59] its mappings (head, then the chunks)
        std::vector<size_t> segs;
        if (head) segs.push_back(head);
        segs.insert(segs.end(), al_chunks, g);
        vmm_ranges_.push_back({(uintptr_t)va, segs});
    }
    return (char*)p;
}

// KV rows of the pool in use for an absolute context end (the bound of ec_tick, KV in VRAM)
size_t Worker::kv_bound_rows(long long ctx_abs) const {
    static const int margin = env_int("FLASH_EC_MARGIN", 256);  // rows
    static const long long reserve = env_ll("FLASH_EC_RESERVE", 0);
    // [q4-d3-nan] no max_ctx_ clamp: ctx_abs is a pool position (region offset + context, or kv_top_), and the pool can hold
    // more than one context ([q35-kvauto], 2+ cards); clamped, a region above max_ctx_ rows was not counted, so the big-batch
    // tails (al_room) and the expert cache took rows that hold its KV (issues #60 / #62). srows_ bounds it.
    const long long c = std::max<long long>(ctx_abs, reserve);
    return (size_t)std::min<long long>(srows_, (c + p_.period - 1) / p_.period * p_.own + margin);
}
bool Worker::al_room(long long ctx_end) const {
    if (!al_arr_) return false;
    return kv_bound_rows(std::max<long long>(ctx_end, kv_top_)) * NKV * kv_hb() <= al_off_;
}

__global__ void k_csum(const uint32_t* p, size_t n, unsigned long long* out) { QE_IDLE_PROBE_SITE;
    unsigned long long s = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        s += (unsigned long long)p[i] * (1 + (i & 255));
    atomicAdd(out, s);
}
unsigned long long Worker::checksum(int first, int last) {
    CUDA_CHECK(cudaSetDevice(dev_));
    unsigned long long* d;
    CUDA_CHECK(cudaMalloc(&d, 8));
    CUDA_CHECK(cudaMemset(d, 0, 8));
    for (int i = first; i < last && i < (int)allocs_.size(); i++)
        k_csum<<<256, 256, 0, st_>>>((const uint32_t*)allocs_[i].first, allocs_[i].second / 4, d);
    unsigned long long h;
    CUDA_CHECK(cudaMemcpyAsync(&h, d, 8, cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    CUDA_CHECK(cudaFree(d));
    return h;
}

long long cp_ctx_of(long long ctx) { return std::min(ctx, std::max<long long>(8192, env_ll("FLASH_CP_MAX_CTX", 262144))); }
static double g_yarn_req = 0;
void set_yarn_factor(double f) { g_yarn_req = f; }
static double g_host_reg_plan = 0;
void set_host_reg_plan(double bytes) { g_host_reg_plan = bytes; }
// [q4-two-small-r2fix] (review L6) FLASH_TEST_VRAM_GB parsed once (test only; flash_pp::parse_vram_list)
static const flash_pp::VramList& test_vram_list() {
    static const flash_pp::VramList l = flash_pp::parse_vram_list(env_str("FLASH_TEST_VRAM_GB"));
    return l;
}
double test_vram_gb(int idx) { return flash_pp::vram_list_at(test_vram_list(), idx); }
bool test_vram_any() { return flash_pp::vram_list_any(test_vram_list()); }
void test_vram_log(const char* tag, FILE* f) {
    const flash_pp::VramList& l = test_vram_list();
    if (l.gb.empty()) return;
    std::string sz, bad;
    for (size_t i = 0; i < l.gb.size(); i++) {
        char b[48];
        if (l.gb[i] > 0) snprintf(b, sizeof b, "%s%g GiB", sz.empty() ? "" : ", ", l.gb[i]);
        else snprintf(b, sizeof b, "%sown size", sz.empty() ? "" : ", ");
        sz += b;
    }
    for (int k : l.bad) bad += (bad.empty() ? "" : ", ") + std::to_string(k);
    if (flash_pp::vram_list_any(l))
        fprintf(f, "%sFLASH_TEST_VRAM_GB=%s: test emulation of the card size for the small-VRAM rule (not for real use): %s%s\n", tag,
                env_str("FLASH_TEST_VRAM_GB"), sz.c_str(), l.gb.size() > 1 ? " (one per card in device order; the last for the cards past the list)" : "");
    if (!bad.empty())
        fprintf(f, "%sFLASH_TEST_VRAM_GB=%s: entr%s %s ignored (not a number > 0; comma-separated GiB per card)\n", tag, env_str("FLASH_TEST_VRAM_GB"),
                l.bad.size() > 1 ? "ies" : "y", bad.c_str());
}
static double g_host_link_gbps = 0;  // 0: not measured
static size_t pp_lend_want(int dev);  // [q4pp-lend] (below)
static bool pp_lend_res();
void set_host_link_gbps(double gbps) { g_host_link_gbps = gbps; }
double host_link_gbps() { return g_host_link_gbps; }
double probe_host_link(const std::vector<int>& devs) {
    const size_t n = (size_t)64 << 20;
    double lo = 0;
    void* h = nullptr;
    if (cudaHostAlloc(&h, n, cudaHostAllocPortable) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
    memset(h, 1, n);
    for (int d : devs) {
        void* p = nullptr;
        CUDA_CHECK(cudaSetDevice(d));
        if (cudaMalloc(&p, n) != cudaSuccess) { (void)cudaGetLastError(); continue; }
        cudaEvent_t a, b;
        CUDA_CHECK(cudaEventCreate(&a));
        CUDA_CHECK(cudaEventCreate(&b));
        CUDA_CHECK(cudaMemcpy(p, h, n, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaEventRecord(a, 0));
        for (int i = 0; i < 4; i++) CUDA_CHECK(cudaMemcpyAsync(p, h, n, cudaMemcpyHostToDevice, 0));
        CUDA_CHECK(cudaEventRecord(b, 0));
        CUDA_CHECK(cudaEventSynchronize(b));
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
        const double g = ms > 0 ? 4.0 * n / (ms * 1e6) : 0;
        lo = lo > 0 ? std::min(lo, g) : g;
        CUDA_CHECK(cudaEventDestroy(a));
        CUDA_CHECK(cudaEventDestroy(b));
        CUDA_CHECK(cudaFree(p));
    }
    cudaFreeHost(h);
    if (env_int("FLASH_TEST_LINK_HOST", 0) && env_double("FLASH_TEST_LINK_GBPS", 0.0) > 0)
        lo = std::min(lo > 0 ? lo : 1e9, env_double("FLASH_TEST_LINK_GBPS", 0.0));
    return lo;
}

// Simultaneous all-GPU H2D PCIe bandwidth probe: detects shared root-complex / NBIO bottlenecks (e.g. two cards
// sharing one x16 uplink at ~13 GB/s each while solo cards get ~25 GB/s) that serial probe_host_link misses.
// All GPUs sustain continuous H2D traffic through a shared overlap window so fast cards never finish early and
// leave slower cards measuring an uncontended tail.
std::vector<double> probe_host_links_concurrent(const std::vector<int>& devs) {
    const int n = (int)devs.size();
    std::vector<double> bw(n, 0.0);
    if (n <= 0) return bw;
    int prev = 0;
    (void)cudaGetDevice(&prev);
    constexpr size_t kBytes = (size_t)32 << 20;
    std::atomic<int> ready{0}, meas_done{0};
    std::atomic<bool> abort_flag{false};
    std::atomic<long long> t_start_ns{0};
    auto now_ns = []() -> long long {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    };
    std::vector<std::thread> th;
    th.reserve(n);
    for (int r = 0; r < n; r++) {
        th.emplace_back([&, r] {
            if (cudaSetDevice(devs[r]) != cudaSuccess) {
                (void)cudaGetLastError();
                abort_flag.store(true);
                ready.fetch_add(1);
                meas_done.fetch_add(1);
                return;
            }
            void *h = nullptr, *d = nullptr;
            cudaStream_t st = nullptr;
            bool ok = cudaHostAlloc(&h, kBytes, cudaHostAllocPortable) == cudaSuccess &&
                      cudaMalloc(&d, kBytes) == cudaSuccess &&
                      cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess;
            if (ok) {
                memset(h, 1, kBytes);
                ok = cudaMemcpyAsync(d, h, kBytes, cudaMemcpyHostToDevice, st) == cudaSuccess &&
                     cudaStreamSynchronize(st) == cudaSuccess;
            }
            if (!ok) {
                (void)cudaGetLastError();
                abort_flag.store(true);
            }
            if (ready.fetch_add(1) + 1 == n) t_start_ns.store(now_ns(), std::memory_order_release);
            while (t_start_ns.load(std::memory_order_acquire) == 0) std::this_thread::yield();
            if (ok && !abort_flag.load()) {
                const long long t0 = t_start_ns.load(std::memory_order_relaxed);
                const long long t_warm = t0 + 40'000'000LL;   // 40 ms overlap warmup
                const long long t_end  = t0 + 180'000'000LL;  // 140 ms true all-GPU contention window
                long long m0 = 0, m1 = 0;
                int copies = 0;
                bool counted_done = false;
                while (true) {
                    const long long tb = now_ns();
                    if (cudaMemcpyAsync(d, h, kBytes, cudaMemcpyHostToDevice, st) != cudaSuccess ||
                        cudaStreamSynchronize(st) != cudaSuccess) {
                        (void)cudaGetLastError();
                        break;
                    }
                    const long long te = now_ns();
                    if (tb >= t_warm && !counted_done) {
                        if (copies == 0) m0 = tb;
                        copies++;
                        m1 = te;
                    }
                    if (!counted_done && te >= t_end) {
                        counted_done = true;
                        meas_done.fetch_add(1);
                    }
                    if (counted_done && (meas_done.load() >= n || te >= t_end + 80'000'000LL)) break;
                }
                if (!counted_done) meas_done.fetch_add(1);
                if (copies >= 2 && m1 > m0) bw[r] = (double)copies * (double)kBytes / (double)(m1 - m0);
            } else {
                meas_done.fetch_add(1);
            }
            if (st) cudaStreamDestroy(st);
            if (d) cudaFree(d);
            if (h) cudaFreeHost(h);
            (void)cudaGetLastError();
        });
    }
    for (auto& t : th) t.join();
    (void)cudaSetDevice(prev);
    return bw;
}

static std::mutex g_pcie_bw_mu;
static std::vector<double> g_pcie_bw_conc;
void set_pcie_bw_conc(const std::vector<double>& bw) {
    std::lock_guard<std::mutex> lk(g_pcie_bw_mu);
    g_pcie_bw_conc = bw;
}
std::vector<double> pcie_bw_conc() {
    std::lock_guard<std::mutex> lk(g_pcie_bw_mu);
    return g_pcie_bw_conc;
}

// Compute equilibrium expert-group weights when concurrent H2D PCIe links and/or free VRAM capacities are
// asymmetric (FLASH_PCIE_BAL=1). Equalizes cold-miss PCIe latency while keeping every card's VRAM filled on
// heterogeneous mixed-VRAM or desktop-GPU rigs. Exact no-op on symmetric equal-VRAM rigs.
std::vector<double> pcie_balanced_weights(const std::vector<int>& devs, const std::vector<double>& bw_conc,
                                          int max_ctx, WeightFormat fmt) {
    set_pcie_bw_conc(bw_conc);
    const int ng = (int)devs.size();
    const std::vector<double> def = default_group_weights(ng);
    if (!pcie_bal_on() || ng < 2 || ng > kMaxTp || (int)bw_conc.size() != ng) return def;
    int prev = 0;
    (void)cudaGetDevice(&prev);
    const double gb = weight_group_bytes(fmt);
    const double n_tot = (double)LAYERS * NE * NGRP;
    // Fixed non-EC VRAM per card (dense weights + MTP experts + active KV/indexer + staging ring0 + buffers/margin)
    const double dense_b = (fmt == WeightFormat::Int8 ? 2.4e9 : 2.1e9) * (4.0 / std::max(2, ng)) * 0.55 + 1.1e9;
    const double mtp_b = (double)(NE + 1) * NGRP / ng * gb;
    const double kv_act_b = kv_ram_mode()
        ? (double)kv_cache_dec_blocks(16384) * IDX_R * kv_ram_tok_bytes() +
              (double)std::min<long long>(max_ctx, std::max<long long>(max_ctx, kv_ram_tokens())) * 0.25 *
                  KV_LAYERS * IDX_HD * 2 / IDX_R / ng
        : (double)max_ctx * 0.5 * (kv_ram_tok_bytes() + (double)KV_LAYERS * IDX_HD * 2 / IDX_R) / ng;
    const double fixed_b = dense_b + mtp_b + kv_act_b + 2.7e9;
    std::vector<double> free_b(ng, 0.0);
    for (int r = 0; r < ng; r++) {
        size_t fr = 0, tot = 0;
        if (cudaSetDevice(devs[r]) == cudaSuccess && cudaMemGetInfo(&fr, &tot) == cudaSuccess)
            free_b[r] = (double)fr;
        else
            (void)cudaGetLastError();
    }
    (void)cudaSetDevice(prev);
    const double thresh = std::max(1.05, env_double("FLASH_PCIE_BAL_THRESH", 1.20));
    const double alpha = std::clamp(env_double("FLASH_PCIE_BAL_ALPHA", 0.25), 0.1, 1.5);
    const double vram_thresh = std::max(1.05, env_double("FLASH_VRAM_BAL_THRESH", 1.15));
    const BalanceResult br = qfn_compute_balanced_weights(bw_conc, free_b, fixed_b, gb, n_tot, thresh, alpha, vram_thresh);
    if (!br.applied) return def;
    std::string bstr, wstr;
    char buf[96];
    for (int r = 0; r < ng; r++) {
        snprintf(buf, sizeof buf, "%sGPU%d %.1f GB/s (%.1f GiB free)", r ? ", " : "", devs[r], bw_conc[r], free_b[r] / 1073741824.0);
        bstr += buf;
        snprintf(buf, sizeof buf, "%s%.3f", r ? "," : "", br.weights[r]);
        wstr += buf;
    }
    fprintf(stderr, "[flash] heterogeneous GPU balance (%s%s%s): %s -> expert split %s (FLASH_PCIE_BAL=0: equal)\n",
            br.pcie_asym ? "PCIe" : "", (br.pcie_asym && br.vram_asym) ? "+" : "", br.vram_asym ? "VRAM" : "",
            bstr.c_str(), wstr.c_str());
    return br.weights;
}
double yarn_factor() {
    const double f = env_set("FLASH_YARN") ? env_double("FLASH_YARN", 0) : g_yarn_req;
    return f > 1 ? f : 0;
}
// YaRN inverse frequencies of the 32 rotary pairs (rotary dim 64 = 256 x 0.25, theta 1e7, original context MODEL_CTX:
// 262,144 Flash-Next, 1,048,576 Qwen4 ([q35-ctx-1m] review L2), beta_fast 32 / beta_slow 1, the defaults of the family's
// YaRN) and the attention factor 0.1 ln(factor) + 1
static YarnTab yarn_table(double factor) {
    YarnTab t;
    if (factor <= 1) return t;
    const double dim = ROT, base = THETA, orig = MODEL_CTX;
    auto corr = [&](double nrot) { return dim * std::log(orig / (nrot * 2 * M_PI)) / (2 * std::log(base)); };
    double lo = std::max(0.0, std::floor(corr(32))), hi = std::min(dim - 1, std::ceil(corr(1)));
    if (lo == hi) hi += 0.001;
    for (int i = 0; i < ROT / 2; i++) {
        const float pf = (float)std::pow(base, (double)(2 * i) / dim);
        const float ext = 1.f / pf, itp = 1.f / ((float)factor * pf);
        const float ramp = (float)std::min(1.0, std::max(0.0, (i - lo) / (hi - lo)));
        const float ef = 1.f - ramp;  // extrapolation weight: 1 for the high-frequency pairs
        t.inv[i] = itp * (1.f - ef) + ext * ef;
    }
    t.m = (float)(0.1 * std::log(factor) + 1.0);
    t.on = 1;
    return t;
}

// the cards of the workers made so far, one entry per worker (the first on a card owns its per-card registrations);
// [small-fix] a released small-VRAM TP rank takes its entry back (release_failed_load(true)), so the next one is first
static std::mutex& card_workers_mu() { static std::mutex* m = new std::mutex; return *m; }
static std::vector<int>& card_workers() { static auto* v = new std::vector<int>; return *v; }
// the workers of each card in the GEMM out-of-memory hook's list (load_deferred_groups); [small-fix] (review L9) a released
// small-VRAM TP rank leaves it
static std::mutex& gemm_hook_mu() { static std::mutex* m = new std::mutex; return *m; }
static std::map<int, std::vector<Worker*>>& gemm_hook_card() { static auto* v = new std::map<int, std::vector<Worker*>>; return *v; }
Worker::Worker(const Plan& p, int device, const Comm& comm, int max_ctx, WeightFormat format)
    : p_(p), dev_(device), max_ctx_(max_ctx), comm_(comm), format_(format) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaMemcpyToSymbol(c_grp_bytes, &g_grp_bytes, sizeof(size_t)));
    gctx_ = green_ctx_for(dev_, &gsms_);  // (TP ranks sharing this card: its SM share; else null)
    if (!gctx_ && s_cp_res > 0) gpart_ = cp_green_ctx(dev_, s_cp_res);  // [q4cp-smres] (D3 C workers; gsms_ stays 0)
    mkstream(&st_, cudaStreamNonBlocking, p_.ngpu > 1 ? s_tp_st_prio : 0);  // [q4cp-prio] (TP ranks only; 0 unless D3 sets it)
    cp_part_init();  // [q4cp-smres]
    if (const double yf = yarn_factor(); yf > 0) {
        const YarnTab yt = yarn_table(yf);
        CUDA_CHECK(cudaMemcpyToSymbol(g_yarn, &yt, sizeof yt));
        if (p_.rank == 0)
            fprintf(stderr, "[flash] YaRN RoPE: factor %.3f (original %d), attention factor %.4f, context %d\n", yf, MODEL_CTX, yt.m, max_ctx_);
    } else if (max_ctx_ > NATIVE_CTX && env_int("FLASH_ROPE_ACC", 1)) {
        // [q35-ctx-1m] review M1: a native context above 262,144 (Qwen4, up to 1M): the RoPE inverse frequencies from a
        // double table and the angle's sin / cos reduced in double (the YaRN path with factor 1): the fast-math
        // powf / sincosf lose phase at these positions. Contexts <= 262,144 keep the plain path (bit-identical).
        // FLASH_ROPE_ACC=0: the plain path at every context
        YarnTab t;
        for (int i = 0; i < ROT / 2; i++) t.inv[i] = (float)std::pow((double)THETA, -2.0 * i / ROT);
        t.m = 1.f;
        t.on = 1;
        CUDA_CHECK(cudaMemcpyToSymbol(g_yarn, &t, sizeof t));
        if (p_.rank == 0) fprintf(stderr, "[flash] RoPE: context %d > 262144: frequencies and sin / cos in double (FLASH_ROPE_ACC=0: off)\n", max_ctx_);
    } else if (g_small_card()) {  // [small-fix] (review L8) the plain path: the table of an earlier worker of this process (a
        // small-VRAM retry from a larger context) must not stay on. Small mode only (one worker per card, no D3; [q4-two-small-r1]
        // TP2 ranks set their own cards): elsewhere a D3 C worker with a shorter context shares the TP rank's card and must keep its table
        YarnTab t{};
        t.on = 0;
        CUDA_CHECK(cudaMemcpyToSymbol(g_yarn, &t, sizeof t));
    }
    CHECK(max_ctx_ <= MODEL_CTX || kv_ram_mode(), "flash: a context of %d (> %d) needs FLASH_KV=ram", max_ctx_, MODEL_CTX);
    if (const int em = env_int("FLASH_KV4_EMU", 0)) {  // quality gate only ([qfn-kv4-gate]; builds with -DQE_KV4_EMU=1)
#if QE_KV4_EMU
        CUDA_CHECK(cudaMemcpyToSymbol(g_kv4emu, &em, sizeof em));
        if (p_.rank == 0) fprintf(stderr, "[flash] FLASH_KV4_EMU=%d: K / V rows rounded through 4 bits at the write (gate only)\n", em);
#else
        if (p_.rank == 0) fprintf(stderr, "[flash] FLASH_KV4_EMU=%d ignored: the emulation needs a build with -DQE_KV4_EMU=1 (gate only)\n", em);
#endif
    }
    qsa_a_ = env_int("FLASH_QSA_A", 0);
    kv4_ = kv4_mode();
    kv_i8_ = kv_int8_for(format_);
    if (kv_i8_ && p_.rank == 0)
        fprintf(stderr, "[flash] KV cache: symmetric per-head INT8 (256 int8 bytes + float scale, 1,040 B/tok/QSA-layer; zero FP8/FP4; FLASH_KV_FMT=fp8 overrides)\n");
    // FLASH_QX_LOCAL (slow-link prefill): every card also holds the q rows of the other cards' heads (2 cards ~8 MB,
    // 3 cards ~10.5 MB per QSA layer) and computes their prefill q from its x rows (gathered anyway) instead of
    // receiving them: the q exchange (6 / 8 KB per token and QSA layer) is gone. Same W8 rows, same row GEMM, same fp16
    // format in the receive slot: bit-identical. Default: on with copy-engine transfers (FLASH_COMM=ce or auto -> CE)
    {
        // (host staging, no peer access: on too, the q exchange's D2H -> flags -> H2D round trip per chunk is gone)
        const int e = env_set("FLASH_QX_LOCAL") ? env_int("FLASH_QX_LOCAL", 0) : (comm_.xfer == kXferCE || comm_.xfer == kXferHost ? 1 : 0);
        qx_on_ = e && p_.ngpu > 1 && !qsa_a_ && NQ % p_.ngpu == 0;  // ([q35-tp3] uneven q split: the exchange)
    }
    // MoE input quantized + routed on the owner (see k_agq_pack); off with the debug paths that read the MoE input rows
    agq_on_ = p_.ngpu > 1 && env_int("FLASH_ROUTER8", 1) &&
              !env_str("FLASH_STATS") && !(env_int("FLASH_PFX", 0) & 2) && !env_int("FLASH_DBGHASH", 0) &&
              !env_int("FLASH_DBG_XQCHK", 0) && !env_int("FLASH_DBG_GU2X", 0);
    {  // per-card registrations (collective watchdog identity, the GEMM out-of-memory hook in load_deferred_groups) belong
       // to the first worker on the card: a pipeline stage next to a TP rank (FLASH_PAR=pp_prefill) leaves them to it;
       // stages register with their stage index as the rank (distinct cards in FLASH_PAR=pp)
        std::lock_guard<std::mutex> lk(card_workers_mu());
        std::vector<int>& devs = card_workers();
        dev_first_ = std::find(devs.begin(), devs.end(), dev_) == devs.end();
        devs.push_back(dev_);
    }
    // collective watchdog (budget QE_COLL_TIMEOUT_MS; uninitialized it trips on long waits)
    wdid_ = p_.pp() ? (p_.wid >= 0 ? p_.wid : p_.stage) : p_.rank;  // (pipelines: the worker index)
    // [wd-cp-id] the watchdog's device-side identity is per card (one __device__ record per module and device): only the
    // card's first worker sets it. A D3 C worker (not p_.pp(), rank 0, created after the TP ranks) used to re-run
    // qe_wd_init(0, its card): on the second card TP rank 1's waits were then recorded and reported as rank 0, over TP
    // rank 0's record ([q4-i59] review L1). Now k_cp_wait (its own site, kWdCpX) records as rank 2 + the card's TP rank
    // (qe_wd_cp_alias), and its breadcrumbs / streams go to slot kWdCrumbCp + card index instead of the TP rank's slot 0
    if (!p_.pp() && !dev_first_) wdid_ = kWdCrumbCp + (dev_ & 7);
    if (dev_first_) qe_wd_init(wdid_, dev_);
    else if (!p_.pp()) qe_wd_cp_alias(dev_);
    qe_wd_stream(wdid_, dev_, (void*)st_);
    gemv_workspace_init();
#ifdef QE_Q35
    // [q35-w8v] TP shapes of the GDN in_proj / QSA qkv (K 2048, 256..512 tiles: 384 / 320 on TP2) on one physical warp
    // per tile (bit-identical K split; microbench m = 3: 18.86 -> 17.18 / 16.43 -> 15.37 us); 1-card shapes (768 / 576
    // tiles) measured slower that way and keep gemv_w8_kernel. FLASH_W8V=0: off
    if (env_int("FLASH_W8V", 0)) gemv_w8v_set(1, 1, 256, 512);  // engine 5.21 -> 5.24 ms: default off
#endif
    CUDA_CHECK(cudaFuncSetAttribute(k_qsa_attn_tc<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)TA_SMEM));
    CUDA_CHECK(cudaFuncSetAttribute(k_qsa_attn_tc<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)TA_SMEM));
    CUDA_CHECK(cudaFuncSetAttribute(k_qsa_attn_tc2<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)TB_SMEM));
    CUDA_CHECK(cudaFuncSetAttribute(k_qsa_attn_tc2<2, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)TB_SMEM));
    CUDA_CHECK(cudaFuncSetAttribute(k_qsa_attn_tc2<2, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)TB_SMEM));
    CUDA_CHECK(cudaFuncSetAttribute(k_qsa_attn_tc2<2, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)TB_SMEM));
    CUDA_CHECK(cudaFuncSetAttribute(k_qsa_attn_tc2<2, false, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)TB_SMEM));
    CUDA_CHECK(cudaFuncSetAttribute(k_qsa_attn_tc2<2, true, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)TB_SMEM));
    ::dn_chunk_init();
    ctr_.seq = (unsigned*)dalloc(4);
    ctr_.done = (unsigned*)dalloc(8);
    ctr_.go = (unsigned*)dalloc(4);
    ctr_.bar = (unsigned*)dalloc(8);
    ctr_.ss = (float*)dalloc(kCommBlocks * kMaxBatchRows * 4);
    ctr_.epoch = (unsigned*)dalloc(4);
    comm_bind_ll_scrub(ctr_, comm_, p_.rank);
    ctr_.ready = (unsigned*)dalloc(4096 * 4);
    CUDA_CHECK(cudaFuncSetAttribute(k_dn_rec, cudaFuncAttributeMaxDynamicSharedMemorySize, (128 * 128 + 256) * 4));
}

// test hook FLASH_TEST_VRAM_HOG_MB=n: after load every card allocates all its free memory but n MB and keeps it (a
// card the graphs have already filled, deterministically: what is left for lazy growth, instantiates, launches)
void Worker::test_hog(long long keep_mb) {
    CUDA_CHECK(cudaSetDevice(dev_));
    const size_t keep = (size_t)keep_mb << 20;
    size_t got = 0;
    for (size_t step : {(size_t)256 << 20, (size_t)16 << 20, (size_t)1 << 20}) {
        while (free_bytes() > keep + step) {
            void* p = nullptr;
            if (cudaMalloc(&p, step) != cudaSuccess) {
                (void)cudaGetLastError();
                break;
            }
            hog_.push_back(p);
            got += step;
        }
    }
    size_t stk = 0;
    CUDA_CHECK(cudaDeviceGetLimit(&stk, cudaLimitStackSize));
    fprintf(stderr, "[flash] GPU%d: FLASH_TEST_VRAM_HOG_MB=%lld: %.0f MB taken, %.1f MB left free (stack limit %zu B)\n",
            dev_, keep_mb, got / 1048576.0, free_bytes() / 1048576.0, stk);
}

size_t Worker::free_bytes() const {
    CUDA_CHECK(cudaSetDevice(dev_));
    size_t f, t;
    CUDA_CHECK(cudaMemGetInfo(&f, &t));
    return f;
}

