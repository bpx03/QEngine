// Qwen3.8-Flash-Next worker: loading of one card's slice and the decode forward (see flash.h).
#include <cstdarg>
#include "../env.h"
#include "../idle_probe.cuh"  // [q35-idle] QE_IDLE_PROBE_SITE (empty unless QE_IDLE_PROBE)
#include "../qe_log.h"
#include "../drv_gate.h"
#define QE_FLASH_DEV_TU  // [q35-int6-rev L4] the one TU whose c_grp_bytes is set (flash.h)
#include "flash.h"
#include "slot_down.h"
#include "pp_plan.h"
#include "../slot_policy.h"
#include "../lk_budget.h"
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cerrno>
#include <atomic>
#include <new>
#include <cstring>
#include "flash_kernels.cuh"
#include "flash_pfq.cuh"
#include "../kernels/watchdog.cuh"
#include "../gpu_diag.h"
#include "../host_mem.h"
#include "../host_pressure.h"
#include <unistd.h>
#include "../kernels/ops.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <sstream>
#include <thread>
#include <mutex>
#include <chrono>
#include <functional>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <dirent.h>
#include <deque>
#include <memory>
#include <condition_variable>
#include <cuda.h>
#include <fcntl.h>
#include <unistd.h>
#include "../disk_tier.h"       // [disk-tier-r3] tier margin / floor
#include "../disk_tier_file.h"  // [disk-tier-r2] the group file
#include "../disk_tier_ram.h"   // [disk-tier-r3] the RAM tier's bookkeeping
#include "../disk_tier_gate.h"  // [disk-tier-r23fix] the gate's host side
#include "../disk_tier_io.h"    // [disk-tier-r23fix] the group file's reader pool
#include "../disk_tier_hint.h"
#include "ec_seed.h"  // [qfn2-ecdecay-p2p] expert-cache prior seeds  // [disk-tier-r4] reads ahead of the gates (lookahead, prefill ahead)
#include "../disk_tier_stage.h" // [disk-tier-r45fix] the staging ring request (state machine)
#include "../ngram_rowcache.h"  // [disk-tier-r4] n-gram rows of the disk tier
#include "../cold_groups.h"     // [disk-tier-r45fix] a layer's group map + cold list
#include <random>
#include <sys/file.h>

// CUDA module loading EAGER, set when the library / flash_run is loaded (before the first CUDA call). With lazy loading
// the first launch of a kernel loads its module, and in the eager first batch of a graph key that load can wait while
// the device spins on a peer's flags whose card waits for this one: FLASH_COMM=ce + pfsel deadlocked 2 of 2 runs at the
// base, 0 of 8 with EAGER (qfn_ce_eager_2026-10-27). A value set by the user is kept (CUDA_MODULE_LOADING=LAZY: off).
//
// The only environment write of this engine, here because no engine thread exists yet (the server keeps numpy's OpenBLAS
// pool from starting before this: server/app.py): setenv may realloc environ and a getenv on another thread then walks
// freed memory (issue #11). Any other setting is a variable. When CUDA is already up (torch for --vision), the write comes
// too late to change anything and other threads exist: skipped, the engine loads its kernels itself (preload_kernels).
//
// The GEMM autotuner picks per process by timing (choices and so the rounding differ between processes); the cost model's
// choice is as fast for the flash shapes (text 928 prefill 169.6 vs 169.7 ms) and the same in every process: off unless
// QE_GEMM_TUNE is set explicitly.
__attribute__((constructor)) static void qe_process_env() {
    int nd = 0;  // the driver API does not start CUDA: NOT_INITIALIZED until someone has
    if (!env_set("CUDA_MODULE_LOADING") && cuDeviceGetCount(&nd) == CUDA_ERROR_NOT_INITIALIZED)
        setenv("CUDA_MODULE_LOADING", "EAGER", 1);  // empty = unset (env.h)
    gemm_tune_default(false);
}
#ifdef _WIN32
// [win] MSVC has no constructor attribute: a static initializer of this translation unit runs it at load the same way
static const int qe_process_env_init = (qe_process_env(), 0);
#endif

namespace flash {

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
static cudaError_t host_register_wait(void* p, size_t n, unsigned flags, const char* what) {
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
    // killer would end the process: a clear stop instead (host_mem.h: MemAvailable; of the other load threads' pins in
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
    numa_place(p, cap, numa);  // before the first touch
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
    // killer would end the process: a clear stop instead (host_mem.h: MemAvailable; of the other load threads' pins in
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
    numa_place(p, cap, numa);  // before the first touch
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
static const int g_rows_min = env_int("FLASH_ROWS_GEMV", DECM + 1);  // 0: off ([scale-m64] the row GEMMs above the decode kernels)
static void gemv_w16_rows(const W16& w, const bf16* x, int ldx, float* y, int ldy, int m, cudaStream_t st, int ksplit = 1,
                          size_t ystride = 0) {
    if (g_rows_min > 0 && m >= g_rows_min && ksplit == 1) {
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
    if (g_rows_min > 0 && m >= g_rows_min) {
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
static void prefill_launch_check(cudaError_t e, const char* expr, const char* file, int line, int ngpu) {
    if (e == cudaSuccess) return;
    fprintf(stderr, "[prefill-cuda] %s:%d ngpu=%d after %s: %s\n", file, line, ngpu, expr, cudaGetErrorString(e));
    fflush(stderr);
    abort();
}
#define PREFILL_LAUNCH_CHECK(expr, ngpu) prefill_launch_check(cudaGetLastError(), expr, __FILE__, __LINE__, ngpu)
#define PREFILL_CUDA_CHECK(expr, ngpu) do { cudaError_t e_ = (expr); if (e_ != cudaSuccess) { \
    fprintf(stderr, "[prefill-cuda] %s:%d ngpu=%d %s: %s\n", __FILE__, __LINE__, ngpu, #expr, cudaGetErrorString(e_)); \
    fflush(stderr); abort(); } } while (0)

static const bool g_kchk = env_int("FLASH_KCHK", 0);
#define KCHK(name) do { if (g_kchk) { cudaError_t e_ = cudaDeviceSynchronize(); if (e_ != cudaSuccess) { fprintf(stderr, "kernel %s: %s\n", name, cudaGetErrorString(e_)); exit(1); } } } while (0)
// (the prefill-path launch check, Worker scope: p_.ngpu is the ngpu argument the message prints)
#define PCHK(expr) PREFILL_LAUNCH_CHECK(expr, p_.ngpu)

// First observation on this host thread, not necessarily the source of an asynchronous error.
static void pf_peek(int stage, int rank, int layer, const char* boundary) {
    const cudaError_t e = cudaPeekAtLastError();
    if (e == cudaSuccess) return;
    fprintf(stderr, "[FLASH_KCHK] stage=%d rank=%d layer=%d first observed at %s: %s (%d)\n",
            stage, rank, layer, boundary, cudaGetErrorName(e), (int)e);
    exit(1);
}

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
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float v = kind == 0 ? reinterpret_cast<const float*>(p)[i]
                      : kind == 1 ? __bfloat162float(reinterpret_cast<const bf16*>(p)[i])
                                  : __half2float(reinterpret_cast<const __half*>(p)[i]);
        if (!isfinite(v)) { atomicCAS(rec, 0u, code + 1u); atomicAdd(rec + 1, 1u); return; }
    }
}
// make_plan / plan_groups live in plan.cu (the same translation unit a CPU-only ctest target links)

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
    if (ngpu == 3) return {176, 160, 176};
    return std::vector<double>(std::max(ngpu, 1), 1.0);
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
LoadDrop g_load_drop;  // load-time page cache of the layer files (flash.h)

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

// FLASH_PFB_ALIAS (see flash.h al_*): one VA range = an own physical head of own_bytes (rounded up to the VMM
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
Worker::Worker(const Plan& p, int device, const Comm& comm, int max_ctx) : p_(p), dev_(device), max_ctx_(max_ctx), comm_(comm) {
    CUDA_CHECK(cudaSetDevice(dev_));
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
    if (env_int("FLASH_FZAR", 0) == 3) {  // [q35-arl] producer block counter (allocated before any graph capture)
        arl_cnt_ = (unsigned*)dalloc(64);
        CUDA_CHECK(cudaMemset(arl_cnt_, 0, 64));
    }
    if (env_int("FLASH_FZAR", 0) == 4) {  // [q35-ear] producer counter + AR arrivals, the AR's side stream and events
        ear_cnt_ = (unsigned*)dalloc(64);
        CUDA_CHECK(cudaMemset(ear_cnt_, 0, 64));
        CUDA_CHECK(cudaStreamCreateWithFlags(&ear_st_, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&ear_e0_, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ear_e1_, cudaEventDisableTiming));
    }
#ifdef QE_Q35
    // [q35-w8v] TP shapes of the GDN in_proj / QSA qkv (K 2048, 256..512 tiles: 384 / 320 on TP2) on one physical warp
    // per tile (bit-identical K split; microbench m = 3: 18.86 -> 17.18 / 16.43 -> 15.37 us); 1-card shapes (768 / 576
    // tiles) measured slower that way and keep gemv_w8_kernel. FLASH_W8V=0: off
    if (env_int("FLASH_W8V", 0)) gemv_w8v_set(1, 1, 256, 512);  // engine 5.21 -> 5.24 ms: default off
#endif
    CUDA_CHECK(cudaFuncSetAttribute(k_qsa_attn_tc, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)TA_SMEM));
    CUDA_CHECK(cudaFuncSetAttribute(k_qsa_attn_tc2<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)TB_SMEM));
    CUDA_CHECK(cudaFuncSetAttribute(k_qsa_attn_tc2<2, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)TB_SMEM));
    CUDA_CHECK(cudaFuncSetAttribute(k_qsa_attn_tc2<2, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)TB_SMEM));
    CUDA_CHECK(cudaFuncSetAttribute(k_qsa_attn_tc2<2, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)TB_SMEM));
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

// ---------------------------------------------------------------- loaders (host -> device)
namespace {
// rows of compressed-tensors INT4 matrices (weight_packed int32 [N][K/8], weight_scale 16-bit [N][K/128]), K columns
// [c0, c1) (multiple of 128), stacked; GLU: rows are [gate i][up i] halves to interleave per 16-row tile
W4 load_w4(const SafeTensors& st, const std::vector<RowSel>& rows, int c0, int c1, bool glu, Worker* w,
           void* (Worker::*alloc)(size_t), cudaStream_t s) {
    const TensorInfo& t0 = T(st, rows[0].name + ".weight_packed");
    const int K = (int)t0.shape[1] * 8;
    if (c1 < 0) { c0 = 0; c1 = K; }
    const int kl = c1 - c0;
    int n = 0;
    for (auto& r : rows) n += r.r1 - r.r0;
    CHECK(n % 16 == 0 && kl % 128 == 0 && c0 % 128 == 0, "w4 %s n=%d k=%d", rows[0].name.c_str(), n, kl);
    std::vector<int32_t> hq((size_t)n * kl / 8);
    std::vector<uint16_t> hs((size_t)n * kl / 128);
    int off = 0;
    for (auto& r : rows) {
        const TensorInfo& q = T(st, r.name + ".weight_packed");
        const TensorInfo& sc = T(st, r.name + ".weight_scale");
        CHECK((int)q.shape[1] * 8 == K, "K mismatch %s", r.name.c_str());
        for (int i = r.r0; i < r.r1; i++, off++) {
            memcpy(&hq[(size_t)off * kl / 8], q.data + ((size_t)i * (K / 8) + c0 / 8) * 4, kl / 2);
            memcpy(&hs[(size_t)off * kl / 128], sc.data + ((size_t)i * (K / 128) + c0 / 128) * 2, kl / 128 * 2);
        }
    }
    int32_t* dq0 = (int32_t*)g_s1.get(hq.size() * 4);
    bf16* ds0 = (bf16*)g_s2.get(hs.size() * 2);
    // H2D on the stream of the repack below (qfn_prefill_r4): a plain cudaMemcpy from pageable memory runs on the legacy
    // stream and may return before its DMA lands, and st_ is non-blocking (not ordered after the legacy stream): the
    // repack could read the reused scratch while it still held the previous tensor (weights loaded wrong at random)
    static const bool lrace = env_int("FLASH_LOAD_RACE", 0);  // debug: the old racy copy
    if (lrace) {
        CUDA_CHECK(cudaMemcpy(dq0, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ds0, hs.data(), hs.size() * 2, cudaMemcpyHostToDevice));
    } else {
    CUDA_CHECK(cudaMemcpyAsync(dq0, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(ds0, hs.data(), hs.size() * 2, cudaMemcpyHostToDevice, s));
    }
    W4 out;
    out.n = n;
    out.k = kl;
    out.glu = glu;
    uint4* dq = (uint4*)(w->*alloc)(w4_qbytes(n, kl));
    bf16* ds = (bf16*)(w->*alloc)(w4_sbytes(n, kl));
    if (glu) {
        int32_t* gq = (int32_t*)g_s3.get(hq.size() * 4 + hs.size() * 2);
        bf16* gs = (bf16*)((char*)gq + hq.size() * 4);
        glu_interleave_rows(dq0, ds0, n, kl, gq, gs, s);
        repack_w4(gq, gs, n, kl, dq, ds, s);
    } else {
        repack_w4(dq0, ds0, n, kl, dq, ds, s);
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    out.q = dq;
    out.s = ds;
    return out;
}
// bf16 rows -> W8 (INT8 g128 RTN on the GPU); rows/cols beyond the sources are zero (padding)
struct Bf16Block {
    const bf16* src;   // row-major, ld elements
    int ld, rows, cols;
    int dr, dc;        // destination row / col offset
};
W8 load_w8(int n, int k, const std::vector<Bf16Block>& blocks, Worker* w, void* (Worker::*alloc)(size_t), cudaStream_t s) {
    std::vector<bf16> h((size_t)n * k, __float2bfloat16(0.f));
    for (auto& b : blocks)
        for (int i = 0; i < b.rows; i++) memcpy(&h[(size_t)(b.dr + i) * k + b.dc], b.src + (size_t)i * b.ld, b.cols * 2);
    bf16* d = (bf16*)g_s1.get(h.size() * 2);
    // H2D ordered with the conversion kernel on s (see load_w4: a plain cudaMemcpy raced the kernel on the non-blocking st_)
    static const bool lrace = env_int("FLASH_LOAD_RACE", 0);  // debug: the old racy copy
    if (lrace) CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
    else CUDA_CHECK(cudaMemcpyAsync(d, h.data(), h.size() * 2, cudaMemcpyHostToDevice, s));
    W8 out;
    out.n = n;
    out.k = k;
    out.q = (uint4*)(w->*alloc)(w8_qbytes(n, k));
    out.s = (bf16*)(w->*alloc)((size_t)n * (k / 128) * 2);
    quantize_w8(d, n, k, const_cast<uint4*>(out.q), const_cast<bf16*>(out.s), s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    return out;
}
// pre-quantized INT8 rows (row-major int8 + bf16 group-128 scales, as the converter writes them from quantize_w8) -> W8
struct I8Block {
    const int8_t* q;   // row-major, ld elements
    const bf16* s;     // [rows][ld / 128]
    int ld, rows, cols;
    int dr, dc;        // destination row / col offset (dc % 128 == 0, source column offset already in q / s)
    bool ob = false;   // codes stored offset-binary (u = w + 128, the qfn-int8-v2 .weight_packed bytes): converted
                       // to the two's-complement domain of tile_w8 here, on the host (the only per-format step)
};
W8 load_w8i(int n, int k, const std::vector<I8Block>& blocks, Worker* w, void* (Worker::*alloc)(size_t), cudaStream_t s) {
    std::vector<int8_t> hq((size_t)n * k, 0);
    std::vector<bf16> hs((size_t)n * (k / 128), __float2bfloat16(0.f));
    for (auto& b : blocks) {
        CHECK(b.ld % 128 == 0 && b.cols % 128 == 0 && b.dc % 128 == 0, "load_w8i: block not aligned to 128");
        for (int i = 0; i < b.rows; i++) {
            if (!b.ob) memcpy(&hq[(size_t)(b.dr + i) * k + b.dc], b.q + (size_t)i * b.ld, b.cols);
            else {  // bytes ^ 0x80 = the two's-complement code (words of 8 bytes: ld, cols and dc are multiples of 128)
                const uint64_t* src = (const uint64_t*)(b.q + (size_t)i * b.ld);
                uint64_t* dst = (uint64_t*)&hq[(size_t)(b.dr + i) * k + b.dc];
                for (size_t j = 0, e = (size_t)b.cols / 8; j < e; j++) dst[j] = src[j] ^ 0x8080808080808080ull;
            }
            memcpy(&hs[(size_t)(b.dr + i) * (k / 128) + b.dc / 128], b.s + (size_t)i * (b.ld / 128), b.cols / 128 * 2);
        }
    }
    int8_t* dq = (int8_t*)g_s1.get(hq.size());
    bf16* ds = (bf16*)g_s2.get(hs.size() * 2);
    CUDA_CHECK(cudaMemcpyAsync(dq, hq.data(), hq.size(), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(ds, hs.data(), hs.size() * 2, cudaMemcpyHostToDevice, s));
    W8 out;
    out.n = n;
    out.k = k;
    out.q = (uint4*)(w->*alloc)(w8_qbytes(n, k));
    out.s = (bf16*)(w->*alloc)((size_t)n * (k / 128) * 2);
    tile_w8(dq, ds, n, k, const_cast<uint4*>(out.q), const_cast<bf16*>(out.s), s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    return out;
}
// a qfn-int8-v2 checkpoint tensor (the offset-binary .weight_packed I32 bytes + .weight_scale, validated against its
// logical shape) sliced into rows [r0, r0+rows) and columns [c0, c0+cols) -> W8. Same destination as load_w8 /
// load_w8i (the main kernels' W8 layout); the format's offset-binary codes are converted in the staging copy
struct PackedSel { const char* base; int r0, rows, c0, cols, dr, dc; };  // cols / c0 in codes (c0 % 128 == 0)
W8 load_w8p(const SafeTensors& st, int n, int k, const std::vector<PackedSel>& sels, Worker* w,
            void* (Worker::*alloc)(size_t), cudaStream_t s) {
    std::vector<I8Block> blocks;
    for (auto& sl : sels) {
        const auto& q = st.get(std::string(sl.base) + ".weight_packed");
        const auto& sc = st.get(std::string(sl.base) + ".weight_scale");
        CHECK(q.shape.size() == 2, "load_w8p %s: rank-2 packed matrix expected", sl.base);
        const long long logical_k = q.shape[1] * 4;
        checkpoint_detail::validate_int8_tensor(st, sl.base, {q.shape[0], logical_k});  // recorded header + companions
        CHECK(sl.c0 >= 0 && sl.cols > 0 && (sl.c0 % 128) == 0 && (sl.cols % 128) == 0 && sl.r0 >= 0 &&
              sl.r0 + sl.rows <= q.shape[0] && sl.c0 + sl.cols <= logical_k,
              "load_w8p %s: slice [%d, %d) x [%d, %d) outside [%lld, %lld]", sl.base, sl.r0, sl.r0 + sl.rows,
              sl.c0, sl.c0 + sl.cols, q.shape[0], logical_k);
        blocks.push_back({(const int8_t*)q.data + (size_t)sl.r0 * logical_k + sl.c0,
                          (const bf16*)sc.data + ((size_t)sl.r0 * logical_k + sl.c0) / 128,
                          (int)logical_k, sl.rows, sl.cols, sl.dr, sl.dc, true});
    }
    return load_w8i(n, k, blocks, w, alloc, s);
}
W16 load_w16(int n, int k, const std::vector<Bf16Block>& blocks, Worker* w, void* (Worker::*alloc)(size_t), cudaStream_t s) {
    std::vector<bf16> h((size_t)n * k, __float2bfloat16(0.f));
    for (auto& b : blocks)
        for (int i = 0; i < b.rows; i++) memcpy(&h[(size_t)(b.dr + i) * k + b.dc], b.src + (size_t)i * b.ld, b.cols * 2);
    bf16* d = (bf16*)g_s1.get(h.size() * 2);
    // H2D ordered with the conversion kernel on s (see load_w4: a plain cudaMemcpy raced the kernel on the non-blocking st_)
    static const bool lrace = env_int("FLASH_LOAD_RACE", 0);  // debug: the old racy copy
    if (lrace) CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
    else CUDA_CHECK(cudaMemcpyAsync(d, h.data(), h.size() * 2, cudaMemcpyHostToDevice, s));
    W16 out;
    out.n = n;
    out.k = k;
    out.w = (uint4*)(w->*alloc)(w16_bytes(n, k));
    repack_w16(d, n, k, const_cast<uint4*>(out.w), s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    return out;
}
const bf16* B(const SafeTensors& st, const std::string& n) { return (const bf16*)T(st, n).data; }
}  // namespace

void Worker::load(const SafeTensors& st, const HostTables& ht, const SafeTensors* mst) {
    // dynamic expert budget (default with the expert cache): device-resident groups = what fits after everything else
    ec_defer_ = !(env_int("FLASH_EC", 1) == 0) && !(env_int("FLASH_EC_BUDGET", 1) == 0);
    CUDA_CHECK(cudaSetDevice(dev_));
    auto A = &Worker::dalloc;
    embed_ = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer((void**)&embed_, (void*)ht.embed, 0));
    auto bf_dev = [&](const bf16* src, size_t n) {
        bf16* d = (bf16*)dalloc(n * 2);
        CUDA_CHECK(cudaMemcpy(d, src, n * 2, cudaMemcpyHostToDevice));
        return d;
    };
    auto f32_dev = [&](std::vector<float> v) {
        float* d = (float*)dalloc(v.size() * 4);
        CUDA_CHECK(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
        return d;
    };
    auto hc_from = [&](const SafeTensors& st, const std::string& pre, bool inject) {
        HcW w;
        w.inject = inject;
        std::vector<Bf16Block> db = {{B(st, pre + "input_mix_weight_down.weight"), RW, LOWRANK, RW, 0, 0}};
        if (inject) db.push_back({B(st, pre + "block_inject_weight.weight"), RW, HC, RW, LOWRANK, 0});
        static const bool fused = env_int("FLASH_HCF", 1);
#ifdef QE_Q35
        // [q35-hcf0] the unfused HC read (k_hc_norm + gemv + k_hc_mid + k_hc_mix) has no buffers in this build (hn_ / z_
        // are never allocated): refused at load with a clear message instead of an illegal address at the first prefill
        if (!fused) throw std::runtime_error("flash: FLASH_HCF=0 (unfused hyper-connection weights) is not supported by the "
                                             "this build; unset FLASH_HCF");
#endif
        w.norm = bf_dev(B(st, pre + "hc_norm.weight"), RW);
        if (fused) {
            const bf16* nw = B(st, pre + "hc_norm.weight");
            std::vector<bf16> dh((size_t)HCD_ROWS * RW, __float2bfloat16(0.f));
            const bf16* dsrc = B(st, pre + "input_mix_weight_down.weight");
            const bf16* isrc = inject ? B(st, pre + "block_inject_weight.weight") : nullptr;
            for (int j = 0; j < LOWRANK + (inject ? HC : 0); j++) {
                const bf16* row = j < LOWRANK ? dsrc + (size_t)j * RW : isrc + (size_t)(j - LOWRANK) * RW;
                for (int k = 0; k < RW; k++)
                    dh[(size_t)j * RW + k] = __float2bfloat16(__bfloat162float(row[k]) * (1.f + __bfloat162float(nw[k])));
            }
            w.fd = load_w8(HCD_ROWS, RW, {{dh.data(), RW, HCD_ROWS, RW, 0, 0}}, this, A, st_);
            // up: rows permuted (tile T, row dd * 4 + i <-> U row i * 2560 + 4T + dd), INT8 g64, fragment order
            const bf16* us = B(st, pre + "input_mix_weight_up.weight");
            constexpr int KS = LOWRANK / 16, NG = LOWRANK / 64, TILES = RW / 16;
            std::vector<uint8_t> qb((size_t)TILES * (KS / 2) * 32 * 16);
            std::vector<__half> sb((size_t)TILES * NG * 16);
            for (int T = 0; T < TILES; T++)
                for (int rr = 0; rr < 16; rr++) {
                    const int dd = rr / 4, i = rr % 4;
                    const bf16* row = us + ((size_t)i * H + 4 * T + dd) * LOWRANK;
                    for (int gi = 0; gi < NG; gi++) {
                        float mx = 0.f;
                        for (int k = 0; k < 64; k++) mx = std::max(mx, fabsf(__bfloat162float(row[gi * 64 + k])));
                        const __half sh = __float2half(mx / 127.f);
                        const float sc = __half2float(sh), inv = sc > 0.f ? 1.f / sc : 0.f;
                        sb[((size_t)T * NG + gi) * 16 + rr] = sh;
                        for (int k = gi * 64; k < gi * 64 + 64; k++) {
                            const int qi = std::max(-127, std::min(127, (int)lrintf(__bfloat162float(row[k]) * inv)));
                            const int ks = k >> 4, col = k & 15;
                            const int tq = (col & 7) >> 1, half = col >> 3, odd = col & 1;
                            const int ln = (rr & 7) * 4 + tq;
                            const int ai = (half * 2 + (rr >> 3)) * 2 + odd;
                            qb[(((size_t)T * (KS / 2) + (ks >> 1)) * 32 + ln) * 16 + (ks & 1) * 8 + ai] = (uint8_t)(int8_t)qi;
                        }
                    }
                }
            w.uq = (uint4*)dalloc(qb.size());
            w.us = (__half*)dalloc(sb.size() * 2);
            CUDA_CHECK(cudaMemcpy(w.uq, qb.data(), qb.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(w.us, sb.data(), sb.size() * 2, cudaMemcpyHostToDevice));
            return w;
        }
        static const int hc16 = env_int("FLASH_HC16", 0);  // bit 0: down bf16, bit 1: up bf16
        if (hc16 & 1) w.down16 = load_w16(HCD_ROWS, RW, db, this, A, st_);
        else w.down = load_w8(HCD_ROWS, RW, db, this, A, st_);
        if (hc16 & 2) w.up16 = load_w16(RW, HCU_K, {{B(st, pre + "input_mix_weight_up.weight"), LOWRANK, RW, LOWRANK, 0, 0}}, this, A, st_);
        else w.up = load_w8(RW, HCU_K, {{B(st, pre + "input_mix_weight_up.weight"), LOWRANK, RW, LOWRANK, 0, 0}}, this, A, st_);
        return w;
    };
    const int vl = p_.v1 - p_.v0, kl = p_.k1 - p_.k0, ql = p_.q1 - p_.q0;
    // one decoder layer (trunk layer li, or the MTP block with li = -1) from tensors under `pre`
    auto load_layer = [&](const SafeTensors& st, Layer& L, const std::string& pre, int li) {
        L.full = st.has(pre + "self_attn.q_proj.weight") || st.has(pre + "self_attn.q_proj.weight_packed");  // (packed: [q35-i4a-qsa])
        L.hca = hc_from(st, pre + "attn_hyper_connection.", true);
        L.hcm = hc_from(st, pre + "mlp_hyper_connection.", true);
        if (!L.full) {
            const std::string d = pre + "linear_attn.";
            // a checkpoint may carry the GDN projections in BF16 (then INT8 g128 at load, like QSA) or packed INT4
            // a checkpoint may carry the GDN projections as INT8 g128 (int8 ".weight" + bf16 ".weight_scale", the values
            // quantize_w8 computes: loaded as they are), as BF16 (INT8 g128 at load, the same values) or packed INT4
            const bool in8 = st.has(d + "in_proj_qkv.weight"), out8 = st.has(d + "out_proj.weight");
            const long long NQKV = 2LL * LNK * DK + LNV * DV, NZ = (long long)LNV * DV;
            auto chk = [&](const std::string& nm, long long r, long long c) {  // BF16 [r, c] or I8 [r, c] + BF16 scales [r, c/128]
                const TensorInfo& t = T(st, nm + ".weight");
                if (t.dtype == "I8") {
                    CHECK(t.shape == std::vector<long long>({r, c}) && t.nbytes == (size_t)(r * c) && st.has(nm + ".weight_scale"),
                          "flash: %s: expected I8 [%lld, %lld] + weight_scale", nm.c_str(), r, c);
                    const TensorInfo& ts = T(st, nm + ".weight_scale");
                    CHECK(ts.dtype == "BF16" && ts.shape == std::vector<long long>({r, c / 128}) && ts.nbytes == (size_t)(r * (c / 128) * 2),
                          "flash: %s.weight_scale: expected BF16 [%lld, %lld]", nm.c_str(), r, c / 128);
                    return true;
                }
                CHECK(t.dtype == "BF16" && t.shape == std::vector<long long>({r, c}) && t.nbytes == (size_t)(r * c * 2),
                      "flash: %s: expected BF16 or I8 [%lld, %lld]", nm.c_str(), r, c);
                if (st.has(nm + ".weight_scale")) fprintf(stderr, "[flash] warning: %s.weight_scale ignored (BF16 weight)\n", nm.c_str());
                return false;
            };
            bool in_i8 = false, out_i8 = false;
            if (in8 || st.has(d + "in_proj_z.weight")) {
                CHECK(in8 && st.has(d + "in_proj_z.weight"), "flash: %s carries only one of in_proj_qkv / in_proj_z unpacked", d.c_str());
                in_i8 = chk(d + "in_proj_qkv", NQKV, H);
                CHECK(chk(d + "in_proj_z", NZ, H) == in_i8, "flash: %s in_proj_qkv / in_proj_z: mixed BF16 / INT8", d.c_str());
            }
            if (out8) out_i8 = chk(d + "out_proj", H, NZ);
            if (g_int8()) {  // QFN INT8: the GDN projections as OB-packed matrices -> the W8 slots the DeltaNet kernels take
                const std::string pq = d + "in_proj_qkv", pz = d + "in_proj_z";
                L.dn_in8 = load_w8p(st, 2 * kl * DK + 2 * vl * DV, H,
                                    {{pq.c_str(), p_.k0 * DK, kl * DK, 0, H, 0, 0},
                                     {pq.c_str(), LNK * DK + p_.k0 * DK, kl * DK, 0, H, kl * DK, 0},
                                     {pq.c_str(), 2 * LNK * DK + p_.v0 * DV, vl * DV, 0, H, 2 * kl * DK, 0},
                                     {pz.c_str(), p_.v0 * DV, vl * DV, 0, H, 2 * kl * DK + vl * DV, 0}},
                                    this, A, st_);
            } else if (in8 && in_i8) {
                const int8_t* qkv = (const int8_t*)T(st, d + "in_proj_qkv.weight").data;
                const int8_t* z = (const int8_t*)T(st, d + "in_proj_z.weight").data;
                const bf16* sq = B(st, d + "in_proj_qkv.weight_scale");
                const bf16* sz = B(st, d + "in_proj_z.weight_scale");
                const int G = H / 128;
                L.dn_in8 = load_w8i(2 * kl * DK + 2 * vl * DV, H,
                                    {{qkv + (size_t)p_.k0 * DK * H, sq + (size_t)p_.k0 * DK * G, H, kl * DK, H, 0, 0},
                                     {qkv + (size_t)(LNK * DK + p_.k0 * DK) * H, sq + (size_t)(LNK * DK + p_.k0 * DK) * G, H, kl * DK, H, kl * DK, 0},
                                     {qkv + (size_t)(2 * LNK * DK + p_.v0 * DV) * H, sq + (size_t)(2 * LNK * DK + p_.v0 * DV) * G, H, vl * DV, H, 2 * kl * DK, 0},
                                     {z + (size_t)p_.v0 * DV * H, sz + (size_t)p_.v0 * DV * G, H, vl * DV, H, 2 * kl * DK + vl * DV, 0}},
                                    this, A, st_);
            } else if (in8) {
                const bf16* qkv = B(st, d + "in_proj_qkv.weight");
                const bf16* z = B(st, d + "in_proj_z.weight");
                L.dn_in8 = load_w8(2 * kl * DK + 2 * vl * DV, H,
                                   {{qkv + (size_t)p_.k0 * DK * H, H, kl * DK, H, 0, 0},
                                    {qkv + (size_t)(LNK * DK + p_.k0 * DK) * H, H, kl * DK, H, kl * DK, 0},
                                    {qkv + (size_t)(2 * LNK * DK + p_.v0 * DV) * H, H, vl * DV, H, 2 * kl * DK, 0},
                                    {z + (size_t)p_.v0 * DV * H, H, vl * DV, H, 2 * kl * DK + vl * DV, 0}},
                                   this, A, st_);
            } else {
            CHECK(st.has(d + "in_proj_qkv.weight_packed"), "flash: %s: no in_proj_qkv weights (neither INT4 packed nor INT8 / BF16): "
                  "a checkpoint for another QEngine version?", d.c_str());
            L.dn_in = load_w4(st, {{d + "in_proj_qkv", p_.k0 * DK, p_.k1 * DK},
                                   {d + "in_proj_qkv", LNK * DK + p_.k0 * DK, LNK * DK + p_.k1 * DK},
                                   {d + "in_proj_qkv", 2 * LNK * DK + p_.v0 * DV, 2 * LNK * DK + p_.v1 * DV},
                                   {d + "in_proj_z", p_.v0 * DV, p_.v1 * DV}},
                              0, -1, false, this, A, st_);
            }
            static_assert(DV % 128 == 0, "out_proj column slices must start on a 128 group");
            if (g_int8()) {
                const std::string po = d + "out_proj";
                L.dn_out8 = load_w8p(st, H, vl * DV, {{po.c_str(), 0, H, p_.v0 * DV, vl * DV, 0, 0}}, this, A, st_);
            } else if (out8 && out_i8)  // columns v0*DV .. v1*DV of [H, LNV*DV]: the scale columns start at v0*DV/128
                L.dn_out8 = load_w8i(H, vl * DV, {{(const int8_t*)T(st, d + "out_proj.weight").data + (size_t)p_.v0 * DV,
                                                   B(st, d + "out_proj.weight_scale") + (size_t)p_.v0 * DV / 128, LNV * DV, H, vl * DV, 0, 0}},
                                     this, A, st_);
            else if (out8)
                L.dn_out8 = load_w8(H, vl * DV, {{B(st, d + "out_proj.weight") + (size_t)p_.v0 * DV, LNV * DV, H, vl * DV, 0, 0}},
                                    this, A, st_);
            else
            L.dn_out = load_w4(st, {{d + "out_proj", 0, H}}, p_.v0 * DV, p_.v1 * DV, false, this, A, st_);
            L.dn_ab = load_w16(dn_ab_ld(vl), H, {{B(st, d + "in_proj_b.weight") + (size_t)p_.v0 * H, H, vl, H, 0, 0},
                                       {B(st, d + "in_proj_a.weight") + (size_t)p_.v0 * H, H, vl, H, vl, 0}},
                               this, A, st_);
            const int ch = 2 * kl * DK + vl * DV;
            std::vector<bf16> cw((size_t)ch * 4);
            const bf16* c = B(st, d + "conv1d.weight");
            int o = 0;
            for (int i = p_.k0 * DK; i < p_.k1 * DK; i++, o++) memcpy(&cw[o * 4], c + (size_t)i * 4, 8);
            for (int i = LNK * DK + p_.k0 * DK; i < LNK * DK + p_.k1 * DK; i++, o++) memcpy(&cw[o * 4], c + (size_t)i * 4, 8);
            for (int i = 2 * LNK * DK + p_.v0 * DV; i < 2 * LNK * DK + p_.v1 * DV; i++, o++) memcpy(&cw[o * 4], c + (size_t)i * 4, 8);
            L.conv_w = bf_dev(cw.data(), cw.size());
            std::vector<float> Av(vl), dt(vl);
            const bf16* al = B(st, d + "A_log");
            const bf16* db = B(st, d + "dt_bias");
            for (int i = 0; i < vl; i++) {
                Av[i] = -expf(__bfloat162float(al[p_.v0 + i]));
                dt[i] = __bfloat162float(db[p_.v0 + i]);
            }
            L.A = f32_dev(Av);
            L.dtb = f32_dev(dt);
            L.dn_norm = bf_dev(B(st, d + "norm.weight"), DV);
        } else {
            const std::string a = pre + "self_attn.";
            // [q35-i4a-qsa] INT4 checkpoint: no BF16 q/k/v/o. BF16 wins when both are present: the MTP block's
            // mtp-int4.safetensors also carries packed q/o next to mtp.safetensors' BF16 ones (QFN and Qwen4 alike), and
            // taking the packed ones moved the MTP drafts (QFN det md5 27dcfe53 -> e4cf80e1, Qwen4 29a8d575 -> d6deb7ed)
            const bool q4 = !st.has(a + "q_proj.weight") && st.has(a + "q_proj.weight_packed");
            const bf16* q = q4 ? nullptr : B(st, a + "q_proj.weight");
            // rows [q of nqp heads][gate of the local heads][k 2][v 2]: variant B (default) q only of the local heads
            // (exchanged between the cards), FLASH_QSA_A=1 q of all 24 heads on every card
            const int nqp = qsa_a_ ? NQ : ql, qh0 = qsa_a_ ? 0 : p_.q0;
            std::vector<Bf16Block> qb;
            if (!q4) {
            for (int h = 0; h < nqp; h++) qb.push_back({q + (size_t)(qh0 + h) * 2 * HD * H, H, HD, H, h * HD, 0});
            for (int h = p_.q0; h < p_.q1; h++) qb.push_back({q + ((size_t)h * 2 * HD + HD) * H, H, HD, H, nqp * HD + (h - p_.q0) * HD, 0});
            qb.push_back({B(st, a + "k_proj.weight"), H, NKV * HD, H, nqp * HD + ql * HD, 0});
            qb.push_back({B(st, a + "v_proj.weight"), H, NKV * HD, H, nqp * HD + ql * HD + NKV * HD, 0});
            }
            if (g_int8()) {  // QFN INT8: the OB-packed QSA projections load into the same W8 destinations the BF16
                             // path quantizes to (the format only changes where the codes come from)
                const std::string qp = a + "q_proj", kp = a + "k_proj", vp = a + "v_proj", op = a + "o_proj";
                std::vector<PackedSel> qs;
                for (int h = 0; h < nqp; h++) qs.push_back({qp.c_str(), (qh0 + h) * 2 * HD, HD, 0, H, h * HD, 0});
                for (int h = p_.q0; h < p_.q1; h++) qs.push_back({qp.c_str(), h * 2 * HD + HD, HD, 0, H, nqp * HD + (h - p_.q0) * HD, 0});
                qs.push_back({kp.c_str(), 0, NKV * HD, 0, H, nqp * HD + ql * HD, 0});
                qs.push_back({vp.c_str(), 0, NKV * HD, 0, H, nqp * HD + ql * HD + NKV * HD, 0});
                L.qkv = load_w8p(st, nqp * HD + ql * HD + 2 * NKV * HD, H, qs, this, A, st_);
                if (qx_on_) {
                    std::vector<PackedSel> xs;
                    int j = 0;
                    for (int g = 0; g < p_.ngpu; g++)
                        if (g != p_.rank)
                            for (int h = q_begin(g, p_.ngpu); h < q_end(g, p_.ngpu); h++, j++)
                                xs.push_back({qp.c_str(), h * 2 * HD, HD, 0, H, j * HD, 0});
                    L.qx = load_w8p(st, j * HD, H, xs, this, A, st_);
                    if (!qxb_) qxb_ = (float*)dalloc((size_t)PFM * L.qx.n * 4);
                }
                L.o = load_w8p(st, H, ql * HD, {{op.c_str(), 0, H, p_.q0 * HD, ql * HD, 0, 0}}, this, A, st_);
            } else if (q4) {  // [q35-i4a-qsa] INT4 g128 checkpoint (opt-in): the same rows, packed
                CHECK(st.has(a + "k_proj.weight_packed") && st.has(a + "v_proj.weight_packed") && st.has(a + "o_proj.weight_packed"),
                      "flash: %s: q_proj packed INT4 but k / v / o_proj not", a.c_str());
                std::vector<RowSel> qr;
                for (int h = 0; h < nqp; h++) qr.push_back({a + "q_proj", (qh0 + h) * 2 * HD, (qh0 + h) * 2 * HD + HD});
                for (int h = p_.q0; h < p_.q1; h++) qr.push_back({a + "q_proj", h * 2 * HD + HD, h * 2 * HD + 2 * HD});
                qr.push_back({a + "k_proj", 0, NKV * HD});
                qr.push_back({a + "v_proj", 0, NKV * HD});
                L.qkv4 = load_w4(st, qr, 0, -1, false, this, A, st_);
                L.qkv.n = L.qkv4.n; L.qkv.k = H;
                if (qx_on_) {
                    std::vector<RowSel> xr;
                    for (int g = 0; g < p_.ngpu; g++)
                        if (g != p_.rank)
                            for (int h = q_begin(g, p_.ngpu); h < q_end(g, p_.ngpu); h++) xr.push_back({a + "q_proj", h * 2 * HD, h * 2 * HD + HD});
                    L.qx4 = load_w4(st, xr, 0, -1, false, this, A, st_);
                    L.qx.n = L.qx4.n; L.qx.k = H;
                    if (!qxb_) qxb_ = (float*)dalloc((size_t)PFM * L.qx4.n * 4);
                }
                L.o4 = load_w4(st, {{a + "o_proj", 0, H}}, p_.q0 * HD, p_.q1 * HD, false, this, A, st_);
                L.o.n = H; L.o.k = ql * HD;
            } else {
            L.qkv = load_w8(nqp * HD + ql * HD + 2 * NKV * HD, H, qb, this, A, st_);
            if (qx_on_) {
                std::vector<Bf16Block> xb;
                int j = 0;
                for (int g = 0; g < p_.ngpu; g++)
                    if (g != p_.rank)
                        for (int h = q_begin(g, p_.ngpu); h < q_end(g, p_.ngpu); h++, j++)
                            xb.push_back({q + (size_t)h * 2 * HD * H, H, HD, H, j * HD, 0});
                L.qx = load_w8(j * HD, H, xb, this, A, st_);
                if (!qxb_) qxb_ = (float*)dalloc((size_t)PFM * j * HD * 4);
            }
            L.o = load_w8(H, ql * HD, {{B(st, a + "o_proj.weight") + p_.q0 * HD, NQ * HD, H, ql * HD, 0, 0}}, this, A, st_);
            }
            L.idx = load_w16((IDX_NH + 1) * IDX_HD, H, {{B(st, a + "indexer.index_qk_proj.weight"), H, (IDX_NH + 1) * IDX_HD, H, 0, 0}}, this, A, st_);
            L.q_norm = bf_dev(B(st, a + "q_norm.weight"), HD);
            L.k_norm = bf_dev(B(st, a + "k_norm.weight"), HD);
            L.iq_norm = bf_dev(B(st, a + "indexer.q_layernorm.weight"), IDX_HD);
            L.ik_norm = bf_dev(B(st, a + "indexer.k_layernorm.weight"), IDX_HD);
        }
        // MoE
        static const bool r8 = env_int("FLASH_ROUTER8", 1);
        if (r8)
            L.router8 = load_w8(RROWS, H, {{B(st, pre + "mlp.gate.weight"), H, NE, H, 0, 0},
                                         {B(st, pre + "mlp.shared_expert_gate.weight"), H, 1, H, NE, 0}},
                                this, A, st_);
        else
            L.router = load_w16(RROWS, H, {{B(st, pre + "mlp.gate.weight"), H, NE, H, 0, 0},
                                         {B(st, pre + "mlp.shared_expert_gate.weight"), H, 1, H, NE, 0}},
                                this, A, st_);
        if (views() && li >= 0) {
            // mode A shared expert views: no trunk expert weights of its own (the MTP block keeps its own groups: the
            // expert-cache table covers the trunk layers only)
            view_groups(L, li, st, pre);
        } else if (li >= 0 && ec_defer_) {
            // trunk expert groups are loaded last (Worker::load_deferred_groups, from alloc_state): the groups that fit
            // the memory left after every other allocation stay on the device, the rest is host-backed
            ec_defer_l_.push_back({&st, pre, li});
        } else {
            std::vector<char> isc((NE + 1) * NGRP, 0);
            if (li >= 0 && li < (int)cold_.size())
                for (int e : cold_[li]) for (int g = 0; g < NGRP; g++) isc[e * NGRP + g] = 1;
            load_groups(st, L, pre, isc);
        }
        if (li == PLE_LAYER) {
            const std::string pl = pre + "ple.";
            if (g_int8()) {  // QFN INT8: the OB-packed PLE key / value -> the same W8 slots the BF16 path quantizes to
                const std::string pk = pl + "key_proj", pv = pl + "value_proj";
                L.ple_key8 = load_w8p(st, RW, H, {{pk.c_str(), 0, RW, 0, H, 0, 0}}, this, A, st_);
                L.ple_val8 = load_w8p(st, H, H, {{pv.c_str(), 0, H, 0, H, 0, 0}}, this, A, st_);
            } else
#ifdef QE_Q35
            if (st.has(pl + "key_proj.weight")) {  // [q35-nf4] BF16 key / value (A-NF4): INT8 g128 at load (quantize_w8)
                for (auto [n, r] : {std::pair<const char*, int>{"key_proj.weight", RW}, {"value_proj.weight", H}}) {  // [q35-nf4 L7]
                    const TensorInfo& t = st.get(pl + n);
                    CHECK(t.dtype == "BF16" && t.shape.size() == 2 && t.shape[0] == r && t.shape[1] == H,
                          "flash: %s%s: BF16 [%d x %d] expected", pl.c_str(), n, r, H);
                }
                L.ple_key8 = load_w8(RW, H, {{B(st, pl + "key_proj.weight"), H, RW, H, 0, 0}}, this, A, st_);
                L.ple_val8 = load_w8(H, H, {{B(st, pl + "value_proj.weight"), H, H, H, 0, 0}}, this, A, st_);
            } else
#endif
            {
            L.ple_key = load_w4(st, {{pl + "key_proj", 0, RW}}, 0, -1, false, this, A, st_);
            L.ple_val = load_w4(st, {{pl + "value_proj", 0, H}}, 0, -1, false, this, A, st_);
            }
            L.ple_nk = bf_dev(B(st, pl + "norm_key.weight"), RW);
            L.ple_nq = bf_dev(B(st, pl + "norm_query.weight"), RW);
            L.ple_nc = bf_dev(B(st, pl + "norm_conv.weight"), RW);
            L.ple_conv = bf_dev(B(st, pl + "conv1d.weight"), (size_t)RW * 4);
        }
    };
    L_.resize(LAYERS);
    for (int li = 0; li < LAYERS; li++) {
        if (!layer_here(li)) { L_[li].here = false; continue; }  // pipeline stage: another stage's layer
        small_abort_point();  // ([q4-two-small-r2fix] review L1)
        load_layer(st, L_[li], P + "layers." + std::to_string(li) + ".", li);
    }
    if (p_.last()) mixer_ = hc_from(st, P + "hyper_connection_mixer.", false);
    {  // [q35-i4a-pf8] prefill: dense INT4 matrices (GDN in / out, QSA) expanded to INT8 per use, W8A8 row GEMMs
#ifdef QE_Q35
        static const bool on = env_int("FLASH_W4PF8", 1);
#else
        static const bool on = env_int("FLASH_W4PF8", 0);  // [q4int2-review M5] QFN (INT4-GDN checkpoint): gemm_w4 as before
#endif
        size_t mx = 0;
        for (auto& L : L_)
            for (const W4* w : {&L.dn_in, &L.dn_out, &L.qkv4, &L.o4, &L.qx4})
                if (w->q && !w->glu && w->bits == 4) mx = std::max(mx, w8_qbytes(w->n, w->k));
        if (on && mx) {
            w48_ = (uint4*)dalloc(mx);
            if (p_.rank == 0) fprintf(stderr, "[flash] dense INT4: prefill expands each matrix to INT8 (%.1f MB scratch; FLASH_W4PF8=0: INT4 GEMM)\n", mx / 1e6);
        }
    }
    if (mst && p_.last()) {  // MTP block: one QSA layer + MoE + hyper-connections, its own head mixer; embed / lm_head shared
        const SafeTensors& ms = *mst;
        load_layer(ms, mtp_, "mtp.layers.0.", -1);
        mtp_mixer_ = hc_from(ms, "mtp.hyper_connection_mixer.", false);
        if (g_int8()) {
            // mtp.fc_embedding is stored [H, 2H] = [token_embedding | hidden] -> hidden (the format spec in checkpoint.h):
            // the step applies it to the token-embedding vector alone (fc_hidden carries the hidden half, see the
            // R = fc_embedding(en) + fc_hidden(hn) prefill kernel), so the load takes its first H columns; [H, H]
            // matrices (fc_hidden) take the full tensor
            mtp_fce_ = load_w8p(ms, H, H, {{"mtp.fc_embedding", 0, H, 0, H, 0, 0}}, this, A, st_);
            mtp_fch_ = load_w8p(ms, H, H, {{"mtp.fc_hidden", 0, H, 0, H, 0, 0}}, this, A, st_);
        } else {
            mtp_fce_ = load_w8(H, H, {{B(ms, "mtp.fc_embedding.weight"), H, H, H, 0, 0}}, this, A, st_);
            mtp_fch_ = load_w8(H, H, {{B(ms, "mtp.fc_hidden.weight"), H, H, H, 0, 0}}, this, A, st_);
        }
        mtp_pre_e_ = bf_dev(B(ms, "mtp.pre_fc_norm_embedding.weight"), H);
        mtp_pre_h_ = bf_dev(B(ms, "mtp.pre_fc_norm_hidden.weight"), RW);
        has_mtp_ = true;
    }
    if (p_.last()) {  // (pipeline: the head lives on the last stage only)
        const bf16* lm = B(st, "lm_head.weight");  // QFN conversion preserves the shared head in BF16.
        const int nv = p_.voc1 - p_.voc0;
        // rows permuted: the draft vocabulary of this slice first (its first ndraft_ rows are the draft head), map_ =
        // local row -> token id
        std::vector<int> rows;
        std::vector<char> in(nv, 0);
        for (int t : draft_ids_)
            if (t >= p_.voc0 && t < p_.voc1 && !in[t - p_.voc0]) { in[t - p_.voc0] = 1; rows.push_back(t); }
        ndraft_ = ((int)rows.size() + 15) / 16 * 16;
        for (int t = p_.voc0; t < p_.voc1; t++) if (!in[t - p_.voc0]) rows.push_back(t);
        std::vector<Bf16Block> bl;
        for (int i = 0; i < nv; i++) bl.push_back({lm + (size_t)rows[i] * H, H, 1, H, i, 0});
        lmap_ = (int*)dalloc((size_t)nv * 4);
        CUDA_CHECK(cudaMemcpy(lmap_, rows.data(), (size_t)nv * 4, cudaMemcpyHostToDevice));
#ifdef QE_Q35
        h4r_ = std::max(0, std::min(env_int("FLASH_HEAD4R", 16), kH4MaxR));  // [q35-head4r]
#else
        h4r_ = std::max(0, std::min(env_int("FLASH_HEAD4R", 0), kH4MaxR));
#endif
        if (h4r_ > 0 && nv % 16 == 0) {
            const size_t hb = (size_t)nv * H * 2;
            // [q35-rev-m4] within the host's headroom (else the INT8 head), freed by qe_destroy (free_head_host)
            if ((size_t)std::max<long long>(0, (long long)qe_hostmem::headroom(true)) < hb ||
                cudaHostAlloc((void**)&h4host_, hb, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
                (void)cudaGetLastError();
                h4host_ = nullptr;
                h4r_ = 0;
                fprintf(stderr, "[flash] verify head: no pinned memory for the bf16 rescore rows: INT8 head\n");
            } else {
                for (int i = 0; i < nv; i++) memcpy(h4host_ + (size_t)i * H, lm + (size_t)rows[i] * H, (size_t)H * 2);
                int32_t* tq = nullptr;
                bf16* ts = nullptr;
                {  // [q4-i59 M2] a D3 C worker's load: out of memory here falls back to plain TP2 like dalloc (nothing kept)
                    cudaError_t r = cudaMalloc(&tq, w4_qbytes(nv, H));
                    if (r == cudaSuccess) {
                        r = cudaMalloc(&ts, w4_sbytes(nv, H));
                        if (r != cudaSuccess) { cudaFree(tq); tq = nullptr; }
                    }
                    if (r == cudaErrorMemoryAllocation && g_load_oom_throw) {
                        (void)cudaGetLastError();
                        throw QeDevOom();
                    }
                    CUDA_CHECK(r);
                }
                quantize_w4_rtn(h4host_, nv, H, tq, ts, st_);  // (reads the mapped pinned rows over the bus, once)
                lm4_.n = nv;
                lm4_.k = H;
                try {
                    lm4_.q = (const uint4*)dalloc(w4_qbytes(nv, H));
                    lm4_.s = (const bf16*)dalloc(w4_sbytes(nv, H));
                } catch (const std::bad_alloc&) {  // [q4-i59 M2] (the temporaries back first)
                    (void)cudaStreamSynchronize(st_);
                    cudaFree(tq);
                    cudaFree(ts);
                    throw;
                }
                repack_w4(tq, ts, nv, H, (uint4*)lm4_.q, (bf16*)lm4_.s, st_);
                CUDA_CHECK(cudaStreamSynchronize(st_));
                CUDA_CHECK(cudaFree(tq));
                CUDA_CHECK(cudaFree(ts));
                h4ws_ = h4_ws(dalloc(h4_ws_bytes(kH4MaxRows)), kH4MaxRows);
                if (p_.rank == 0)
                    fprintf(stderr, "[flash] verify head: INT4 screen (%.2f GB) + exact bf16 rescore of the top %d from %.2f GB "
                            "pinned host rows (FLASH_HEAD4R=0: INT8 head)\n",
                            (w4_qbytes(nv, H) + w4_sbytes(nv, H)) / 1e9, h4r_, hb / 1e9);
            }
        }
        // [q35-head8drop] the INT8 head (0.51 GB) only when something reads it: no two-stage head, FLASH_HEAD_INT8=1, or
        // drafts from its leading rows (no balanced draft head: FLASH_DRAFT_BAL=0 or no token_rank.bin)
#ifdef QE_Q35
        static const bool keep8 = env_int("FLASH_HEAD_INT8", 0) != 0;
#else
        static const bool keep8 = true;
#endif
        static const bool bal0 = env_int("FLASH_DRAFT_BAL", 1);
        if (keep8 || h4r_ <= 0 || !h4host_ || !bal0 || draft_ids_.empty()) lm_ = load_w8(nv, H, bl, this, A, st_);
        else if (p_.rank == 0)
            fprintf(stderr, "[flash] verify head: no INT8 head (%.2f GB free for experts / KV): every head row takes the two-stage "
                    "head (FLASH_HEAD_INT8=1 keeps it)\n", (double)nv * H / 1e9);
        if (ndraft_ == 0) ndraft_ = nv;
        // balanced draft head (FLASH_DRAFT_BAL, default on): the draft vocabulary's frequent tokens sit mostly in the
        // first vocabulary slice (GPU0 had 52.9K of 65.5K rows, the others ~6K): every card instead holds every
        // ngpu-th draft token by rank, its own copy of those rows (all cards then read the same bytes)
        static const bool bal = env_int("FLASH_DRAFT_BAL", 1);
        if (bal && !draft_ids_.empty()) {
            std::vector<int> mine;
            for (size_t i = p_.rank; i < draft_ids_.size(); i += p_.ngpu) mine.push_back(draft_ids_[i]);
            const int nd = ((int)mine.size() + 15) / 16 * 16;
            dlm_real_ = (int)mine.size();  // (rows before the padding)
            while ((int)mine.size() < nd) mine.push_back(mine.back());  // padding rows repeat a token (ties: same id)
            std::vector<Bf16Block> db;
            for (int i = 0; i < nd; i++) db.push_back({lm + (size_t)mine[i] * H, H, 1, H, i, 0});
            dlm_ = load_w8(nd, H, db, this, A, st_);
            dmap_ = (int*)dalloc((size_t)nd * 4);
            CUDA_CHECK(cudaMemcpy(dmap_, mine.data(), (size_t)nd * 4, cudaMemcpyHostToDevice));
        }
    }
    // [q35-dflash-build] FLASH_DFLASH=1: the DFlash2 block drafter, loaded before the expert budget (start-up fit).
    // [q35-dfl-path] lookup: FLASH_DFLASH_MODEL, else <model dir>/dflash2/model.safetensors (Docker mounts only the model
    // dir), else the sibling <models>/Qwen4-35B-A3B-DFlash2/model.safetensors, else none (MTP drafts)
#ifdef QE_Q35
    // ([small-vram] one small card: off, FLASH_DFLASH=1 keeps it. Its 6-row verify blocks touch more experts than MTP's
    // 3 rows and every miss crosses PCIe: MTP only, c=1 code / narrative A-KF 12 GB 157.3 / 121.9 -> 153.2 / 136.0 tok/s,
    // 8 GB 92.5 / 70.3 -> 93.2 / 78.5, B 8 GB 95.4 / 81.0 -> 102.3 / 83.8)
    // ([q4-two-small-r1] two small cards: MTP below 9.4 GiB free (2 x 8 GB), DFlash2 from it (2 x 12 GB; [q4-two-small-r1fix] flash_pp::small_dfl); [q4-small-drafter] one small card: the same rule with a 16 GiB free line, MTP on 8 / 12 / 16 GB: dfl_default)
    const int dfl_def = dfl_default();  // user decision 2026-12-05: DFlash2 is the Qwen4 drafter (MTP: FLASH_DFLASH=0 / fallback)
#else
    const int dfl_def = 0;
#endif
    // ([q35-dfl-ctx] not in a D3 context-parallel worker (views of a TP rank's groups): it only prefills; its block-input
    // rows go to the TP ranks' drafters, cp_tap_set)
    if (env_int("FLASH_DFLASH", dfl_def) && p_.last() && mst && !views() && !dfl_skip_) {
        std::string f = env_str("FLASH_DFLASH_MODEL") ? env_str("FLASH_DFLASH_MODEL") : "";
        std::string md;  // <model dir>
        const bool env_set = !f.empty();
        if (!env_set) {
            size_t off = 0;
            md = st.file_of(st.get("lm_head.weight").data, &off);  // <model dir>/<file>
            const size_t s1 = md.rfind('/');
            md = s1 == std::string::npos ? std::string(".") : md.substr(0, s1);
            const size_t s2 = md.rfind('/');
            const std::string par = s2 == std::string::npos ? std::string(".") : md.substr(0, s2);
            for (const std::string& c : {md + "/dflash2/model.safetensors", par + "/Qwen4-35B-A3B-DFlash2/model.safetensors"})
                if (access(c.c_str(), R_OK) == 0) { f = c; break; }
        }
        if (FILE* t = f.empty() ? nullptr : fopen(f.c_str(), "rb")) {
            fclose(t);
            dfl_want_ = true;  // [q35-dfl-rev2 L1]
            if (p_.rank == 0) fprintf(stderr, "[flash] DFlash2 drafter: %s\n", f.c_str());
            // [q35-dfl-rev M2] a truncated / foreign file: a log line, MTP (dfl_load catches its own errors)
            try {
                SafeTensors dst;
                dst.open(f);
                dfl_load(dst);
            } catch (const std::exception& e) {
                fprintf(stderr, "[flash] WARNING: GPU%d: DFlash2 drafter %s not usable (%s): MTP drafts only\n", dev_, f.c_str(), e.what());
            }
        } else if (p_.rank == 0) {
            if (env_set)
                fprintf(stderr, "[flash] WARNING: DFlash2 drafter %s (FLASH_DFLASH_MODEL) not found: MTP drafts only "
                        "(slower single-conversation decode)\n", f.c_str());
            else
                fprintf(stderr, "[flash] WARNING: DFlash2 drafter not found (%s/dflash2/model.safetensors, sibling "
                        "Qwen4-35B-A3B-DFlash2): MTP drafts only (slower single-conversation decode); download "
                        "RadixArk/Qwen4-35B-A3B-Dflash2 into %s/dflash2 or set FLASH_DFLASH_MODEL\n",
                        md.c_str(), md.c_str());
        }
    }
    // every load-time copy and conversion done before the scratch goes and inference starts (plain cudaMemcpy from
    // pageable memory may return before its DMA lands; the work streams are non-blocking)
    if (!(env_int("FLASH_LOAD_RACE", 0))) CUDA_CHECK(cudaDeviceSynchronize());
    g_s1.release();
    g_s2.release();
    g_s3.release();
    g_hs.release();
}

// one layer's local expert groups; isc[e * NGRP + g]: host-backed (cold) group
#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif
// the mapped expert tensors of a layer: read ahead (async) or faulted in (sync, sequential reads at the disk rate;
// the per-group row gather alone reads the file in strided 4 KB pieces, ~1.4 GB/s when it is not cached)
static void prefetch_experts(const SafeTensors& st, const std::string& pre, bool sync) {
    for (const char* n : {"mlp.experts.gate_up_proj.weight_packed", "mlp.experts.gate_up_proj.weight_scale",
                          "mlp.experts.down_proj.weight_packed", "mlp.experts.down_proj.weight_scale",
                          "mlp.experts.gate_up_proj.weight_hi", "mlp.experts.down_proj.weight_hi"}) {  // ([q35-int6-rev L2] INT6 high bits)
        if (!st.has(pre + n)) continue;
        const TensorInfo& t = st.get(pre + n);
        const uintptr_t a = (uintptr_t)t.data & ~(uintptr_t)4095, e = (uintptr_t)t.data + t.nbytes;
        madvise((void*)a, e - a, sync ? MADV_POPULATE_READ : MADV_WILLNEED);
    }
}

// Shared expert views (mode A stage on the card of TP rank vown_, flash.h set_views): the stage's layer li (-1: the MTP
// block) uses the TP rank's resident groups in place (its groups array, ndev and gmap indices), and every other group
// as a cold group of the stage: the TP ranks' cold groups from their pinned host copies (in each rank's cold order:
// contiguous sources, few large ring copies), then the other ranks' resident groups (in their order) from peer VRAM when
// this card has peer access to theirs, else from one pinned host copy per (rank, layer) shared by every stage.
static void set_grp_bytes_dev();
void Worker::view_groups(Layer& L, int li, const SafeTensors& st, const std::string& pre) {
    const int LI = li < 0 ? LAYERS : li, nt = (int)vtp_.size(), own = vown_;
    CHECK(own >= 0 && own < nt && vtp_[own]->device() == dev_, "flash: shared expert views: TP rank %d is not on GPU%d", own, dev_);
    std::vector<std::vector<int>> gm(nt, std::vector<int>((NE + 1) * NGRP, -1));
    for (int r = 0; r < nt; r++) {
        const Layer* T = vtp_[r]->layer_ptr(LI);
        CHECK(T->gmap, "flash: shared expert views: TP rank %d has no expert map of layer %d", r, LI);
        CUDA_CHECK(cudaMemcpy(gm[r].data(), T->gmap, gm[r].size() * 4, cudaMemcpyDeviceToHost));
    }
    const Layer& O = *vtp_[own]->layer_ptr(LI);
    L.groups = O.groups;
    L.ndev = O.ndev;
#ifdef QE_Q35
    L.wf = O.wf;  // [q35-nf4] (the INT8 shared-expert records: below)
    L.shr = O.shr;
    set_grp_bytes_dev();  // [q35-int6]
#else
    (void)st; (void)pre;
#endif
#ifdef QE_Q35
    // [q35-nf4 M1 / L1] INT8 shared expert: every shared group is local by its record (below), with no slot and no cold
    // entry: the other ranks' shared groups are not staged, cached or touched
    auto shrec = [&](int k) { return O.shr && k >= NE * NGRP; };
#else
    auto shrec = [](int) { return false; };
#endif
    std::vector<int> g((NE + 1) * NGRP, -1);
    for (int k = 0; k < (NE + 1) * NGRP; k++)
        if (shrec(k)) g[k] = 0;
        else if (gm[own][k] >= 0 && gm[own][k] < O.ndev) g[k] = gm[own][k];
    L.csrc.clear();
    L.csrc_h.clear();
    L.cdev.clear();
    L.cexp.clear();
    L.hgroups = L.hgroups_h = nullptr;
    // peer access to the TP ranks' cards (kernels read peer groups zero-copy, the ring copies them peer-to-peer)
    static const bool peer_ok = env_int("FLASH_PP_VIEW_PEER", 1) != 0;
    static std::mutex hmu;
    static std::map<const char*, char*> hcopy;  // a TP rank's resident groups of a layer -> their shared host copy
    std::vector<int> order = {own};
    for (int r = 0; r < nt; r++) if (r != own) order.push_back(r);
    int nc = 0;
    for (int r : order) {
        const Layer& T = *vtp_[r]->layer_ptr(LI);
        std::vector<std::pair<int, int>> cold, res;  // (rank's local index, group)
        for (int k = 0; k < (NE + 1) * NGRP; k++) {
            const int x = gm[r][k];
            if (x < 0 || shrec(k)) continue;
            if (x >= T.ndev) cold.push_back({x, k});
            else if (r != own) res.push_back({x, k});
        }
        std::sort(cold.begin(), cold.end());
        std::sort(res.begin(), res.end());
        for (auto& [x, k] : cold) {
            const int j = x - T.ndev;
            g[k] = O.ndev + nc++;
            L.csrc.push_back(T.csrc.empty() ? T.hgroups + (size_t)j * GRP_BYTES : T.csrc[j]);
            L.csrc_h.push_back(T.csrc_h.empty() ? T.hgroups_h + (size_t)j * GRP_BYTES : T.csrc_h[j]);
            L.cdev.push_back(0);
            L.cexp.push_back(k / NGRP);
        }
        if (res.empty()) continue;
        const int rd = vtp_[r]->device();
        int can = 0;
        bool peer = peer_ok && cudaDeviceCanAccessPeer(&can, dev_, rd) == cudaSuccess && can;
        if (peer) {
            const cudaError_t e = cudaDeviceEnablePeerAccess(rd, 0);
            peer = e == cudaSuccess || e == cudaErrorPeerAccessAlreadyEnabled;
            (void)cudaGetLastError();
        }
        const char* hbase = nullptr;
        if (!peer) {
            std::lock_guard<std::mutex> lk(hmu);
            char*& h = hcopy[T.groups];
            if (!h) {
                const size_t b = (size_t)T.ndev * GRP_BYTES;
                // (no peer access: these copies are new pinned host memory, ~2/3 of the TP experts on 3 cards; never past
                // the host's margin: the archive and the page cache need the rest)
                if (qe_hostmem::headroom(true) < b + ((size_t)4 << 30)) {  // (a clear stop, no abort)
                    fprintf(stderr, "qflash: mode A shared expert views without peer access need a pinned host copy of the other "
                            "cards' resident experts (%.1f GB more for GPU%d's layer %d), MemAvailable %.1f GB, margin %.1f GB: not "
                            "enough host memory. Use FLASH_PAR=tp, or enable P2P\n", b / 1e9, rd, LI, qe_hostmem::available() / 1e9,
                            qe_hostmem::margin() / 1e9);
                    fflush(stderr);
                    qe_log::drain();
                    _exit(3);
                }
                h = pin_host(nullptr, b, 4, false, {gpu_numa_node(rd)});
                // [win] [d3-nop2p-fix] a device-to-host copy of another card's memory runs on that card: without peer
                // access the copy from the C worker's card fails with invalid argument (WDDM, and Linux without P2P)
                {
                    int cur = 0;
                    CUDA_CHECK(cudaGetDevice(&cur));
                    CUDA_CHECK(cudaSetDevice(rd));
                    CUDA_CHECK(cudaMemcpy(h, T.groups, b, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaSetDevice(cur));
                }
                host_bytes_ += b;
            }
            hbase = h;
        }
        // [cp-host] the kernels read a host copy through its device address: the host address only where the driver maps
        // registered memory there (Linux); under WDDM / WSL2 they differ (cudaDevAttrCanUseHostPointerForRegisteredMem 0)
        const char* hdev = nullptr;
        if (!peer) {
            void* d = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&d, (void*)hbase, 0));
            hdev = (const char*)d;
        }
        for (auto& [x, k] : res) {
            g[k] = O.ndev + nc++;
            const char* a = peer ? T.groups + (size_t)x * GRP_BYTES : hbase + (size_t)x * GRP_BYTES;
            L.csrc.push_back(peer ? a : hdev + (size_t)x * GRP_BYTES);
            L.csrc_h.push_back(a);
            L.cdev.push_back(peer);
            L.cexp.push_back(k / NGRP);
        }
    }
    for (int k = 0; k < (NE + 1) * NGRP; k++)
        CHECK(g[k] >= 0, "flash: shared expert views: group %d of layer %d is on no TP rank", k, LI);
    L.ncold = nc;
    L.gmap = (int*)dalloc(kGmapBytes);
    CUDA_CHECK(cudaMemset(L.gmap, 0, kGmapBytes));
    CUDA_CHECK(cudaMemcpy(L.gmap, g.data(), g.size() * 4, cudaMemcpyHostToDevice));
#ifdef QE_Q35
    if (O.shr) {  // [q35-nf4] INT8 shared-expert records: the same-card TP rank's own, else a copy of this stage's
        const char* ptr[NGRP] = {};
        for (int gi = 0; gi < NGRP; gi++) {
            ptr[gi] = O.sh8[gi];
            if (!ptr[gi]) ptr[gi] = L.sh8[gi] = load_sh8(st, pre, gi);
        }
        CUDA_CHECK(cudaMemcpy(L.gmap + kSh8Off, ptr, sizeof ptr, cudaMemcpyHostToDevice));
    }
#endif
}

// [q35-int6] the group size on this worker's card (device code reads c_grp_bytes); also used by the INT8 group load
// of the Flash-Next build (set once from the checkpoint format, ckpt_format_init)
static void set_grp_bytes_dev() { CUDA_CHECK(cudaMemcpyToSymbol(c_grp_bytes, &g_grp_bytes, sizeof(size_t))); }

#ifdef QE_Q35
// [q35-nf4] INT4-order expert words (repack_w4: nibble j = fragment slot j | slot j + 4 << 4) -> the NF4 order of the WF 1 kernels
// (byte j = slot j | slot j + 4 << 4: one byte per fragment register; gemv_h16.cuh xh_dequant_nf4, flash_pfq.cuh
// q_dequant_nf4)
__global__ void k_nf4_order(uint32_t* __restrict__ w, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const uint32_t v = w[i];
        uint32_t o = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) o |= (((v >> (4 * j)) & 15u) | (((v >> (4 * j + 16)) & 15u) << 4)) << (8 * j);
        w[i] = o;
    }
}
// [q35-kf] the 16 kf levels x 8 in code order (fp16 bits) from the decode kernels' own byte-plane constants
// (gemv_h16.cuh kKf*): the tag of a kf layer must equal them bit for bit
static void kf_levels16(uint16_t out[16]) {
    const uint32_t lo[2] = {kKfLo0, kKfLo1}, hi[2] = {kKfHi0, kKfHi1};
    for (int m = 0; m < 8; m++) {
        const uint16_t h = (uint16_t)(((lo[m / 4] >> (8 * (m % 4))) & 0xFFu) | (((hi[m / 4] >> (8 * (m % 4))) & 0xFFu) << 8));
        out[8 + m] = h;
        out[7 - m] = (uint16_t)(h | 0x8000u);
    }
}
// [q35-nf4] the layer's routed-expert format from its tag tensor (tools/q35_nf4_build.py): 1 = NF4 (the stored levels
// must equal the kernels' table bit for bit), 0 = INT4 (no tag); and whether its shared expert comes as BF16 tensors
// (INT8 g128 at load). The WF 1 kernels read every non-INT8 group as NF4: an NF4 layer's shared expert is either BF16
// (INT8 records, A-NF4) or NF4 codes in A's INT4 container ([q35-nf4-lite], groups in slots like A's); INT4 layers
// need the INT4 shared expert. [q35-kf] 5 = kf (tag mlp.experts.kf_levels, tools/q35_nf4_build.py --kf): the WF 5 kernels,
// BF16 shared expert required (no kf-lite build exists; review L2)
// [q35-int6] 4 = INT6 (tag: the high-bit tensors `weight_hi`, tools/q35_int6_build.py; needs the INT6 group size,
// ckpt_format_init). One expert format per checkpoint for the group size: INT6 layers need an INT6 checkpoint (layer 0),
// NF4 / kf layers an INT4-size one (INT4 layers of an INT6 checkpoint load as INT6 codes)
static int nf4_layer_format(const SafeTensors& st, const std::string& pre, bool& sh8) {
    const std::string tag = pre + "mlp.experts.nf4_levels", tkf = pre + "mlp.experts.kf_levels", sp = pre + "mlp.shared_expert.";
    sh8 = !st.has(sp + "gate_up_proj.weight_packed") && st.has(sp + "gate_proj.weight");
    int wf = 0;
    const bool i6 = st.has(pre + "mlp.experts.gate_up_proj.weight_hi") || st.has(pre + "mlp.experts.down_proj.weight_hi");
    CHECK(!(st.has(tag) && st.has(tkf)), "flash: %smlp.experts: both nf4_levels and kf_levels tags", pre.c_str());
    CHECK(!(i6 && (st.has(tag) || st.has(tkf))), "flash: %s: both NF4 / kf levels and INT6 high bits", pre.c_str());
    if (i6) {
        CHECK(g_grp_bytes == GRP_BYTES6, "flash: %s: INT6 experts, but the checkpoint's layer 0 is not INT6 (one expert format "
              "per checkpoint)", pre.c_str());
        wf = 4;
        const std::string ep = pre + "mlp.experts.";
        for (int i = 0; i < 6; i++) {  // packed low nibbles, high bits, fp16 scales: gate_up [NE, 2 INTER, H / 8 | 16 | 128], down
            const bool gu = i < 3;
            const int kind = i % 3;    // 0 packed, 1 hi, 2 scale
            const std::string n = ep + (gu ? "gate_up_proj" : "down_proj") + (kind == 0 ? ".weight_packed" : kind == 1 ? ".weight_hi" : ".weight_scale");
            const long long r = gu ? 2 * INTER : H, c = (gu ? H : INTER) / (kind == 0 ? 8 : kind == 1 ? 16 : 128);
            const char* dt = kind == 2 ? "F16" : "I32";
            const TensorInfo& x = st.get(n);
            CHECK(x.dtype == dt && x.shape.size() == 3 && x.shape[0] == NE && x.shape[1] == r && x.shape[2] == c,
                  "flash: %s: %s [%d x %lld x %lld] expected", n.c_str(), dt, NE, r, c);
        }
    } else if (st.has(tag) || st.has(tkf)) {
        CHECK(g_grp_bytes == GRP_BYTES4, "flash: %s: %s experts in an INT6 checkpoint (one expert format per checkpoint)",
              pre.c_str(), st.has(tag) ? "NF4" : "kf");
        static const uint16_t want[16] = {0xc800, 0xc592, 0xc433, 0xc252, 0xc08d, 0xbdea, 0xb9d4, 0x0000,
                                          0x3918, 0x3d26, 0x3fe0, 0x4168, 0x430d, 0x4480, 0x45c9, 0x4800};
        if (st.has(tag)) {
            const TensorInfo& t = st.get(tag);
            CHECK(t.dtype == "F16" && t.nbytes == 32 && memcmp(t.data, want, 32) == 0,
                  "flash: %s: NF4 level table differs from this build's (F16 [16] = 8 x the NF4 levels expected)", tag.c_str());
            wf = 1;
        } else {
            uint16_t wkf[16];
            kf_levels16(wkf);
            const TensorInfo& t = st.get(tkf);
            CHECK(t.dtype == "F16" && t.nbytes == 32 && memcmp(t.data, wkf, 32) == 0,
                  "flash: %s: kf level table differs from this build's (F16 [16] = 8 x the kf levels, ascending, expected)", tkf.c_str());
            wf = 5;
        }
        // [q35-nf4 L5] the expert tensors' dtype and shape (a transposed or regrouped tensor of the same bytes would load
        // as garbage): gate_up [NE, 2 INTER, H / 8 | H / 128], down [NE, H, INTER / 8 | INTER / 128]
        const std::string ep = pre + "mlp.experts.";
        for (int i = 0; i < 4; i++) {
            const bool gu = i < 2, pk = (i & 1) == 0;
            const std::string n = ep + (gu ? "gate_up_proj" : "down_proj") + (pk ? ".weight_packed" : ".weight_scale");
            const long long r = gu ? 2 * INTER : H, c = (gu ? H : INTER) / (pk ? 8 : 128);
            const TensorInfo& x = st.get(n);
            CHECK(x.dtype == (pk ? "I32" : "F16") && x.shape.size() == 3 && x.shape[0] == NE && x.shape[1] == r && x.shape[2] == c,
                  "flash: %s: %s [%d x %lld x %lld] expected", n.c_str(), pk ? "I32" : "F16", NE, r, c);
        }
    }
    CHECK(wf != 0 || !sh8, "flash: %s: a BF16 shared expert (INT8 at load) needs this layer's experts as NF4 / kf / INT6 "
          "(they are INT4; [q35-int6-rev L8] also in an INT6 checkpoint)", pre.c_str());
    // [q35-kf-rev L2] no converter makes kf-coded shared experts: a packed (INT4) shared expert next to kf experts would be
    // decoded through the kf table (silent quality loss), so a kf layer needs the BF16 shared expert
    CHECK(wf != 5 || sh8, "flash: %s: kf experts need the BF16 shared expert (%sgate_proj.weight; a packed shared expert would be "
          "read as kf codes)", pre.c_str(), sp.c_str());
    CHECK(sh8 || st.has(sp + "gate_up_proj.weight_packed"), "flash: %s: no shared expert (%sgate_up_proj.weight_packed or "
          "gate_proj.weight)", pre.c_str(), sp.c_str());
    if (sh8)
        for (const char* n : {"gate_proj.weight", "up_proj.weight", "down_proj.weight"}) {
            const TensorInfo& t = st.get(sp + n);
            const long long r = n[0] == 'd' ? H : INTER, c = n[0] == 'd' ? INTER : H;  // ([q35-nf4 L7] shape, not only bytes)
            CHECK(t.dtype == "BF16" && t.shape.size() == 2 && t.shape[0] == r && t.shape[1] == c, "flash: %s%s: BF16 [%lld x %lld] expected",
                  sp.c_str(), n, r, c);
        }
    return wf;
}
// [q35-nf4] one INT8 shared-expert record (flash.h SH8_*) of group g from the layer's BF16 tensors: gate rows / up rows
// [128 g, 128 g + 128) GLU-interleaved per 16-row tile (8 gate, then the 8 matching up rows), down columns [128 g, +128);
// quantize_w8 (RTN g128, bf16 scale absmax / 127) into the W8 layout
char* Worker::load_sh8(const SafeTensors& st, const std::string& pre, int g) {
    const std::string sp = pre + "mlp.shared_expert.";
    const bf16* gp = B(st, sp + "gate_proj.weight");
    const bf16* up = B(st, sp + "up_proj.weight");
    const bf16* dp = B(st, sp + "down_proj.weight");
    std::vector<bf16> hg((size_t)2 * GRP * H), hd((size_t)H * GRP);
    for (int t = 0; t < 2 * GRP / 16; t++)
        for (int i = 0; i < 8; i++) {
            memcpy(&hg[(size_t)(16 * t + i) * H], gp + (size_t)(g * GRP + 8 * t + i) * H, (size_t)H * 2);
            memcpy(&hg[(size_t)(16 * t + 8 + i) * H], up + (size_t)(g * GRP + 8 * t + i) * H, (size_t)H * 2);
        }
    for (int r = 0; r < H; r++) memcpy(&hd[(size_t)r * GRP], dp + (size_t)r * INTER + g * GRP, (size_t)GRP * 2);
    char* rec = (char*)dalloc(SH8_BYTES);
    bf16* d = (bf16*)g_s1.get(hg.size() * 2 + hd.size() * 2);
    CUDA_CHECK(cudaMemcpyAsync(d, hg.data(), hg.size() * 2, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync(d + hg.size(), hd.data(), hd.size() * 2, cudaMemcpyHostToDevice, st_));
    quantize_w8(d, 2 * GRP, H, (uint4*)rec, (bf16*)(rec + SH8_GQ), st_);
    quantize_w8(d + hg.size(), H, GRP, (uint4*)(rec + SH8_GQ + SH8_GS), (bf16*)(rec + SH8_GQ + SH8_GS + SH8_DQ), st_);
    CUDA_CHECK(cudaStreamSynchronize(st_));
    return rec;
}
#endif
void Worker::load_groups(const SafeTensors& st, Layer& L, const std::string& pre, const std::vector<char>& isc) {
    const bool int8 = g_int8();
    prefetch_experts(st, pre, true);
#ifdef QE_Q35
    bool sh8 = false;  // [q35-nf4] the shared expert as INT8 records (its group slots stay unused)
    L.wf = nf4_layer_format(st, pre, sh8);
    L.shr = sh8;
    set_grp_bytes_dev();
    // [q35-int6] INT6 groups in this process: an INT4 layer (the MTP block) or INT4 shared expert is stored as INT6 codes
    // c = w + 32 (lossless codes; prefill products are the INT4 kernel's exactly, decode's fp16 MMA partial sums are 4x
    // smaller, so they match the INT4 kernel's except where those partials fall into the fp16 subnormal range)
    const bool i6 = g_grp_bytes == GRP_BYTES6;
    CHECK(!i6 || L.wf == 0 || L.wf == 4, "flash: %s: NF4 / kf experts in an INT6 checkpoint", pre.c_str());
    if (i6) L.wf = 4;
#else
    constexpr bool sh8 = false;
    constexpr bool i6 = false;
#endif
    set_grp_bytes_dev();  // the group size on this card's device (INT8 checkpoints: 998,400 B groups)
    if (int8) L.wf = 1;   // INT8 experts: the W8 record path (job_s8 bit 0, the WF 1 kernels)
    // local expert groups: gate rows [128g, 128g + 128) + up rows [640 + 128g, ...) GLU-interleaved, down
    // columns [128g, 128g + 128); the shared expert (512) from its own tensors (same layout, 1 expert)
    // cold experts (routing statistics, --cold): their groups in pinned host memory, read over PCIe
    // [q35-nf4 M1] an INT8 shared expert: its local groups get no slot (no INT4 bytes, not cold, not in the VMM chunks);
    // their gmap entry 0 only marks them local, the job builders take the record (flash.h grp_job)
    // ([disk-tier-r45fix] src/cold_groups.h, unit-tested: the cold list leaves the INT8 shared-expert records out, also with nl = 0)
    qe_cold::Lists cl = qe_cold::build(NE, NGRP, sh8, [&](int k) { return p_.gcard[k] == p_.rank; }, [&](int k) { return isc[k] != 0; });
    std::vector<int>& gm = cl.gm;
    const int nl = cl.nl, nh = cl.nh;
    L.cexp = cl.cexp;
    L.ncold = nh;
    L.cgk = cl.cgk;  // [disk-tier-r3]
    const bool dt = dt_ && &L != &mtp_;  // [disk-tier-r2 / r3] cold groups live in the group file (+ the RAM tier), not pinned here
    bool dt_write = dt && dt_wb_;  // the first start: this load writes them
    {  // the resident groups in VMM chunks (VRAM pressure while serving: vram_reclaim); hotness: the router prior
        const int li = &L == &mtp_ ? LAYERS : (int)(&L - L_.data());
        std::vector<double> hot;
        for (int k = 0; k < (NE + 1) * NGRP; k++)
            if (gm[k] >= 0 && gm[k] < nl && !(sh8 && k >= NE * NGRP)) {
                const int e = k / NGRP;
                hot.push_back(e == NE ? 1e30 : li < LAYERS && (int)ec_prior_.size() == LAYERS * NE ? ec_prior_[(size_t)li * NE + e] : 1.0);
            }
        L.groups = nl ? vmm_groups((size_t)nl * GRP_BYTES, hot) : nullptr;
        // [small-vram] nl = 0 (one small card, INT8 shared-expert records: no routed group of this layer resident) is no
        // allocation: cudaMalloc(0) gives a null pointer, which dalloc took for out of memory (A-KF on an 8 GB card: exit 3
        // at load with 2 GB free). No kernel reads L.groups without a resident group (gm < ndev = 0)
        if (!L.groups && nl) L.groups = (char*)dalloc((size_t)nl * GRP_BYTES);
    }
    L.ndev = nl;
    if (nh && !dt) {
        char* hp;
        hp = pin_host(nullptr, (size_t)nh * GRP_BYTES, 4, false, {gpu_numa_node(dev_)});  // the card's NUMA node
        CUDA_CHECK(cudaHostGetDevicePointer((void**)&L.hgroups, hp, 0));
        L.hgroups_h = hp;
        host_bytes_ += (size_t)nh * GRP_BYTES;
    }
    L.gmap = (int*)dalloc(kGmapBytes);
    CUDA_CHECK(cudaMemset(L.gmap, 0, kGmapBytes));
    CUDA_CHECK(cudaMemcpy(L.gmap, gm.data(), gm.size() * 4, cudaMemcpyHostToDevice));
#ifdef QE_Q35
    if (sh8) {  // [q35-nf4] this card's shared-expert groups as INT8 records; their pointers after the map
        // (load_sh8 stages in g_s1: sized here for the group staging below too, so it is allocated once per layer)
        const size_t SG8 = ((size_t)2 * GRP * (H / 8) * 4 + (size_t)2 * GRP * (H / 128) * 2 + (size_t)H * (GRP / 8) * 4 + (size_t)H * 2 +
                            (i6 ? (size_t)2 * GRP * (H / 16) * 4 + (size_t)H * (GRP / 16) * 4 : 0) + 255) / 256 * 256;
        g_s1.get(2 * 64 * SG8);
        const char* ptr[NGRP] = {};
        for (int g = 0; g < NGRP; g++)
            if (gm[NE * NGRP + g] >= 0) ptr[g] = L.sh8[g] = load_sh8(st, pre, g);
        CUDA_CHECK(cudaMemcpy(L.gmap + kSh8Off, ptr, sizeof ptr, cudaMemcpyHostToDevice));
    }
#endif
    const std::string ep = pre + "mlp.experts.", sp = pre + "mlp.shared_expert.";
    // (the INT8 checkpoint stores the shared expert as separate gate / up / down matrices: the gather reassembles the
    // group records from gate_proj for the gate half and up_proj for the up half, q[1][0..1] carries gate / its scale)
    const TensorInfo* q[2][4] = {{&T(st, ep + "gate_up_proj.weight_packed"), &T(st, ep + "gate_up_proj.weight_scale"),
                                  &T(st, ep + "down_proj.weight_packed"), &T(st, ep + "down_proj.weight_scale")},
                                 {sh8 ? nullptr : &T(st, sp + (int8 ? "gate_proj." : "gate_up_proj.") + "weight_packed"),
                                  sh8 ? nullptr : &T(st, sp + (int8 ? "gate_proj." : "gate_up_proj.") + "weight_scale"),
                                  sh8 ? nullptr : &T(st, sp + "down_proj.weight_packed"),
                                  sh8 ? nullptr : &T(st, sp + "down_proj.weight_scale")}};
    const TensorInfo* upq = int8 ? &T(st, sp + "up_proj.weight_packed") : nullptr;  // (the up half of the shared group)
    const TensorInfo* ups = int8 ? &T(st, sp + "up_proj.weight_scale") : nullptr;
    if (int8) {  // the five converted expert tensors, against the shapes the checkpoint header records
        checkpoint_detail::validate_int8_tensor(st, ep + "gate_up_proj", {(long long)NE, (long long)2 * INTER, (long long)H});
        checkpoint_detail::validate_int8_tensor(st, ep + "down_proj", {(long long)NE, (long long)H, (long long)INTER});
        checkpoint_detail::validate_int8_tensor(st, sp + "gate_proj", {INTER, H});
        checkpoint_detail::validate_int8_tensor(st, sp + "up_proj", {INTER, H});
        checkpoint_detail::validate_int8_tensor(st, sp + "down_proj", {H, INTER});
    }
    // staging of CH groups per batch, one record per group: gate_up rows [256][320] int32 + [256][20] f16, down
    // [2560][16] int32 + [2560][1] f16. Two pinned host + device buffers: the gather of batch j + 1 (FLASH_LOAD_THREADS
    // threads, the small row copies out of the mapped file are the cost) overlaps the copy and repack of batch j
    constexpr int CH = 64;
    const int pack = int8 ? 4 : 8;  // codes per int32 staging word (INT4 nibbles / INT8 offset-binary bytes)
    const size_t gqw = (size_t)2 * GRP * (H / pack), gsw = (size_t)2 * GRP * (H / 128);
    const size_t dqw = (size_t)H * (GRP / pack), dsw = (size_t)H;
    // [q35-int6] + the high bits (2-bit fields, 16 per int32 in column order; gate_up rows already GLU-interleaved)
    const size_t ghw = i6 ? (size_t)2 * GRP * (H / 16) : 0, dhw = i6 ? (size_t)H * (GRP / 16) : 0;
    const size_t SG = (gqw * 4 + gsw * 2 + dqw * 4 + dsw * 2 + ghw * 4 + dhw * 4 + 255) / 256 * 256;
    // ([q35-int6-rev L7] 2 x CH x SG device: 52 MB INT4, 77 MB INT6, freed at the end of each layer; in the deferred load it
    // sits in the still unallocated staging-ring room (pfs_resv_) or the load margin, >= 256 MB by default)
#ifdef QE_Q35
    const TensorInfo* qh[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};  // [routed / shared][gate_up / down] weight_hi
    if (i6)
        for (int sh = 0; sh < 2; sh++) {
            if (sh && sh8) continue;
            const std::string b = sh ? sp : ep;
            if (st.has(b + "gate_up_proj.weight_hi")) {
                qh[sh][0] = &T(st, b + "gate_up_proj.weight_hi");
                qh[sh][1] = &T(st, b + "down_proj.weight_hi");
                CHECK(!sh || (qh[1][0]->nbytes == (size_t)2 * INTER * (H / 16) * 4 && qh[1][1]->nbytes == (size_t)H * (INTER / 16) * 4),
                      "flash: %s: INT6 shared expert high bits: I32 [2 x %d x %d] / [%d x %d] expected", b.c_str(), INTER, H / 16, H, INTER / 16);
            }
        }
#endif
    static const int nth = env_set("FLASH_LOAD_THREADS") ? std::max(1, env_int("FLASH_LOAD_THREADS", 8)) : 8;
    std::vector<int> ks;
    for (int k = 0; k < (NE + 1) * NGRP; k++)
        if (gm[k] >= 0 && !(sh8 && k >= NE * NGRP) && !(dt && !dt_write && gm[k] >= nl))  // ([disk-tier-r2] a reused file: no
            ks.push_back(k);  // ([q35-nf4] INT8 shared expert: records above)                    // cold gather / repack)
    // [disk-tier-r23fix] (review M2) the first layer loaded with a reused group file: up to 3 of its cold groups (none: resident
    // ones) are re-derived first (gather + repack as below) and compared with the file; a stale file is rewritten by this load
    // (nothing was skipped before this layer)
    std::vector<int> probe;
    if (dt && !dt_write && dt_probe_due()) {
        const std::vector<int>& from = !L.cgk.empty() ? L.cgk : ks;
        if (!from.empty())
            for (size_t q : {(size_t)0, from.size() / 2, from.size() - 1})
                if (probe.empty() || probe.back() != from[q]) probe.push_back(from[q]);
    }
    if (ks.empty() && probe.empty()) { g_s1.release(); return; }
    const int dt_li = (int)(&L - L_.data());
    char* hbuf = g_hs.get(2 * CH * SG);
    char* dbuf = (char*)g_s1.get(2 * CH * SG);
    char* tmp = int8 ? nullptr : (char*)g_s2.get(gqw * 4 + gsw * 2);
    cudaEvent_t ev[2];
    for (auto& x : ev) CUDA_CHECK(cudaEventCreateWithFlags(&x, cudaEventDisableTiming));
    bool rec[2] = {false, false};
    // the INT8 checkpoints store the codes offset-binary (u = w + 128, compressed-tensors): the staging copy
    // converts them (word-wise XOR 0x80) to the two's-complement domain main's tile_w8 tiling serves
    auto copy_codes = [&](void* dst, const void* src, size_t bytes) {
        if (!int8) { memcpy(dst, src, bytes); return; }
        const uint64_t* s = (const uint64_t*)src;
        uint64_t* d = (uint64_t*)dst;
        for (size_t j = 0, e = bytes / 8; j < e; j++) d[j] = s[j] ^ 0x8080808080808080ull;
    };
    auto gather = [&](int k, char* o) {  // one group's rows into its staging record
        int32_t* hgq = (int32_t*)o;
        uint16_t* hgs = (uint16_t*)(hgq + gqw);
        int32_t* hdq = (int32_t*)(hgs + gsw);
        uint16_t* hds = (uint16_t*)(hdq + dqw);
        const int e = k / NGRP, g = k % NGRP, sh = e == NE, ee = sh ? 0 : e;
        const char* gq = q[sh][0]->data + (size_t)ee * 2 * INTER * (H / pack) * 4;
        const char* gs = q[sh][1]->data + (size_t)ee * 2 * INTER * (H / 128) * 2;
        for (int half = 0; half < 2; half++) {
            const bool separate = int8 && sh && half;
            const char* gsrc = separate ? upq->data : gq;
            const char* ssrc = separate ? ups->data : gs;
            const int row0 = (int8 && sh ? 0 : half * INTER) + g * GRP;
            for (int i = 0; i < GRP; i++) {
                const int row = row0 + i;
                const int dest = int8 ? (i / 8) * 16 + half * 8 + i % 8 : half * GRP + i;
                copy_codes(&hgq[(size_t)dest * (H / pack)], gsrc + (size_t)row * (H / pack) * 4, (size_t)(H / pack) * 4);
                memcpy(&hgs[(size_t)dest * (H / 128)], ssrc + (size_t)row * (H / 128) * 2, (size_t)(H / 128) * 2);
            }
        }
        const char* dq = q[sh][2]->data + (size_t)ee * H * (INTER / pack) * 4;
        const char* ds = q[sh][3]->data + (size_t)ee * H * (INTER / 128) * 2;
        for (int row = 0; row < H; row++) {
            copy_codes(&hdq[(size_t)row * (GRP / pack)], dq + ((size_t)row * (INTER / pack) + g * (GRP / pack)) * 4, (size_t)(GRP / pack) * 4);
            hds[row] = *(const uint16_t*)(ds + ((size_t)row * (INTER / 128) + g) * 2);
        }
#ifdef QE_Q35
        if (!i6) return;
        // [q35-int6] high bits: gate_up rows in the GLU-interleaved order of glu_interleave_rows (16-row tile t: gate rows
        // 8t.., then up rows 8t..), down columns [128 g, +128); an INT4 source (no weight_hi): codes w + 32 = u + 24, its
        // low nibbles rewritten in place
        uint32_t* hgh = (uint32_t*)(hds + dsw);
        uint32_t* hdh = hgh + ghw;
        if (qh[sh][0]) {
            const char* gh = qh[sh][0]->data + (size_t)ee * 2 * INTER * (H / 16) * 4;
            for (int dr = 0; dr < 2 * GRP; dr++) {
                const int t = dr / 16, j = dr % 16;
                const int row = (j < 8 ? 0 : INTER) + g * GRP + 8 * t + (j & 7);
                memcpy(&hgh[(size_t)dr * (H / 16)], gh + (size_t)row * (H / 16) * 4, H / 4);
            }
            const char* dh = qh[sh][1]->data + (size_t)ee * H * (INTER / 16) * 4;
            for (int row = 0; row < H; row++)
                memcpy(&hdh[(size_t)row * (GRP / 16)], dh + ((size_t)row * (INTER / 16) + g * (GRP / 16)) * 4, GRP / 4);
        } else {
            auto cvt = [](uint32_t* lo, uint32_t* hi, size_t nw) {  // nw low words (8 nibbles) -> nw / 2 high words
                for (size_t w = 0; w < nw; w++) {
                    uint32_t l = 0, h = 0;
                    for (int j = 0; j < 8; j++) {
                        const uint32_t c = ((lo[w] >> (4 * j)) & 15u) + 24u;
                        l |= (c & 15u) << (4 * j);
                        h |= (c >> 4) << (2 * (8 * (w & 1) + j));
                    }
                    lo[w] = l;
                    if (w & 1) hi[w / 2] |= h;
                    else hi[w / 2] = h;
                }
            };
            for (int dr = 0; dr < 2 * GRP; dr++) {  // (the low rows are in source order: GLU-interleave the high rows here)
                const int t = dr / 16, j = dr % 16;
                const int sr = (j < 8 ? 0 : GRP) + 8 * t + (j & 7);
                cvt((uint32_t*)&hgq[(size_t)sr * (H / 8)], &hgh[(size_t)dr * (H / 16)], H / 8);
            }
            for (int row = 0; row < H; row++) cvt((uint32_t*)&hdq[(size_t)row * (GRP / 8)], &hdh[(size_t)row * (GRP / 16)], GRP / 8);
        }
#endif
    };
    size_t bi = 0;
    // the groups kv in batches of CH; pdst ([disk-tier-r23fix] probe): cold groups go to pdst + b x GRP_BYTES, nothing is written
    auto batches = [&](const std::vector<int>& kv, char* pdst) {
    for (size_t j0 = 0; j0 < kv.size(); j0 += CH, bi ^= 1) {
        const int n = (int)std::min<size_t>(CH, kv.size() - j0);
        double ta = now_s();
        if (rec[bi]) CUDA_CHECK(cudaEventSynchronize(ev[bi]));  // the copy out of this host buffer is done
        g_tw += now_s() - ta, ta = now_s();
        char* hb = hbuf + bi * CH * SG;
        char* db = dbuf + bi * CH * SG;
        {
            std::vector<std::thread> th;
            const int t_n = std::min(nth, n);
            for (int t = 0; t < t_n; t++)
                th.emplace_back([&, t] {
                    for (int b = t; b < n; b += t_n) gather(kv[j0 + b], hb + (size_t)b * SG);
                });
            for (auto& x : th) x.join();
        }
        g_tg += now_s() - ta, ta = now_s();
        CUDA_CHECK(cudaMemcpyAsync(db, hb, (size_t)n * SG, cudaMemcpyHostToDevice, st_));
        std::vector<std::pair<int, char*>> dt_kb;  // [disk-tier-r2] this batch's groups for the file
        std::vector<char> dt_cold;
        for (int b = 0; b < n; b++) {
            const int k = kv[j0 + b];
            const bool host_group = gm[k] >= L.ndev && !pdst && L.hgroups_h;  // (INT8 records are repacked on the card:
            char* dst = gm[k] < L.ndev ? L.groups + (size_t)gm[k] * GRP_BYTES  // the host copy is written back after)
                        : pdst        ? pdst + (size_t)b * GRP_BYTES     // (the probe: a few cold groups of a reused file)
                        : dt_write    ? dt_wbd_ + (size_t)b * GRP_BYTES  // (the write bounce: CH <= 64 groups)
                                      : L.hgroups + (size_t)(gm[k] - L.ndev) * GRP_BYTES;
            if (dt_write && !pdst) { dt_kb.push_back({k, dst}); dt_cold.push_back(gm[k] >= L.ndev); }
            int32_t* dgq = (int32_t*)(db + (size_t)b * SG);
            uint16_t* dgs = (uint16_t*)(dgq + gqw);
            int32_t* ddq = (int32_t*)(dgs + gsw);
            uint16_t* dds = (uint16_t*)(ddq + dqw);
            if (int8) {  // the staging rows (already GLU-interleaved, codes in two's complement) through main's tiling
                tile_w8((const int8_t*)dgq, (const bf16*)dgs, 2 * GRP, H, (uint4*)dst, (bf16*)(dst + ExpertLayout<8>::gs), st_);
                tile_w8((const int8_t*)ddq, (const bf16*)dds, H, GRP, (uint4*)(dst + ExpertLayout<8>::dq), (bf16*)(dst + ExpertLayout<8>::ds), st_);
                if (host_group) CUDA_CHECK(cudaMemcpyAsync(L.hgroups_h + (size_t)(gm[k] - L.ndev) * GRP_BYTES, dst, GRP_BYTES, cudaMemcpyDeviceToHost, st_));
            } else {
            glu_interleave_rows(dgq, (const bf16*)dgs, 2 * GRP, H, (int32_t*)tmp, (bf16*)(tmp + gqw * 4), st_);
            repack_w4((const int32_t*)tmp, (const bf16*)(tmp + gqw * 4), 2 * GRP, H, (uint4*)dst, (bf16*)(dst + GG_Q), st_);
            repack_w4(ddq, (const bf16*)dds, H, GRP, (uint4*)(dst + GG_Q + GG_S), (bf16*)(dst + GG_Q + GG_S + GD_Q), st_);
#ifdef QE_Q35
            if (L.wf == 1) {  // [q35-nf4] the codes in the NF4 kernels' order
                k_nf4_order<<<64, 256, 0, st_>>>((uint32_t*)dst, GG_Q / 4);
                k_nf4_order<<<64, 256, 0, st_>>>((uint32_t*)(dst + GG_Q + GG_S), GD_Q / 4);
            } else if (L.wf == 5) {  // [q35-kf] the kf word layout
                k_kf_order<<<64, 256, 0, st_>>>((uint32_t*)dst, GG_Q / 4);
                k_kf_order<<<64, 256, 0, st_>>>((uint32_t*)(dst + GG_Q + GG_S), GD_Q / 4);
            }
            if (i6) {  // [q35-int6] the high-bit planes behind the INT4 group bytes
                const uint32_t* dgh = (const uint32_t*)(dds + dsw);
                k_i6_hi<<<(unsigned)((2 * GRP * H / 32 + 255) / 256), 256, 0, st_>>>(dgh, 2 * GRP, H, (uint2*)(dst + I6_GH_OFF));
                k_i6_hi<<<(unsigned)((H * GRP / 32 + 255) / 256), 256, 0, st_>>>(dgh + ghw, H, GRP, (uint2*)(dst + GRP_BYTES4 + GG_H));
            }
#endif
        }
        }
        CUDA_CHECK(cudaEventRecord(ev[bi], st_));
        rec[bi] = true;
        if (dt_write && !pdst) dt_write_batch(dt_li, dt_kb, dt_cold);  // (syncs the stream: the bounce is reused by the next batch)
        g_tl += now_s() - ta;
    }
    };
    if (!probe.empty()) {
        char *ph = nullptr, *pd = nullptr;
        CUDA_CHECK(cudaHostAlloc((void**)&ph, probe.size() * GRP_BYTES, cudaHostAllocMapped | cudaHostAllocPortable));
        CUDA_CHECK(cudaHostGetDevicePointer((void**)&pd, ph, 0));
        batches(probe, pd);
        CUDA_CHECK(cudaStreamSynchronize(st_));
        std::vector<const char*> src;
        for (size_t b = 0; b < probe.size(); b++)
            src.push_back(gm[probe[b]] < L.ndev ? L.groups + (size_t)gm[probe[b]] * GRP_BYTES : pd + b * GRP_BYTES);
        const bool same = dt_probe(dt_li, probe, src);
        CUDA_CHECK(cudaFreeHost(ph));
        if (!same) {  // a new file from this layer on: every group of the layer through the write path
            dt_rewrite();
            dt_write = true;
            ks.clear();
            for (int k = 0; k < (NE + 1) * NGRP; k++)
                if (gm[k] >= 0 && !(sh8 && k >= NE * NGRP)) ks.push_back(k);
        }
    }
    batches(ks, nullptr);
    CUDA_CHECK(cudaStreamSynchronize(st_));
    for (auto& x : ev) CUDA_CHECK(cudaEventDestroy(x));
    g_s1.release();
    if (int8) {
        g_s3.release();
        fprintf(stderr, "[flash] GPU%d %s native W8 experts: %d device + %d host groups, stride %zu; BF16 scales preserved\n", dev_, pre.c_str(), nl, nh, GRP_BYTES);
    }
    g_s2.release();
}

// FLASH_KV=ram (KV of the QSA layers in pinned host RAM, VRAM block cache) | vram (the pool in VRAM, as before);
// FLASH_KV_STREAM=0/1 is the older spelling
bool kv_ram_mode() {
    if (const char* v = env_str("FLASH_KV")) {
        if (!strcmp(v, "ram")) return true;
        if (!strcmp(v, "vram")) return false;
        fprintf(stderr, "[flash] FLASH_KV=%s: expected ram or vram (default used)\n", v);
    }
    if (env_set("FLASH_KV_STREAM")) return env_int("FLASH_KV_STREAM", kKvRamDefault) != 0;
    return kKvRamDefault;
}
// FLASH_KV_BITS=4: the 4-bit K / V cache ([qfn-kv4-real], opt-in; 8 or unset: FP8; Qwen4 too, [q4-kv4]). Only the default
// attention kernels read it (k_qsa_attn_tc2 dense prefill, k_qsa_dec decode / verify / prefill rows, k_qsa_pfsel; the
// Qwen4-only prefill-row kernels k_qsa_rowt / k_qsa_rowp are FP8-only, so Qwen4 prefill rows take k_qsa_dec: 110K prompt
// 11.2 vs 11.5 s with FP8): an environment that
// picks another kernel keeps the FP8 cache, with a log line (never a start refusal). Resolved once per process, before
// any plan sizes the pool (qe_create / flash_run main call it first).
bool kv4_mode() {
    static const bool on = [] {
        const int b = env_int("FLASH_KV_BITS", 8);
        if (b == 8) return false;
        if (b != 4) {
            fprintf(stderr, "[flash] FLASH_KV_BITS=%d: expected 4 or 8; the KV cache stays FP8\n", b);
            return false;
        }
        const char* why = nullptr;
        if (env_int("FLASH_QSA_A", 0)) why = "FLASH_QSA_A (no 4-bit reader in k_qsa_attn)";
        else if (env_set("FLASH_ATTN_TC") && env_int("FLASH_ATTN_TC", 2) != 2) why = "FLASH_ATTN_TC other than 2 (no 4-bit reader in the old kernels)";
        else if (!env_int("FLASH_ATTN_DEC", 1)) why = "FLASH_ATTN_DEC=0 (no 4-bit reader in the old decode kernels)";
        else if (env_str("FLASH_DEC_NOPF")) why = "FLASH_DEC_NOPF (no 4-bit reader in the old prefill-row kernels)";
        else if (env_int("FLASH_KV4_EMU", 0)) why = "FLASH_KV4_EMU (the emulation writes the FP8 cache)";
        if (why) {
            fprintf(stderr, "[flash] FLASH_KV_BITS=4 with %s: the KV cache stays FP8\n", why);
            return false;
        }
        fprintf(stderr, "[flash] FLASH_KV_BITS=4: 4-bit K / V cache (Hadamard-rotated q / K / V, groups of 32 with fp16 scales; "
                "576 instead of 1,040 B per layer and token)\n");
        return true;
    }();
    static const bool set = (flash_pp::kv_layer_bytes() = on ? 576.0 : 1040.0, true);
    (void)set;
    return on;
}
// size of the RAM pool, all conversations together: FLASH_KV_RAM_TOKENS (10000000, 10M, 1.5M, 500k; default
// kKvRamDefaultTokens). Host RAM per token: KV_LAYERS x 1,040 B (fp8 K / V + scales; 4-bit 576 B): Flash-Next 13 layers =
// 13,520 B, Qwen4 11 = 11,440 B for the whole machine (2 or 3 cards alike: each card holds its share of the positions).
constexpr long long kKvRamDefaultTokens = 1000000;
static long long g_kv_ram_plan = -1;
void set_kv_ram_plan(long long tokens) { g_kv_ram_plan = tokens; }
long long kv_ram_plan() { return g_kv_ram_plan; }
static int g_kv_worst_nq = 0;
void set_kv_worst_nq(int n) { g_kv_worst_nq = n; }  // the pipeline pool clamp (Worker::alloc_state)
long long kv_ram_tokens() {
    // empty = unset (src/env.h); a value that does not parse (no number, junk after the k/M/G suffix): warning + default
    auto num = [](const char* v, double* x) {
        char* e = nullptr;
        *x = strtod(v, &e);
        if (!e || e == v) return false;
        if (*e == 'k' || *e == 'K') *x *= 1e3, ++e;
        else if (*e == 'm' || *e == 'M') *x *= 1e6, ++e;
        else if (*e == 'g' || *e == 'G') *x *= 1e9, ++e;
        return qe_env_detail::tail_ok(e);
    };
    const char* name = env_set("FLASH_KV_RAM_TOKENS") ? "FLASH_KV_RAM_TOKENS" : "FLASH_KV_STREAM_CTX";
    const char* v = env_str(name);
    if (!v) return kKvRamDefaultTokens;
    double x = 0;
    if (!num(v, &x)) {
        qe_env_detail::warn(name, v, "a token count (10000000, 10M, 1.5M, 500k)");
        return kKvRamDefaultTokens;
    }
    return std::max(0LL, (long long)x);
}

void Worker::alloc_full(Layer& L) {
    if (kvs_) {  // KV streaming: device K / V = block cache (P blocks) + expert-cache tail, host rows of the whole pool
        L.kc = (uint8_t*)dalloc((size_t)srows_ * NKV * kv_hb());
        L.vc = (uint8_t*)dalloc((size_t)srows_ * NKV * kv_hb());
        lend_own_.push_back({(uintptr_t)L.kc, 0});
        lend_own_.push_back({(uintptr_t)L.vc, 0});
        L.ks = (float*)dalloc((size_t)kvs_P_ * IDX_R * NKV * 4 * kv_sf());
        L.vs = (float*)dalloc((size_t)kvs_P_ * IDX_R * NKV * 4 * kv_sf());
        L.ikb = (bf16*)dalloc((size_t)(rows_ / IDX_R) * IDX_HD * 2);
        lend_own_.push_back({(uintptr_t)L.ikb, 0});
        L.ik_tail = (float*)dalloc(IDX_TAIL * IDX_HD * 4);
        KvPool& k = L.kvp;
        auto hal = [&](size_t row) {
            const size_t n = (size_t)rows_ * row;
            if (kvh_lazy_) {  // address space only; pinned slab by slab (kv_host_ensure)
                void* h = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
                CHECK(h != MAP_FAILED, "flash: KV in RAM: cannot reserve %.1f GB of address space", n / 1e9);
                kvh_arr_.push_back({(char*)h, row});
                return h;
            }
            void* h = nullptr;
            // (charged while it is touched: pins of other load threads starting next to it see it, review M4)
            qe_hostmem::PinCharge charge(n);
            CUDA_CHECK(cudaHostAlloc(&h, n, cudaHostAllocMapped | cudaHostAllocPortable));
            memset(h, 0, n);
            charge.touched(n);
            void* d = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&d, h, 0));
            kvs_host_ += n;
            return d;
        };
        k.m.hk = (uint8_t*)hal((size_t)NKV * kv_hb());
        k.m.hv = (uint8_t*)hal((size_t)NKV * kv_hb());
        k.m.hks = (float*)hal((size_t)NKV * 4 * kv_sf());
        k.m.hvs = (float*)hal((size_t)NKV * 4 * kv_sf());
        k.pt = (int*)dalloc((size_t)(rows_ / IDX_R) * 4);
        CUDA_CHECK(cudaMemset(k.pt, 0xff, (size_t)(rows_ / IDX_R) * 4));
        k.m.pt = k.pt;
        k.P = kvs_P_;
        k.st = (unsigned long long*)dalloc((size_t)kvs_P_ * 8);
        {
            std::vector<unsigned long long> v((size_t)kvs_P_, 0xffffffffull);
            CUDA_CHECK(cudaMemcpy(k.st, v.data(), v.size() * 8, cudaMemcpyHostToDevice));
        }
        k.ctl = (unsigned*)dalloc(8 * 4);
        CUDA_CHECK(cudaMemset(k.ctl, 0, 8 * 4));
        k.kc = L.kc; k.vc = L.vc; k.ks = L.ks; k.vs = L.vs;
        k.k4 = kv4_;
        return;
    }
    if (!arena_.empty() && cpdyn_) {  // [q4cp-tp] K / V: address space only, mapped per prompt (cp_take)
        const size_t asz = (size_t)rows_ * NKV * kv_hb(), g = arena_g_, res = (asz + g - 1) / g * g;
        for (int k = 0; k < 2; k++) {
            CUdeviceptr va = 0;
            CHECK(cuMemAddressReserve(&va, res, g, 0, 0) == CUDA_SUCCESS, "flash: context-parallel K / V: address reserve failed");
            cp_kvva_.push_back((unsigned long long)va);
            cp_kvmap_.push_back(0);
            (k ? L.vc : L.kc) = (uint8_t*)(uintptr_t)va;
        }
        cp_kvres_ = res;
    } else if (!arena_.empty()) {  // [q4pp-lend] stage: K / V in the TP rank's band
        const size_t asz = (size_t)rows_ * NKV * kv_hb();
        L.kc = (uint8_t*)arena_map(asz, false);
        L.vc = (uint8_t*)arena_map(asz, false);
    } else if (lend_arr_) {  // [q4pp-lend] TP rank: own head, the stage's band, the big-batch alias tail
        const size_t asz = (size_t)rows_ * NKV * kv_hb(), vasz = (asz + al_gran_ - 1) / al_gran_ * al_gran_;
        L.kc = (uint8_t*)vmm_map3(lend_off_, lend_arr_ / al_gran_, al_arr_ / al_gran_);
        L.vc = L.kc ? (uint8_t*)vmm_map3(lend_off_, lend_arr_ / al_gran_, al_arr_ / al_gran_) : nullptr;
        CHECK(L.kc && L.vc && lend_off_ + lend_arr_ + al_arr_ == vasz, "flash: GPU%d: KV arrays with the stage band (CUDA VMM) failed", dev_);
        lend_own_.push_back({(uintptr_t)L.kc, 0});
        lend_own_.push_back({(uintptr_t)L.vc, 0});
    }
    if (!arena_.empty() || lend_arr_) {
    } else if (al_arr_) {  // the last al_arr_ bytes of K and V are also big-batch buffer rows (al_*)
        const size_t asz = (size_t)rows_ * NKV * kv_hb(), vasz = (asz + al_gran_ - 1) / al_gran_ * al_gran_;
        L.kc = (uint8_t*)vmm_map(vasz - al_arr_, al_arr_ / al_gran_, true);
        L.vc = L.kc ? (uint8_t*)vmm_map(vasz - al_arr_, al_arr_ / al_gran_, true) : nullptr;
        CHECK(L.kc && L.vc, "flash: GPU%d: KV arrays with the big-batch alias (CUDA VMM) failed; FLASH_PFB_ALIAS=0 turns it off", dev_);
        lend_own_.push_back({(uintptr_t)L.kc, 0});
        lend_own_.push_back({(uintptr_t)L.vc, 0});
    } else {
        L.kc = (uint8_t*)dalloc((size_t)rows_ * NKV * kv_hb());
        L.vc = (uint8_t*)dalloc((size_t)rows_ * NKV * kv_hb());
        lend_own_.push_back({(uintptr_t)L.kc, 0});
        lend_own_.push_back({(uintptr_t)L.vc, 0});
    }
    L.ks = (float*)dalloc((size_t)rows_ * NKV * 4 * kv_sf());
    L.vs = (float*)dalloc((size_t)rows_ * NKV * 4 * kv_sf());
    L.ikb = (bf16*)dalloc((size_t)(rows_ / IDX_R) * IDX_HD * 2);
    L.ik_tail = (float*)dalloc(IDX_TAIL * IDX_HD * 4);
}

// row sizes of the big-batch buffers (alloc_rows: R, hu, x, xh, part, y, rlog, pler; pfact_), see bt_buf
std::vector<size_t> Worker::bt_row_bytes() {
    return {(size_t)RW * 4, (size_t)HC * HCD_ROWS * 4, (size_t)H * 2, (size_t)H * 2, (size_t)H * 4, (size_t)H * 4,
            (size_t)4 * RROWS * 4, (size_t)H * 2, (size_t)(TOPK + 1) * NGRP * GRP * 2};
}
// a batch-sized buffer of n rows of rb bytes: rows past pfbn_base_ are expert-cache slots between big batches
// (bt_regs_, own memory up to pfbn_mid_), rows past pfbn_mid_ share the KV arrays' tails (al_*)
void* Worker::bt_buf(int n, size_t rb) {
    if (!arena_.empty()) return arena_map((size_t)n * rb, true);  // [q4pp-lend] stage: in the TP rank's band (zeroed at a take)
    if (al_arr_ && n > pfbn_mid_) {
        const size_t g = al_gran_, head = ((size_t)pfbn_mid_ * rb + g - 1) / g * g, tot = (size_t)n * rb;
        char* p = vmm_map(head, tot > head ? (tot - head + g - 1) / g : 0, false);
        CHECK(p, "flash: GPU%d: big-batch buffer on the KV tails (CUDA VMM) failed; FLASH_PFB_ALIAS=0 turns it off", dev_);
        lend_own_.push_back({(uintptr_t)p, (size_t)bt_own_ * rb});
        if (head > (size_t)bt_own_ * rb) bt_regs_.push_back({p + (size_t)bt_own_ * rb, head - (size_t)bt_own_ * rb});
        return p;
    }
    if (bt_gran_ && dpf_back_ && n > dpf_back_) {  // [disk-tier-r5bfix] the disk tier's big batch: rows past dpf_back_ backed later
        char* p = bt_lazy_alloc(0, dpf_back_, n, rb, (size_t)bt_own_ * rb, dpf_back_ > bt_own_);
        lend_own_.push_back({(uintptr_t)p, std::min((size_t)dpf_back_, (size_t)bt_own_) * rb});
        return p;
    }
    char* p = (char*)dalloc((size_t)n * rb);
    if (n > bt_own_) bt_regs_.push_back({p + (size_t)bt_own_ * rb, (size_t)(n - bt_own_) * rb});
    lend_own_.push_back({(uintptr_t)p, std::min((size_t)n, (size_t)bt_own_) * rb});
    return p;
}

// ---- [disk-tier-r5bfix] the disk tier's big batch, backed after the expert budget (review H1 / M1 / M2)
// R5b allocated the 8192-row batch (~79 KB per row + the MoE slot extension: ~0.47 GB on one card) before the expert budget
// whenever the tier was only *likely*. When dt_decide then left the tier off, the restore set the rows back but the memory stayed:
// ~0.47 GB fewer resident groups, and every prefill of >= 456 rows emptied the bt slots (H1); its bytes also raised the cold
// count dt_decide sees (M1), and a large FLASH_DISK_PFB could not fit the card at all (M2: exit 3). Now each such buffer reserves
// the address range of the big batch, backs the usual batch's rows (the same bytes the default allocates), and dt_pf_settle backs
// the rest only once the tier is on, capped to what is free above the margin.
bool Worker::bt_lazy_ok() {
    if (bt_gran_) return true;
    CUdevice cd;
    int vmm = 0;
    if (cuDeviceGet(&cd, dev_) != CUDA_SUCCESS ||
        cuDeviceGetAttribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cd) != CUDA_SUCCESS || !vmm)
        return false;
    CUmemAllocationProp pr = {};
    pr.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    pr.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    pr.location.id = cd;
    size_t g = 0;
    if (cuMemGetAllocationGranularity(&g, &pr, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || !g) return false;
    if (!al_ndev_) {  // (as alloc_state's grant_devs: this card and its P2P peers, which write the x / xh / R rows of a TP batch)
        al_devs_[al_ndev_++] = dev_;
        if (comm_.p2p)
            for (int r = 0; r < p_.ngpu && al_ndev_ < 8; r++) {
                int can = 0;
                if (comm_.dev[r] != dev_ && cudaDeviceCanAccessPeer(&can, comm_.dev[r], dev_) == cudaSuccess && can)
                    al_devs_[al_ndev_++] = comm_.dev[r];
            }
    }
    bt_gran_ = g;
    return true;
}

// one physical chunk of sz bytes mapped at va (read / write for al_devs_), zeroed; false if any call fails (nothing left mapped)
static bool bt_map_chunk(int dev, CUdeviceptr va, size_t sz, const int* devs, int ndev, cudaStream_t st) {
    CUdevice cd;
    if (cuDeviceGet(&cd, dev) != CUDA_SUCCESS) return false;
    CUmemAllocationProp pr = {};
    pr.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    pr.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    pr.location.id = cd;
    CUmemGenericAllocationHandle h;
    if (cuMemCreate(&h, sz, &pr, 0) != CUDA_SUCCESS) { (void)cudaGetLastError(); return false; }
    if (cuMemMap(va, sz, 0, h, 0) != CUDA_SUCCESS) { cuMemRelease(h); (void)cudaGetLastError(); return false; }
    cuMemRelease(h);  // (the mapping keeps it)
    std::vector<CUmemAccessDesc> ad(ndev);
    for (int i = 0; i < ndev; i++) {
        ad[i].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        ad[i].location.id = devs[i];
        ad[i].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    }
    if (cuMemSetAccess(va, sz, ad.data(), ad.size()) != CUDA_SUCCESS) { cuMemUnmap(va, sz); (void)cudaGetLastError(); return false; }
    CUDA_CHECK(cudaMemsetAsync((void*)(uintptr_t)va, 0, sz, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    return true;
}

// a buffer of big_rows rows of rb bytes whose first base_rows rows are backed now; its bt region (expert-cache slots between big
// batches) from reg0_b to the backed rows' end, grown with them (bt_lazy_map)
char* Worker::bt_lazy_alloc(int kind, int base_rows, int big_rows, size_t rb, size_t reg0_b, bool reg) {
    const size_t g = bt_gran_;
    BtLazy z;
    z.kind = kind;
    z.rb = rb;
    z.tot_b = ((size_t)big_rows * rb + g - 1) / g * g;
    const size_t head = ((size_t)base_rows * rb + g - 1) / g * g;
    CUdeviceptr va = 0;
    if (cuMemAddressReserve(&va, z.tot_b, g, 0, 0) != CUDA_SUCCESS) {
        (void)cudaGetLastError();
        fprintf(stderr, "[flash] GPU%d: no address range for a big-batch buffer (%.0f MB)\n", dev_, z.tot_b / 1048576.0);
        qe_load_oom_exit("no device address range at load");
    }
    z.va = (char*)(uintptr_t)va;
    if (head && !bt_map_chunk(dev_, va, head, al_devs_, al_ndev_, st_)) {
        // the usual batch's rows do not fit: the same out-of-memory stop as dalloc (the load retry steps down as before)
        cuMemAddressFree(va, z.tot_b);
        dalloc_oom(head);
    }
    if (head) z.segs.push_back(head);
    z.map_b = head;
    z.reg0 = reg0_b;
    if (reg && (size_t)base_rows * rb > reg0_b) {
        z.reg = (int)bt_regs_.size();
        bt_regs_.push_back({z.va + reg0_b, (size_t)base_rows * rb - reg0_b});
    } else if (reg) {
        z.reg = -2;  // (a region once grown past reg0_b)
    }
    wbytes_ += head;
    allocs_.push_back({(void*)z.va, head});  // (the backed bytes: checksums / lend checks read only those; release frees tot_b)
    vmm_ranges_.push_back({(uintptr_t)z.va, z.segs});
    bt_lazy_.push_back(z);
    return z.va;
}

int Worker::moe_slot_need(int rows, int* need_c) const {
    // slot extension: the big batch's 2048-row MoE parts (k_moe_dn_q) need 2048 x 11 slot rows; [q4pf-moe1w] one rank holding every
    // layer: room for every slot of a big batch (FLASH_MOE_1WIN=0 off; default on in the Qwen4 build)
    if (rows <= pfbn_base_) { if (need_c) *need_c = 0; return 0; }
    int need = 2048 * (TOPK + 1) - moe_slot_rows_;
    if (need_c) *need_c = std::max(0, need);
#ifdef QE_Q35
    static const bool w1 = env_int("FLASH_MOE_1WIN", 1) != 0;
#else
    static const bool w1 = env_int("FLASH_MOE_1WIN", 0) != 0;
#endif
    if (w1 && p_.ngpu == 1 && p_.first() && p_.last()) need = std::max(need, rows * (TOPK + 1) - moe_slot_rows_);
    return std::max(0, need);
}

size_t Worker::bt_lazy_bytes(int rows) const {
    size_t b = 0;
    for (const BtLazy& z : bt_lazy_) {
        const int r = z.kind == 1 ? moe_slot_need(rows, nullptr) : rows;
        const size_t want = std::min(z.tot_b, ((size_t)r * z.rb + bt_gran_ - 1) / bt_gran_ * bt_gran_);
        if (want > z.map_b) b += want - z.map_b;
    }
    return b;
}

bool Worker::bt_lazy_map(int rows) {
    struct Done { size_t i, off, sz; };
    std::vector<Done> done;
    bool ok = true;
    for (size_t i = 0; i < bt_lazy_.size() && ok; i++) {
        BtLazy& z = bt_lazy_[i];
        const int r = z.kind == 1 ? moe_slot_need(rows, nullptr) : rows;
        const size_t want = std::min(z.tot_b, ((size_t)r * z.rb + bt_gran_ - 1) / bt_gran_ * bt_gran_);
        if (want <= z.map_b) continue;
        ok = bt_map_chunk(dev_, (CUdeviceptr)(uintptr_t)(z.va + z.map_b), want - z.map_b, al_devs_, al_ndev_, st_);
        if (ok) done.push_back({i, z.map_b, want - z.map_b});
    }
    if (!ok) {  // all or nothing: the parts mapped by this call go again
        for (const Done& d : done) cuMemUnmap((CUdeviceptr)(uintptr_t)(bt_lazy_[d.i].va + d.off), d.sz);
        return false;
    }
    for (const Done& d : done) {
        BtLazy& z = bt_lazy_[d.i];
        const int r = z.kind == 1 ? moe_slot_need(rows, nullptr) : rows;
        z.map_b += d.sz;
        z.segs.push_back(d.sz);
        wbytes_ += d.sz;
        for (auto& a : allocs_) if (a.first == (void*)z.va) a.second = z.map_b;
        for (auto& v : vmm_ranges_) if (v.first == (uintptr_t)z.va) v.second = z.segs;
        const size_t end = std::min(z.map_b, (size_t)r * z.rb);  // (the region ends at the rows the batch uses, as bt_buf's)
        if (z.reg >= 0) bt_regs_[z.reg].second = end - z.reg0;
        else if (z.reg == -2 && end > z.reg0) { z.reg = (int)bt_regs_.size(); bt_regs_.push_back({z.va + z.reg0, end - z.reg0}); }
    }
    return true;
}

void Worker::alloc_rows(int n, Bufs& b, int nb) {
    b.rows = n;
    const int n0 = n;
    if (nb > n) n = nb;  // batched rows: R and the MoE-half buffers (the chunk buffers below keep n0 rows)
    // rows past pfbn_base_ of the batch-sized buffers: borrowed from the expert cache (bt_buf; bt_row_bytes lists them)
    b.R = (float*)bt_buf(n, (size_t)RW * 4);
    if (n <= MAXM) b.R2 = (float*)dalloc((size_t)n * RW * 4);  // decode: ping-pong for the fused residual update
    b.inj = (float*)dalloc((size_t)n * HC * 4);
    b.hu = (float*)bt_buf(n, (size_t)HC * HCD_ROWS * 4);
    b.hss = (float*)dalloc((size_t)n * HC * 4);
    b.x = (bf16*)bt_buf(n, (size_t)H * 2);
    b.xh = (__half*)bt_buf(n, (size_t)H * 2);
    {  // in-projection rows (DeltaNet [q k v z] / QSA [q gate k v]) and out-projection inputs of this card's heads
        const int vl = p_.v1 - p_.v0, kl = p_.k1 - p_.k0, ql = p_.q1 - p_.q0;
        projw_ = std::max({9216, 2 * kl * DK + 2 * vl * DV, NQ * HD + ql * HD + 2 * NKV * HD});  // 3 cards: 9216
        outw_ = std::max({2048, vl * DV, ql * HD});                                            // 3 cards: 2048
    }
    {  // the mixer chunk's scratch in one block (gates, proj, proj2, yd, qbuf): the MoE half of a batch runs after every
       // mixer chunk of the layer, so its slot buffer (k_moe_dn_q) lives in the same block (moe_slots_)
        // qbuf: QSA q / k rows ((NQ + 4) x HD) or the DeltaNet conv output of this card's heads (2 kl DK + vl DV
        // channels: 10240 on a 1-rank pipeline stage, more than the QSA rows' 7168)
        const int dch = 2 * (p_.k1 - p_.k0) * DK + (p_.v1 - p_.v0) * DV;
        const size_t sg = (size_t)n0 * RW * 4, sp = (size_t)n0 * projw_ * 4,
                     sq = (size_t)n0 * std::max((NQ + 4) * HD, dch) * 4;
        char* blk = (char*)dalloc(3 * sg + sp + sq);
        b.gates = (float*)blk;
        b.proj = (float*)(blk + sg);
        b.proj2 = (float*)(blk + sg + sp);
        b.yd = (float*)(blk + 2 * sg + sp);
        b.qbuf = (float*)(blk + 3 * sg + sp);
        moe_slots_ = (__half*)blk;
        moe_slot_rows_ = (int)((3 * sg + sp + sq) / ((size_t)H * 2));
        // [q4pf-pfm-lend] one rank, chunks of more than kLendRows rows: the block's bytes past a kLendRows-row block go to
        // the expert cache between prefills (bt region; prefills with chunks of more than kLendRows rows take it back)
        // (decode uses the first MAXM rows of every sub-buffer of this block (dec_ = pfb_): each sub-buffer keeps its first
        // kLendRows rows, only the tails are lent; the first version lent the block's tail past 512 rows' worth of
        // bytes, i.e. proj2 / yd / qbuf whole, which decode wrote over cached expert groups: non-finite decode steps)
        if (pfm_lend_on() && n0 > kLendRows) {
            const size_t subs[5][2] = {{0, sg}, {sg, sp}, {sg + sp, sg}, {2 * sg + sp, sg}, {3 * sg + sp, sq}};  // gates proj proj2 yd qbuf
            lend_own_.push_back({(uintptr_t)blk, 0});
            for (auto& sb : subs) {
                const size_t own = sb[1] / n0 * kLendRows;
                lend_sub_.push_back({(uintptr_t)(blk + sb[0]), own, "mixer scratch sub-buffer, own rows"});
                bt_regs_.push_back({blk + sb[0] + own, sb[1] - own});
            }
            lend_rows_ = kLendRows;
        }
    }
    b.ah = (__half*)dalloc((size_t)n0 * outw_ * 2);
    b.ab = (bf16*)dalloc((size_t)n0 * outw_ * 2);
    b.part = (float*)bt_buf(n, (size_t)H * 4);
    b.y = (float*)bt_buf(n, (size_t)H * 4);
    b.rlog = (float*)bt_buf(n, (size_t)4 * RROWS * 4);
    b.pler = (bf16*)bt_buf(n, (size_t)H * 2);
    b.pleh = (__half*)dalloc((size_t)n0 * H * 2);
    b.gsel = (int*)dalloc((size_t)n * TOPK * 4);
    b.gw = (float*)dalloc((size_t)n * TOPK * 4);
    b.gsh = (float*)dalloc((size_t)n * 4);
    n = n0;
    if (has_mtp_) {
        // MTP scratch aliases trunk buffers that are free while the MTP block runs
        b.Rm = (float*)dalloc((size_t)n * RW * 4);
        if (n <= MAXM) b.Rm2 = (float*)dalloc((size_t)n * RW * 4);
        b.Rsave = (float*)dalloc((size_t)n * RW * 4);
        b.mtp_en = (bf16*)dalloc((size_t)n * H * 2);
        b.mtp_hn = (bf16*)dalloc((size_t)n * RW * 2);
        b.mtp_fe = (float*)dalloc((size_t)n * H * 4);
        b.mtp_fh = b.yd;  // [n * 4][2560] floats = [n][10240]
    }
}

void Worker::use(const Bufs& b) {
    R_ = b.R; R2_ = b.R2; Rm2_ = b.Rm2; inj_ = b.inj; hu_ = b.hu; hss_ = b.hss; gates_ = b.gates; x_ = b.x; xh_ = b.xh; proj_ = b.proj;
    proj2_ = b.proj2; ah_ = b.ah; ab_ = b.ab; part_ = b.part; y_ = b.y; qbuf_ = b.qbuf; rlog_ = b.rlog; yd_ = b.yd;
    pler_ = b.pler; pleh_ = b.pleh; gsel_ = b.gsel; gw_ = b.gw; gsh_ = b.gsh; Rm_ = b.Rm; Rsave_ = b.Rsave;
    mtp_en_ = b.mtp_en; mtp_hn_ = b.mtp_hn; mtp_fe_ = b.mtp_fe; mtp_fh_ = b.mtp_fh;
    brows_ = b.rows;
}

int Worker::idx_seg_smem() const { return (int)((idx_seg_gm_ ? IDX_SMALL : std::max(idx_seg_s_ * IDX_TOPB, IDX_SMALL)) * 4); }
// [review L3] alloc_state's sizing lines are collected per pass and printed once the pass is final (a pass the D3 gate
// discards printed a pool and a lend band that the run never had)
static void plog_add(std::string& s, const char* fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    s += buf;
}

// KV layers on a card: 13 for a TP rank or mode A (their pool rows are everywhere); under FLASH_KV=ram in forced
// mode B (FLASH_KV_PP): the stage's QSA layers + the MTP block on the last stage (stage_nq, pp_plan.h: 4|4|5 on
// three stages). The host pool, the indexer keys' sizing and their logs use this instead of the hard 13.
static double kv_nq_own(const Plan& p) {
    return p.pp() ? (double)flash_pp::stage_nq(p.stage, p.nstage, p.l0, p.l1)
                  : (double)(flash_pp::kLayers / flash_pp::kQsaEvery + 1);  // the 12 QSA + MTP: derived, not a literal
}
void Worker::alloc_state() {
    const double mem_w0 = wbytes_ / 1e9;  // [q4cp] memory split (FLASH_MEM_SPLIT=1)
    CUDA_CHECK(cudaSetDevice(dev_));
    small_abort_point();  // ([q4-two-small-r2fix] review L1)
    // [q4-d3off-kvgrow] the pool sizing below runs twice when the D3 gate (set_d3_gate, D3 starts only) turns D3 off
    // before the pool exists: the C workers' hold is freed then and the second pass sizes the pool with that memory
  std::string plog;
  for (int d3pass = 0;; d3pass++) {
    plog.clear();
    al_ndev_ = 0;
    // the devices the VMM mappings (big-batch tails, stage band) grant access to: this card and its P2P peers, once
    // (i74: the stage band alone, e.g. FLASH_PFB_BIG=4096 with no big-batch tails, mapped with an empty access list:
    // cuMemSetAccess failed and the start aborted in alloc_full)
    auto grant_devs = [&]() {
        if (al_ndev_) return;
        al_devs_[al_ndev_++] = dev_;
        if (comm_.p2p)
            for (int r = 0; r < p_.ngpu && al_ndev_ < 8; r++) {
                int can = 0;
                if (comm_.dev[r] != dev_ && cudaDeviceCanAccessPeer(&can, comm_.dev[r], dev_) == cudaSuccess && can)
                    al_devs_[al_ndev_++] = comm_.dev[r];
            }
    };
    // owned KV rows for max_ctx positions
    const int periods = (max_ctx_ + p_.period - 1) / p_.period;
    rows_ = srows_ = periods * p_.own;
    lbc_ = srows_ / IDX_R;  // [q35-rev-m1] the indexer's local blocks of one context (a larger KV pool: below)
#ifdef QE_Q35
    // [q35-kvauto] 2+ cards (TP, KV in VRAM; user 2026-12-04): the pool takes the VRAM left after every routed expert group
    // of this rank is resident, never below the context's periods (one card: unchanged). FLASH_KV_AUTO=0 off;
    // FLASH_KV_AUTO_RESERVE_MB: kept for the state, buffers and rings allocated after the pool (default 4096: 3072 left 0.7 GB of experts host-backed in the server, 16 slots)
    if (p_.ngpu >= 2 && !p_.pp() && !kv_ram_mode() && !ec_defer_l_.empty() && env_int("FLASH_KV_AUTO", 1)) {
        kv_auto_ = true;
        long long ng = 0;
        for (int k = 0; k < (NE + 1) * NGRP; k++) ng += p_.gcard[k] == p_.rank;
        const double exp_b = (double)ng * ec_defer_l_.size() * GRP_BYTES + (double)ec_defer_l_.size() * (2 << 20);
        const double resv = (env_double("FLASH_KV_AUTO_RESERVE_MB", 4096.0) + load_margin().total_mb) * 1048576.0;
        const double per = (kv_ram_tok_bytes() + (double)KV_LAYERS * IDX_HD * 2 / IDX_R) * p_.own;  // bytes per period
        const double avail = ((double)free_bytes() - exp_b - resv) * card_share_;
        int pa = (int)std::min(avail / per, (double)(1 << 20) / p_.period * 8);
        // [win-d3-pool] no peer access (Windows / WDDM keeps ~1 GB more per card): the pool comes out ~0.9 GB smaller than
        // with P2P, and the D3 band of a 262K C-worker context (178 MB per K / V array) then misses the lend rule below (at
        // most 9/10 of an array), so D3 stopped at 224K. Grow the pool to the smallest size whose arrays lend the band,
        // out of the reserve, at most FLASH_CP_POOL_BORROW_MB (default 1024; 0 = off). P2P cards: unchanged
        if (!comm_.p2p && pp_lend_want(dev_)) {
            int narr = has_mtp_ ? 2 : 0;
            for (auto& L : L_) narr += L.full ? 2 : 0;
            const double arr_per = (double)p_.own * NKV * kv_hb();  // one K / V array's bytes per period
            const double cap = std::max(0.0, env_double("FLASH_CP_POOL_BORROW_MB", 1024.0)) * 1048576.0;
            if (narr && arr_per > 0 && cap > 0) {
                const double g = 2.0 * 1048576.0;
                const double band = std::ceil((double)pp_lend_want(dev_) / narr / g) * g;  // (as the lend rounds it)
                const int pb = (int)std::ceil((band + g) / 0.9 / arr_per) + 1, base = std::max(pa, periods);
                if (pb > base && (pb - base) * per <= cap) {
                    plog_add(plog, "[flash] GPU%d KV pool: %d -> %d periods so the D3 band (%.0f MB per K / V array) fits the "
                            "pool without peer access (%.2f GB of the reserve; FLASH_CP_POOL_BORROW_MB)\n", dev_, base, pb,
                            band / 1048576.0, (pb - base) * per / 1e9);
                    pa = pb;
                } else if (pb > base)
                    plog_add(plog, "[flash] GPU%d KV pool: the D3 band needs %d periods, %.2f GB more than the reserve may lend "
                            "(FLASH_CP_POOL_BORROW_MB %.0f)\n", dev_, pb, (pb - base) * per / 1e9, cap / 1048576.0);
            }
        }
        if (pa > periods) {
            rows_ = srows_ = pa * p_.own;  // (lbc_ stays the context's: a row never sees more than max_ctx_ positions)
            plog_add(plog, "[flash] GPU%d KV pool (2+ cards: sized from the VRAM left after full expert residency): %d periods = "
                    "%lld tokens (context %d), %.2f GB\n", dev_, pa, (long long)pa * p_.period, max_ctx_, pa * per / 1e9);
        } else
            plog_add(plog, "[flash] GPU%d KV pool: %d periods = %lld tokens (the context's; full expert residency leaves no "
                    "room for more)\n", dev_, periods, (long long)periods * p_.period);
    }
#endif
    // KV streaming (FLASH_KV_STREAM=1): the pool of FLASH_KV_STREAM_CTX positions (default 1M) lives in host memory,
    // VRAM keeps the indexer keys of the pool + a block cache of FLASH_KV_CACHE_BLOCKS blocks of 4 rows per layer
    kvs_ = kv_ram_mode();
    // (the RAM pool's block cache and expert-cache tails are sized per card for the stage's own KV layers under
    // FLASH_KV_PP; the TP and mode A layouts size for all 13 as ever)
    CHECK(!(kvs_ && p_.pp() && !env_int("FLASH_KV_PP", 0)),
          "flash: FLASH_KV=ram is not supported with pipeline stages (FLASH_PAR=pp / pp_prefill) yet; use FLASH_KV=vram "
          "(FLASH_KV_PP=1 opts in, forced mode B only: auto / pp_prefill refuse it before the workers start)");
    if (kvs_) {
        // the pool (all conversations together) in host RAM: FLASH_KV_RAM_TOKENS (e.g. 10M) as the host-RAM plan fits it
        // (host_budget.h: next to the experts and the n-gram table, within MemAvailable - margin at start), and as a last
        // guard at most what the host can pin next to the margin now (host_mem.h; shared by the cards, 3/4 of the headroom)
        const long long asked = std::max<long long>(max_ctx_, kv_ram_tokens());
        const long long want = g_kv_ram_plan >= 0 ? std::max<long long>(max_ctx_, std::min(asked, g_kv_ram_plan)) : asked;
        if (want < asked && p_.rank == 0)
            plog_add(plog, "[flash] KV in RAM: %.2fM tokens asked, %.2fM tokens planned (host RAM plan: next to the experts and the "
                    "n-gram table within MemAvailable - margin)\n", asked / 1e6, want / 1e6);
        // FLASH_KV=ram under a pipeline stage (FLASH_KV_PP, forced mode B): a rank's pool array holds the rows of its
        // stage's KV layers only (stage_nq: 4|4|5 on three stages), but the pool ROWS are a cross-rank invariant of
        // the engine: the admission min over the ranks' kv_ram_periods (flash_capi.cpp:831, :5596) and the host-file
        // anchor over W[0] (:3652) read ONE uniform pool, and ranks of a stage share every position by construction.
        // So the per-position bytes are clamped to the WORST stage of the plan (set_kv_worst_nq: the max stage_nq
        // over the bounds, 5 on TP2xPP3 -> one 2,600 B/tok charge per TP2 card): one cap_tok, identical rows_ on the
        // six ranks. The price is +25 % of pond budget on the light stages (a 1M-token pool plans 15.6 GB instead of
        // the exact 13.5); what a card really pins stays nq_own x 1,040 B/tok - a stage 0/1 card lands 2.08 GB of
        // the 2.6 it is charged, the last stage all 2.6. TP and mode A keep their 13-layer sizing byte for byte.
        // R5c: why worst-nq here and not each rank's nq_own - rows_ and cap_tok are engine-wide (admission min,
        // W[0] anchor): per-rank charging would compute six different caps and diverge the pool. The uniform +25 %
        // on the light stages is the cheap insurance that keeps rows_ one value on every rank.
        const double nq_pool = g_kv_worst_nq > 0 ? (double)g_kv_worst_nq : kv_nq_own(p_);
        const double per_tok = nq_pool * kv_layer_tok_bytes() * p_.own / p_.period;  // host bytes per position on a card
        // (less what the other load threads' pins in flight have not touched yet: MemAvailable does not lack it yet)
        // static, as in b7f51a371: per_tok is now one value per process, so the cap the first loader thread computes
        // is the cap every thread gets (the C++11 magic static) - no per-thread drift of headroom / pin_untouched
        // between the concurrent alloc_state calls can split the pools of one engine (review F1 + F2).
        static const long long cap_tok = (long long)(0.75 * std::max(0.0, (double)qe_hostmem::headroom(true) -
                                                              (double)qe_hostmem::pin_untouched().load()) / p_.ngpu / per_tok);
        long long pc = std::max<long long>(max_ctx_, std::min(want, cap_tok));
        // 16384 (was 8192): a lone 262K prompt on 2 GPUs 111-139 s -> 57 s (VRAM mode 58 s); entries beyond the active
        // contexts stay with the expert cache (set_kv_active), so the size costs VRAM only while long contexts run
        kvs_P_ = std::min(srows_ / IDX_R, env_int("FLASH_KV_CACHE_BLOCKS", 16384));
        if (pc < want && p_.rank == 0)
            plog_add(plog, "[flash] KV in RAM: %.2fM tokens (%.1f GB) requested, %.2fM tokens (%.1f GB) fit the host (MemAvailable %.1f GB, margin %.1f GB): pool capped\n",
                    want / 1e6, want * kv_ram_tok_bytes() / 1e9, pc / 1e6, pc * kv_ram_tok_bytes() / 1e9, qe_hostmem::available() / 1e9, qe_hostmem::margin() / 1e9);
        if (p_.rank == 0)
            plog_add(plog, "[flash] KV in RAM: %.2fM tokens = ~%.1f GB pinned (all conversations together), max %d per conversation; "
                    "VRAM: %.0f MB indexer keys + %.0f MB block cache per card\n",
                    pc / 1e6, pc * kv_ram_tok_bytes() / 1e9, max_ctx_, pc * kv_nq_own(p_) * IDX_HD * 2 / IDX_R * p_.own / p_.period / 1e6,
                    kvs_P_ * IDX_R * kv_nq_own(p_) * kv_layer_tok_bytes() / 1e6);
        if (pc > 2000000000LL / p_.own * p_.period / 4) pc = 2000000000LL / p_.own * p_.period / 4;  // int rows / blocks
        rows_ = (int)((pc + p_.period - 1) / p_.period) * p_.own;
        // FLASH_KV_RAM_LAZY=1: pin as the pool fills (needs registered host memory at its host address on the device);
        // default: the whole pool pinned at start, so cudaHostRegister stays out of running steps (it never runs
        // next to the step's spin-wait kernels)
        int hp = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&hp, cudaDevAttrCanUseHostPointerForRegisteredMem, dev_));
        kvh_lazy_ = hp && env_int("FLASH_KV_RAM_LAZY", 0);
        kvh_slab_ = 64 * p_.own;  // 64 periods: 98,304 positions on 3 cards (443 MB per card)
    }
    {  // FLASH_PFB: rows of a batched prefill (multiple of PFM; <= PFM: chunk by chunk)
        // FLASH_PFB: the batch whose buffers are always there (2048 = the server chunk); FLASH_PFB_BIG (0 off): larger
        // batches. Their rows up to 4096 (pfbn_mid_) are own memory that is expert-cache slots between big batches
        // (bt_regs_, taken by a big batch and refilled with the same groups after it); the rows past it share the
        // physical memory of the KV arrays' tails (FLASH_PFB_ALIAS, KV in VRAM; see flash.h al_*), so neither costs
        // static expert residency. Default on 2 cards with the alias 8192 (Qwen4) / 10240 (Flash-Next, [ws3-pfb10k] below)
        // (2-GPU prefill is bound by the ring copies of host-backed groups: fewer, bigger batches; 10K -21 %, 90K -7 %
        // for 8192), 4096 otherwise (3 cards: the 512 MB ring
        // holds a layer's cold groups, no gain from 8192). FLASH_PFB_ALIAS=0: the old own-memory tails (8192 on 2 cards
        // then cost ~880 static groups per card, agent c=8 -1.2 %)
        const int v = env_int("FLASH_PFB", 2048);
        // + one chunk: a short tail joins the last batch. At most 32 chunks in all: the per-chunk masks (block selection,
        // per-row attention) are 32-bit (a 33-chunk batch shifted by 32: undefined)
        auto rows_of = [](int r) { return std::max(PFM, std::min(31 * PFM, (r + PFM - 1) / PFM * PFM)) + PFM; };
        bool al = !kvs_ && env_int("FLASH_PFB_ALIAS", 1) != 0 && arena_.empty();  // (a stage on the band: no alias of its own)
        if (al) {
            CUdevice cd;
            int vmm = 0;
            CUmemAllocationProp pr = {};
            pr.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            pr.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            size_t g = 0;
            al = cuDeviceGet(&cd, dev_) == CUDA_SUCCESS &&
                 cuDeviceGetAttribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cd) == CUDA_SUCCESS && vmm;
            pr.location.id = cd;
            al = al && cuMemGetAllocationGranularity(&g, &pr, CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS && g > 0;
            al_gran_ = al ? g : 0;
        }
        // (pipeline stages: 8192 too; the driver picks the micro-batch up to it, pp_plan.h pick_microbatch)
        // slow host link (probe_host_link), 2 cards: 16384 (each pass restages ~15 GB of host-backed experts per card; at
        // 3.3 GB/s one pass ~4.9 s whatever its rows: 10K 10.0 -> 5.2 s)
        const double slow = env_double("FLASH_PFB_SLOW_GBPS", 8.0);
        const bool slow_link = p_.ngpu == 2 && g_host_link_gbps > 0 && g_host_link_gbps < slow;
        // [q4cp-tp] a context-parallel worker on the band (full layers): 8192-row batches (the peer half is staged once
        // per batch: 10K as 2 x 5184 rows 0.515 vs 4 x 2624 0.680 s, dev)
        const bool cpw = !arena_.empty() && p_.first() && p_.last() && p_.ngpu == 1;
        // [ws3-pfb10k] Flash-Next build, 2 TP cards (not pipeline stages): 10240 (10K prefill +22 % without P2P, +11 % with
        // P2P, 90K flat; 4 fewer device expert groups per card). Not bit-exact: another prefill split (md5
        // equal on the gate prompts, differs on a 10,296-token flash_run prompt; 2-card KL in the release tests).
        // Qwen4 (QE_Q35) keeps 8192
#ifdef QE_Q35
        constexpr int big2 = 8192;
#else
        constexpr int big2 = 10240;
#endif
        int vb = env_int("FLASH_PFB_BIG", slow_link ? 16384 : cpw ? 8192 : !arena_.empty() ? 4096 :
                                          p_.ngpu == 2 && !p_.pp() && al ? big2 : (p_.ngpu == 2 || p_.pp()) && al ? 8192 : 4096);
        // [q4cp-tp-bug1] a context-parallel worker (views, full layers) whose TP rank could not lend it a band runs the
        // big batches on its own KV tails: with 8192-row batches that faulted (illegal address in its second batch, the
        // peer pushing into it). Clamped to the base batch, with a log line
        // (review M1: also FLASH_CP=1's one-card workers: the KV-tail alias is mapped for this card only, the peer's
        // pushes into it fault)
        static const bool cpenv = env_int("FLASH_CP", 0) != 0;
        if ((views() || cpenv) && p_.first() && p_.last() && p_.ngpu == 1 && arena_.empty() && vb > 4096) {
            plog_add(plog, "[flash] GPU%d context-parallel worker without a band in the TP rank's KV arrays (pool too small to lend): "
                    "prefill batches clamped to 4096 rows (FLASH_PFB_BIG %d ignored)\n", dev_, vb);
            vb = 4096;
        }
#ifdef QE_Q35
        // [disk-tier-r5b] one disk pass per prompt: with the disk tier likely on (dt_pf_candidate), batches of FLASH_DISK_PFB rows
        // (default 8192) in own memory (no KV-tail alias: a small card's K / V arrays are far too short for it), rows past the base
        // batch lent to the expert cache between big batches as usual. Each layer's experts are then read from the disk once per
        // 8K prompt instead of once per 4,096-row batch (8 GB card / 16 GB host, same session: 15,557 -> 8,036 experts read)
        // [disk-tier-r5bfix] (review H1 / M1 / M2) the rows past the usual batch are only reserved here (bt_lazy_alloc) and backed
        // after the expert budget once dt_decide turned the tier on (dt_pf_settle, capped to what is free above the margin); no VMM:
        // no big disk batches
        if (!env_set("FLASH_PFB_BIG") && p_.ngpu == 1 && dt_pf_candidate()) {
            const int db = env_int("FLASH_DISK_PFB", 8192);
            if (db > std::max(v, vb) && bt_lazy_ok()) {
                dpf_back_ = rows_of(std::max(v, vb));
                vb = db;
                al = false;
                plog_add(plog, "[flash] GPU%d disk tier likely (host RAM short): prefill batches up to %d rows reserved (one disk pass "
                        "per prompt), backed only if the tier turns on; %d rows otherwise\n", dev_, rows_of(vb), dpf_back_);
            }
        }
#endif
        if (slow_link && p_.rank == 0 && !env_set("FLASH_PFB_BIG"))
            plog_add(plog, "[flash] slow host link (%.1f GB/s < FLASH_PFB_SLOW_GBPS %.1f): prefill batches up to 16384 rows\n", g_host_link_gbps, slow);
        pfbn_base_ = rows_of(v);
        pfbn_ = vb > v ? rows_of(vb) : pfbn_base_;
        // [q4pf-pfm-lend] own rows of the batch-sized buffers: the rows of a 512-row-chunk base batch (every prefill with
        // chunks of > 512 rows takes the rest back, lend_take); else pfbn_base_
        bt_own_ = pfm_lend_on() && PFM > kLendRows ? std::min(pfbn_base_, std::max(PFM, v) + kLendRows) : pfbn_base_;
        pfbn_mid_ = al ? std::min(pfbn_, std::max(pfbn_base_, rows_of(4096))) : pfbn_;
        if (pfbn_ > pfbn_mid_) {
            // chunks the buffer tails need, spread evenly over the K / V arrays' ends (KV fills every array from row 0)
            const size_t g = al_gran_;
            size_t need = 0;
            for (size_t rb : bt_row_bytes()) {
                const size_t head = ((size_t)pfbn_mid_ * rb + g - 1) / g * g, tot = (size_t)pfbn_ * rb;
                if (tot > head) need += (tot - head + g - 1) / g;
            }
            int narr = has_mtp_ ? 2 : 0;
            for (auto& L : L_) narr += L.full ? 2 : 0;
            const size_t asz = (size_t)rows_ * NKV * kv_hb(), vasz = (asz + g - 1) / g * g;
            const size_t per = narr ? (need + narr - 1) / narr : 0;
            al_arr_ = per * g;
            al_off_ = vasz - al_arr_;
            grant_devs();
            // a small pool: no alias, no rows past mid. FLASH_PFB_ALIAS_FRAC (default 0.5): the share of each K / V array the
            // big-batch tails may take (more: bigger batches, usable only while the KV rows end below the rest; the slow-link
            // case wants fewer, bigger passes: 2 cards at 3.3 GB/s restage 14-16 GB per pass)
            static const double afrac0 = std::clamp(env_double("FLASH_PFB_ALIAS_FRAC", 0.5), 0.05, 0.95);
            // 4-bit KV ([qfn-kv4-real] review L4): the arrays are half the FP8 size while the batch tails are not, so the
            // share is taken of the FP8-equivalent bytes (at most 0.95 of the array): the same batch sizes as FP8 at the
            // same context; the big batches are used while the KV rows end below (1 - share) of the pool (al_room)
            const double afrac = std::min(0.95, afrac0 * (double)HD / (double)kv_hb());
            if (!narr || (double)al_arr_ > afrac * (double)vasz) {
                // [q4-two-small-r3] two small cards with the disk tier likely on (dt_pf_candidate, the same on both ranks): the tails
                // are too short for the alias, so the big batch takes own memory instead (one disk pass per 8K prompt, as R5b on one
                // card); restored to the mid rows if the tier stays off (dpf_back_)
                bool own = false;
#ifdef QE_Q35
                // ([disk-tier-r5bfix] reserved here, backed after the budget once the tier is on, as on one card: dt_pf_settle)
                own = p_.ngpu == 2 && !env_set("FLASH_PFB_BIG") && env_int("FLASH_DISK_PFB", 8192) > 0 && dt_pf_candidate() && bt_lazy_ok();
#endif
                if (narr && p_.rank == 0)
                    plog_add(plog, "[flash] big prefill batches of %d rows need %.0f MB of each K / V array's %.0f MB tail (more than "
                            "FLASH_PFB_ALIAS_FRAC %.2f): %s\n", pfbn_, al_arr_ / 1048576.0, vasz / 1048576.0, afrac,
                            own ? "own memory reserved, backed only if the disk tier turns on (one disk pass per prompt)" :
                                  ("" + std::to_string(pfbn_mid_) + " rows").c_str());
                al_arr_ = 0;
                if (own) {
                    pfbn_ = std::max(pfbn_, rows_of(env_int("FLASH_DISK_PFB", 8192)));  // ([disk-tier-r5bfix] FLASH_DISK_PFB on two cards too)
                    dpf_back_ = pfbn_mid_;
                    pfbn_mid_ = pfbn_;
                } else {
                    pfbn_ = pfbn_mid_;
                }
            }
        }
    }
    lend_arr_ = lend_off_ = 0;
    if (p_.ngpu >= 2 && !p_.pp() && !kvs_ && al_gran_) {  // [q4pp-lend] the stage band of this card (set_pp_lend)
        const size_t want = pp_lend_want(dev_);
        int narr = has_mtp_ ? 2 : 0;
        for (auto& L : L_) narr += L.full ? 2 : 0;
        if (want && narr) {
            grant_devs();
            const size_t g = al_gran_, asz = (size_t)rows_ * NKV * kv_hb(), vasz = (asz + g - 1) / g * g;
            const size_t per = ((want + narr - 1) / narr + g - 1) / g * g;
            // [q35-dfl-ctx] the band fits only without the big-batch tails (a pool a little smaller than the one the
            // band was sized for, e.g. the DFlash2 drafter's 0.23 GB per card: 850K instead of 891K tokens, 178 + 16 MB
            // per array of 208 MB): the band wins (long prompts take D3 then; big TP batches only served prompts the
            // band now takes, or ran while D3 was busy) and the batches stay at pfbn_mid_ rows (FLASH_CP_LEND_TAILS=0: as before)
            // [q35-dfl-rev M3] Qwen4 builds with the drafter loaded only (FLASH_DFLASH=0 and the other models: the old rule)
#ifdef QE_Q35
            static const bool lend_first = env_int("FLASH_CP_LEND_TAILS", 1) != 0;
            // [q35-dfl-rev2 L1] dfl_want_ (the same on every rank), not dfl_: a drafter that failed to allocate on one
            // rank (dropped on all by dfl_agree) must not leave the ranks with different band / tails choices
            // [win-d3-pool] without peer access the band wins with or without the drafter (the pool was grown for the band
            // alone, above)
            if (lend_first && (dfl_want_ || !comm_.p2p) && al_arr_ && per + al_arr_ > vasz * 9 / 10 && per <= vasz * 9 / 10) {
                plog_add(plog, "[flash] GPU%d KV pool: the prefill-stage band (%.0f MB per array of %.0f MB) replaces the big-batch "
                        "tails (%.0f MB): prefill batches of %d rows\n", dev_, per / 1048576.0, vasz / 1048576.0, al_arr_ / 1048576.0, pfbn_mid_);
                al_arr_ = 0;
                pfbn_ = pfbn_mid_;
            }
#endif
            if (per + al_arr_ <= vasz * 9 / 10) {
                lend_arr_ = per;
                lend_off_ = vasz - al_arr_ - per;
                if (p_.rank == 0 || true)
                    plog_add(plog, "[flash] GPU%d KV pool: %.2f GB of the K / V arrays lendable to the prefill stage (%.0f MB per array, "
                            "from %.0f %% of the pool's rows up)\n", dev_, (double)per * narr / 1e9, per / 1048576.0, 100.0 * lend_off_ / vasz);
            } else {
                plog_add(plog, "[flash] GPU%d KV pool too small to lend %.2f GB to the prefill stage (%.0f MB per array of %.0f MB)\n",
                        dev_, want / 1e9, per / 1048576.0, vasz / 1048576.0);
            }
        }
    }
    // [q4-d3off-kvgrow] D3: the fit check after the load (qe_create, FLASH_CP_FIT) refuses D3 when the band is not in the KV
    // pool and the card has no band-sized room left beside it. With the pool sized from the VRAM left ([q35-kvauto]) that
    // room never remains (the pool or the expert budget takes it), so a band that does not fit the pool decides D3 here,
    // before any K / V exists: every rank reports, and when one cannot lend, the gate frees the holds and the pool is
    // sized again with that memory (no restart). Without [q35-kvauto] the check after the load decides, as before
    if (d3pass == 0 && s_d3_gate_) {
        const bool fit = lend_arr_ > 0 || !kv_auto_;
        if (s_d3_gate_(s_d3_ctx_, dev_, fit)) {
            set_pp_lend(dev_, 0);
            lend_arr_ = lend_off_ = 0;
            continue;
        }
    }
    break;
  }
    fputs(plog.c_str(), stderr);
    const int vl = p_.v1 - p_.v0, kl = p_.k1 - p_.k0;
    const int ch = 2 * kl * DK + vl * DV;
    for (auto& L : L_) {
        if (!L.here) continue;
        if (L.full) {
            alloc_full(L);
        } else {
            L.S = (float*)dalloc((size_t)vl * DK * DV * 4);
            L.conv_hist = (float*)dalloc((size_t)3 * ch * 4);
            L.conv_pend = (float*)dalloc((size_t)MAXP * ch * 4);
            L.rec_pend = (float*)dalloc((size_t)2 * MAXP * vl * DREC * 4);
        }
        if (L.ple_conv) {
            L.ple_hist = (float*)dalloc((size_t)9 * RW * 4);
            L.ple_pend = (float*)dalloc((size_t)MAXP * RW * 4);
        }
    }
    stepc_ = (unsigned*)dalloc(4);
    if (p_.pp()) {  // pipeline stage: the decode rows' hand-off staging (prefill rows go straight into the batch R)
        pp_din_ = (float*)dalloc((size_t)MAXM * RW * 4);   // (batched steps: up to MAXM rows of a sequence group)
        pp_dout_ = (float*)dalloc((size_t)MAXM * RW * 4);
        const size_t rows = (size_t)std::max(pfbn_, MAXM);
        // P2P receive buffers (the previous stage copies its rows straight here), before the expert budget takes the card
        // (FLASH_PP_RX_ROWS, default 4608 = 4096 + one chunk: 2 x 189 MB fp32 instead of 2 x 356 MB at the 8704-row
        // batch buffers; the driver keeps P2P micro-batches within it)
        // 2 stages: 8192 + 512 rows (2 x 356 MB), so the big micro-batches the 2-card stages want (host-backed experts
        // re-read per batch) go peer-to-peer too; more stages hold few host-backed groups and keep 4096 + 512 (the extra
        // 334 MB per stage cost 3 cards 5 % at 10K in resident experts)
        pp_rx_rows_ = std::min<int>((int)rows, std::max(PFM + MAXM, env_int("FLASH_PP_RX_ROWS", (p_.nstage <= 2 ? 8192 : 4096) + PFM)));
        if (pp_rx_want_ && !p_.first())
            for (auto& b : pp_rx_) b = arena_.empty() ? dalloc((size_t)pp_rx_rows_ * pp_rowb()) : arena_map((size_t)pp_rx_rows_ * pp_rowb(), false);
        if (pp_hop16()) {
            if (!p_.first()) pp_wire_in_ = (bf16*)dalloc(rows * RW * 2);
            if (!p_.last()) pp_wire_out_ = (bf16*)dalloc(rows * RW * 2);
        }
        mkstream(&hopst_, cudaStreamNonBlocking, 0);
        CUDA_CHECK(cudaEventCreateWithFlags(&hev_fork_, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&hev_join_, cudaEventDisableTiming));
        hev_in_.resize(pfbn_ / PFM + PFSEG_MAX);
        for (auto& e : hev_in_) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    }
    if (env_int("FLASH_SELWIN", 0)) {  // KV streaming gate counters (k_sel_win)
        const size_t lb = srows_ / IDX_R;
        sw_stamp_ = (unsigned*)dalloc((size_t)(LAYERS + 1) * lb * 4);
        CUDA_CHECK(cudaMemset(sw_stamp_, 0, (size_t)(LAYERS + 1) * lb * 4));
        sw_cid_ = (unsigned*)dalloc((LAYERS + 1) * 4);
        CUDA_CHECK(cudaMemset(sw_cid_, 0, (LAYERS + 1) * 4));
        sw_c_ = (unsigned long long*)dalloc(2 * 16 * 8);
        CUDA_CHECK(cudaMemset(sw_c_, 0, 2 * 16 * 8));
    }
    coldcnt_ = (unsigned*)dalloc(4);
    rfcnt_ = (unsigned*)dalloc(4);
    rfpart_ = (float*)dalloc((size_t)RF_SPLIT * RF_TILES * 32 * 4 * 4);

    if (env_str("FLASH_STATS")) {
        for (auto& L : L_) if (L.here) L.stats = (int*)dalloc(NE * 4);
        if (has_mtp_) mtp_.stats = (int*)dalloc(NE * 4);
    }
    if (env_str("FLASH_RTRACE") && p_.rank == 0) rtrace_alloc();  // [disk-tier-r1] routing trace ring (host-mapped)
    if (has_mtp_) {
        alloc_full(mtp_);
        Rmin_ = (float*)dalloc((size_t)RW * 4);
    }
    if (kv4_) {
        // 4-bit keys are widened in natural units, so k_qsa_pfsel's fp16 Q.K chains (QKH) sum partial logits q.k / 16 (FP8
        // keeps them ~0.57 amax_k smaller). Bound by construction: after RMSNorm x (1 + w) a row has |x|_2 <= 16 W
        // (W = max |1 + w| of its norm; RoPE and the rotation keep the norm), so |q / 16|_2 <= Wq; a dequantised key group
        // has every |value| <= its absmax x 1.002 (fp16 scale + value roundings), so |k^|_2 <= sqrt(32) x 1.002 x 16 Wk
        // = 90.7 Wk; any partial chain (Cauchy-Schwarz over a subset of dims) <= 90.7 Wq Wk. QKH stays on while that is
        // below 65,504 / 1.01 (fp16 sum rounding), i.e. Wq Wk < 715, for every QSA layer of this worker (+ MTP)
        double worst = 0;
        auto wmax = [&](const bf16* w) {
            std::vector<bf16> h(HD);
            CUDA_CHECK(cudaMemcpy(h.data(), w, HD * 2, cudaMemcpyDeviceToHost));
            double m = 0;
            for (auto& v : h) m = std::max(m, std::fabs(1.0 + (double)__bfloat162float(v)));
            return m;
        };
        for (auto& L : L_)
            if (L.here && L.full && L.q_norm && L.k_norm) worst = std::max(worst, wmax(L.q_norm) * wmax(L.k_norm));
        if (has_mtp_ && mtp_.q_norm && mtp_.k_norm) worst = std::max(worst, wmax(mtp_.q_norm) * wmax(mtp_.k_norm));
        // (YaRN multiplies the 64 rotary dims of q and k by its attention factor m >= 1: norms up to m x, product m^2)
        if (const double yf = yarn_factor(); yf > 0) { const double ym = std::max(1.0, (double)yarn_table(yf).m); worst *= ym * ym; }
        kv4_qkh_ok_ = 90.7 * 1.01 * worst < 65504.0;
        if (p_.rank == 0 || !kv4_qkh_ok_)
            fprintf(stderr, "[flash] rank %d 4-bit KV: fp16 Q.K bound 90.7 x max(Wq Wk) = %.0f %s 65,504: prefill-row Q.K %s\n", p_.rank,
                    90.7 * worst, kv4_qkh_ok_ ? "<" : ">=", kv4_qkh_ok_ ? "in fp16 (FLASH_QPF_H)" : "in fp32");
    }
    alloc_rows(PFM, pfb_, pfbn_);
#ifndef QE_Q35
    {   // [pfs-uin] (FLASH_PF_UNIT_IN, default 1; 0 off: no buffer)
        static const bool uin = env_int("FLASH_PF_UNIT_IN", 1) != 0;
        const int vl = p_.v1 - p_.v0, kl = p_.k1 - p_.k0;
        if (uin && p_.ngpu > 1 && !p_.pp()) uinp_ = (float*)dalloc((size_t)ARU_MAX * (2 * kl * DK + 2 * vl * DV) * 4);
        // [pfs-uout] (FLASH_PF_UNIT_OUT, default 1; needs the unit in-projection)
        static const bool uout = env_int("FLASH_PF_UNIT_OUT", 1) != 0;
        if (uinp_ && uout) uab_ = (bf16*)dalloc((size_t)ARU_MAX * vl * DV * 2);
    }
#endif
    if (agq_on_) {  // AGQ owner scratch (the owner's rows of one collective unit)
        constexpr int AC = ARU_MAX / 2 + 2;
        agq_x_ = (bf16*)dalloc((size_t)AC * H * 2);
        agq_r8_ = (int8_t*)dalloc((size_t)AC * H);
        agq_r8s_ = (float2*)dalloc((size_t)AC * (H / 128) * 8);
        agq_rlog_ = (float*)dalloc((size_t)AC * RROWS * 4);
        CUDA_CHECK(cudaFuncSetAttribute(k_rows_q, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)RQ_SMEM));
    }
    // decode rows alias the prefill buffers (never live at the same time; every forward starts from the embedding),
    // except the decode-only ping-pong residuals
    dec_ = pfb_;
    dec_.rows = MAXM;
    dec_.R2 = (float*)dalloc((size_t)MAXM * RW * 4);
    if (has_mtp_) dec_.Rm2 = (float*)dalloc((size_t)MAXM * RW * 4);
    const int mch = pfbn_ / PFM + PFSEG_MAX;  // chunks of a batch: prefill_multi cuts every segment's last chunk short
    cposd_ = (int*)dalloc((size_t)2 * mch * 4);
    cpos_n_ = mch;
    {  // prefill collectives: the highest priority, so their few blocks get SMs ahead of the queued blocks of the
       // compute kernels they overlap (default priority: an all-reduce waited for MoE / GEMM blocks to retire)
        static const bool prio = env_int("FLASH_CST_PRIO", 1);
        int lo = 0, hi = 0;
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
        mkstream(&cst_, cudaStreamNonBlocking, prio ? hi : 0);
        qe_wd_stream(wdid_, dev_, (void*)cst_);
        // the copy-engine path: a second comm stream for the part of a collective after the reduce-scatter
        if (p_.ngpu > 1 && comm_.xfer == kXferCE) {
            mkstream(&cst2_, cudaStreamNonBlocking, prio ? hi : 0);
            CUDA_CHECK(cudaEventCreateWithFlags(&evs_, cudaEventDisableTiming));
        }
    }
    evp_.resize(mch);
    evd_.resize(mch);
    for (auto& e : evp_) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    for (auto& e : evd_) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&evm_, cudaEventDisableTiming));
    mkstream(&pfs_, cudaStreamNonBlocking, 0);
    CUDA_CHECK(cudaEventCreateWithFlags(&pfe0_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&pfe1_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&pfq0_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&pfq1_, cudaEventDisableTiming));
    hcl2_ = env_int("FLASH_HCL2", 2);
    elc_on_ = env_int("FLASH_ELC", 0);
    ahead_ = env_int("FLASH_AHEAD", 0);
    if (ahead_) {
        CUDA_CHECK(cudaHostAlloc((void**)&ackh_, 64, cudaHostAllocMapped | cudaHostAllocPortable));
        memset(ackh_, 0, 64);
        CUDA_CHECK(cudaHostGetDevicePointer((void**)&ackd_, ackh_, 0));
        aseq_ = (unsigned*)dalloc(4);
        CUDA_CHECK(cudaMemset(aseq_, 0, 4));
        mkstream(&ackst_, cudaStreamNonBlocking, 0);
        for (auto& e : acke_) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        for (auto& p2 : evr_) for (auto& e : p2) CUDA_CHECK(cudaEventCreate(&e));
    }
    {  // [q35-idle] decode flag / counter waits: spin (0) or __nanosleep (1); Qwen4 default 0
#ifdef QE_Q35
        const int ws = env_int("FLASH_WAIT_SLEEP", 0);
#else
        const int ws = env_int("FLASH_WAIT_SLEEP", 1);
#endif
        CUDA_CHECK(cudaMemcpyToSymbol(g_wsleep, &ws, sizeof(ws)));
    }
    if (elc_on_) {
        for (auto& x : elcs_) mkstream(&x, cudaStreamNonBlocking, 0);
        for (auto& e : elce_) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        elc_cnt_ = (unsigned*)dalloc((size_t)ELC_SLOTS * 2 * 4);
        CUDA_CHECK(cudaMemset(elc_cnt_, 0, (size_t)ELC_SLOTS * 2 * 4));
    }
    CUDA_CHECK(cudaHostAlloc((void**)&cposh_, (size_t)2 * mch * 4, cudaHostAllocDefault));
    {  // prefill_multi tables (small: ~0.1 MB per card + the per-slot MTP chain rows, allocated with the slots)
        rbch_d_ = (int*)dalloc((size_t)mch * PFM * 4);
        segslot_d_ = (int*)dalloc(PFSEG_MAX * 4);
        rsl_d_ = (int*)dalloc((size_t)pfbn_ * 4);
        hsl_d_ = (int*)dalloc(PFSEG_MAX * 4);
        CUDA_CHECK(cudaHostAlloc((void**)&rbch_h_, (size_t)mch * PFM * 4, cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc((void**)&segslot_h_, PFSEG_MAX * 4, cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc((void**)&rsl_h_, (size_t)pfbn_ * 4, cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc((void**)&hsl_h_, PFSEG_MAX * 4, cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc((void**)&pfmo_h_, 2 * PFSEG_MAX * 4, cudaHostAllocDefault));
        mhR_ = (float*)dalloc((size_t)PFSEG_MAX * RW * 4);
    }
    use(dec_);
    attn_x_ = (float*)dalloc((size_t)XROWS * NQ * (HD + 2) * 4);
    attn_all_ = (float*)dalloc((size_t)p_.ngpu * MAXM * NQ * (HD + 2) * 4);

    njobs_ = (int*)dalloc(4);
    // decode MoE down sums: exact fixed point with full batch invariance (FLASH_ATTN_CHUNK=1, or FLASH_MOE_DN_FX=1 alone;
    // c=8 k_moe_dn_g +4.5 % per launch, [qfn-boot-det]), else float (default)
    dn_fx_ = env_int("FLASH_MOE_DN_FX", env_int("FLASH_ATTN_CHUNK", 0));
    // job lists: a job is one local group of a routed expert (+ the shared expert's), at most the card's local groups
    // (3 cards: 896, 2 cards: ~1283 -> 1312); prefill jobs add the 64-row chunks of the batch's experts
    maxjob_ = std::max(MAXJOB, (plan_groups(p_) + 8 + 31) / 32 * 32);
    // most local groups of one expert on this card (shared expert included): the prefill job bound below. Jobs =
    // sum_e lg(e) ceil(cnt_e / 64) <= plan_groups + maxlg ceil(m (TOPK + 1) / 64). The former 2 * ... assumed <= 2 local
    // groups per expert, false on 2 GPUs (5 groups over 2 cards: 3 on one) -> jobs past the grid were skipped silently
    // (the shared expert's come last), at 97 % of the bound on a 16K prompt (qfn_prefill_r4)
    for (int e = 0; e <= NE; e++) {
        int c = 0;
        for (int g = 0; g < NGRP; g++) c += (size_t)(e * NGRP + g) < p_.gcard.size() && p_.gcard[e * NGRP + g] == p_.rank;
        maxlg_ = std::max(maxlg_, c);
    }
    if (!maxlg_) maxlg_ = NGRP;
    maxjob_pf_ = std::max(MAXJOB_PF, maxjob_ + maxlg_ * ((pfbn_ * (TOPK + 1) + PF_SHJ - 1) / PF_SHJ));
    jobs_ = (MoeJob*)dalloc((size_t)maxjob_ * sizeof(MoeJob));
    jw_ = (float*)dalloc((size_t)maxjob_ * MAXM * 4);
    acth_ = (__half*)dalloc((size_t)maxjob_ * MAXM * GRP * 2);
    jrow_ = (int*)dalloc((size_t)maxjob_ * (MAXM + 1) * 4);
    toks_ = (int*)dalloc(pfbn_ * 4);
    posd_ = (int*)dalloc(8);  // [pos, rows of the previous forward to commit]
    pfjobs_ = (PfJob*)dalloc((size_t)maxjob_pf_ * sizeof(PfJob));
    pftl_ = (int*)dalloc((size_t)pfbn_ * (TOPK + 1) * 4);
    pfwl_ = (float*)dalloc((size_t)pfbn_ * (TOPK + 1) * 4);
    pfinv_ = (int*)dalloc((size_t)pfbn_ * TOPK * 4);
    slcut_ = (int*)dalloc(kSlotCutMax * 4);
    // ([disk-tier-r5bfix] the backed rows: the disk tier's big batch backs the rest after the budget, dt_pf_settle)
    pfact_bytes_ = (size_t)(bt_gran_ && dpf_back_ ? dpf_back_ : pfbn_) * (TOPK + 1) * NGRP * GRP * 2;
    pfact_ = (__half*)bt_buf(pfbn_, (size_t)(TOPK + 1) * NGRP * GRP * 2);
    {  // pipelined QSA chunks: slot 1 copies of proj_ (QSA rows: q, gate, k, v) and attn_x_ behind the row GEMMs'
       // quantized rows (4 MB), inside the rows of the buffer that are always this batch's own (pfbn_base_): the rows
       // past them are expert-cache slots outside big batches (bt_regs_). Sized by the whole buffer before, attn_x_'s
       // slot 1 reached ~1.8 MB into those slots on 2 cards and wrote attention partials over cached expert groups when
       // the pipeline ran in a batch of up to 2560 rows (QX NaN: non-finite MoE output in the next decode step)
        const int ql = p_.q1 - p_.q0;
        const size_t o0 = (size_t)4 << 20, pb = (size_t)PFM * ((qsa_a_ ? NQ : ql) * HD + ql * HD + 2 * NKV * HD) * 4,
                     ab = (size_t)XROWS * NQ * (HD + 2) * 4 + 256;
        const size_t own = (size_t)pfbn_base_ * (TOPK + 1) * NGRP * GRP * 2;
        if (o0 + pb + ab <= std::min(own, pfact_bytes_)) {
            projB_ = (float*)((char*)pfact_ + o0);
            attnB_ = (float*)((char*)pfact_ + o0 + pb);
            lend_sub_.push_back({(uintptr_t)projB_, pb, "QSA pipeline slot-1 proj (projB_)"});
            lend_sub_.push_back({(uintptr_t)attnB_, ab, "QSA pipeline slot-1 attention (attnB_)"});
            lend_sub_.push_back({(uintptr_t)pfact_, o0, "row GEMM workspace while pipelined (pfact_ 4 MB)"});
        }
    }
    if (pfbn_ > pfbn_base_) {
        // slot extension: the big batch's 2048-row MoE parts (k_moe_dn_q) need 2048 x 11 slot rows
        // [q4pf-moe1w] one rank holding every layer: room for every slot of a big batch, so the windowed down runs as one
        // launch and one sum kernel (k_moe_sum_w: the same per-window sums in the same order: bit-identical);
        // FLASH_MOE_1WIN=0 off (default on in the Qwen4 build) (moe_slot_need)
        int need_c = 0;
        const int need = moe_slot_need(pfbn_, &need_c);
        moe_slot_rows2c_ = need_c;
        if (bt_gran_ && dpf_back_) {
            // [disk-tier-r5bfix] the disk tier's big batch: the usual batch's extension backed now, the rest after the budget
            int need_bc = 0;
            const int need_b = moe_slot_need(dpf_back_, &need_bc);
            moe_slot_rows2c_ = need_bc;
            moe_slot_rows2_ = need_b;
            if (need > 0) {
                moe_slots2_ = (__half*)bt_lazy_alloc(1, need_b, need, (size_t)H * 2, 0, true);
                lend_own_.push_back({(uintptr_t)moe_slots2_, 0});
            }
        } else if (need > 0) {
            moe_slot_rows2_ = need;
            moe_slots2_ = (__half*)dalloc((size_t)need * H * 2);
            bt_regs_.push_back({(char*)moe_slots2_, (size_t)need * H * 2});
            lend_own_.push_back({(uintptr_t)moe_slots2_, 0});
        }
    }
    if (al_arr_ && p_.rank == 0)
        fprintf(stderr, "[flash] big prefill batches: %d rows, rows %d-%d on the KV tails (%zu of %zu chunks, %.1f MB per K / V array; "
                "used while the pool's KV rows end below %.0f%% of it)\n", pfbn_, pfbn_mid_, pfbn_, al_next_, al_pool_.size(),
                al_arr_ / 1048576.0, 100.0 * al_off_ / ((double)rows_ * NKV * kv_hb()));
    possub_ = (int*)dalloc(PFM / 32 * 4);
    dnqk_ = (float*)dalloc((size_t)PFM * 2 * LNK * DK * 4);
    dngb_ = (float*)dalloc((size_t)PFM * 2 * LNV * 4);
    zero_d_ = (int*)dalloc(4);
    attn_split_ = env_int("FLASH_ATTN_SPLIT", 4);  // decode attention key splits (1: old kernel)
    attn_split_ = std::max(1, std::min(8, attn_split_));
    dec_k_ = env_int("FLASH_ATTN_DEC", 1);  // GQA-tile decode attention (0: tc2 / old)
    if (!dec_k_ && env_int("FLASH_ATTN_CHUNK", 0) && p_.rank == 0)
        fprintf(stderr, "[flash] FLASH_ATTN_CHUNK=1 with FLASH_ATTN_DEC=0: decode attention is not batch-invariant (the chunked key "
                        "splits live in the default decode kernel)\n");
    dec_split_ = env_set("FLASH_ATTN_DSPLIT") ? std::max(1, std::min(8, env_int("FLASH_ATTN_DSPLIT", 8))) : 8;
    if (dec_k_) attn_split_ = std::max(attn_split_, dec_split_);
    CUDA_CHECK(cudaFuncSetAttribute(k_qsa_dec<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)QD_SMEM));
    CUDA_CHECK(cudaFuncSetAttribute(k_qsa_dec<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)QD_SMEM1));
    // 2 KV1 blocks per SM need the 100 KB carveout (1 block fits the 64 KB one): ask for it (review L1)
    CUDA_CHECK(cudaFuncSetAttribute(k_qsa_dec<true>, cudaFuncAttributePreferredSharedMemoryCarveout, (int)cudaSharedmemCarveoutMaxShared));
    CUDA_CHECK(cudaFuncSetAttribute(k_qsa_dec<false, 0, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)QD_SMEM));
    CUDA_CHECK(cudaFuncSetAttribute(k_qsa_dec<true, 0, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)QD_SMEM1));
    CUDA_CHECK(cudaFuncSetAttribute(k_qsa_dec<true, 0, true>, cudaFuncAttributePreferredSharedMemoryCarveout, (int)cudaSharedmemCarveoutMaxShared));
    CUDA_CHECK(cudaFuncSetAttribute(k_idx_score_t<>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)IS_SMEM));
    CUDA_CHECK(cudaFuncSetAttribute(k_idx_score_t<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)IS_SMEM));  // [e-idxtile]
    CUDA_CHECK(cudaFuncSetAttribute(k_idx_score_t<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)IS_SMEM));
    CUDA_CHECK(cudaFuncSetAttribute(k_idx_score_mma, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)IT_SMEM));
    if (attn_split_ > 1) attn_spl_ = (float*)dalloc((size_t)(attn_split_ - 1) * XROWS * NQ * (HD + 2) * 4);
    mtok_ = (int*)dalloc(pfbn_ * 4);
    // ([disk-tier-r5bfix] the largest per-row table (2 MB per 4,096 rows): reserved for the disk tier's big batch, backed with it)
    hh_pf_ = (__half*)(bt_gran_ && dpf_back_ ? bt_lazy_alloc(0, dpf_back_, pfbn_, (size_t)LOWRANK * 2, 0, false) : dalloc((size_t)pfbn_ * LOWRANK * 2));
    hcs_ = env_int("FLASH_HCS", 1);  // decode HC down split by groups (0: k_hcd)
    if (hcs_) hcp_ = (float*)dalloc((size_t)DECM * HC * HCD_GPS * HCD_ROWS * 4);
    rinv_pf_ = (float*)dalloc((size_t)pfbn_ * HC * 4);
    logits_ = (float*)dalloc((size_t)MAXM * (p_.voc1 - p_.voc0) * 4);
    pairs_ = (float*)dalloc(MAXM * 2 * 4);
    pairs_all_ = (float*)dalloc((size_t)p_.ngpu * MAXM * 2 * 4);
    cpairs_ = (float*)dalloc(MAXM * 4 * 4);  // [qfn-mtp-conf] draft head (max, token, sum exp, -) per row
    cpairs_all_ = (float*)dalloc((size_t)p_.ngpu * MAXM * 4 * 4);
    dconf_ = (float*)dalloc(MAXM * 4);
    cprod_ = (float*)dalloc(4);
    cgo_ = (int*)dalloc(4);
    otok_ = (int*)dalloc(MAXM * 4);
    sp_ = (SampleParams*)dalloc(sizeof(SampleParams));
    CUDA_CHECK(cudaHostAlloc((void**)&tok_h_, MAXM * 4, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc((void**)&pos_h_, 8, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc((void**)&out_h_, MAXM * 4, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc((void**)&ple_h_, (size_t)MAXM * H * 2, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc((void**)&pfh_tok_, pfbn_ * 4, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc((void**)&pfh_mt_, pfbn_ * 4, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc((void**)&pfh_pos_, 8, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc((void**)&pfh_out_, 8, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc((void**)&pfh_ple_, (size_t)pfbn_ * H * 2, cudaHostAllocDefault));
    cand_ = (float*)dalloc((size_t)MAXM * kTopK * 2 * 4);
    cand_all_ = (float*)dalloc((size_t)p_.ngpu * MAXM * kTopK * 2 * 4);
    motok_ = (int*)dalloc(MAXM * 4);
    mposd_ = (int*)dalloc(4);
    vtok_ = (int*)dalloc(MAXM * 4);
    acc_ = (int*)dalloc(4);
    dr_ = (int*)dalloc(MAXM * 4);
    hist2_ = (int*)dalloc(8);
    CUDA_CHECK(cudaHostAlloc((void**)&em_h_, EM_WORDS * 4, cudaHostAllocMapped | cudaHostAllocPortable));
    memset(em_h_, 0, EM_WORDS * 4);
    lk_avail_ = env_int("FLASH_LOOKUP", 1) && !g_lookup_off.load() && !p_.pp();  // device lookup drafts (0: off)
    lk_on_ = lk_avail_ && !dfl_;  // [q35-dfl-rev M1] the DFlash2 drafter: no lookup steps (its buffers stay for an MTP fallback)
    // [qfn-mtp-conf] defaults from the c=1 server-path sweep (wide 30-prompt set and an agent / code-edit set, graphs
    // warm): kmin 3 / tau 0.60 / kmax 5 wide 351.8 -> 368.6 tok/s, agent 478.3 -> 485.4; kmax 6-7 lose on the agent
    // set (wide verify rows and chain passes cost more at 4K depth). FLASH_MTP_CONF=0: fixed k as before
#ifdef QE_Q35
    // [q35-conf] Qwen4-35B on 1 card: fixed k (server mtp_k 2) beats the confidence chain (code 371.4 vs 369.5 tok/s,
    // narrative 309.9 vs 302.7 with FLASH_MTP_CHAIN=main): off by default, FLASH_MTP_CONF=1 turns it on
    conf_on_ = env_int("FLASH_MTP_CONF", 0) && !p_.pp();
#else
    conf_on_ = env_int("FLASH_MTP_CONF", 1) && !p_.pp();
#endif
    {
        const char* mc = env_str("FLASH_MTP_CHAIN");
#ifdef QE_Q35
        // [q35-mtp-chain] Qwen4-35B: the trunk row as every chain step's hidden (BF16 reference conditional agreement
        // drafts 2 / 3 / 4: 0.47 / 0.18 / 0.17 -> 0.56 / 0.41 / 0.30); FLASH_MTP_CHAIN=pre: the previous draft's streams
        mtp_chain_main_ = !mc || strcmp(mc, "pre") != 0;
        // [q35-rev-m2] batched steps: their own switch FLASH_MTP_CHAIN_B (default pre: main measured -3.1 % at n=2 k=2,
        // -0.8 % at n=8 k=2 on GPU0; n >= 4 runs k=1 there, no chain pass)
        const char* mb = env_str("FLASH_MTP_CHAIN_B");
        mtp_chain_main_b_ = mb && !strcmp(mb, "main");
#else
        mtp_chain_main_ = mc && !strcmp(mc, "main");
#endif
    }
    // (qfn_confk review L2) the chain's keep / stop branch is taken by every rank from the same gathered words, but its
    // p(top-1) comes from __expf in each rank's own SASS: ranks of different compute capability (a multi-arch build on a
    // mixed rig) could round a p at tau differently, and a rank that skips a chain pass hangs its peers in the pass's
    // collectives. Such rigs keep the fixed chain (FLASH_MTP_CONF off); same-model rigs are unchanged
    if (conf_on_ && p_.ngpu > 1) {
        int cc0 = -1;
        bool mixed = false;
        for (int g = 0; g < p_.ngpu; g++) {
            int ma = 0, mi = 0;
            CUDA_CHECK(cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, comm_.dev[g]));
            CUDA_CHECK(cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, comm_.dev[g]));
            const int cc = ma * 10 + mi;
            if (cc0 < 0) cc0 = cc;
            else if (cc != cc0) mixed = true;
        }
        if (mixed) {
            conf_on_ = false;
            if (p_.rank == 0)
                fprintf(stderr, "[flash] TP ranks on GPUs of different compute capability: confidence draft count off (fixed k)\n");
        }
    }
    conf_tau_ = (float)env_double("FLASH_MTP_TAU", 0.60);
    conf_kmax_ = std::max(1, std::min(env_int("FLASH_MTP_CONF_KMAX", 5), MAXP - 1));  // (the kept drafts are the next verify rows: <= MAXP, review H1)
    conf_kmin_ = std::max(1, std::min(env_int("FLASH_MTP_CONF_KMIN", 3), conf_kmax_));
    if (conf_on_ && !lk_avail_) mkstream(&lkst_, cudaStreamNonBlocking, 0);  // (conditional chain bodies; with lookup: below)
    if (env_int("FLASH_DETERMINISTIC", 0)) {  // fixed-order / exact float sums
        // MoE partial / HC down sums ([disk-tier-r5bfix] 16 KB per row: reserved for the disk tier's big batch, backed with it)
        const size_t rb = (size_t)std::max(H, HC * HCD_ROWS + HC) * 8;
        detpart_ = (unsigned long long*)(bt_gran_ && dpf_back_ ? bt_lazy_alloc(0, dpf_back_, pfbn_, rb, 0, false) : dalloc((size_t)pfbn_ * rb));
    }
    if (env_int("FLASH_DBGHASH", 0)) dbgh_ = (unsigned long long*)dalloc((size_t)(LAYERS + 1) * DBGK * 8);
    if (env_int("FLASH_DBG_XQCHK", 0)) {
        xqsnap_ = dalloc((size_t)pfbn_ * H * 2 + (size_t)pfbn_ * (TOPK + 1) * 8);
        if (env_int("FLASH_DBG_GU2X", 0)) actsnap_ = dalloc((size_t)pfbn_ * (TOPK + 1) * NGRP * GRP * 2);
        CUDA_CHECK(cudaHostAlloc((void**)&xqrec_, 8 * 4 + 200 * 24, cudaHostAllocMapped));
        memset(xqrec_, 0, 8 * 4 + 200 * 24);
    }
    if (env_int("FLASH_DBGHASH", 0) == 2) {
        rowh_n_ = pfbn_;
        rowh_ = (unsigned long long*)dalloc((size_t)LAYERS * rowh_n_ * 4 * 8);
        CUDA_CHECK(cudaMemset(rowh_, 0, (size_t)LAYERS * rowh_n_ * 4 * 8));
        rowl1_ = (double*)dalloc((size_t)LAYERS * rowh_n_ * 8);
        CUDA_CHECK(cudaMemset(rowl1_, 0, (size_t)LAYERS * rowh_n_ * 8));
    }
    {  // sequence-parallel HC prefill: row all-gather protocol (2 channels) and the HC scratch of one chunk's own rows
        agflags_ = (unsigned*)dalloc(2 * 2 * kMaxTp * 4);  // [2 channels][kMaxTp senders] flags, then the same acks (pull)
        agseq_ = (unsigned*)dalloc(2 * 4);
        agscnt_ = (unsigned*)dalloc(2 * 2 * kMaxTp * 4);  // [2 channels][push blocks kMaxTp | pull blocks kMaxTp]
        CUDA_CHECK(cudaMemset(agflags_, 0, 2 * 2 * kMaxTp * 4));
        CUDA_CHECK(cudaMemset(agseq_, 0, 2 * 4));
        CUDA_CHECK(cudaMemset(agscnt_, 0, 2 * 2 * kMaxTp * 4));
        // own rows of one collective unit: <= AG_CAP (ARU_MAX / ngpu, 2 cards: 512)
        // [2 sets]: the comm stream's HC reads and the compute stream's (MTP block input) run concurrently
        sp_hu_ = (float*)dalloc((size_t)2 * AG_CAP * HC * HCD_ROWS * 4);
        sp_hss_ = (float*)dalloc((size_t)2 * AG_CAP * HC * 4);
        sp_hh_ = (__half*)dalloc((size_t)2 * AG_CAP * LOWRANK * 2);
        sp_rinv_ = (float*)dalloc((size_t)2 * AG_CAP * HC * 4);
        if (detpart_) {
            sp_det_ = (unsigned long long*)dalloc((size_t)2 * AG_CAP * (HC * HCD_ROWS + HC) * 8);
            CUDA_CHECK(cudaMemset(sp_det_, 0, (size_t)2 * AG_CAP * (HC * HCD_ROWS + HC) * 8));
        }
    }
    // policy (offline sweep over agent / code / edit traces): a match of >= 24 tokens
    // -> 16 drafts, >= 6 -> 8 drafts, shorter -> MTP step
    lk_mmin_ = env_int("FLASH_LK_MIN", 6);
    lk_llo_ = env_int("FLASH_LK_LO", 8);
#ifdef QE_Q35
    // [q35-lookup] Qwen4-35B: 16 drafts from a 16-token match (c=1, 1 card: explain30k 398 -> 406 tok/s, T 0.7 382 -> 413,
    // edit15k 616 -> 627, edit6k flat; matches of 16-23 filled all 8 drafts in 8.2 of 9 tokens)
    lk_hi_ = env_int("FLASH_LK_HI", 16);
#else
    lk_hi_ = env_int("FLASH_LK_HI", 24);
#endif
    lk_lmax_ = env_set("FLASH_LK_LMAX") ? std::min(MAXP - 1, env_int("FLASH_LK_LMAX", 16)) : 16;
    lk_llo_ = std::min(lk_llo_, lk_lmax_);
    if (lk_avail_ || (p_.pp() && env_int("FLASH_CORPUS", 0) > 0)) {
        hd_ = (int*)dalloc((size_t)(max_ctx_ + 64) * 4);
        hn_d_ = (int*)dalloc(4);
        lkbest_ = (unsigned long long*)dalloc(8);
        lk_ = (int*)dalloc(64 * 4);
        lkrg_ = (int*)dalloc(2 * 4);
        // FLASH_LK_REGION=1: region-aware policy: tool call / code nmin 3, L = clamp(l, 4, 16);
        // text nmin 12, L = clamp(l / 2, 4, 8); FLASH_LK_RP=8 comma values override (beta x4)
        if (env_int("FLASH_LK_REGION", 0)) {
            int rp[8] = {3, 4, 4, 16, 12, 2, 4, 8};
            if (env_str("FLASH_LK_RP")) sscanf(env_str("FLASH_LK_RP"), "%d,%d,%d,%d,%d,%d,%d,%d", rp, rp + 1, rp + 2, rp + 3, rp + 4, rp + 5, rp + 6, rp + 7);
            rp[3] = std::min(rp[3], MAXP - 1);
            rp[7] = std::min(rp[7], MAXP - 1);
            lkrp_ = (int*)dalloc(8 * 4);
            CUDA_CHECK(cudaMemcpy(lkrp_, rp, 32, cudaMemcpyHostToDevice));
        }
        mkstream(&lkst_, cudaStreamNonBlocking, 0);
        // FLASH_CORPUS=1048576 (tokens) turns it on: server measurements were inconclusive
        ccap_ = env_int("FLASH_CORPUS", 0);
        if (ccap_ > 0) {
            cd_ = (int*)dalloc((size_t)(ccap_ + 64) * 4);
            CUDA_CHECK(cudaMemset(cd_, 0xff, (size_t)(ccap_ + 64) * 4));  // -1: separator / empty
            cn_d_ = (int*)dalloc(8);
            CUDA_CHECK(cudaMemset(cn_d_, 0, 8));
            corpus_scan_ = env_int("FLASH_CORPUS_SCAN", 1 << 21);
            fprintf(stderr, "[flash] lookup corpus: %d tokens (%.1f MB VRAM), accumulates the finished replies%s\n",
                    ccap_, (double)(ccap_ + 64) * 4 / 1048576.0,
                    lk_avail_ || !p_.pp() ? ""
                    : env_int("FLASH_PP_LOOKUP", 0) ? " (pp stages: read by the batched lookup drafts, FLASH_PP_LOOKUP=1)"
                                                    : " (pp stages: lookup drafts off, FLASH_PP_LOOKUP=1 turns them on)");
            lkbestc_ = (unsigned long long*)dalloc(8);
            CUDA_CHECK(cudaMemset(lkbestc_, 0, 8));
            lkc_ = (unsigned long long*)dalloc((size_t)MAXM * 8);
            CUDA_CHECK(cudaMemset(lkc_, 0, (size_t)MAXM * 8));
            blkccnt_ = (unsigned long long*)dalloc(8);
            CUDA_CHECK(cudaMemset(blkccnt_, 0, 8));
        }
    }
    CUDA_CHECK(cudaHostGetDevicePointer((void**)&em_, em_h_, 0));
    if (env_int("FLASH_NF_LAYERS", 0)) {
        CUDA_CHECK(cudaHostAlloc((void**)&nfl_h_, (LAYERS + 1) * 4, cudaHostAllocMapped | cudaHostAllocPortable));
        memset(nfl_h_, 0, (LAYERS + 1) * 4);
        CUDA_CHECK(cudaHostGetDevicePointer((void**)&nfl_d_, nfl_h_, 0));
    }
    if (env_int("FLASH_NF_SITES", 0)) {  // [i73-sm120]
        CUDA_CHECK(cudaHostAlloc((void**)&nfs_h_, 16, cudaHostAllocMapped | cudaHostAllocPortable));
        memset(nfs_h_, 0, 16);
        CUDA_CHECK(cudaHostGetDevicePointer((void**)&nfs_d_, nfs_h_, 0));
    }
    if (env_int("FLASH_GUARD", 1)) {
        CUDA_CHECK(cudaHostAlloc((void**)&nf_h_, 4, cudaHostAllocMapped | cudaHostAllocPortable));
        *nf_h_ = 0;
        CUDA_CHECK(cudaHostGetDevicePointer((void**)&nf_d_, nf_h_, 0));
        CUDA_CHECK(cudaHostAlloc((void**)&nfr_h_, MAXM * 4, cudaHostAllocMapped | cudaHostAllocPortable));
        memset(nfr_h_, 0, MAXM * 4);
        CUDA_CHECK(cudaHostGetDevicePointer((void**)&nfr_d_, nfr_h_, 0));
    }
    // the QSA exchanges' receive slots and flags are written by the peers' kernels: device memory reached over P2P,
    // or, without peer access (no P2P driver, QE_P2P=0), pinned host memory every card maps (zero-copy). Earlier
    // versions on such a box wrote into the peers' device memory and crashed in the first prefill.
    auto palloc = [&](size_t bytes) -> void* {
        if (comm_.p2p || p_.ngpu < 2) return dalloc(bytes);
        void* h = nullptr;
        CUDA_CHECK(cudaHostAlloc(&h, bytes, cudaHostAllocMapped | cudaHostAllocPortable));
        memset(h, 0, bytes);
        void* d = nullptr;
        CUDA_CHECK(cudaHostGetDevicePointer(&d, h, 0));
        return d;
    };
    if (!comm_.p2p && p_.ngpu > 1 && p_.rank == 0)
        fprintf(stderr, "[flash] no peer access: attention exchanges through pinned host memory (slower than P2P)\n");
    xrecv_ = (float*)palloc((size_t)XSLOT * p_.ngpu * XROWS * xper(p_) * 4);
    xscnt_ = (unsigned*)dalloc(kMaxTp * 4);
    xqscnt_ = (unsigned*)dalloc(kMaxTp * 4);
    xflags_ = (unsigned*)palloc(kMaxTp * 4);
    xseq_ = (unsigned*)dalloc(4);
    xdone_ = (unsigned*)dalloc(4);
    xqrecv_ = (float*)palloc((size_t)XSLOT * p_.ngpu * XROWS * qper(p_) * 4);
    // (the test switch QE_HOST_DEVSLOT=0, host-mapped receive slots, is gone: host -> host copy nodes in the prefill
    // graphs ended in launch failures, and xchg_send requires device slots; review comm F5)
    if (env_set("QE_HOST_DEVSLOT") && !env_int("QE_HOST_DEVSLOT", 1) && p_.rank == 0) {
        static std::atomic<int> once{0};
        if (!once.exchange(1))
            fprintf(stderr, "[flash] QE_HOST_DEVSLOT=0 is no longer supported (host-mapped receive slots failed in the "
                            "prefill graphs): ignored\n");
    }
    if (!comm_.p2p && p_.ngpu > 1 && comm_.xfer == kXferHost && env_int("QE_HOST_STAGED", 1)) {
        xrecvd_ = (float*)dalloc((size_t)XSLOT * p_.ngpu * XROWS * xper(p_) * 4);
        xqrecvd_ = (float*)dalloc((size_t)XSLOT * p_.ngpu * XROWS * qper(p_) * 4);
        if (env_int("QE_HOST_DEVFLAG", 1)) {
            xflagd_ = (unsigned*)dalloc(kMaxTp * sizeof(unsigned));
            xqflagd_ = (unsigned*)dalloc(kMaxTp * sizeof(unsigned));
            CUDA_CHECK(cudaMemset(xflagd_, 0, kMaxTp * sizeof(unsigned)));
            CUDA_CHECK(cudaMemset(xqflagd_, 0, kMaxTp * sizeof(unsigned)));
            xiflagd_ = (unsigned*)dalloc(kMaxTp * sizeof(unsigned));
            CUDA_CHECK(cudaMemset(xiflagd_, 0, kMaxTp * sizeof(unsigned)));
            xpcnt_ = (unsigned*)dalloc(3 * kMaxTp * 4);
            CUDA_CHECK(cudaMemset(xpcnt_, 0, 3 * kMaxTp * 4));
        }
    }
    xqflags_ = (unsigned*)palloc(kMaxTp * 4);
    xqseq_ = (unsigned*)dalloc(4);
    xqdone_ = (unsigned*)dalloc(4);
    xirecv_ = (float*)palloc((size_t)XSLOT * p_.ngpu * XROWS * IDX_TOPB * 4);
    xiflags_ = (unsigned*)palloc(kMaxTp * 4);
    if (comm_.p2p && comm_.dhost && p_.ngpu > 1) {  // decode exchanges through host memory (QE_DECODE_COMM / calibration)
        // on this card's NUMA node (it polls them), host pointer = device pointer (checked in comm_host_alloc)
        auto halloc = [&](size_t bytes) -> void* { return comm_host_alloc(bytes, gpu_numa_node(dev_)); };
        xrecvH_ = (float*)halloc((size_t)XSLOT * p_.ngpu * XROWS * xper(p_) * 4);
        xqrecvH_ = (float*)halloc((size_t)XSLOT * p_.ngpu * XROWS * qper(p_) * 4);
        xirecvH_ = (float*)halloc((size_t)XSLOT * p_.ngpu * XROWS * IDX_TOPB * 4);
        xflagsH_ = (unsigned*)halloc(kMaxTp * sizeof(unsigned));
        xqflagsH_ = (unsigned*)halloc(kMaxTp * sizeof(unsigned));
        xiflagsH_ = (unsigned*)halloc(kMaxTp * sizeof(unsigned));
        if (env_int("QE_HOST_XPULL", 1)) {  // their device pull slots (xpull, bpx03#21), outside allocs_: free_dhost frees them
            // (an allocation failure only costs speed: the consumers then read the host slots, as before)
            const size_t bx = (size_t)XSLOT * p_.ngpu * XROWS * xper(p_) * 4, bq = (size_t)XSLOT * p_.ngpu * XROWS * qper(p_) * 4;
            void* q[6] = {};
            const size_t b[6] = {bx, bq, kMaxTp * sizeof(unsigned), kMaxTp * sizeof(unsigned),
                                 kMaxTp * sizeof(unsigned), 3 * kMaxTp * sizeof(unsigned)};
            bool ok = true;
            for (int i = 0; i < 6 && ok; i++)
                if (cudaMalloc(&q[i], b[i]) != cudaSuccess) (void)cudaGetLastError(), q[i] = nullptr, ok = false;
                else CUDA_CHECK(cudaMemsetAsync(q[i], 0, b[i], st_));
            if (ok) {
                CUDA_CHECK(cudaStreamSynchronize(st_));
                xrecvdH_ = (float*)q[0], xqrecvdH_ = (float*)q[1];
                xflagdH_ = (unsigned*)q[2], xqflagdH_ = (unsigned*)q[3], xiflagdH_ = (unsigned*)q[4], xpcntH_ = (unsigned*)q[5];
            } else {
                for (void* v : q) if (v) cudaFree(v);
                fprintf(stderr, "[flash] GPU%d: no VRAM for the device pull slots of the host decode path (%.0f MB): "
                                "its attention exchanges read host memory (slower)\n", dev_, (bx + bq) / 1048576.0);
            }
        }
        dhs_ = true;
        dpath_[0] = dpath_[1] = comm_.dxfer;
        dhx_ = comm_.dxfer == kXferHost;
    }
    xiseq_ = (unsigned*)dalloc(4);
    xidone_ = (unsigned*)dalloc(4);
    xiscnt_ = (unsigned*)dalloc(kMaxTp * 4);
    alloc_staging();  // staged prefill transfers (FLASH_COMM ce / host)
    // block selection of a whole prefill chunk at once (XROWS rows: one indexer exchange per chunk, not per 32 rows)
    if (kvs_) psel_ = (int*)dalloc((size_t)MAXM * (srows_ / IDX_R) * 4);
    iscore_ = (float*)dalloc((size_t)kIdxRows * lbc_ * 4);  // ([q4pf-pfm-lend] qsa sub-chunks of kIdxRows rows; [q35-rev-m1] context blocks)
    isel_ = (int*)dalloc((size_t)kIdxRows * lbc_ * 4);
    insel_ = (int*)dalloc(XROWS * 4);
    {  // block unions of the prefill attention's row groups (k_qpf_union)
        const int ng = (XROWS + QP_R - 1) / QP_R;
        qpu_.U = (int*)dalloc((size_t)ng * 4);
        qpu_.ublk = (int*)dalloc((size_t)ng * QP_UMAX * 4);
        qpu_.um = (unsigned char*)dalloc((size_t)ng * QP_UMAX);
        qpu_.ctr = (unsigned*)dalloc(2 * 4);
        CUDA_CHECK(cudaMemset(qpu_.ctr, 0, 2 * 4));
    }
    iloc_ = (unsigned*)dalloc((size_t)XROWS * IDX_TOPB * 4);
    dnctr_ = (unsigned*)dalloc((size_t)LNV * 4);  // [q35-dnfuse] (allocated here: never inside a graph capture)
    CUDA_CHECK(cudaMemset(dnctr_, 0, (size_t)LNV * 4));
#ifdef QE_Q35
    // [q35-idxseg] FLASH_IDX_SEG (default 1; 0: one k_idx_local block per decode row): decode rows' top-512 in segments
    if (env_int("FLASH_IDX_SEG", 1)) {
#else
    if (env_int("FLASH_IDX_SEG", 0)) {
#endif
        idx_seg_s_ = (lbc_ + IDX_SEG - 1) / IDX_SEG;
        // the merge keeps S x IDX_TOPB keys in dynamic shared memory next to the kernel's static shared memory, within the
        // card's opt-in limit ([q35-rev-h4]: the static 9 KB was not counted, S 45..48 aborted at start-up; S <= 44 on a
        // 3090, ~360K tokens per card); larger contexts merge from L2 ([q35-ctx-1m]), or with FLASH_IDX_SEG_GM=0 keep
        // k_idx_local / k_idx_select (never an abort)
        {
            int optin = 0;
            CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev_));
            cudaFuncAttributes fa{};
            CUDA_CHECK(cudaFuncGetAttributes(&fa, k_idx_local_seg1));
            idx_seg_gm_ = false;
            if ((size_t)std::max(idx_seg_s_ * IDX_TOPB, IDX_SMALL) * 4 + fa.sharedSizeBytes > (size_t)optin &&
                env_int("FLASH_IDX_SEG_GM", 1) && (size_t)IDX_SMALL * 4 + fa.sharedSizeBytes <= (size_t)optin) {
                // [q35-ctx-1m] the merge from global memory (L2) instead of the one-block-per-row fallback
                idx_seg_gm_ = true;
                if (p_.rank == 0)
                    fprintf(stderr, "[flash] decode indexer: %d segments exceed the shared-memory merge (%d B opt-in): the merge reads "
                            "its candidates from L2 (FLASH_IDX_SEG_GM=0: one block per row)\n", idx_seg_s_, optin);
            } else if ((size_t)std::max(idx_seg_s_ * IDX_TOPB, IDX_SMALL) * 4 + fa.sharedSizeBytes > (size_t)optin) {
                if (p_.rank == 0)
                    fprintf(stderr, "[flash] decode indexer: %d segments exceed the shared-memory merge (%d B opt-in, %zu B static): "
                            "one block per row (k_idx_local / k_idx_select)\n", idx_seg_s_, optin,
                            (size_t)fa.sharedSizeBytes);
                idx_seg_s_ = 0;
            }
        }
        if (idx_seg_s_ > 0)
            CUDA_CHECK(cudaFuncSetAttribute(k_idx_local_seg1, cudaFuncAttributeMaxDynamicSharedMemorySize, idx_seg_smem()));
        if (idx_seg_s_ > 0 && !idx_seg_gm_ && cudaFuncSetAttribute(k_idx_local_merge, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                   idx_seg_s_ * IDX_TOPB * 4) != cudaSuccess)
            cudaGetLastError();  // [q35-rev-l1] (debug path FLASH_IDX_SEG1=0: beyond the limit its launch reports the error)
        if (idx_seg_s_ > 0) {
            icand_ = (unsigned*)dalloc((size_t)MAXM * idx_seg_s_ * IDX_TOPB * 4);
            ictr_ = (unsigned*)dalloc((size_t)MAXM * 4);
            CUDA_CHECK(cudaMemset(ictr_, 0, (size_t)MAXM * 4));
            iscnt_ = (unsigned*)dalloc((size_t)MAXM * idx_seg_s_ * 4);
            {  // [q35-rev-m3] k_idx_select_seg's blocks spin on lower segments of their row: launches only while every
               // block of the grid can be resident at once (else k_idx_select)
                int nb = 0, nsm = 0;
                CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k_idx_select_seg, 512, 0));
                CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev_));
                isel_cap_ = nb * nsm;
            }
            isdone_ = (unsigned*)dalloc((size_t)MAXM * 4);
            if (p_.ngpu > 1) ithr_ = (unsigned*)dalloc((size_t)MAXM * 4);  // [e-idxsel-tp]
            CUDA_CHECK(cudaMemset(iscnt_, 0, (size_t)MAXM * idx_seg_s_ * 4));
            CUDA_CHECK(cudaMemset(isdone_, 0, (size_t)MAXM * 4));
        }
    }
    {  // the local block keys in shared memory when they fit (3 cards at 262144: 87.5 KB), else in place of the scores
        int optin = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev_));
        const size_t kb = std::max<size_t>((size_t)lbc_ * 4, 1024);
        idx_gk_ = kb + 2048 > (size_t)optin;
        if (!idx_gk_) CUDA_CHECK(cudaFuncSetAttribute(k_idx_local<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kb));
    }
    alloc_slots();  // recurrent state of the other sequence slots (flash_seq.cu), before the expert budget
    const double mem_w1 = wbytes_ / 1e9;
    load_deferred_groups();
    if (env_int("FLASH_MEM_SPLIT", 0))
        fprintf(stderr, "[mem] GPU%d rank %d: weights loaded before the state %.2f GB, state / buffers / KV %.2f GB (KV rows %lld), expert groups %.2f GB\n",
                dev_, p_.rank, mem_w0, mem_w1 - mem_w0, (long long)rows_, wbytes_ / 1e9 - mem_w1);
    ec_init();
    pfs_init();
    oom_reserve_take();  // emergency reserve (FLASH_OOM_RESERVE_MB), out of the margin left after the budget
    if (kvs_) {
        CHECK(dec_k_ && !qsa_a_ && env_int("FLASH_ATTN_TC", 2) == 2,
              "flash: FLASH_KV_STREAM needs the default attention kernels (FLASH_ATTN_DEC, FLASH_ATTN_TC=2, no FLASH_QSA_A)");
        if (!ec_n_ || !ec_on_) kvs_set_pe(kvs_P_);
        if (kvh_lazy_) {  // pinned at start: one sequence of max_ctx; then one slab ahead of the regions' top
            CUDA_CHECK(cudaSetDevice(dev_));
            const int r1 = std::min(rows_, (srows_ + kvh_slab_ - 1) / kvh_slab_ * kvh_slab_);
            kvh_pin(0, r1);
            size_t rowb = 0;
            for (auto& a : kvh_arr_) rowb += a.row;
            kvs_host_ = (size_t)r1 * rowb;
            kvh_pinned_ = kvh_min_ = r1;
        }
        fprintf(stderr, "[flash] GPU%d KV in RAM: pool %d rows (%lld positions, %.2f GB host%s), block cache %d x 4 rows per layer (%.0f MB), indexer keys %.0f MB, nq_pool %.0f (%.0f B/pos%s)\n",
                dev_, rows_, (long long)rows_ / p_.own * p_.period, (double)rows_ * kv_nq_own(p_) * kv_layer_tok_bytes() / 1e9,
                kvh_lazy_ ? ", pinned as used" : ", pinned at start", kvs_P_,
                kvs_P_ * IDX_R * kv_layer_tok_bytes() / 1e6, kv_nq_own(p_) * rows_ / IDX_R * IDX_HD * 2 / 1e6,
                g_kv_worst_nq > 0 ? (double)g_kv_worst_nq : kv_nq_own(p_),   // R5a: the pool geometry as the clamp applied it
                (g_kv_worst_nq > 0 ? (double)g_kv_worst_nq : kv_nq_own(p_)) * kv_layer_tok_bytes() * p_.own / p_.period,
                g_kv_worst_nq > 0 ? ", worst-nq clamp" : "");                // the applied cap is rows_/positions, printed above
    }
}

// ---------------------------------------------------------------- VRAM pressure (other processes take memory)
namespace {
std::atomic<int> g_vstate{0};  // 0 idle, 1 a chunk move, 2 a prompt in the pipeline (mode A)
}  // namespace
bool Worker::vmove_begin() { int z = 0; return g_vstate.compare_exchange_strong(z, 1); }
void Worker::vmove_end() { g_vstate.store(0); }
void Worker::pp_hold_begin() {
    for (int z = 0; !g_vstate.compare_exchange_weak(z, 2); z = 0) std::this_thread::yield();
}
void Worker::pp_hold_end() { g_vstate.store(0); }
namespace {
double vnow() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
bool vmm_host_ok(int dev) {
    CUdevice cd;
    int a = 0, b = 0;
    if (cuDeviceGet(&cd, dev) != CUDA_SUCCESS) return false;
    cuDeviceGetAttribute(&a, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cd);
    cuDeviceGetAttribute(&b, CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cd);
    return a && b;
}
}  // namespace

char* Worker::vmm_groups(size_t bytes, const std::vector<double>& hot) {
    static const bool on = env_int("FLASH_VRAM_ADAPT", 1) != 0;
    if (!on || !vmm_host_ok(dev_)) return nullptr;
    CUdevice cd;
    if (cuDeviceGet(&cd, dev_) != CUDA_SUCCESS) return nullptr;
    CUmemAllocationProp pr = {};
    pr.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    pr.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    pr.location.id = cd;
    size_t g = 0;
    if (cuMemGetAllocationGranularity(&g, &pr, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || !g) return nullptr;
    static const size_t chunk = std::max<size_t>(1, env_int("FLASH_VRAM_CHUNK_MB", 32)) << 20;
    const size_t ch = (chunk + g - 1) / g * g, total = (bytes + g - 1) / g * g;
    CUdeviceptr va = 0;
    if (cuMemAddressReserve(&va, total, g, 0, 0) != CUDA_SUCCESS) return nullptr;
    std::vector<VChunk> made;
    auto undo = [&] {
        for (auto& c : made) { cuMemUnmap((CUdeviceptr)(uintptr_t)c.va, c.bytes); cuMemRelease(c.hdev); }
        cuMemAddressFree(va, total);
        (void)cudaGetLastError();
        return (char*)nullptr;
    };
    for (size_t off = 0; off < total; off += ch) {
        const size_t sz = std::min(ch, total - off);
        CUmemGenericAllocationHandle h;
        if (cuMemCreate(&h, sz, &pr, 0) != CUDA_SUCCESS) return undo();
        if (cuMemMap(va + off, sz, 0, h, 0) != CUDA_SUCCESS) { cuMemRelease(h); return undo(); }
        const size_t g0 = off / GRP_BYTES, g1 = std::min(hot.size(), (off + sz + GRP_BYTES - 1) / GRP_BYTES);
        double hs = 0;
        for (size_t i = g0; i < g1; i++) hs = std::max(hs, hot[i]);  // a chunk is as hot as its hottest group
        made.push_back({(char*)(uintptr_t)(va + off), sz, (unsigned long long)h, 0, hs, false});
    }
    // read by this card; in mode A also by the stages of the other cards (shared expert views)
    std::vector<CUmemAccessDesc> ad;
    int nd = 0;
    cudaGetDeviceCount(&nd);
    for (int d = 0; d < nd; d++) {
        int can = d == dev_;
        if (!can) cudaDeviceCanAccessPeer(&can, d, dev_);
        if (!can) continue;
        if (!vmm_host_ok(d)) return undo();  // (a moved chunk is host memory every reader maps: all must support it, L5)
        CUmemAccessDesc x = {};
        x.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        x.location.id = d;
        x.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        ad.push_back(x);
    }
    if (cuMemSetAccess(va, total, ad.data(), ad.size()) != CUDA_SUCCESS) return undo();
    CUDA_CHECK(cudaMemsetAsync((void*)(uintptr_t)va, 0, total, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    wbytes_ += total;
    allocs_.push_back({(void*)(uintptr_t)va, total});
    {  // [q4-i59] its mappings (the chunks; their handles stay in vch_)
        std::vector<size_t> segs;
        for (auto& c : made) segs.push_back(c.bytes);
        vmm_ranges_.push_back({(uintptr_t)va, segs});
    }
    vch_.insert(vch_.end(), made.begin(), made.end());
    return (char*)(uintptr_t)va;
}

void Worker::set_serving() {
    vready_ = true;
    bool anyres = false;  // ([small-vram] review L8: no resident routed group at all, e.g. an 8 GB card: nothing to move)
    for (const Layer& L : L_) anyres |= L.ndev > 0;
    if (vch_.empty() && p_.rank == 0 && !views() && anyres)
        fprintf(stderr, "[flash] VRAM pressure: resident expert groups are not movable on this start (FLASH_VRAM_ADAPT=0, no VMM, or "
                "no deferred group load): VRAM taken by other processes is met by dropping graphs only\n");
    else if (vch_.empty() && p_.rank == 0 && !views())
        fprintf(stderr, "[flash] VRAM pressure: no routed expert group is resident on this card (all in host memory): VRAM taken by "
                "other processes is met by dropping graphs and the expert cache\n");
}

void Worker::vram_quiesce() {
    for (cudaStream_t s : {st_, cst_, cst2_, pfs_, pfs2_, lkst_, hopst_, xcs_, dst_, ec_cs_, elcs_[0], elcs_[1]})  // (every stream this worker made)
        if (s) CUDA_CHECK(cudaStreamSynchronize(s));
}

// Moves chunk contents between device and host memory at the same VA: new memory mapped at a staging VA, copied there
// (the groups are read-only weights: copied while kernels run), every stream of this worker idle, then the chunk's VA
// remapped to the new memory and the old memory released. At most FLASH_VRAM_STEP_MB per call (bounded host time).
size_t Worker::vram_move(bool to_host, size_t want) {
    static const size_t step = std::max<size_t>(1, env_int("FLASH_VRAM_STEP_MB", 256)) << 20;
    auto& vch = vch_;
    auto& vtmp = vtmp_;
    auto& vtmp_bytes = vtmp_bytes_;
    auto& host_bytes = vhost_bytes_;
    const int dev = dev_;
    cudaStream_t vst = vst_;
    CUdevice cd;
    if (cuDeviceGet(&cd, dev) != CUDA_SUCCESS) return 0;
    int numa = -1;
    cuDeviceGetAttribute(&numa, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, cd);
    CUmemAllocationProp pr = {};
    pr.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    if (to_host) { pr.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA; pr.location.id = numa < 0 ? 0 : numa; }
    else { pr.location.type = CU_MEM_LOCATION_TYPE_DEVICE; pr.location.id = cd; }
    if (g_vstate.load() != 0) {  // mode A: a prompt is in the pipeline: no staging now (it would be discarded), back off
        vback_ = vnow() + 1.0;
        return 0;
    }
    std::vector<size_t> pick;
    size_t tot = 0;
    size_t lim = std::min(want, step);
    if (to_host) {  // pinned host memory: never past the host's margin (host_mem.h), else the OOM killer
        const size_t hr = qe_hostmem::headroom(true), keep = (size_t)2 << 30;
        if (hr < lim + keep) {
            if (!vhost_short_logged_)
                fprintf(stderr, "[flash] GPU%d VRAM pressure: host memory short (MemAvailable %.1f GB, margin %.1f GB): resident expert "
                        "groups stay on the card%s\n", dev, qe_hostmem::available() / 1e9, qe_hostmem::margin() / 1e9,
                        hr > keep ? " (fewer moved)" : "");
            vhost_short_logged_ = true;
            lim = hr > keep ? hr - keep : 0;
            if (lim < ((size_t)32 << 20)) return 0;
        } else {
            vhost_short_logged_ = false;
        }
        for (size_t i = 0; i < vch.size() && tot < lim; i++)
            if (!vch[i].host) { pick.push_back(i); tot += vch[i].bytes; }
    } else {
        for (size_t i = vch.size(); i-- > 0;)  // hottest first back (chunks larger than what is left are skipped)
            if (vch[i].host && tot + vch[i].bytes <= lim) { pick.push_back(i); tot += vch[i].bytes; }
    }
    if (pick.empty()) return 0;
    if (vtmp_bytes < tot) {
        if (vtmp) cuMemAddressFree((CUdeviceptr)vtmp, vtmp_bytes);
        vtmp = 0;
        vtmp_bytes = std::max(tot, step);
        CUdeviceptr v = 0;
        if (cuMemAddressReserve(&v, vtmp_bytes, 0, 0, 0) != CUDA_SUCCESS) { vtmp_bytes = 0; (void)cudaGetLastError(); return 0; }
        vtmp = (unsigned long long)v;
    }
    CUmemAccessDesc me = {};
    me.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    me.location.id = cd;
    me.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    std::vector<CUmemAccessDesc> all;
    int nd = 0;
    cudaGetDeviceCount(&nd);
    for (int d = 0; d < nd; d++) {
        int can = d == dev;
        if (!can) cudaDeviceCanAccessPeer(&can, d, dev);
        if (!can) continue;
        CUmemAccessDesc x = me;
        x.location.id = d;
        all.push_back(x);
    }
    QeWdSlow slow;  // (driver calls that may take a while: the peers' watchdogs wait instead of trapping)
    std::vector<unsigned long long> nh;
    size_t off = 0;
    for (size_t j = 0; j < pick.size(); j++) {
        auto& c = vch[pick[j]];
        CUmemGenericAllocationHandle h;
        if (cuMemCreate(&h, c.bytes, &pr, 0) != CUDA_SUCCESS) break;  // no host / device memory for it: stop here
        if (cuMemMap((CUdeviceptr)vtmp + off, c.bytes, 0, h, 0) != CUDA_SUCCESS) { cuMemRelease(h); break; }
        if (cuMemSetAccess((CUdeviceptr)vtmp + off, c.bytes, &me, 1) != CUDA_SUCCESS) {
            cuMemUnmap((CUdeviceptr)vtmp + off, c.bytes);
            cuMemRelease(h);
            break;
        }
        CUDA_CHECK(cudaMemcpyAsync((char*)(uintptr_t)vtmp + off, c.va, c.bytes, cudaMemcpyDefault, vst));
        nh.push_back((unsigned long long)h);
        off += c.bytes;
    }
    (void)cudaGetLastError();
    CUDA_CHECK(cudaStreamSynchronize(vst));
    if (!vmove_begin()) {  // mode A: a prompt is in the pipeline (the stages read these groups): not now
        for (size_t j = 0, o2 = 0; j < nh.size(); o2 += vch[pick[j]].bytes, j++) {
            cuMemUnmap((CUdeviceptr)vtmp + o2, vch[pick[j]].bytes);
            cuMemRelease((CUmemGenericAllocationHandle)nh[j]);
        }
        return 0;
    }
    vram_quiesce();
    size_t moved = 0;
    off = 0;
    for (size_t j = 0; j < nh.size(); j++) {
        auto& c = vch[pick[j]];
        const CUdeviceptr va = (CUdeviceptr)(uintptr_t)c.va;
        CHECK(cuMemUnmap(va, c.bytes) == CUDA_SUCCESS, "flash: VRAM move: unmap failed");
        CHECK(cuMemMap(va, c.bytes, 0, (CUmemGenericAllocationHandle)nh[j], 0) == CUDA_SUCCESS, "flash: VRAM move: map failed");
        CHECK(cuMemSetAccess(va, c.bytes, all.data(), all.size()) == CUDA_SUCCESS, "flash: VRAM move: access failed");
        CHECK(cuMemUnmap((CUdeviceptr)vtmp + off, c.bytes) == CUDA_SUCCESS, "flash: VRAM move: unmap of the staging VA failed");
        cuMemRelease(to_host ? c.hdev : c.hhost);  // the old memory: freed (VRAM back to the driver / host memory unpinned)
        if (to_host) { c.hhost = nh[j]; c.hdev = 0; host_bytes += c.bytes; }
        else { c.hdev = nh[j]; c.hhost = 0; host_bytes -= c.bytes; }
        c.host = to_host;
        moved += c.bytes;
        off += c.bytes;
    }
    vmove_end();
    return moved;
}

size_t Worker::vram_reclaim(size_t need, const char* why) {
    if (!vadapt_ || need == 0) return 0;
    if (vtid_.load() != std::thread::id{} && !vram_owner_here()) return 0;  // (only this worker's serving thread moves its chunks)
    CUDA_CHECK(cudaSetDevice(dev_));
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st_, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) { (void)cudaGetLastError(); return 0; }
    if (!vst_) mkstream(&vst_, cudaStreamNonBlocking, 0);
    const double t0 = vnow(), f0 = free_bytes() / 1048576.0;
    const size_t m = vram_move(true, need);
    if (m) {
        vlog_moved_ += m;
        if (t0 - vlog_ > 2.0 || why) {
            fprintf(stderr, "[flash] GPU%d VRAM pressure (%s): %.0f MB free, %.0f MB of resident expert groups moved to host "
                    "memory (%.0f MB host-backed now, %.0f ms), %.0f MB free after\n", dev_, why ? why : "free memory below the low mark",
                    f0, vlog_moved_ / 1048576.0, vhost_bytes_ / 1048576.0, (vnow() - t0) * 1e3, free_bytes() / 1048576.0);
            vlog_ = t0;
            vlog_moved_ = 0;
        }
    }
    return m;
}

size_t Worker::vram_lend(size_t need, const char* why) {
    if (!vadapt_ || need == 0) return 0;
    // ([q4int2-review M2] the caller holds the driver gate, so the owning serving thread is not inside a move; mode B,
    // whose stage threads step on their own, never lends: qe_vram_lend)
    const std::thread::id prev = vtid_.exchange(std::this_thread::get_id());
    if (vlend_free_ < 0 && !vhost_bytes_) {  // [i71-vision-lend] the level to return to
        vlend_free_ = (long long)free_bytes();
        vlend_sum_ = vlend_free_ + (long long)wbytes_ + card_peer_bytes(nullptr);
    }
    const size_t m = vram_reclaim(need, why);
    if (!vhost_bytes_) vlend_free_ = -1;  // (nothing moved)
    vtid_.store(prev);
    return m;
}

// (owner only: vram_tick takes ownership only on a serving thread or when nobody owns the moves, review R6-L2)
size_t Worker::vram_regrow(size_t max_bytes) {
    if (!vadapt_ || (!vhost_bytes_ && !fx_off_bytes_)) return 0;
    if (vtid_.load() != std::thread::id{} && !vram_owner_here()) return 0;
    CUDA_CHECK(cudaSetDevice(dev_));
    if (!vhost_bytes_) return ec_fx_regrow(max_bytes);  // [q4-i59 M3a] the hot resident chunks first, then the fx pieces
    if (!vst_) mkstream(&vst_, cudaStreamNonBlocking, 0);
    const double t0 = vnow();
    const size_t m = vram_move(false, max_bytes);
    if (!vhost_bytes_) vlend_free_ = -1;  // [i71-vision-lend] every lent group is back
    if (m)
        fprintf(stderr, "[flash] GPU%d VRAM free again: %.0f MB of expert groups back on the device (%.0f MB still host-backed, "
                "%.0f ms), %.0f MB free\n", dev_, m / 1048576.0, vhost_bytes_ / 1048576.0, (vnow() - t0) * 1e3, free_bytes() / 1048576.0);
    return m;
}

// [q4-vram-cw] the card peers' tracked device bytes (own memory, not the band / views they map) + their graphs' estimate;
// *slack: their untracked growth allowance (workspaces). Read from this worker's thread while the peers run on theirs:
// relaxed word reads (a value one allocation old is fine for a 200 ms check)
long long Worker::card_peer_bytes(long long* slack) const {
    long long b = 0, sl = 0;
    for (const Worker* w : card_peers_) {
        b += (long long)__atomic_load_n(&w->wbytes_, __ATOMIC_RELAXED) - (long long)__atomic_load_n(&w->vhost_bytes_, __ATOMIC_RELAXED) +
             (long long)w->gbytes_.load(std::memory_order_relaxed);
        sl += (long long)w->gbudget_ + (64LL << 20);
    }
    if (slack) *slack = sl;
    return b;
}

void Worker::vram_tick() {
    if (!vadapt_) return;
    // ownership of the expert-group moves: taken by a thread that drives the workers (tl_serving), or when nobody owns
    // them; any other caller leaves them to the owner (so vram_regrow / vram_reclaim's owner checks can fail, R6-L2)
    if (!vram_owner_here()) {
        if (!tl_serving && vtid_.load() != std::thread::id{}) return;
        vtid_.store(std::this_thread::get_id());
    }
    static const double every = env_int("FLASH_VRAM_CHECK_MS", 200) / 1e3;
    const double now = vnow();
    if (now - vlast_ < every || now < vback_) return;
    vlast_ = now;
    static const size_t low = (size_t)env_int("FLASH_VRAM_LOW_MB", 128) << 20, target = (size_t)env_int("FLASH_VRAM_TARGET_MB", 256) << 20;
    const size_t fr = free_bytes();
    // what other processes took (their growth since the start): only that is given back, and it comes back as soon as
    // they give it up again (review H1: the engine's own graph / workspace growth used to move experts for good)
    // [q4-vram-cw] + the other workers of this process on this card (D3 C workers, stages): their bytes and graphs are own
    long long peer_slack = 0;
    const long long own = (long long)wbytes_ - (long long)vhost_bytes_ + card_peer_bytes(&peer_slack);
    // (NVML on demand below the low mark; while groups are host-backed every 2 s for the way back, else every 10 s)
    const double tl0 = vwatch_.t_last;
    const long long og = vwatch_.growth_lazy(fr < low, vhost_bytes_ > 0 ? 2.0 : 10.0, vnow, dev_, fr, own,
                                             (long long)gbudget_ + (128LL << 20) + peer_slack, "[flash]");
    static const bool vlog = env_int("FLASH_VRAM_LOG", 0) != 0;  // (diagnostic: one line per sample)
    if (vlog && vwatch_.t_last != tl0)
        fprintf(stderr, "[flash] GPU%d VRAM check: free %.0f MB, own %.0f MB (other workers on this card %.0f MB), others' growth "
                "%.0f MB (judged by mode %d), host-backed %.0f MB\n", dev_, fr / 1048576.0, own / 1048576.0,
                card_peer_bytes(nullptr) / 1048576.0, og / 1048576.0, vwatch_.mode, vhost_bytes_ / 1048576.0);
    // ([q4-i59 M3a] the fx pieces given back count like host-backed chunks: what this card gave the others)
    const long long host = (long long)vhost_bytes_ + (long long)fx_off_bytes_;
    if (fr < low && og > (128LL << 20)) {  // short of memory, and others caused it: what they took, at most (review N-M3)
        const long long want = std::min<long long>((long long)(target - fr), og + (64LL << 20) - host);
        // [q4-i59 M3a] the dedicated expert-cache slots (colder groups, no copy) first, then the resident chunks
        if (want > 0) {
            const size_t m = ec_fx_shed((size_t)want);
            if ((long long)m < want) vram_reclaim((size_t)(want - (long long)m), nullptr);
        }
        return;
    }
    // back: what is host-backed beyond what the others still hold (all of it once they are down to 64 MB), as far as
    // the low mark + 64 MB stay free (review N-M4: the way back completes)
    // (16 MB above the low mark: a card whose steady free sits near it, the desktop card, still takes its last chunk
    // back; a shrink needs the others to grow too, so this does not swing back)
    // [i71-vision-lend] after a lend (the server's vision encoder) down to the free level the card had before it, when that
    // was below the low mark (a card the start filled up): the groups it borrowed all come back once it is done
    long long fl = (long long)low + (16LL << 20);
    if (vlend_free_ >= 0) {
        // (untracked growth since the lend began; another process's growth past 64 MB is kept host-backed by keep_host below)
        const long long grew = vlend_sum_ - ((long long)fr + own);
        fl = std::max(0LL, std::min(fl, vlend_free_ - std::max(0LL, grew)));
    }
    if (host > 0 && (long long)fr > fl) {
        const long long keep_host = og > (64LL << 20) ? og : 0;
        const long long back = std::min<long long>({host - keep_host, (long long)fr - fl, 256LL << 20});
        if (back > 0) vram_regrow((size_t)back);
    }
}

// [q4-two-small-r2fix] (review M2) one computation for the load (Worker::load_margin) and the small-mode fit before it
// (load_margin_total_mb): at = the TP rank, or the card for the pipeline modes
Worker::LoadMargin Worker::load_margin_at(int at) {
    LoadMargin m;
    // free VRAM left after the resident groups: "256" for every card or a list per rank,
    // e.g. "256,2048,256" (room for the desktop on GPU1); a short list repeats its last value
    double margin_mb = 256;
    if (const char* e = env_str("FLASH_EC_MARGIN_MB")) {
        std::stringstream ss(e);
        int i = 0;
        // TP: one value per rank, as in 1.3.3 (= per card in --devices order); the pipeline modes index by the card
        // (CUDA ordinal): every stage is rank 0 there, and the desktop card's margin must follow the card (review comm F7)
        for (std::string x; std::getline(ss, x, ',') && i <= at; i++) margin_mb = atof(x.c_str());
    }
    m.user_mb = margin_mb;  // FLASH_EC_MARGIN_MB of this card
    // host memory registered after load (archive slabs + pinned prefixes, in the background): its GPU page tables
    // take 2 MB per GB on every card, outside the old margin (issue #3: 56 GB -> 112 MB of the 256 MB margin)
    static const double reg_rate = env_double("FLASH_PIN_VRAM_MB_PER_GB", 2.0);
    // (re-clamped here, after this card's host experts are pinned: the plan of qe_create was sized before them, so a
    // low-RAM host was charged for archive room it can never pin; fix_133_134 review #7)
    const double plan = std::min(g_host_reg_plan, std::max(0.0, (double)qe_hostmem::available(true) - (double)qe_hostmem::margin()));
    m.hostreg_mb = std::max(0.0, reg_rate) * plan / 1e9;
    margin_mb += m.hostreg_mb;
    // the emergency graph reserve (oom_reserve_take, after the budget) comes out of the host-registration share when
    // there is one; without it (archive off, little host RAM) it is added here, so the runtime allocations keep the
    // full margin of 1.3.2 (review 2026-11-01 #4)
    if (m.hostreg_mb <= 0) margin_mb += (double)oom_reserve_mb();
    // the cached CUDA graphs' working set (graph_oom.h): its own room, kept by the graph budget (graph_fit). Up to
    // 1.3.4 the graphs lived in FLASH_EC_MARGIN_MB; part of it (graph_oom::kGraphInMarginMb, at most half the margin)
    // is charged to the graph room, the rest is added (review F6: the full 256 MB on top cost 2 cards 1.6 % decode)
    // (kept once per card: the last worker loaded on a card leaves the margin free, so several workers on one card
    // share it, review F1)
    m.graph_mb = std::max(0LL, env_ll("FLASH_GRAPH_MB", graph_oom::kGraphMbDefault));
    m.graph_add_mb = std::max(0.0, (double)m.graph_mb - std::min((double)graph_oom::kGraphInMarginMb, m.user_mb / 2));
    margin_mb += m.graph_add_mb;
    m.total_mb = margin_mb;
    return m;
}
Worker::LoadMargin Worker::load_margin() const { return load_margin_at(p_.pp() ? dev_ : p_.rank); }
double load_margin_total_mb(int at) { return Worker::load_margin_at(at).total_mb; }

// ---------------------------------------------------------------- [q4pp-lend] the stage band in the TP rank's KV arrays
static std::mutex g_lend_mu;
static std::map<int, size_t> g_lend_want;
Worker::D3Gate Worker::s_d3_gate_ = nullptr;
void* Worker::s_d3_ctx_ = nullptr;
void Worker::set_pp_lend(int dev, size_t bytes) { std::lock_guard<std::mutex> lk(g_lend_mu); g_lend_want[dev] = bytes; }
static bool pp_lend_res() { static const bool on = env_int("FLASH_PP_LEND_RES", 0) != 0; return on; }
static size_t pp_lend_want(int dev) {
    if (!env_int("FLASH_PP_LEND", 1)) return 0;
    std::lock_guard<std::mutex> lk(g_lend_mu);
    auto it = g_lend_want.find(dev);
    return it == g_lend_want.end() ? 0 : it->second;
}
// what a stage maps from the band: its QSA layers' K / V for ctx positions, the batch buffers (4096 + one chunk rows),
// the P2P receive buffers, the other ranks' expert groups of its layers (each mapping rounded to 2 MB)
size_t Worker::stage_arena_bytes(int l0, int l1, bool last, bool mtp, int ctx, int ng, int brows) {
    const size_t g = (size_t)2 << 20;
    auto rg = [&](size_t b) { return (b + g - 1) / g * g; };
    int nq = 0;
    for (int li = l0; li < l1; li++) nq += li % 4 == 3;
    if (last && mtp) nq++;
    size_t b = (size_t)nq * 2 * rg((size_t)ctx * NKV * kv_hb());
    const int rows = brows + PFM + PFM;  // (rows_of(brows): the batch rows + one chunk)
    for (size_t rb : bt_row_bytes()) b += rg((size_t)rows * rb);
    if (l0 > 0) b += 2 * rg((size_t)rows * RW * 4);
    const long long per_layer = ((NE + 1) * NGRP * (ng - 1) + ng - 1) / ng + 2;
    if (pp_lend_res()) b += rg((size_t)(l1 - l0) * per_layer * GRP_BYTES) + ((size_t)l1 - l0) * GRP_BYTES * 4;
    else b += rg((size_t)2 * per_layer * GRP_BYTES);  // the staging ring
    return b + (b / 50);  // + 2 %
}
char* Worker::vmm_map3(size_t head_bytes, size_t lend_chunks, size_t al_chunks) {
    const size_t g = al_gran_, total = head_bytes + (lend_chunks + al_chunks) * g;
    CUdevice cd;
    if (cuDeviceGet(&cd, dev_) != CUDA_SUCCESS) return nullptr;
    CUmemAllocationProp pr = {};
    pr.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    pr.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    pr.location.id = cd;
    CUdeviceptr va = 0;
    if (cuMemAddressReserve(&va, total, g, 0, 0) != CUDA_SUCCESS) return nullptr;
    if (head_bytes) {
        CUmemGenericAllocationHandle h;
        if (cuMemCreate(&h, head_bytes, &pr, 0) != CUDA_SUCCESS) return nullptr;
        if (cuMemMap(va, head_bytes, 0, h, 0) != CUDA_SUCCESS) return nullptr;
        cuMemRelease(h);
    }
    for (size_t i = 0; i < lend_chunks + al_chunks; i++) {
        CUmemGenericAllocationHandle h;
        if (cuMemCreate(&h, g, &pr, 0) != CUDA_SUCCESS) return nullptr;
        (i < lend_chunks ? lend_pool_ : al_pool_).push_back((unsigned long long)h);  // kept: mapped again by the stage / batches
        if (cuMemMap(va + head_bytes + i * g, g, 0, h, 0) != CUDA_SUCCESS) return nullptr;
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
    wbytes_ += total;
    allocs_.push_back({p, total});
    {  // [q4-i59] its mappings (head, then the band / tail chunks; their handles stay in lend_pool_ / al_pool_)
        std::vector<size_t> segs;
        if (head_bytes) segs.push_back(head_bytes);
        segs.insert(segs.end(), lend_chunks + al_chunks, g);
        vmm_ranges_.push_back({(uintptr_t)va, segs});
    }
    return (char*)p;
}
void Worker::set_arena(const Worker* tp) {
    if (!tp || tp->device() != dev_ || tp->lend_pool_.empty()) return;
    arena_ = tp->lend_pool_;
    arena_g_ = tp->al_gran_;
    arena_next_ = 0;
    // [q4cp-tp] a context-parallel worker (full layers, views): the band's chunks highest first, interleaved over the TP
    // rank's K / V arrays, so its fixed buffers sit at the top and the per-prompt K / V scratch right below them
    // (FLASH_CP_DYN=0: the K / V for the whole context in the band, as a pipeline stage)
    static const bool dyn = env_int("FLASH_CP_DYN", 1) != 0;
    if (dyn && views() && p_.first() && p_.last() && p_.ngpu == 1) {
        const size_t nper = tp->lend_arr_ / tp->al_gran_, narr = nper ? tp->lend_pool_.size() / nper : 0;
        if (nper && narr * nper == tp->lend_pool_.size()) {
            arena_.clear();
            for (size_t k = nper; k-- > 0;)
                for (size_t a = 0; a < narr; a++) arena_.push_back(tp->lend_pool_[a * nper + k]);
            cpdyn_ = true;
            cp_nper_ = nper;
            cp_narr_ = narr;
            cp_tpoff_ = tp->lend_off_;
        }
    }
}
// the next chunks of the band as one VA range (this card + every card with peer access to it: P2P receive rows, the
// hand-over's peer copies); clear: zeroed at every take (accumulators). Out of band chunks: own memory (logged)
char* Worker::arena_map(size_t bytes, bool clear) {
    const size_t g = arena_g_, n = (bytes + g - 1) / g;
    if (arena_next_ + n > arena_.size()) {
        fprintf(stderr, "[flash] GPU%d stage: the TP rank's band is short by %.0f MB: own memory for this buffer\n", dev_,
                (double)(arena_next_ + n - arena_.size()) * g / 1048576.0);
        return (char*)dalloc(bytes);
    }
    CUdeviceptr va = 0;
    CHECK(cuMemAddressReserve(&va, n * g, g, 0, 0) == CUDA_SUCCESS, "flash: stage band: address reserve failed");
    for (size_t i = 0; i < n; i++)
        CHECK(cuMemMap(va + i * g, g, 0, (CUmemGenericAllocationHandle)arena_[arena_next_ + i], 0) == CUDA_SUCCESS, "flash: stage band: map failed");
    arena_next_ += n;
    int nd = 0;
    CUDA_CHECK(cudaGetDeviceCount(&nd));
    std::vector<CUmemAccessDesc> ad;
    for (int d = 0; d < nd; d++) {
        int can = d == dev_;
        if (d != dev_ && cudaDeviceCanAccessPeer(&can, d, dev_) != cudaSuccess) { (void)cudaGetLastError(); can = 0; }
        if (!can) continue;
        CUmemAccessDesc a = {};
        a.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        a.location.id = d;
        a.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        ad.push_back(a);
    }
    CHECK(cuMemSetAccess(va, n * g, ad.data(), ad.size()) == CUDA_SUCCESS, "flash: stage band: access failed");
    char* p = (char*)(uintptr_t)va;
    if (clear) arena_clear_.push_back({p, bytes});
    allocs_.push_back({p, n * g});
    vmm_ranges_.push_back({(uintptr_t)va, std::vector<size_t>(n, g)});  // [q4-i59] (the TP rank's chunks: unmapped only)
    return p;
}
static long long lend_rows_of(long long pos, int period, int own) { return (pos + period - 1) / period * own + 256; }
void Worker::lend_note(long long ctx_abs) {
    const long long c = std::max<long long>(ctx_abs, kv_top_);
    if ((size_t)lend_rows_of(c, p_.period, p_.own) * NKV * kv_hb() > (lend_fix_ ? lend_fix_ : lend_off_)) lend_dirty_ = true;
}
bool Worker::lend_fits(long long ctx_abs) const {
    if (!lend_arr_) return false;
    const long long c = std::max<long long>(ctx_abs, kv_top_);
    return (size_t)lend_rows_of(c, p_.period, p_.own) * NKV * kv_hb() <= lend_line_off();
}
bool Worker::stage_take(Worker* tp, long long tp_ctx_abs) {
    if (arena_.empty()) return true;  // (own memory: always)
    if (!tp->lend_fits(tp_ctx_abs)) return false;
    CUDA_CHECK(cudaSetDevice(dev_));
    if (tp->lend_dirty_ || !arena_valid_) {
        const auto t0 = std::chrono::steady_clock::now();
        size_t cp = 0;
        for (int li = 0; li < (int)L_.size() && li < (int)vsrc_.size() && !vres_own_; li++) {
            const Layer& L = L_[li];
            for (int j = 0; j < (int)L.cdev.size(); j++) {
                if (L.cdev[j] != 2) continue;
                int e = j + 1;
                while (e < (int)L.cdev.size() && L.cdev[e] == 2 && L.csrc_h[e] == L.csrc_h[e - 1] + GRP_BYTES &&
                       vsrc_[li][e] == vsrc_[li][e - 1] + GRP_BYTES) e++;
                CUDA_CHECK(cudaMemcpyAsync((void*)L.csrc_h[j], vsrc_[li][j], (size_t)(e - j) * GRP_BYTES, cudaMemcpyDefault, st_));
                cp += (size_t)(e - j) * GRP_BYTES;
                j = e - 1;
            }
        }
        for (auto& [p, b] : arena_clear_) CUDA_CHECK(cudaMemsetAsync(p, 0, b, st_));
        CUDA_CHECK(cudaStreamSynchronize(st_));
        static const bool lg = env_int("FLASH_PP_LEND_LOG", 1) != 0;
        if (lg) fprintf(stderr, "[flash] GPU%d stage takes the band: %.2f GB of resident groups copied again, scratch zeroed (%.0f ms)\n", dev_,
                        cp / 1e9, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        arena_valid_ = true;
        tp->lend_dirty_ = false;
    }
    return true;
}

bool Worker::cp_take(Worker* tp, int n, long long tp_ctx_abs) {
    if (!cpdyn_) return stage_take(tp, tp_ctx_abs);
    CUDA_CHECK(cudaSetDevice(dev_));
    const size_t g = arena_g_, rb = (size_t)NKV * kv_hb();
    cp_band_init(tp);
    const size_t cpa = ((size_t)n * rb + g - 1) / g, D = cpa * cp_kvva_.size();
    CHECK(cpa * g <= cp_kvres_, "flash: context-parallel prompt of %d positions > the worker's context", n);
    if (cp_dyn0_ + D > arena_.size()) return false;  // (the band cannot hold this prompt's K / V: TP)
    const size_t klow = cp_nper_ - 1 - (cp_dyn0_ + D - 1) / cp_narr_;
    const size_t low = cp_tpoff_ + klow * g;
    const size_t prev = tp->lend_low_;
    tp->lend_low_ = low;
    if (!stage_take(tp, tp_ctx_abs)) { tp->lend_low_ = prev; return false; }
    // the scratch mapping (VA fixed: captured graphs stay valid); every card with peer access may write it (the peer's pushes)
    int nd = 0;
    CUDA_CHECK(cudaGetDeviceCount(&nd));
    std::vector<CUmemAccessDesc> ad;
    for (int d = 0; d < nd; d++) {
        int can = d == dev_;
        if (d != dev_ && cudaDeviceCanAccessPeer(&can, d, dev_) != cudaSuccess) { (void)cudaGetLastError(); can = 0; }
        if (!can) continue;
        CUmemAccessDesc a = {};
        a.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        a.location.id = d;
        a.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        ad.push_back(a);
    }
    CUDA_CHECK(cudaDeviceSynchronize());  // (nothing of this worker reads the old mapping any more)
    for (size_t j = 0; j < cp_kvva_.size(); j++) {
        const CUdeviceptr va = (CUdeviceptr)cp_kvva_[j];
        if (cp_kvmap_[j]) CHECK(cuMemUnmap(va, cp_kvmap_[j]) == CUDA_SUCCESS, "flash: context-parallel K / V: unmap failed");
        for (size_t i = 0; i < cpa; i++)
            CHECK(cuMemMap(va + i * g, g, 0, (CUmemGenericAllocationHandle)arena_[cp_dyn0_ + j * cpa + i], 0) == CUDA_SUCCESS,
                  "flash: context-parallel K / V: map failed");
        CHECK(cuMemSetAccess(va, cpa * g, ad.data(), ad.size()) == CUDA_SUCCESS, "flash: context-parallel K / V: access failed");
        cp_kvmap_[j] = cpa * g;
    }
    static const bool lg = env_int("FLASH_CP_DYN_LOG", 0) != 0;
    if (lg) fprintf(stderr, "[flash] GPU%d context-parallel scratch for %d positions: %.0f MB of the band, TP rows below %.0f %% of the arrays\n",
                    dev_, n, D * g / 1048576.0, 100.0 * low / (double)(tp->lend_off_ + tp->lend_arr_));
    return true;
}
void Worker::cp_band_init(Worker* tp) {
    if (!cpdyn_ || cp_dyn0_) return;
    cp_dyn0_ = arena_next_;  // (the fixed buffers are mapped by now: the scratch starts below them)
    tp->lend_fix_ = cp_tpoff_ + (cp_nper_ - (cp_dyn0_ + cp_narr_ - 1) / cp_narr_) * arena_g_;
    tp->lend_low_ = tp->lend_fix_;
    fprintf(stderr, "[flash] GPU%d context-parallel band: fixed buffers %.0f MB at the top, the K / V scratch per prompt below; idle TP pool "
            "up to %.0f %% of the K / V arrays\n", dev_, cp_dyn0_ * arena_g_ / 1048576.0,
            100.0 * tp->lend_fix_ / (double)(tp->lend_off_ + tp->lend_arr_ + tp->al_arr_));
}
void Worker::cp_release(Worker* tp) {
    if (!cpdyn_ || !tp) return;
    tp->lend_low_ = tp->lend_fix_;  // (the scratch chunks stay mapped here; the TP pool may write them until the next take)
}

// [q4pp-res] resident view groups. Free memory (minus keep_b) holds the groups [x, ncold) of every stage layer plus a
// staging ring of 2 x x groups for the rest; x is the smallest that fits (0: every group resident, no ring). Copies go
// peer-to-peer (or from the TP ranks' host copies) once, here. Sources never move (view_groups), so the copies stay valid.
int Worker::view_resident(long long keep_b, bool own) {
    int nl = 0, mx = 0;
    long long tot = 0;
    for (const Layer& L : L_)
        if (L.here && L.ncold > 0) { nl++; mx = std::max(mx, L.ncold); tot += L.ncold; }
    if (!nl) return 0;
    const long long gb = (long long)GRP_BYTES;
    // (a stage on the TP rank's band: what is left of it, one mapping; else free VRAM)
    const bool band = !arena_.empty() && !own;
    vres_own_ = own;
    const long long room = band ? (long long)((arena_.size() - arena_next_) * arena_g_ - arena_g_) / gb
                                           : std::max(0LL, (long long)free_bytes() - keep_b - (64LL << 20)) / gb;  // groups
    // groups needed for x: sum over layers of max(0, ncold - x) + 2 x (ring)
    auto need = [&](int x) {
        long long n = 2LL * x;
        for (const Layer& L : L_) if (L.here) n += std::max(0, L.ncold - x);
        return n;
    };
    int x = 0;
    while (x < mx && need(x) > room) x++;
    if (x >= mx) {
        fprintf(stderr, "[flash] GPU%d stage view groups: no room for resident copies (%.2f GB free, %.2f GB kept)\n", dev_,
                free_bytes() / 1e9, keep_b / 1e9);
        return mx;
    }
    long long n = need(x) - 2LL * x;
    if (band) {
        if (x > 0) {  // a ring of 2 x x groups comes out of free VRAM, not the band: the band holds the rest (as many as fit)
            x = 0;
            while (x < mx && need(x) - 2LL * x > room) x++;
            n = need(x) - 2LL * x;
        }
        vres_ = arena_map((size_t)n * GRP_BYTES, false);
    } else
        for (;;) {
            if ((vres_ = (char*)dalloc_try((size_t)n * GRP_BYTES))) break;
            if (++x >= mx) return mx;
            n = need(x) - 2LL * x;
        }
    vsrc_.clear();
    for (Layer& L : L_) vsrc_.push_back(L.here ? L.csrc_h : std::vector<const char*>());
    vres_n_ = n;
    vres_x_ = x;
    const auto t0 = std::chrono::steady_clock::now();
    long long at = 0;
    for (Layer& L : L_) {
        if (!L.here) continue;
        for (int j = x; j < L.ncold; j++) {
            char* d = vres_ + (size_t)at++ * GRP_BYTES;
            // contiguous source runs in one copy
            int e = j + 1;
            while (e < L.ncold && L.csrc_h[e] == L.csrc_h[e - 1] + GRP_BYTES) e++;
            CUDA_CHECK(cudaMemcpyAsync(d, L.csrc_h[j], (size_t)(e - j) * GRP_BYTES, cudaMemcpyDefault, st_));
            for (int q = j; q < e; q++) {
                L.csrc[q] = L.csrc_h[q] = d + (size_t)(q - j) * GRP_BYTES;
                L.cdev[q] = 2;
            }
            at += e - j - 1;
            j = e - 1;
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(st_));
    arena_valid_ = true;  // (on the band: valid until the TP rank writes there, lend_note / stage_take)
    fprintf(stderr, "[flash] GPU%d stage view groups: %.2f GB resident copies (%lld groups, %.0f ms), %d per layer staged\n", dev_,
            n * (double)GRP_BYTES / 1e9, n,
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), x);
    return x;
}

void Worker::pfs_alloc_fit(int cap, int cap0, long long keep_b) {
    const int want = cap, want0 = cap0;
    cap0 = std::min(cap0, cap);
    const long long gb = (long long)GRP_BYTES;
    auto room = [&] { return std::max(0LL, (long long)free_bytes() - keep_b - (2LL << 20)) / (2 * gb); };  // groups per half
    pfs_ring_ = pfs_ext_ = nullptr;
    // the ring proper: what fits (keep_b 0: the budget reserved it, so the first try fits), then a few smaller tries
    if (keep_b > 0 && arena_.empty()) cap0 = (int)std::min<long long>(cap0, room());
    if (!arena_.empty() && cap0 > 0) pfs_ring_ = arena_map((size_t)2 * cap0 * GRP_BYTES, false);  // [q4pp-lend] in the band
    while (cap0 > 0 && !pfs_ring_ && !(pfs_ring_ = (char*)dalloc_try((size_t)2 * cap0 * GRP_BYTES))) cap0 = std::min<long long>(cap0 * 7 / 8, room());
    if (cap0 < want0) cap = cap0;  // (the extension continues the ring's positions: no extension past a shorter ring)
    if (cap > cap0) {  // the extension: a bt region (expert-cache slots outside big batches)
        int nx = cap - cap0;
        if (keep_b > 0) nx = (int)std::min<long long>(nx, room());
        while (nx > 0 && !(pfs_ext_ = (char*)dalloc_try((size_t)2 * nx * GRP_BYTES))) nx = std::min<long long>(nx * 7 / 8, room());
        cap = cap0 + nx;
        if (pfs_ext_) {
            const size_t xb = (size_t)2 * nx * GRP_BYTES;
            bt_regs_.push_back({pfs_ext_, xb});
            lend_own_.push_back({(uintptr_t)pfs_ext_, 0});
        }
    }
    pfs_cap_ = pfs_ring_ ? cap : 0;
    pfs_cap0_ = pfs_ring_ ? cap0 : 0;
    pfs_resv_ = 2LL * pfs_cap_ * gb;
    if (pfs_cap_ < want)
        fprintf(stderr, "[flash] GPU%d prefill staging ring reduced to 2 x %d groups (%d of them in the extension; wanted 2 x %d, "
                "%d in the extension): %.0f MB free, %.0f MB kept for the card's margin; the other cold groups are read "
                "zero-copy\n", dev_, pfs_cap_, pfs_cap_ - pfs_cap0_, want, want - want0, free_bytes() / 1048576.0, keep_b / 1048576.0);
}

// Trunk expert groups after all other allocations (weights, the full max_ctx KV pool + MTP, buffers): free device
// memory minus a margin (FLASH_EC_MARGIN_MB, default 256: graphs, lazy library allocations) decides how many of this
// card's routed groups stay on the device; the coldest (static cold list first, then by router-trace prior, then by
// index) are host-backed (pinned, full copy) and cached dynamically in the KV tail. The shared expert stays on device.
void Worker::load_deferred_groups() {
    small_abort_point();  // ([q4-two-small-r2fix] review L1)
    {  // the layers this worker reads from the files (shared expert views read none): their pages go once every rank is done
        for (auto& d : ec_defer_l_)
            if (!views()) g_load_drop.expect(d.st, d.pre);
        g_load_drop.ready();
    }
    // lazily grown GEMM workspaces (gemm.cu tl_alloc): reserved here per device, before the budget, for the largest
    // prefill chunk; a later growth that runs out of memory drops this card's cached graphs and retries (not while
    // capturing). Both are per device: this runs on the loader thread, the card is served from another one
    // every worker of the card in one list (mode A: a TP rank and a pipeline stage share a card): a growth that runs out
    // of memory drops the cached graphs of all of them that are not capturing (the memory may be any worker's)
    {
        std::lock_guard<std::mutex> lk(gemm_hook_mu());
        std::map<int, std::vector<Worker*>>& card = gemm_hook_card();
        card[dev_].push_back(this);
        // (flash_run drives a card's workers one phase at a time: mode A's stage workers prefill, then the TP ranks
        // decode, so a hook never drops graphs another thread is launching; the server refuses PP modes)
        gemm_set_oom_hook([](void* c) -> int {
            std::lock_guard<std::mutex> lk(gemm_hook_mu());
            int n = 0;
            bool any = false;
            for (Worker* k : *static_cast<std::vector<Worker*>*>(c)) {
                if (k->cp_on() != tl_cp_thread) continue;  // [q4int2-review M8] (D3: the other side's thread launches them)
                if (!k->st_) continue;  // [q4-i59 L2] a released D3 C worker (release_failed_load): nothing of it is left
                cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(k->st_, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) continue;
                n += k->drop_all_graphs(nullptr);
                any = true;
            }
            if (n > 0) return n;  // (the cheap, recoverable step first: graphs come back on demand)
            // then resident expert groups to host memory: only the worker whose serving thread hit the OOM moves its own
            // chunks (a foreign thread would race its moves and launches), never inside its capture
            // (the serving thread changed and has not ticked yet, review N-L5: the worker of this thread's device
            // adopts it; the old thread no longer drives it, vram_move keeps its g_vstate precheck)
            bool owner = false;
            for (Worker* k : *static_cast<std::vector<Worker*>*>(c)) owner |= k->vram_owner_here();
            if (!owner && tl_serving) {  // (only a thread that drives the workers, never a foreign one, R5-L7)
                int d = -1;
                if (cudaGetDevice(&d) != cudaSuccess) { (void)cudaGetLastError(); d = -1; }
                for (Worker* k : *static_cast<std::vector<Worker*>*>(c))
                    if (k->dev_ == d && k->vadapt_) {
                        k->vtid_.store(std::this_thread::get_id());
                        fprintf(stderr, "[flash] GPU%d: out of memory on a new serving thread, it takes over the expert-group moves\n", d);
                    }
            }
            for (Worker* k : *static_cast<std::vector<Worker*>*>(c)) {
                if (!k->st_ || !k->vram_owner_here()) continue;
                cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(k->st_, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) { (void)cudaGetLastError(); continue; }
                if (k->vram_reclaim((size_t)256 << 20, "GEMM workspace out of memory")) return 1;
            }
            return any ? 0 : -1;
        }, &card[dev_]);
    }
    // per-thread stack (local memory) for the largest kernel frame, reserved here before the budget. The context
    // starts with a 1024 B limit and grows it at the first launch of a kernel with a bigger frame
    // (was sample_rows_slots_kernel, 1056 B, until perf G cut it to 800 B; kept as a safety net for any later frame
    // above 1024 B: the first batched step with sampling, decode or prefill_multi). That growth is
    // a device allocation inside the launch: on a card the cached graphs have filled to a few MB it fails as
    // cudaErrorMemoryAllocation and the step aborts (final build check 1.3.1: first shared prefill batch after the 90K
    // bench). FLASH_STACK_RESERVE=0: off (lazy growth as before; for the repro)
    if (env_int("FLASH_STACK_RESERVE", 1)) {
        size_t cur = 0;
        CUDA_CHECK(cudaDeviceGetLimit(&cur, cudaLimitStackSize));
        const size_t need = sample_stack_need();
        if (need > cur) {
            const double f0 = free_bytes();
            CUDA_CHECK(cudaDeviceSetLimit(cudaLimitStackSize, need));
            if (p_.rank == 0)
                fprintf(stderr, "[flash] kernel stack reserved at load: %zu B per thread (default %zu), %.1f MB per card\n",
                        need, cur, (f0 - free_bytes()) / 1048576.0);
        }
    }
    {
        const double f0 = free_bytes();
        gemm_reserve_ws(PFM, std::max(H, NQ * HD / std::max(1, p_.ngpu)), (size_t)8 << 20);
        dn_chunk_reserve(p_.v1 - p_.v0, PFM);  // the chunked delta rule's scratch (gdn prefill, chunks of <= PFM rows)
        if (p_.rank == 0) fprintf(stderr, "[flash] GEMM + DeltaNet workspaces reserved at load: %.1f MB per card\n", (f0 - free_bytes()) / 1048576.0);
    }
    if (views()) {  // shared expert views: no budget (no own groups); the ring holds a layer's cold groups (capped)
        int mx = 0;
        for (const Layer& L : L_) if (L.here) mx = std::max(mx, L.ncold);
        const int pfs_mb = env_int("FLASH_PF_STAGE_MB", 512), pfs_xmb = env_int("FLASH_PF_STAGE_XMB", 2048);
        // [q4pp-res] the peer's groups resident here as far as the card allows; the ring stages only the rest
        // (a stage on the TP rank's band: the groups stay staged per batch, the ring in the band; FLASH_PP_LEND_RES=1: resident
        // copies in the band too, a larger band)
        // [q4cp-tp] FLASH_CP_VRES_OWN=1 (default): a band worker without FLASH_PP_LEND_RES keeps as many peer copies
        // resident as its own free memory holds (the band then carries only K / V, batch rows and the ring)
        static const bool vown_env = env_int("FLASH_CP_VRES_OWN", 1) != 0;  // (pf2c review L1: only the env part static)
        const bool vown = vown_env && p_.first() && p_.last();
        if (env_int("FLASH_PP_VIEW_RES", 1) && mx > 0 && (arena_.empty() || pp_lend_res()))
            mx = view_resident((long long)(load_margin().total_mb * 1048576.0));
        else if (env_int("FLASH_PP_VIEW_RES", 1) && mx > 0 && vown)
            mx = view_resident((long long)(load_margin().total_mb * 1048576.0), true);
        if (pfs_mb > 0 && mx > 0) {
            const long long cap_b = std::max<long long>((long long)pfs_mb, (long long)pfs_xmb) * 1048576 / GRP_BYTES;
            const long long ring = std::min<long long>(2LL * mx, cap_b);
            const long long ring0 = std::min<long long>(ring, (long long)pfs_mb * 1048576 / GRP_BYTES);
            // no expert budget here, so nothing reserved the ring: it takes what is free above the card's margin
            // (a stage next to a TP rank on its card: the rank's margin stays free), smaller when it does not fit
            pfs_alloc_fit((int)(ring / 2), (int)(ring0 / 2), (long long)(load_margin().total_mb * 1048576.0));
        }
        long long npeer = 0, nhost = 0;
        for (const Layer& L : L_)
            for (char d : L.cdev) (d ? npeer : nhost)++;
        long long nres = 0;
        for (const Layer& L : L_)
            for (char d : L.cdev) nres += d == 2;
        npeer -= nres;
        fprintf(stderr, "[flash] GPU%d stage expert views (TP rank %d): %d layers, staged cold groups per layer <= %d (%.2f GB from host, "
                "%.2f GB from peer VRAM, %.2f GB resident copies), staging ring 2 x %d groups\n", dev_, vown_, p_.l1 - p_.l0, mx,
                nhost * (double)GRP_BYTES / 1e9, npeer * (double)GRP_BYTES / 1e9, nres * (double)GRP_BYTES / 1e9, pfs_cap_);
        ec_defer_l_.clear();
        return;
    }
    if (ec_defer_l_.empty()) {
        (void)dt_pf_settle(0);  // ([disk-tier-r5bfix] review L3: no budget here, no disk tier: the usual batch, nothing backed)
        return;
    }
    std::vector<char> incold((size_t)LAYERS * NE, 0);
    for (int li = 0; li < LAYERS && li < (int)cold_.size(); li++)
        for (int e : cold_[li]) incold[(size_t)li * NE + e] = 1;
    struct G { double hot; int li, k; };
    std::vector<G> gs;
    long long shbytes = 0;  // the local shared-expert groups' device bytes (slots, or [q35-nf4 M1] INT8 records)
    for (auto& d : ec_defer_l_) {
#ifdef QE_Q35
        bool sh8 = false;
        (void)nf4_layer_format(*d.st, d.pre, sh8);
        const long long shb = sh8 ? (long long)SH8_BYTES : (long long)GRP_BYTES;
#else
        const long long shb = GRP_BYTES;
#endif
        for (int k = 0; k < (NE + 1) * NGRP; k++) {
            if (p_.gcard[k] != p_.rank) continue;
            const int e = k / NGRP;
            if (e == NE) { shbytes += shb; continue; }
            const double pr = (int)ec_prior_.size() == LAYERS * NE ? ec_prior_[(size_t)d.li * NE + e] : 0.0;
            gs.push_back({(incold[(size_t)d.li * NE + e] ? -1.0 : 0.0) + pr, d.li, k});
        }
    }
    std::stable_sort(gs.begin(), gs.end(), [](const G& a, const G& b) { return a.hot < b.hot; });
    const LoadMargin lm = load_margin();
    long long fr = (long long)free_bytes();  // ([disk-tier-r5bfix] again after the disk tier's big batch is backed: below)
    if (lm.hostreg_mb > 0 && p_.rank == 0)
        fprintf(stderr, "[flash] expert budget: %.0f MB per card kept for the GPU mappings of %.1f GB of host memory registered "
                "after load (archive + pinned prefixes)\n", lm.hostreg_mb, lm.hostreg_mb / std::max(1e-9, env_double("FLASH_PIN_VRAM_MB_PER_GB", 2.0)));
    gbudget_ = ((size_t)lm.graph_mb << 20) / (size_t)card_workers_;
    if (lm.graph_mb > 0 && p_.rank == 0)
        fprintf(stderr, "[flash] expert budget: %lld MB per card for the cached CUDA graphs (FLASH_GRAPH_MB), %.0f MB of it on "
                "top of FLASH_EC_MARGIN_MB\n", lm.graph_mb, lm.graph_add_mb);
    const double margin_mb = lm.total_mb;
    // + per layer: gmap, allocation rounding (2 MiB), the cache table (8 B per group)
    const long long other = shbytes + (long long)ec_defer_l_.size() * (2 << 20) + (long long)gs.size() * 8;
    // ((review N1) one formula for the budget and the check below: the bytes above the margin + tables, then this worker's share)
    const long long want = (long long)(margin_mb * 1048576.0) + other;
    long long avail = fr - want;
    long long nres = (long long)((double)avail * card_share_) / (long long)GRP_BYTES;
    // [q4-two-small-r2] small mode with the in-process retry armed (one card, or two cards in TP2): when the memory left here is
    // below the margin + the per-layer tables (other processes took VRAM during the load), even zero resident groups would eat
    // the margin, and the rest of the load (the shared-expert records, the staging, the graphs while serving) ran the card to
    // 0 MB: an out of memory a few allocations later (2 x 8 GB, 1.7 GiB taken: 8 retries each at 1-2 MB free, exit 3), or a
    // start whose graphs could not instantiate. Stop here instead, before any group, with the bytes short: the retry lowers
    // the context by that much at once (small_step) instead of 1/8 per try
    // At the lowest context (8,192 tokens) there is no lower step: the load goes on below its margin (never refuse what loads; the
    // staging ring below then keeps the margin free instead of taking it, and the VRAM-pressure paths handle the rest)
    // ([q4-two-small-r2fix] review L2: at the lowest context fewer slots are the lower step, when there are several, not fixed by
    // FLASH_MAX_SEQS and not lazy; flash_pp::small_budget_check)
    const bool squeezed = g_small_card() && avail < 0;  // ([q4-two-small-r2fix] review M3: the staging ring's rule below)
    if (squeezed && g_load_oom_throw) {
        const long long sh = -avail;
        const int ns = num_slots() ? num_slots() : std::clamp(max_seqs_env(), 1, kMaxSlots);
        const flash_pp::SmallBudget act = flash_pp::small_budget_check((double)avail, max_ctx_, ns, env_set("FLASH_MAX_SEQS"),
                                                                       slot_lazy_flag().load());
        if (act == flash_pp::SmallBudget::Short) {
            fprintf(stderr, "[flash] GPU%d: %.0f MB free for the expert groups, below the %.0f MB margin + %.0f MB of per-layer tables "
                    "the load keeps free (other processes took VRAM during the load?): %.0f MB short, %s\n", dev_,
                    fr / 1048576.0, margin_mb, other / 1048576.0, sh / 1048576.0,
                    max_ctx_ > 8192 ? "the context goes lower" : "fewer sequence slots at the lowest context");
            for (long long cur = g_small_short().load(); sh > cur && !g_small_short().compare_exchange_weak(cur, sh);) {}
            fflush(stderr);
            throw QeDevOom();
        }
        fprintf(stderr, "[flash] GPU%d: %.0f MB free for the expert groups at the lowest context, %.0f MB below the %.0f MB margin + "
                "%.0f MB of per-layer tables: every routed group host-backed, the staging ring only above the margin; the margin "
                "is short while other processes hold that VRAM (cached graphs are rebuilt as memory allows)\n", dev_, fr / 1048576.0,
                sh / 1048576.0, margin_mb, other / 1048576.0);
    }
    nres = std::max(0LL, std::min<long long>(nres, gs.size()));
    // prefill staging ring (2 x the most cold groups of a layer, capped by FLASH_PF_STAGE_MB): its groups come out of the
    // resident budget (the budget, the per-layer cold counts and the ring size settle in a few rounds)
    static const int pfs_mb = env_int("FLASH_PF_STAGE_MB", 512);
    // FLASH_PF_STAGE_XMB (default 1024, 0 off): the ring grows to hold every cold group of a layer (up to this size);
    // the part past FLASH_PF_STAGE_MB is lent to the expert cache between big batches (2 GPUs: ~620 cold groups per
    // layer vs 529 in a 512 MB ring; the rest was read zero-copy, ~2x per batch, over the PCIe link the ring copies
    // already keep busy, and those layers fell back to whole-batch MoE with the atomics down: 90K 22.1 -> 17.4 s)
    // pipeline stages (1 rank: a layer's ~1,070+ cold groups on 2 cards): up to 2048 MB, so the ring holds every cold
    // group of a layer (mode B 2 cards 90K 16.67 -> 14.49 s at 4096-row batches); TP keeps 1024
    const int pfs_xmb = env_int("FLASH_PF_STAGE_XMB", p_.pp() ? 2048 : 1024);
    long long ring0 = 0, ring = 0;
    // own ring: its groups come out of the resident budget ([disk-tier-r23fix] review L5: settled before the disk tier's decision,
    // which sees the host-backed groups as they would be with the ring)
    long long nres0 = nres;
    long long nres_ring = nres;
    auto ring_settle = [&] {
        nres_ring = nres0;
        if (pfs_mb <= 0) return;
        const long long cap_b = std::max<long long>((long long)pfs_mb, (long long)pfs_xmb) * 1048576 / GRP_BYTES;
        for (int it = 0; it < 4; it++) {
            std::map<int, int> per;
            int mx = 0;
            for (size_t i = 0; i < gs.size() - (size_t)nres_ring; i++) mx = std::max(mx, ++per[gs[i].li]);
            ring = std::min<long long>(2LL * mx, cap_b);
            ring0 = std::min<long long>(ring, (long long)pfs_mb * 1048576 / GRP_BYTES);
            nres_ring = std::max(0LL, nres0 - ring);
        }
    };
    ring_settle();
#ifdef QE_Q35
    {  // [disk-tier-r2 / r3] the disk tier: on when the host plan's RAM tier cannot hold the host-backed groups (or FLASH_DISK_TIER=1)
        std::vector<int> wf(LAYERS, 0);
        for (auto& d : ec_defer_l_) {
            bool sh8 = false;
            wf[d.li] = g_grp_bytes == GRP_BYTES6 ? 4 : nf4_layer_format(*d.st, d.pre, sh8);
        }
        // ([disk-tier-r5bfix] review M1: the cold count of the usual batch's layout; the big batch is not backed yet)
        // ([q4-two-small-r3fix] review L5: and the host-backed experts, for the two-card tier split by slot bytes)
        const long long ncg = std::max(0LL, (long long)gs.size() - nres_ring);
        std::set<long long> ckeys;
        for (long long i = 0; i < ncg; i++) ckeys.insert((long long)gs[i].li * (NE + 1) + gs[i].k / NGRP);
        dt_decide(ncg, (long long)ckeys.size(), wf);
        // [disk-tier-r5b] one disk pass per prompt: the tier on, the big batch's reserved rows are backed now (what fits above the
        // margin) and the budget is taken again from what is free; the tier off, nothing was backed (the default layout)
        // ([q4-two-small-r3fix] review M4: a card holding all its groups backs it only above them and its ring)
        if (dt_pf_settle(avail, ((long long)gs.size() + ring) * (long long)GRP_BYTES) > 0) {
            fr = (long long)free_bytes();
            avail = fr - want;
            nres = std::max(0LL, std::min<long long>((long long)((double)avail * card_share_) / (long long)GRP_BYTES, gs.size()));
            nres0 = nres;
            ring_settle();
        }
    }
#endif
    // [disk-tier-r5] FLASH_DISK_STAGE=1 (opt-in): the disk tier keeps the staging ring, its own part cut to FLASH_DISK_STAGE0_MB
    // (default 64; the rest is the extension, which the expert cache borrows outside big batches). Default: no ring, prefill reads
    // the RAM tier's slots through the gate (next layer read ahead) and the ring's VRAM stays resident groups, as R3 (8 GB card /
    // 16 GB host, 8K first token, same session: 4.39 s without the ring vs 4.61 s with it: the staged layers read more experts)
    // [disk-tier-r5b] also for the exact staging (FLASH_DISK_XSTAGE, default on): the same ring, filled after each layer's gate
    const bool dstage = dt_ && (env_int("FLASH_DISK_STAGE", 0) != 0 || dt_xstage_env());
    if (pfs_mb > 0 && (!dt_ || dstage)) {
        nres = nres_ring;
        pfs_cap_ = (int)(ring / 2);
        pfs_cap0_ = (int)(ring0 / 2);
        if (dt_)
            pfs_cap0_ = (int)std::max(1LL, std::min<long long>(pfs_cap0_, (long long)std::max(1, env_int("FLASH_DISK_STAGE0_MB", 64)) * 1048576 /
                                                                                 (long long)GRP_BYTES / 2));
        pfs_resv_ = ring * (long long)GRP_BYTES;
    }
    const size_t ncold = gs.size() - nres;
    std::map<int, std::vector<char>> isc;
    for (auto& d : ec_defer_l_) isc[d.li].assign((NE + 1) * NGRP, 0);
    for (size_t i = 0; i < ncold; i++) isc[gs[i].li][gs[i].k] = 1;
    for (size_t i = 0; i < ec_defer_l_.size(); i++) {
        auto& d = ec_defer_l_[i];
        small_abort_point();  // ([q4-two-small-r2fix] review L1)
        if (i + 1 < ec_defer_l_.size()) prefetch_experts(*ec_defer_l_[i + 1].st, ec_defer_l_[i + 1].pre, false);
        load_groups(*d.st, L_[d.li], d.pre, isc[d.li]);
        g_load_drop.done(d.st, d.pre);  // (load_groups read the mapping synchronously)
    }
    g_s1.release();
    g_s2.release();
    g_s3.release();
    ec_defer_l_.clear();
    g_hs.release();
    // (the budget above kept the ring's bytes free: it fits unless the estimate was off; then smaller, never an abort)
    // [q4-two-small-r2] small mode, where the budget could not keep the ring's bytes (fewer resident groups fit than the ring
    // takes: VRAM taken during the load): the ring takes only what is free above the margin. It took the margin (keep 0), and
    // the first graphs then found 1-2 MB free (2 x 8 GB, 1.7 GiB taken: "graph instantiate out of memory" at start)
    // ([q4-two-small-r2fix] review M3: the whole margin only where the memory was short (squeezed) or in the disk tier (as R5b
    // measured it); a normal small-card start keeps only a FLASH_EC_MARGIN_MB above 256: flash_pp::small_ring_keep)
    const long long ring_keep = flash_pp::small_ring_keep(g_small_card(), pfs_mb > 0 && (!dt_ || dstage), dt_, squeezed, nres0, ring,
                                                          (long long)(margin_mb * 1048576.0), (long long)((lm.user_mb - 256.0) * 1048576.0));
    if (pfs_cap_ > 0) pfs_alloc_fit(pfs_cap_, pfs_cap0_, ring_keep);
    fprintf(stderr, "[flash] GPU%d group load: gather %.1f s, buffer wait %.1f s, copy + repack launches %.1f s\n", dev_, g_tg, g_tw, g_tl);
    fprintf(stderr, "[flash] GPU%d expert budget: %.2f GiB free -> %lld of %zu routed groups on the device, %zu host-backed (%.2f GB)\n",
            dev_, fr / 1073741824.0, nres, gs.size(), ncold, ncold * (double)GRP_BYTES / 1e9);
    ec_ngrp_ = gs.size();  // [qfn2-ecdecay-p2p] (ec_init / ec_rule_apply: host-backed share; budgeted loads only)
    if (!gs.empty()) {      // (review L1) the largest share over the process's ranks decides for all of them
        const int pm = (int)(1000.0 * ncold / gs.size());
        int cur = ec_cold_pm_max().load();
        while (pm > cur && !ec_cold_pm_max().compare_exchange_weak(cur, pm)) {}
    }
#ifdef QE_Q35
    if (g_grp_bytes == GRP_BYTES6 && ncold > 0) {  // [q35-int6] serves, but the host-backed groups cross PCIe on every miss
        if (p_.ngpu == 1 && !p_.pp())
            fprintf(stderr, "[flash] warning: INT6 experts (A-INT6) are sized for 2 cards: %.2f GB of them stay host-backed on GPU%d "
                    "and are read over PCIe when used (decode much slower). Run it on 2 cards (TP2), or use checkpoint A / A-NF4 "
                    "on one card\n", ncold * (double)GRP_BYTES / 1e9, dev_);
        else
            fprintf(stderr, "[flash] note: INT6 experts: %.2f GB of them host-backed on GPU%d (VRAM short; a smaller --max-ctx keeps "
                    "them all on the device)\n", ncold * (double)GRP_BYTES / 1e9, dev_);
    }
#endif
    if (dt_) dt_init();  // [disk-tier-r3] the RAM tier (seeded), the gate, the service thread
    else dt_verify_file();  // [disk-tier-r2] FLASH_DISK_VERIFY=2: this load's groups against the group file
    if (!vch_.empty()) {  // coldest chunks move first; the shared expert's last
        std::stable_sort(vch_.begin(), vch_.end(), [](const VChunk& a, const VChunk& b) { return a.hot < b.hot; });
        vadapt_ = true;  // (several workers on a card, mode A: moves only between pipelined prompts, vmove_begin)
        // (vready_: set by qe_create once the whole load is done, set_serving; a load-time dalloc still stops cleanly)
        if (p_.rank == 0)
            fprintf(stderr, "[flash] VRAM pressure: resident expert groups in %zu chunks per card (%s); when other processes take "
                    "VRAM and a card falls below %d MB free, the coldest go to host memory (up to what the others took) and come back "
                    "when they give it up (FLASH_VRAM_LOW_MB / _TARGET_MB)\n",
                    vch_.size(), card_workers_ > 1 ? "movable between pipelined prompts" : "movable", env_int("FLASH_VRAM_LOW_MB", 128));
    }
}

unsigned Worker::cold_hits() {
    CUDA_CHECK(cudaSetDevice(dev_));
    unsigned h;
    CUDA_CHECK(cudaMemcpy(&h, coldcnt_, 4, cudaMemcpyDeviceToHost));
    return h;
}

// ---------------------------------------------------------------- dynamic expert cache
// The cold expert groups (static set, --cold) always have their full copy in mapped pinned host memory. Device copies
// live in slots carved from the unused tail of the KV pool: every QSA layer's (trunk + MTP) K and V arrays hold rows
// [0, rows_) and the positions of the context so far use rows [0, rows(ctx)) of each, so the slots are taken from the
// end of each array backward. Before every launch (ec_tick) slots that the coming forward's KV rows (+ margin) would
// overlap are given back to the KV pool (table entry -> host, slot zeroed); slots freed by a shorter context come back.
// A launch that routes to a cold group without a live device copy reads it zero-copy (as the static offload) and the
// group becomes a copy candidate: an async H2D copy on ec_cs_ into a free slot or the slot of the resident group with
// the lowest decayed access count (frequency-aware, LFU with exponential aging, + hysteresis), at most ec_maxcopy_
// per launch; the table entry switches at the first tick after the copy lands. The table is device memory read by the
// job-building kernels, updated only between launches (never inside a running graph).
void Worker::pfs_init() {
    if (!ec_n_ || !pfs_ring_) return;
    std::vector<char*> ring;  // ring position -> device address ([0, cap): half 0, [cap, 2 cap): half 1)
    for (int h = 0; h < 2; h++)
        for (int p = 0; p < pfs_cap_; p++) ring.push_back(pfs_addr(h, p));
    // the extension is lent to the cache when the cache made bt slots of it (FLASH_PFB_LEND, ec_init)
    if (pfs_ext_) {
        pfs_ext_lent_ = false;
        for (const auto& sl : ec_slots_)
            if (sl.bt && sl.addr >= pfs_ext_ && sl.addr < pfs_ext_ + (size_t)2 * (pfs_cap_ - pfs_cap0_) * GRP_BYTES) { pfs_ext_lent_ = true; break; }
    }
    for (int h = 0; h < 2; h++) {
        pfs_runs_[h].clear();
        for (int p = 0; p < pfs_cap_; p++) {
            char* a = ring[(size_t)h * pfs_cap_ + p];
            auto& rs = pfs_runs_[h];
            if (!rs.empty() && rs.back().addr + (size_t)rs.back().n * GRP_BYTES == a) rs.back().n++;
            else rs.push_back({p, 1, a});
        }
    }
    auto table = [&](int cap) {
        std::vector<uintptr_t> t(ec_n_, 0);
        for (int li = 0; li < LAYERS; li++) {
            const Layer& L = L_[li];
            for (int j = 0; j < L.ncold; j++)
                t[L.coff + j] = j < cap ? (uintptr_t)ring[(size_t)(li & 1) * pfs_cap_ + j]
                              : dt_ ? dt_absent(j)  // ([disk-tier-r5] no host copy: the gate; disk mode stages only by pfs_plan)
                                    : ((uintptr_t)cold_d(L, j) | (!L.cdev.empty() && L.cdev[j] == 2 ? 0 : 1));
        }
        uintptr_t* d = (uintptr_t*)dalloc((size_t)ec_n_ * sizeof(uintptr_t));
        CUDA_CHECK(cudaMemcpy(d, t.data(), t.size() * sizeof(uintptr_t), cudaMemcpyHostToDevice));
        return d;
    };
    pfs_tab_d_ = table(pfs_cap_);
    pfs_tab0_d_ = pfs_cap0_ < pfs_cap_ ? table(pfs_cap0_) : pfs_tab_d_;
    pfs_touch_d_ = (unsigned char*)dalloc(ec_n_);
    if (!views()) {  // staging skip: this batch's table (FLASH_PF_STAGE_SKIP)
        pfs_tabv_d_ = (uintptr_t*)dalloc((size_t)ec_n_ * sizeof(uintptr_t));
        CUDA_CHECK(cudaHostAlloc((void**)&pfs_tabv_h_, (size_t)ec_n_ * sizeof(uintptr_t), cudaHostAllocDefault));
        pfs_res_.assign(ec_n_, 0);
        pfs_plan_.assign(LAYERS, {});
        // FLASH_PF_STAGE_RUNS (default 0 = no limit): at most this many copies per layer, merged over the smallest holes
        // (fewer, larger copies, more bytes: 32 per layer = +1.7 GB on GPU1 per 4096-row pass)
        pfs_k_ = env_int("FLASH_PF_STAGE_RUNS", 0) > 0 ? env_int("FLASH_PF_STAGE_RUNS", 0) : 1 << 30;
    }
    mkstream(&dst_, cudaStreamNonBlocking, 0);
    for (int i = 0; i < 2; i++) {
        CUDA_CHECK(cudaEventCreateWithFlags(&pfs_cp_[i], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&pfs_used_[i], cudaEventDisableTiming));
    }
    if (p_.rank == 0 || env_str("FLASH_PF_STAGE_LOG"))
        fprintf(stderr, "[flash] GPU%d prefill staging ring: 2 x %d groups (%.0f MB, %s, %zu + %zu copies per layer pair; %d of them per half %s)\n", dev_,
                pfs_cap_, 2.0 * pfs_cap_ * GRP_BYTES / 1e6, "own memory",
                pfs_runs_[0].size(), pfs_runs_[1].size(), pfs_cap_ - pfs_cap0_,
                pfs_ext_lent_ ? "in the extension, cache slots outside big batches" : "in the extension (own memory)");
}

// staging skip (FLASH_PF_STAGE_SKIP, default on): before a staged batch, after its ec_tick. A host-backed group whose
// expert-cache copy is live (table entry = its slot, no copy in flight) is read from that slot; the ring takes only the
// others. The slots named here keep their groups until the next ec_tick (victims of this tick's copies already point
// to the host, so they are staged). Same weights, other address: bit-identical. Off: views (stage expert views),
// FLASH_PF_STAGE_SKIP=0.
bool Worker::pfs_plan() {
    static const bool on = env_int("FLASH_PF_STAGE_SKIP", 1) != 0;
    pfs_skip_ = false;
    if (!on || !pfs_now_ || !pfs_tabv_h_ || !ec_tab_h_) return false;
    const int capn = pfs_capn();
    auto dl = dt_lock();  // ([disk-tier-r5] the mirror is the service thread's too)
    for (int li = 0; li < LAYERS; li++) {
        const Layer& L = L_[li];
        if (!L.here || !L.ncold) continue;
        for (int j = 0; j < L.ncold; j++) {
            const int ci = L.coff + j;
            const uintptr_t t = ec_tab_h_[ci];
            const bool res = !(t & 1) && !ec_pend_[ci] && !dt_is_absent(t);
            pfs_res_[ci] = res && j < capn;
            // ([disk-tier-r5] disk mode: a RAM-tier address may change under the batch (the gates evict): the groups not staged
            // and not in the expert cache go through the gate, absent)
            pfs_tabv_h_[ci] = j < capn && !res ? (uintptr_t)pfs_addr(li & 1, j) : dt_ && !res ? dt_absent(j) : t;
        }
        // runs of groups to copy within each contiguous ring segment, then the smallest holes merged down to pfs_k_ runs
        auto& pl = pfs_plan_[li];
        pl.clear();
        const char* rs = pfs_res_.data() + L.coff;
        const int n = std::min(L.ncold, capn);
        std::vector<char> seg_start;  // (a run never crosses a segment boundary of the ring)
        for (const PfsRun& r : pfs_runs_[li & 1]) {
            const int e = std::min(r.p0 + r.n, n);
            bool first = true;
            for (int a = r.p0; a < e;) {
                if (rs[a]) { a++; continue; }
                int b = a + 1;
                while (b < e && !rs[b]) b++;
                pl.push_back({a, b - a});
                seg_start.push_back(first);
                first = false;
                a = b;
            }
        }
        while ((int)pl.size() > pfs_k_) {  // merge the smallest hole (between two runs of one segment)
            int best = -1, bh = 1 << 30;
            for (size_t k = 1; k < pl.size(); k++) {
                if (seg_start[k]) continue;
                const int h = pl[k].a - (pl[k - 1].a + pl[k - 1].n);
                if (h < bh) { bh = h; best = (int)k; }
            }
            if (best < 0) break;  // (more segments than runs allowed: cannot happen with 1-2 segments per half)
            pfs_cp_extra_ += (long long)bh * GRP_BYTES;
            pl[best - 1].n = pl[best].a + pl[best].n - pl[best - 1].a;
            pl.erase(pl.begin() + best);
            seg_start.erase(seg_start.begin() + best);
        }
    }
    dl = {};
    if (dt_) dt_stage_plan();  // [disk-tier-r5] the positions to stage, for the service thread
    CUDA_CHECK(cudaMemcpyAsync(pfs_tabv_d_, pfs_tabv_h_, (size_t)ec_n_ * sizeof(uintptr_t), cudaMemcpyHostToDevice, st_));
    pfs_skip_ = true;
    return true;
}

// FLASH_PF_PASS_LOG=1 (debug): per card and prefill batch, the host-backed groups the batch's rows routed to (touched)
// against those staged, bytes copied / read from cache slots, copies issued; 2: per layer too
void Worker::pfs_kv_read(std::vector<unsigned>& v) {
    v.clear();
    for (int li = 0; li <= LAYERS; li++) {
        if (li == LAYERS && !has_mtp_) break;
        Layer& L = li < LAYERS ? L_[li] : mtp_;
        if (!L.here || !L.kvp.ctl) continue;
        unsigned c[8];
        CUDA_CHECK(cudaMemcpy(c, L.kvp.ctl, sizeof c, cudaMemcpyDeviceToHost));
        v.push_back(c[3]);
        v.push_back(c[4]);
    }
}
// FLASH_PF_PASS_LOG: the KV block-cache counters at the start of a prefill batch (the log prints this batch's deltas)
void Worker::pfs_kv_snap() {
    static const int lg = env_int("FLASH_PF_PASS_LOG", 0);
    if (lg && kvs_) pfs_kv_read(kvbc_last_);
}
void Worker::pfs_log() {
    static const int lg = env_int("FLASH_PF_PASS_LOG", 0);
    if (lg && kvs_) {  // KV in RAM: block-cache loads from host (ctl[3]) and failed claims (ctl[4]) of this batch, all layers
        std::vector<unsigned> c;
        pfs_kv_read(c);
        unsigned ld = 0, fl = 0;
        if (c.size() == kvbc_last_.size())
            for (size_t k = 0; k < c.size(); k += 2) { ld += c[k] - kvbc_last_[k]; fl += c[k + 1] - kvbc_last_[k + 1]; }
        fprintf(stderr, "[pfpass] GPU%d KV block cache: %u blocks loaded from host (%.1f MB), %u claims failed\n", dev_, ld,
                ld * (double)IDX_R * kv_ram_tok_bytes() / KV_LAYERS / 1e6, fl);
    }
    if (lg && ec_n_ && ec_touch_h_) {
        const bool staged = pfs_cp_bytes_ || pfs_cp_skip_;
        std::vector<unsigned char> t(ec_n_);
        if (staged) CUDA_CHECK(cudaMemcpy(t.data(), pfs_touch_d_, ec_n_, cudaMemcpyDeviceToHost));
        else memcpy(t.data(), ec_touch_h_, ec_n_);
        long long ncold = 0, touched = 0, tres = 0, res = 0;
        std::string per;
        for (int li = 0; li < LAYERS; li++) {
            const Layer& L = L_[li];
            if (!L.here || !L.ncold) continue;
            int lt = 0;
            for (int j = 0; j < L.ncold; j++) {
                const int ci = L.coff + j;
                const bool r = !(ec_tab_h_[ci] & 1);
                res += r;
                if (t[ci]) { lt++; tres += r; }
            }
            ncold += L.ncold;
            touched += lt;
            if (lg >= 2) per += " " + std::to_string(lt) + "/" + std::to_string(L.ncold);
        }
        fprintf(stderr, "[pfpass] GPU%d %s: host-backed groups %lld (%.2f GB), %lld in cache slots; touched %lld (%.2f GB, %lld of "
                "them in cache slots); staged %.2f GB in %lld copies (%.2f GB of it cached, merged holes), %.2f GB read from cache slots instead%s%s\n", dev_,
                staged ? "staged" : "zero-copy", ncold, ncold * (double)GRP_BYTES / 1e9, res, touched, touched * (double)GRP_BYTES / 1e9,
                tres, pfs_cp_bytes_ / 1e9, pfs_cp_n_, pfs_cp_extra_ / 1e9, pfs_cp_skip_ / 1e9, lg >= 2 ? "; per layer touched/cold:" : "", per.c_str());
        if (staged) CUDA_CHECK(cudaMemset(pfs_touch_d_, 0, ec_n_));
    }
    pfs_cp_bytes_ = pfs_cp_skip_ = pfs_cp_n_ = pfs_cp_extra_ = 0;
}

// [qfn-p1-stage] FLASH_PF_STAGE_MIN, else kPfStageMin with peer access when the ring (without its extension, which short
// batches do not get) holds every layer's host-backed groups on this card, kPfStageMinPart when not: a ring short of a
// layer's groups stages part of them and reads the rest zero-copy anyway (2 cards, 1024 rows: 398 ms zero-copy vs 502
// staged); without peer access a staged batch runs eagerly over host-staged exchanges (3 cards QE_P2P=0, 16K + 1024:
// pass 200 -> 255 ms staged)
int Worker::pfs_min_rows() const {
    static const int e = env_set("FLASH_PF_STAGE_MIN") ? env_int("FLASH_PF_STAGE_MIN", kPfStageMin) : -1;
    if (e >= 0) return e;
    if (!comm_.p2p) return kPfStageMinPart;
    const int cap = pfs_ext_ ? pfs_cap0_ : pfs_cap_;
    for (const Layer& L : L_)
        if (L.here && L.ncold > cap) return kPfStageMinPart;
    return kPfStageMin;
}

#ifdef _WIN32
// [win] staging copies by SM loads from the mapped host groups (FLASH_PFS_SMCOPY): under WDDM every copy of a card, both
// directions and every stream, goes through one queue, so a layer pair's staging burst (~2-3 ms) held up the prefill
// exchange copies queued after it (nsys, 3 cards 10K). Same bytes into the same ring slots: bit-identical. 10K prefill
// 2 cards 3,512 -> 3,897 tok/s, 3 cards 5,472 -> 5,658 (8 blocks; 48: no gain, 128: slower, it takes SMs from the pass)
struct PfsSmCp {
    int n;
    char* d[32];
    const char* s[32];
    unsigned long long b[32];
};
__global__ void k_pfs_smcopy(const __grid_constant__ PfsSmCp a) {
    for (int r = 0; r < a.n; r++) {
        int4* __restrict__ d = (int4*)a.d[r];
        const int4* __restrict__ s = (const int4*)a.s[r];
        const size_t n = a.b[r] / 16, stride = (size_t)gridDim.x * blockDim.x * 4;
        size_t i = (size_t)blockIdx.x * blockDim.x * 4 + threadIdx.x;
        for (; i + 3 * blockDim.x < n; i += stride) {
            const int4 v0 = __ldcs(s + i), v1 = __ldcs(s + i + blockDim.x), v2 = __ldcs(s + i + 2 * blockDim.x), v3 = __ldcs(s + i + 3 * blockDim.x);
            d[i] = v0; d[i + blockDim.x] = v1; d[i + 2 * blockDim.x] = v2; d[i + 3 * blockDim.x] = v3;
        }
        for (; i < n; i += blockDim.x) d[i] = __ldcs(s + i);
    }
}
// [win] the prefill exchanges without the copy engine (FLASH_XZC): up to 16 runs (device <-> host-mapped) by SM loads
// and stores; loads bypass the caches (host rows a peer rewrote), a system fence after the stores (the flag kernel
// after this raises the peers' flags)
struct ZcCp {
    int n;
    char* d[16];
    const char* s[16];
    unsigned b[16];
};
__global__ void k_zc_copy(const __grid_constant__ ZcCp a) {
    const size_t t0 = (size_t)blockIdx.x * blockDim.x + threadIdx.x, nt = (size_t)gridDim.x * blockDim.x;
    for (int r = 0; r < a.n; r++) {
        if ((((uintptr_t)a.d[r] | (uintptr_t)a.s[r] | a.b[r]) & 15) == 0) {
            int4* __restrict__ d = (int4*)a.d[r];
            const int4* __restrict__ s = (const int4*)a.s[r];
            const size_t n = a.b[r] / 16;
            size_t i = t0;
            for (; i + 3 * nt < n; i += 4 * nt) {
                const int4 v0 = __ldcv(s + i), v1 = __ldcv(s + i + nt), v2 = __ldcv(s + i + 2 * nt), v3 = __ldcv(s + i + 3 * nt);
                d[i] = v0; d[i + nt] = v1; d[i + 2 * nt] = v2; d[i + 3 * nt] = v3;
            }
            for (; i < n; i += nt) d[i] = __ldcv(s + i);
        } else {  // (4-byte rows: the QSA exchanges' rows are QPC * 1032 bytes)
            unsigned* __restrict__ d = (unsigned*)a.d[r];
            const unsigned* __restrict__ s = (const unsigned*)a.s[r];
            for (size_t i = t0; i < a.b[r] / 4; i += nt) d[i] = __ldcv(s + i);
        }
    }
    __threadfence_system();
}
static int xzc_bits() {  // FLASH_XZC: 1 HC all-reduce (comm), 2 row all-gather, 4 / 8 / 16 QSA q / partials / indexer keys; 0 = copies
    static const int b = env_int("FLASH_XZC", 3);
    return b;
}
static int xzc_blocks() {  // blocks of 256 threads of k_zc_copy (FLASH_XZC_CB, default 8: 16 and 32 slower)
    static const int b = std::max(1, env_int("FLASH_XZC_CB", 8));
    return b;
}
// runs of one k_zc_copy launch (a full batch launches and starts the next)
struct ZcBatch {
    ZcCp a{};
    cudaStream_t s;
    explicit ZcBatch(cudaStream_t st) : s(st) {}
    void add(void* d, const void* src, size_t bytes) {
        if (!bytes) return;
        a.d[a.n] = (char*)d; a.s[a.n] = (const char*)src; a.b[a.n] = (unsigned)bytes;
        if (++a.n == 16) go();
    }
    void go() {
        if (!a.n) return;
        k_zc_copy<<<xzc_blocks(), 256, 0, s>>>(a);
        CUDA_CHECK(cudaGetLastError());
        a.n = 0;
    }
};
static int pfs_smcopy_blocks() {  // blocks of 256 threads (default 8, without peer access); 0 = the copy engine
    static const int b = env_int("FLASH_PFS_SMCOPY", 8);
    return b;
}
#endif

// copy engine: layer li's host-backed groups (up to pfs_cap_) into ring half li & 1 (on dst_)
void Worker::pfs_copy(int li) {
    if (dt_) { dt_stage_copy(li); return; }  // [disk-tier-r5] from the RAM tier, at run time
    const Layer& L = L_[li];
    const int n = std::min(L.ncold, pfs_capn());
#ifdef _WIN32
    PfsSmCp sm{};
    const int smb = !comm_.p2p && !link_host_emul() && L.hgroups ? pfs_smcopy_blocks() : 0;
    auto cp = [&](char* d, size_t off, size_t bytes) {  // one run: SM copy (batched per launch) or the copy engine
        if (smb <= 0) { CUDA_CHECK(cudaMemcpyAsync(d, L.hgroups_h + off, bytes, cudaMemcpyHostToDevice, dst_)); return; }
        sm.d[sm.n] = d; sm.s[sm.n] = L.hgroups + off; sm.b[sm.n] = bytes;
        if (++sm.n == 32) { k_pfs_smcopy<<<smb, 256, 0, dst_>>>(sm); CUDA_CHECK(cudaGetLastError()); sm.n = 0; }
    };
    auto cp_flush = [&]() { if (sm.n) { k_pfs_smcopy<<<smb, 256, 0, dst_>>>(sm); CUDA_CHECK(cudaGetLastError()); sm.n = 0; } };
#else
    auto cp = [&](char* d, size_t off, size_t bytes) { CUDA_CHECK(cudaMemcpyAsync(d, L.hgroups_h + off, bytes, cudaMemcpyHostToDevice, dst_)); };
    auto cp_flush = [&]() {};
#endif
    if (pfs_skip_ && L.csrc_h.empty()) {  // only the groups not read from their cache slot (pfs_plan's runs)
        const auto& pl = pfs_plan_[li];
        auto addr = [&](int pos) -> char* {  // ring address of position pos (contiguous within a run)
            for (const PfsRun& r : pfs_runs_[li & 1])
                if (pos >= r.p0 && pos < r.p0 + r.n) return r.addr + (size_t)(pos - r.p0) * GRP_BYTES;
            return nullptr;
        };
        for (const PfsCp& c : pl) {
            cp(addr(c.a), (size_t)c.a * GRP_BYTES, (size_t)c.n * GRP_BYTES);
            if (link_host_emul()) pp_link_emul((size_t)c.n * GRP_BYTES, dst_);
            pfs_cp_bytes_ += (long long)c.n * GRP_BYTES;
            pfs_cp_n_++;
        }
        cp_flush();
        for (int j = 0; j < n; j++) pfs_cp_skip_ += pfs_res_[L.coff + j] ? GRP_BYTES : 0;
        CUDA_CHECK(cudaEventRecord(pfs_cp_[li & 1], dst_));
        return;
    }
    for (const PfsRun& r : pfs_runs_[li & 1]) {
        const int k = std::min(r.n, n - r.p0);
        if (k <= 0) break;
        if (L.csrc_h.empty()) {
            pfs_cp_bytes_ += (long long)k * GRP_BYTES;
            pfs_cp_n_++;
            cp(r.addr, (size_t)r.p0 * GRP_BYTES, (size_t)k * GRP_BYTES);
            if (link_host_emul()) pp_link_emul((size_t)k * GRP_BYTES, dst_);
            continue;
        }
        cp_flush();
        // shared expert views: one copy per run of contiguous sources (host copies of a TP rank, a peer's resident groups)
        for (int a = 0; a < k;) {
            int e = a + 1;
            while (e < k && L.csrc_h[r.p0 + e] == L.csrc_h[r.p0 + e - 1] + GRP_BYTES && L.cdev[r.p0 + e] == L.cdev[r.p0 + a]) e++;
            CUDA_CHECK(cudaMemcpyAsync(r.addr + (size_t)a * GRP_BYTES, L.csrc_h[r.p0 + a], (size_t)(e - a) * GRP_BYTES, cudaMemcpyDefault, dst_));
            if (link_host_emul()) pp_link_emul((size_t)(e - a) * GRP_BYTES, dst_);
            a = e;
        }
    }
    cp_flush();
    CUDA_CHECK(cudaEventRecord(pfs_cp_[li & 1], dst_));
}

void Worker::ec_init() {
    int n = 0;
    std::vector<Layer*> ls;
    for (auto& L : L_) ls.push_back(&L);
    for (Layer* L : ls) { L->coff = n; n += L->ncold; }
    ec_n_ = n;
    ec_st_.ncold = n;
    ec_on_ = n > 0 && !(env_int("FLASH_EC", 1) == 0) && !(views() && vres_ && vres_x_ == 0);  // (all resident: nothing to cache)
    // [q4-d3-nan-rev Q] the expert-cache slots cover the K / V arrays from the top down and know the big-batch tails, not the
    // prefill-stage band [lend_off_, al_off_): cache copies and the stage's band rows could overwrite each other. Bands are
    // made only when every expert group is resident (no cold groups), so this should never fire; if it does, the cold
    // groups are read from host memory without the cache (correct, slower) instead of sharing rows with the band
    if (ec_on_ && lend_arr_) {
        ec_on_ = false;
        fprintf(stderr, "[flash] GPU%d: %d cold expert groups next to the prefill-stage band: dynamic expert cache off (host reads)\n", dev_, n);
    }
    if (!n) return;
    ec_tab_d_ = (uintptr_t*)dalloc((size_t)n * sizeof(uintptr_t));
    CUDA_CHECK(cudaHostAlloc((void**)&ec_tab_h_, (size_t)n * sizeof(uintptr_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc((void**)&ec_touch_h_, n, cudaHostAllocMapped | cudaHostAllocPortable));
    memset(ec_touch_h_, 0, n);
    CUDA_CHECK(cudaHostGetDevicePointer((void**)&ec_touch_d_, ec_touch_h_, 0));
    ec_host_.resize(n);
    ec_src_.resize(n);
    std::vector<double> prior(n, 0.0);
    // [win] expert-cache admissions (Linux candidate): with many host-backed groups (2 cards: 16.7 GB per card, batched
    // steps of 16-32 rows miss ~1,100 groups per card and step) the slow decay (0.999 per launch) kept old residents
    // "hotter" than new misses, so admissions stopped at the hysteresis long before the copy cap. 0.99 per launch makes
    // the cache follow the recent routing; batched steps admit up to 128 groups per launch (ec_admit_late), single-
    // sequence launches keep 16 (128 there: 2 cards narrative 210 -> 196 tok/s, the copies compete with the step's own
    // host reads). 2 cards: decode hit rate 60 -> 70 %, c=4 252 -> 266-286 tok/s, c=8 344 -> 344-365, c=1 code
    // 225 -> 251, narrative within noise; 3 cards unchanged. Only where groups are read from changes: bit-identical.
    // FLASH_EC_DECAY / FLASH_EC_COPIES (both) / FLASH_EC_COPIES_B (batched) override.
    // [qfn2-ecdecay-p2p] Linux: the same constants where at least a third of the card's routed groups are host-backed
    // (QFN 2 cards with P2P, 52 %: c=4 52.4 -> 43.5 ms/step, c=8 97.9 -> 90.5, c=16 100.5 -> 94.9, c=1 code 309.8 -> 315.9
    // tok/s, md5 equal); fewer host-backed groups (3 cards ~19 %) keep 0.999 / the single-sequence cap
    // (the rule is applied by ec_rule_apply at the first tick: every rank's share is known then)
#ifdef _WIN32
    constexpr double kEcDecay0 = 0.99;
    constexpr int kEcCopiesB0 = 128;
#else
    constexpr double kEcDecay0 = 0.999;
    const int kEcCopiesB0 = ec_maxcopy_;
    // QFN build; TP with / without P2P and PP mode B measured (review M1: 2 cards c=4 TP 52.4 -> 43.5 ms, no P2P 53.5 -> 44.6,
    // PP 70.8-78.0 -> 64.9); several workers per card not measured: off there; budgeted loads only
    // (ec_ngrp_ from the expert budget; review N3); Qwen4 one card (~42 % host-backed) not measured: off there
#ifndef QE_Q35
    ec_rule_ = ec_ngrp_ > 0 && card_workers_ == 1 && !g_small_card();
#endif
#endif
    // [small-vram] one small card (8 / 12 / 16 GB, g_small_card): the cache holds 0-45 % of the experts and every step is
    // miss-bound, so it follows the recent routing (0.99 per launch) and admits up to 64 groups per single-sequence launch
    // (128 batched): A-KF c=1 code / narrative 12 GB 135.2 / 102.5 -> 157.1 / 121.7 tok/s, 8 GB 75.7 / 52.0 -> 92.5 / 70.2,
    // 16 GB 252.4 / 206.2 -> 286.8 / 230.0; md5 unchanged. 24 GB cards and several cards: as before, except
    // [q4-two-small-r1] two cards in small mode (smaller card < 14 GiB): both TP ranks take these constants
    const bool small = g_small_card();
    const double kEcDecay = small ? 0.99 : kEcDecay0;
    const int kEcCopiesB = small ? 128 : kEcCopiesB0;
    if (small && !env_set("FLASH_EC_COPIES")) ec_maxcopy_ = 64;
    const double decay = env_double("FLASH_EC_DECAY", kEcDecay);  // per launch
    ec_logd_ = std::log(decay);
    ec_hyst_ = env_double("FLASH_EC_HYST", ec_hyst_);
    ec_maxcopy_ = env_int("FLASH_EC_COPIES", ec_maxcopy_);
    ec_maxcopy_b_ = env_int("FLASH_EC_COPIES_B", env_set("FLASH_EC_COPIES") ? ec_maxcopy_ : kEcCopiesB);
    for (int li = 0; li < LAYERS; li++) {
        const Layer& L = L_[li];
        for (int j = 0; j < L.ncold; j++) {
            const int ci = L.coff + j;
            ec_host_[ci] = (uintptr_t)cold_d(L, j);
            ec_src_[ci] = cold_h(L, j);
            if ((int)ec_prior_.size() == LAYERS * NE) prior[ci] = ec_prior_[(size_t)li * NE + L.cexp[j]];
        }
    }
    ec_slot_of_.assign(n, -1);
    ec_pend_.assign(n, 0);
    ec_ls_.assign(n, -1e300);
    // prior: steady-state count of a group routed with probability p per token, ~3 tokens per launch
    for (int ci = 0; ci < n; ci++)
        if (prior[ci] > 0) ec_ls_[ci] = ec_seed::seed(prior[ci], decay);  // (ec_seed.h)
    for (int ci = 0; ci < n; ci++) ec_revert(ci);  // ([disk-tier-r3] disk tier: its RAM slot or absent)
    for (const Layer& L : L_)  // [q4pp-res] resident view copies: device memory, read in place
        for (int j = 0; j < (int)L.cdev.size() && j < L.ncold; j++)
            if (L.cdev[j] == 2) ec_tab_h_[L.coff + j] = ec_host_[L.coff + j];
    if (ec_on_) {
        std::vector<Layer*> kvl = ls;
        if (has_mtp_) kvl.push_back(&mtp_);
        const size_t asz = (size_t)srows_ * NKV * kv_hb();
        const int per = (int)(asz / GRP_BYTES);
        for (Layer* L : kvl) {
            if (!L->full || !L->kc || cpdyn_) continue;  // ([q4cp-tp] dynamic band: the K / V address space is not mapped)
            for (uint8_t* base : {L->kc, L->vc})
                for (int s2 = 0; s2 < per; s2++) {
                    EcSlot sl;
                    sl.off = asz - (size_t)(s2 + 1) * GRP_BYTES;
                    sl.addr = (char*)base + sl.off;
                    sl.ci = -1;
                    sl.live = true;
                    sl.al = al_arr_ && !kvs_ && sl.off + GRP_BYTES > al_off_;  // also big-batch rows (al_*)
                    CUDA_CHECK(cudaEventCreateWithFlags(&sl.ev, cudaEventDisableTiming));
                    ec_slots_.push_back(sl);
                }
        }
        // KV streaming: the indexer keys cover the whole (host-sized) pool; the tail above the contexts' blocks holds
        // expert-cache slots too (taken back as the contexts grow, like the K / V tails)
        const size_t iasz = (size_t)(rows_ / IDX_R) * IDX_HD * 2;
        if (kvs_)
            for (Layer* L : kvl) {
                if (!L->full || !L->ikb) continue;
                for (int s2 = 0; s2 < (int)(iasz / GRP_BYTES); s2++) {
                    EcSlot sl;
                    sl.off = iasz - (size_t)(s2 + 1) * GRP_BYTES;
                    sl.addr = (char*)L->ikb + sl.off;
                    sl.ci = -1;
                    sl.live = true;
                    sl.ik = true;
                    CUDA_CHECK(cudaEventCreateWithFlags(&sl.ev, cudaEventDisableTiming));
                    ec_slots_.push_back(sl);
                }
            }
        // slots ordered by offset descending (the last to be reclaimed by a growing context first; indexer-key slots
        // by their share of the array)
        // (the KV tails shared with big batches, al, after the others: filled last, like the bt slots)
        std::stable_sort(ec_slots_.begin(), ec_slots_.end(), [&](const EcSlot& a, const EcSlot& b) {
            if (a.al != b.al) return b.al;
            if (a.ik == b.ik) return a.off > b.off;
            return (double)a.off / (a.ik ? iasz : asz) > (double)b.off / (b.ik ? iasz : asz);
        });
        // the big-batch buffer tails (bt): after the KV slots (filled last), taken back for every big prefill batch
        static const bool bt_on = env_int("FLASH_PFB_LEND", 1);
        for (auto& [base, len] : bt_regs_) {
            if (!bt_on) break;
            const size_t a0 = ((size_t)base + 255) & ~(size_t)255, end = (size_t)base + len;
            for (size_t a = a0; a + GRP_BYTES <= end; a += GRP_BYTES) {
                EcSlot sl;
                sl.off = 0;
                sl.addr = (char*)a;
                sl.ci = -1;
                sl.live = true;
                sl.bt = true;
                CUDA_CHECK(cudaEventCreateWithFlags(&sl.ev, cudaEventDisableTiming));
                ec_slots_.push_back(sl);
                ec_st_.bt_slots++;
            }
        }
        // [qfn-bdec-lend] the state blocks of the sequence slots (after everything else: filled last; live while their
        // slot holds no conversation). Not on pipeline stages (their slots follow the driver's batches).
        ss_on_ = env_int("FLASH_SS_LEND", 1) && !p_.pp() && ss_regs_.size() > 1 && ss_regs_.size() <= 64;
        if (ss_on_) ss_want_ = (ss_regs_.size() >= 64 ? ~0ull : (1ull << ss_regs_.size()) - 1) & ~(1ull << cur_slot_);  // (no conversations yet)
        // [dyn-slots-r3] the lent blocks (backed, not the bound slot) are live from the start and seeded with the other slots
        // below: they started empty and filled at the copy rate during the first request (12 GB, 16 slots: first request
        // -9 %). FLASH_SS_SEED=0: off (lent from the first tick, empty)
        static const bool ss_seed = env_int("FLASH_SS_SEED", 1) != 0;
        const unsigned long long lent0 = slotp::seed_lent0(ss_on_, ss_seed, ss_want_.load(), ss_mapped_.load(), cur_slot_);
        ss_taken_ = lent0;
        for (int s = 0; ss_on_ && s < (int)ss_regs_.size(); s++) {
            const size_t a0 = ((size_t)ss_regs_[s].first + 255) & ~(size_t)255, end = (size_t)ss_regs_[s].first + ss_regs_[s].second;
            for (size_t a = a0; a + GRP_BYTES <= end; a += GRP_BYTES) {
                EcSlot sl;
                sl.off = (size_t)-1 >> 1;  // (never under KV rows: the frozen-calibration and KV-bound checks skip it)
                sl.addr = (char*)a;
                sl.ci = -1;
                sl.live = ((lent0 >> s) & 1ull) != 0;  // (else lent from the first tick after ss_release)
                sl.ss = s;
                CUDA_CHECK(cudaEventCreateWithFlags(&sl.ev, cudaEventDisableTiming));
                ec_slots_.push_back(sl);
            }
        }
        mkstream(&ec_cs_, cudaStreamNonBlocking, 0);
        CUDA_CHECK(cudaEventCreateWithFlags(&ec_evt_, cudaEventDisableTiming));
        // seed: the hottest cold groups by the router-trace prior (ties by index) into the slots, synchronously
        std::vector<int> ord(n);
        for (int i = 0; i < n; i++) ord[i] = i;
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return prior[a] > prior[b]; });
        static const int seed_max = env_int("FLASH_EC_SEED", 1 << 30);
        // (the state-block slots come last in ec_slots_; [dyn-slots-r3] those lent from the start (lent0) are seeded too, never
        // the bound slot's or an unbacked block's: the seed walks the seedable slots, not the first indices)
        std::vector<int> ss_of(ec_slots_.size());
        std::vector<char> live(ec_slots_.size());
        for (size_t i = 0; i < ec_slots_.size(); i++) ss_of[i] = ec_slots_[i].ss, live[i] = ec_slots_[i].live;
        const std::vector<int> seedable = slotp::seedable_slots(ss_of, live);  // ([dyn-slots-r3fix] review L9: unit-tested)
        const int ns = std::min<int>({n, (int)seedable.size(), seed_max});
        cudaEvent_t a, b;
        CUDA_CHECK(cudaEventCreate(&a));
        CUDA_CHECK(cudaEventCreate(&b));
        CUDA_CHECK(cudaEventRecord(a, ec_cs_));
        for (int k = 0, k2 = 0; k < n && k2 < ns; k++) {
            const int i = seedable[k2];
            const int ci = ord[k];
            // ([disk-tier-r3] from its RAM slot; [disk-tier-r23fix] review N6: a group that is not in RAM is not seeded, no
            // single-group disk reads; without the disk tier every group is seeded as before)
            if (!ec_src_copy(ec_slots_[i].addr, ci, ec_cs_, false)) continue;
            k2++;
            ec_slots_[i].ci = ci;
            ec_slot_of_[ci] = i;
            auto dl = dt_lock();
            ec_tab_h_[ci] = (uintptr_t)ec_slots_[i].addr;
        }
        CUDA_CHECK(cudaEventRecord(b, ec_cs_));
        dt_pin_commit(ec_cs_);
        CUDA_CHECK(cudaEventSynchronize(b));
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
        if (ns && ms > 0) ec_st_.seed_gbs = (double)ns * GRP_BYTES / (ms * 1e6);
        CUDA_CHECK(cudaEventDestroy(a));
        CUDA_CHECK(cudaEventDestroy(b));
        ec_st_.slots = ec_slots_.size();
        ec_bound_ = 0;
    }
    CUDA_CHECK(cudaMemcpy(ec_tab_d_, ec_tab_h_, (size_t)n * sizeof(uintptr_t), cudaMemcpyHostToDevice));
}

// [q4-i59] issue #59: a D3 C worker whose load ran out of memory used to keep its partial allocations (2 x 16 GB cards:
// the TP ranks then served with that VRAM idle). Everything it made on the device goes back here
size_t Worker::release_failed_load(bool tp_rank) {
    CUDA_CHECK(cudaSetDevice(dev_));
    if (tp_rank && dfl_) dfl_drop(true);  // [small-fix] (review L3) the drafter (FLASH_DFLASH=1): its stores, codebook reference
    (void)cudaDeviceSynchronize();  // (load time: no work in flight on this card that is not this worker's or finished)
    (void)cudaGetLastError();
    const size_t had = wbytes_;
    drop_all_graphs(nullptr);
    if (rt_ring_) { (void)cudaFreeHost(rt_ring_); rt_ring_ = rt_ring_d_ = nullptr; }  // [disk-tier-r01fix] (review L4)
    dt_release();  // [disk-tier-r3] the RAM tier, its threads and the group file
    // [dyn-slots-r3fix] (review L3) the lazy slot blocks: chunks released, address ranges freed (small_load_retry loads again)
    for (auto& r : ss_vr_) r.free_all();
    ss_vr_.clear();
    ss_mapped_ = ~0ull;
    ss_host_ = 0;
    oom_reserve_free();  // (review L3: its graph-instantiate reserve, if alloc_state ran; outside allocs_)
    free_head_host();    // (review L3: the two-stage head's pinned rows, if its load got that far)
    for (auto& [p, n] : allocs_) {
        const uintptr_t a = (uintptr_t)p;
        auto it = std::find_if(vmm_ranges_.begin(), vmm_ranges_.end(), [&](const auto& r) { return r.first == a; });
        if (it == vmm_ranges_.end()) { cudaFree(p); continue; }
        size_t off = 0;
        for (size_t sz : it->second) { cuMemUnmap((CUdeviceptr)(a + off), sz); off += sz; }  // (handles released below / owned by the TP rank)
        size_t va_n = n;  // ([disk-tier-r5bfix] a big-batch buffer: its whole reserved range, not only the backed rows)
        for (const BtLazy& z : bt_lazy_) if ((uintptr_t)z.va == a) va_n = z.tot_b;
        cuMemAddressFree((CUdeviceptr)a, va_n);
    }
    allocs_.clear();
    vmm_ranges_.clear();
    bt_lazy_.clear();
    bt_gran_ = 0;
    for (unsigned long long h : al_pool_) cuMemRelease((CUmemGenericAllocationHandle)h);
    for (unsigned long long h : lend_pool_) cuMemRelease((CUmemGenericAllocationHandle)h);
    al_pool_.clear();
    lend_pool_.clear();
    for (auto& c : vch_) cuMemRelease((CUmemGenericAllocationHandle)(c.host ? c.hhost : c.hdev));
    vch_.clear();
    for (size_t k = 0; k < cp_kvva_.size(); k++) {  // [q4cp-tp] dynamic K / V: VA only (mapped per prompt, TP rank's chunks)
        if (k < cp_kvmap_.size() && cp_kvmap_[k]) cuMemUnmap((CUdeviceptr)cp_kvva_[k], cp_kvmap_[k]);
        cuMemAddressFree((CUdeviceptr)cp_kvva_[k], cp_kvres_);
    }
    cp_kvva_.clear();
    cp_kvmap_.clear();
    arena_.clear();
    // (review L1: every stream it made out of the watchdog first: st_ and cst_ are registered, the slot is TP rank 0's too)
    for (cudaStream_t q : mk_streams_) qe_wd_unstream(wdid_, (void*)q);
    for (cudaStream_t q : mk_streams_) cudaStreamDestroy(q);
    mk_streams_.clear();
    st_ = nullptr;
    if (st_part_) cudaStreamDestroy(st_part_);  // (review L3: the SM partition's streams and hand-off event, cp_part_init)
    if (cpst_part_) cudaStreamDestroy(cpst_part_);
    if (part_ev_) cudaEventDestroy(part_ev_);
    st_part_ = cpst_part_ = nullptr;
    part_ev_ = nullptr;
    gpart_ = nullptr;
    if (!tp_rank)  // ([small-fix] a TP rank's comm is the engine's, kept for the next worker)
        for (void* q : {(void*)comm_.ll, (void*)comm_.data, (void*)comm_.flags}) if (q) cudaFreeHost(q);  // (its own 1-card comm: host buffers only)
    comm_.ll = nullptr;
    comm_.data = nullptr;
    comm_.flags = nullptr;
    if (tp_rank) {  // [small-fix] its pinned host memory: the next worker pins its own (no double host RAM)
        size_t hb = 0;
        if (kvh_lazy_) {  // (review L2) lazy KV in RAM: every slab registered so far (whole slabs from row 0), then the mappings
            for (const HArr& a : kvh_arr_) {
                for (int a0 = 0; a0 < rows_; a0 += std::max(1, kvh_slab_))
                    if (cudaHostUnregister(a.p + (size_t)a0 * a.row) != cudaSuccess) { (void)cudaGetLastError(); break; }
                munmap(a.p, (size_t)rows_ * a.row);
            }
            kvh_arr_.clear();
            kvh_pinned_ = 0;
        }
        auto mapped_free = [](void* d) {  // (a mapped buffer known by its device address: the host pointer frees it)
            if (!d) return;
            cudaPointerAttributes a{};
            if (cudaPointerGetAttributes(&a, d) == cudaSuccess && a.hostPointer && cudaFreeHost(a.hostPointer) == cudaSuccess) return;
            (void)cudaGetLastError();
        };
        auto layer_host = [&](Layer& L) {
            if (L.hgroups_h) {  // host-backed expert groups (pin_host)
                size_t n = 0;
                if (unpin_host(L.hgroups_h, nullptr, &n)) hb += n;
                L.hgroups_h = nullptr;
                L.hgroups = nullptr;
            }
            // KV in host RAM (cudaHostAlloc at a mapped device address; lazy pinning: reserved address space, kept)
            if (!kvh_lazy_)
                for (void* d : {(void*)L.kvp.m.hk, (void*)L.kvp.m.hv, (void*)L.kvp.m.hks, (void*)L.kvp.m.hvs}) mapped_free(d);
            L.kvp.m.hk = L.kvp.m.hv = nullptr;
            L.kvp.m.hks = L.kvp.m.hvs = nullptr;
        };
        for (Layer& L : L_) layer_host(L);
        layer_host(mtp_);
        hb += kvs_host_;
        kvs_host_ = 0;
        // the staging rows and step buffers in pinned host memory (cudaHostAlloc)
        for (void** q : {(void**)&ackh_, (void**)&cposh_, (void**)&rbch_h_, (void**)&segslot_h_, (void**)&rsl_h_, (void**)&hsl_h_,
                         (void**)&pfmo_h_, (void**)&tok_h_, (void**)&pos_h_, (void**)&out_h_, (void**)&ple_h_, (void**)&pfh_tok_,
                         (void**)&pfh_mt_, (void**)&pfh_pos_, (void**)&pfh_out_, (void**)&pfh_ple_, (void**)&em_h_, (void**)&drh_,
                         (void**)&lpc_h_, (void**)&lps_h_, (void**)&lpx_h_, (void**)&kvrb_h_, (void**)&bseg_h_, (void**)&bem_h_,
                         (void**)&nf_h_, (void**)&nfr_h_, (void**)&pfs_tabv_h_, (void**)&ec_tab_h_, (void**)&ec_touch_h_})  // (review L4)
            if (*q) { cudaFreeHost(*q); *q = nullptr; }
        mapped_free(hagf_);  // (review L4: mapped, known by the device address)
        mapped_free(hxf_);
        hagf_ = hxf_ = nullptr;
        // [q4-two-small-r2fix] (review M1) the host staging rows of the prefill exchanges without peer access (alloc_staging, comm_.xfer
        // == kXferHost: two consumer cards): posix_memalign + cudaHostRegister (Windows with FLASH_XZC bits 2 / 4: cudaHostAlloc
        // mapped). Kept by a failed load before: one pair per card and retry, pinned host RAM next to the routed experts
        auto rows_free = [&](void* q, bool host_alloc) {
            if (!q) return;
            if (host_alloc) {
                if (cudaFreeHost(q) != cudaSuccess) (void)cudaGetLastError();
                return;
            }
            if (cudaHostUnregister(q) != cudaSuccess) (void)cudaGetLastError();
            free(q);
        };
#ifdef _WIN32
        rows_free(hag_h_, xzc_ag_);
        rows_free(hx_, xzc_qx_ != 0);
#else
        rows_free(hag_h_, false);
        rows_free(hx_, false);
#endif
        if (hag_h_ || hx_) hb += hstage_b_;
        hag_h_ = nullptr;
        hx_ = nullptr;
        hstage_b_ = 0;
        {  // [q4-two-small-r2fix] (review N2) a released TP rank (nothing keeps the worker): the events of alloc_state /
           // alloc_staging / ec_init (one per expert-cache slot included: thousands per load), kept by a failed load before
           // (the device is idle: synchronized above, graphs dropped)
            auto ev = [](cudaEvent_t& e) {
                if (e && cudaEventDestroy(e) != cudaSuccess) (void)cudaGetLastError();
                e = nullptr;
            };
            for (EcSlot& sl : ec_slots_) ev(sl.ev);
            ec_slots_.clear();
            ec_slot_of_.clear();
            ev(hev_fork_), ev(hev_join_), ev(evs_), ev(evm_), ev(pfe0_), ev(pfe1_), ev(pfq0_), ev(pfq1_), ev(ec_evt_), ev(xcf_);
            for (auto& e : hev_in_) ev(e);
            for (auto& e : evp_) ev(e);
            for (auto& e : evd_) ev(e);
            for (auto& e : acke_) ev(e);
            for (auto& p2 : evr_) for (auto& e : p2) ev(e);
            for (auto& e : elce_) ev(e);
            for (auto& e : pfs_cp_) ev(e);
            for (auto& e : pfs_used_) ev(e);
            for (auto& e : xce_) ev(e);
        }
        // (review N2) the debug words' mapped host memory (FLASH_NF_*, FLASH_DBG_XQCHK)
        for (void** q : {(void**)&nfl_h_, (void**)&nfs_h_, (void**)&xqrec_})
            if (*q) { cudaFreeHost(*q); *q = nullptr; }
        nfl_d_ = nullptr;
        nfs_d_ = nullptr;
        // [q4-two-small-r2] the decode exchanges through host memory (comm_.dhost, two cards): their host slots and their device
        // pull slots live outside allocs_ (free_dhost frees them while serving). A failed load left them behind: 132 MB of
        // VRAM per card and retry (2 x 8 GB, measured), so every retry started with less than the one before
        for (void* q : {(void*)xrecvH_, (void*)xqrecvH_, (void*)xirecvH_, (void*)xflagsH_, (void*)xqflagsH_, (void*)xiflagsH_})
            if (q) comm_host_free(q);
        xrecvH_ = xqrecvH_ = xirecvH_ = nullptr;
        xflagsH_ = xqflagsH_ = xiflagsH_ = nullptr;
        for (void* q : {(void*)xrecvdH_, (void*)xqrecvdH_, (void*)xflagdH_, (void*)xqflagdH_, (void*)xiflagdH_, (void*)xpcntH_})
            if (q) (void)cudaFree(q);
        xrecvdH_ = xqrecvdH_ = nullptr;
        xflagdH_ = xqflagdH_ = xiflagdH_ = xpcntH_ = nullptr;
        if (!comm_.p2p && p_.ngpu > 1)  // (palloc without peer access: the QSA exchanges' receive slots in mapped pinned host memory)
            for (void** q : {(void**)&xrecv_, (void**)&xflags_, (void**)&xqrecv_, (void**)&xqflags_, (void**)&xirecv_, (void**)&xiflags_}) {
                mapped_free(*q);
                *q = nullptr;
            }
        {  // (review L9) out of the card's GEMM-hook list (the object itself stays: no destructor runs on a half-loaded worker;
           // what it keeps is its host-side bookkeeping, a few MB per retry, at most 8)
            std::lock_guard<std::mutex> lk(gemm_hook_mu());
            auto& v = gemm_hook_card()[dev_];
            v.erase(std::remove(v.begin(), v.end(), this), v.end());
        }
        host_bytes_ = 0;
        if (dev_first_) {  // (the next worker on this card is its first again: watchdog identity, GEMM hook)
            std::lock_guard<std::mutex> lk(card_workers_mu());
            std::vector<int>& v = card_workers();
            if (auto it = std::find(v.begin(), v.end(), dev_); it != v.end()) v.erase(it);
        }
        if (hb && p_.rank == 0) fprintf(stderr, "[flash] GPU%d: %.2f GB of pinned host memory of the failed load given back\n", dev_, hb / 1e9);
    }
    g_s1.release();  // (this thread's load scratch: the load threw before its own release)
    g_s2.release();
    g_s3.release();
    g_hs.release();
    (void)cudaGetLastError();
    wbytes_ = 0;
    return had;
}

int Worker::ec_add_free(const char* why) {
    if (!ec_on_ || !ec_n_ || p_.pp()) return 0;
    CUDA_CHECK(cudaSetDevice(dev_));
    int unc = 0;  // cold groups without a device copy now
    for (int ci = 0; ci < ec_n_; ci++) unc += ec_slot_of_[ci] < 0 && !ec_pend_[ci];
    const long long fr = (long long)free_bytes(), margin = (long long)(load_margin().total_mb * 1048576.0);
    const long long avail = (long long)((double)(fr - margin) * card_share_);
    // (review M3b: capped by every cold group, not by those uncached now: the KV-tail slots a growing context takes back
    // hand their groups to the empty fx slots through the admissions, so this VRAM is not idle in a long conversation)
    const long long want = std::min<long long>(avail > 0 ? avail / (long long)GRP_BYTES : 0, ec_n_);
    std::vector<char*> addrs;
    const long long piece = std::max<long long>(1, (256LL << 20) / (long long)GRP_BYTES);  // (pieces: no single huge block needed)
    while ((long long)addrs.size() < want) {
        const long long n = std::min<long long>(piece, want - (long long)addrs.size());
        char* q = (char*)dalloc_try((size_t)n * GRP_BYTES);
        if (!q) break;
        fx_pieces_.push_back({q, (int)n, (int)(ec_slots_.size() + addrs.size()), true});
        lend_own_.push_back({(uintptr_t)q, 0});  // (review L6, FLASH_LEND_CHECK: the whole block is lent to the cache)
        for (long long i = 0; i < n; i++) addrs.push_back(q + (size_t)i * GRP_BYTES);
    }
    std::vector<int> cand;
    for (int ci = 0; ci < ec_n_; ci++)
        if (ec_slot_of_[ci] < 0 && !ec_pend_[ci]) cand.push_back(ci);
    const size_t k = std::min(cand.size(), addrs.size());
    std::partial_sort(cand.begin(), cand.begin() + k, cand.end(), [&](int a2, int b2) { return ec_ls_[a2] > ec_ls_[b2]; });
    for (size_t i = 0; i < addrs.size(); i++) {
        EcSlot sl;
        sl.addr = addrs[i];
        sl.off = (size_t)-1 >> 1;  // (never under KV rows: the frozen-calibration and KV-bound checks skip it)
        sl.ci = -1;
        sl.live = true;
        sl.fx = true;
        CUDA_CHECK(cudaEventCreateWithFlags(&sl.ev, cudaEventDisableTiming));
        if (i < k && ec_src_copy(sl.addr, cand[i], ec_cs_, false)) {  // ([disk-tier-r3] only groups in RAM)
            sl.ci = cand[i];
            ec_slot_of_[sl.ci] = (int)ec_slots_.size();
            auto dl = dt_lock();
            ec_tab_h_[sl.ci] = (uintptr_t)sl.addr;
        }
        ec_slots_.push_back(sl);
    }
    if (!addrs.empty()) {
        dt_pin_commit(ec_cs_);
        CUDA_CHECK(cudaStreamSynchronize(ec_cs_));
        CUDA_CHECK(cudaMemcpy(ec_tab_d_, ec_tab_h_, (size_t)ec_n_ * sizeof(uintptr_t), cudaMemcpyHostToDevice));
        ec_st_.slots = ec_slots_.size();
        // (review M3a: the VRAM-pressure check runs for the fx pieces even without resident chunks; FLASH_VRAM_ADAPT=0: off)
        if (env_int("FLASH_VRAM_ADAPT", 1)) vadapt_ = true;
    }
    fprintf(stderr, "[flash] GPU%d %s: %.2f GB free above the %.0f MB load margin -> %zu dedicated expert-cache slots (%.2f GB, "
            "%zu filled now, the rest as the cache admits; given back first under VRAM pressure), %d of %d cold groups still "
            "read from host memory\n", dev_, why, std::max(0LL, fr - margin) / 1e9, margin / 1048576.0, addrs.size(),
            addrs.size() * (double)GRP_BYTES / 1e9, k, unc - (int)k, ec_n_);
    return (int)addrs.size();
}

size_t Worker::idle_bytes() const {
    const long long fr = (long long)free_bytes(), margin = (long long)(load_margin().total_mb * 1048576.0);
    return fr > margin ? (size_t)((double)(fr - margin) * card_share_) : 0;
}

int Worker::ec_uncached() const {
    if ((int)ec_slot_of_.size() < ec_n_ || (int)ec_pend_.size() < ec_n_) return ec_n_;  // (no cache built: all host-read)
    int unc = 0;
    for (int ci = 0; ci < ec_n_; ci++) unc += ec_slot_of_[ci] < 0 && !ec_pend_[ci];
    return unc;
}

// [q4-i59 M3a] VRAM pressure: the fx pieces go back before any resident chunk moves (they hold colder groups, and freeing
// them costs no copy). Their groups are read from the host copy again (table entry | 1, as an evicted slot), the table
// update is ordered on the work stream and every stream of this worker drains before the memory is freed (kernels in
// flight may read a slot). Called from vram_tick only, i.e. at ec_tick's start between launches (no launch is being
// assembled with slot addresses), never inside a capture. The newest pieces first; returns the bytes freed
size_t Worker::ec_fx_shed(size_t need) {
    if (need == 0 || fx_pieces_.empty() || !st_) return 0;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st_, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) { (void)cudaGetLastError(); return 0; }
    std::vector<size_t> pick;
    size_t tot = 0;
    for (size_t i = fx_pieces_.size(); i-- > 0 && tot < need;)
        if (fx_pieces_[i].held) { pick.push_back(i); tot += (size_t)fx_pieces_[i].n * GRP_BYTES; }
    if (pick.empty() || !vmove_begin()) return 0;  // (mode A: a prompt in the pipeline: later)
    CUDA_CHECK(cudaSetDevice(dev_));
    int out = 0;
    for (size_t i : pick)
        for (int s2 = fx_pieces_[i].s0; s2 < fx_pieces_[i].s0 + fx_pieces_[i].n; s2++) {
            EcSlot& sl = ec_slots_[s2];
            if (sl.ci >= 0) {
                ec_pend_[sl.ci] = 0;  // (a copy in flight into it: drained below before the free)
                ec_revert(sl.ci);
                ec_slot_of_[sl.ci] = -1;
                sl.ci = -1;
                out++;
            }
            sl.live = false;
        }
    CUDA_CHECK(cudaMemcpyAsync(ec_tab_d_, ec_tab_h_, (size_t)ec_n_ * sizeof(uintptr_t), cudaMemcpyHostToDevice, st_));
    ec_dirty_ = false;
    vram_quiesce();
    const double f0 = free_bytes() / 1048576.0;
    size_t freed = 0;
    for (size_t i : pick) {
        FxPiece& pc = fx_pieces_[i];
        const size_t b = (size_t)pc.n * GRP_BYTES;
        CUDA_CHECK(cudaFree(pc.base));
        for (size_t j = 0; j < allocs_.size(); j++)
            if (allocs_[j].first == pc.base) { allocs_.erase(allocs_.begin() + j); break; }
        for (size_t j = 0; j < lend_own_.size(); j++)
            if (lend_own_[j].first == (uintptr_t)pc.base) { lend_own_.erase(lend_own_.begin() + j); break; }
        wbytes_ -= b;
        fx_off_bytes_ += b;
        pc.held = false;
        pc.base = nullptr;
        freed += b;
    }
    vmove_end();
    fprintf(stderr, "[flash] GPU%d VRAM pressure: %.0f MB free, %.0f MB of dedicated expert-cache slots given back first (%d groups "
            "read from host memory again; %.0f MB of them given back now), %.0f MB free after\n", dev_, f0, freed / 1048576.0, out,
            fx_off_bytes_ / 1048576.0, free_bytes() / 1048576.0);
    return freed;
}

// [q4-i59 M3a] the way back (vram_regrow, after every resident chunk is back): the oldest given-back piece allocated again
// if it fits in max_bytes; its slots come back empty and live, the admissions refill them
size_t Worker::ec_fx_regrow(size_t max_bytes) {
    if (!fx_off_bytes_ || !st_) return 0;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st_, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) { (void)cudaGetLastError(); return 0; }
    for (FxPiece& pc : fx_pieces_) {
        if (pc.held) continue;
        const size_t b = (size_t)pc.n * GRP_BYTES;
        if (b > max_bytes) return 0;
        CUDA_CHECK(cudaSetDevice(dev_));
        char* q = (char*)dalloc_try(b);
        if (!q) return 0;
        pc.base = q;
        pc.held = true;
        lend_own_.push_back({(uintptr_t)q, 0});
        for (int i = 0; i < pc.n; i++) {
            EcSlot& sl = ec_slots_[pc.s0 + i];
            sl.addr = q + (size_t)i * GRP_BYTES;
            sl.ci = -1;
            sl.live = true;
        }
        fx_off_bytes_ -= b;
        fprintf(stderr, "[flash] GPU%d VRAM free again: %.0f MB of dedicated expert-cache slots back (empty, refilled as the cache "
                "admits; %.0f MB still given back), %.0f MB free\n", dev_, b / 1048576.0, fx_off_bytes_ / 1048576.0, free_bytes() / 1048576.0);
        return b;
    }
    return 0;
}

// touches of the last launch -> statistics, access counts, copy candidates are collected by ec_tick
void Worker::ec_freeze(bool on) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    if (ec_n_) memset(ec_touch_h_, 0, ec_n_);
    ec_kind_ = -1;
    ec_frozen_ = on;
    if (on) return;
    // KV in RAM: the calibration's block cache sat on frozen expert slots, which are restored below: drop its entries
    // (the next tick sizes it again; review qfn_fix136 M3)
    if (kvs_ && ec_n_ && ec_on_) kvs_set_pe(0);  // (without the expert cache the block cache keeps all P blocks)
    // the slots the frozen launches' KV rows went over (ec_tick): their groups back from the host copy, the cache as before
    bool any = false;
    for (auto& sl : ec_slots_)
        if (sl.fz) {
            sl.fz = false;
            // ([disk-tier-r3] from its RAM slot; [disk-tier-r23fix] review N6: a group no longer in RAM leaves the slot empty, the
            // admissions refill it, instead of a synchronous single-group disk read)
            if (!ec_src_copy(sl.addr, sl.ci, ec_cs_, false)) {
                if (ec_slot_of_[sl.ci] >= 0 && &ec_slots_[ec_slot_of_[sl.ci]] == &sl) ec_slot_of_[sl.ci] = -1;
                sl.ci = -1;
                continue;
            }
            auto dl = dt_lock();
            ec_tab_h_[sl.ci] = (uintptr_t)sl.addr;
            any = true;
        }
    if (!any) return;
    dt_pin_commit(ec_cs_);
    CUDA_CHECK(cudaStreamSynchronize(ec_cs_));
    CUDA_CHECK(cudaMemcpy(ec_tab_d_, ec_tab_h_, (size_t)ec_n_ * sizeof(uintptr_t), cudaMemcpyHostToDevice));
}
static double ht_now() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static bool ht_on() { static const bool on = env_int("FLASH_HOSTT", 0); return on; }
static const bool g_ec_lstat = env_int("FLASH_JOBSTAT", 0) != 0;
void Worker::ec_collect() {
    if (!ec_n_ || ec_kind_ < 0 || ec_frozen_) return;
    const bool dtk = dt_ && ec_kind_ == 0;  // [disk-tier-r3] decode's uses: the RAM tier's LRU order (review N7: the touched keys)
    if (dtk) dt_tk_.clear();
    long long t = 0, ms = 0;
    for (int ci = 0; ci < ec_n_; ci++) {
        if (!ec_touch_h_[ci]) continue;
        ec_touch_h_[ci] = 0;
        t++;
        if (dtk) {
            const int key = dt_key(ci);
            if (dt_tk_.empty() || dt_tk_.back() != key) dt_tk_.push_back(key);
        }
        if (ec_tab_h_[ci] & 1) ms++;
        if (g_ec_lstat && (ec_tab_h_[ci] & 1) && ec_kind_ == 0) {  // debug FLASH_JOBSTAT: misses per layer
            if (ec_lmiss_.empty()) { ec_lmiss_.assign(LAYERS, 0); for (int li = 0; li < LAYERS; li++) ec_lof_.push_back(L_[li].coff); }
            const int li = (int)(std::upper_bound(ec_lof_.begin(), ec_lof_.end(), ci) - ec_lof_.begin()) - 1;
            if (li >= 0 && li < LAYERS) ec_lmiss_[li]++;
        }
        // decayed count += 1 at the launch's time; decode launches only (a prefill batch touches nearly every group:
        // no frequency information, it would flatten the counts)
        if (ec_kind_ == 0) {
            const double cur = ec_ls_[ci] > -1e299 ? std::exp(ec_ls_[ci] + ec_now_ * ec_logd_) : 0.0;
            ec_ls_[ci] = std::log(cur + 1.0) - ec_now_ * ec_logd_;
        }
        if ((ec_tab_h_[ci] & 1) && ec_on_ && !ec_pend_[ci] && ec_slot_of_[ci] < 0) ec_cand_.push_back(ci);
    }
    if (ec_kind_ == 0) {
        if (dtk) dt_touch(dt_tk_);
        ec_st_.dec_steps++;
        ec_st_.dec_touch += t;
        ec_st_.dec_miss += ms;
        ec_st_.step_miss.push_back((unsigned short)std::min<long long>(ms, 65535));
    } else {
        ec_st_.pf_calls++;
        ec_st_.pf_touch += t;
        ec_st_.pf_miss += ms;
    }
    ec_kind_ = -1;
}

// (staging skip, pfs_plan: the cache slots a staged batch reads keep their groups until the next tick, because every
// copy into a slot is issued here or by ec_admit_late (batched steps, after their launch), on ec_cs_ behind an event
// recorded on st_, and the batch ends with a sync of st_)
// [qfn2-ecdecay-p2p] Linux: the Windows constants (decay 0.99 per launch, up to 128 admissions per batched launch) where at
// least a third of the routed groups are host-backed on the rank with the largest share (review L1: all ranks the same):
// QFN 2 cards with P2P 52 %: c=4 52.4 -> 43.5 ms/step, c=8 97.9 -> 90.5, c=16 100.5 -> 94.9, c=1 code +2 %, narrative
// +2.6 %, md5 equal; 3 cards (18 %) keep 0.999 / the single-sequence cap (forced there: c=4 15.51 -> 15.57). Env wins.
void Worker::ec_rule_apply() {
    ec_rule_done_ = true;
    if (!ec_rule_ || !ec_on_ || ec_cold_pm_max().load() < 334) return;
    // [qfn2-pf-p1] default on (user 12-14; FLASH_EC_PF=0 off) on TP / no-P2P layouts of the QFN build (review M5: not PP stages, not the Qwen4 build). Note:
    // a 3-card start whose host-backed share passes 1/3 (very long contexts) takes the rule and the prefetch too
#ifndef QE_Q35
    if (env_int("FLASH_EC_PF", 1) && !views() && ec_tab_d_ && !dt_ && !p_.pp()) epf_on_ = epf_alloc();
#else
    if (env_int("FLASH_EC_PF", 0)) fprintf(stderr, "[flash] FLASH_EC_PF ignored: the expert prefetch is a Flash-Next measurement\n");
#endif
    if (!env_set("FLASH_EC_DECAY")) {
        // the prior seeds (ec_init: log(3 p / (1 - decay)), steady-state counts) rescaled to the new decay, as if ec_init
        // had used it (before any tick: every live score is still a seed)
        const double d1 = 0.99;
        ec_seed::rescale(ec_ls_, std::exp(ec_logd_), d1);  // (ec_seed.h; tests/ec_seed_unit.cpp)
        ec_logd_ = std::log(d1);
    }
    if (!env_set("FLASH_EC_COPIES_B") && !env_set("FLASH_EC_COPIES")) ec_maxcopy_b_ = 128;
    fprintf(stderr, "[flash] GPU%d rank %d: %d of %zu routed groups host-backed (largest share over the ranks %.1f %% >= 1/3): "
            "expert cache decay %.3f per launch, up to %d admissions per batched launch (FLASH_EC_DECAY / FLASH_EC_COPIES_B "
            "override)\n", dev_, p_.rank, ec_n_, ec_ngrp_, ec_cold_pm_max().load() / 10.0, std::exp(ec_logd_), ec_maxcopy_b_);
}

void Worker::ec_tick(int ctx_end, int kind, bool adm) {
    // (FLASH_HOSTT: only spec_launch's ticks, counted when they run to the end: qfn_redund review L4)
    const bool ht = ht_on() && p_.rank == 0 && kind == 0 && ht_spec_;
    double h0 = ht ? ht_now() : 0;
    auto hmark = [&](int i) { if (ht) { const double t = ht_now(); ht_e_[i] += t - h0; h0 = t; } };
    if (lend_arr_) lend_note((long long)ctx_end + ctx_off_);
    if (vready_) vram_tick();
    if (kvs_ && kvh_lazy_)  // KV in RAM: the host rows of every position in use pinned before the launch
        kv_host_ensure((int)((std::max<long long>(ctx_end + ctx_off_, kv_top_) + p_.period - 1) / p_.period), true);
    if (!ec_n_) return;
    if (!ec_rule_done_) ec_rule_apply();
    if (ec_frozen_) {  // (decode calibration) nothing learned; slots under this launch's KV rows read the host copy (ec_freeze restores them)
        memset(ec_touch_h_, 0, ec_n_);
        ec_kind_ = -1;
        static const int fmargin = env_int("FLASH_EC_MARGIN", 256);  // rows, as below
        const long long c = (long long)std::max<long long>(ctx_end + ctx_off_, kv_top_);
        const long long r = std::min<long long>(kvs_ ? rows_ : srows_, (c + p_.period - 1) / p_.period * p_.own + fmargin);
        // KV in RAM: the block cache in use for these rows, as the tick below sets it, so the calibration times the
        // decode step serving runs (before, Pe stayed 0: every KV read from host rows; ec_freeze review 1)
        if (kvs_) kvs_set_pe((int)(std::min<long long>((long long)kvs_P_ * IDX_R, (r + IDX_R - 1) / IDX_R * IDX_R) / IDX_R));
        const size_t kb = (size_t)r * NKV * kv_hb(), ib = (size_t)((r + IDX_R - 1) / IDX_R) * IDX_HD * 2;
        bool ch = false;
        for (auto& sl : ec_slots_)
            if (!sl.bt && sl.ss < 0 && !sl.fz && sl.ci >= 0 && sl.off < (sl.ik ? ib : kb)) {
                sl.fz = true;
                ec_revert(sl.ci);
                ch = true;
            }
        if (ch) CUDA_CHECK(cudaMemcpyAsync(ec_tab_d_, ec_tab_h_, (size_t)ec_n_ * sizeof(uintptr_t), cudaMemcpyHostToDevice, st_));
        return;
    }
    hmark(0);
    const int own_end = ctx_end;  // this launch's context (relative to its region)
    ctx_end = (int)std::max<long long>(ctx_end + ctx_off_, kv_top_);  // sequence slots: the region's offset, all regions
    ec_collect();
    hmark(1);
    ec_kind_ = kind;
    if (!ec_on_) return;
    if (kind == 0) ec_now_++;  // the clock of the decayed counts: decode launches
    if ((++ec_pub_n_ & 63) == 1) {  // (published for the idle reclaim on another thread)
        int live = 0, nss = 0;
        for (auto& sl : ec_slots_) { live += sl.live; nss += (sl.ss >= 0 || sl.fx) && !sl.live; }  // ([q4-i59] given-back fx too)
        ec_live_pub_.store(live);
        // (cold groups fewer than slots, larger cards: what can ever be live is the demand, else "short" was false pressure, review Low 3)
        // ([qfn-bdec-lend] review M1: the state blocks of slots that hold a conversation can never be live: not counted)
        ec_cap_pub_.store((int)std::min<long long>((long long)ec_slots_.size() - nss, cold_bytes() / (long long)GRP_BYTES));
        // [i86-vision-decode] what the cache lacks with every state block lent (given-back fx pieces do not count), and one
        // sequence slot's share of the state-block slots: the idle reclaim weighs idle conversations' blocks with them
        int nfx = 0, nssb = 0, nkv = 0;
        // ([dyn-slots-r1fix] review L3: nkv = cache slots that live KV rows cover now, never live while the context holds them;
        // [dyn-slots-r2fix] review L1: not the big-batch tails (bt) or KV tails (al while al_taken_: all of them lie above the
        // KV rows then) lent to a prefill: they come back when it ends)
        int nun = 0;  // ([dyn-slots-r3] cache slots in unbacked lazy blocks: not lendable until their slot is first used)
        for (auto& sl : ec_slots_) { nfx += sl.fx && !sl.live; nssb += sl.ss >= 0; nkv += !sl.live && sl.ss < 0 && !sl.fx && !sl.bt && !(sl.al && al_taken_); nun += sl.ss >= 0 && !ss_backed(sl.ss); }
        ec_short_pub_.store((int)std::max<long long>(0, cold_bytes() / (long long)GRP_BYTES - ((long long)ec_slots_.size() - nfx - nun)));
        ec_ss_per_pub_.store(ss_on_ && !ss_regs_.empty() ? (nssb + (int)ss_regs_.size() - 1) / (int)ss_regs_.size() : 0);  // ([fix201-ssreclaim] review L3: rounded up)
        ec_spare_pub_.store(((long long)ec_slots_.size() - nfx - nkv - nun) - cold_bytes() / (long long)GRP_BYTES);  // [dyn-slots-r0]
        if (ss_on_) {
            int res[64] = {};
            for (auto& sl : ec_slots_)
                if (sl.ss >= 0 && sl.ss < 64 && sl.live && sl.ci >= 0) res[sl.ss]++;
            for (int s = 0; s < 64 && s < (int)ss_regs_.size(); s++) ss_res_pub_[s].store(res[s], std::memory_order_relaxed);
        }
    }
    // copies that landed: switch the table entries to the device slots
    for (auto& sl : ec_slots_)
        if (sl.ci >= 0 && ec_pend_[sl.ci] && cudaEventQuery(sl.ev) == cudaSuccess) {
            ec_pend_[sl.ci] = 0;
            {
                auto dl = dt_lock();  // ([disk-tier-r23fix] review L6)
                ec_tab_h_[sl.ci] = (uintptr_t)sl.addr;
            }
            ec_dirty_ = true;
        }
    hmark(2);
    // KV pool first: slots overlapping the rows of positions < ctx_end (+ margin) go back to the pool
    static const int margin = env_int("FLASH_EC_MARGIN", 256);  // rows
    // FLASH_EC_RESERVE=n: keep the slots of an n-token context reserved (measurement: the cache capacity of a long
    // context with a short prompt)
    static const long long reserve = env_ll("FLASH_EC_RESERVE", 0);
    const long long c = std::max<long long>(ctx_end, reserve);  // [q4-d3-nan] no max_ctx_ clamp (pool positions; see kv_bound_rows)
    long long rws = std::min<long long>(kvs_ ? rows_ : srows_, (c + p_.period - 1) / p_.period * p_.own + margin);
    size_t ibound = 0;
    if (kvs_) {  // streaming: the block cache grows with the contexts up to its P blocks, the expert cache keeps the rest
        ibound = (size_t)((rws + IDX_R - 1) / IDX_R) * IDX_HD * 2;  // indexer keys of every row in use (by pool row: all regions)
        // the block cache (fully associative) only needs entries for the active contexts (kv_act_): an idle region's
        // blocks need none
        if (kv_act_ >= 0) {
            const long long ca = std::max<long long>(std::max<long long>(kv_act_, own_end), reserve);
            rws = std::min(rws, std::min<long long>(rows_, (ca + p_.period - 1) / p_.period * p_.own + margin));
        }
        rws = std::min<long long>((long long)kvs_P_ * IDX_R, (rws + IDX_R - 1) / IDX_R * IDX_R);
        kvs_set_pe((int)(rws / IDX_R));
    }
    const size_t bound = (size_t)rws * NKV * kv_hb();
    std::vector<int> killed;
    std::vector<std::pair<int, int>> copies;  // (slot, group)
    // (the bound slot's storage is written back by ws_save: never lent while bound)
    // ([dyn-slots-r3] an unbacked lazy block is never lent: no memory behind its cache slots)
    // ([dyn-slots-r3fix] nor a block in host memory, ss_map_host: cache slots there would be slower than the host copy's zero-copy)
    const unsigned long long ssw = ss_on_ ? ss_want_.load() & ~(1ull << cur_slot_) & ss_mapped_.load() & ~ss_host_ : 0ull;
    static const bool reseed_on = env_int("FLASH_EC_RESEED", 1) != 0;
    const bool reseed = reseed_on && lend_rows_ > 0;  // (Qwen4 one-rank chunk-buffer lending only)
    std::vector<int> seed_slots;
    if (bound != ec_bound_ || ibound != ec_ibound_ || bt_want_ != bt_taken_ || al_want_ != al_taken_ || (ss_on_ && ssw != ss_taken_)) {
        CHECK(!al_want_ || bound <= al_off_, "flash: big batch on the KV tails with the KV rows in use past them (%zu > %zu)", bound, al_off_);
        for (int s2 = 0; s2 < (int)ec_slots_.size(); s2++) {
            EcSlot& sl = ec_slots_[s2];
            if (sl.fx) continue;  // [q4-i59] (no KV under it: live unless its piece was given back, ec_fx_shed / ec_fx_regrow)
            const bool kvlive = sl.off >= (sl.ik ? ibound : bound);
            const bool live = sl.ss >= 0 ? ((ssw >> sl.ss) & 1) != 0 : sl.bt ? !bt_want_ : kvlive && !(sl.al && al_want_);
            // lent to a big batch (bt, or a KV tail the KV does not use): no zeroing, its group comes back after it
            const bool lend = sl.ss < 0 && (sl.bt || (sl.al && al_want_ && kvlive));
            if (sl.live && !live) {
                if (lend) sl.prev = sl.ci;
                if (sl.ci >= 0) {
                    if (ec_pend_[sl.ci]) { CUDA_CHECK(cudaStreamWaitEvent(st_, sl.ev, 0)); ec_pend_[sl.ci] = 0; ec_st_.ev_kv_pend++; }
                    ec_revert(sl.ci);
                    ec_slot_of_[sl.ci] = -1;
                    sl.ci = -1;
                    ec_dirty_ = true;
                    ec_st_.ev_kv++;
                }
                // (a borrowed tail is overwritten by the batch: no zeroing; a state block is zeroed whole by ss_claim, its
                // slot's state must not be touched here: review L4)
                if (!lend && sl.ss < 0) killed.push_back(s2);
            } else if (!sl.live && live) {
                ec_st_.revived++;
                // a borrowed tail comes back: its groups are copied in again right away (the cache as before the batch)
                if ((sl.bt || sl.al) && sl.prev >= 0 && ec_slot_of_[sl.prev] < 0 && !ec_pend_[sl.prev]) {
                    sl.ci = sl.prev;
                    ec_slot_of_[sl.ci] = s2;
                    ec_pend_[sl.ci] = 1;
                    copies.push_back({s2, sl.ci});
                } else if (sl.bt && sl.ci < 0 && reseed) {
                    seed_slots.push_back(s2);
                }
                sl.prev = -1;
            }
            sl.live = live;
        }
        // [q4pf-pfm-lend] re-seed: lent slots that come back empty take the hottest host-backed groups (decayed count,
        // seeded from the router prior), so the chunk buffers lent between prefills hold experts again for decode
        if (!seed_slots.empty()) {
            std::vector<int> cand;
            for (int ci = 0; ci < (int)ec_slot_of_.size(); ci++)
                if (ec_slot_of_[ci] < 0 && !ec_pend_[ci]) cand.push_back(ci);
            const size_t k = std::min(cand.size(), seed_slots.size());
            std::partial_sort(cand.begin(), cand.begin() + k, cand.end(), [&](int a2, int b2) { return ec_ls_[a2] > ec_ls_[b2]; });
            for (size_t i = 0; i < k; i++) {
                EcSlot& sl = ec_slots_[seed_slots[i]];
                sl.ci = cand[i];
                ec_slot_of_[sl.ci] = seed_slots[i];
                ec_pend_[sl.ci] = 1;
                copies.push_back({seed_slots[i], sl.ci});
            }
            ec_st_.reseeded += k;
        }
        ec_bound_ = bound;
        ec_ibound_ = ibound;
        bt_taken_ = bt_want_;
        al_taken_ = al_want_;
        ss_taken_ = ssw;
    }
    hmark(3);
    if (adm) {
        const size_t nrest = copies.size();
        ec_admissions(copies, nrest);
    }
    hmark(4);
    ec_issue(killed, copies);
    hmark(6);
    if (ht) ht_en_++;
}

void Worker::ec_admissions(std::vector<std::pair<int, int>>& copies, size_t nrest, int cap) {
    const int maxcopy = cap >= 0 ? cap : ec_maxcopy_;
    // admissions: candidates by decayed count (desc), into free live slots, then over the coldest residents
    if (!ec_cand_.empty() && maxcopy > 0) {
        std::sort(ec_cand_.begin(), ec_cand_.end(), [&](int a, int b) { return ec_ls_[a] > ec_ls_[b]; });
        std::vector<int>& fr = ec_fr_;
        std::vector<int>& vic = ec_vic_;
        fr.clear();
        vic.clear();
        // FLASH_EC_LOWFIRST=1: stress test, free slots lowest offset first (the next ones a growing context reclaims)
        static const bool lowfirst = env_int("FLASH_EC_LOWFIRST", 0);
        // [qfn-hostgap] one pass that keeps only what the loop below can use: at most `need` free slots (the lowest
        // indices, as the full list's front) and the `need` coldest residents (bounded max-heap on the decayed count,
        // then ascending), instead of every slot in two lists + a partial sort (35 us of the c=1 host turnaround).
        // FLASH_EC_SCAN_FULL=1: the old full lists
        static const bool full = env_int("FLASH_EC_SCAN_FULL", 0);
        const size_t need = std::min<size_t>(ec_cand_.size(), (size_t)maxcopy);
        bool vsorted = false;
        if (full || lowfirst) {
            for (int s2 = 0; s2 < (int)ec_slots_.size(); s2++) {
                const EcSlot& sl = ec_slots_[s2];
                if (!sl.live) continue;
                if (sl.ci < 0) fr.push_back(s2);
                else if (!ec_pend_[sl.ci]) vic.push_back(s2);
            }
            if (lowfirst) std::reverse(fr.begin(), fr.end());
        } else {
            auto& vh = ec_vh_;
            vh.clear();
            for (int s2 = 0; s2 < (int)ec_slots_.size(); s2++) {
                const EcSlot& sl = ec_slots_[s2];
                if (!sl.live) continue;
                if (sl.ci < 0) {
                    if (fr.size() < need) fr.push_back(s2);
                    if (fr.size() >= need) break;  // every candidate gets a free slot: no victim is read (review L1)
                } else if (!ec_pend_[sl.ci]) {
                    const double ls = ec_ls_[sl.ci];
                    if (vh.size() < need) {
                        vh.push_back({ls, s2});
                        std::push_heap(vh.begin(), vh.end());
                    } else if (ls < vh.front().first) {
                        std::pop_heap(vh.begin(), vh.end());
                        vh.back() = {ls, s2};
                        std::push_heap(vh.begin(), vh.end());
                    }
                }
            }
            std::sort_heap(vh.begin(), vh.end());  // ascending decayed count
            for (auto& pr : vh) vic.push_back(pr.second);
            vsorted = true;
        }
        size_t fi = 0, vi = 0;
        for (int ci : ec_cand_) {
            if ((int)(copies.size() - nrest) >= maxcopy) break;
            if (ec_slot_of_[ci] >= 0 || ec_pend_[ci]) continue;  // (review M2: revived this tick, or a copy in flight)
            int s2 = -1;
            if (fi < fr.size()) {
                s2 = fr[fi++];
            } else {
                if (!vsorted) {
                    const size_t k = std::min<size_t>(vic.size(), maxcopy);
                    std::partial_sort(vic.begin(), vic.begin() + k, vic.end(),
                                      [&](int a, int b) { return ec_ls_[ec_slots_[a].ci] < ec_ls_[ec_slots_[b].ci]; });
                    vsorted = true;
                }
                if (vi >= vic.size()) break;
                const int v = ec_slots_[vic[vi]].ci;
                const double sv = ec_ls_[v] > -1e299 ? std::exp(ec_ls_[v] + ec_now_ * ec_logd_) : 0.0;
                const double sc = std::exp(ec_ls_[ci] + ec_now_ * ec_logd_);
                if (sc <= sv + ec_hyst_) break;  // candidates only get colder, victims only hotter
                s2 = vic[vi++];
                ec_revert(v);
                ec_slot_of_[v] = -1;
                ec_st_.ev_freq++;
                ec_dirty_ = true;
            }
            EcSlot& sl = ec_slots_[s2];
            sl.ci = ci;
            ec_slot_of_[ci] = s2;
            ec_pend_[ci] = 1;
            copies.push_back({s2, ci});
        }
    }
    ec_cand_.clear();
}
void Worker::ec_issue(const std::vector<int>& killed, const std::vector<std::pair<int, int>>& copies) {
    if (ec_dirty_) {
        CUDA_CHECK(cudaMemcpyAsync(ec_tab_d_, ec_tab_h_, (size_t)ec_n_ * sizeof(uintptr_t), cudaMemcpyHostToDevice, st_));
        ec_dirty_ = false;
    }
    for (int s2 : killed) CUDA_CHECK(cudaMemsetAsync(ec_slots_[s2].addr, 0, GRP_BYTES, st_));
    if (!copies.empty()) {
        // the copies start after everything queued so far on the work stream (readers of evicted slots, table update)
        CUDA_CHECK(cudaEventRecord(ec_evt_, st_));
        CUDA_CHECK(cudaStreamWaitEvent(ec_cs_, ec_evt_, 0));
        // FLASH_EC_DELAY=ns: stress test, the copies land late (slot reclaim / pointer switch vs in-flight copies)
        static const unsigned delay = (unsigned)env_int("FLASH_EC_DELAY", 0u);
        if (delay) k_spin<<<1, 1, 0, ec_cs_>>>(delay);
        for (auto& [s2, ci] : copies) {
            if (!ec_src_copy(ec_slots_[s2].addr, ci, ec_cs_, false)) {  // ([disk-tier-r3] its expert left RAM since: no admission)
                if (ec_slots_[s2].ci == ci) ec_slots_[s2].ci = -1;
                if (ec_slot_of_[ci] == s2) ec_slot_of_[ci] = -1;
                ec_pend_[ci] = 0;
                continue;
            }
            CUDA_CHECK(cudaEventRecord(ec_slots_[s2].ev, ec_cs_));
        }
        dt_pin_commit(ec_cs_);
        ec_st_.copies += copies.size();
    }
}
void Worker::ec_admit_late() {
    if (!ec_n_ || ec_frozen_ || !ec_on_) return;  // (as ec_tick: no admissions then)
    std::vector<std::pair<int, int>> copies;
    ec_admissions(copies, 0, ec_maxcopy_b_);  // (batched steps: their own copy cap)
    ec_issue({}, copies);
}

// [qfn-bdec-lend] slot s holds no conversation (FE: evicted / never used): its state block may hold expert groups (the
// next ec_tick makes its cache slots live). Its state is garbage from then on: every touch of the slot goes through
// ss_claim first.
void Worker::ss_release(int s) {
    if (!ss_on_ || s < 0 || s >= (int)ss_regs_.size()) return;
    ss_want_ |= 1ull << s;
}
// slot s is used (bound, reset, restored, stepped, its state read or written): its block back from the cache,
// synchronously and before any access: the cache slots out of the table (pending copies waited for), the table update
// and the zeroing of the whole block on the work stream, then a sync (callers write the state on other streams too)
void Worker::ss_claim(int s) {
    // [dyn-slots-r3] a lazy block is backed before its slot's first touch (the driver maps it on every rank in acquire_slot and
    // falls back to a reuse or a queue when it cannot); this is the last line for any other path
    // [dyn-slots-r3fix] (review L4) such a path is logged (it should not exist) and degrades: VRAM as in acquire_slot, else the
    // block in host memory (slower, never a fault). Only with neither device nor pinned host memory left does the process stop
    // (touching the unbacked range would fault)
    if (!ss_backed(s) && s < (int)ss_vr_.size()) {
        fprintf(stderr, "[flash] GPU%d: slot %d used before its lazy state block was backed (a path outside acquire_slot): backing it "
                "now\n", dev_, s);
        if (!ss_map(s) && !ss_map_host(s))
            CHECK(false, "flash: GPU%d: slot %d's state block could not be backed (no VRAM and no pinned host memory)", dev_, s);
    }
    if (!ss_on_ || s < 0 || s >= (int)ss_regs_.size()) return;
    const unsigned long long b = 1ull << s;
    ss_want_ &= ~b;
    if (!(ss_taken_ & b)) return;
    CUDA_CHECK(cudaSetDevice(dev_));
    const auto tc0 = std::chrono::steady_clock::now();  // [dyn-slots-r0] (the claim's cost: qe_slot_counters)
    const long long ev0 = ss_evicted_;
    // (launches still queued on st_ read the old table / slot bytes: the table update and the zeroing are queued after them)
    for (auto& sl : ec_slots_) {
        if (sl.ss != s || !sl.live) continue;
        if (sl.ci >= 0) {
            if (ec_pend_[sl.ci]) { CUDA_CHECK(cudaStreamWaitEvent(st_, sl.ev, 0)); ec_pend_[sl.ci] = 0; ec_st_.ev_kv_pend++; }
            ec_revert(sl.ci);
            ec_slot_of_[sl.ci] = -1;
            sl.ci = -1;
            ss_evicted_++;
        }
        sl.live = false;
    }
    ss_taken_ &= ~b;
    CUDA_CHECK(cudaMemcpyAsync(ec_tab_d_, ec_tab_h_, (size_t)ec_n_ * sizeof(uintptr_t), cudaMemcpyHostToDevice, st_));
    ec_dirty_ = false;
    CUDA_CHECK(cudaMemsetAsync(ss_regs_[s].first, 0, ss_regs_[s].second, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    ss_claims_++;
    const long long us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - tc0).count();
    ss_claim_n_.fetch_add(1, std::memory_order_relaxed);
    ss_claim_us_.fetch_add(us, std::memory_order_relaxed);
    if (us > ss_claim_max_us_.load(std::memory_order_relaxed)) ss_claim_max_us_.store(us, std::memory_order_relaxed);
    ss_claim_drop_.fetch_add(ss_evicted_ - ev0, std::memory_order_relaxed);
}

// [dyn-slots-r3] back slot s's lazy block: room from resident expert chunks first when the card has less free than the block plus
// the VRAM low mark (vram_reclaim: chunks to host; never dalloc, which would drop every cached graph), then its chunk mapped and
// zeroed on the work stream. false: no VRAM for it (nothing kept; the driver unmaps the ranks that did map, then reuses or queues).
// The driver asks every rank ss_can_back first (review M2), so a rank moves groups only when every rank can back the block.
// [dyn-slots-r3fix] (review M3) refused when the moves leave less free than the block plus half the low mark (else the map
// pushes the out-of-memory to the next graph / workspace allocation). Only the owning card maps it (review L1).
// FLASH_TEST_SLOT_MAP_FAIL=<rank> (test only): that rank's ss_can_back says no (before any move; review L8: the TP path where
// the other ranks would have moved groups). FLASH_TEST_SLOT_MAP_FAIL_LATE=<rank>: that rank refuses here, after its moves
bool Worker::ss_map(int s) {
    if (s < 0 || s >= (int)ss_vr_.size() || ss_backed(s) || ss_vr_[s].empty()) return true;
    CUDA_CHECK(cudaSetDevice(dev_));
    const auto t0 = std::chrono::steady_clock::now();
    qe_vmm::Range& r = ss_vr_[s];
    static const size_t low = (size_t)env_int("FLASH_VRAM_LOW_MB", 128) << 20;
    static const int test_late = env_int("FLASH_TEST_SLOT_MAP_FAIL_LATE", -1);
    size_t moved = 0;
    for (int i = 0; i < 4; i++) {  // (vram_reclaim moves in bounded steps)
        const size_t fr = free_bytes();
        if (fr >= r.total + low) break;
        const size_t m = vram_reclaim(r.total + low - fr, i ? nullptr : "a conversation slot's state block is backed");
        if (!m) break;
        moved += m;
    }
    ss_map_moved_.fetch_add((long long)moved, std::memory_order_relaxed);  // (counted refused or not: the moves happened)
    size_t add = 0;
    const size_t fr = free_bytes();
    const bool room = fr >= r.total + low / 2 && test_late != p_.rank;
    if (!room || !r.map_upto(r.total, st_, &add, false)) {
        r.release_above(0);
        (void)cudaGetLastError();
        fprintf(stderr, "[flash] GPU%d: slot %d's state block (%.0f MB) not backed: %.0f MB free after moving %.0f MB of expert groups%s\n", dev_, s,
                r.total / 1048576.0, free_bytes() / 1048576.0, moved / 1048576.0,
                test_late == p_.rank ? " (FLASH_TEST_SLOT_MAP_FAIL_LATE)" : !room ? " (below the block plus half the low mark)" : "");
        return false;
    }
    wbytes_ += add;
    ss_mapped_ |= 1ull << s;
    const long long us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
    ss_map_n_.fetch_add(1, std::memory_order_relaxed);
    ss_map_us_.fetch_add(us, std::memory_order_relaxed);
    return true;
}
// [dyn-slots-r3fix] (review M2) what vram_reclaim could move to host now: the device-resident chunks, as far as the host margin
// allows (vram_move keeps 2 GB of headroom), at most ss_map's 4 passes of FLASH_VRAM_STEP_MB; 0 where it would move nothing
size_t Worker::vram_movable() {
    if (!vadapt_ || g_vstate.load() != 0) return 0;
    if (vtid_.load() != std::thread::id{} && !vram_owner_here()) return 0;
    static const size_t step = std::max<size_t>(1, env_int("FLASH_VRAM_STEP_MB", 256)) << 20;
    size_t dev = 0;
    for (const auto& c : vch_) dev += c.host ? 0 : c.bytes;
    const size_t hr = qe_hostmem::headroom(true), keep = (size_t)2 << 30;
    return std::min({dev, hr > keep ? hr - keep : (size_t)0, 4 * step});
}
bool Worker::ss_can_back(int s) {
    if (s < 0 || s >= (int)ss_vr_.size() || ss_backed(s) || ss_vr_[s].empty()) return true;
    static const int test_fail = env_int("FLASH_TEST_SLOT_MAP_FAIL", -1);
    if (test_fail == p_.rank) return false;
    static const size_t low = (size_t)env_int("FLASH_VRAM_LOW_MB", 128) << 20;
    const size_t need = ss_vr_[s].total + low, fr = free_bytes();
    return fr >= need || fr + vram_movable() >= need;
}
// [dyn-slots-r3fix] (review L4) the block in pinned host memory on the card's NUMA node (the expert chunks' host side), mapped for
// this card only; false: the host has no room for it either (the host margin and 2 GB stay free, as vram_move)
bool Worker::ss_map_host(int s) {
    if (s < 0 || s >= (int)ss_vr_.size() || ss_backed(s) || ss_vr_[s].empty()) return true;
    CUDA_CHECK(cudaSetDevice(dev_));
    qe_vmm::Range& r = ss_vr_[s];
    if (qe_hostmem::headroom(true) < r.total + ((size_t)2 << 30)) return false;
    CUdevice cd;
    int numa = -1;
    if (cuDeviceGet(&cd, dev_) == CUDA_SUCCESS) cuDeviceGetAttribute(&numa, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, cd);
    if (!r.map_upto(r.total, st_, nullptr, false, numa < 0 ? 0 : numa)) {
        r.release_above(0);
        (void)cudaGetLastError();
        return false;
    }
    ss_mapped_ |= 1ull << s;
    ss_host_ |= 1ull << s;
    fprintf(stderr, "[flash] GPU%d: slot %d's state block (%.0f MB) is in host memory (no VRAM for it): that slot decodes slower\n", dev_, s,
            r.total / 1048576.0);
    return true;
}
// undo a map of a slot that was never used (another rank refused): out of the cache first if it was lent meanwhile
void Worker::ss_unmap(int s) {
    if (s < 0 || s >= (int)ss_vr_.size() || !ss_backed(s) || ss_vr_[s].empty()) return;
    CUDA_CHECK(cudaSetDevice(dev_));
    const unsigned long long b = 1ull << s;
    const bool want = (ss_want_.load() & b) != 0;
    if (ss_taken_ & b) ss_claim(s);  // (cache slots out of the table, pending copies waited for)
    if (want) ss_want_ |= b;
    CUDA_CHECK(cudaStreamSynchronize(st_));
    ss_mapped_ &= ~b;
    const size_t freed = ss_vr_[s].release_above(0);
    if (!(ss_host_ & b)) wbytes_ -= std::min(wbytes_, freed);  // (a host block was never counted)
    ss_host_ &= ~b;
}

const Worker::EcStats& Worker::ec_stats() {
    ec_collect();
    int res = 0, live = 0;
    for (auto& sl : ec_slots_) { live += sl.live; res += sl.live && sl.ci >= 0 && !ec_pend_[sl.ci]; }
    ec_st_.resident = res;
    ec_st_.live_slots = live;
    return ec_st_;
}

// FLASH_JOBCHK: the job builders write every job routing produces, the MoE kernels run `bound` blocks: report a count
// above the launched grid (those jobs would be skipped) or above the job buffer
__global__ void k_nancnt(const float* p, size_t n, unsigned* out) { QE_IDLE_PROBE_SITE;  // debug: non-finite floats
    unsigned c = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) c += !isfinite(p[i]);
    if (c) atomicAdd(out, c);
}
__global__ void k_nancnt16(const __half* p, size_t n, unsigned* out) { QE_IDLE_PROBE_SITE;
    unsigned c = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) c += !isfinite(__half2float(p[i]));
    if (c) atomicAdd(out, c);
}
// debug (FLASH_QPF_NAN): non-finite own q rows / received q rows (slot of the exchange just consumed) / attention out
__global__ void k_qnan(const float* qb, const float* recv, const unsigned* seq, int ngpu, int rank, int mr, int qp, bool q16,
                       const float* ax, unsigned* rec) { QE_IDLE_PROBE_SITE;
    const unsigned s = *seq;  // bumped by the attention: this exchange's number
    unsigned c0 = 0, c1 = 0, c2 = 0;
    const size_t st = (size_t)gridDim.x * blockDim.x, i0 = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    for (size_t i = i0; i < (size_t)mr * (NQ + 4) * HD; i += st) c0 += !isfinite(qb[i]);
    for (int g = 0; g < ngpu; g++) {
        if (g == rank) continue;
        const float* r = recv + ((size_t)(s & 1) * ngpu + g) * XROWS * qp;
        if (q16) { const __half* h = reinterpret_cast<const __half*>(r); for (size_t i = i0; i < (size_t)mr * qp; i += st) c1 += !isfinite(__half2float(h[i])); }
        else for (size_t i = i0; i < (size_t)mr * qp; i += st) c1 += !isfinite(r[i]);
    }
    for (size_t i = i0; i < (size_t)mr * NQ * (HD + 2); i += st) c2 += !isfinite(ax[i]);
    if (c0) atomicAdd(rec, c0);
    if (c1) atomicAdd(rec + 1, c1);
    if (c2) atomicAdd(rec + 2, c2);
    if (blockIdx.x == 0 && threadIdx.x == 0) rec[3] = s;
}
// debug (FLASH_DBGHASH=2): per row hash of `words` 32-bit words per row, out[r * 4 + k] += hash
__global__ void k_row_hash(const unsigned* p, int words, int m, unsigned long long* out, int k) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x;
    if (r >= m) return;
    unsigned long long h = 0ull;
    for (int i = threadIdx.x; i < words; i += blockDim.x)
        h += (unsigned long long)(p[(size_t)r * words + i] + 0x9e3779b9u) * (2654435761ull * (i + 1) | 1ull);
    for (int o = 16; o > 0; o >>= 1) h += __shfl_xor_sync(0xffffffffu, h, o);
    if ((threadIdx.x & 31) == 0) atomicAdd(out + (size_t)r * 4 + k, h);
}
__global__ void k_row_l1(const float* p, int n, int m, double* out) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x;
    if (r >= m) return;
    __shared__ double red[8];
    double a = 0.0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) a += fabs((double)p[(size_t)r * n + i]);
    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = a;
    __syncthreads();
    if (threadIdx.x == 0) { double t = 0.0; for (int w = 0; w < (int)(blockDim.x >> 5); w++) t += red[w]; atomicAdd(out + r, t); }
}
// debug (FLASH_DBG_XQCHK): rows of a and b that differ -> rec [n][5] {layer, kind, row, first word, a word}, rec[0] count
__global__ void k_cmp_rows(const unsigned* a, const unsigned* b, int rows, int words, unsigned* rec, int li, int kind) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x;
    if (r >= rows) return;
    __shared__ int first;
    if (threadIdx.x == 0) first = 1 << 30;
    __syncthreads();
    for (int i = threadIdx.x; i < words; i += blockDim.x)
        if (a[(size_t)r * words + i] != b[(size_t)r * words + i]) atomicMin(&first, i);
    __syncthreads();
    if (threadIdx.x == 0 && first < (1 << 30)) {
        const unsigned k = atomicAdd(rec, 1u);
        if (k < 200) {
            unsigned* e = rec + 8 + k * 6;
            e[0] = li; e[1] = kind; e[2] = r; e[3] = first; e[4] = a[(size_t)r * words + first]; e[5] = b[(size_t)r * words + first];
        }
    }
}
__global__ void k_jobtrap(const int* njobs, int bound) { QE_IDLE_PROBE_SITE;
    if (*njobs > bound) { printf("[flash] FATAL: prefill MoE job list %d > grid %d (expert work would be skipped)\n", *njobs, bound); __trap(); }
}
__global__ void k_jobchk(const int* njobs, int bound, int cap, int tag, int m, unsigned* flag) { QE_IDLE_PROBE_SITE;
    const int n = *njobs;
    if (n > bound || n > cap) {
        if (atomicAdd(flag, 1u) < 8) printf("[jobchk] tag %d m %d: %d jobs > grid %d / buffer %d\n", tag, m, n, bound, cap);
    }
    // the largest count so far (per tag): flag[1 + tag] = max njobs, flag[4 + tag] = the bound of that call
    if (n > (int)flag[1 + tag]) { flag[1 + tag] = (unsigned)n; flag[4 + tag] = (unsigned)bound; }
}
// FLASH_JOBCHK [q35-kf-rev L1]: k_moe_dn WF 1 / 5 finds the INT8 shared-expert records by a backward scan from the list
// end; a record before a routed job would be decoded as 4-bit codes (silent garbage): count such lists in flag[7]
__global__ void k_jobtail(const MoeJob* jobs, const int* njobs, int m, int wf, unsigned* flag) { QE_IDLE_PROBE_SITE;
    const int n = *njobs;
    bool rec = false;
    for (int j = 0; j < n; j++) {
        const bool r = (reinterpret_cast<uintptr_t>(jobs[j].gq) & 1) != 0;
        if (rec && !r) {
            if (atomicAdd(flag + 7, 1u) < 8) printf("[jobchk] wf %d m %d: INT8 record before routed job %d of %d (records must be the list tail)\n", wf, m, j, n);
            return;
        }
        rec |= r;
    }
}
// FLASH_EC_VERIFY: slot / ring contents vs their host groups (k_csum formula on both sides)
static unsigned long long host_csum(const char* p, size_t bytes) {
    const uint32_t* w = reinterpret_cast<const uint32_t*>(p);
    unsigned long long s = 0;
    for (size_t i = 0; i < bytes / 4; i++) s += (unsigned long long)w[i] * (1 + (i & 255));
    return s;
}
int Worker::ec_verify(const char* where) {
    if (dt_) return 0;  // [disk-tier-r3] (no host copy of every cold group: FLASH_DISK_VERIFY=1 checks each read instead)
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaDeviceSynchronize());
    struct Item { const char* dev; const char* host; int ci; int slot; int li; const char* kind; };
    std::vector<Item> it;
    if (ec_hsum_.size() != ec_src_.size()) ec_hsum_.assign(ec_src_.size(), 0);
    auto layer_of = [&](int ci) { for (int li = 0; li < LAYERS; li++) if (ci >= L_[li].coff && ci < L_[li].coff + L_[li].ncold) return li; return -1; };
    for (int s2 = 0; s2 < (int)ec_slots_.size(); s2++) {
        const EcSlot& sl = ec_slots_[s2];
        if (!sl.live || sl.ci < 0 || ec_pend_[sl.ci]) continue;
        if (ec_tab_h_[sl.ci] != (uintptr_t)sl.addr) continue;  // the table does not point here (yet)
        if (views()) { const int li = layer_of(sl.ci); if (li >= 0 && L_[li].cdev[sl.ci - L_[li].coff]) continue; }  // (peer VRAM source)
        it.push_back({sl.addr, ec_src_[sl.ci], sl.ci, s2, layer_of(sl.ci), sl.bt ? "cache(bt tail)" : sl.ss >= 0 ? "cache(slot state)" : "cache"});
    }
    // (staging skip: the ring positions of groups the last staged batch read from cache slots were not copied)
    const bool skipped = !views() && !pfs_res_.empty();
    if (pfs_ring_)
        for (int li = LAYERS - 2; li < LAYERS; li++) {
            const Layer& L = L_[li];
            for (int j = 0; j < std::min(L.ncold, pfs_capn()); j++)
                if ((L.cdev.empty() || !L.cdev[j]) && !(skipped && pfs_res_[L.coff + j]))
                    it.push_back({pfs_addr(li & 1, j), cold_h(L, j), -1, j, li, "staging ring"});
        }
    if (it.empty()) return 0;
    if (!ec_vsum_d_) ec_vsum_d_ = (unsigned long long*)dalloc((ec_slots_.size() + 2 * (size_t)std::max(1, pfs_cap_)) * 8);
    CUDA_CHECK(cudaMemsetAsync(ec_vsum_d_, 0, it.size() * 8, st_));  // (all on st_: a non-blocking stream)
    for (size_t k = 0; k < it.size(); k++)
        k_csum<<<64, 256, 0, st_>>>(reinterpret_cast<const uint32_t*>(it[k].dev), GRP_BYTES / 4, ec_vsum_d_ + k);
    std::vector<unsigned long long> d(it.size());
    CUDA_CHECK(cudaMemcpyAsync(d.data(), ec_vsum_d_, it.size() * 8, cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    int bad = 0, bad_ring = 0, bad_cache = 0;
    for (size_t k = 0; k < it.size(); k++) {
        unsigned long long h;
        if (it[k].ci >= 0) { if (!ec_hsum_[it[k].ci]) ec_hsum_[it[k].ci] = host_csum(it[k].host, GRP_BYTES); h = ec_hsum_[it[k].ci]; }
        else h = host_csum(it[k].host, GRP_BYTES);
        if (h != d[k]) {
            if (it[k].ci < 0) bad_ring++; else bad_cache++;
            if (bad == 0) {  // details of the first mismatch: zero words and the first differing word
                std::vector<uint32_t> dv(GRP_BYTES / 4);
                CUDA_CHECK(cudaMemcpy(dv.data(), it[k].dev, GRP_BYTES, cudaMemcpyDeviceToHost));
                const uint32_t* hv = reinterpret_cast<const uint32_t*>(it[k].host);
                size_t zd = 0, zh = 0, first = (size_t)-1, ndiff = 0;
                for (size_t w = 0; w < dv.size(); w++) {
                    zd += dv[w] == 0; zh += hv[w] == 0;
                    if (dv[w] != hv[w]) { ndiff++; if (first == (size_t)-1) first = w; }
                }
                fprintf(stderr, "[ec_verify] rank %d first mismatch (%s slot %d group %d layer %d): %zu of %zu words differ, first at word %zu (dev %08x host %08x); zero words dev %zu host %zu\n",
                        p_.rank, it[k].kind, it[k].slot, it[k].ci, it[k].li, ndiff, dv.size(), first, dv[first], hv[first], zd, zh);
            }
            if (bad < 4) fprintf(stderr, "[ec_verify] rank %d %s: MISMATCH %s slot %d group %d layer %d\n", p_.rank, where, it[k].kind, it[k].slot, it[k].ci, it[k].li);
            bad++;
        }
    }
    fprintf(stderr, "[ec_verify] rank %d %s: %zu groups checked, %d mismatches (ring %d, cache %d); ring cap %d, layer 46/47 ncold %d/%d\n", p_.rank, where,
            it.size(), bad, bad_ring, bad_cache, pfs_cap_, L_[LAYERS - 2].ncold, L_[LAYERS - 1].ncold);
    return bad;
}
// FLASH_GSUM: per-group sums of nb groups at stride GRP_BYTES (k_csum weights, word index within the group)
__global__ void k_gsum(const uint32_t* __restrict__ g, unsigned long long* __restrict__ out) { QE_IDLE_PROBE_SITE;
    const uint32_t* p = g + (size_t)blockIdx.x * (GRP_BYTES / 4);
    unsigned long long s = 0;
    for (size_t i = threadIdx.x; i < GRP_BYTES / 4; i += blockDim.x) s += (unsigned long long)p[i] * (1 + (i & 255));
    __shared__ unsigned long long sh[256];
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) { if ((int)threadIdx.x < o) sh[threadIdx.x] += sh[threadIdx.x + o]; __syncthreads(); }
    if (threadIdx.x == 0) out[blockIdx.x] = sh[0];
}
// the same digest for a checkpoint whose groups are not the INT4 stride (W8: 998,400 B): same math, runtime stride
__global__ void k_gsum_w8(const uint32_t* __restrict__ g, unsigned long long* __restrict__ out, size_t group_bytes) {
    const uint32_t* p = g + (size_t)blockIdx.x * (group_bytes / 4);
    unsigned long long s = 0;
    for (size_t i = threadIdx.x; i < group_bytes / 4; i += blockDim.x) s += (unsigned long long)p[i] * (1 + (i & 255));
    __shared__ unsigned long long sh[256];
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) { if ((int)threadIdx.x < o) sh[threadIdx.x] += sh[threadIdx.x + o]; __syncthreads(); }
    if (threadIdx.x == 0) out[blockIdx.x] = sh[0];
}
static unsigned long long gmix(unsigned long long h, unsigned long long id) {
    unsigned long long x = h ^ (id * 0x9E3779B97F4A7C15ull);
    x ^= x >> 31; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 29;
    return x;
}
void Worker::gsum(int nw, unsigned long long* experts, unsigned long long* other) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaDeviceSynchronize());
    unsigned long long ex = 0;
    std::vector<Layer*> ls;
    for (auto& L : L_) ls.push_back(&L);
    if (has_mtp_) ls.push_back(&mtp_);
    std::vector<const void*> gbase;
    for (size_t k = 0; k < ls.size(); k++) {
        Layer& L = *ls[k];
        if (!L.gmap) continue;
        std::vector<int> gm((NE + 1) * NGRP);
        CUDA_CHECK(cudaMemcpy(gm.data(), L.gmap, gm.size() * 4, cudaMemcpyDeviceToHost));
        const int nd = std::min(L.ndev, 1 << 20);
        // [q35-nf4 L4] shared groups with an INT8 record (no slot): the record's bytes, not a slot
        std::vector<unsigned long long> rsum(NGRP, 0);
        std::vector<char> isrec(gm.size(), 0);
#ifdef QE_Q35
        {
            const char* rp[NGRP] = {};
            CUDA_CHECK(cudaMemcpy(rp, L.gmap + kSh8Off, sizeof rp, cudaMemcpyDeviceToHost));
            std::vector<char> hb(SH8_BYTES);
            for (int g = 0; g < NGRP; g++)
                if (rp[g] && gm[NE * NGRP + g] >= 0) {
                    CUDA_CHECK(cudaMemcpy(hb.data(), rp[g], SH8_BYTES, cudaMemcpyDeviceToHost));
                    rsum[g] = host_csum(hb.data(), SH8_BYTES);
                    isrec[NE * NGRP + g] = 1;
                }
        }
#endif
        int maxdev = 0;
        for (size_t i = 0; i < gm.size(); i++) if (!isrec[i] && gm[i] >= 0 && gm[i] < nd) maxdev = std::max(maxdev, gm[i] + 1);
        std::vector<unsigned long long> dsum(maxdev);
        if (maxdev) {
            unsigned long long* d;
            CUDA_CHECK(cudaMalloc(&d, (size_t)maxdev * 8));
            if (GRP_BYTES != GRP_BYTES)
                k_gsum_w8<<<maxdev, 256, 0, st_>>>(reinterpret_cast<const uint32_t*>(L.groups), d, GRP_BYTES);
            else
                k_gsum<<<maxdev, 256, 0, st_>>>(reinterpret_cast<const uint32_t*>(L.groups), d);
            CUDA_CHECK(cudaMemcpyAsync(dsum.data(), d, (size_t)maxdev * 8, cudaMemcpyDeviceToHost, st_));
            CUDA_CHECK(cudaStreamSynchronize(st_));
            CUDA_CHECK(cudaFree(d));
            gbase.push_back(L.groups);
        }
        std::vector<int> cold;
        for (int i = 0; i < (int)gm.size(); i++) if (!isrec[i] && gm[i] >= nd) cold.push_back(i);
        std::vector<unsigned long long> hs(cold.size());
        std::vector<std::thread> th;
        for (int t = 0; t < 8; t++)
            th.emplace_back([&, t] {
                for (size_t q = t; q < cold.size(); q += 8)
                    hs[q] = !L.cdev.empty() && L.cdev[gm[cold[q]] - nd] ? 0ull
                            : dt_ && &L != &mtp_ ? dt_group_csum((int)k, cold[q])  // ([disk-tier-r23fix] review L4: from the group file)
                                                 : host_csum(cold_h(L, gm[cold[q]] - nd), GRP_BYTES);
            });
        for (auto& x : th) x.join();
        size_t ci = 0;
        for (int i = 0; i < (int)gm.size(); i++) {
            if (gm[i] < 0) continue;
            const unsigned long long h = isrec[i] ? rsum[i - NE * NGRP] : gm[i] < nd ? dsum[gm[i]] : hs[ci++];
            ex += gmix(h, ((unsigned long long)k << 20) | (unsigned)i);
        }
    }
    unsigned long long ot = 0;
    {
        unsigned long long* d;
        CUDA_CHECK(cudaMalloc(&d, 8));
        CUDA_CHECK(cudaMemsetAsync(d, 0, 8, st_));
        static const int gs2 = env_int("FLASH_GSUM", 0);
        FILE* fa = nullptr;
        if (gs2 >= 2) { char fn[256]; snprintf(fn, sizeof(fn), "%s.rank%d", env_str("FLASH_GSUM_OUT") ? env_str("FLASH_GSUM_OUT") : "gsum", p_.rank); fa = fopen(fn, "w"); }
        for (int i = 0; i < nw && i < (int)allocs_.size(); i++) {
            if (std::find(gbase.begin(), gbase.end(), allocs_[i].first) != gbase.end()) continue;  // the expert group arrays
            if (fa) {  // per allocation (index, bytes, sum) for a diff between processes
                unsigned long long* d1;
                CUDA_CHECK(cudaMalloc(&d1, 8));
                CUDA_CHECK(cudaMemsetAsync(d1, 0, 8, st_));
                k_csum<<<256, 256, 0, st_>>>((const uint32_t*)allocs_[i].first, allocs_[i].second / 4, d1);
                unsigned long long v;
                CUDA_CHECK(cudaMemcpyAsync(&v, d1, 8, cudaMemcpyDeviceToHost, st_));
                CUDA_CHECK(cudaStreamSynchronize(st_));
                CUDA_CHECK(cudaFree(d1));
                fprintf(fa, "%d %zu %016llx\n", i, allocs_[i].second, v);
            }
            k_csum<<<256, 256, 0, st_>>>((const uint32_t*)allocs_[i].first, allocs_[i].second / 4, d);
        }
        if (fa) fclose(fa);
        CUDA_CHECK(cudaMemcpyAsync(&ot, d, 8, cudaMemcpyDeviceToHost, st_));
        CUDA_CHECK(cudaStreamSynchronize(st_));
        CUDA_CHECK(cudaFree(d));
    }
    *experts = ex;
    *other = ot;
}
void Worker::ec_reset_stats() {
    ec_collect();
    EcStats z;
    z.ncold = ec_st_.ncold;
    z.slots = ec_st_.slots;
    z.bt_slots = ec_st_.bt_slots;
    z.seed_gbs = ec_st_.seed_gbs;
    ec_st_ = z;
}

void Worker::get_stats(std::vector<int>& out) {
    CUDA_CHECK(cudaSetDevice(dev_));
    out.assign((size_t)(LAYERS + 1) * NE, 0);
    for (int l = 0; l <= LAYERS; l++) {
        const Layer& L = l < LAYERS ? L_[l] : mtp_;
        if (L.stats) CUDA_CHECK(cudaMemcpy(out.data() + (size_t)l * NE, L.stats, NE * 4, cudaMemcpyDeviceToHost));
    }
}

// debug: the pooled indexer keys of the first nb blocks of every QSA layer (+ MTP) of this card -> file
void Worker::dump_ikb(const char* path, int nb) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    nb = std::min(nb, rows_ / IDX_R);
    FILE* f = fopen(path, "wb");
    std::vector<bf16> h((size_t)nb * IDX_HD);
    for (int l = 0; l <= LAYERS; l++) {
        const Layer& L = l < LAYERS ? L_[l] : mtp_;
        if (!L.ikb) continue;
        CUDA_CHECK(cudaMemcpy(h.data(), L.ikb, h.size() * 2, cudaMemcpyDeviceToHost));
        fwrite(h.data(), 2, h.size(), f);
    }
    fclose(f);
}

void Worker::reset() {
    CUDA_CHECK(cudaSetDevice(dev_));
    const int vl = p_.v1 - p_.v0, kl = p_.k1 - p_.k0;
    const int ch = 2 * kl * DK + vl * DV;
    for (auto& L : L_) {
        if (L.S) CUDA_CHECK(cudaMemsetAsync(L.S, 0, (size_t)vl * DK * DV * 4, st_));
        if (L.conv_hist) CUDA_CHECK(cudaMemsetAsync(L.conv_hist, 0, (size_t)3 * ch * 4, st_));
        if (L.ple_hist) CUDA_CHECK(cudaMemsetAsync(L.ple_hist, 0, (size_t)9 * RW * 4, st_));
        if (L.ik_tail) CUDA_CHECK(cudaMemsetAsync(L.ik_tail, 0, IDX_TAIL * IDX_HD * 4, st_));
    }
    if (mtp_.ik_tail) CUDA_CHECK(cudaMemsetAsync(mtp_.ik_tail, 0, IDX_TAIL * IDX_HD * 4, st_));
    prev_m_ = 0;
    CUDA_CHECK(cudaStreamSynchronize(st_));
}

// ---------------------------------------------------------------- activation steering (QE_STEER)
void Worker::set_steer(int nv, const int* flo, const int* fhi, const float* w) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CHECK(!steer_w_, "flash: steering vectors set twice");
    CHECK(nv >= 1, "flash: no steering vectors");
    const int ns = std::max(1, (int)slots_.size());
    steer_nv_ = nv;
    for (int v = 0; v < nv; v++) {
        CHECK(flo[v] >= 0 && fhi[v] < LAYERS && flo[v] <= fhi[v], "flash: steering vector %d: layers %d..%d", v, flo[v], fhi[v]);
        steer_lo_ = std::min(steer_lo_, flo[v]);
        steer_hi_ = std::max(steer_hi_, fhi[v]);
    }
    steer_lo_v_.assign(flo, flo + nv);
    steer_hi_v_.assign(fhi, fhi + nv);
    const size_t wn = (size_t)nv * 2 * LAYERS * H;
    steer_w_ = (float*)dalloc(wn * 4);
    CUDA_CHECK(cudaMemcpy(steer_w_, w, wn * 4, cudaMemcpyHostToDevice));
    steer_sl_d_ = (int*)dalloc((size_t)ns * 4 * 4);
    steer_sc_d_ = (float*)dalloc((size_t)ns * 4);
    steer_csl_d_ = (int*)dalloc(4 * 4);
    steer_csc_d_ = (float*)dalloc(4);
    steer_sl_h_.assign((size_t)ns * 4, 0);
    for (int s = 0; s < ns; s++) steer_sl_h_[(size_t)s * 4] = -1;
    steer_sc_h_.assign(ns, 0.f);
    CUDA_CHECK(cudaMemcpy(steer_sl_d_, steer_sl_h_.data(), (size_t)ns * 16, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(steer_csl_d_, steer_sl_h_.data(), 16, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(steer_sc_d_, steer_sc_h_.data(), (size_t)ns * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(steer_csc_d_, steer_sc_h_.data(), 4, cudaMemcpyHostToDevice));
    // fused-path corrections: dw[v][mode][li] = the fused down weights of layer li + 1's attention HC read applied to
    // w[v][mode][li] on each stream, by the decode down kernel itself (row s of a 4-row input = w in stream s)
    steer_dw_ = (float*)dalloc((size_t)nv * 2 * LAYERS * HC * HCD_ROWS * 4);
    float* tmp = (float*)dalloc((size_t)HC * RW * 4);
    for (int vm = 0; vm < 2 * nv; vm++) {
        const int v = vm / 2;
        for (int li = std::max(1, flo[v]); li <= std::min(fhi[v], LAYERS - 2); li++) {
            const HcW& hw = L_[li + 1].hca;
            if (!hw.uq || !hcp_) continue;
            CUDA_CHECK(cudaMemsetAsync(tmp, 0, (size_t)HC * RW * 4, st_));
            for (int s2 = 0; s2 < HC; s2++)
                CUDA_CHECK(cudaMemcpyAsync(tmp + (size_t)s2 * RW + (size_t)s2 * H, steer_w_ + ((size_t)vm * LAYERS + li) * H, (size_t)H * 4,
                                           cudaMemcpyDeviceToDevice, st_));
            NT_LAUNCH(HC, k_hcd_s, dim3(HCD_ROWS / 16, HC * HCD_GPS / HCD_GPW / 4), 128, hw.fd.q, hw.fd.s, tmp, hcp_, HC,
                      (const float*)nullptr, (const float*)nullptr);
            k_steer_dw<<<HC, 384, 0, st_>>>(hcp_, steer_dw_ + (((size_t)vm * LAYERS + li) * HC) * HCD_ROWS);
            KCHK("steer dw");
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(st_));
}

void Worker::set_steer_slot(int s, int vec, int mode, int lo, int hi, float scale) {
    if (!steer_w_) return;
    CHECK(vec >= -1 && vec < steer_nv_, "flash: steering vector %d of %d", vec, steer_nv_);
    if (vec >= 0)
        CHECK((mode == 0 || mode == 1) && lo >= steer_lo_v_[vec] && hi <= steer_hi_v_[vec] && lo <= hi,
              "flash: steering vector %d: mode %d layers %d..%d (vector layers %d..%d)", vec, mode, lo, hi, steer_lo_v_[vec], steer_hi_v_[vec]);
    CUDA_CHECK(cudaSetDevice(dev_));
    int* q = &steer_sl_h_.at((size_t)s * 4);
    q[0] = vec;
    q[1] = vec >= 0 ? mode : 0;
    q[2] = vec >= 0 ? lo : 0;
    q[3] = vec >= 0 ? hi : -1;
    steer_sc_h_.at(s) = vec >= 0 ? scale : 0.f;
    CUDA_CHECK(cudaStreamSynchronize(st_));  // no launch in flight reads them
    CUDA_CHECK(cudaMemcpy(steer_sl_d_ + (size_t)s * 4, q, 16, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(steer_sc_d_ + s, &steer_sc_h_[s], 4, cudaMemcpyHostToDevice));
    if (s == cur_slot_) {
        CUDA_CHECK(cudaMemcpy(steer_csl_d_, q, 16, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(steer_csc_d_, &steer_sc_h_[s], 4, cudaMemcpyHostToDevice));
    }
}

SteerArg Worker::steer_arg(int li, const int* rslot) const {
    SteerArg a;
    a.w = steer_w_;
    a.dw = steer_dw_;
    a.sl = rslot ? steer_sl_d_ : steer_csl_d_;
    a.sc = rslot ? steer_sc_d_ : steer_csc_d_;
    a.rslot = rslot;
    a.li = li;
    return a;
}

void Worker::steer(int li, int m, const int* rslot, cudaStream_t s, float* R, const float* inj, float* y) {
    if (!steer_w_ || li < steer_lo_ || li > steer_hi_ || m <= 0) return;
    k_steer<<<m, STEER_T, 0, s>>>(R, inj, y, steer_arg(li, rslot));
    KCHK("k_steer");
}

void Worker::cap_begin() {
    CUDA_CHECK(cudaSetDevice(dev_));
    if (!cap_buf_) cap_buf_ = (float*)dalloc((size_t)LAYERS * H * 4);
    CUDA_CHECK(cudaMemset(cap_buf_, 0, (size_t)LAYERS * H * 4));
    cap_ = cap_buf_;
    cap_skip_ = 0;
}
void Worker::cap_end(float* host) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    if (host) CUDA_CHECK(cudaMemcpy(host, cap_buf_, (size_t)LAYERS * H * 4, cudaMemcpyDeviceToHost));
    cap_ = nullptr;
}

void Worker::steer_flush(int m) {
    if (steer_pend_ < 0) return;
    const int li = steer_pend_;
    steer_pend_ = -1;
    steer(li, m, steer_prs_, st_, R_, inj_, ypend_ ? y_ : nullptr);
}

// ---------------------------------------------------------------- forward pieces
void Worker::flush_y(int m) {  // apply a pending residual update (R_i += inj_i * y) explicitly
    steer_flush(m);  // a pending layer-output steering first (it applies the update of its rows itself)
    CHECK(!fz_pend_, "flush_y with a fused all-reduce pending (y is not formed)");
    if (!ypend_) return;
    k_hc_write<<<m, 512, 0, st_>>>(R_, inj_, y_);
    KCHK("k_hc_write");
    ypend_ = false;
}

// prefill HC down (K-split atomics into the zeroed u / ss). Default 2 K splits per stream: exactly 2 float adds per
// output, order-independent ([qfn-boot-det]); FLASH_HCD_KS=4: the old 4-way split (4 adds in block order: run-to-run noise).
// FLASH_DETERMINISTIC (fu): the 4-way split with exact fixed-point sums per quarter, as before (the det gate md5s stay)
static void hcd_pf2(const HcW& w, const float* R, float* u, int m, float* ss, unsigned long long* fu, unsigned long long* fs,
                    cudaStream_t s) {
    static const int ksn = [] {
        const int v = env_int("FLASH_HCD_KS", 2);
        if (v != 2 && v != 4) fprintf(stderr, "[flash] FLASH_HCD_KS=%d: only 2 (default) or 4 (old split); using 2\n", v);
        return v == 4 ? 4 : 2;
    }();
    if (ksn == 4 || fu) k_hcd_pf2<1><<<dim3(3, HC * 4, (m + 31) / 32), 224, 0, s>>>(w.fd.q, w.fd.s, R, u, m, ss, fu, fs);
    else k_hcd_pf2<2><<<dim3(3, HC * 2, (m + 31) / 32), 224, 0, s>>>(w.fd.q, w.fd.s, R, u, m, ss, fu, fs);
}

// [qfn-tailpf] the next dense op's weights for the tail prefetch of the kernel before it (k_hcu / k_dn_out), single-sequence
// decode steps (m <= 8) only; FLASH_TAILPF=0: off; FLASH_TAILPF_MB: at most this many MB from the front of the matrix (the
// tiles the GEMV's first wave reads; 0 = the whole matrix). Off when another rank of this TP group shares the card (their
// L2 is shared; not measured). Consumed (cleared) by that launch.
// Paths without the prefetch (they keep the former behaviour): the non-split HC read (FLASH_HCS=0, k_hcd) and the BF16 /
// W16 HC path, the MTP layer, the head's HC read, the INT4 GDN checkpoint (dn_in8 / dn_out8 null), FLASH_ROUTER8=0, and
// every batched / prefill path.
static constexpr double TPF_MB_DEFAULT = 3.0;  // TP3 c=1 A/B: 3 MB 7.95 / 7.99 ms vs the whole matrix 7.99 / 8.00 (off 8.17), fewer DRAM bytes
// [q35-xsblk] blocks per peer of the decode q / partial sends (k_qxsend16 / k_qxsend / k_xsend): one 256-thread block
// stored a decode row set's 12 KB (q) / 25 KB (partials) over P2P alone (6.4 / 8.1 us on TP2); the stores spread over
// FLASH_XS_BLK blocks (same values, same slots; the last block raises the flag). Rows > 8: the former min(16, rows / 4)
// [q35-xll] decode QSA exchanges with the tag in each data word (FLASH_XLL, Qwen4 default 1; 0: flag protocol)
static bool xll_on() {
#ifdef QE_Q35
    static const bool on = env_int("FLASH_XLL", 1) != 0;
#else
    // [qfn4-xll] QFN c=1 code: TP3 GPU step 7.78 -> 7.68 ms, TP2 11.24 -> 11.00, bit-identical; batched n = 4 / 8 neutral
    // (rows > 8 keep the flag path); P2P only (comm_.p2p checked at each site)
    static const bool on = env_int("FLASH_XLL", 1) != 0;
#endif
    return on;
}
// [qfn4-xllq3] FLASH_XLLQ3=0: on more than 2 ranks the q exchange keeps the flag protocol and both sends stay unfused
// (k_qxsend16 / k_xsend_ll; the partial exchange stays tagged, which FLASH_XLL controls)
static bool xllq3_on() {
    static const bool on = env_int("FLASH_XLLQ3", 1) != 0;
    return on;
}
// the rank counts of the tagged q exchange and of the fused q / partial sends: one rule for the senders and the
// consumer (a mismatch would leave a flag waiter next to tagged words). 2 ranks as before; QFN also 3 / 4 ranks with an
// even head split; the Qwen4 build keeps 2 ranks only (its TP4 was never run: review M1); 1 rank: nothing to send (L1)
static bool xll_ranks_ok(const Plan& p) {
#ifdef QE_Q35
    return p.ngpu == 2;
#else
    return p.ngpu == 2 || (p.ngpu > 2 && p.ngpu <= 4 && NQ % p.ngpu == 0 && xllq3_on());
#endif
}
static int xs_blocks(int mr) {
#ifdef QE_Q35
    static const int xb = env_int("FLASH_XS_BLK", 8);
#else
    static const int xb = env_int("FLASH_XS_BLK", 0);  // [q4int2-review M5] QFN: as before (measured on Qwen4 TP2 only)
#endif
    return mr <= 8 && xb > 0 ? xb : std::min(16, (mr + 3) / 4);
}
void Worker::tail_pf(const W8& w, int m) {
    static const bool on = env_int("FLASH_TAILPF", 1);
    static const double cap_mb = env_double("FLASH_TAILPF_MB", TPF_MB_DEFAULT);
    if (tpf_on_ < 0) {
        int same = 0;
        for (int g = 0; g < p_.ngpu; g++) same += comm_.dev[g] == dev_;
        tpf_on_ = on && same == 1;
    }
    tpf_p_ = tpf_on_ && !pf_ && m <= 8 && w.q ? reinterpret_cast<const char*>(w.q) : nullptr;
    const size_t full = w8_qbytes(w.n, w.k);
    tpf_b_ = !tpf_p_ ? 0 : cap_mb > 0 ? std::min(full, (size_t)(cap_mb * 1048576.0)) : full;
}

// [q4pf2c-hcu3] HC up + mix of prefill rows from h / rinv: k_hcu_pf3 (the one-rank kernel, bit-identical to k_hcu_pf2 /
// pf1: same per-output products in the same order) for every caller (TP ranks' own rows, hc_rows / hc_read), Qwen4 and
// (since [pfs-hcu3]) Flash-Next. FLASH_HCU3_TP=0 / FLASH_HCU3=0: k_hcu_pf2 outside the one-rank trunk
static void hcu_rows(const HcW& w, const __half* hh, const float* rinv, const float* R, bf16* x, __half* xh, int m, cudaStream_t s) {
    static const bool h3 = env_int("FLASH_HCU3_TP", 1) != 0 && env_int("FLASH_HCU3", 1) != 0;
    if (h3 && m > DECM) {  // (row counts the one-rank trunk launches it with)
        constexpr int sm3 = hcu3_smem<2, 2>();
        static_assert(sm3 <= 48 * 1024, "k_hcu_pf3: static launch without the dynamic shared-memory opt-in");
#ifdef QE_Q35
        k_hcu_pf3<2, 2, 2, true><<<dim3(HCU_TILES / 8, std::max(1, std::min(2, (m + 15) / 16))), 256, sm3, s>>>(w.uq, w.us, hh, rinv, R, w.norm, x, xh, m);
#else
        // [pfs-hcu3] Flash-Next (LOWRANK 320: 20 k16 steps, the fp16 weight fragments take 80 registers): 1 block / SM.
        // 32K same binary vs k_hcu_pf2 (FLASH_HCU3=0): 3 cards -2.0 %, 2 cards -1.4 % (2 blocks / SM -1.7 / -1.1 %,
        // weights converted per stage -1.0 / -0.4 %); md5 equal (bit-identical)
        k_hcu_pf3<2, 2, 1, true><<<dim3(HCU_TILES / 8, std::max(1, std::min(2, (m + 15) / 16))), 256, sm3, s>>>(w.uq, w.us, hh, rinv, R, w.norm, x, xh, m);
#endif
        return;
    }
    // blocks over 32-row groups (1: each block loops, cp.async one group ahead); only for k_hcu_pf2 (FLASH_HCU3=0 or <= 32 rows)
    static const int hy = env_int("FLASH_HCU_Y", 1);
    k_hcu_pf2<<<dim3((HCU_TILES + 7) / 8, std::max(1, std::min(hy, (m + 31) / 32))), 256, 0, s>>>(w.uq, w.us, hh, rinv, R, w.norm, x, xh, m);
}

void Worker::hc_read(const HcW& w, int m, bool inject) {
    static const bool fuse = env_int("FLASH_HCW", 0);  // measured slower (extra y loads in k_hcd)
    const bool hcs = hcs_ && w.uq && m <= DECM;  // split decode HC down: the pending residual update is fused in
    SteerArg sfa;  // a pending layer-output steering fused into the mid kernel, else applied separately first
    if (steer_pend_ >= 0) {
        static const bool fuse = env_int("FLASH_STEER_FUSE", 1);  // 0: separate kernel (check)
        if (fuse && hcs && steer_pend_ >= 1 && steer_pend_ + 1 < LAYERS && &w == &L_[steer_pend_ + 1].hca) {
            sfa = steer_arg(steer_pend_, steer_prs_);
            steer_pend_ = -1;
        } else {
            steer_flush(m);
        }
    }
    if (!hcs && (m > DECM || !fuse || !R2_)) flush_y(m);
    if (w.uq && m > DECM) {  // ([scale-m64] batched steps of DECM + 1 .. MAXM rows too)
        static const int v2 = env_int("FLASH_HCPF", 2);
        if (v2 == 2) {  // staged activations + K-split atomics, separate mid step
            if (detpart_) {  // deterministic: exact fixed-point K-split sums (the buffers are zeroed by the conversion)
                unsigned long long* fu = detpart_;
                unsigned long long* fs = detpart_ + (size_t)m * HC * HCD_ROWS;
                hcd_pf2(w, R_, hu_, m, hss_, fu, fs, st_);
                k_fx_to_f<<<256, 256, 0, st_>>>(fu, hu_, (size_t)m * HC * HCD_ROWS);
                k_fx_to_f<<<64, 256, 0, st_>>>(fs, hss_, (size_t)m * HC);
            } else {
            CUDA_CHECK(cudaMemsetAsync(hu_, 0, (size_t)m * HC * HCD_ROWS * 4, st_));
            CUDA_CHECK(cudaMemsetAsync(hss_, 0, (size_t)m * HC * 4, st_));
            hcd_pf2(w, R_, hu_, m, hss_, nullptr, nullptr, st_);  // + sums of squares
            }
            k_hc_mid_pf<<<m, 352, 0, st_>>>(hu_, hss_, hh_pf_, rinv_pf_, inject ? inj_ : nullptr);
            hcu_rows(w, hh_pf_, rinv_pf_, R_, x_, xh_, m, st_);
            KCHK("hc pf2");
            return;
        }
        k_hcd_pf<<<dim3(HCD_ROWS / 16, HC), 256, 0, st_>>>(w.fd.q, w.fd.s, R_, hu_, hss_, m);
        KCHK("k_hcd_pf");
        k_hcu_pf<<<(HCU_TILES + 7) / 8, 256, 0, st_>>>(w.uq, w.us, hu_, hss_, R_, w.norm, inject ? inj_ : nullptr, x_, xh_, m);
        KCHK("k_hcu_pf");
        return;
    }
    if (w.uq) {
        if (hcs) {  // split by groups (no wave tail) + one mid kernel (h, rinv, inj once, not per hcu block)
            const float* yp = ypend_ ? y_ : nullptr;
            static const int hcx = env_int("FLASH_HCDX", 9);  // staged-x HC down from m rows (0: off)
            // [q35-elc] FLASH_ELC: k_hc_mid_dec and k_hcu start with k_hcd_s (side streams forked here) and wait on done
            // counters: mid's row loads / sums and hcu's weight loads overlap the down kernel; same arithmetic. Sizes:
            // 136 + m + 64 blocks fit on the card at once (one wave each), so no spinning block keeps a producer out.
            if (elc_on_ && m <= 8 && !(hcx > 0 && m >= hcx) && !in_cond_) {
                // FLASH_ELC=1: mid and hcu early; 2: mid only (hcu after the join, HC-up L2 prefetch as before)
                unsigned* c1 = elc_cnt_ + 2 * elc_i_;
                elc_i_ = (elc_i_ + 1) % ELC_SLOTS;
                unsigned* c2 = nullptr;
                if (elc_on_ == 1) { c2 = elc_cnt_ + 2 * elc_i_; elc_i_ = (elc_i_ + 1) % ELC_SLOTS; }
                const dim3 gd(HCD_ROWS / 16, HC * HCD_GPS / HCD_GPW / 4);
                CUDA_CHECK(cudaEventRecord(elce_[0], st_));
                CUDA_CHECK(cudaStreamWaitEvent(elcs_[0], elce_[0], 0));
                k_hc_mid_dec<true><<<m, 512, 0, elcs_[0]>>>(hcp_, R_, hh_pf_, rinv_pf_, inject ? inj_ : nullptr, yp, inj_, sfa, c1, gd.x * gd.y, c2);
                if (elc_on_ == 1) {
                    CUDA_CHECK(cudaStreamWaitEvent(elcs_[1], elce_[0], 0));
                    k_hcu<1, true><<<(HCU_TILES + 7) / 8, 256, 0, elcs_[1]>>>(w.uq, w.us, hu_, hss_, R_, w.norm, nullptr, x_, xh_, m,
                              const_cast<float*>(yp), hh_pf_, rinv_pf_, tpf_p_, tpf_b_, c2, (unsigned)m);
                }
                k_hcd_s<1, true><<<gd, 128, 0, st_>>>(w.fd.q, w.fd.s, R_, hcp_, m, yp, inj_, c1);
                const bool l2u = elc_on_ == 2 && (hcl2_ & 2) && !pf_;
                if (l2u) {  // HC up weights into L2 while mid finishes (as the plain path)
                    CUDA_CHECK(cudaEventRecord(pfe0_, st_));
                    CUDA_CHECK(cudaStreamWaitEvent(pfs_, pfe0_, 0));
                    prefetch_l2(w.uq, (size_t)HCU_TILES * (HCU_KS / 2) * 32 * 16, pfs_);
                    CUDA_CHECK(cudaEventRecord(pfe1_, pfs_));
                }
                CUDA_CHECK(cudaEventRecord(elce_[1], elcs_[0]));
                CUDA_CHECK(cudaStreamWaitEvent(st_, elce_[1], 0));
                if (elc_on_ == 1) {
                    CUDA_CHECK(cudaEventRecord(elce_[2], elcs_[1]));
                    CUDA_CHECK(cudaStreamWaitEvent(st_, elce_[2], 0));
                } else {
                    if (l2u) CUDA_CHECK(cudaStreamWaitEvent(st_, pfe1_, 0));
                    k_hcu<1><<<(HCU_TILES + 7) / 8, 256, 0, st_>>>(w.uq, w.us, hu_, hss_, R_, w.norm, nullptr, x_, xh_, m,
                              const_cast<float*>(yp), hh_pf_, rinv_pf_, tpf_p_, tpf_b_);
                }
                tpf_p_ = nullptr; tpf_b_ = 0;
                ypend_ = false;
                KCHK("hc elc");
                return;
            }
            if (hcx > 0 && m >= hcx)
                NT_LAUNCH(m, k_hcd_x, dim3(HC * HCD_GPS / HCD_GPW, (HCD_ROWS / 16 + HCDX_TW - 1) / HCDX_TW), 32 * HCDX_TW, w.fd.q, w.fd.s, R_, hcp_, m, yp, inj_);
            else if (fz_pend_) {  // [q35-fzar] y from the fused all-reduce words (+ the own partial), written to y_
                CHECK(m <= 8 && yp == y_, "fused all-reduce read");
                k_hcd_fz<<<dim3(HCD_ROWS / 16, HC * HCD_GPS / HCD_GPW / 4), 128, 0, st_>>>(w.fd.q, w.fd.s, R_, hcp_, m, y_, inj_, part_, fz_);
            } else
            NT_LAUNCH(m, k_hcd_s, dim3(HCD_ROWS / 16, HC * HCD_GPS / HCD_GPW / 4), 128, w.fd.q, w.fd.s, R_, hcp_, m, yp, inj_);
            const bool l2u = (hcl2_ & 2) && !pf_ && m <= 8;  // measured at m = 4 (MTP k = 3) only
            if (l2u) {  // HC up weights into L2 while the (latency-bound) mid kernel runs
                CUDA_CHECK(cudaEventRecord(pfe0_, st_));
                CUDA_CHECK(cudaStreamWaitEvent(pfs_, pfe0_, 0));
                prefetch_l2(w.uq, (size_t)HCU_TILES * (HCU_KS / 2) * 32 * 16, pfs_);
                CUDA_CHECK(cudaEventRecord(pfe1_, pfs_));
            }
            k_hc_mid_dec<<<m, 512, 0, st_>>>(hcp_, R_, hh_pf_, rinv_pf_, inject ? inj_ : nullptr, yp, inj_, sfa);
            if (fz_pend_) k_fz_clear<<<m, 128, 0, st_>>>(fz_);  // [q35-fzar]
            fz_pend_ = false;
            if (l2u) CUDA_CHECK(cudaStreamWaitEvent(st_, pfe1_, 0));
            ypend_ = false;
            KCHK("k_hcd_s");
            NT_LAUNCH(m, k_hcu, (HCU_TILES + 7) / 8, 256, w.uq, w.us, hu_, hss_, R_, w.norm, nullptr, x_, xh_, m,
                      const_cast<float*>(yp), hh_pf_, rinv_pf_, tpf_p_, tpf_b_);  // y consumed: cleared for the next all-reduce
            tpf_p_ = nullptr; tpf_b_ = 0;
            KCHK("k_hcu");
            return;
        } else if (ypend_) {  // fused residual update of the previous block (R_ -> R2_), then swap
            NT_LAUNCH(m, k_hcd, dim3(HCD_ROWS / 16, HC), 256, w.fd.q, w.fd.s, R_, hu_, hss_, m, y_, inj_, R2_);
            std::swap(R_, R2_);
        } else {
            NT_LAUNCH(m, k_hcd, dim3(HCD_ROWS / 16, HC), 256, w.fd.q, w.fd.s, R_, hu_, hss_, m);
        }
        KCHK("k_hcd");
        NT_LAUNCH(m, k_hcu, (HCU_TILES + 7) / 8, 256, w.uq, w.us, hu_, hss_, R_, w.norm, inject ? inj_ : nullptr, x_, xh_, m,
                  ypend_ ? y_ : nullptr);
        KCHK("k_hcu");
        ypend_ = false;
        return;
    }
    k_hc_norm<<<dim3(HC, m), 256, 0, st_>>>(R_, w.norm, hn_);
    KCHK("k_hc_norm");
    if (w.down16.w) gemv_w16(w.down16, hn_, RW, z_, HCD_ROWS, m, st_);
    else gemv_w8(w.down, hn_, RW, z_, HCD_ROWS, m, st_);
    k_hc_mid<<<m, 384, 0, st_>>>(z_, zb_, inj_, m);
    KCHK("k_hc_mid");
    if (w.up16.w) gemv_w16(w.up16, zb_, HCU_K, gates_, RW, m, st_);
    else gemv_w8(w.up, zb_, HCU_K, gates_, RW, m, st_);
    k_hc_mix<<<m, 512, 0, st_>>>(gates_, hn_, x_, xh_);
    KCHK("k_hc_mix");
    (void)inject;
}

bool Worker::fz_allowed(int m) const {
    // parked (⏸ 2026-12-04): v2 5.92-5.99 vs 5.18-5.25 ms, pull 47.7 ms; FLASH_FZAR=1 (push) / 2 (pull) opt in
    static const bool on = env_int("FLASH_FZAR", 0) != 0;
    static const bool envok = env_int("FLASH_LL", 1) && env_int("QE_LL16", 1) == 1 && env_int("QE_AR_RSUM", 1) &&
                              !env_int("QE_AR_Q", 0) && !env_int("QE_AR_PROBE", 0) && env_int("QE_FAULT_SKIP_AR_RANK", -1) < 0;
    return on && envok && p_.ngpu == 2 && m <= 8 && !pf_ && hcs_ && !in_batch_ && comm_.p2p && !comm_.hview &&
           !(comm_.dxfer == kXferHost && comm_.dhost) && comm_.pll[0] && comm_.pll[1] && ctr_.epoch && !steer_w_ &&
           steer_pend_ < 0 && !nfl_d_ && !nfs_d_ && !cap_ && !dump_ && !dbgh_ && !ypend_ && (H / 16) * kFzWords <= (comm_.ll_hidden + 6) / 7 + (comm_.ll_hidden + 8) / 9;
}
bool Worker::fz_take(int m, int nblk) {
    if (!fz_mod_ || !fz_allowed(m)) return false;
    for (int g = 0; g < 4; g++) fz_.pll[g] = comm_.pll[g];
    fz_.epoch = ctr_.epoch;
    fz_.ngpu = p_.ngpu;
    fz_.rank = p_.rank;
    fz_.hwp = (comm_.ll_hidden + 6) / 7 + (comm_.ll_hidden + 8) / 9;  // pll_row_words
    fz_.idx = ll_idx_;  // the index hc_write's all-reduce would take
    static const int fzm = env_int("FLASH_FZAR", 0);
    fz_.pull = fzm == 2;
    fz_.tail = fzm == 3;  // [q35-arl] the producer's last block runs the all-reduce into y_
    fz_.sig = fzm == 4;   // [q35-ear] the all-reduce goes now, on a side stream, waiting on the producer's blocks
    if (fz_.sig) {
        CHECK(ear_cnt_ && ear_st_, "early all-reduce state");
        fz_.cnt = ear_cnt_;
        static const bool ll = env_int("FLASH_LL", 1);
        CUDA_CHECK(cudaEventRecord(ear_e0_, st_));
        CUDA_CHECK(cudaStreamWaitEvent(ear_st_, ear_e0_, 0));
        allreduce_set_early(ear_cnt_, nblk);
        allreduce_add(y_, part_, m, H, comm_, p_.rank, ctr_, ear_st_, nullptr, 0.f, nullptr, ll && m <= kMaxBatchRows ? ll_idx_ : -1);
        CUDA_CHECK(cudaEventRecord(ear_e1_, ear_st_));
    }
    if (fz_.tail) {
        CHECK(arl_cnt_, "tail all-reduce counter");
        fz_.cnt = arl_cnt_;
        fz_.y = y_;
        fz_.part = part_;
        fz_.h = H;
        fz_.coal = comm_.coal;
        fz_.clear = comm_.clear;
    }
    fz_cur_ = true;
    return true;
}

void Worker::hc_write(int m) {
    // y = sum of the cards' partials, then R_i += inj_i * y
    static const bool ll = env_int("FLASH_LL", 1);
    KCHK("before AR");
    // [qfn-bdec5-hcl2b] FLASH_HCL2B (default 1; 0 off): batched steps of >= 9 rows prefetch too (trunk_b sets next_hc_ there)
    static const bool hcl2b = env_int("FLASH_HCL2B", 1) != 0;
    const bool l2d = ((hcl2_ & 1) || (hcl2b && in_batch_ && m > 8)) && !pf_ && next_hc_ && next_hc_->fd.q && m <= DECM;
    if (l2d) {  // the next HC read's down weights into L2 while the (latency-bound) all-reduce runs
        CUDA_CHECK(cudaEventRecord(pfe0_, st_));
        CUDA_CHECK(cudaStreamWaitEvent(pfs_, pfe0_, 0));
        prefetch_l2(next_hc_->fd.q, (size_t)next_hc_->fd.n * next_hc_->fd.k, pfs_);
        CUDA_CHECK(cudaEventRecord(pfe1_, pfs_));
    }
    if (fz_cur_) {  // [q35-fzar] the producer pushed its tiles: the next HC read forms y from the words
        ll_idx_++;
        fz_cur_ = false;
        fz_pend_ = !fz_.tail && !fz_.sig;  // ([q35-arl] / [q35-ear]: y_ is formed by the producer's last block / the early AR)
        if (fz_.sig) CUDA_CHECK(cudaStreamWaitEvent(st_, ear_e1_, 0));
    } else if (p_.ngpu == 1) {
        // a 1-rank pipeline stage: no all-reduce. The partial IS the sum: the buffers swap roles, so the pending update
        // (R_i += inj_i * y, which clears y) reads the partial directly; the cleared buffer is the next producer's part_.
        // Two hc_write per layer (and per MTP block): the pointers are back in place at the end of every forward, also
        // for captured graphs.
        std::swap(y_, part_);
    } else {
        allreduce_add(y_, part_, m, H, comm_, p_.rank, ctr_, st_, nullptr, 0.f, nullptr, ll && m <= kMaxBatchRows ? ll_idx_++ : -1);
    }
    if (l2d) CUDA_CHECK(cudaStreamWaitEvent(st_, pfe1_, 0));
    next_hc_ = nullptr;
    fz_mod_ = false;
    KCHK("AR");
    ypend_ = true;  // R_i += inj_i * y: applied by the next HC read (fused) or flush_y
}

// [pfs-uout] review4 H1: a DeltaNet prefill chunk of m rows takes gdn()'s fused chunked path (FLASH_DNF, FLASH_DN_CHUNK,
// the a / b row layout) with the bf16 out norm (FLASH_DNO8 off): the only branch that can defer its out-projection.
// The same statics as gdn() reads (the defaults of the Flash-Next build: this path is Flash-Next only)
bool Worker::gdn_pf_unit_out(int m) const {
    const int vl = p_.v1 - p_.v0;
    static const int cmin = env_int("FLASH_DN_CHUNK", 64);
    static const bool dnf = env_int("FLASH_DNF", 1) != 0;
    static const bool dno8 = env_int("FLASH_DNO8", 0) != 0;
    return dnf && !dno8 && cmin > 0 && m >= cmin && dn_ab_ld(vl) == 2 * vl;
}
void Worker::gdn(Layer& L, int li, int pos, int m) {
    (void)li; (void)pos;
    const int vl = p_.v1 - p_.v0, kl = p_.k1 - p_.k0;
    const int ch = 2 * kl * DK + vl * DV, ld = ch + vl * DV;
    static const int pfx = env_int("FLASH_PFX", 0);  // debug: bit0 GDN, bit1 MoE pf paths off
    // [pfs-uin] this chunk's in-projection rows already computed with its unit's (proj_ points into uinp_ for this call)
    struct ProjBack { float*& p; float* v; ~ProjBack() { p = v; } } projback{proj_, proj_};
    const bool uin = pf_ && uin_L_ == &L && x_ >= uin_x0_ && x_ + (size_t)m * H <= uin_x0_ + (size_t)uin_n_ * H;
    if (uin) proj_ = uinp_ + (size_t)((x_ - uin_x0_) / H) * ld;
    if (pf_ && !(pfx & 1)) {  // prefill: tensor-core GEMMs, rows committed at once
        if (uin) {}
        else if (L.dn_in8.q) rows8(L.dn_in8, x_, H, proj_, ld, m, st_);
        else if (const W8 e = pf8(L.dn_in); e.q) rows8(e, x_, H, proj_, ld, m, st_);  // [q35-i4a-pf8]
        else gemm_w4(L.dn_in, x_, H, proj_, ld, m, st_);
        KCHK("dn pf in");
        gemv_w16_rows(L.dn_ab, x_, H, proj2_, dn_ab_ld(vl), m, st_);
        KCHK("dn pf ab");
        float* cv = qbuf_;
        static const int cmin = env_int("FLASH_DN_CHUNK", 64);  // 0: sequential
        // [q4dnf] FLASH_DNF (default 1; 0 off): the chunk prep computes conv + SiLU, q / k norms and decay / beta from
        // the in_proj rows itself (no cv / qk / gb round trip), bitwise the separate kernels; the history after it
        // (default on in both builds; QFN since [qfn4-pfq] with the F32 prep, QE_DNF_CHECK=1 compares it with the plain one)
#ifdef QE_Q35
        static const bool dnf = env_int("FLASH_DNF", 1) != 0;
        static const int dnf_prep2 = env_int("QE_DNF_PREP2", 3);
#else
        // [qfn4-pfq] QFN TP3 10K -1.2 %, 90K -1.0 %, bit-identical
        static const bool dnf = env_int("FLASH_DNF", 1) != 0;
        static const int dnf_prep2 = env_int("QE_DNF_PREP2", 0);
#endif
        static const bool dnf_chk = env_int("QE_DNF_CHECK", 0) != 0;
        if (dnf && cmin > 0 && m >= cmin && dn_ab_ld(vl) == 2 * vl) {
            float* o = gates_;
            k_dn_rec_d<<<dim3(vl, 16), 128, 0, st_>>>(cv, ch, kl, vl, p_.k0, p_.v0, proj2_, L.A, L.dtb, L.S, L.rec_pend,
                                                       posd_ + 1, stepc_, o, 0, true);
            KCHK("dn pf commit");
            ::DeltaShape s{};
            s.nk = kl;
            s.nv = vl;
            for (int h = 0; h < vl; h++) s.v2k[h] = (p_.v0 + h) / (LNV / LNK) - p_.k0;
            s.ab_pad = vl;  // (dn_ab_ld(vl) == 2 vl, see below)
            s.ab_splits = 1;
            s.ab_rows = m;
            s.lazy_t = 0;
            ::DnConvIn ci{};
            ci.proj = proj_;
            ci.ld = ld;
            ci.w = L.conv_w;
            ci.ab = proj2_;
            ci.A = L.A;
            ci.dt_bias = L.dtb;
            ci.hist32 = L.conv_hist;
            ci.pend = L.conv_pend;
            ci.pn = posd_ + 1;
            ci.prep2 = dnf_prep2;
#ifdef QE_Q35
            ci.scan_auto = true;  // [q4dnf-s64] the 64-column scan when the 32-column grid takes 2 waves (review2 M3)
#endif
            if (dnf_chk) {  // debug: the separate front end too, compared inside dn_core_chunked
                static bool said = false;
                if (!said) { said = true; fprintf(stderr, "[q4dnf] check mode: plain front end + compare (m %d)\n", m); }
                k_dn_conv_par<<<dim3((ch + 255) / 256, (m + 15) / 16), 256, 0, st_>>>(proj_, ld, ch, L.conv_w, L.conv_hist,
                                                                                     L.conv_pend, posd_ + 1, cv, m);
                k_dn_qk<<<dim3(m, kl + 1), 128, 0, st_>>>(cv, ch, kl, vl, p_.k0, p_.v0, proj2_, L.A, L.dtb, dnqk_, dngb_);
            }
            ::dn_core_chunked(dnf_chk ? cv : nullptr, ch, s, dnf_chk ? dnqk_ : nullptr, dnf_chk ? dngb_ : nullptr, L.S, 0,
                              zero_d_, m, o, st_, 0, false, &ci);
            KCHK("dn pf core fused");
            k_dn_conv_hist<<<(ch + 255) / 256, 256, 0, st_>>>(proj_, ld, ch, L.conv_hist, L.conv_pend, posd_ + 1, m);
            KCHK("dn pf conv hist");
            // [q4dnf-o8] FLASH_DNO8 (default 1; 0 off): the out norm writes out_proj's R8 activations (no bf16 ab_ pass)
#ifdef QE_Q35
            static const bool dno8 = env_int("FLASH_DNO8", 1) != 0;
#else
            static const bool dno8 = env_int("FLASH_DNO8", 0) != 0;  // (QFN: opt-in, review2 M2)
#endif
            // [q35-i4a-pf8] an INT4 out_proj takes the same path on its INT8 expansion
            const W8 o8 = L.dn_out8.q ? L.dn_out8 : (dno8 ? pf8(L.dn_out) : W8{});
            int8_t* xq = dno8 && o8.q ? rows8_ws(o8, vl * DV, m, st_) : nullptr;
            if (xq) {
                lend_use(xq, (size_t)m * vl * DV + (size_t)m * vl * 8, "row GEMM workspace (pfact_)");
#ifdef QE_Q35
                static const bool dno8w = env_int("FLASH_DNO8W", 1) != 0;  // warp per (row, head); 0: block per
#else
                static const bool dno8w = env_int("FLASH_DNO8W", 0) != 0;
#endif
                if (dno8w)
                    k_dn_out_r8w<<<(m * vl + 7) / 8, 256, 0, st_>>>(o, proj_ + ch, ld, L.dn_norm, vl, m, xq,
                                                                     reinterpret_cast<float2*>(xq + (size_t)m * vl * DV));
                else
                    k_dn_out_r8<<<dim3(vl, m), 128, 0, st_>>>(o, proj_ + ch, ld, L.dn_norm, vl, xq,
                                                              reinterpret_cast<float2*>(xq + (size_t)m * vl * DV));
                KCHK("dn pf out r8");
                rows8(o8, ab_, vl * DV, part_, H, m, st_, true);
                return;
            }
            if (uin && uout_ && L.dn_out8.q) {  // [pfs-uout] the out-norm rows into the unit buffer; the out-projection
                                                 // runs once for the unit after its last chunk (trunk_batch_sp)
                k_dn_out<<<dim3(vl, m), 128, 0, st_>>>(o, proj_ + ch, ld, L.dn_norm, vl, nullptr, vl * DV,
                                                       uab_ + (size_t)((x_ - uin_x0_) / H) * vl * DV);
                KCHK("dn pf (unit out)");
                return;
            }
            k_dn_out<<<dim3(vl, m), 128, 0, st_>>>(o, proj_ + ch, ld, L.dn_norm, vl, nullptr, vl * DV, ab_);
            KCHK("dn pf");
            if (L.dn_out8.q) rows8(L.dn_out8, ab_, vl * DV, part_, H, m, st_);
            else if (o8.q) rows8(o8, ab_, vl * DV, part_, H, m, st_);  // [q35-i4a-pf8]
            else gemm_w4(L.dn_out, ab_, vl * DV, part_, H, m, st_);
            return;
        }
        CHECK(!(uin && uout_), "flash: [pfs-uout] chunk of %d rows outside the deferred out-projection path", m);
        if (m >= 16) {  // rows in parallel, then the new history
            k_dn_conv_par<<<dim3((ch + 255) / 256, (m + 15) / 16), 256, 0, st_>>>(proj_, ld, ch, L.conv_w, L.conv_hist, L.conv_pend,
                                                                             posd_ + 1, cv, m);
            k_dn_conv_hist<<<(ch + 255) / 256, 256, 0, st_>>>(proj_, ld, ch, L.conv_hist, L.conv_pend, posd_ + 1, m);
            KCHK("dn pf conv");
        } else
        k_dn_conv_d<<<(ch + 255) / 256, 256, 0, st_>>>(proj_, ld, ch, L.conv_w, L.conv_hist, L.conv_pend, posd_ + 1, cv, m, true);
        float* o = gates_;
        if (cmin > 0 && m >= cmin) {  // chunked (WY) delta rule on tensor cores (dn_chunk.cu of the 27B engine)
            // rows of a previous forward still pending: commit them first (m = 0: commit + state write only)
            k_dn_rec_d<<<dim3(vl, 16), 128, 0, st_>>>(cv, ch, kl, vl, p_.k0, p_.v0, proj2_, L.A, L.dtb, L.S, L.rec_pend,
                                                       posd_ + 1, stepc_, o, 0, true);
            KCHK("dn pf commit");
            ::DeltaShape s{};
            s.nk = kl;
            s.nv = vl;
            for (int h = 0; h < vl; h++) s.v2k[h] = (p_.v0 + h) / (LNV / LNK) - p_.k0;
            // ab_pad = vl matches the a/b rows only while dn_ab_ld(vl) == 2 * vl (TP1-3): at TP4 the rows are
            // [b vl][a vl][8 zero pad], not [b ab_pad][a ab_pad]; this fused path is not taken by Flash-Next today
            s.ab_pad = vl;
            s.ab_splits = 1;
            s.ab_rows = m;
            s.lazy_t = 0;
            k_dn_qk<<<dim3(m, kl + 1), 128, 0, st_>>>(cv, ch, kl, vl, p_.k0, p_.v0, proj2_, L.A, L.dtb, dnqk_, dngb_);
            KCHK("dn pf qk");
            ::dn_core_chunked(cv, ch, s, dnqk_, dngb_, L.S, 0, zero_d_, m, o, st_, 0);
            KCHK("dn pf core");
        } else
        k_dn_rec_d<<<dim3(vl, 16), 128, 0, st_>>>(cv, ch, kl, vl, p_.k0, p_.v0, proj2_, L.A, L.dtb, L.S, L.rec_pend,
                                                   posd_ + 1, stepc_, o, m, true);
        k_dn_out<<<dim3(vl, m), 128, 0, st_>>>(o, proj_ + ch, ld, L.dn_norm, vl, nullptr, vl * DV, ab_);
        KCHK("dn pf");
        if (L.dn_out8.q) rows8(L.dn_out8, ab_, vl * DV, part_, H, m, st_);
        else if (const W8 e = pf8(L.dn_out); e.q) rows8(e, ab_, vl * DV, part_, H, m, st_);  // [q35-i4a-pf8]
        else gemm_w4(L.dn_out, ab_, vl * DV, part_, H, m, st_);
        return;
    }
    static const bool abpe = env_int("FLASH_DNAB_PAR", 1);
    const bool abp = abpe && m <= 8;  // server agent c=8 (m = 32): 795 -> 642 tok/s with the side branch at every m
    if (abp) {  // the small a/b GEMV (2 blocks) on a side branch next to the in-projection
        CUDA_CHECK(cudaEventRecord(pfe0_, st_));
        CUDA_CHECK(cudaStreamWaitEvent(pfs_, pfe0_, 0));
        gemv_w16(L.dn_ab, x_, H, proj2_, dn_ab_ld(vl), m, pfs_);
        CUDA_CHECK(cudaEventRecord(pfe1_, pfs_));
    }
    float* cv = qbuf_;
    // [q35-dnconvf] in-projection + causal conv in one launch (bit-identical; FLASH_DNCONVF=0: two kernels)
#ifdef QE_Q35
    static const bool convf = env_int("FLASH_DNCONVF", 1) != 0;
#else
    // [qfn4-dnconvf] QFN c=1 code 384 k 3: TP3 GPU step 7.93 -> 7.80 ms, TP2 11.42 -> 11.24 ms, bit-identical
    static const bool convf = env_int("FLASH_DNCONVF", 1) != 0;
#endif
    const bool cf = convf && L.dn_in8.q && m <= 8 && !(g_rows_min > 0 && m >= g_rows_min) && ch % 16 == 0;
    if (cf) {
        W8ConvArgs ca;
        ca.cw = L.conv_w; ca.hist = L.conv_hist; ca.pend = L.conv_pend; ca.pn = posd_ + 1; ca.out = cv; ca.ch = ch;
        gemv_w8_conv(L.dn_in8, x_, H, proj_, ld, m, st_, ca);
    } else if (L.dn_in8.q) gemv_w8_rows(L.dn_in8, x_, H, proj_, ld, m, st_);
    else gemv_w4h(L.dn_in, xh_, H, proj_, ld, m, st_);
    if (!abp) gemv_w16(L.dn_ab, x_, H, proj2_, dn_ab_ld(vl), m, st_);
    if (!cf) {
        k_dn_conv_d<<<(ch + 255) / 256, 256, 0, st_>>>(proj_, ld, ch, L.conv_w, L.conv_hist, L.conv_pend, posd_ + 1, cv, m);
        KCHK("k_dn_conv_d");
    }
    if (abp) CUDA_CHECK(cudaStreamWaitEvent(st_, pfe1_, 0));
    nfs(proj_, (size_t)m * ld, 0, 11);  // [i73-sm120] FLASH_NF_SITES
    nfs(cv, (size_t)m * ch, 0, 12);
    nfs(proj2_, (size_t)m * dn_ab_ld(vl), 0, 13);
    float* o = gates_;  // [m][vl][128]
#ifdef QE_Q35
    static const bool dnf = env_int("FLASH_DN_FUSE", 1);  // [q35-dnfuse] k_dn_out inside k_dn_rec_d (bit-identical); 0: two kernels
#else
    static const bool dnf = env_int("FLASH_DN_FUSE", 0);
#endif
    if (dnf && L.dn_out8.q && dnctr_) {
        tail_pf(L.dn_out8, m);  // [qfn-tailpf] the out_proj weights, from the fused kernel's blocks
        k_dn_rec_d<true><<<dim3(vl, 16), 128, 0, st_>>>(cv, ch, kl, vl, p_.k0, p_.v0, proj2_, L.A, L.dtb, L.S, L.rec_pend,
                                                         posd_ + 1, stepc_, o, m, false, proj_ + ch, ld, L.dn_norm, ab_, vl * DV,
                                                         dnctr_, tpf_p_, tpf_b_);
        tpf_p_ = nullptr; tpf_b_ = 0;
        KCHK("k_dn_rec_d fused");
        nfs(o, (size_t)m * vl * DV, 0, 14);  // [i73-sm120]
        nfs(ab_, (size_t)m * vl * DV, 1, 15);
        if (fz_take(m, L.dn_out8.n / 16)) gemv_w8_push(L.dn_out8, ab_, vl * DV, part_, H, m, st_, fz_);  // [q35-fzar]
        else gemv_w8_rows(L.dn_out8, ab_, vl * DV, part_, H, m, st_);
        return;
    }
    k_dn_rec_d<<<dim3(vl, 16), 128, 0, st_>>>(cv, ch, kl, vl, p_.k0, p_.v0, proj2_, L.A, L.dtb, L.S, L.rec_pend,
                                               posd_ + 1, stepc_, o, m);
    KCHK("k_dn_rec_d");
    if (L.dn_out8.q) {
        tail_pf(L.dn_out8, m);  // [qfn-tailpf] the out_proj weights, from k_dn_out's tail
        k_dn_out<<<dim3(vl, m), 128, 0, st_>>>(o, proj_ + ch, ld, L.dn_norm, vl, nullptr, vl * DV, ab_, tpf_p_, tpf_b_);
        tpf_p_ = nullptr; tpf_b_ = 0;
        KCHK("k_dn_out");
        nfs(o, (size_t)m * vl * DV, 0, 14);  // [i73-sm120]
        nfs(ab_, (size_t)m * vl * DV, 1, 15);
        gemv_w8_rows(L.dn_out8, ab_, vl * DV, part_, H, m, st_);
    } else {
    k_dn_out<<<dim3(vl, m), 128, 0, st_>>>(o, proj_ + ch, ld, L.dn_norm, vl, ah_, vl * DV);
    KCHK("k_dn_out");
    nfs(o, (size_t)m * vl * DV, 0, 14);  // [i73-sm120]
    nfs(ah_, (size_t)m * vl * DV, 2, 15);
    gemv_w4h(L.dn_out, ah_, vl * DV, part_, H, m, st_);
    }
    KCHK("dn_out gemv");
}

// k_idx_local threads per row block ([qfn-idx-lt512], tools/mb/mb_idxsel.cu): 512 for prefill rows (rows > DECM; a row's
// radix passes are latency-bound, 20K / 61K GK 50 -> 32 / 103 -> 86 us per 512-row launch), 1024 for decode / MTP /
// batched-step launches of <= 32 rows (16 rows: 10.1 vs 12.2 us at 1024 / 512). FLASH_IDX_LT=1024: the former launch
// everywhere. (The warp digit scan in radix_kth itself has no off-switch: it equals the serial scan.)
static int idx_local_threads(int rows) {
    static const int lt = std::min(1024, std::max(64, env_int("FLASH_IDX_LT", 512) / 32 * 32));
    return rows > DECM ? lt : 1024;
}
// KV1 attention layout (k_qsa_dec<true>, 2 blocks per SM) for prefill rows and, by kv1_dec, decode / verify launches of
// > 16 rows: decided once per worker, by whichever path launches k_qsa_dec first (qsa() or the batched qsa_b(), review L1).
// Off when another rank of this TP group shares the card (TP4 on 3 cards): KV1 blocks spin on the peers' q flags and take
// every SM's registers, so the same-card peer's q producer could not run (qfn-vram-ec review M1).
void Worker::qd_kv1_decide() {
    if (qd_kv1_ >= 0) return;
    int same = 0;
    for (int g = 0; g < p_.ngpu; g++) same += comm_.dev[g] == dev_;
    qd_kv1_ = env_int("FLASH_QD_KV1", 1) != 0 && same == 1;
    if (p_.rank == 0 || same > 1) {
        int nb = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k_qsa_dec<true>, 128, QD_SMEM1));
        const int kd = kv1_dec_mode();
        fprintf(stderr, "[flash] rank %d attention layout: %s (KV1 occupancy %d blocks per SM)\n", p_.rank,
                !qd_kv1_ ? (same > 1 ? "decode layout everywhere, a TP peer shares this card" : "decode layout everywhere, FLASH_QD_KV1=0")
                : kd == 0 ? "KV1 for prefill rows, decode layout for decode / verify (FLASH_QD_KV1_DEC=0)"
                : kd == 2 ? "KV1 for prefill rows and every decode / verify launch (FLASH_QD_KV1_DEC=2)"
                          : "KV1 for prefill rows and decode / verify launches of > 16 rows",
                nb);
    }
}

// [qfn-mtp-1row] the MTP layer's rows of a prefill batch that feeds no draft (not the prompt's last batch): only what
// later positions read, i.e. the QSA K/V rows and the indexer keys, with the same kernels and arguments as qsa()
// (bit-identical cache rows); no attention, no exchanges (every card skips the same work), no o_proj.
// KEEP IN SYNC with the K/V + indexer-key launches at the top of qsa() (a change to one alone desyncs the MTP cache).
void Worker::qsa_kv(Layer& L, int m) {
    lend_use(proj_, (size_t)m * L.qkv.n * 4, "QSA proj rows");
    const int ql = p_.q1 - p_.q0;
    const int ld = L.qkv.n;
    qsa_proj(L.qkv, L.qkv4, x_, xh_, H, proj_, ld, m);
    gemv_w16_rows(L.idx, x_, H, proj2_, (IDX_NH + 1) * IDX_HD, m, st_);
    const int nqp = qsa_a_ ? NQ : ql, qh0 = qsa_a_ ? 0 : p_.q0;
    (kv4_ ? k_qsa_prep<true> : k_qsa_prep<false>)<<<dim3(nqp + 4, m), 256, 0, st_>>>(proj_, ld, L.q_norm, L.k_norm, curpos_, qbuf_, L.kc, L.vc, L.ks, L.vs, p_,
                                                   nqp, qh0, nullptr, rbcur_, nullptr, kvmap(L), QllSend());
    KCHK("k_qsa_prep (kv only)");
    if (m > 8) {
        k_idx_prep_rows<<<m, IDX_HD, 0, st_>>>(proj2_, (IDX_NH + 1) * IDX_HD, L.iq_norm, L.ik_norm, curpos_, gates_, L.ik_tail, L.ikb, p_, rbcur_);
        k_idx_tail<<<1, IDX_HD, 0, st_>>>(proj2_, (IDX_NH + 1) * IDX_HD, curpos_, L.ik_tail, m);
    } else
        k_idx_prep<<<1, IDX_HD, 0, st_>>>(proj2_, (IDX_NH + 1) * IDX_HD, L.iq_norm, L.ik_norm, curpos_, gates_, L.ik_tail, L.ikb, p_, m, rbcur_);
    KCHK("k_idx_prep (kv only)");
}

// [e-idxtile] decode / verify rows (2..8 of one sequence): the indexer scores by the rows x blocks tile kernel
// (k_idx_score_t: the index keys read once per step (tiles of 4 / 8 rows) instead of once per row; the same fp32 arithmetic per score, so
// the same scores and blocks). At 504K on 2 cards k_idx_score read the keys once per row: 1.35 of a 9.9 ms step.
// FLASH_IDX_TILE_DEC: default 1 (=0 off; Linux Qwen4 TP2 decode 500K +11 %, 1M +18 %, 32K flat, bit-exact)
static bool idx_tile_dec() {
    static const bool on = env_int("FLASH_IDX_TILE_DEC", 1) != 0;
    return on;
}
// [e-idxsel-tp] decode rows on 2+ TP ranks: the block selection's compaction over segments (k_idx_thr + k_idx_select_seg)
// instead of one k_idx_select block per row; the same threshold and list. FLASH_IDX_SELSEG_TP: default 1 (=0 off; needs
// the decode indexer segments, FLASH_IDX_SEG: on in the Qwen4 build, off in the Flash-Next build, so a no-op there)
static bool idx_selseg_tp() {
    static const bool on = env_int("FLASH_IDX_SELSEG_TP", 1) != 0;
    return on;
}

// [pr45] the chunk position the debug probes (FLASH_QPF_NAN, FLASH_QPF_CMP) print: where the layers' position pointer
// (curpos_: the trunk's posd_, the MTP block's mposd_ = cposd_ + 2 c in prefill_batch_mtp) points into the chunk table
// cposd_, the host copy of that entry; -1 where it does not (prefill_body, prefill_mtp: posd_ is its own buffer, no
// staged position). Before, the probes indexed cposh_ by posd_ - cposd_ on every path: a host read far outside cposh_
// off the chunked trunk path (PR #45 by aarisr; findings F1-F6 of)
int Worker::probe_chunk_pos() const {
    const uintptr_t p = (uintptr_t)curpos_, a = (uintptr_t)cposd_;  // (integers: < / >= across allocations is unspecified)
    if (!cposd_ || !cposh_ || p < a || p >= a + (size_t)2 * cpos_n_ * sizeof(int)) return -1;
    return cposh_[((p - a) / sizeof(int)) & ~(size_t)1];  // ([chunk][pos, commit]: the pos entry)
}

void Worker::qsa(Layer& L, int li, int pos, int m) {
    (void)li; (void)pos;
    float* const proj0 = proj_;
    float* const ax0 = attn_x_;
    if (qsa_split_ && qsa_buf_) { proj_ = projB_; attn_x_ = attnB_; }
    if (pf_) { lend_use(proj_, (size_t)m * L.qkv.n * 4, "QSA proj rows"); lend_use(attn_x_, (size_t)m * NQ * (HD + 2) * 4, "QSA attention partials"); }
    CHECK(!qsa_split_ || !qsa_buf_ || L.qkv.n <= (qsa_a_ ? NQ : p_.q1 - p_.q0) * HD + (p_.q1 - p_.q0) * HD + 2 * NKV * HD,
          "flash: QSA rows %d past the slot-1 projection buffer", L.qkv.n);
    struct Restore { Worker* w; float* p; float* a; ~Restore() { w->proj_ = p; w->attn_x_ = a; } } restore{this, proj0, ax0};
    if (qsa_split_) qpend_[qsa_buf_].L = nullptr;
    qsa_deferred_ = false;
    const int ql = p_.q1 - p_.q0;
    const int ld = L.qkv.n;
    // decode: the indexer projection + key prep on a graph side branch (only the block selection and later steps use
    // them), joined before the selection or at the end of the layer
    static const bool ipar = env_int("FLASH_IDX_PAR", 1);
    const bool ip = ipar && !pf_ && m <= 8 && !dbgh_;
    cudaStream_t ist = ip ? pfs_ : st_;
    if (ip) {
        CUDA_CHECK(cudaEventRecord(pfe0_, st_));
        CUDA_CHECK(cudaStreamWaitEvent(pfs_, pfe0_, 0));
        gemv_w16_rows(L.idx, x_, H, proj2_, (IDX_NH + 1) * IDX_HD, m, ist);
        k_idx_prep<<<1, IDX_HD, 0, ist>>>(proj2_, (IDX_NH + 1) * IDX_HD, L.iq_norm, L.ik_norm, curpos_, gates_, L.ik_tail, L.ikb, p_, m, rbcur_);
        CUDA_CHECK(cudaEventRecord(pfe1_, pfs_));
    }
    bool ijoined = !ip;
    // (KEEP IN SYNC: qsa_kv repeats the K/V + indexer-key launches below for MTP rows that feed no draft)
    qsa_proj(L.qkv, L.qkv4, x_, xh_, H, proj_, ld, m);
    if (!pf_) nfs(proj_, (size_t)m * ld, 0, 21);  // [i73-sm120] FLASH_NF_SITES
    if (!ip) gemv_w16_rows(L.idx, x_, H, proj2_, (IDX_NH + 1) * IDX_HD, m, st_);
    const int nqp = qsa_a_ ? NQ : ql, qh0 = qsa_a_ ? 0 : p_.q0;
    // [q35-xll] the q send fused into k_qsa_prep (2 ranks, decode, the tagged-word path of the q exchange below)
    static const bool qx16_dec0 = env_int("FLASH_QX16_DEC", 1), qxprep = env_int("FLASH_QXPREP", 1);
    qsendf_ = qxprep && xll_on() && comm_.p2p && dec_k_ && xll_ranks_ok(p_) && m <= 8 && !pf_ && !qsa_a_ && !dhx_ && qx16_dec0 &&
              !(pf_ && env_str("FLASH_DEC_NOPF"));
    QllSend qsend;
    if (qsendf_) {
        for (int g = 0; g < p_.ngpu; g++) if (g != p_.rank) qsend.xd[g] = xqpr_[g];  // [qfn4-xllf3] every peer
        qsend.rw = QPC(p_) * kQllHW;
        qsend.xseq = xqseq_;
        qsend.slot_floats = (size_t)p_.ngpu * XROWS * qper(p_);
        qsend.rank_off = (size_t)p_.rank * XROWS * qper(p_);
        qsend.slot_mask = XSLOT - 1;
    }
    (kv4_ ? k_qsa_prep<true> : k_qsa_prep<false>)<<<dim3(nqp + 4, m), 256, 0, st_>>>(proj_, ld, L.q_norm, L.k_norm, curpos_, qbuf_, L.kc, L.vc, L.ks, L.vs, p_,
                                                   nqp, qh0, nullptr, rbcur_, nullptr, kvmap(L), qsend);
    KCHK("k_qsa_prep");
    unsigned long long* dh = (dbgh_ && pf_ && li >= 0 && li < LAYERS) ? dbgh_ + li * DBGK : nullptr;
    if (dh) {
        k_dbg_hash<<<64, 256, 0, st_>>>(reinterpret_cast<const unsigned*>(x_), (size_t)m * H / 2, dh + 4);
        k_dbg_hash<<<64, 256, 0, st_>>>(reinterpret_cast<const unsigned*>(proj_), (size_t)m * ld, dh + 5);
        k_dbg_hash<<<64, 256, 0, st_>>>(reinterpret_cast<const unsigned*>(proj2_), (size_t)m * (IDX_NH + 1) * IDX_HD, dh + 6);
        k_dbg_hash<<<64, 256, 0, st_>>>(reinterpret_cast<const unsigned*>(qbuf_), (size_t)m * (NQ + 4) * HD, dh + 7);
    }
    if (ip) {
    } else if (m > 8) {
        k_idx_prep_rows<<<m, IDX_HD, 0, st_>>>(proj2_, (IDX_NH + 1) * IDX_HD, L.iq_norm, L.ik_norm, curpos_, gates_, L.ik_tail, L.ikb, p_, rbcur_);
        k_idx_tail<<<1, IDX_HD, 0, st_>>>(proj2_, (IDX_NH + 1) * IDX_HD, curpos_, L.ik_tail, m);
    } else
        k_idx_prep<<<1, IDX_HD, 0, st_>>>(proj2_, (IDX_NH + 1) * IDX_HD, L.iq_norm, L.ik_norm, curpos_, gates_, L.ik_tail, L.ikb, p_, m, rbcur_);
    KCHK("k_idx_prep");
    if (m > DECM) k_possub<<<1, 32, 0, st_>>>(possub_, curpos_, (m + DECM - 1) / DECM);
    // [xp2p-ignore] FLASH_XP2P=0 (an old internal A/B switch, never supported) took an unmaintained exchange path that
    // writes to a wrong address (illegal address in the first prefill, #74): ignored, the exchange path follows the cards
    static const bool p2p = [] {
        if (env_str("FLASH_XP2P")) fprintf(stderr, "[flash] warning: FLASH_XP2P is an internal test switch, not supported: ignored\n");
        return true;
    }();
    const int lbmax = lbc_;
    // attention over the chunk at once; with block selection in sub-chunks of DECM rows (its buffers are DECM rows)
    static const bool selsub = env_int("FLASH_SEL_SUB", 0);  // old: selection per 32 rows
    const int sub = sel_on_ && selsub ? DECM : kIdxRows;  // ([q4pf-pfm-lend] Qwen4: 512-row indexer / attention sub-chunks)
    for (int t0 = 0; t0 < m; t0 += sub) {
        const int mr = std::min(sub, m - t0);
        const int* pp = t0 > 0 ? possub_ + t0 / DECM : curpos_;
        float* qb = qbuf_ + (size_t)t0 * (NQ + 4) * HD;
        static const bool tc_on = env_int("FLASH_ATTN_TC", 2) == 2;
        static const bool x16_on = env_int("FLASH_X16", 1);  // fp16 exchanges (prefill)
        // decode / verify rows (not prefill): m > 8 rows (lookup drafts) take the m <= 8 kernels (k_qsa_dec, fp32 partial
        // exchange), so a row's attention does not depend on the step's row count ([qfn-boot-det] M1; FLASH_DEC_INV=0: off)
        static const bool dec_inv = env_int("FLASH_DEC_INV", 1);
        const bool dinv = dec_inv && !pf_;
        const bool x16 = tc_on && x16_on && !sel_on_ && mr > 8 && !qsa_a_ && !dinv;
        // the partial-output exchange does not depend on the attention kernel: fp16 also with block selection
        const bool x16o = x16_on && mr > 8 && !qsa_a_ && !dinv;
        // (4-bit KV: kv4_mode keeps FP8 for every environment that picks a kernel without a 4-bit reader: FLASH_QSA_A,
        // FLASH_ATTN_TC != 2, FLASH_ATTN_DEC=0, FLASH_DEC_NOPF; the branches below that read fp8 rows are not reached)
        CHECK(!kv4_ || !qsa_a_, "flash: 4-bit KV with FLASH_QSA_A (kv4_mode should have kept FP8)");
        if (qsa_a_) {
            k_qsa_attn<<<dim3(NQ, mr), 256, 0, st_>>>(qb, L.kc, L.vc, L.ks, L.vs, pp, attn_x_, p_, rbcur_);
        } else {
            Xchg xq;
            // decode / verify rows, direct sends: host-memory slots when the decode collectives go through host memory
            const bool qdh = dhx_ && !pf_ && !(xstage_ && xout_ && mr > 8);
            for (int g = 0; g < p_.ngpu; g++) { xq.recv[g] = qdh ? xqprH_[g] : xqpr_[g]; xq.flags[g] = qdh ? xqpfH_[g] : xqpf_[g]; }
            if (xqrecvd_ && xstage_ && xout_ && mr > 8) {  // staged without peer access: device slots (and flags)
                xq.recv[p_.rank] = xqrecvd_;
                if (xqflagd_) xq.flags[p_.rank] = xqflagd_;
            }
            xq.seq = xqseq_;
            xq.done = xqdone_;
            xq.scnt = xqscnt_;
            {  // debug: FLASH_SPIN_RANK=r,ns delays rank r before each attention exchange (cross-card skew stress)
                static int sr = -1, sns = 0, sph = 0;
                static bool init = false;
                if (!init) { init = true; if (const char* e = env_str("FLASH_SPIN_RANK")) sscanf(e, "%d,%d,%d", &sr, &sns, &sph); }
                if (sr == p_.rank && sns > 0) k_spin<<<1, 1, 0, st_>>>(sns);
            }
            // block selection reads q in k_qsa_dec, which takes the peers' rows as fp16 too (x16o)
            // decode / MTP rows (mr <= 8, always k_qsa_dec): the peers' q as fp16 too (FLASH_QX16_DEC, default 1): k_qsa_dec
            // converts fp32 q to the same fp16 (q / 16) values, so the result is bit-identical with half the bytes
            static const bool qx16_dec = env_int("FLASH_QX16_DEC", 1);
            const bool q16 = x16 || (x16o && sel_on_ && dec_k_ && mr <= XROWS && !(pf_ && env_str("FLASH_DEC_NOPF"))) ||
                             (qx16_dec && dec_k_ && mr <= 8 && !(pf_ && env_str("FLASH_DEC_NOPF")));
            // staged prefill transfers (FLASH_COMM ce / host): the rows go into the outbox, then by copies
            const int qpar = xstage_ ? (++xq_k_) & (XSLOT - 1) : 0;  // the consumers' slot s & (XSLOT - 1)
            const bool qstg = xstage_ && xout_ && mr > 8;
            const Xchg xqs = qstg ? xchg_outbox(0, xq, qpar, qper(p_)) : xq;
            if (!pf_ && !qdh && !qstg && p_.ngpu > 1) comm_test_spin(st_);  // test (QE_DECODE_TEST_STORE_US): store stall
            // prefill with block selection: the q exchange on a side stream, under the indexer's score / selection
            // (joined before the attention, which waits for the peers' q anyway)
            // (opt-in: CE 16K -3 %, P2P neutral, host staging slower; with CE, 2 of 10 det 16K runs differed from the
            // reference, cause not found, 0 of 6 without it)
            static const bool qside_on = env_int("FLASH_QX_SIDE", 0);
            const bool qside = qside_on && pf_ && sel_on_ && mr > 8 && !dh;
            cudaStream_t qs = st_;
            if (qside) {
                CUDA_CHECK(cudaEventRecord(pfq0_, st_));
                CUDA_CHECK(cudaStreamWaitEvent(pfs_, pfq0_, 0));
                qs = pfs_;
            }
            // FLASH_QX_LOCAL: the peers' heads' q from this card's own x rows into its receive slot (+ its own flags)
            const bool qloc = qx_on_ && (L.qx.q || L.qx4.q) && pf_ && q16 && mr > 8 && t0 == 0 && mr == m && !qside;  // (mr > 8: not the decode fp16 term)
            if (qloc) {
                const int nqx = (NQ - ql) * HD;
                qsa_proj(L.qx, L.qx4, x_, nullptr, H, qxb_, nqx, m);
                for (int g = 0, j = 0; g < p_.ngpu; g++) {
                    if (g == p_.rank) continue;
                    const int nh = q_count(g, p_.ngpu);
                    (kv4_ ? k_qsa_prep<true> : k_qsa_prep<false>)<<<dim3(nh, m), 256, 0, st_>>>(qxb_ + (size_t)j * HD, nqx, L.q_norm, L.k_norm, curpos_,
                                                             qbuf_, L.kc, L.vc, L.ks, L.vs, p_, nh, q_begin(g, p_.ngpu),
                                                             nullptr, rbcur_, nullptr, kvmap(L), QllSend());
                    j += nh;
                }
                k_qxlocal16<<<dim3(p_.ngpu - 1, std::min(16, (mr + 3) / 4)), 256, 0, st_>>>(qb, mr, xq, p_);
                KCHK("q local");
            } else {
            xb_add(XB_Q, (size_t)mr * qper(p_) * (q16 ? 2 : 4) * (p_.ngpu - 1));
            if (p_.ngpu < 2) {}  // pipeline stage (1 rank): every head is local, nothing to send
            // [qfn4-xllq3] ranks by xll_ranks_ok (QFN TP3: 8 q heads per card)
            else if (q16 && (qll_cur_ = xll_on() && comm_.p2p && dec_k_ && xll_ranks_ok(p_) && mr <= 8 && !pf_ && !qstg && !qside && !qdh && !qsa_a_)) {  // [q35-xll]
                CHECK(!qsendf_ || (t0 == 0 && mr == m), "fused q send: one decode chunk");
                if (!qsendf_) k_qxsend16_ll<<<dim3(p_.ngpu - 1, xs_blocks(mr)), 256, 0, qs>>>(qb, mr, xqs, p_);
            } else if (q16) {
                CHECK(!qsendf_, "fused q send without the tagged q path");
                k_qxsend16<<<dim3(p_.ngpu - 1, xs_blocks(mr)), 256, 0, qs>>>(qb, mr, xqs, p_);
            } else {
                CHECK(!qsendf_, "fused q send without the tagged q path");
                k_qxsend<<<dim3(p_.ngpu - 1, xs_blocks(mr)), 256, 0, qs>>>(qb, mr, xqs, p_);
            }
            KCHK("k_qxsend");
            if (qstg) xchg_send(0, xq, qpar, mr, (size_t)qper(p_) * (q16 ? 2 : 4), qper(p_), qs);
            }
            if (qside) CUDA_CHECK(cudaEventRecord(pfq1_, pfs_));
            if (sel_on_) {  // context beyond 2051 tokens: indexer top-512 block selection
                if (!ijoined) { CUDA_CHECK(cudaStreamWaitEvent(st_, pfe1_, 0)); ijoined = true; }
                Xchg xi;
                const bool idh = dhx_ && !pf_ && !(xstage_ && xouti_ && comm_.xfer == kXferCE);  // (as qdh)
                for (int g = 0; g < p_.ngpu; g++) { xi.recv[g] = idh ? xiprH_[g] : xipr_[g]; xi.flags[g] = idh ? xipfH_[g] : xipf_[g]; }
                xi.seq = xiseq_;
                xi.done = xidone_;
                const float* iq = gates_ + (size_t)t0 * IDX_NH * IDX_HD;
                static const bool ist = env_int("FLASH_IDX_TILE", 1);
                // [fp-idxtc] tensor-core scores (bf16 MMA, q hi + lo) for every prefill row, whatever its chunk size, so
                // a position gets the same scores (and blocks) however the prompt was split (cold, prefix-cache resume,
                // multi-prompt segments, short tails). Decode / verify / MTP-draft rows keep the fp32 kernels: a row's
                // scores differ (~1e-6) between being prefilled and being decoded (review M2). FLASH_IDX_TC=0: master's
                // fp32 path; FLASH_IDX_TILE=0 turns off both the tile and the tensor-core kernel (FLASH_IDX_TC then no-op)
                static const bool itc = env_int("FLASH_IDX_TC", 1);
                if (itc && pf_ && ist)
                    k_idx_score_mma<<<dim3((lbmax + IT_BLK - 1) / IT_BLK, (mr + IT_ROWS - 1) / IT_ROWS), 256, IT_SMEM, st_>>>(L.ikb, iq, pp, p_, lbmax, mr, iscore_, rbcur_);
                else if (ist && mr > 8)  // rows x blocks tiles: keys read once per 16 rows
                    k_idx_score_t<<<dim3((lbmax + IS_BLK - 1) / IS_BLK, (mr + IS_ROWS - 1) / IS_ROWS), 256, IS_SMEM, st_>>>(L.ikb, iq, pp, p_, lbmax, mr, iscore_, rbcur_);
                else if (ist && mr >= 2 && idx_tile_dec())  // [e-idxtile] decode rows: tiles of 4 / 8 rows, keys read once
                    (mr <= 4 ? k_idx_score_t<4> : k_idx_score_t<8>)<<<dim3((lbmax + IS_BLK - 1) / IS_BLK, 1), 256, IS_SMEM, st_>>>(L.ikb, iq, pp, p_, lbmax, mr, iscore_, rbcur_);
                else
                k_idx_score<<<dim3((lbmax + 255) / 256, mr), 256, 0, st_>>>(L.ikb, iq, pp, p_, lbmax, iscore_, nullptr, rbcur_);
                KCHK("k_idx_score");
                // [q4pf-idxsel1] one rank, prefill rows: local top + selection in one kernel (bit-identical);
                // FLASH_IDX_SEL1=0 off (default on in the Qwen4 build)
#ifdef QE_Q35
                static const bool sel1_on = env_int("FLASH_IDX_SEL1", 1) != 0;
#else
                static const bool sel1_on = env_int("FLASH_IDX_SEL1", 0) != 0;
#endif
                const bool sel1 = sel1_on && pf_ && p_.ngpu == 1 && !kvs_ && !xstage_ && mr > DECM;
                if (sel1) {
                    // [pfs-sel1s] one pass over the scores (top 16 key bits in shared memory, rows of <= 49,152
                    // blocks = ~196K positions; longer rows take the old passes inside it); FLASH_IDX_SEL1S=0 off. Per
                    // device (D3 runs one-card workers on 2 cards): the shared-memory opt-in once; a device past 31 or one
                    // whose opt-in maximum is smaller takes k_idx_sel1 (review2 L1 / L2)
                    static const bool s1s = env_int("FLASH_IDX_SEL1S", 1) != 0;
                    constexpr int kCap = 49152;
                    static std::atomic<unsigned> s1s_ok{0}, s1s_tried{0};
                    bool use = false;
                    if (s1s && dev_ < 32) {
                        const unsigned bit = 1u << dev_;
                        if (!(s1s_tried.load() & bit)) {
                            int optin = 0;
                            CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev_));
                            if (optin >= kCap * 2 + 2048) {
                                CUDA_CHECK(cudaFuncSetAttribute(k_idx_sel1s, cudaFuncAttributeMaxDynamicSharedMemorySize, kCap * 2));
                                s1s_ok.fetch_or(bit);
                            }
                            s1s_tried.fetch_or(bit);
                        }
                        use = (s1s_ok.load() & bit) != 0;
                    }
                    if (use) {
                        k_idx_sel1s<<<mr, 1024, kCap * 2, st_>>>(iscore_, pp, p_, lbmax, xi, isel_, insel_, kCap);
                        KCHK("k_idx_sel1s");
                    } else {
                        k_idx_sel1<<<mr, 1024, 0, st_>>>(iscore_, pp, p_, lbmax, xi, isel_, insel_);
                    KCHK("k_idx_sel1");
                    }
                } else {
                const int ilt = idx_local_threads(mr);
                const int iseg = (!pf_ && icand_ && mr <= DECM) ? std::max(1, (lbmax + IDX_SEG - 1) / IDX_SEG) : 0;  // [q35-idxseg]
                if (iseg > 0 && iseg <= idx_seg_s_) {
                    static const bool one = env_int("FLASH_IDX_SEG1", 1);  // one launch (last block merges); 0: two kernels
                    if (one || idx_seg_gm_)
                        k_idx_local_seg1<<<dim3(iseg, mr), 512, idx_seg_gm_ ? idx_seg_smem() : (size_t)std::max(iseg * IDX_TOPB, IDX_SMALL) * 4, st_>>>(
                            iscore_, pp, p_, lbmax, iseg, icand_, ictr_, iloc_, nullptr, idx_seg_gm_);
                    else {
                    k_idx_local_seg<<<dim3(iseg, mr), 512, 0, st_>>>(iscore_, pp, p_, lbmax, iseg, icand_);
                    k_idx_local_merge<<<mr, 1024, (size_t)iseg * IDX_TOPB * 4, st_>>>(icand_, pp, p_, iseg, iloc_);
                    }
                } else if (idx_gk_) k_idx_local<true><<<mr, ilt, 0, st_>>>(iscore_, pp, p_, lbmax, iloc_);
                else k_idx_local<<<mr, ilt, (size_t)lbmax * 4, st_>>>(iscore_, pp, p_, lbmax, iloc_);
                KCHK("k_idx_local");
                // copy-engine path (FLASH_COMM=ce): the keys go into a local outbox, then by peer copies + a flag copy
                // (as q / partials); else SM stores into the peers' memory (P2P), which on links with a high SM-store
                // tax stall this card's other kernels while they run
                const bool istg = xstage_ && xouti_ && comm_.xfer == kXferCE;
                const int ipar = istg ? (++xi_k_) & (XSLOT - 1) : 0;
                const Xchg xis = istg ? xchg_outbox(2, xi, ipar, IDX_TOPB) : xi;
                if (!pf_ && !idh && !istg && p_.ngpu > 1) comm_test_spin(st_);  // test (QE_DECODE_TEST_STORE_US)
                const size_t ib = (size_t)mr * IDX_TOPB * 4;
                // (emulation of the SM-store path on a slow link: the stores paced to the emulated rate)
                const float ipace = !istg && xstage_ && comm_.lemu > 0.f && !((env_int("FLASH_TEST_LINK_SKIP", 0) >> 4) & 1) ? comm_.lemu : 0.f;
                // P2P: several blocks per peer, 16-byte stores (FLASH_IDX_SB blocks per peer, 0 = one block, perf F.2)
                static const int isb = env_int("FLASH_IDX_SB", 16);
                if (p_.ngpu < 2) {
                    // pipeline stage: the local top keys are all the keys (k_idx_select reads them from iloc_)
                } else if (isb > 0 && !istg && ipace == 0.f && xiscnt_) {
                    Xchg xs = xis;
                    xs.scnt = xiscnt_;
                    k_idx_send16<<<dim3(p_.ngpu - 1, std::min(isb, (mr + 3) / 4)), 256, 0, st_>>>(iloc_, mr, xs, p_);
                } else
                k_idx_send<<<p_.ngpu - 1, 256, 0, st_>>>(iloc_, mr, xis, p_, ipace, comm_.lbusy[p_.rank]);
                if (istg) {
                    xchg_send(2, xi, ipar, mr, (size_t)IDX_TOPB * 4, IDX_TOPB, st_);
                    ce_prewait(xi);  // (k_idx_select waits for the peers' keys)
                }
                xb_add(XB_IDX, ib * (p_.ngpu - 1));
                // (KV streaming: the rows' keys made resident by the same blocks, kv_need below skipped)
                if (!istg) xpull(xi, 2, mr, 0, IDX_TOPB);  // (no peer access: the flags into device memory)
                static const bool isel_seg = env_int("FLASH_IDX_SELSEG", 1);  // [q35-idxsel] 0: k_idx_select
                const bool selseg_ok = isel_seg && iseg > 0 && iseg <= idx_seg_s_ && !kvs_ && iscnt_ && iseg * mr <= isel_cap_;
                if (selseg_ok && p_.ngpu == 1)
                    k_idx_select_seg<<<dim3(iseg, mr), 512, 0, st_>>>(iscore_, iloc_, pp, p_, lbmax, iseg, xi, isel_, insel_, iscnt_, isdone_);
                else if (selseg_ok && ithr_ && !istg && idx_selseg_tp()) {  // [e-idxsel-tp] TP ranks: threshold, then segments
                    k_idx_thr<<<mr, 1024, 0, st_>>>(iloc_, pp, p_, xi, ithr_);
                    KCHK("k_idx_thr");
                    k_idx_select_seg<<<dim3(iseg, mr), 512, 0, st_>>>(iscore_, iloc_, pp, p_, lbmax, iseg, xi, isel_, insel_, iscnt_, isdone_,
                                                                      nullptr, ithr_);
                } else
                k_idx_select<<<mr, 1024, 0, st_>>>(iscore_, iloc_, pp, p_, lbmax, xi, isel_, insel_, nullptr, idx_gk_ && !(iseg > 0 && iseg <= idx_seg_s_),
                                                   kvs_ ? L.kvp : KvPool(), rbcur_, mr <= DECM ? psel_ : nullptr);
                KCHK("k_idx_select");
                }
                if (dh) k_dbg_selhash<<<mr, 256, 0, st_>>>(isel_, insel_, lbmax, dh + 8);
                static const bool selwin = env_int("FLASH_SELWIN", 0);
                if (selwin && sw_c_) {
                    const int lx = li < 0 ? LAYERS : li;
                    k_sel_win<<<1, 1024, 0, st_>>>(isel_, insel_, pp, mr, lbmax, p_, sw_stamp_ + (size_t)lx * lbmax, sw_cid_ + lx,
                                                   sw_c_ + (pf_ ? 16 : 0));
                }
                static const bool selstat = env_int("FLASH_SELSTAT", 0);
                if (selstat && pf_) {
                    if (!selst_) selst_ = (unsigned long long*)dalloc(5 * 3 * 8);  // groups of 2 / 4 / 8 / 16 / 32 rows
                    for (int gi = 0; gi < 5; gi++)
                        k_sel_union<<<(mr + (2 << gi) - 1) / (2 << gi), 256, 0, st_>>>(isel_, insel_, mr, lbmax, selst_ + 3 * gi, 2 << gi);
                }
            }
            if (qside) CUDA_CHECK(cudaStreamWaitEvent(st_, pfq1_, 0));  // join the q exchange
            if (qstg && !qloc && comm_.xfer == kXferCE) ce_prewait(xq);  // (the attention kernels below wait for the q flags)
            if (!qstg && !qloc && !qsa_a_ && xq.recv[p_.rank] != xqrecvd_) xpull(xq, 0, mr, (size_t)qper(p_) * (q16 ? 2 : 4), qper(p_));
            if (!sel_on_) kv_need(L, mr, pp, nullptr, rbcur_, mr <= DECM ? psel_ : nullptr);  // streaming: every visible key resident (no selection)
            static const bool rows_k = env_int("FLASH_ATTN_ROWS", 1);
            static const bool tc_k = env_int("FLASH_ATTN_TC", 1);
            if (tc_k && !sel_on_ && mr > 8 && !dinv) {  // prefill chunk without block selection: tensor cores
                static const int tcv = env_int("FLASH_ATTN_TC", 2);
                if (tcv == 2) {  // 2 heads x 32 rows per block, fast fp8 widening, Q in registers
                    AttnDst d{};
                    d.o[0] = attn_x_;
                    auto tf = kv4_ ? (x16 ? k_qsa_attn_tc2<2, true, true> : k_qsa_attn_tc2<2, false, true>)
                                   : (x16 ? k_qsa_attn_tc2<2, true> : k_qsa_attn_tc2<2>);
                    tf<<<dim3(NQ / 2, (mr + 31) / 32, 1), 128, TB_SMEM, st_>>>(qb, L.kc, L.vc, L.ks, L.vs, pp, d, p_, xq, mr, rbcur_, kvmap(L));
                } else
                k_qsa_attn_tc<<<dim3(NQ, (mr + TA_ROWS - 1) / TA_ROWS), 128, TA_SMEM, st_>>>(qb, L.kc, L.vc, L.ks, L.vs, pp,
                                                                                            attn_x_, p_, xq, mr, rbcur_);
            } else if (dec_k_ && mr <= XROWS && !(pf_ && env_str("FLASH_DEC_NOPF"))) {
                // decode / verify rows: GQA tile (12 heads of a kv head x 16-key tiles), keys split over S blocks per
                // (kv head, row), with or without block selection
                AttnDst d{};
                d.o[0] = attn_x_;
                // prefill rows (a chunk with block selection): enough blocks from the rows, keys not split (no merge)
                static const int spf = env_set("FLASH_ATTN_DSPLIT_PF") ? std::max(1, std::min(dec_split_, env_int("FLASH_ATTN_DSPLIT_PF", 1))) : 1;
                // prefill rows with block selection: 8 rows per block over the union of their blocks (prefill-r3,
                // FLASH_ATTN_PFSEL=0: k_qsa_dec per row), FLASH_ATTN_PFS key splits (default 2: 2 x 64 x 2 blocks per
                // 512-row chunk, one block per SM)
                static const bool pfsel = env_int("FLASH_ATTN_PFSEL", 1);
                static const int pfs = env_set("FLASH_ATTN_PFS") ? std::max(1, std::min(8, env_int("FLASH_ATTN_PFS", 2))) : 2;
                static const int qpf_dbg = env_int("FLASH_QPF_DBG", 0);
                // copy-engine exchanges (FLASH_COMM=ce): FLASH_QPF_CE=1 (default) runs pfsel there too, the q flags waited
                // for by k_qpf_qwait before the kernel (no spinning pfsel blocks); 0: k_qsa_dec, which gave prompts long
                // enough for block selection other values over the copy engine than over P2P / host staging (#50).
                // Re-tested 2026-10-29 (pfsel_ce_2026-10-29: clean; the old "faults / NaN in batches > 2560 rows" of
                // 3008153 and the eager-batch deadlock were seen under an unstable GPU clock setting / lazy module loading)
                // and 2026-11-29 ([gh50-qpf-ce]: 3 cards, 32K greedy 500 tokens and logprobs = P2P, prefill
                // 32K 8,064 vs 8,067 / 8,312 vs 8,270 tok/s, 4 x 12K in shared batches clean)
                static const bool qpf_ce_on = env_int("FLASH_QPF_CE", 1);
                const bool ce_x = xstage_ && comm_.xfer == kXferCE;
                if (pfsel && !pfdec_ && pf_ && sel_on_ && mr > DECM && std::min(pfs, attn_split_) >= 1 && (!ce_x || qpf_ce_on)) {
                    const int S = std::min(pfs, attn_split_);
                    for (int z = 1; z < S; z++) d.o[z] = attn_spl_ + (size_t)(z - 1) * XROWS * NQ * (HD + 2);
                    const size_t smem = qpf_smem(lbmax);
                    static const int hv0 = env_int("FLASH_QPF_H", 3);  // bit 0: fp16 P.V, bit 1: fp16 Q.K
                    const int hv = kv4_ && !kv4_qkh_ok_ ? hv0 & 1 : hv0;  // (4-bit: fp16 Q.K only under its bound, alloc_state)
                    auto kf = kv4_ ? (hv == 3 ? k_qsa_pfsel<true, true, true> : hv == 2 ? k_qsa_pfsel<false, true, true> : hv == 1 ? k_qsa_pfsel<true, false, true> : k_qsa_pfsel<false, false, true>)
                                   : (hv == 3 ? k_qsa_pfsel<true, true> : hv == 2 ? k_qsa_pfsel<false, true> : hv == 1 ? k_qsa_pfsel<true, false> : k_qsa_pfsel<false, false>);
                    if (qpf_attr_ < smem) {
#ifdef _WIN32  // [win] nvcc with an MSVC host cannot deduce a braced list of kernel template ids: a typed array
                        static decltype(&k_qsa_pfsel<true, true>) const qpf_all[] = {k_qsa_pfsel<true, true>, k_qsa_pfsel<false, true>, k_qsa_pfsel<true, false>, k_qsa_pfsel<false, false>,
                            k_qsa_pfsel<true, true, true>, k_qsa_pfsel<false, true, true>, k_qsa_pfsel<true, false, true>, k_qsa_pfsel<false, false, true>};
                        for (auto f2 : qpf_all)
#else
                        for (auto f2 : {k_qsa_pfsel<true, true>, k_qsa_pfsel<false, true>, k_qsa_pfsel<true, false>, k_qsa_pfsel<false, false>,
                                        k_qsa_pfsel<true, true, true>, k_qsa_pfsel<false, true, true>, k_qsa_pfsel<true, false, true>, k_qsa_pfsel<false, false, true>})
#endif
                            CUDA_CHECK(cudaFuncSetAttribute(f2, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
                        qpf_attr_ = smem;
                    }
                    // the row groups' block unions once (prefill-r4)
                    QpUnion qu = qpu_;
                    qu.ctr = nullptr;
                    k_qpf_union<<<(mr + QP_R - 1) / QP_R, 256, (size_t)((lbmax + 31) / 32) * 4, st_>>>(isel_, insel_, mr, lbmax, qu);
                    // persistent blocks over the (kv head, split, row group) items (prefill-r4, opt-in FLASH_QPF_PERSIST=1;
                    // default: one item per block until a test round validates it)
                    static const bool qps = env_int("FLASH_QPF_PERSIST", 0);
                    const int ngrp = (mr + QP_R - 1) / QP_R;
                    const int qdbg = ce_x && qpf_dbg == 0 ? 5 : qpf_dbg;
                    if (qdbg == 5) k_qpf_qwait<<<1, 32, 0, st_>>>(xq, p_);
                    if (qps && qpu_.ctr) {
                        qu.ctr = qpu_.ctr;
                        qu.S = S;
                        if (!nsm_) {
                            CUDA_CHECK(cudaDeviceGetAttribute(&nsm_, cudaDevAttrMultiProcessorCount, dev_));
                            // two ranks of this TP group on one card (a TP4 test on 3 cards): the persistent kernel waits
                            // for the q exchange of the other rank, whose producer needs SMs of the same card: half each
                            int same = 0;
                            for (int g = 0; g < p_.ngpu; g++) same += comm_.dev[g] == dev_;
                            if (gsms_ > 0) nsm_ = gsms_;  // (green context: its SMs)
                            else if (same > 1 && comm_.p2p) nsm_ = std::max(1, nsm_ / same);
                        }
                        kf<<<std::min(nsm_, NKV * ngrp * S), QP_W * 32, smem, st_>>>(qb, L.kc, L.vc, L.ks, L.vs, pp, d, p_, xq, isel_,
                                                                                insel_, lbmax, mr, rbcur_, q16, qdbg, qu, ngrp, kvmap(L));
                    } else
                    kf<<<dim3(NKV, ngrp, S), QP_W * 32, smem, st_>>>(qb, L.kc, L.vc, L.ks, L.vs, pp, d,
                                                                                p_, xq, isel_, insel_, lbmax, mr, rbcur_, q16, qdbg, qu, 0, kvmap(L));
                    if (S > 1) k_attn_merge<<<dim3(NQ, mr), HD, 0, st_>>>(d, S);
                    static const bool qnan = env_int("FLASH_QPF_NAN", 0);  // debug: first NaN (device-side)
                    if (qnan) {
                        if (!qnan_rec_) { CUDA_CHECK(cudaHostAlloc((void**)&qnan_rec_, 4096 * 16, cudaHostAllocMapped)); memset(qnan_rec_, 0, 4096 * 16); }
                        if (qnan_n_ < 4096) {
                            qnan_meta_.push_back({li, probe_chunk_pos()});  // (PR #45: no read past cposh_)
                            k_qnan<<<64, 256, 0, st_>>>(qb, xqpr_[p_.rank], xqseq_, p_.ngpu, p_.rank, mr, qper(p_), q16, attn_x_, qnan_rec_ + 4 * qnan_n_);
                            qnan_n_++;
                        }
                    }
                } else {
                const int S = mr > DECM ? spf : dec_split_;
                for (int z = 1; z < S; z++) d.o[z] = attn_spl_ + (size_t)(z - 1) * XROWS * NQ * (HD + 2);
                // prefill rows (mr > DECM): one K / V buffer per warp, 2 blocks per SM (FLASH_QD_KV1=0: the decode layout).
                // Off when another rank of this TP group shares the card (TP4 on 3 cards): KV1 blocks spin on the peers'
                // q flags and take every SM's registers, so the same-card peer's q producer could not run (review M1).
                qd_kv1_decide();
                const bool kv1 = qd_kv1_ && (mr > DECM || kv1_dec(mr));
                // [q4pf-rowt] one rank, FP8, prefill rows: the transposed-MMA form of the KV1 kernel (8 q heads per kv head
                // fill the n8 of m16n8k16 instead of half of a 16-row tile); FLASH_QSA_ROWT=0 off (default on in the Qwen4 build)
#ifdef QE_Q35  // (the kernels exist only in the Qwen4 build: 8 q heads per kv head; review H1)
                static const bool rowt_on = env_int("FLASH_QSA_ROWT", 1) != 0;
                // [q4pf2c-rowtp] TP ranks too: the peers' q rows from the q exchange (as k_qsa_dec); FLASH_QSA_ROWT_TP=0: TP
                // ranks keep k_qsa_dec
                static const bool rowt_tp = env_int("FLASH_QSA_ROWT_TP", 1) != 0;
                if (rowt_on && kv1 && pf_ && mr > DECM && S == 1 && !kv4_ && !kvs_ && (p_.ngpu == 1 || rowt_tp)) {
                    if (!rowt_attr_) {
                        CUDA_CHECK(cudaFuncSetAttribute(k_qsa_rowt<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)QD_SMEM1));
                        CUDA_CHECK(cudaFuncSetAttribute(k_qsa_rowt<0>, cudaFuncAttributePreferredSharedMemoryCarveout, (int)cudaSharedmemCarveoutMaxShared));
                        rowt_attr_ = true;
                    }
                    // [q4pf-rowp] rows in pairs over their shared / own selected blocks; FLASH_QSA_ROWP=0 off
                    static const bool rowp = env_int("FLASH_QSA_ROWP", 1) != 0;
                    if (rowp) {
                        if (!rowp_attr_) {
                            CUDA_CHECK(cudaFuncSetAttribute(k_qsa_rowp, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)QD_SMEM1));
                            CUDA_CHECK(cudaFuncSetAttribute(k_qsa_rowp, cudaFuncAttributePreferredSharedMemoryCarveout, (int)cudaSharedmemCarveoutMaxShared));
                            rowp_attr_ = true;
                        }
                        k_qsa_rowp<<<dim3(NKV, (mr + 1) / 2), 128, QD_SMEM1, st_>>>(qb, L.kc, L.vc, L.ks, L.vs, pp, d, p_, xq, sel_on_ ? isel_ : nullptr,
                                                                                   insel_, lbmax, mr, rbcur_, kvmap(L), q16);
                    } else
                    k_qsa_rowt<0><<<dim3(NKV, mr), 128, QD_SMEM1, st_>>>(qb, L.kc, L.vc, L.ks, L.vs, pp, d, p_, xq, sel_on_ ? isel_ : nullptr, insel_,
                                                                     lbmax, rbcur_, kvmap(L), q16);
                } else
#endif
                {
                auto qdf = kv4_ ? (kv1 ? k_qsa_dec<true, 0, true> : k_qsa_dec<false, 0, true>) : kv1 ? k_qsa_dec<true> : k_qsa_dec<false>;
                qdf<<<dim3(NKV, mr, S), 128, kv1 ? QD_SMEM1 : QD_SMEM, st_>>>(qb, L.kc, L.vc, L.ks, L.vs, pp, d, p_, xq,
                                                                        sel_on_ ? isel_ : nullptr, insel_, lbmax, nullptr, rbcur_, q16, kvmap(L),
                                                                        kvs_ && mr <= DECM ? psel_ : nullptr, mr <= DECM ? qd_mint(mr, S) : 0, qll_cur_);
                qll_cur_ = false;
                }
                // [q35-xll] the partial send fused into the merge (the tagged-word partial exchange of this decode chunk)
                static const bool xmerge = env_int("FLASH_XMERGE", 1);
                psendf_ = xmerge && S > 1 && xll_on() && comm_.p2p && xll_ranks_ok(p_) && mr <= 8 && !pf_ && dec_k_ && !dhx_ && !qsa_a_;
                PllSend ps;
                if (psendf_) {
                    for (int g = 0; g < p_.ngpu; g++) if (g != p_.rank) ps.xd[g] = xpr_[g];  // [qfn4-xllf3] every owner
                    ps.xseq = xseq_;
                    ps.slot_floats = (size_t)p_.ngpu * XROWS * xper(p_);
                    ps.rank_off = (size_t)p_.rank * XROWS * xper(p_);
                    ps.slot_mask = XSLOT - 1;
                    ps.nh = QPC(p_);
                }
#ifdef QE_Q35
                static const bool mcomb = env_int("FLASH_QSA_MCOMB", 1) != 0;  // [q35-qtail] merge + combine in one kernel (1 card)
#else
                static const bool mcomb = env_int("FLASH_QSA_MCOMB", 0) != 0;  // [q4int2-review M5] QFN: as before
#endif
                if (S > 1 && mcomb && p_.ngpu == 1 && !pf_ && mr <= DECM) { for (int z = 0; z < 8; z++) mld_[z] = d.o[z]; mls_ = S; }
                else if (S > 1) k_attn_merge<<<dim3(NQ, mr), HD, 0, st_>>>(d, S, ps);
                static const bool qcmp = env_int("FLASH_QPF_CMP", 0);
                if (qcmp && !kv4_ && pf_ && sel_on_ && mr > DECM && attnB_ && S == 1) {  // debug: k_qsa_pfsel shadow vs k_qsa_dec (eager)
                    const size_t smem = qpf_smem(lbmax);
                    CUDA_CHECK(cudaFuncSetAttribute(k_qsa_pfsel<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
                    AttnDst d2{};
                    d2.o[0] = attnB_;
                    QpUnion qu = qpu_;
                    qu.ctr = nullptr;
                    k_qpf_union<<<(mr + QP_R - 1) / QP_R, 256, (size_t)((lbmax + 31) / 32) * 4, st_>>>(isel_, insel_, mr, lbmax, qu);
                    k_qsa_pfsel<true, true><<<dim3(NKV, (mr + QP_R - 1) / QP_R, 1), QP_W * 32, smem, st_>>>(qb, L.kc, L.vc, L.ks, L.vs, pp, d2,
                                                                                                    p_, xq, isel_, insel_, lbmax, mr, rbcur_, q16, 3, qu);
                    unsigned* cs = reinterpret_cast<unsigned*>(attnB_ + (size_t)XROWS * NQ * (HD + 2));  // (after the partials: 80 bytes of slack)
                    CUDA_CHECK(cudaMemsetAsync(cs, 0, 80, st_));
                    k_cmp_attn<<<mr, 32, 0, st_>>>(attn_x_, attnB_, mr, cs);
                    unsigned h[20];
                    CUDA_CHECK(cudaMemcpyAsync(h, cs, 80, cudaMemcpyDeviceToHost, st_));
                    CUDA_CHECK(cudaStreamSynchronize(st_));
                    static int nrep = 0;
                    const float e = __builtin_bit_cast(float, h[0]);
                    if (e > 2e-2f && nrep++ < 12) {
                        fprintf(stderr, "[qpf_cmp] rank %d layer %d chunk pos %d: max rel err %.3g, %u (row, head) > 2e-2:", p_.rank, li,
                                probe_chunk_pos(), e, h[1]);
                        for (unsigned k = 0; k < std::min(h[1], 16u); k++) fprintf(stderr, " %u/%u", h[4 + k] / 32, h[4 + k] % 32);
                        fprintf(stderr, "\n");
                    }
                }
                }
            } else if (tc_k && !sel_on_ && attn_split_ > 1 && mr <= DECM) {
                // decode / verify rows: tensor-core kernel with the keys split over gridDim.z blocks, merged after
                AttnDst d{};
                d.o[0] = attn_x_;
                for (int z = 1; z < attn_split_; z++) d.o[z] = attn_spl_ + (size_t)(z - 1) * XROWS * NQ * (HD + 2);
                (kv4_ ? k_qsa_attn_tc2<2, false, true> : k_qsa_attn_tc2<2>)<<<dim3(NQ / 2, (mr + 31) / 32, attn_split_), 128, TB_SMEM, st_>>>(
                    qb, L.kc, L.vc, L.ks, L.vs, pp, d, p_, xq, mr, rbcur_, KvMap());
                k_attn_merge<<<dim3(NQ, mr), HD, 0, st_>>>(d, attn_split_);
            } else if (rows_k && mr > 8)  // many rows: one warp per row, rows of a block share K/V
                k_qsa_attn_rows<<<dim3(NQ, (mr + 7) / 8), 256, 0, st_>>>(qb, L.kc, L.vc, L.ks, L.vs, pp, attn_x_, p_, xq,
                                                                          sel_on_ ? isel_ : nullptr, insel_, lbmax, mr, rbcur_);
            else
                k_qsa_attn_b<<<dim3(NQ, mr), 256, 0, st_>>>(qb, L.kc, L.vc, L.ks, L.vs, pp, attn_x_, p_, xq,
                                                             sel_on_ ? isel_ : nullptr, insel_, lbmax, rbcur_);
        }
        KCHK("k_qsa_attn");
        // [q35-qtail] the merge is folded into the combine only on its plain one-card path; any other path merges here
        const bool mc_late = mls_ > 0 && p2p && !dh && !x16o && !(qsa_split_ && qsa_defers(m, sel_on_));
        if (mls_ > 0 && !mc_late) { AttnDst md; for (int z = 0; z < 8; z++) md.o[z] = mld_[z]; k_attn_merge<<<dim3(NQ, mr), HD, 0, st_>>>(md, mls_); mls_ = 0; }
        if (dh) k_dbg_hash<<<64, 256, 0, st_>>>(reinterpret_cast<const unsigned*>(attn_x_), (size_t)mr * NQ * (HD + 2), dh + 9);
        const float* prow = proj_ + (size_t)t0 * ld;
        bf16* abr = ab_ + (size_t)t0 * ql * HD;
        if (p2p) {  // (without peer access the receive slots are pinned host memory, palloc)
            Xchg xc;
            const bool cdh = dhx_ && !pf_ && !(xstage_ && xout_ && mr > 8);  // (as qdh)
            for (int g = 0; g < p_.ngpu; g++) { xc.recv[g] = cdh ? xprH_[g] : xpr_[g]; xc.flags[g] = cdh ? xpfH_[g] : xpf_[g]; }
            if (xrecvd_ && xstage_ && xout_ && mr > 8) {  // staged without peer access: device slots (and flags)
                xc.recv[p_.rank] = xrecvd_;
                if (xflagd_) xc.flags[p_.rank] = xflagd_;
            }
            xc.seq = xseq_;
            xc.done = xdone_;
            xc.scnt = xscnt_;
            const int cpar = xstage_ ? (++xc_k_) & (XSLOT - 1) : 0;
            const bool cstg = xstage_ && xout_ && mr > 8;
            const Xchg xcs = cstg ? xchg_outbox(1, xc, cpar, xper(p_)) : xc;
            if (!pf_ && !cdh && !cstg && p_.ngpu > 1) comm_test_spin(st_);  // test (QE_DECODE_TEST_STORE_US)
            xb_add(XB_PART, (size_t)mr * (x16o ? (size_t)q_capacity(p_.ngpu) * XP16 * sizeof(float) : (size_t)xper(p_) * sizeof(float)) * (p_.ngpu - 1));
            if (qsa_split_ && !dh && qsa_defers(m, sel_on_)) {  // pipelined: the combine + o_proj in qsa_back
                // (qsa_defers(m) = x16o && (!cstg || xcs_) && mr == m: the pipelined loop asks it before the chunk)
                // CE (FLASH_QSA_PIPE_CE): the outbox of this parity is free once its previous side copies finished; the
                // copies + flag (value computed here, before the pending chunk's combine bumps the counter) on xcs_
                if (cstg && xce_rec_[cpar]) CUDA_CHECK(cudaStreamWaitEvent(st_, xce_[cpar], 0));
                if (p_.ngpu > 1) k_xsend16<<<dim3(p_.ngpu - 1, std::min(16, (mr + 3) / 4)), 256, 0, st_>>>(attn_x_, mr, xcs, p_, qsa_ahead_);
                if (cstg) {
                    k_seq_word<<<1, 1, 0, st_>>>(xsw_ + 4 + cpar, xc.seq, qsa_ahead_);
                    CUDA_CHECK(cudaEventRecord(xcf_, st_));
                    CUDA_CHECK(cudaStreamWaitEvent(xcs_, xcf_, 0));
                    xchg_send(1, xc, cpar, mr, (size_t)q_capacity(p_.ngpu) * XP16 * sizeof(float), xper(p_), xcs_, xsw_ + 4 + cpar);
                    CUDA_CHECK(cudaEventRecord(xce_[cpar], xcs_));
                    xce_rec_[cpar] = true;
                }
                QsaBack& q = qpend_[qsa_buf_];
                q.L = &L; q.prow = prow; q.ax = attn_x_; q.mr = mr; q.ld = ld; q.ql = ql; q.nqp = nqp; q.ce = cstg;
                qsa_deferred_ = true;
                return;
            } else if (x16o) {
                CHECK(!psendf_, "fused partial send outside the tagged-word exchange");
                if (p_.ngpu > 1) k_xsend16<<<dim3(p_.ngpu - 1, std::min(16, (mr + 3) / 4)), 256, 0, st_>>>(attn_x_, mr, xcs, p_);
                if (cstg) { xchg_send(1, xc, cpar, mr, (size_t)q_capacity(p_.ngpu) * XP16 * sizeof(float), xper(p_)); ce_prewait(xc); }
                else xpull(xc, 1, mr, (size_t)q_capacity(p_.ngpu) * XP16 * sizeof(float), xper(p_));
                k_qsa_comb16<<<dim3(ql, mr), HD, 0, st_>>>(attn_x_, mr, prow, ld, abr, ql * HD, xc, p_, nqp * HD, kv4_);
            } else if (xll_on() && comm_.p2p && mr <= 8 && !cstg && !cdh && p_.ngpu > 1) {  // [q35-xll] tags in the data words ([q4int2-review] P2P only: without it the tagged words hung, watchdog trap)
                if (!psendf_) k_xsend_ll<<<dim3(p_.ngpu - 1, xs_blocks(mr)), 256, 0, st_>>>(attn_x_, mr, xc, p_);
                psendf_ = false;
                k_qsa_comb2_ll<<<dim3(ql, mr), HD, 0, st_>>>(attn_x_, mr, prow, ld, abr, ql * HD, xc, p_, nqp * HD, kv4_);
            } else {
            psendf_ = false;  // ([q4int2-review L2] a fused send without the tagged consumer (staged / host path): wasted stores only, cleared here)
            if (p_.ngpu > 1) k_xsend<<<dim3(p_.ngpu - 1, xs_blocks(mr)), 256, 0, st_>>>(attn_x_, mr, xcs, p_);
            KCHK("k_xsend");
            if (cstg) { xchg_send(1, xc, cpar, mr, (size_t)xper(p_) * 4, xper(p_)); ce_prewait(xc); }
            else xpull(xc, 1, mr, (size_t)xper(p_) * 4, xper(p_));
            if (mc_late) { AttnDst md; for (int z = 0; z < 8; z++) md.o[z] = mld_[z]; k_attn_mcomb1<<<dim3(ql, mr), HD, 0, st_>>>(md, mls_, mr, prow, ld, abr, ql * HD, xc, p_, nqp * HD, kv4_); }
            else
            k_qsa_comb2<<<dim3(ql, mr), HD, 0, st_>>>(attn_x_, mr, prow, ld, abr, ql * HD, xc, p_, nqp * HD, kv4_);
            mls_ = 0;
            }
            KCHK("k_qsa_comb2");
        } else {
            const int per = NQ * (HD + 2);
            for (int t = 0; t < mr; t++)
                allgather_small(attn_x_ + (size_t)t * per, per, attn_all_ + (size_t)t * p_.ngpu * per, comm_, p_.rank, ctr_, st_);
            k_qsa_comb<<<dim3(ql, mr), HD, 0, st_>>>(attn_all_, p_.ngpu, mr, prow, ld, abr, ql * HD, p_, kv4_);
            KCHK("k_qsa_comb");
        }
    }
    if (dh) k_dbg_hash<<<64, 256, 0, st_>>>(reinterpret_cast<const unsigned*>(ab_), (size_t)m * ql * HD / 2, dh + 10);
    if (!pf_) nfs(ab_, (size_t)m * ql * HD, 1, 22);  // [i73-sm120] FLASH_NF_SITES
    if (L.o4.q && !pf_) {  // [q35-i4a-qsa] INT4 o_proj: fp16 copy of the attention output for gemv_w4h
        xh_pack(ab_, ql * HD, ql * HD, m, ah_, ql * HD, st_);
        qsa_proj(L.o, L.o4, ab_, ah_, ql * HD, part_, H, m);
    } else if (!L.o4.q && !pf_ && m <= 8 && fz_take(m, L.o.n / 16)) gemv_w8_push(L.o, ab_, ql * HD, part_, H, m, st_, fz_);  // [q35-fzar]
    else qsa_proj(L.o, L.o4, ab_, nullptr, ql * HD, part_, H, m);
    if (!ijoined) CUDA_CHECK(cudaStreamWaitEvent(st_, pfe1_, 0));
    if (dh) k_dbg_hash<<<64, 256, 0, st_>>>(reinterpret_cast<const unsigned*>(part_), (size_t)m * H, dh + 11);
}

void Worker::xpull(Xchg& x, int kind, int mr, size_t rowb, size_t per) {
    static const bool on = env_int("QE_HOST_XPULL", 1);
    if (!on || p_.ngpu < 2 || mr <= 0) return;
    // peer access on, decode exchange on this card's host-memory slots (dhx_, QE_DECODE_COMM=host or a host pick): the
    // same pull into this card's device slots (bpx03#21: without it every attention block polled the host flags and read
    // the rows over PCIe, 3 cards 12.1 vs 8.3 ms per decode step)
    const bool hv = comm_.p2p && xpcntH_ &&
                    x.recv[p_.rank] == (kind == 0 ? xqrecvH_ : kind == 1 ? xrecvH_ : xirecvH_);
    if (!hv && (!xpcnt_ || comm_.p2p)) return;
    // kind 2 (indexer keys): flags only. Each row block of k_idx_select reads its peers' rows once (no redundant
    // host reads to save), but every block polled the host flag words: one serialized PCIe read per block and peer
    // (~0.64 ms per 512-row chunk, 3 cards without P2P); the rows stay in the host-mapped slot
    if (static const bool io = env_int("QE_HOST_XPULL_IDX", 1); kind == 2 && !io) return;
    float* const d = hv ? (kind == 0 ? xqrecvdH_ : kind == 1 ? xrecvdH_ : nullptr)
                        : (kind == 0 ? xqrecvd_ : kind == 1 ? xrecvd_ : nullptr);
    unsigned* const f = hv ? (kind == 0 ? xqflagdH_ : kind == 1 ? xflagdH_ : xiflagdH_)
                           : (kind == 0 ? xqflagd_ : kind == 1 ? xflagd_ : xiflagd_);
    if (!f) return;
    const int bytes = kind == 2 ? 0 : (int)((size_t)mr * rowb);
    const int gy = std::max(1, std::min(8, bytes / 16384));
    k_xpull<<<dim3(p_.ngpu - 1, gy), 256, 0, st_>>>(x.recv[p_.rank], d, x.flags[p_.rank], f, x.seq, (hv ? xpcntH_ : xpcnt_) + kMaxTp * kind, p_.rank,
                                                    p_.ngpu, (size_t)XROWS * per, bytes);
    KCHK("k_xpull");
    if (d) x.recv[p_.rank] = d;
    x.flags[p_.rank] = f;
}

bool Worker::qsa_defers(int m, bool sel) const {
    static const bool x16_on = env_int("FLASH_X16", 1);
    static const bool selsub = env_int("FLASH_SEL_SUB", 0);
    const bool p2p = true;  // [xp2p-ignore] FLASH_XP2P is ignored (see qsa)
    const int sub = sel && selsub ? DECM : XROWS;  // qsa() runs the chunk in sub-chunks of this many rows
    const bool cstg = xstage_ && xout_ && m > 8;
    return p2p && x16_on && !qsa_a_ && m > 8 && m <= sub && (!cstg || xcs_);
}

void Worker::ce_prewait(const Xchg& x) {
    // Under the CE partial pipeline a pending chunk's copies run on xcs_ (and the slow-link emulation puts a kernel
    // there); a consumer grid spinning in every block held every SM, that kernel never started, its flags never left,
    // and the peers' consumers waited for them in turn (3 cards, FLASH_TEST_LINK_GBPS=3.3, 90K: collective timeout at
    // exchange 0x70). One spinning block leaves the other SMs free.
    // FLASH_CE_PREWAIT: 1 (default) = only when a kernel can sit on the side stream (the slow-link emulation's
    // k_link_emul; host staging: k_xs_flag / k_xs_wait / k_xs_local always run there; on the CE product path xcs_ holds
    // copies only, which need no SM, so the cycle cannot form there and the extra kernel per exchange cost 0.4 % of a
    // 3-card 90K prefill); 2 = always; 0 = off. A kernel added to xcs_ later must be added to the auto
    // condition.
    static const int mode = env_int("FLASH_CE_PREWAIT", 1);
    const bool side_kernels = comm_.lemu > 0.f || comm_.xfer == kXferHost;
    if ((mode >= 2 || (mode == 1 && side_kernels)) && pf_ && p_.ngpu > 1 && (comm_.xfer == kXferCE || comm_.xfer == kXferHost))
        k_qpf_qwait<<<1, 32, 0, st_>>>(x, p_);
}

void Worker::qsa_back(int slot) {
    QsaBack& q = qpend_[slot];
    if (!q.L) return;  // the chunk ran unsplit
    Xchg xc;
    for (int g = 0; g < p_.ngpu; g++) { xc.recv[g] = xpr_[g]; xc.flags[g] = xpf_[g]; }
    if (xrecvd_ && q.ce) {  // (staged without peer access: the device slots and flags)
        xc.recv[p_.rank] = xrecvd_;
        if (xflagd_) xc.flags[p_.rank] = xflagd_;
    }
    xc.seq = xseq_;
    xc.done = xdone_;
    xc.scnt = xscnt_;
    if (q.ce) ce_prewait(xc);  // (the partials of this chunk come by the side stream's copies)
    k_qsa_comb16<<<dim3(q.ql, q.mr), HD, 0, st_>>>(q.ax, q.mr, q.prow, q.ld, ab_, q.ql * HD, xc, p_, q.nqp * HD, kv4_);
    KCHK("k_qsa_comb16 (back)");
    qsa_proj(q.L->o, q.L->o4, ab_, nullptr, q.ql * HD, part_, H, q.mr);  // [q4int2-review H2] (INT4 o_proj: L.o is empty)
    q.L = nullptr;
}

// [disk-tier-r1] one routing-trace record: [layer, rows, has lookahead, record index], the rows' experts [8][TOPK],
// the lookahead logits [8][NE] (next layer's router on this layer's MoE input)
__global__ void k_rtrace(const int* __restrict__ gsel, const float* __restrict__ la, int m, int layer, unsigned* cnt, int* ring,
                         unsigned cap) {
    __shared__ unsigned slot;
    if (threadIdx.x == 0) slot = atomicAdd(cnt, 1u);
    __syncthreads();
    if (slot >= cap) return;
    int* r = ring + (size_t)slot * kRtRec;
    const int t = threadIdx.x;
    if (t == 0) { r[0] = layer; r[1] = m; r[2] = la ? 1 : 0; r[3] = (int)slot; }
    for (int i = t; i < m * TOPK; i += blockDim.x) r[4 + i] = gsel[i];
    if (la) {
        float* f = reinterpret_cast<float*>(r + 4 + kRtRows * TOPK);
        for (int i = t; i < m * NE; i += blockDim.x) f[i] = la[(i / NE) * RROWS + i % NE];
    }
}

// [disk-tier-r01fix] the ring only on the worker flash_run dumps (rtrace_owner: the first rank-0 worker of a one-rank layout that
// holds every layer, review L4 / L7), only on a route path that fills gsel (review M4), at most a quarter of MemAvailable
// (review L6); freed by the dump (review L4). The server never dumps: the env is ignored there with a line
std::atomic<int>& rtrace_owner() { static std::atomic<int> v{0}; return v; }  // 1: flash_run wants a trace, 2: claimed
void Worker::rtrace_alloc() {
    int want = 1;
    if (!rtrace_owner().compare_exchange_strong(want, 2)) {
        static std::atomic<bool> said{false};
        if (want == 0 && !said.exchange(true))
            fprintf(stderr, "[flash] FLASH_RTRACE ignored: the routing trace is a flash_run measurement (no dump in the server)\n");
        return;
    }
    const int rv = env_int("FLASH_ROUTE", 0);
    // [qfn2-pf-p0] FLASH_RTRACE_TP=1: also on a TP layout (rank 0; the router and the routing are replicated, every layer here)
    const bool tp_ok = env_int("FLASH_RTRACE_TP", 0);  // (rtrace_alloc runs on rank 0 only)
    if ((p_.ngpu != 1 && !tp_ok) || p_.pp() || views()) {
        fprintf(stderr, "[flash] FLASH_RTRACE ignored: the trace needs one rank holding every layer (no TP / pipeline stages / views)\n");
        return;
    }
    if (!env_int("FLASH_ROUTER8", 1) || rv == 1 || rv == 2) {
        fprintf(stderr, "[flash] FLASH_RTRACE ignored: FLASH_ROUTER8=0 / FLASH_ROUTE=1 or 2 route single rows through k_route2, which does "
                "not record the experts it picks (the trace would hold stale routing)\n");
        return;
    }
    const size_t rec = (size_t)kRtRec * 4;
    const double av = (double)qe_hostmem::available(true);
    const long long want_n = std::max(1024, env_int("FLASH_RTRACE_RECS", 32768));
    const long long cap_n = std::max<long long>(1024, (long long)(0.25 * av / rec));
    rt_cap_ = (unsigned)std::min<long long>({want_n, cap_n, 0x7fffffffLL / (long long)rec});
    if ((long long)rt_cap_ < want_n)
        fprintf(stderr, "[flash] FLASH_RTRACE_RECS=%lld: %.0f MB would exceed a quarter of MemAvailable (%.1f GB): %u records instead\n",
                want_n, want_n * rec / 1e6, av / 1e9, rt_cap_);
    const size_t b = (size_t)rt_cap_ * rec;
    if (cudaHostAlloc((void**)&rt_ring_, b, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        rt_ring_ = nullptr;
        fprintf(stderr, "[flash] FLASH_RTRACE: %.0f MB of mapped host memory not available: no trace\n", b / 1e6);
        return;
    }
    memset(rt_ring_, 0, b);
    CUDA_CHECK(cudaHostGetDevicePointer((void**)&rt_ring_d_, rt_ring_, 0));
    rt_cnt_ = (unsigned*)dalloc(4);
    CUDA_CHECK(cudaMemset(rt_cnt_, 0, 4));
    rt_la_ = (float*)dalloc((size_t)kRtRows * RROWS * 4);
    fprintf(stderr, "[flash] routing trace on (FLASH_RTRACE): %u records, %.0f MB of mapped host memory\n", rt_cap_, b / 1e6);
}

void Worker::rtrace(Layer& L, int m) {
    const bool mtp = &L == &mtp_;
    const int li = mtp ? LAYERS : (int)(&L - L_.data());
    const float* la = nullptr;
    if (!mtp && li + 1 < LAYERS && L_[li + 1].here) {
        const Layer& N = L_[li + 1];
        if (N.router8.q) gemv_w8(N.router8, x_, H, rt_la_, RROWS, m, st_);
        else gemv_w16(N.router, x_, H, rt_la_, RROWS, m, st_, 1, (size_t)kRtRows * RROWS);
        la = rt_la_;
    }
    k_rtrace<<<1, 256, 0, st_>>>(gsel_, la, m, li, rt_cnt_, rt_ring_d_, rt_cap_);
    KCHK("k_rtrace");
}

// header (int32): 'RTR3', record words, TOPK, NE, records written (review L5: a reader can tell a cut file), rows per record
void Worker::rtrace_dump(const char* path) {
    if (!rt_ring_) return;
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaDeviceSynchronize());
    unsigned n = 0;
    CUDA_CHECK(cudaMemcpy(&n, rt_cnt_, 4, cudaMemcpyDeviceToHost));
    const unsigned k = std::min(n, rt_cap_);
    FILE* f = fopen(path, "wb");
    bool ok = f != nullptr;
    if (ok) {
        // [qfn2-pf-p1] (review L9) 'RTR3': + the rows per record (kRtRows; 'RTR2' records held 8)
        const int hdr[6] = {0x52545233 /* 'RTR3' */, kRtRec, TOPK, NE, (int)k, kRtRows};
        ok = fwrite(hdr, 4, 6, f) == 6 && fwrite(rt_ring_, (size_t)kRtRec * 4, k, f) == k;
        ok = (fclose(f) == 0) && ok;
    }
    if (!ok) {
        fprintf(stderr, "[flash] routing trace: writing %s failed (%s): file removed\n", path, strerror(errno));
        if (f) remove(path);
    } else {
        fprintf(stderr, "[flash] routing trace: %u records written to %s%s\n", k, path, n > rt_cap_ ? " (ring full: later ones dropped)" : "");
    }
    CUDA_CHECK(cudaFreeHost(rt_ring_));  // (review L4)
    rt_ring_ = rt_ring_d_ = nullptr;
}


// [qfn2-pf-p1] next-layer expert prefetch (default on where the host-backed rule applies; FLASH_EC_PF=0 off fixes)
// each row's top-TOPK lookahead experts counted per expert (rank by value, ties by index: the router's order)
__global__ void k_epf_mark(const float* __restrict__ la, int ld, int* __restrict__ marks) {
    __shared__ float s[NE];
    const int r = blockIdx.x, t = threadIdx.x;
    const float v = la[(size_t)r * ld + t];
    s[t] = v;
    __syncthreads();
    int rank = 0;
    for (int j = 0; j < NE; j++) rank += (s[j] > v) || (s[j] == v && j < t);
    if (rank < TOPK) atomicAdd(marks + t, 1);
}
// (review L10) entries a broken step left switched go back first; then the marked experts' host-backed groups, ordered by
// the rows that marked the expert (review M2; ties by expert, group), the first n; marks cleared
__global__ void k_epf_pick(int* __restrict__ marks, const int* __restrict__ gmap, int ndev, uintptr_t* __restrict__ tab,
                           int n, int* __restrict__ ci, uintptr_t* __restrict__ old, int* __restrict__ cnt, const char* ring) {
    __shared__ int sk[NE], sn[NE], stot;
    const int e = threadIdx.x;
    if (e < n && old[e]) {
        atomicCAS(reinterpret_cast<unsigned long long*>(tab + ci[e]), (unsigned long long)(uintptr_t)(ring + (size_t)e * GRP_BYTES),
                  (unsigned long long)old[e]);
        old[e] = 0;
    }
    if (e == 0) stot = 0;
    const int key = marks[e];
    marks[e] = 0;
    int c[NGRP], k = 0;
    if (key)
        for (int g = 0; g < NGRP; g++) {
            const int li = gmap[e * NGRP + g];
            if (li >= ndev && (tab[li - ndev] & 1)) c[k++] = li - ndev;
        }
    sk[e] = key;
    sn[e] = k;
    __syncthreads();
    if (k) atomicAdd(&stot, k);
    int base = 0;
    if (k)
        for (int f = 0; f < NE; f++) base += (sk[f] > key || (sk[f] == key && f < e)) ? sn[f] : 0;
    for (int i = 0; i < k && base + i < n; i++) { ci[base + i] = c[i]; old[base + i] = 0; }
    __syncthreads();
    if (e == 0) *cnt = min(stot, n);
}
// block k: group ci[k] host -> ring slot k, then its entry switched to the copy if it is still the host address (review L6)
__global__ void k_epf_copy(uintptr_t* __restrict__ tab, const int* __restrict__ ci, uintptr_t* __restrict__ old,
                           const int* __restrict__ cnt, char* __restrict__ ring) {
    const int k = blockIdx.x;
    if (k >= *cnt) return;
    const int i = ci[k];
    const uintptr_t p = tab[i];
    if (!(p & 1)) return;  // (cached meanwhile: nothing to do)
    const uint4* src = reinterpret_cast<const uint4*>(p & ~(uintptr_t)1);
    uint4* dst = reinterpret_cast<uint4*>(ring + (size_t)k * GRP_BYTES);
    for (size_t j = threadIdx.x; j < GRP_BYTES / 16; j += blockDim.x) dst[j] = src[j];
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicCAS(reinterpret_cast<unsigned long long*>(tab + i), (unsigned long long)p, (unsigned long long)(uintptr_t)dst) == p)
            old[k] = p;
    }
}
// switched entries back (only where the entry still points at the ring slot: review L6); stats: picked, switched, layers
__global__ void k_epf_restore(uintptr_t* __restrict__ tab, const int* __restrict__ ci, uintptr_t* __restrict__ old,
                              const int* __restrict__ cnt, const char* ring, unsigned long long* stat) {
    unsigned sw = 0;
    const int n = *cnt;
    for (int k = threadIdx.x; k < n; k += blockDim.x)
        if (old[k]) {
            sw++;
            atomicCAS(reinterpret_cast<unsigned long long*>(tab + ci[k]), (unsigned long long)(uintptr_t)(ring + (size_t)k * GRP_BYTES),
                      (unsigned long long)old[k]);
            old[k] = 0;
        }
    if (!stat) return;
    for (int o = 16; o; o >>= 1) sw += __shfl_xor_sync(~0u, sw, o);
    if (threadIdx.x == 0 && n) {
        atomicAdd(stat + 0, (unsigned long long)n);
        atomicAdd(stat + 1, (unsigned long long)sw);
    }
    if (threadIdx.x == 0) atomicAdd(stat + 3, 1ull);
}
// (review M1) true hits: the layer's jobs whose group pointer lies in its ring parity (the job builder read the copy)
__global__ void k_epf_hits(const MoeJob* __restrict__ jobs, const int* __restrict__ njobs, const char* lo, const char* hi,
                           unsigned long long* stat) {
    unsigned h = 0;
    for (int j = threadIdx.x; j < *njobs; j += blockDim.x) {
        const char* g = reinterpret_cast<const char*>(jobs[j].gq);
        h += g >= lo && g < hi;
    }
    for (int o = 16; o; o >>= 1) h += __shfl_xor_sync(~0u, h, o);
    __shared__ unsigned sh[8];
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = h;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned t = 0;
        for (int w = 0; w < (int)(blockDim.x >> 5); w++) t += sh[w];
        if (t) atomicAdd(stat + 2, (unsigned long long)t);
    }
}

// (review L11) on the worker's card, non-fatal (qe_destroy after a fault)
void Worker::epf_report() {
    if (!epf_stat_d_) return;
    cudaSetDevice(dev_);
    unsigned long long v[4] = {};
    if (cudaDeviceSynchronize() != cudaSuccess || cudaMemcpy(v, epf_stat_d_, sizeof(v), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void)cudaGetLastError();
        return;
    }
    fprintf(stderr, "[flash] GPU%d rank %d expert prefetch: %llu layers, picked %.2f / layer, switched %.2f, read by the job "
            "builder (hits) %.2f; hits / picked %.3f, late or unused %.2f / layer\n", dev_, p_.rank, v[3],
            v[3] ? (double)v[0] / v[3] : 0.0, v[3] ? (double)v[1] / v[3] : 0.0, v[3] ? (double)v[2] / v[3] : 0.0,
            v[0] ? (double)v[2] / v[0] : 0.0, v[3] ? ((double)v[1] - v[2]) / v[3] : 0.0);
}
void Worker::epf_free() {
    if (!epf_ev_join_) return;
    cudaSetDevice(dev_);
    for (int i = 0; i < LAYERS; i++) { cudaEventDestroy(epf_ev_pick_[i]); cudaEventDestroy(epf_ev_moe_[i]); }
    cudaEventDestroy(epf_ev_join_);
    epf_ev_join_ = nullptr;
    epf_on_ = false;
}

// (review L8) at the first tick, outside any capture: optional buffers (dalloc_try: off with a line when the card is short),
// the side stream at the lowest priority from mkstream (quiesce / release lists)
bool Worker::epf_alloc() {
    CUDA_CHECK(cudaSetDevice(dev_));
    epf_n_ = std::max(1, std::min(64, env_int("FLASH_EC_PF_N", epf_n_)));
    const size_t need[6] = {(size_t)MAXM * RROWS * 4, (size_t)NE * 4, (size_t)LAYERS * epf_n_ * 4,
                            (size_t)LAYERS * epf_n_ * sizeof(uintptr_t), (size_t)LAYERS * 4, (size_t)2 * epf_n_ * GRP_BYTES};
    void* p[6] = {};
    for (int i = 0; i < 6; i++)
        if (!(p[i] = dalloc_try(need[i]))) {
            fprintf(stderr, "[flash] GPU%d rank %d: next-layer expert prefetch off (FLASH_EC_PF): %.1f MB not free\n", dev_,
                    p_.rank, need[i] / 1e6);
            return false;  // (the buffers taken so far stay unused: < 10 MB)
        }
    epf_la_ = (float*)p[0]; epf_marks_ = (int*)p[1]; epf_ci_ = (int*)p[2]; epf_old_ = (uintptr_t*)p[3]; epf_cnt_ = (int*)p[4];
    epf_ring_ = (char*)p[5];
    CUDA_CHECK(cudaMemset(epf_marks_, 0, need[1]));
    CUDA_CHECK(cudaMemset(epf_old_, 0, need[3]));
    CUDA_CHECK(cudaMemset(epf_cnt_, 0, need[4]));
    if (env_int("FLASH_EC_PF_STATS", 0) && (epf_stat_d_ = (unsigned long long*)dalloc_try(4 * sizeof(unsigned long long))))
        CUDA_CHECK(cudaMemset(epf_stat_d_, 0, 4 * sizeof(unsigned long long)));
    int lo = 0, hi = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
    mkstream(&epf_st_, cudaStreamNonBlocking, lo);  // (lo: the lowest priority)
    for (int i = 0; i < LAYERS; i++) {
        CUDA_CHECK(cudaEventCreateWithFlags(&epf_ev_pick_[i], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&epf_ev_moe_[i], cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventCreateWithFlags(&epf_ev_join_, cudaEventDisableTiming));
    fprintf(stderr, "[flash] GPU%d rank %d: next-layer expert prefetch on (FLASH_EC_PF): up to %d host-backed groups per layer "
            "from %d rows, ring %.0f MB%s\n", dev_, p_.rank, epf_n_, env_int("FLASH_EC_PF_MIN_ROWS", 9), 2.0 * epf_n_ * GRP_BYTES / 1e6,
            epf_stat_d_ ? ", counters on (FLASH_EC_PF_STATS)" : "");
    return true;
}

// layer l's routing done: on the side stream, layer l+1's router on l's MoE input (x_), the marks, the pick for l+1
void Worker::epf_begin(Layer& L, int m) {
    static const int mmin = env_int("FLASH_EC_PF_MIN_ROWS", 9);  // (single-sequence steps: the fork, GEMV and joins cost more)
    if (!epf_on_ || pf_ || &L == &mtp_ || m > DECM || m < mmin) return;
    const int li = (int)(&L - L_.data());
    if (li < 0 || li + 1 >= LAYERS || !L_[li + 1].here || !L_[li + 1].router8.q) return;
    const Layer& N = L_[li + 1];
    CUDA_CHECK(cudaEventRecord(epf_ev_pick_[li], st_));  // (fork: x_ is this layer's MoE input)
    CUDA_CHECK(cudaStreamWaitEvent(epf_st_, epf_ev_pick_[li], 0));
    // (review L7) rows in chunks of 8: gemv_w8 packs x into the shared per-device workspace from 9 rows, which a GEMV on st_
    // could use at the same time; up to 8 rows it reads x_ directly
    for (int r0 = 0; r0 < m; r0 += 8)
        gemv_w8(N.router8, x_ + (size_t)r0 * H, H, epf_la_ + (size_t)r0 * RROWS, RROWS, std::min(8, m - r0), epf_st_);
    k_epf_mark<<<m, NE, 0, epf_st_>>>(epf_la_, RROWS, epf_marks_);
    k_epf_pick<<<1, NE, 0, epf_st_>>>(epf_marks_, N.gmap, N.ndev, ec_tab_d_ + N.coff, epf_n_, epf_ci_ + (size_t)(li + 1) * epf_n_,
                                      epf_old_ + (size_t)(li + 1) * epf_n_, epf_cnt_ + li + 1,
                                      epf_ring_ + (size_t)((li + 1) & 1) * epf_n_ * GRP_BYTES);
    KCHK("k_epf_pick");
    CUDA_CHECK(cudaEventRecord(epf_ev_pick_[li], epf_st_));
    epf_begun_[li] = true;
}

// layer l's MoE kernels done. (review M3) The restore of l and the copies for l+1 run on the side stream behind this point;
// the main stream waits only for the pick (x_ is overwritten from here on) and joins the side stream once, where the chain
// ends (the last layer of the step)
void Worker::epf_end(Layer& L) {
    if (!epf_on_ || pf_ || &L == &mtp_) return;
    const int li = (int)(&L - L_.data());
    if (li < 0 || li >= LAYERS) return;
    const char* ring_l = epf_ring_ + (size_t)(li & 1) * epf_n_ * GRP_BYTES;
    if (epf_launched_[li] && epf_stat_d_)  // (review M1) on st_: jobs_ still hold this layer's jobs
        k_epf_hits<<<1, 256, 0, st_>>>(jobs_, njobs_, ring_l, ring_l + (size_t)epf_n_ * GRP_BYTES, epf_stat_d_);
    if (!epf_launched_[li] && !epf_begun_[li]) return;
    if (epf_begun_[li]) CUDA_CHECK(cudaStreamWaitEvent(st_, epf_ev_pick_[li], 0));
    CUDA_CHECK(cudaEventRecord(epf_ev_moe_[li], st_));
    CUDA_CHECK(cudaStreamWaitEvent(epf_st_, epf_ev_moe_[li], 0));
    if (epf_launched_[li]) {
        k_epf_restore<<<1, 32, 0, epf_st_>>>(ec_tab_d_ + L.coff, epf_ci_ + (size_t)li * epf_n_, epf_old_ + (size_t)li * epf_n_,
                                             epf_cnt_ + li, ring_l, epf_stat_d_);
        KCHK("k_epf_restore");
        epf_launched_[li] = false;
    }
    if (epf_begun_[li]) {
        epf_begun_[li] = false;
        const Layer& N = L_[li + 1];
        k_epf_copy<<<epf_n_, 256, 0, epf_st_>>>(ec_tab_d_ + N.coff, epf_ci_ + (size_t)(li + 1) * epf_n_,
                                                epf_old_ + (size_t)(li + 1) * epf_n_, epf_cnt_ + li + 1,
                                                epf_ring_ + (size_t)((li + 1) & 1) * epf_n_ * GRP_BYTES);
        KCHK("k_epf_copy");
        epf_launched_[li + 1] = true;
    } else {  // end of the chain: one join
        CUDA_CHECK(cudaEventRecord(epf_ev_join_, epf_st_));
        CUDA_CHECK(cudaStreamWaitEvent(st_, epf_ev_join_, 0));
    }
}

#include "flash_disk.cuh"  // [disk-tier-r2 / r3]

void Worker::moe(Layer& L, int m) {
    static const int pfx = env_int("FLASH_PFX", 0);
    // [scale-m64] batched steps of more than DECM rows take this path too (the decode job lists hold DECM rows)
    if ((pf_ || m > DECM) && !(pfx & 2)) {  // prefill: router GEMM, per-expert row lists, each expert group read once for its rows
        int ns = 4;
        if (moe_pre_) {
        } else {
        if (L.router8.q) { rows8(L.router8, x_, H, rlog_, RROWS, m, st_); ns = 1; }
        else gemv_w16_rows(L.router, x_, H, rlog_, RROWS, m, st_, 4, (size_t)m * RROWS);
        k_topk_rows<<<m, NE, 0, st_>>>(rlog_, ns, gsel_, gw_, gsh_, L.stats, m);
        }
        if (dt_ && pf_ && pfs_use_) dt_pfpred(L, m);  // ([scale-m64] review H1: a wide decode step is no staged prefill)  // [disk-tier-r5] the next layer's experts, for its staging request (rlog_ is free now)
        // down into the slot buffer + ordered sums (not in deterministic mode: its fixed-point atomics are exact)
        // when the batch's slots fit the mixer scratch block
        const size_t srows = (size_t)moe_slot_rows_ + (bt_taken_ ? moe_slot_rows2c_ : 0);  // (the window cuts' buffer size)
        const size_t srows_all = (size_t)moe_slot_rows_ + (bt_taken_ ? moe_slot_rows2_ : 0);  // [q4pf-moe1w] (>= srows)
        const bool slot = !detpart_ && moe_slots_ && (size_t)m * (TOPK + 1) <= srows;
        // slot windows ([qfn-boot-det]): a larger batch (whole-batch MoE over host-backed groups, big batches) runs the
        // ordered down + sum once per window of <= srows slots (k_slot_cuts), the weights still read once; nwin bounds the
        // windows (each full window holds > srows - m slots). FLASH_MOE_WIN=0: the float-atomic k_moe_dn_pf (order noise)
        // (tried: exact fixed-point k_moe_dn_pf sums in the unused slot buffer: 1900 rows 0.277 s vs windows 0.252 s)
        static const bool win_on = env_int("FLASH_MOE_WIN", 1);
        const int nwin = (size_t)m < srows ? (int)((size_t)m * (TOPK + 1) / (srows - m)) + 2 : 0;
        const bool win = !detpart_ && !slot && moe_slots_ && win_on && nwin > 0 && nwin < kSlotCutMax;
        if (!detpart_ && !slot && !win) {
            static bool said = false;
            if (!said) {
                said = true;
                fprintf(stderr, "[flash] GPU%d: MoE down of %d rows over float atomics (slot rows %zu, windows %s): greedy output may "
                        "differ run to run (not reproducible, not batch-invariant)\n", dev_, m, srows, win_on ? "too many" : "off");
            }
        }
        static const int msync = env_int("FLASH_DBG_MOESYNC", 0);  // debug (eager only)
        if (msync) {  // bits: 1 expert-cache copy stream, 2 staging-ring copy stream, 4 comm stream, 8 st_ itself
            CUDA_CHECK(cudaStreamSynchronize(st_));
            if ((msync & 1) && ec_cs_) CUDA_CHECK(cudaStreamSynchronize(ec_cs_));
            if ((msync & 2) && dst_) CUDA_CHECK(cudaStreamSynchronize(dst_));
            if (msync & 4) CUDA_CHECK(cudaStreamSynchronize(cst_));
        }
        k_jobs_pf<<<1, NE, 0, st_>>>(m, L.gmap, L.groups, pf_ && pfs_use_ && &L != &mtp_ ? stab(L) : ctab(L), L.ndev, gsel_, gw_, gsh_,
                                     pfjobs_, pftl_, pfwl_, njobs_, slot || win ? pfinv_ : nullptr);
        auto peek = [&](const char* boundary) {
            if (g_kchk) pf_peek(p_.stage, p_.rank, &L == &mtp_ ? LAYERS : (int)(&L - L_.data()), boundary);
        };
        peek("after k_jobs_pf");
        KCHK("k_jobs_pf");
        if (dt_) dt_gate(L, pfjobs_, (int)sizeof(PfJob), true, m);  // [disk-tier-r3] absent cold groups read before the MoE (r5: and the next layer's ahead)
        if (dt_) dt_xstage(L, m);  // [disk-tier-r5b] the touched host-backed groups copied into the staging ring, the jobs pointed there
        if (!detpart_ && !slot && !win) CUDA_CHECK(cudaMemsetAsync(part_, 0, (size_t)m * H * 4, st_));
        const int mj = std::min(maxjob_pf_, maxjob_ + maxlg_ * ((m * (TOPK + 1) + PF_SHJ - 1) / PF_SHJ));  // bound of the job count
        k_jobtrap<<<1, 1, 0, st_>>>(njobs_, mj);  // a count past the grid would drop expert work silently: abort instead
        static const bool jobchk = env_int("FLASH_JOBCHK", 0);
        if (jobchk) { if (!jobchk_) { CUDA_CHECK(cudaHostAlloc((void**)&jobchk_, 32, cudaHostAllocMapped)); memset(jobchk_, 0, 32); }
                      k_jobchk<<<1, 1, 0, st_>>>(njobs_, mj, maxjob_pf_, 1, m, jobchk_); }
        // W4A8 gate_up (prefill-r3): the part's XH rows are quantized in place (each row's XQ bytes + scales fit its
        // 2H bytes; the rows are dead after this MoE, the next layer's input is gathered into them later)
        {
            int8_t* const xq = reinterpret_cast<int8_t*>(xh_);
            float2* const xqs = reinterpret_cast<float2*>(xq + H);
            // [q4pf-g128] FLASH_MOE_G128=1: MoE input scales per 128-k group (one integer flush per 128 k in gate_up instead
            // of per 64; lossy, opt-in: 10K -1.3 %)
            static const bool g128 = env_int("FLASH_MOE_G128", 0) != 0 && !moe_pre_;
            if (g128) k_xh_to_q<128><<<m, H / 16, 0, st_>>>(xh_, xq, xqs);
            else if (!moe_pre_) k_xh_to_q<64><<<m, H / 16, 0, st_>>>(xh_, xq, xqs);
            // half-group blocks (WT = 1: 128 registers, 2 blocks / SM). The whole-group variant (WT = 2, 248 registers,
            // 1 block / SM; tools/mb/mb_gu_det.cu) gave different activations for a few tokens now and then next to the
            // engine's other streams in an earlier test setup, and later proved deterministic but not faster.
            // [q4g-guwt2] Qwen4 one card: the whole-group block (WT = 2) is faster here (mb_moe4 4096 rows 1,295 -> 1,145 us,
            // bit-identical): FLASH_MOE_WT2=1 (default in the Qwen4 build), 0 off
#ifdef QE_Q35
            static const bool gu_wt2 = env_int("FLASH_MOE_WT2", 1) != 0;
#else
            static const bool gu_wt2 = env_int("FLASH_MOE_WT2", 0) != 0;
#endif
            static const bool xqchk = env_int("FLASH_DBG_XQCHK", 0);  // debug: inputs changed?
            const int li_dbg = (int)(&L - L_.data());
            if (xqchk && xqsnap_) {
                CUDA_CHECK(cudaMemcpyAsync(xqsnap_, xh_, (size_t)m * H * 2, cudaMemcpyDeviceToDevice, st_));
                CUDA_CHECK(cudaMemcpyAsync((char*)xqsnap_ + (size_t)pfbn_ * H * 2, pftl_, (size_t)m * (TOPK + 1) * 4, cudaMemcpyDeviceToDevice, st_));
            }
            lend_use(pfact_, (size_t)m * (TOPK + 1) * NGRP * GRP * 2, "MoE activations (pfact_)");
#if defined(QE_Q35) || defined(QE_FLASH_WF)  // [int8] the WF dispatch exists in the Flash-Next build too
            auto gu_wf = [&]<int WF>() {  // [q35-nf4] NF4 routed experts + INT8 shared-expert records; [q35-int6] INT6 (WF 4); [q35-kf] kf (WF 5)
                if (g128) k_moe_gu_q<128, 1, false, kGuL128, WF><<<2 * mj, 256, 0, st_>>>(pfjobs_, njobs_, pftl_, pfwl_, xq, xqs, pfact_);
                else if (gu_wt2) k_moe_gu_q<64, 2, false, kGuL128, WF><<<mj, 256, 0, st_>>>(pfjobs_, njobs_, pftl_, pfwl_, xq, xqs, pfact_);
                else k_moe_gu_q<64, 1, false, kGuL128, WF><<<2 * mj, 256, 0, st_>>>(pfjobs_, njobs_, pftl_, pfwl_, xq, xqs, pfact_);
            };
            if (L.wf == 1) gu_wf.template operator()<1>();
            else if (L.wf == 4) gu_wf.template operator()<4>();
            else if (L.wf == 5) gu_wf.template operator()<5>();  // [q35-kf] kf routed experts + INT8 shared-expert records
            else
#endif
            if (g128) k_moe_gu_q<128, 1><<<2 * mj, 256, 0, st_>>>(pfjobs_, njobs_, pftl_, pfwl_, xq, xqs, pfact_);
            else if (gu_wt2) k_moe_gu_q<64, 2><<<mj, 256, 0, st_>>>(pfjobs_, njobs_, pftl_, pfwl_, xq, xqs, pfact_);
            else k_moe_gu_q<64, 1><<<2 * mj, 256, 0, st_>>>(pfjobs_, njobs_, pftl_, pfwl_, xq, xqs, pfact_);
            static const bool gu2x = env_int("FLASH_DBG_GU2X", 0);  // debug: gate_up twice
#ifdef QE_Q35
            if (gu2x && actsnap_ && L.wf == 0) {  // ([q35-nf4] INT4 layers only: the rerun is the INT4 kernel)
#else
            if (gu2x && actsnap_) {
#endif
                const size_t rows = pfact_bytes_ / (GRP * 2);
                CUDA_CHECK(cudaMemcpyAsync(actsnap_, pfact_, pfact_bytes_, cudaMemcpyDeviceToDevice, st_));
                if (L.wf == 1) k_moe_gu_q<64, 1, false, kGuL128, 1><<<2 * mj, 256, 0, st_>>>(pfjobs_, njobs_, pftl_, pfwl_, xq, xqs, pfact_);
                else k_moe_gu_q<64, 1><<<2 * mj, 256, 0, st_>>>(pfjobs_, njobs_, pftl_, pfwl_, xq, xqs, pfact_);
                k_cmp_rows<<<(unsigned)rows, 64, 0, st_>>>(reinterpret_cast<const unsigned*>(pfact_), reinterpret_cast<const unsigned*>(actsnap_), (int)rows, GRP / 2, xqrec_, li_dbg, 2);
            }
            if (xqchk && xqsnap_) {
                k_cmp_rows<<<m, 256, 0, st_>>>(reinterpret_cast<const unsigned*>(xh_), reinterpret_cast<const unsigned*>(xqsnap_), m, H / 2, xqrec_, li_dbg, 0);
                k_cmp_rows<<<1, 256, 0, st_>>>(reinterpret_cast<const unsigned*>(pftl_), reinterpret_cast<const unsigned*>((char*)xqsnap_ + (size_t)pfbn_ * H * 2), 1, m * (TOPK + 1), xqrec_, li_dbg, 1);
            }
        }
        peek("after k_moe_gu_pf");
        KCHK("k_moe_gu_pf");
        if (slot || win) {
            // W4A8 down (prefill-r3): the act rows quantized in place, then s8 MMA (user decision: kernel -15 %)
            if (win) {
                k_slot_cuts<<<1, NE, 0, st_>>>(m, gsel_, (int)srows, nwin, slcut_);
                peek("after k_slot_cuts");
                if (p_.rank == 0) {
                    [[maybe_unused]] static const int said = fprintf(stderr, "[flash] MoE down in slot windows: %d rows x 11 slots over %zu slot rows (<= %d windows; reproducible, "
                                    "but a row's sum then depends on its batch: not batch-invariant)\n", m, srows, nwin);
                }
            }
            // [q4pf-moe1w] every window's slots fit the enlarged buffer: one down launch over all jobs (absolute slot rows)
            // and one sum kernel that adds the windows in order (k_moe_sum_w)
            const bool w1 = win && (size_t)m * (TOPK + 1) <= srows_all;
            for (int w = 0; w < (win && !w1 ? nwin : 1); w++) {
            const SlotBuf sb = win && !w1 ? SlotBuf{moe_slots_, moe_slot_rows_, moe_slots2_, 0, slcut_, w} : SlotBuf{moe_slots_, moe_slot_rows_, moe_slots2_};
            if (w == 0) {
                if (!maxloc_) {  // most local groups of one expert on this card (the act rows: <= m x 11 x maxloc)
                    for (int e = 0; e <= NE; e++) {
                        int c = 0;
                        for (int g = 0; g < NGRP; g++) c += (size_t)(e * NGRP + g) < p_.gcard.size() && p_.gcard[e * NGRP + g] == p_.rank;
                        maxloc_ = std::max(maxloc_, c);
                    }
                    if (!maxloc_) maxloc_ = NGRP;
                }
                const int nact = m * (TOPK + 1) * maxloc_;  // bound of the act rows of this part
                k_act_to_q<<<(nact * 8 + 255) / 256, 256, 0, st_>>>(pfact_, nact);
                peek("after k_act_to_q");
            }
            static const int dtt = env_int("FLASH_MOE_DQT", 2);
            // [qfn-moe-ncu] half2 slot stores + 3 blocks per SM (168 registers; ncu: 16 % occupancy, long-scoreboard and
            // lg-throttle stalls); bit-identical. FLASH_MOE_DN_PK=0: the old kernel (2-byte stores, 254 registers)
            static const bool dpk = env_int("FLASH_MOE_DN_PK", 1);
            // [q4g-dn2] down v2: one block per job, activations staged once (mb 727 -> 655 us, bit-identical);
            // FLASH_MOE_DN2=0 off (default on in the Qwen4 build)
#ifdef QE_Q35
            static const bool dn2 = env_int("FLASH_MOE_DN2", 1) != 0;
#else
            static const bool dn2 = env_int("FLASH_MOE_DN2", 0) != 0;
#endif
            if (slot_down_record(L.wf, [&]<int WF>() {
                k_moe_dn_q2<2, WF><<<mj, 256, 0, st_>>>(pfjobs_, njobs_, pfact_, sb);
                peek("after k_moe_dn_q2 (record)");
            })) {
                if (dtt == 1 || !dpk || !dn2) {
                    [[maybe_unused]] static const int said = fprintf(stderr,
                        "[flash] %s checkpoint: FLASH_MOE_DQT / FLASH_MOE_DN_PK / FLASH_MOE_DN2 ignored (MoE down v2)\n",
                        slot_down_label(L.wf, g_int8()));
                }
            } else {
                if (dtt == 1 && dpk) k_moe_dn_q<1><<<dim3(H / 16 / 4, mj), 128, 0, st_>>>(pfjobs_, njobs_, pfact_, sb);
                else if (dtt == 1) k_moe_dn_q<1, false><<<dim3(H / 16 / 4, mj), 128, 0, st_>>>(pfjobs_, njobs_, pfact_, sb);
                else if (dpk && dn2) k_moe_dn_q2<2><<<mj, 256, 0, st_>>>(pfjobs_, njobs_, pfact_, sb);
                else if (dpk) k_moe_dn_q<2, true, 3><<<dim3(H / 16 / 8, mj), 128, 0, st_>>>(pfjobs_, njobs_, pfact_, sb);
                else k_moe_dn_q<2, false><<<dim3(H / 16 / 8, mj), 128, 0, st_>>>(pfjobs_, njobs_, pfact_, sb);
                peek(dtt != 1 && dpk && dn2 ? "after k_moe_dn_q2" : "after k_moe_dn_q");
            }
            if (w1) k_moe_sum_w<<<m, H / 8, 0, st_>>>(sb, slcut_, nwin, pfinv_, m * TOPK, L.gmap, part_);
            else k_moe_sum<<<m, H / 8, 0, st_>>>(sb, pfinv_, m * TOPK, L.gmap, part_);
            peek(w1 ? "after k_moe_sum_w" : "after k_moe_sum");
            }
        } else {
#if defined(QE_Q35) || defined(QE_FLASH_WF)  // [int8] the WF dispatch exists in the Flash-Next build too
            if (L.wf == 1) k_moe_dn_pf<2, 1><<<dim3(H / 16 / 8, mj), 128, 0, st_>>>(pfjobs_, njobs_, pftl_, pfact_, part_, detpart_);
            else if (L.wf == 4) k_moe_dn_pf<2, 4><<<dim3(H / 16 / 8, mj), 128, 0, st_>>>(pfjobs_, njobs_, pftl_, pfact_, part_, detpart_);
            else if (L.wf == 5) k_moe_dn_pf<2, 5><<<dim3(H / 16 / 8, mj), 128, 0, st_>>>(pfjobs_, njobs_, pftl_, pfact_, part_, detpart_);  // [q35-kf]
            else
#endif
            k_moe_dn_pf<2><<<dim3(H / 16 / 8, mj), 128, 0, st_>>>(pfjobs_, njobs_, pftl_, pfact_, part_, detpart_);
            peek("after k_moe_dn_pf");
        }
        KCHK("k_moe_dn_pf");
        if (detpart_) k_fx_to_f<<<256, 256, 0, st_>>>(detpart_, part_, (size_t)m * H);
        if (pf_ && !rdump_.empty() && &L != &mtp_) {  // debug routing dump (eager): this prefill's rows at rd_pos_
            const size_t li = &L - L_.data(), np = rdump_.size() / LAYERS / TOPK;
            if (rd_pos_ + m <= (int)np)
                CUDA_CHECK(cudaMemcpyAsync(rdump_.data() + (li * np + rd_pos_) * TOPK, gsel_, (size_t)m * TOPK * 4,
                                           cudaMemcpyDeviceToHost, st_));
            CUDA_CHECK(cudaStreamSynchronize(st_));
        }
        if (dbgh_) {  // routing and this card's MoE partial of the layer (debug hash)
            const int li = (int)(&L - L_.data());
            const int slot = li >= 0 && li < LAYERS ? li : LAYERS;
            k_dbg_hash<<<64, 256, 0, st_>>>(reinterpret_cast<const unsigned*>(gsel_), (size_t)m * TOPK, dbgh_ + slot * DBGK + 1);
            k_dbg_hash<<<64, 256, 0, st_>>>(reinterpret_cast<const unsigned*>(part_), (size_t)m * H, dbgh_ + slot * DBGK + 2);
        }
        return;
    }
    CHECK(m <= DECM, "flash moe: %d decode rows (the job lists hold %d; more take the gathered path)", m, DECM);  // ([scale-m64] review L4)
    static const int rv = env_int("FLASH_ROUTE", 0);  // 0: v5 if m <= 8, else v4 / route2
    // grouped MoE: from FLASH_MOE_G rows (default 9; 0 off) each job computes only the rows that picked its expert
    static const int gmin = env_int("FLASH_MOE_G", 9);
    const bool grouped = gmin > 0 && m >= gmin && m > 1 && !(L.router8.q && m <= 8 && (rv == 0 || rv == 5)) && rv != 2;
    bool sel_ok = false;  // [disk-tier-r01fix] (review M4) this path wrote gsel_ (k_route2 does not)
    if (L.router8.q && m <= 8 && (rv == 0 || rv == 5)) {  // router v5: GEMV + top-10 + jobs in one kernel
        sel_ok = true;
        k_route_f<<<dim3((RF_TILES + 3) / 4, RF_SPLIT), 512, 0, st_>>>(L.router8.q, L.router8.s, x_, m, rfpart_, rfcnt_, rlog_, gsel_, gw_,
                                                     gsh_, L.stats, L.gmap, L.groups, ctab(L), L.ndev, jobs_, jw_, njobs_,
                                                     coldcnt_);
        KCHK("k_route_f");
    } else {
    int RS = 4;  // router K split (33 row tiles alone would leave most SMs idle)
    // [qfn-bdec-rks] batched steps of FLASH_KS_MIN_ROWS (17)..32 rows: the router's K over FLASH_ROUTER_KS blocks per tile
    // (its 33 tiles alone use 33 SMs, compute-bound at 32 rows); k_topk_rows sums the slices (another fp32 sum order; KL
    // measured); 1: one block per tile. Off in the batch-invariant mode (FLASH_ATTN_CHUNK=1 / fixed-point MoE sums: a
    // row's logits must not depend on the step's row count, review M1) and on the single-sequence path (review L1)
    static const int rks = std::clamp(env_int("FLASH_ROUTER_KS", 2), 1, 4);
    static const int ksmin = env_int("FLASH_KS_MIN_ROWS", 17);  // (16-row steps: measured level / slower, n=4 16.70 -> 16.81 ms)
    if (L.router8.q && rks > 1 && !dn_fx_ && in_batch_ && bnseg_ >= 2 && m >= std::max(9, ksmin) && m <= DECM && (rv == 4 || (rv != 2 && m > 1))) {
        gemv_w8_ks(L.router8, x_, H, rlog_, RROWS, m, st_, rks, (size_t)MAXM * RROWS);
        RS = rks;
    } else if (L.router8.q) { gemv_w8(L.router8, x_, H, rlog_, RROWS, m, st_); RS = 1; }
    else gemv_w16(L.router, x_, H, rlog_, RROWS, m, st_, RS, (size_t)MAXM * RROWS);
    if (RS == 1) nfs(rlog_, (size_t)m * RROWS, 0, 8);  // [i73-sm120] FLASH_NF_SITES
    if (rv == 4 || (rv != 2 && m > 1)) {  // FLASH_ROUTE=1: the previous default (v4, route2 for m = 1)  // per-row top-10 blocks + one job-building block
        k_topk_rows<<<m, NE, 0, st_>>>(rlog_, RS, gsel_, gw_, gsh_, L.stats);
        KCHK("k_topk_rows");
        sel_ok = true;
        // [qfn-bdec4-jobs] grouped rows: the job list built on FLASH_JOBS_NB blocks (each its slice of the experts; the same
        // list, bit-identical); 1: the one-block k_jobs
        static const int jnb = std::max(1, std::min(32, env_int("FLASH_JOBS_NB", 16)));
        if (grouped && jnb > 1)
            k_jobs_p<<<jnb, NE, 0, st_>>>(m, L.gmap, L.groups, ctab(L), L.ndev, gsel_, gw_, gsh_, jobs_, jw_, njobs_, coldcnt_, jrow_);
        else
            k_jobs<<<1, NE, 0, st_>>>(m, L.gmap, L.groups, ctab(L), L.ndev, gsel_, gw_, gsh_, jobs_, jw_, njobs_, coldcnt_,
                                      grouped ? jrow_ : nullptr);
        KCHK("k_jobs");
    } else {
        k_route2<<<1, NE, 0, st_>>>(rlog_, m, L.gmap, L.groups, jobs_, jw_, njobs_, RS, L.stats, ctab(L), L.ndev, coldcnt_);
    }
    }
    if (rt_ring_ && m <= kRtRows && sel_ok) rtrace(L, m);  // [disk-tier-r1]
    epf_begin(L, m);  // [qfn2-pf-p1]
    struct EpfEnd { Worker* w; Layer* l; ~EpfEnd() { w->epf_end(*l); } } epf_end_guard{this, &L};
    if (dt_) {
        dt_hint(L, m);  // [disk-tier-r4] the next layer's likely absent experts: their reads start now (no wait)
        dt_gate(L, jobs_, (int)sizeof(MoeJob), false, m);  // [disk-tier-r3] absent cold groups read before the MoE
    }
    // grid over the worst-case job count of this card (blocks past *njobs exit)
    const int maxj = std::min(maxjob_, NGRP * (m * TOPK + 1));  // blocks past *njobs exit
    static const bool jobchk_d = env_int("FLASH_JOBCHK", 0);
    if (jobchk_d) { if (!jobchk_) { CUDA_CHECK(cudaHostAlloc((void**)&jobchk_, 32, cudaHostAllocMapped)); memset(jobchk_, 0, 32); }
                    k_jobchk<<<1, 1, 0, st_>>>(njobs_, maxj, maxjob_, 2, m, jobchk_); }
#if defined(QE_Q35) || defined(QE_FLASH_WF)  // [int8] the WF dispatch exists in the Flash-Next build too
    // [q35-nf4] NF4 routed experts + INT8 shared-expert records (WF 1 kernels); [q35-int6] INT6 groups (WF 4); [q35-kf] kf (WF 5)
    if (L.wf != 0 && jobchk_d) k_jobtail<<<1, 1, 0, st_>>>(jobs_, njobs_, m, L.wf, jobchk_);  // [q35-kf-rev L1]
    auto moe_wf = [&]<int WF>() {
        if (grouped) {
            static const int gy1 = env_int("FLASH_MOE_GY", 320);
            k_moe_gu_g<WF><<<dim3(2 * GRP / 16, std::min(maxj, gy1 > 0 ? gy1 : maxj)), 128, 0, st_>>>(jobs_, njobs_, jrow_, jw_, xh_, acth_);
            KCHK("k_moe_gu_g");
            if (dn_fx_) k_moe_dn_g<true, WF><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, jrow_, acth_, part_, m);
            else k_moe_dn_g<false, WF><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, jrow_, acth_, part_, m);
            KCHK("k_moe_dn_g");
            return;
        }
        const int nt = (m + 7) / 8;
        if (nt == 1) k_moe_gu<1, WF><<<dim3(2 * GRP / 16, maxj), 128, 0, st_>>>(jobs_, njobs_, jw_, xh_, acth_, m);
        else if (nt == 2) k_moe_gu<2, WF><<<dim3(2 * GRP / 16, maxj), 128, 0, st_>>>(jobs_, njobs_, jw_, xh_, acth_, m);
        else if (nt == 3) k_moe_gu<3, WF><<<dim3(2 * GRP / 16, maxj), 128, 0, st_>>>(jobs_, njobs_, jw_, xh_, acth_, m);
        else k_moe_gu<4, WF><<<dim3(2 * GRP / 16, maxj), 128, 0, st_>>>(jobs_, njobs_, jw_, xh_, acth_, m);
        KCHK("k_moe_gu");
        if (dn_fx_) {
            if (nt == 1) k_moe_dn<1, true, false, WF><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, acth_, part_, m);
            else if (nt == 2) k_moe_dn<2, true, false, WF><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, acth_, part_, m);
            else if (nt == 3) k_moe_dn<3, true, false, WF><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, acth_, part_, m);
            else k_moe_dn<4, true, false, WF><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, acth_, part_, m);
        } else if (m <= 8 && fz_take(m, H / 16)) {
            k_moe_dn<1, false, true, WF><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, acth_, part_, m, fz_);
        } else {
            if (nt == 1) k_moe_dn<1, false, false, WF><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, acth_, part_, m);
            else if (nt == 2) k_moe_dn<2, false, false, WF><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, acth_, part_, m);
            else if (nt == 3) k_moe_dn<3, false, false, WF><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, acth_, part_, m);
            else k_moe_dn<4, false, false, WF><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, acth_, part_, m);
        }
        KCHK("k_moe_dn");
    };
    if (L.wf == 1) { moe_wf.template operator()<1>(); return; }
    if (L.wf == 4) { moe_wf.template operator()<4>(); return; }
    if (L.wf == 5) { moe_wf.template operator()<5>(); return; }
#endif
    if (grouped) {
        static const int gy = env_int("FLASH_MOE_GY", 320);  // job blocks (loop past it)
        k_moe_gu_g<<<dim3(2 * GRP / 16, std::min(maxj, gy > 0 ? gy : maxj)), 128, 0, st_>>>(jobs_, njobs_, jrow_, jw_, xh_, acth_);
        KCHK("k_moe_gu_g");
        if (dn_fx_) k_moe_dn_g<true><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, jrow_, acth_, part_, m);
        else k_moe_dn_g<false><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, jrow_, acth_, part_, m);
        KCHK("k_moe_dn_g");
        return;
    }
    NT_LAUNCH(m, k_moe_gu, dim3(2 * GRP / 16, maxj), 128, jobs_, njobs_, jw_, xh_, acth_, m);
    KCHK("k_moe_gu");
    if (dn_fx_) {  // full batch invariance (FLASH_ATTN_CHUNK=1): fixed-point sums
        const int nt = (m + 7) / 8;
        if (nt == 1) k_moe_dn<1, true><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, acth_, part_, m);
        else if (nt == 2) k_moe_dn<2, true><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, acth_, part_, m);
        else if (nt == 3) k_moe_dn<3, true><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, acth_, part_, m);
        else k_moe_dn<4, true><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, acth_, part_, m);
    } else if (m <= 8 && fz_take(m, H / 16))  // [q35-fzar] the tiles go to the peer as they finish
        k_moe_dn<1, false, true><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, acth_, part_, m, fz_);
    else
    NT_LAUNCH(m, k_moe_dn, H / 16, 256, jobs_, njobs_, acth_, part_, m);
    KCHK("k_moe_dn");
}

void Worker::ple(Layer& L, int pos, int m, const bf16* rows) {
    (void)pos; (void)rows;  // rows: staged into pler_ by body()
    flush_y(m);
    float* key = gates_;
    float* val = proj_;
    if (ple_route(L.ple_key8, pf_) == PleRoute::W8) {  // [q35-nf4] [qfn-ple-w8] INT8 key / value, by the loaded weight
        if (pf_) {
            rows8(L.ple_key8, pler_, H, key, RW, m, st_);
            rows8(L.ple_val8, pler_, H, val, H, m, st_);
        } else {
            gemv_w8(L.ple_key8, pler_, H, key, RW, m, st_);
            gemv_w8(L.ple_val8, pler_, H, val, H, m, st_);
        }
    } else if (pf_) {
        gemm_w4(L.ple_key, pler_, H, key, RW, m, st_);
        gemm_w4(L.ple_val, pler_, H, val, H, m, st_);
    } else {
        xh_pack(pler_, H, H, m, pleh_, H, st_);
        gemv_w4h(L.ple_key, pleh_, H, key, RW, m, st_);
        gemv_w4h(L.ple_val, pleh_, H, val, H, m, st_);
    }
    if (!pf_) { nfs(key, (size_t)m * RW, 0, 1); nfs(val, (size_t)m * H, 0, 2); }  // [i73-sm120]
    float* gv = proj2_;              // [m][10240]
    float* gvn = (float*)hn_;        // hn_ is [MAXM][10240] bf16 = half the bytes: use yd_ instead
    gvn = yd_;
    k_ple_gate<<<dim3(HC, m), 256, 0, st_>>>(key, val, R_, L.ple_nk, L.ple_nq, L.ple_nc, gv, gvn);
    KCHK("k_ple_gate");
    k_ple_conv<<<RW / 256, 256, 0, st_>>>(gv, gvn, L.ple_conv, L.ple_hist, L.ple_pend, posd_ + 1, R_, m, pf_);
    KCHK("k_ple_conv");
}

void Worker::body(int m) {
    CUDA_CHECK(cudaMemcpyAsync(toks_, tok_h_, m * 4, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync(posd_, pos_h_, 8, cudaMemcpyHostToDevice, st_));
    if (layer_here(PLE_LAYER)) CUDA_CHECK(cudaMemcpyAsync(pler_, ple_h_, (size_t)m * H * 2, cudaMemcpyHostToDevice, st_));  // (stages without the PLE layer: none)
    comm_begin_unit(ctr_, st_);
    trunk(m, toks_);
    CUDA_CHECK(cudaMemcpyAsync(out_h_, otok_, m * 4, cudaMemcpyDeviceToHost, st_));
}

// trunk forward of m rows (tokens on the device, positions posd_[0].., commit posd_[1], n-gram rows in pler_):
// argmax per row -> otok_, trunk residual rows -> Rsave_
void Worker::trunk(int m, const int* toks) {
    ll_idx_ = 0;
    curpos_ = posd_;
    k_step_bump<<<1, 1, 0, st_>>>(stepc_);
    // pipeline stage after the first: the residual rows come from the previous stage (decode: its device staging rows,
    // filled before the launch; prefill: already in the batch R, pp_in_rows)
    if (!p_.first()) {
        if (!pf_) CUDA_CHECK(cudaMemcpyAsync(R_, pp_din_, (size_t)m * RW * 4, cudaMemcpyDeviceToDevice, st_));
    } else {
        k_embed<<<m, 256, 0, st_>>>(embed_, toks, R_);
        KCHK("k_embed");
        nfs_li_ = LAYERS + 1; nfs(R_, (size_t)m * RW, 0, 40);  // [i73-sm120]
    }
    for (int li = p_.l0; li < p_.l1; li++) {
        Layer& L = L_[li];
        nfs_li_ = li;  // [i73-sm120] FLASH_NF_SITES
        if (li == PLE_LAYER) { ple(L, 0, m, nullptr); if (nfs_d_) { flush_y(m); nfs(R_, (size_t)m * RW, 0, 3); } }
        tail_pf(L.full ? L.qkv : L.dn_in8, m);  // [qfn-tailpf] the mixer's first dense weights, from k_hcu's tail
        hc_read(L.hca, m, true);
        tpf_p_ = nullptr; tpf_b_ = 0;  // (consumed by k_hcu, or unused on the other HC paths)
        nfs(x_, (size_t)m * H, 1, 4);
        if (dfl_) dfl_tap(li, m, 0, m);  // [q35-dflash-build] the block input of a tap layer
        fz_mod_ = true;  // [q35-fzar] next read: L.hcm (a trunk read)
        if (L.full) qsa(L, li, 0, m);
        else gdn(L, li, 0, m);
        nfs(part_, (size_t)m * H, 0, 5);
        next_hc_ = &L.hcm;
        hc_write(m);
        if (nfs_d_) { flush_y(m); nfs(R_, (size_t)m * RW, 0, 6); }
        bdump(li, 0, m, m);  // debug FLASH_BDUMP (as trunk_b: [qfn-boot-det] single vs batched check)
        tail_pf(L.router8, m);  // the router's weights
        hc_read(L.hcm, m, true);
        tpf_p_ = nullptr; tpf_b_ = 0;
        nfs(x_, (size_t)m * H, 1, 7);
        // [q35-fzar] next read: the next layer's hca (not before the PLE layer, whose ple() flushes y first, nor after the last)
        fz_mod_ = li + 1 < p_.l1 && li + 1 != PLE_LAYER;
        moe(L, m);
        nfs(part_, (size_t)m * H, 0, 9);
        next_hc_ = li + 1 < p_.l1 ? &L_[li + 1].hca : p_.last() ? &mixer_ : nullptr;
        hc_write(m);
        if (nfs_d_) { flush_y(m); nfs(R_, (size_t)m * RW, 0, 10); }
        steer_mark(li, nullptr);  // the layer output: steered by the next HC read (fused) or flush_y
        if (nfl_d_) { flush_y(m); nf_layer(li, m); }
        bdump(li, 1, m, m);
        if (cap_) {  // activation capture (eager): the layer output with its steering applied
            steer_flush(m);
            k_capture<<<(H + 255) / 256, 256, 0, st_>>>(R_, inj_, ypend_ ? y_ : nullptr, m, cap_skip_, cap_ + (size_t)li * H);
        }
        if (dump_) {  // debug (eager only): residual after every layer ([48][m][10240])
            flush_y(m);
            CUDA_CHECK(cudaStreamSynchronize(st_));
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(dump_ + (size_t)li * m * RW, R_, (size_t)m * RW * 4, cudaMemcpyDeviceToHost));
        }
    }
    flush_y(m);
    if (!p_.last()) {  // pipeline stage before the last: the rows go to the next stage (prefill: from the batch R)
        if (!pf_) CUDA_CHECK(cudaMemcpyAsync(pp_dout_, R_, (size_t)m * RW * 4, cudaMemcpyDeviceToDevice, st_));
        return;
    }
    if (Rsave_) CUDA_CHECK(cudaMemcpyAsync(Rsave_, R_, (size_t)m * RW * 4, cudaMemcpyDeviceToDevice, st_));
    if (pf_) {  // prefill: only the last row needs the head
        float* Rt = R_;
        R_ = R_ + (size_t)(m - 1) * RW;
        hc_read(mixer_, 1, false);
        R_ = Rt;
        if (sampling_) head_sample(1, otok_);
        else head(1, otok_);
        return;
    }
    hc_read(mixer_, m, false);
    if (sampling_) head_sample(m, otok_);
    else head(m, otok_);
}

__global__ void k_remap_cand(float* __restrict__ pairs, int n, const int* __restrict__ map) { QE_IDLE_PROBE_SITE;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) pairs[2 * i + 1] = __int_as_float(map[__float_as_int(pairs[2 * i + 1])]);
}

// grammar mask on a permuted vocabulary slice: logits row r (r < m), local row i = token map[i]; bit clear -> -inf
__global__ void k_mask_perm(float* __restrict__ logits, int n, const int* __restrict__ map, const unsigned* __restrict__ bits,
                            int words) { QE_IDLE_PROBE_SITE;
    const unsigned* b = bits + (size_t)blockIdx.y * words;
    float* row = logits + (size_t)blockIdx.y * n;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int t = map[i];
        if (!((b[t >> 5] >> (t & 31)) & 1u)) row[i] = -INFINITY;
    }
}

// [q4-grammar-batch] rows of a batched head with a mask flag: tokens outside row r of the mask pool -> -inf
__global__ void k_mask_rows(float* __restrict__ logits, int n, const int* __restrict__ map, const unsigned* __restrict__ bits,
                            int words, const int* __restrict__ flags) { QE_IDLE_PROBE_SITE;
    if (!flags[blockIdx.y]) return;
    const unsigned* b = bits + (size_t)blockIdx.y * words;
    float* row = logits + (size_t)blockIdx.y * n;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int t = map[i];
        if (!((b[t >> 5] >> (t & 31)) & 1u)) row[i] = -INFINITY;
    }
}
void Worker::mask_rows_apply(int m, int n, const int* map) {
    if (mrows_) k_mask_rows<<<dim3(32, m), 256, 0, st_>>>(logits_, n, map, mpool_d_, MASK_WORDS, mrows_);
}

// [tool-choice-ban] row r of a head (slot rows[r], or *cur for a single-sequence head): its banned local rows -> -inf
__global__ void k_ban_rows(float* __restrict__ logits, int n, int m, const int* __restrict__ rows, const int* __restrict__ cur,
                           const int* __restrict__ tab, int ns) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= m) return;
    const int s = rows ? rows[r] : *cur;
    if (s < 0 || s >= ns) return;
    const int* l = tab + (size_t)s * Worker::BAN_W;
    const int c = min(l[0], Worker::BAN_W - 1);
    for (int i = 0; i < c; i++)
        if (l[1 + i] >= 0 && l[1 + i] < n) logits[(size_t)r * n + l[1 + i]] = -INFINITY;
}

__global__ void k_ban_bind(int* __restrict__ cur, int s) { QE_IDLE_PROBE_SITE; *cur = s; }
void Worker::ban_bind(int s) { k_ban_bind<<<1, 1, 0, st_>>>(bcur_d_, s); }

void Worker::ban_apply(int m, int n, const int* rows) {
    if (!ban_any_) return;
    k_ban_rows<<<(m + 63) / 64, 64, 0, st_>>>(logits_, n, m, rows, bcur_d_, ban_d_, (int)slots_.size());
}

void Worker::set_ban(int slot, const int* ids, int n) {
    CHECK(slot >= 0 && slot < (int)slots_.size(), "flash set_ban slot %d", slot);
    if (n <= 0 && !ban_any_) return;  // nothing was ever banned: no change at all
    CUDA_CHECK(cudaSetDevice(dev_));
    if (!ban_any_) {  // the first ban: every cached graph goes (captured again, now with the ban kernel in the heads)
        drop_all_graphs(nullptr);
        ban_inv_.assign(VOCAB, -1);
        if (lmap_) {
            std::vector<int> map(vslice());
            copy_lmap(map.data());
            for (int i = 0; i < (int)map.size(); i++)
                if (map[i] >= 0 && map[i] < VOCAB) ban_inv_[map[i]] = i;
        }
        ban_bind(cur_slot_);
        ban_any_ = true;
    }
    int row[BAN_W] = {0};
    for (int i = 0; i < n; i++)
        if (ids[i] >= 0 && ids[i] < VOCAB && ban_inv_[ids[i]] >= 0 && row[0] < BAN_W - 1) row[1 + row[0]++] = ban_inv_[ids[i]];
    CUDA_CHECK(cudaMemcpyAsync(ban_d_ + (size_t)slot * BAN_W, row, sizeof(row), cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));  // (row is on the stack)
}

// [q35-h4samp] sampled rows on the two-stage head: allowed when no masks / bans apply and every slot that samples keeps
// top_k <= FLASH_HEAD4R_TOPK (default 20): its kept tokens are then among the exact values of the INT4 screen's top 64
// (the sampler only ever sees 64 candidates); a larger or no top_k (64) keeps the INT8 head
bool Worker::h4_sample_ok() const {
#ifdef QE_Q35
    static const int on = env_int("FLASH_HEAD4R_SAMPLE", 1);
#else
    static const int on = env_int("FLASH_HEAD4R_SAMPLE", 0);
#endif
    static const int kmax = env_int("FLASH_HEAD4R_TOPK", 20);
    if (h4r_ > 0 && !lm_.q) return true;  // [q35-head8drop] no INT8 head: every sampled row (masks / bans on the screen)
    if (!on || h4r_ <= 0 || con_ || ban_any_ || mrows_) return false;
    for (size_t i = 0; i < sson_.size(); i++)
        if (sson_[i] && (i >= stopk_.size() || stopk_[i] > kmax)) return false;
    return true;
}
void Worker::h4_cand(int m, const int* banrows) {
    const int nv = p_.voc1 - p_.voc0;
    gemv_w4(lm4_, x_, H, logits_, nv, m, st_);
    if (lpb_) lp_reduce(m, nv);  // [q4-logprobs-batch]
    if (con_) lp_copy(m);
    if (con_) k_mask_perm<<<dim3(32, m), 256, 0, st_>>>(logits_, nv, lmap_, mask_d_, MASK_WORDS);
    mask_rows_apply(m, nv, lmap_);
    ban_apply(m, nv, banrows);
    h4_select(logits_, nv, m, kH4MaxR, h4ws_, st_);
    h4_rescore_bf16(h4host_, x_, H, m, kH4MaxR, h4ws_, st_);
    if (lpb_) lp_done(m, nv, lmap_, &h4ws_, kH4MaxR);  // (review L1: the rescored candidates' exact values)
    h4_topk(h4ws_, m, kH4MaxR, ~0ull, kH4MaxR, 0, cand_, st_);  // exact values sorted, ids = local rows
    KCHK("head4r sample");
}

void Worker::head_sample(int m, int* dst) {  // full lm_head, local top-64 -> gathered -> same sample on every card
    const int nv = p_.voc1 - p_.voc0;
    if (nf_d_) k_nonfinite<<<8, 256, 0, st_>>>(x_, m, H, nf_d_, nfr_d_, MAXM);  // guard, as in head()
    if (m <= kH4MaxRows && h4_sample_ok()) {
        h4_cand(m, nullptr);
        k_remap_cand<<<(m * kTopK + 255) / 256, 256, 0, st_>>>(cand_, m * kTopK, lmap_);
        allgather_small(cand_, m * kTopK * 2, cand_all_, comm_, p_.rank, ctr_, st_);
        sample_rows(cand_all_, p_.ngpu, m, sp_, dst, st_, vchain_ && m > 1, vchain_ ? vtok_ + 1 : nullptr);
        return;
    }
    gemv_w8(lm_, x_, H, logits_, nv, m, st_);
    if (con_) lp_copy(m);
    if (con_) k_mask_perm<<<dim3(32, m), 256, 0, st_>>>(logits_, nv, lmap_, mask_d_, MASK_WORDS);
    ban_apply(m, nv, nullptr);  // (single sequence: the bound slot)
    topk_local(logits_, nv, m, 0, cand_, st_);
    k_remap_cand<<<(m * kTopK + 255) / 256, 256, 0, st_>>>(cand_, m * kTopK, lmap_);
    allgather_small(cand_, m * kTopK * 2, cand_all_, comm_, p_.rank, ctr_, st_);
    sample_rows(cand_all_, p_.ngpu, m, sp_, dst, st_, vchain_ && m > 1, vchain_ ? vtok_ + 1 : nullptr);
}

// the bound slot's parameters; each slot keeps its own (batched steps sample every row with its slot's, see head_sample_b)
void Worker::set_sampling(float temperature, float top_p, int top_k, float min_p, unsigned long long seed) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    sampling_ = temperature > 0.f;
    SampleParams h{};
    h.temperature = temperature > 0.f ? temperature : 1.f;
    h.top_p = top_p > 0.f && top_p <= 1.f ? top_p : 1.f;
    h.top_k = top_k >= 1 && top_k <= kTopK ? top_k : kTopK;
    h.min_p = min_p;
    h.seed = seed;
    h.counter = 0;
    h.pen = pen_of(cur_slot_);  // penalty off until set_penalty
    if ((int)stopk_.size() <= cur_slot_) stopk_.resize(cur_slot_ + 1, kTopK);
    stopk_[cur_slot_] = h.top_k;
    CUDA_CHECK(cudaMemcpy(sp_, &h, sizeof(h), cudaMemcpyHostToDevice));
    if (spslot_) {
        CUDA_CHECK(cudaMemcpy(spslot_ + cur_slot_, &h, sizeof(h), cudaMemcpyHostToDevice));
        sson_[cur_slot_] = sampling_;
        const int on = sampling_;
        CUDA_CHECK(cudaMemcpy(sson_d_ + cur_slot_, &on, 4, cudaMemcpyHostToDevice));
    }
}

void Worker::set_penalty(float presence, float frequency, const int* seed, int n) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    const float pf[2] = {presence, frequency};
    if (presence != 0.f || frequency != 0.f) {
        n = std::max(0, std::min(n, kPenSeedMax));
        if (n > 0) CUDA_CHECK(cudaMemcpy(pseed_d_, seed, (size_t)n * 4, cudaMemcpyHostToDevice));
        pen_reset(pen_of(cur_slot_), VOCAB, pseed_d_, n, st_);
    }
    CUDA_CHECK(cudaMemcpyAsync((char*)sp_ + offsetof(SampleParams, presence), pf, 8, cudaMemcpyHostToDevice, st_));
    if (spslot_)
        CUDA_CHECK(cudaMemcpyAsync((char*)(spslot_ + cur_slot_) + offsetof(SampleParams, presence), pf, 8,
                                   cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
}

void Worker::pen_host(const int* toks, int n, int pos) {
    CUDA_CHECK(cudaSetDevice(dev_));
    for (int i = 0; i < n; i += 16) pen_commit_host(sp_, toks + i, std::min(16, n - i), pos + i, st_);
}

void Worker::set_no_lookup(int slot, bool off) {
    CUDA_CHECK(cudaSetDevice(dev_));
    const int v = off ? 1 : 0;
    CUDA_CHECK(cudaMemcpyAsync(nolk_d_ + slot, &v, 4, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
}

void Worker::head_sample_b(int m, int* dst, const int* rs, const int* ext) {  // as head_sample, every row with its slot's parameters (greedy rows: argmax)
    const int nv = p_.voc1 - p_.voc0;
    if (nf_d_) k_nonfinite<<<8, 256, 0, st_>>>(x_, m, H, nf_d_, nfr_d_, MAXM);  // guard, as in head()
    if (m <= kH4MaxRows && h4_sample_ok()) {  // [q35-h4samp] (greedy rows of the batch: the top-1 of the exact values)
        h4_cand(m, rs ? rs : rslot_);
        k_remap_cand<<<(m * kTopK + 255) / 256, 256, 0, st_>>>(cand_, m * kTopK, lmap_);
        allgather_small(cand_, m * kTopK * 2, cand_all_, comm_, p_.rank, ctr_, st_);
        sample_rows_slots(cand_all_, p_.ngpu, m, spslot_, rs ? rs : rslot_, sson_d_, dst, st_, ext);
        return;
    }
    gemv_w8(lm_, x_, H, logits_, nv, m, st_);
    if (lpb_) lp_reduce(m, nv), lp_done(m, nv, lmap_, nullptr, 0);  // [q4-logprobs-batch]
    if (con_) lp_copy(m);
    if (con_) k_mask_perm<<<dim3(32, m), 256, 0, st_>>>(logits_, nv, lmap_, mask_d_, MASK_WORDS);  // (a constrained batch of one)
    mask_rows_apply(m, nv, lmap_);
    ban_apply(m, nv, rs ? rs : rslot_);
    topk_local(logits_, nv, m, 0, cand_, st_);
    k_remap_cand<<<(m * kTopK + 255) / 256, 256, 0, st_>>>(cand_, m * kTopK, lmap_);
    allgather_small(cand_, m * kTopK * 2, cand_all_, comm_, p_.rank, ctr_, st_);
    sample_rows_slots(cand_all_, p_.ngpu, m, spslot_, rs ? rs : rslot_, sson_d_, dst, st_, ext);
}

// [q4-two-small-r3] the disk tier's n-gram row reader (ngram_rowcache.h; single-threaded, so behind a lock): one per process on two
// TP cards, whose ranks stage the same rows each step (one cache in the host plan's n-gram share, each row read once: the second
// rank finds the first one's rows in the cache); one card: its own (an uncontended lock)
struct NgRows {
    std::mutex mu;
    std::shared_ptr<qe_ngram::RowReader> rr;
    std::string path;  // ([q4-two-small-r3fix] review N5: shared only by ranks reading the same n-gram table)
};
static std::mutex g_ngrows_mu;
static std::weak_ptr<NgRows> g_ngrows;

bool Worker::start_ngram_stage(const HostTables* ht, bool soft) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CHECK(!ht->ngram8.empty(), "FLASH_NGRAM_PIN=0 needs a quantized n-gram table (int8, q6, q5, q4g32)");
    if (ngp_.flags) return true;  // (already staged)
    const size_t rows = (size_t)MAXM * PLE_HEADS;
    long long* req = nullptr;
    uint8_t* stage = nullptr;
    unsigned* flags = nullptr;
    void *dr = nullptr, *ds = nullptr, *df = nullptr;
    if (soft) {  // (runtime switch under host-memory pressure: a failed allocation keeps the pinned table, no abort)
        const unsigned fl = cudaHostAllocMapped | cudaHostAllocPortable;
        bool ok = cudaHostAlloc((void**)&req, rows * 8, fl) == cudaSuccess && cudaHostAlloc((void**)&stage, rows * NGRAM_Q8_ROW, fl) == cudaSuccess &&
                  cudaHostAlloc((void**)&flags, 16, fl) == cudaSuccess;
        ok = ok && cudaHostGetDevicePointer(&dr, req, 0) == cudaSuccess && cudaHostGetDevicePointer(&ds, stage, 0) == cudaSuccess &&
             cudaHostGetDevicePointer(&df, flags, 0) == cudaSuccess;
        if (!ok) {
            cudaGetLastError();
            for (void* q : {(void*)req, (void*)stage, (void*)flags})
                if (q) cudaFreeHost(q);
            cudaGetLastError();
            return false;
        }
        memset(flags, 0, 16);
    } else {
    CUDA_CHECK(cudaHostAlloc((void**)&req, rows * 8, cudaHostAllocMapped | cudaHostAllocPortable));
    CUDA_CHECK(cudaHostAlloc((void**)&stage, rows * NGRAM_Q8_ROW, cudaHostAllocMapped | cudaHostAllocPortable));
    CUDA_CHECK(cudaHostAlloc((void**)&flags, 16, cudaHostAllocMapped | cudaHostAllocPortable));
    memset(flags, 0, 16);
    CUDA_CHECK(cudaHostGetDevicePointer(&dr, req, 0));
    CUDA_CHECK(cudaHostGetDevicePointer(&ds, stage, 0));
    CUDA_CHECK(cudaHostGetDevicePointer(&df, flags, 0));
    }
    ngp_.req = (long long*)dr;
    ngp_.stage = (const uint8_t*)ds;
    ngp_.flags = (unsigned*)df;
    // the GPU must never read the (pageable) file mapping in this mode: no table pointers on the device side
    for (int i = 0; i < 128; i++) { ngp_.q8[i] = nullptr; ngp_.shard[i] = nullptr; }
    // the host side: poll the request, copy the rows (page cache / disk through the file mapping), report done
    const bool slog = env_int("FLASH_NGRAM_STAGE_LOG", 0);
    const int rank = p_.rank;
    // the request flag is written by the GPU into mapped host memory: no futex to sleep on, the thread polls it.
    // While requests come it spins (a decode step asks once per step: 9 ms at c=1, 23 ms at c=8 on 3 cards; the GPU
    // waits for the rows, so a sleeping poller would sit in series with every step); after FLASH_NGRAM_SPIN_MS (50)
    // without one it only sleeps between polls, 50 us for the first second, then 1 ms: an idle server costs ~0.1 %
    // of a core per card and the first request after a pause waits at most one sleep (issue #5: the old loop
    // restarted a 4096-pause spin after every 50 us sleep, half a core per card). -1: never sleeps.
    static const int spin_ms = env_int("FLASH_NGRAM_SPIN_MS", 50);
    // [disk-tier-r4] with the disk tier on (a host short of RAM): the rows through the engine's row cache + parallel page reads
    // (ngram_rowcache.h) instead of page faults on the mapping, one after another. FLASH_NGRAM_ROWCACHE=0: off; _MB: the cache
    // (default 512); FLASH_NGRAM_READ_THREADS: parallel reads (default 16)
    std::shared_ptr<qe_ngram::RowReader> rr;
    std::shared_ptr<NgRows> nr;
    const bool ng_share = p_.ngpu == 2 && !p_.pp() && !views();
    std::unique_lock<std::mutex> ngl(g_ngrows_mu);
    if (dt_ && ng_share) nr = g_ngrows.lock();
    if (nr && nr->path != ht->ngram8_path) nr.reset();  // (another engine's table: not shared)
    if (nr) {
        rr = nr->rr;
        fprintf(stderr, "[flash] GPU%d n-gram rows (disk tier): the other card's row cache and readers (one per process)\n", dev_);
    } else if (dt_ && env_int("FLASH_NGRAM_ROWCACHE", 1) != 0 && !ht->ngram8_path.empty() && ht->ngram8_off.size() == ht->ngram8.size()) {
        bool dr = false;
        const int fd = dt_open(ht->ngram8_path, O_RDONLY, &dr), fdb = ::open(ht->ngram8_path.c_str(), O_RDONLY);
        struct stat fs_;
        if (fd >= 0 && fstat(fd, &fs_) == 0) {  // ([disk-tier-r45fix] review M3: the file's size bounds every page read)
            const size_t cb = (size_t)std::max(0, env_int("FLASH_NGRAM_ROWCACHE_MB", 512)) << 20;
            // (review L3: the reader owns both descriptors from here on)
            rr = std::make_shared<qe_ngram::RowReader>(fd, fdb, ht->ngram8_path, ht->ngram8_off, (long long)NGRAM_ROWS, ht->ngrb, cb,
                                                        std::clamp(env_int("FLASH_NGRAM_READ_THREADS", 16), 1, 64), (int)rows,
                                                        (uint64_t)fs_.st_size);
            if (!rr->ok()) rr.reset();
        } else {
            if (fd >= 0) ::close(fd);
            if (fdb >= 0) ::close(fdb);
        }
        if (rr) {
            nr = std::make_shared<NgRows>();
            nr->rr = rr;
            nr->path = ht->ngram8_path;
            if (ng_share) g_ngrows = nr;
            fprintf(stderr, "[flash] GPU%d n-gram rows (disk tier): row cache %.0f MB (%zu rows; in the host plan's n-gram share), %s page "
                    "reads, %d threads, from %s%s\n", dev_, rr->cache().bytes() / 1048576.0, rr->cache().rows(), dr ? "O_DIRECT" : "buffered",
                    std::clamp(env_int("FLASH_NGRAM_READ_THREADS", 16), 1, 64), ht->ngram8_path.c_str(),
                    ng_share ? " (shared by both cards)" : "");
        }
    }
    ngl.unlock();
    // [disk-tier-r45fix] (review L3) the staging thread stops at ngram_stop (qe_destroy, flash_run's exit): joined, then its
    // mapped buffers and the row reader go
    ng_stop_ = std::make_shared<std::atomic<bool>>(false);
    std::shared_ptr<std::atomic<bool>> stop = ng_stop_;
    ng_thr_.t = std::thread([ht, req, stage, flags, slog, rank, rr, nr, rows, stop] {
        std::vector<long long> rq(rr ? rows : 0);
        std::vector<char> bad(rr ? rows : 0);
        unsigned last = 0;
        double tsum = 0, tmax = 0;
        long long nreq = 0, nrows = 0;
        using clk = std::chrono::steady_clock;
        auto busy = clk::now();
        unsigned spins = 0;
        bool idle = false;
        while (!stop->load(std::memory_order_relaxed)) {
            const unsigned s2 = *(volatile unsigned*)&flags[0];
            if (s2 == last) {
                if (!idle) {
                    if (++spins < 1024) { __builtin_ia32_pause(); continue; }
                    spins = 0;  // (the clock every 1024 pauses)
                    if (spin_ms < 0 || clk::now() - busy < std::chrono::milliseconds(spin_ms)) continue;
                    idle = true;
                }
                std::this_thread::sleep_for(clk::now() - busy < std::chrono::seconds(1) ? std::chrono::microseconds(50)
                                                                                      : std::chrono::microseconds(1000));
                continue;
            }
            spins = 0;
            idle = false;
            __sync_synchronize();
            const double t0 = slog ? std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count() : 0;
            const int n = *(volatile int*)&flags[2];
            if (rr && n <= (int)rows) {  // [disk-tier-r4] row cache + parallel reads
                // ([disk-tier-r45fix] review M3: a row that cannot be read is the poison row, its requests fail through the NaN
                // guard; the mapping is not read after an I/O error: its page would raise SIGBUS)
                for (int i = 0; i < n; i++) rq[i] = ((volatile long long*)req)[i];
                std::lock_guard<std::mutex> g(nr->mu);  // ([q4-two-small-r3] one reader for both cards)
                const long long f0 = rr->failed;
                rr->fetch(rq.data(), n, stage, bad.data());
                static std::atomic<int> nlog{0};
                if (rr->failed > f0 && nlog++ < 5)
                    fprintf(stderr, "[flash] n-gram rows rank %d: %lld rows could not be read from %s (%s): the requests that use them fail "
                            "(the rows are tried again after 10 s)\n", rank, rr->failed - f0, ht->ngram8_path.c_str(), rr->pool().err().c_str());
            } else
            for (int i = 0; i < n; i++) {
                const long long r = ((volatile long long*)req)[i];
                memcpy(stage + (size_t)i * ht->ngrb, ht->ngram8[r / NGRAM_ROWS] + (size_t)(r % NGRAM_ROWS) * ht->ngrb,
                       ht->ngrb);  // (slots of the table's row bytes, as the row reader writes them)
            }
            __sync_synchronize();
            *(volatile unsigned*)&flags[1] = s2;
            last = s2;
            busy = std::chrono::steady_clock::now();
            if (slog) {
                const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count() - t0;
                tsum += dt; tmax = std::max(tmax, dt); nreq++; nrows += n;
                if (nreq % 25 == 0)
                    fprintf(stderr, "[flash] n-gram stage rank %d: %lld requests, %.1f rows each, service mean %.1f us max %.1f us%s\n",
                            rank, nreq, (double)nrows / nreq, tsum / nreq * 1e6, tmax * 1e6,
                            rr ? (", row cache hits " + std::to_string(rr->hits) + " misses " + std::to_string(rr->misses) + " pages " +
                                  std::to_string(rr->pages) + " failed " + std::to_string(rr->failed)).c_str() : "");
            }
        }
    });
    ng_bufs_[0] = req;
    ng_bufs_[1] = stage;
    ng_bufs_[2] = flags;
    return true;
}

// [disk-tier-r45fix] (review L3) the staging thread's stop: the work streams are drained by the caller (dt_stop), so no kernel
// waits on the thread; joined, then the mapped request / row / flag buffers and the row reader (its threads and descriptors) go
void Worker::ngram_stop() {
    if (!ng_thr_.t.joinable()) return;
    ng_stop_->store(true);
    ng_thr_.t.join();
    for (void*& q : ng_bufs_)
        if (q) { (void)cudaFreeHost(q); q = nullptr; }
    cudaGetLastError();
    ngp_.req = nullptr;
    ngp_.stage = nullptr;
    ngp_.flags = nullptr;
}

void Worker::set_constrained(int slot, bool on) {
    con_slot_.at(slot) = on;
    if (slot == cur_slot_) con_ = on;
    if (!on) set_lp(slot, false);
}
void Worker::set_lp(int slot, bool on) {
    const size_t nv = p_.voc1 - p_.voc0;
    if (on && p_.last() && !lp_host_.at(slot)) {
        CUDA_CHECK(cudaSetDevice(dev_));
        CUDA_CHECK(cudaMallocHost((void**)&lp_host_[slot], (size_t)MASK_ROWS * nv * 4));
        if (lp_map_.empty()) {
            lp_map_.resize(nv);
            copy_lmap(lp_map_.data());
        }
    }
    lp_slot_.at(slot) = on && p_.last();
    if (slot == cur_slot_) lp_h_ = lp_of(slot);
    lpst_n_.at(slot) = 0;  // ([q4-logprobs-batch] no batched rows of an earlier capture)
}
void Worker::lp_read(int slot, int row, float* out) {
    if (!p_.last() || !lp_host_.at(slot)) return;
    // (no sync: every path that returns a token synced this stream first; in pp this stream is a stage thread's)
    const int nv = p_.voc1 - p_.voc0;
    const float* l = lp_host_[slot] + (size_t)row * nv;
    for (int i = 0; i < nv; i++)
        if (lp_map_[i] >= 0 && lp_map_[i] < VOCAB) out[lp_map_[i]] = l[i];
}
// [q4-logprobs-batch] the slot stays captured, unconstrained: its batched steps reduce its rows on the device (lp_reduce)
void Worker::set_lp_batched(int slot) {
    con_slot_.at(slot) = 0;
    if (slot == cur_slot_) con_ = false;
    lpst_n_.at(slot) = 0;
}
int Worker::lp_top(int slot, int row, float* cand, double* part, float* exact) const {
    if (!p_.last() || row < 0 || row >= lpst_n_.at(slot)) return 0;
    memcpy(cand, lpst_c_[slot].data() + (size_t)row * LP_K * 2, (size_t)LP_K * 2 * 4);
    memcpy(exact, lpst_x_[slot].data() + (size_t)row * LP_K, (size_t)LP_K * 4);
    memcpy(part, lpst_s_[slot].data() + (size_t)row * LP_PARTS * 2, (size_t)LP_PARTS * 2 * 8);
    return 1;
}
static_assert(Worker::LP_K == kTopK, "lp candidates = the sampler's top-k list");
// grid (LP_PARTS, m): part p of row r of this card's raw logits slice -> {max, sum exp(x - max)} (non-finite values count
// as unreachable, as the server's log-softmax); exp in fp32, the sum in fp64
__global__ void __launch_bounds__(256) k_lp_lse(const float* __restrict__ logits, int n, double* __restrict__ out) { QE_IDLE_PROBE_SITE;
    __shared__ float smx[8];
    __shared__ double ssum[8];
    const int r = blockIdx.y, np = gridDim.x, per = (n + np - 1) / np;
    const int i0 = blockIdx.x * per, i1 = min(n, i0 + per);
    const float* row = logits + (size_t)r * n;
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    float mx = -INFINITY;
    for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
        const float x = row[i];
        if (isfinite(x)) mx = fmaxf(mx, x);
    }
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) smx[wid] = mx;
    __syncthreads();
    mx = smx[0];
    for (int w = 1; w < 8; w++) mx = fmaxf(mx, smx[w]);
    double s = 0.0;
    if (isfinite(mx))
        for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
            const float x = row[i];
            if (isfinite(x)) s += (double)expf(x - mx);
        }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) ssum[wid] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        double t = 0.0;
        for (int w = 0; w < 8; w++) t += ssum[w];
        out[((size_t)r * np + blockIdx.x) * 2] = (double)mx;
        out[((size_t)r * np + blockIdx.x) * 2 + 1] = t;
    }
}
// (review L1) per list entry of row r (local ids, before the remap): the exact BF16 value when the INT4-screen head rescored
// that token for the row (cand / ex: the head's candidates), else NaN (no screen: cand null)
__global__ void k_lp_exact(const float* __restrict__ lpc, const int* __restrict__ cand, const float* __restrict__ ex, int R,
                           float* __restrict__ lpx) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x, e = threadIdx.x;
    const int id = __float_as_int(lpc[((size_t)r * kTopK + e) * 2 + 1]);
    float v = __int_as_float(0x7fc00000);
    if (cand)
        for (int j = 0; j < R; j++)
            if (cand[r * R + j] == id) { v = ex[r * R + j]; break; }
    lpx[(size_t)r * kTopK + e] = v;
}
void Worker::lp_reduce(int m, int n) {
    topk_local(logits_, n, m, 0, lpc_d_, st_);
    k_lp_lse<<<dim3(LP_PARTS, m), 256, 0, st_>>>(logits_, n, lps_d_);
    if (lpdbg_d_) CUDA_CHECK(cudaMemcpyAsync(lpdbg_d_, logits_, (size_t)m * n * 4, cudaMemcpyDeviceToDevice, st_));
    KCHK("lp reduce");
}
void Worker::lp_done(int m, int n, const int* map, const H4Ws* ws, int R) {
    k_lp_exact<<<m, kTopK, 0, st_>>>(lpc_d_, ws ? ws->cand : nullptr, ws ? ws->ex : nullptr, R, lpx_d_);
    // (FLASH_LP_CHECK: the debug rows as the host's formula sees them: the exact values at the rescored candidates)
    if (ws && lpdbg_d_) h4_scatter(*ws, m, R, lpdbg_d_, n, st_);
    k_remap_cand<<<(m * kTopK + 255) / 256, 256, 0, st_>>>(lpc_d_, m * kTopK, map);
    KCHK("lp done");
}
void Worker::upload_mask(const unsigned* host, int rows) {
    CUDA_CHECK(cudaSetDevice(dev_));
    rows = std::max(1, std::min(rows, (int)MASK_ROWS));
    CUDA_CHECK(cudaMemcpyAsync(mask_d_, host, (size_t)rows * MASK_WORDS * 4, cudaMemcpyHostToDevice, st_));
}
void Worker::upload_drafts(const int* d, int n) {
    CUDA_CHECK(cudaSetDevice(dev_));
    if (n > 0) CUDA_CHECK(cudaMemcpyAsync(vtok_ + 1, d, (size_t)n * 4, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));  // the host buffers are the caller's (it rewrites them for the next step)
}

void Worker::head(int m, int* dst, bool draft) {  // lm_head (vocab slice) + distributed argmax -> dst (device)
    W8 w = lm_;
    const int* map = lmap_;
    if (draft && dlm_.q) { w = dlm_; map = dmap_; }  // balanced draft head
    else if (draft) w.n = ndraft_;  // draft vocabulary: the leading rows of the permuted head
    else if (nf_d_) k_nonfinite<<<8, 256, 0, st_>>>(x_, m, H, nf_d_, nfr_d_, MAXM);  // guard (FLASH_GUARD=0 off): nf_check
    const bool msk = con_ || mrows_;  // [q4-grammar-batch] (mask rows of constrained segments in a batch: as con_)
    if (!draft && h4r_ > 0 && m <= kH4MaxRows && (!lm_.q || (!msk && !ban_any_))) {  // [q35-head4r] INT4 screen + exact top-R
        const int nv = p_.voc1 - p_.voc0;  // (not nv: no INT8 head = nv 0, [q35-head8drop])
        gemv_w4(lm4_, x_, H, logits_, nv, m, st_);
        // [q35-head8drop] masks / bans on the screen (disallowed rows -inf): the allowed top 64 rescored (all of them when
        // <= 64 remain); plain greedy rows keep h4r_ (unchanged)
        const int R = (msk || ban_any_) ? kH4MaxR : h4r_;
        if (lpb_) lp_reduce(m, nv);  // [q4-logprobs-batch] (the INT4 screen values, as lp_copy; lp_done: the exact ones)
        if (con_) lp_copy(m);  // (logprobs of a constrained row: the INT4 screen values)
        if (con_) k_mask_perm<<<dim3(32, m), 256, 0, st_>>>(logits_, nv, map, mask_d_, MASK_WORDS);
        mask_rows_apply(m, nv, map);
        ban_apply(m, nv, ban_rows_);
        h4_select(logits_, nv, m, R, h4ws_, st_);
        h4_rescore_bf16(h4host_, x_, H, m, R, h4ws_, st_);
        // (review L1) the reported values of the rescored candidates: their exact values (the emitted greedy token's)
        if (lpb_) lp_done(m, nv, map, &h4ws_, R);
        h4_scatter(h4ws_, m, R, logits_, nv, st_);  // (logits_ = the exact values at the candidates: TF / KL tools)
        h4_pick(h4ws_, m, R, R, 0, pairs_, st_);
        k_pairs_map<<<1, 64, 0, st_>>>(pairs_, map, m);
        // [q35-1rk] one rank: the all-gather would copy pairs_ to pairs_all_ unchanged; the final pick reads it directly
        if (p_.ngpu == 1) argmax_final(pairs_, 1, m, dst, st_);
        else {
        allgather_small(pairs_, 2 * m, pairs_all_, comm_, p_.rank, ctr_, st_);
        argmax_final(pairs_all_, p_.ngpu, m, dst, st_);
        }
        KCHK("head4r");
        return;
    }
    gemv_w8(w, x_, H, logits_, w.n, m, st_);
    if (lpb_ && !draft) lp_reduce(m, w.n), lp_done(m, w.n, map, nullptr, 0);  // [q4-logprobs-batch]
    if (con_ && !draft) lp_copy(m);  // (the target head only: a draft head's logits are never read)
    if (con_ && !draft) k_mask_perm<<<dim3(32, m), 256, 0, st_>>>(logits_, w.n, map, mask_d_, MASK_WORDS);
    if (!draft) mask_rows_apply(m, w.n, map);
    if (!draft) ban_apply(m, w.n, ban_rows_);
    if (draft && conf_head_) {  // [qfn-mtp-conf] + p(top-1) per row -> dconf_ (same token as argmax_local / final)
        k_argmax_conf_local<<<m, 1024, 0, st_>>>(logits_, w.n, cpairs_, map, draft && dlm_.q ? dlm_real_ : w.n);
        allgather_small(cpairs_, 4 * m, cpairs_all_, comm_, p_.rank, ctr_, st_);
        k_argmax_conf_final<<<1, 32, 0, st_>>>(cpairs_all_, p_.ngpu, m, dst, dconf_);
        KCHK("draft head conf");
    } else {
    argmax_local(logits_, w.n, m, 0, pairs_, st_, map);
    if (p_.ngpu == 1) argmax_final(pairs_, 1, m, dst, st_);  // [q35-1rk]
    else {
    allgather_small(pairs_, 2 * m, pairs_all_, comm_, p_.rank, ctr_, st_);
    argmax_final(pairs_all_, p_.ngpu, m, dst, st_);
    }
    }
    if (draft) mtpconf_rec(draft && dlm_.q ? dlm_real_ : w.n, m);  // (the dump as the device decision: review qfn_fix136 L6)
}

// [qfn-mtp-conf] debug (FLASH_MTPCONF=<prefix>, eager only: FLASH_GRAPH=0): per draft-head call, every row's local
// max logit and sum of exp(l - max) over this card's draft-vocabulary slice -> <prefix>.<rank> ("H m" + m lines);
// spec_launch writes "S", spec_finish "A <emitted>". Offline: p(top-1) = 1 / sum_r S_r exp(M_r - M).
void Worker::mtpconf_rec(int n, int m) {
    static const char* pre = env_str("FLASH_MTPCONF");
    if (!pre) return;
    if (!mtpconf_f_) {
        char fn[512];
        snprintf(fn, sizeof(fn), "%s.%d", pre, p_.rank);
        mtpconf_f_ = fopen(fn, "w");
        CHECK(mtpconf_f_, "flash: FLASH_MTPCONF %s", fn);
    }
    cudaStreamCaptureStatus cs;
    CUDA_CHECK(cudaStreamIsCapturing(st_, &cs));
    if (cs == cudaStreamCaptureStatusActive) return;  // (captured prefill graphs: not recorded; decode needs FLASH_GRAPH=0)
    CUDA_CHECK(cudaStreamSynchronize(st_));
    std::vector<float> h((size_t)n * m);
    CUDA_CHECK(cudaMemcpy(h.data(), logits_, h.size() * 4, cudaMemcpyDeviceToHost));
    fprintf(mtpconf_f_, "H %d\n", m);
    for (int r = 0; r < m; r++) {
        const float* l = h.data() + (size_t)r * n;
        float mx = -INFINITY;
        for (int i = 0; i < n; i++) mx = std::max(mx, l[i]);
        double se = 0;
        for (int i = 0; i < n; i++) se += std::exp((double)l[i] - mx);
        fprintf(mtpconf_f_, "%.6f %.9g\n", mx, se);
    }
}
void Worker::mtpconf_mark(const char* what, int v) {
    if (!mtpconf_f_) return;
    fprintf(mtpconf_f_, "%s %d\n", what, v);
    if (what[0] == 'A') fflush(mtpconf_f_);  // (whole steps on disk: the replay reads complete blocks)
}

void Worker::body_mtp(int m, bool chain) {
    CUDA_CHECK(cudaMemcpyAsync(toks_, tok_h_, m * 4, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync(mposd_, pos_h_, 4, cudaMemcpyHostToDevice, st_));
    comm_begin_unit(ctr_, st_);
    ll_idx_ = 0;
    mtp_core(m, chain, toks_, motok_, nullptr);
    CUDA_CHECK(cudaMemcpyAsync(out_h_, motok_, m * 4, cudaMemcpyDeviceToHost, st_));
}

// MTP block over m rows at positions mposd_[0].. (tokens on the device): drafts -> out (device); the residual of
// row *last_row (device; nullptr: m - 1) becomes the next chain input (Rmin_)
void Worker::mtp_core(int m, bool chain, const int* toks, int* out, const int* last_row) {
    curpos_ = mposd_;
    const float* hsrc = chain ? Rmin_ : Rsave_;
    k_mtp_prep<<<dim3(m, HC + 1), 256, 0, st_>>>(embed_, toks, hsrc, mtp_pre_e_, mtp_pre_h_, mtp_en_, mtp_hn_);
    PCHK("k_mtp_prep(mtp_core)");
    KCHK("k_mtp_prep");
    gemv_w8_rows(mtp_fce_, mtp_en_, H, mtp_fe_, H, m, st_);
    for (int r0 = 0; r0 < m * HC; r0 += kMaxBatchRows)  // gemv_w8: <= 64 rows per call
        gemv_w8(mtp_fch_, mtp_hn_ + (size_t)r0 * H, H, mtp_fh_ + (size_t)r0 * H, H, std::min(kMaxBatchRows, m * HC - r0), st_);
    PCHK("gemv_w8(mtp fce / fch)");
    k_mtp_comb<<<m, 512, 0, st_>>>(mtp_fe_, mtp_fh_, Rm_);
    PCHK("k_mtp_comb(mtp_core)");
    KCHK("k_mtp_comb");
    if (nfs_d_) {  // [i73-sm120] FLASH_NF_SITES
        nfs_li_ = -1;
        nfs(mtp_en_, (size_t)m * H, 1, 34); nfs(mtp_hn_, (size_t)m * HC * H, 1, 35);
        nfs(mtp_fe_, (size_t)m * H, 0, 31); nfs(mtp_fh_, (size_t)m * HC * H, 0, 32); nfs(Rm_, (size_t)m * RW, 0, 33);
    }
    float* Rt = R_;
    float* Rt2 = R2_;
    R_ = Rm_;
    R2_ = Rm2_;
    hc_read(mtp_.hca, m, true);
    PCHK("hc_read(mtp hca)");
    qsa(mtp_, -1, 0, m);
    PCHK("qsa(mtp)");
    hc_write(m);
    PCHK("hc_write(mtp mix)");
    hc_read(mtp_.hcm, m, true);
    PCHK("hc_read(mtp hcm)");
    moe(mtp_, m);
    PCHK("moe(mtp)");
    hc_write(m);
    PCHK("hc_write(mtp moe)");
    flush_y(m);
    PCHK("flush_y(mtp)");
    float* Rcur = R_;
    // the next chain step's hidden input: this draft's MTP residual row (pre) or the trunk row it read (main: draft 1
    // copies it, the chain steps keep it)
    if (!mtp_chain_main_) k_copy_row<<<RW / 512, 512, 0, st_>>>(Rmin_, Rcur, last_row, m - 1);
    else if (!chain) k_copy_row<<<RW / 512, 512, 0, st_>>>(Rmin_, hsrc, last_row, m - 1);
    PCHK("k_copy_row(mtp_core)");
    KCHK("k_copy_row");
    if (pf_) {  // prefill: draft of the last row only
        R_ = Rcur + (size_t)(m - 1) * RW;
        hc_read(mtp_mixer_, 1, false);
        PCHK("hc_read(mtp_mixer, 1)");
        R_ = Rt;
        R2_ = Rt2;
        head(1, out, true);
        PCHK("head(mtp_core last row)");
        curpos_ = posd_;
        return;
    }
    hc_read(mtp_mixer_, m, false);
    PCHK("hc_read(mtp_mixer, m)");
    R_ = Rt;
    R2_ = Rt2;
    head(m, out, true);
    PCHK("head(mtp_core)");
    curpos_ = posd_;
}

void Worker::prefill_body(int m, bool mtp_fill, int) {
    CUDA_CHECK(cudaMemcpyAsync(posd_, pfh_pos_, 8, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync(mposd_, pfh_pos_, 4, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync(toks_, pfh_tok_, (size_t)m * 4, cudaMemcpyHostToDevice, st_));
    if (layer_here(PLE_LAYER)) CUDA_CHECK(cudaMemcpyAsync(pler_, pfh_ple_, (size_t)m * H * 2, cudaMemcpyHostToDevice, st_));
    if (mtp_fill) CUDA_CHECK(cudaMemcpyAsync(mtok_, pfh_mt_, (size_t)m * 4, cudaMemcpyHostToDevice, st_));
    comm_begin_unit(ctr_, st_);
    trunk(m, toks_);
    if (mtp_fill) {
        comm_begin_unit(ctr_, st_);
        ll_idx_ = 0;
        mtp_core(m, false, mtok_, motok_, nullptr);
    }
    CUDA_CHECK(cudaMemcpyAsync(pfh_out_, otok_, 4, cudaMemcpyDeviceToHost, st_));
    if (mtp_fill) CUDA_CHECK(cudaMemcpyAsync(pfh_out_ + 1, motok_, 4, cudaMemcpyDeviceToHost, st_));
}

// runs fn eagerly the first time a key is seen (lazy library allocations), captured into a graph afterwards
template <class F>
void Worker::run_cached(std::map<long long, cudaGraphExec_t>& cache, long long key, F fn) {
    static const bool graphs = env_int("FLASH_GRAPH", 1);
    auto it = cache.find(key);
    // FLASH_XBYTES: the bytes of this key's work, counted when it is enqueued (eager / capture), added per replay
    const std::pair<const void*, long long> xk{&cache, key};
    unsigned long long xb0[XB_N];
    memcpy(xb0, xb_, sizeof(xb0));
    auto xb_keep = [&](bool undo) {
        std::vector<unsigned long long> d(XB_N);
        for (int k = 0; k < XB_N; k++) d[k] = xb_[k] - xb0[k];
        xb_key_[xk] = d;
        if (undo) memcpy(xb_, xb0, sizeof(xb0));
    };
    // staging skip: this batch's copy list (pfs_plan) is its own, so it runs eagerly. (Tried: a graph with pfs_k_ copy
    // nodes per layer set before each replay, cudaGraphExecMemcpyNodeSetParams1D: ~110 us per node, 1,536 per pass =
    // +170 ms of launch, 4096-row pass 535-545 -> 577-583 ms)
    if (pfs_skip_) { fn(); xb_keep(false); return; }
#if defined(_WIN32) && !defined(QE_Q35)
    // [e-fnhang] Flash-Next on Windows without peer access (host-staged prefill exchanges): prefill batches run eagerly.
    // The pipelined partials exchange runs on xcs_ (D2H -> k_xs_flag -> k_xs_wait -> H2D -> k_xs_local) and the
    // consumer on st_ (k_qpf_qwait) depends on it only through a flag. Eagerly the D2H is submitted first; the first
    // replay of a captured multi-chunk batch (the 2nd prompt of the same length with an unstaged tail pass) hung on
    // both cards at the first partials exchange (WDDM: a copy behind one that waits on a spin never starts).
    // Same kernels in the same order as the eager runs. FLASH_WIN_PF_EAGER=0: graphs as before. Qwen4 keeps its graphs.
    if (static const bool we = env_int("FLASH_WIN_PF_EAGER", 1) != 0;
        we && comm_.xfer == kXferHost && p_.ngpu > 1 && (&cache == &pbgraphs_ || &cache == &pmgraphs_ || &cache == &pgraphs_)) {
        fn();
        xb_keep(false);
        return;
    }
#endif
    if (cph_ && cp_peer_ && g_cp_pace.load(std::memory_order_relaxed)) { fn(); xb_keep(false); return; }  // [cp-pace] (host-paced layers)
    if (part_on_) { fn(); xb_keep(false); return; }  // [q4cp-smres] (C worker in its green partition: no graphs there)
    if (lp_on()) { fn(); xb_keep(false); return; }  // logprobs: the prompt of such a slot runs eagerly (its buffer is per slot)
    // a key whose graph is larger than the whole graph budget (inst_graph, review F2) is not captured again
    if (graphs && !gbig_keys_.empty() && gbig_keys_.count(xk)) { fn(); xb_keep(false); return; }
    // prefill-side caches (prompt-shaped keys): every call is counted and stamps its key; a key is captured only when
    // its previous use lies within the last FLASH_PFGRAPH_WINDOW prefill-side calls, and a key refused for room waits a
    // window before the next capture try. One-off prompt lengths run eagerly and never evict decode graphs.
    const int pfw = pf_window();
    const bool pfc = graphs && !dump_ && !cap_ && pfw > 0 && (&cache == &pgraphs_ || &cache == &pbgraphs_ || &cache == &pmgraphs_);
    unsigned long long pf_now = 0, pf_last = 0;
    if (pfc) {
        auto& seen = pf_seen_[&cache];
        pf_now = ++pf_calls_;
        if (auto sk = seen.find(key); sk != seen.end()) pf_last = sk->second;
        seen[key] = pf_now;
        if (seen.size() > 4096)  // bounded: entries older than the window cannot admit anything
            for (auto sk = seen.begin(); sk != seen.end();) sk = pf_now - sk->second > (unsigned long long)pfw ? seen.erase(sk) : std::next(sk);
    }
    // [q4int2-review M4] the thread-local GEMM / DeltaNet workspaces grow at a key's first (eager) run on a thread; a
    // capture on another thread would grow them inside the capture, where an out-of-memory cannot be degraded: a key
    // is captured only on the thread that ran it eagerly before (else it runs eagerly once more, here)
    const std::thread::id me = std::this_thread::get_id();
    if (!graphs || dump_ || cap_ || it == cache.end()) {
        if (graphs && !dump_ && !cap_) {  // seen once
            cache[key] = nullptr;
            if (eager_tid_.size() > 8192) eager_tid_.clear();  // (bounded: a cleared key runs eagerly once more)
            eager_tid_[xk] = me;
        }
        fn();
        xb_keep(false);
        return;
    }
    if (pfc && !it->second) {
        auto ck = pf_cool_.find(xk);
        const bool cool = ck != pf_cool_.end() && pf_now - ck->second <= (unsigned long long)pfw;
        if (!pf_last || pf_now - pf_last > (unsigned long long)pfw || cool) {
            if (!cool) pf_eager_++;
            else pf_noroom_++;
            eager_tid_[xk] = me;
            fn();
            xb_keep(false);
            return;
        }
    }
    // LRU bound (FLASH_PFGRAPH_CAP, default 4 per cache): every prompt length is its own key, so a server that sees
    // many lengths would otherwise keep instantiating graphs (device memory) until it runs out
    // (pipeline stages key their prefill batch graphs by the hop buffer parity too: twice the shapes, twice the cap)
    static const int cap0 = env_set("FLASH_PFGRAPH_CAP") ? std::max(1, env_int("FLASH_PFGRAPH_CAP", 4)) : 4;
    const int cap = p_.pp() && !env_set("FLASH_PFGRAPH_CAP") ? 2 * cap0 : cap0;
    auto& use = graph_use_[&cache];
    if (!it->second) {
        if (graph_skip()) { fn(); return; }  // after a failed retry (out of memory): no capture for a while
        if (auto et = eager_tid_.find(xk); et == eager_tid_.end() || et->second != me) {  // ([q4int2-review M4])
            eager_tid_[xk] = me;
            fn();
            xb_keep(false);
            return;
        }
        cudaGraph_t g;
        CUDA_CHECK(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
        fn();
        xb_keep(true);  // captured, not run: counted at the launch below
        CUDA_CHECK(cudaStreamEndCapture(st_, &g));
        // the cap's LRU victim goes only for a graph the budget can hold (a too-big one is refused by inst_graph and
        // runs eagerly: before, a live graph was destroyed for it first; graph_headroom_review2 N2)
        int live = 0;
        for (auto& kv : cache) live += kv.second != nullptr;
        if (live >= cap && !graph_too_big(g)) {  // evict the least recently used graph (nothing of this worker is in flight: callers sync)
            CUDA_CHECK(cudaStreamSynchronize(st_));
            long long victim = 0;
            unsigned long long best = ~0ull;
            for (auto& kv : cache)
                if (kv.second && use[kv.first] < best) { best = use[kv.first]; victim = kv.first; }
            graph_forget(cache[victim]);  // (a recycled handle value must not inherit the old tick)
            CUDA_CHECK(cudaGraphExecDestroy(cache[victim]));
            cache[victim] = nullptr;
            graphs_evicted_++;
        }
        // little free memory: every cached graph of the card is dropped and the instantiate retried (flash_seq.cu)
        const char* kind = &cache == &pgraphs_ ? "prefill" : &cache == &pbgraphs_ ? "pf-batch" : &cache == &pmgraphs_ ? "pf-multi" : "cached";
        const bool ok = inst_graph(&it->second, g, kind);
        CUDA_CHECK(cudaGraphDestroy(g));
        if (!ok) {  // still no room: this key runs eagerly (the captured work never ran)
            if (gbig_last_) gbig_keys_.insert(xk);
            if (pfc && pf_noroom_last_) pf_cool_[xk] = pf_now;  // no new capture try for a window
            fn();
            return;
        }
    }
    use[key] = ++graph_tick_;
    if (auto xi = xb_key_.find(xk); xi != xb_key_.end())
        for (int k = 0; k < XB_N; k++) xb_[k] += xi->second[k];
    if (!launch_graph(it->second)) fn();  // out of memory at the launch: graphs dropped, this key eagerly
}


void Worker::prefill(const int* tokens, int pos, int m, const bf16* ple_rows, int* out, const int* mtp_toks, int* draft) {
    tp_stamp();  // [q4cp-smres] (a TP prefill batch counts as TP work)
    qe_wd_crumb(wdid_, dev_, "prefill chunk (pos, rows)", pos, m);
    CUDA_CHECK(cudaSetDevice(dev_));
    CHECK(m >= 1 && m <= PFM, "flash prefill m=%d", m);
    CHECK(pos + m <= max_ctx_, "flash: context %d > %d", pos + m, max_ctx_);
    bt_want_ = lend_take(m);  // [q4pf-pfm-lend] chunk rows past lend_rows_ live in lent memory
    ec_tick(pos + m, 1);
    bt_want_ = false;
    const bool mf = mtp_toks && has_mtp_;
    use(pfb_);
    pf_ = true;
    xs_now_ = false;  // [disk-tier-r5b] (chunk prefill: no exact staging)
    rd_pos_ = pos;
    sel_on_ = pos + m > IDX_BUDGET + IDX_R - 1;
    pfh_pos_[0] = pos;
    pfh_pos_[1] = prev_m_;
    memcpy(pfh_tok_, tokens, (size_t)m * 4);
    CHECK(ple_rows || !layer_here(PLE_LAYER), "flash: n-gram rows missing for the PLE layer");
    if (ple_rows) memcpy(pfh_ple_, ple_rows, (size_t)m * H * 2);
    if (mf) memcpy(pfh_mt_, mtp_toks, (size_t)m * 4);
    const long long key = ((long long)m << 4) | (mf << 2) | (sel_on_ << 1) | (prev_m_ > 0 ? 1 : 0) | ((long long)sampling_ << 3) |
                          ((long long)con_ << 50);
    pp_in_rows(pfb_.R, m);  // pipeline stage: the previous stage's rows straight into the chunk's R (no embedding)
    run_cached(pgraphs_, key, [&] { prefill_body(m, mf, 0); });
    CHECK(!p_.pp() || R_ == pfb_.R, "flash: pipeline stage %d: the prefill rows did not end in the batch R (FLASH_HCW?)", p_.stage);
    pp_out_rows(pfb_.R, m);
    pp_hin_ = nullptr;
    pp_hout_ = nullptr;
    pp_nxo_ = 0;
    pp_skip_out_ = false;
    CUDA_CHECK(cudaStreamSynchronize(st_));
    CUDA_CHECK(cudaGetLastError());
    if (selst_) {  // per batch (reset after printing): union of R consecutive rows' selected blocks, R = 2..32
        unsigned long long h[15];
        CUDA_CHECK(cudaMemcpy(h, selst_, sizeof(h), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemset(selst_, 0, sizeof(h)));
        fprintf(stderr, "[selstat] rank %d pos %d: blocks/row %.1f; union of R rows / one row:", p_.rank, pos, h[2] ? h[0] / 2.0 / h[2] : 0.0);
        for (int gi = 0; gi < 5; gi++) fprintf(stderr, " R%d x%.2f", 2 << gi, h[3 * gi] ? (double)(2 << gi) * h[3 * gi + 1] / h[3 * gi] : 0.0);
        fprintf(stderr, "\n");
    }
    if (dfl_ && !p_.pp()) dfl_prefill_end(pos, m);  // [q35-dflash-build]
    *out = pfh_out_[0];
    if (draft) *draft = pfh_out_[1];
    pf_ = false;
    use(dec_);
    prev_m_ = 0;  // prefill rows are committed already
}

// ---------------------------------------------------------------- batched prefill
unsigned Worker::batch_sel(int pos, int n) {
    unsigned sel = 0;
    const int nch = (n + PFM - 1) / PFM;
    for (int c = 0; c < nch; c++) {
        const int pc = pos + c * PFM, mc = std::min(PFM, n - c * PFM);
        if (pc + mc > IDX_BUDGET + IDX_R - 1) sel |= 1u << c;
        cposh_[2 * c] = pc;
        cposh_[2 * c + 1] = c == 0 ? prev_m_ : 0;
    }
    return sel;
}

// layer by layer over n rows (positions cposd_): per layer the mixer half chunk by chunk (its buffers hold PFM rows;
// the chunk's residual rows are a view into R), then the MoE half over all n rows; R holds the n residual rows
void Worker::set_dpath(int single, int batched, int xh) {
    CUDA_CHECK(cudaSetDevice(dev_));
    drop_graphs(nullptr, 1.0);
    dpath_[0] = single, dpath_[1] = batched;
    comm_.dxfer = single;
    dhx_ = dhs_ && (xh < 0 ? single == kXferHost && batched == kXferHost : xh != 0);  // (one QSA flag set per run)
}
// Precondition: every rank idle (callers drain first: qe_reset / the path switch after e->drain()). cudaFree synchronizes
// the whole device, so a side-stream kernel spinning on a peer's flag would stall it (decode_host_path review L5).
// No Worker frees device memory at qe_destroy (released at process exit), so these slots are not freed on a host pick
// either (review L4: one engine per process)
void Worker::free_dhost() {
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    for (void* q : {(void*)xrecvH_, (void*)xqrecvH_, (void*)xirecvH_, (void*)xflagsH_, (void*)xqflagsH_, (void*)xiflagsH_})
        comm_host_free(q);
    xrecvH_ = xqrecvH_ = xirecvH_ = nullptr;
    xflagsH_ = xqflagsH_ = xiflagsH_ = nullptr;
    for (void* q : {(void*)xrecvdH_, (void*)xqrecvdH_, (void*)xflagdH_, (void*)xqflagdH_, (void*)xiflagdH_, (void*)xpcntH_})
        if (q) CUDA_CHECK(cudaFree(q));
    xrecvdH_ = xqrecvdH_ = nullptr;
    xflagdH_ = xqflagdH_ = xiflagdH_ = xpcntH_ = nullptr;
    dhs_ = dhx_ = false;
    dpath_[0] = dpath_[1] = kXferP2P;
    comm_.dxfer = kXferP2P;
    comm_.dhost = false;
    drop_graphs(nullptr, 1.0);  // (every rank drops its graphs before the scrub goes: a graph holds the scrub barrier)
    comm_unbind_ll_scrub(ctr_);
}

void Worker::set_agpeer(int g, const Worker* w) {
    agdst_[0][g] = (char*)w->pfb_.x;
    agdst_[1][g] = (char*)w->pfb_.xh;
    agdst_[2][g] = (char*)w->pfb_.R;
    agpf_[g] = w->agflags_;
    hag_p_[g] = w->hag_h_;  // staged transfers (host staging: null otherwise)
    hagf_p_[g] = w->hagf_;
    hx_p_[g] = w->hx_;
    hxf_p_[g] = w->hxf_;
    xprH_[g] = w->xrecvH_, xpfH_[g] = w->xflagsH_;  // decode exchanges through host memory (null otherwise)
    xqprH_[g] = w->xqrecvH_, xqpfH_[g] = w->xqflagsH_;
    xiprH_[g] = w->xirecvH_, xipfH_[g] = w->xiflagsH_;
}

// Staged prefill transfers (comm_select_path picked the copy engine or host staging): the device outboxes of the QSA
// exchanges (q and partials separately: a receiver may still be copying the q rows when the partials are written), the
// dummy flags and the host-mapped flag words the peers write (both paths); for host staging the pinned staging rows
// (this card's NUMA node: its own D2H copies stay local)
void Worker::alloc_staging() {
    if (comm_.xfer == kXferP2P || p_.ngpu < 2) return;
    if (p_.rank == 0) {
        const char* ml = env_str("CUDA_MODULE_LOADING");
        fprintf(stderr, "[flash] staged transfers: CUDA module loading %s%s\n", ml ? ml : "(driver default)",
                ml && strcmp(ml, "EAGER") ? " (not EAGER: the first-launch deadlock guard is off)" : "");
    }
    xout_ = (float*)dalloc((size_t)p_.ngpu * XROWS * xper(p_) * 4);
    xoutc_ = (float*)dalloc((size_t)2 * p_.ngpu * XROWS * xper(p_) * 4);  // [parity]: pipelined partials (CE side copies)
    xdummy_ = (unsigned*)dalloc(kMaxTp * sizeof(unsigned));
    if (comm_.xfer == kXferCE) {  // the sequence-number words the copy engine copies into the peers' flags
        xouti_ = (float*)dalloc((size_t)p_.ngpu * XROWS * xper(p_) * 4);
        agw_ = (unsigned*)dalloc(kMaxTp * sizeof(unsigned));
    }
    // the pipelined partials (CE, and host staging unless FLASH_QSA_PIPE_HOST=0): the side stream of their copies and
    // their precomputed flag values
    if (comm_.xfer == kXferCE || env_int("FLASH_QSA_PIPE_HOST", 1)) {
        xsw_ = (unsigned*)dalloc(8 * 4);  // [e 0..2], [4 + parity]: precomputed flags of the pipelined partials
        mkstream(&xcs_, cudaStreamNonBlocking, 0);
        CUDA_CHECK(cudaEventCreateWithFlags(&xcf_, cudaEventDisableTiming));
        for (auto& e : xce_) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    }
    auto mapped = [&](size_t b) {
        unsigned* h = nullptr;
        CUDA_CHECK(cudaHostAlloc((void**)&h, b, cudaHostAllocMapped | cudaHostAllocPortable));
        memset(h, 0, b);
        unsigned* d = nullptr;
        CUDA_CHECK(cudaHostGetDevicePointer((void**)&d, h, 0));
        return d;  // == h (UVA)
    };
    hagf_ = mapped(2 * 2 * kMaxTp * 4);
    hxf_ = mapped(3 * kMaxTp * 4);  // (3 kinds: the indexer exchange's words follow the others)
    if (comm_.xfer != kXferHost) return;
#ifdef _WIN32
    // [win] FLASH_XZC bits 2 / 4: the row all-gather's / QSA exchanges' staging rows identity-mapped (cudaHostAlloc
    // mapped + portable: the host pointer is the device pointer on every card), moved by SM loads / stores
    xzc_ag_ = !comm_.p2p && (xzc_bits() & 2);
    xzc_qx_ = !comm_.p2p ? (xzc_bits() >> 2) & 7 : 0;
    auto mapped_rows = [&](size_t b) {
        void* q = nullptr;
        CUDA_CHECK(cudaHostAlloc(&q, b, cudaHostAllocMapped | cudaHostAllocPortable));
        memset(q, 0, b);
        // (ws3_review #5) the peers dereference these rows too: identity-mapped on every card of the group
        for (int g = 0; g < p_.ngpu; g++) {
            CUDA_CHECK(cudaSetDevice(comm_.dev[g]));
            void* d = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&d, q, 0));
            CHECK(d == q, "flash: FLASH_XZC: host-mapped staging rows are not identity-mapped on device %d (%p -> %p); set "
                          "FLASH_XZC=0", comm_.dev[g], q, d);
        }
        CUDA_CHECK(cudaSetDevice(dev_));
        return (char*)q;
    };
    if (p_.rank == 0 && (xzc_ag_ || xzc_qx_ || (!comm_.p2p && comm_.hzc)))
        fprintf(stderr, "[flash] prefill exchanges without the copy engine (FLASH_XZC=%d): HC all-reduce %s, row all-gather %s, "
                        "QSA exchanges (q, partials, indexer keys) %s%s%s (SM loads / stores of host-mapped rows, %d blocks)\n", xzc_bits(),
                comm_.hzc ? "SM" : "copies", xzc_ag_ ? "SM" : "copies",
                xzc_qx_ & 1 ? "SM" : "copies", xzc_qx_ & 2 ? " / SM" : " / copies", xzc_qx_ & 4 ? " / SM" : " / copies", xzc_blocks());
#endif
    auto pinned = [&](size_t b) {
        constexpr size_t PG = (size_t)2 << 20;
        const size_t cap = (b + PG - 1) / PG * PG;
        void* q = nullptr;
        CHECK(posix_memalign(&q, PG, cap) == 0 && q, "staging: out of host memory");
        numa_place(q, cap, {gpu_numa_node(dev_)});
        memset(q, 0, cap);
        CUDA_CHECK(cudaHostRegister(q, cap, cudaHostRegisterPortable));
        return (char*)q;
    };
    const size_t agb = (size_t)2 * AG_CAP * (H * 2 + H * 2 + RW * 4);  // [2 channels]
    const size_t hxb = (size_t)3 * XSLOT * p_.ngpu * XROWS * xper(p_) * 4;
#ifdef _WIN32
    hag_h_ = xzc_ag_ ? mapped_rows(agb) : pinned(agb);
    hx_ = (float*)(xzc_qx_ ? mapped_rows(hxb) : pinned(hxb));
#else
    hag_h_ = pinned(agb);
    hx_ = (float*)pinned(hxb);
#endif
    hstage_b_ = agb + hxb;
}

// The send kernel's view of a staged exchange: receive buffer g -> outbox region g (the kernel adds the slot offset of
// (parity, rank), subtracted here), flags -> dummy words
Xchg Worker::xchg_outbox(int e, const Xchg& x, int par, size_t per) const {
    Xchg o = x;
    const ptrdiff_t slot = (ptrdiff_t)((size_t)par * p_.ngpu + p_.rank) * XROWS * per;
    float* const ob = e == 0 ? xout_ : e == 1 ? xoutc_ + (size_t)par * p_.ngpu * XROWS * xper(p_) : xouti_;
    for (int g = 0; g < p_.ngpu; g++) {
        o.recv[g] = (float*)((uintptr_t)(ob + (size_t)g * XROWS * xper(p_)) - (uintptr_t)(slot * 4));
        o.flags[g] = xdummy_;
    }
    return o;
}

// after the send kernel of a staged exchange e (0: q, 1: partials): every card PULLS its rows (rowb bytes each) from
// the peers' copies into its own receive slot (parity par), after their flags, then raises its own flag words for the
// consumer. CE: straight from the peers' device outboxes (peer copies issued by the receiver). Host: the sender first
// copies its outbox into its pinned rows (D2H), the receiver copies them in (H2D).
// The receiver copies: a push (the sender's copy into the peer's slot, then its flag by an SM store) has no ordering
// between the copy engine's writes landing in the peer's memory and the flag store; the receiver's own copy is
// complete on its stream before the consumer kernel starts.
void Worker::xchg_send(int e, Xchg& x, int par, int mr, size_t rowb, size_t per, cudaStream_t sx, const unsigned* flagw) {
    const int R = p_.rank, ng = p_.ngpu;
    cudaStream_t const st = sx ? sx : st_;
    const size_t bytes = (size_t)mr * rowb;
    float* const ob = e == 0 ? xout_ : e == 1 ? xoutc_ + (size_t)par * ng * XROWS * xper(p_) : xouti_;
    if (comm_.xfer == kXferCE) {
        // copy engine: push the outbox regions into the peers' receive slots, then the exchange's sequence number into
        // their flag words by copies of the same stream (the flag lands after the rows: an SM flag store after a pushed
        // copy had no ordering with it)
        for (int g = 0; g < ng; g++)
            if (g != R)
                CUDA_CHECK(cudaMemcpyAsync(x.recv[g] + ((size_t)par * ng + R) * XROWS * per, ob + (size_t)g * XROWS * xper(p_), bytes,
                                           cudaMemcpyDeviceToDevice, st));
        comm_link_emul(comm_, R, bytes * (ng - 1), st, 2 + e);
        if (!flagw) k_seq_word<<<1, 1, 0, st>>>(xsw_ + e, x.seq);
        const unsigned* const fw = flagw ? flagw : xsw_ + e;
        for (int g = 0; g < ng; g++)
            if (g != R) CUDA_CHECK(cudaMemcpyAsync(x.flags[g] + R, fw, 4, cudaMemcpyDeviceToDevice, st));
        KCHK("xchg ce");
        return;
    }
    // host staging: D2H of the outbox into this card's pinned rows, flags (host words), wait for the peers', H2D of the
    // peers' rows for this card (the receiver pulls), then the local flag words the consumer waits for
    // (per kind and slot: before, q had one region and the partials and the indexer keys shared one, so a sender could
    // rewrite rows a slow peer was still copying: the indexer keys of chunk c by the partials of chunk c, 3 cards
    // without P2P, the 32K token flips of v6 / v7)
    const size_t hreg = ((size_t)e * XSLOT + par) * ng * XROWS * xper(p_);
    float* const hb = hx_ + hreg;
#ifdef _WIN32
    // [win] FLASH_XZC bit 4: the rows by SM stores / loads of the host-mapped staging rows (the copies otherwise wait in
    // the card's one WDDM copy queue, and a copy behind this stream's spin below held every later copy of the card)
    const bool zc = (xzc_qx_ >> e) & 1;
    if (zc) {
        ZcBatch zb(st);
        for (int g = 0; g < ng; g++)
            if (g != R) zb.add(hb + (size_t)g * XROWS * xper(p_), ob + (size_t)g * XROWS * xper(p_), bytes);
        zb.go();
    } else
#endif
    for (int g = 0; g < ng; g++)
        if (g != R)
            CUDA_CHECK(cudaMemcpyAsync(hb + (size_t)g * XROWS * xper(p_), ob + (size_t)g * XROWS * xper(p_), bytes, cudaMemcpyDeviceToHost, st));
    FlagP fp;
    for (int g = 0; g < kMaxTp; g++) fp.f[g] = hxf_p_[g] ? hxf_p_[g] + e * kMaxTp : nullptr;
    // (flagw: the pipelined partials on the side stream; the counter may move meanwhile (the pending chunk's combine),
    // so the value was computed on the compute stream before the copies were forked)
    const unsigned* const sv = flagw ? flagw : x.seq;
    const int sa = flagw ? 0 : 1;
    k_xs_flag<<<1, 32, 0, st>>>(fp, sv, R, ng, sa);
    k_xs_wait<<<1, 32, 0, st>>>(hxf_ + e * kMaxTp, sv, R, ng, sa);
    if (!comm_.p2p) {  // never host -> host: such copy nodes in the prefill graphs ended in launch failures (v5, 3 cards
                       // without P2P, 32K / 90K): the staged slots must be device memory
        cudaPointerAttributes pa{};
        const bool dev = cudaPointerGetAttributes(&pa, x.recv[R]) == cudaSuccess && pa.type == cudaMemoryTypeDevice;
        (void)cudaGetLastError();
        CHECK(dev, "flash: staged exchange %d without peer access into host memory (receive slot %p): device slots required", e, (void*)x.recv[R]);
    }
#ifdef _WIN32  // (ZcBatch exists only there)
    if (zc) {
        ZcBatch zb(st);
        for (int g = 0; g < ng; g++)
            if (g != R) zb.add(x.recv[R] + ((size_t)par * ng + g) * XROWS * per, hx_p_[g] + hreg + (size_t)R * XROWS * xper(p_), bytes);
        zb.go();
    } else
#endif
    for (int g = 0; g < ng; g++)
        if (g != R) {
            const float* src = hx_p_[g] + hreg + (size_t)R * XROWS * xper(p_);
            // (cudaMemcpyDefault: without peer access the receive slots are host-mapped memory the peers' direct sends
            // reach, so this copy may land in host memory)
            CUDA_CHECK(cudaMemcpyAsync(x.recv[R] + ((size_t)par * ng + g) * XROWS * per, src, bytes, comm_.p2p ? cudaMemcpyHostToDevice : cudaMemcpyDefault, st));
        }
    k_xs_local<<<1, 32, 0, st>>>(x.flags[R], sv, R, ng, sa);
    KCHK("xchg host");
}

// HC read (down, mid, up) of m rows at explicit pointers on stream s (the prefill v2 kernels, own scratch)
void Worker::hc_rows(const HcW& w, float* R, float* inj, bf16* x, __half* xh, int m, cudaStream_t s) {
    if (m <= 0) return;
    const int set = s == st_ ? 1 : 0;  // scratch set of the stream (the comm stream's and st_'s run concurrently)
    float* const sp_hu = sp_hu_ + (size_t)set * AG_CAP * HC * HCD_ROWS;
    float* const sp_hss = sp_hss_ + (size_t)set * AG_CAP * HC;
    __half* const sp_hh = sp_hh_ + (size_t)set * AG_CAP * LOWRANK;
    float* const sp_rinv = sp_rinv_ + (size_t)set * AG_CAP * HC;
    unsigned long long* const sp_det = sp_det_ ? sp_det_ + (size_t)set * AG_CAP * (HC * HCD_ROWS + HC) : nullptr;
    if (sp_det) {
        unsigned long long* fu = sp_det;
        unsigned long long* fs = sp_det + (size_t)m * HC * HCD_ROWS;
        hcd_pf2(w, R, sp_hu, m, sp_hss, fu, fs, s);
        k_fx_to_f<<<256, 256, 0, s>>>(fu, sp_hu, (size_t)m * HC * HCD_ROWS);
        k_fx_to_f<<<64, 256, 0, s>>>(fs, sp_hss, (size_t)m * HC);
    } else {
        CUDA_CHECK(cudaMemsetAsync(sp_hu, 0, (size_t)m * HC * HCD_ROWS * 4, s));
        CUDA_CHECK(cudaMemsetAsync(sp_hss, 0, (size_t)m * HC * 4, s));
        hcd_pf2(w, R, sp_hu, m, sp_hss, nullptr, nullptr, s);
    }
    k_hc_mid_pf<<<m, 352, 0, s>>>(sp_hu, sp_hss, sp_hh, sp_rinv, inj);
    hcu_rows(w, sp_hh, sp_rinv, R, x, xh, m, s);
    KCHK("hc_rows");
}

// own rows [r0, r1) of x (bit 0), xh (bit 1), R (bit 2) to every card, then wait for the peers' rows (channel ch)
void Worker::row_ag(unsigned amask, int r0, int r1, cudaStream_t s, int ch, const int* rr, int rowb0) {
    RowAg a;
    for (int k = 0; k < 3; k++)
        for (int g = 0; g < kMaxTp; g++) a.dst[k][g] = agdst_[k][g];
    a.rowb[0] = rowb0 ? rowb0 : H * 2;  // (rowb0: the x arrays as compact rows of that size, agq_on_)
    a.rowb[1] = H * 2;
    a.rowb[2] = RW * 4;
    for (int g = 0; g < kMaxTp; g++) a.flags[g] = agpf_[g] ? agpf_[g] + ch * kMaxTp : nullptr;
    for (int g = 0; g < kMaxTp; g++) a.acks[g] = agpf_[g] ? agpf_[g] + 2 * kMaxTp + ch * kMaxTp : nullptr;
    a.seq = agseq_ + ch;
    a.scnt = agscnt_ + ch * 2 * kMaxTp;
    a.pm = 0;
    for (int g = 0; g < 2 * kMaxTp; g++) a.rr[g] = rr && g < 2 * p_.ngpu ? rr[g] : 0;
    static const bool ce_env = env_int("FLASH_AG_CE", 0);  // 1: rows by the copy engine (26K 6.05 -> 6.13 s: slower)
    const bool ce = ce_env || comm_.xfer == kXferCE;
    if (comm_.xfer == kXferHost && hag_h_ && hagf_ && rr) {
        // host staging: each card PULLS the peers' rows into its own arrays after their flags, then acknowledges, so the
        // sender keeps its pinned rows until every peer has copied them: own rows -> this card's pinned rows (D2H), flag,
        // wait, the peers' rows -> the local arrays (H2D), ack
        size_t koff[3], o = (size_t)ch * AG_CAP * (H * 2 + H * 2 + RW * 4);  // per channel (the streams run concurrently)
        for (int k = 0; k < 3; k++) koff[k] = o, o += (size_t)AG_CAP * a.rowb[k];
        RowAg ah = a;
        AckP ack;
        for (int g = 0; g < kMaxTp; g++) {
            ah.flags[g] = hagf_p_[g] ? hagf_p_[g] + ch * 2 * kMaxTp : nullptr;
            ack.w[g] = hagf_p_[g] ? hagf_p_[g] + ch * 2 * kMaxTp + kMaxTp : nullptr;
        }
        k_rag_ackwait<<<1, 32, 0, s>>>(hagf_ + ch * 2 * kMaxTp + kMaxTp, a.seq, p_.rank, p_.ngpu);
#ifdef _WIN32
        // [win] FLASH_XZC bit 2: own rows into the host-mapped staging rows and the peers' rows out of theirs by SM
        // stores / loads (k_zc_copy), no copy-engine copies; same bytes, same flags and acks
        if (xzc_ag_) {
            ZcBatch put(s);
            for (int k = 0; k < 3; k++)
                if (((amask >> k) & 1) && r1 > r0) {
                    CHECK(r1 - r0 <= AG_CAP, "row_ag: %d rows", r1 - r0);
                    put.add(hag_h_ + koff[k], a.dst[k][p_.rank] + (size_t)r0 * a.rowb[k], (size_t)(r1 - r0) * a.rowb[k]);
                }
            put.go();
            k_row_ag_flag<<<1, 32, 0, s>>>(ah, p_.rank, p_.ngpu);
            k_row_ag_wait<<<1, 32, 0, s>>>(ah, p_.rank, p_.ngpu);
            ZcBatch get(s);
            for (int g = 0; g < p_.ngpu; g++) {
                const int g0 = rr[2 * g], g1 = rr[2 * g + 1];
                if (g == p_.rank || g1 <= g0) continue;
                for (int k = 0; k < 3; k++)
                    if ((amask >> k) & 1)
                        get.add(a.dst[k][p_.rank] + (size_t)g0 * a.rowb[k], hag_p_[g] + koff[k], (size_t)(g1 - g0) * a.rowb[k]);
            }
            get.go();
            k_rag_ack<<<1, 32, 0, s>>>(ack, a.seq, p_.rank, p_.ngpu);
            KCHK("row_ag host zc");
            return;
        }
#endif
        for (int k = 0; k < 3; k++)
            if (((amask >> k) & 1) && r1 > r0) {
                CHECK(r1 - r0 <= AG_CAP, "row_ag: %d rows", r1 - r0);
                CUDA_CHECK(cudaMemcpyAsync(hag_h_ + koff[k], a.dst[k][p_.rank] + (size_t)r0 * a.rowb[k], (size_t)(r1 - r0) * a.rowb[k],
                                           cudaMemcpyDeviceToHost, s));
            }
        k_row_ag_flag<<<1, 32, 0, s>>>(ah, p_.rank, p_.ngpu);
        k_row_ag_wait<<<1, 32, 0, s>>>(ah, p_.rank, p_.ngpu);
        for (int g = 0; g < p_.ngpu; g++) {
            const int g0 = rr[2 * g], g1 = rr[2 * g + 1];
            if (g == p_.rank || g1 <= g0) continue;
            for (int k = 0; k < 3; k++)
                if ((amask >> k) & 1)
                    CUDA_CHECK(cudaMemcpyAsync(a.dst[k][p_.rank] + (size_t)g0 * a.rowb[k], hag_p_[g] + koff[k],
                                               (size_t)(g1 - g0) * a.rowb[k], cudaMemcpyHostToDevice, s));
        }
        k_rag_ack<<<1, 32, 0, s>>>(ack, a.seq, p_.rank, p_.ngpu);
        KCHK("row_ag host");
        return;
    }
    if (ce) {
        // copy engine: own rows pushed into every peer's arrays, then the sequence number into their flag words by copies
        // of the same stream (ordered after the rows)
        for (int k = 0; k < 3; k++) {
            if (!((amask >> k) & 1) || r1 <= r0) continue;
            for (int g = 0; g < p_.ngpu; g++)
                if (g != p_.rank)
                    CUDA_CHECK(cudaMemcpyAsync(a.dst[k][g] + (size_t)r0 * a.rowb[k], a.dst[k][p_.rank] + (size_t)r0 * a.rowb[k],
                                               (size_t)(r1 - r0) * a.rowb[k], cudaMemcpyDeviceToDevice, s));
        }
        size_t eb = 0;
        for (int k = 0; k < 3; k++)
            if (((amask >> k) & 1) && r1 > r0) eb += (size_t)(r1 - r0) * a.rowb[k] * (p_.ngpu - 1);
        comm_link_emul(comm_, p_.rank, eb, s, 1);
        if (agw_) {
            k_seq_word<<<1, 1, 0, s>>>(agw_ + ch, a.seq);
            for (int g = 0; g < p_.ngpu; g++)
                if (g != p_.rank) CUDA_CHECK(cudaMemcpyAsync(a.flags[g] + p_.rank, agw_ + ch, 4, cudaMemcpyDeviceToDevice, s));
        } else {
            k_row_ag_flag<<<1, 32, 0, s>>>(a, p_.rank, p_.ngpu);  // (FLASH_AG_CE=1 without staging: the old SM flag)
        }
    } else if (rr && comm_.pullm) {  // P2P loads instead of stores on the pulled pairs (prefill-r4)
        a.pm = comm_.pullm;
        k_row_ag_mix<<<dim3(p_.ngpu - 1, 16), 256, 0, s>>>(a, r0, r1, p_.rank, p_.ngpu, amask);
        k_row_ag_pull<<<dim3(p_.ngpu - 1, 16), 256, 0, s>>>(a, p_.rank, p_.ngpu, amask);
        k_row_ag_fin<<<1, 32, 0, s>>>(a, p_.rank, p_.ngpu);
        KCHK("row_ag pull");
        return;
    } else {
        k_row_ag<<<dim3(p_.ngpu - 1, 16), 256, 0, s>>>(a, r0, r1, p_.rank, p_.ngpu, amask);
    }
    k_row_ag_wait<<<1, 32, 0, s>>>(a, p_.rank, p_.ngpu);
    KCHK("row_ag");
}

// FLASH_PF_SP_MIN: a prompt batch alone takes the sequence-parallel trunk (the one every multi-prompt batch takes) from
// this many rows. Default kPfSpMin (80) with P2P exchanges (3 cards: 96 tokens 39.8 vs 40.9 ms, 200 56.9 vs 64.3; 2 cards
// 200 177.2 vs 182.7), PFM + 1 (the old choice) without (QE_P2P=0: 96 tokens 45.8 vs 40.2 ms) ([qfn-boot-det])
// FLASH_PF_TAIL_MERGE ([qfn-pf-tailchunk], 0 = off), one reading for hcsp_ok, pf_units and pf_units_multi (qfn_tail review L5)
static bool pf_tail_merge() {
    static const bool m = env_int("FLASH_PF_TAIL_MERGE", 1);
    return m;
}
int Worker::pf_sp_min() const {
    static const int e = env_set("FLASH_PF_SP_MIN") ? env_int("FLASH_PF_SP_MIN", kPfSpMin) : -1;
    return e >= 0 ? e : comm_.p2p ? kPfSpMin : PFM + 1;
}
bool Worker::hcsp_ok(int n) const {
    static const bool ov = (env_int("FLASH_AROV", 1)) && !g_kchk;
    static const bool fused = env_int("FLASH_ARHC", 1);
    static const bool dbg_sp = env_int("FLASH_DBGHASH", 0) == 2;  // hashes on the sp path too
    if (!ov || !fused || p_.ngpu < 2 || (dbgh_ && !dbg_sp) || !agpf_[0] || n < pf_sp_min()) return false;
    for (int g = 0; g < p_.ngpu; g++) if (!agpf_[g] || !agdst_[0][g]) return false;
    const bool merge = pf_tail_merge();  // (the collectives run per unit: units are checked below)
    if (!merge)
        for (int off = 0; off < n; off += PFM)
            if (!allreduce_hc_ok(comm_, std::min(PFM, n - off), H)) return false;
    int ub[64], cb[64];
    const int nu = pf_units(n, ub, cb);
    for (int u = 0; u < nu; u++)
        if (!allreduce_hc_ok(comm_, ub[u + 1] - ub[u], H) || ub[u + 1] - ub[u] > AG_CAP * p_.ngpu) return false;
    for (const Layer& L : L_) if (!L.hca.uq || !L.hcm.uq) return false;
    if (mtpb_ && (!mtp_.hca.uq || !mtp_.hcm.uq)) return false;
    return true;
}

// Prefill collective units (prefill-r2): a unit is FLASH_ARU rows of whole mixer chunks (default 2 chunks = 1024 rows;
// 1 chunk when the batch has only 2). One all-reduce (+ HC on own rows + row all-gather) per unit instead of per
// chunk, and the MoE half runs unit by unit, so every collective has a compute item after it that does not need it:
//   mixer u0 | AR(u0) under mixer u1 | AR(u1) under MoE u0 | AR(MoE u0) under MoE u1 | AR(MoE u1) under the next
//   layer's mixer u0 (the 27B's two micro-batches, with the MoE weights read once per unit).
// ub: nu + 1 row bounds, cb: nu + 1 chunk bounds; returns nu
int Worker::pf_units(int n, int* ub, int* cb) const {
    static const int aru = env_int("FLASH_ARU", ARU_MAX);
    const int nch = (n + PFM - 1) / PFM;
    int cpu = std::max(1, std::min(ARU_MAX, aru) / PFM);
    if (nch <= 2) cpu = 1;
    int nu = 0;
    for (int c = 0; c < nch; c += cpu, nu++) {
        cb[nu] = c;
        ub[nu] = c * PFM;
    }
    cb[nu] = nch;
    ub[nu] = n;
    // [qfn-pf-tailchunk] a last unit too small for the fused all-reduce + HC (allreduce_hc_ok: > kMaxGemvW4Tokens and
    // >= 3 rows per card) takes the last chunk of the unit before it (units stay <= ARU_MAX rows), or joins it when
    // that unit has one chunk: one tiny tail chunk (4097 rows: 1) sent the whole batch to the non sequence-parallel
    // trunk (4096 rows 440 ms, 4097 707 ms). A join can pass a user-set FLASH_ARU (e.g. 512: one 544-row unit), never
    // ARU_MAX: a unit has at most 2 chunks. FLASH_PF_TAIL_MERGE=0: off
    const bool merge = pf_tail_merge();
    if (merge && nu >= 2 && (n - ub[nu - 1] <= kMaxGemvW4Tokens || n - ub[nu - 1] < 3 * p_.ngpu)) {
        if (cb[nu - 1] - cb[nu - 2] >= 2) {
            cb[nu - 1]--;
            ub[nu - 1] = cb[nu - 1] * PFM;
        } else {
            nu--;
            cb[nu] = nch;
            ub[nu] = n;
        }
    }
    return nu;
}

// eager batch with staged transfers (FLASH_COMM=ce / host; the first use of a graph key runs eagerly): keep the work
// enqueued ahead of the device to one mixer chunk / MoE part. Every exchange issues peer copies from the host; with the
// device queue full a cudaMemcpyAsync blocks the issuing thread while the device spins on a peer's flags whose host is
// blocked the same way (a cross-card deadlock: gdb showed a worker thread inside cudaMemcpyAsync in row_ag; qfn_prefill_r4).
// The sync waits only for work whose peer half every card has already issued (all cards enqueue the same sequence).
// Captured graphs (every later batch of the key) are unaffected.
void Worker::eager_stage_sync() {
    static const bool on = env_int("FLASH_CE_EAGER_SYNC", 0);  // opt-in until validated
    if (!on || !xstage_) return;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(st_, &cs));
    if (cs == cudaStreamCaptureStatusNone) { CUDA_CHECK(cudaStreamSynchronize(st_)); CUDA_CHECK(cudaStreamSynchronize(cst_)); }
}

// several prompts in one batch: the step counter of every segment's slot (as k_step_bump of the bound one)
__global__ void k_pf_bump(unsigned* __restrict__ stepcs, const int* __restrict__ segs, int nseg) { QE_IDLE_PROBE_SITE;
    if ((int)threadIdx.x < nseg) stepcs[segs[threadIdx.x]] += 1u;
}

void Worker::trunk_batch_sp(int n, unsigned selmask) {
    static const bool trc0 = env_int("FLASH_PF_TRACE", 0);
    auto tp0 = [&](const char* w) {
        if (!trc0) return;
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) { fprintf(stderr, "[pftrace] rank %d n %d: fault by %s: %s\n", p_.rank, n, w, cudaGetErrorString(e)); exit(1); }
    };
    tp0("work before trunk_batch_sp");
    // all-reduce blocks of a unit (every collective is overlapped now)
    static const int ovb = env_int("FLASH_PFU_B", 16);
    ll_idx_ = 0;
    pfs_use_ = false;
    // the step counter (parity of the pending-row buffers): the bound slot's, or every segment's in its storage
    if (pfm_) k_pf_bump<<<1, 32, 0, st_>>>(stepcs_, segslot_d_, pfm_nseg_);
    else k_step_bump<<<1, 1, 0, st_>>>(stepc_);
    PCHK("k_pf_bump / k_step_bump");
    tp0("step bump");
    if (trc0) {
        int mn = 1 << 30, mx = -1;
        for (int i = 0; i < n; i++) { mn = std::min(mn, pfh_tok_[i]); mx = std::max(mx, pfh_tok_[i]); }
        std::vector<int> td(n);
        CUDA_CHECK(cudaMemcpy(td.data(), toks_, (size_t)n * 4, cudaMemcpyDeviceToHost));
        int dmn = 1 << 30, dmx = -1;
        for (int i = 0; i < n; i++) { dmn = std::min(dmn, td[i]); dmx = std::max(dmx, td[i]); }
        fprintf(stderr, "[pftrace] rank %d n %d: host tokens %d..%d, device toks_ %d..%d, R_ %p embed %p\n", p_.rank, n, mn, mx, dmn, dmx,
                (void*)R_, (void*)embed_);
    }
    int* const rbc0 = rbcur_;
    float* const Rb = R_;
    bf16* const plerb = pler_;
    int* const posd0 = posd_;
    float* const partb = part_;
    float* const injb = inj_;
    bf16* const xb = x_;
    __half* const xhb = xh_;
    k_embed<<<n, 256, 0, st_>>>(embed_, toks_, Rb);
    PCHK("k_embed<<<n,256>>>");
    KCHK("k_embed");
    tp0("k_embed");
    int ub[64], cb[64];
    const int nu = pfm_ ? pf_units_multi(pf_co_, ub, cb) : pf_units(n, ub, cb);
    CHECK(nu <= (int)evd_.size(), "prefill units %d", nu);
    // MoE parts: whole units of FLASH_MOE_U rows at most (default: one unit; a larger part reads the expert weights
    // once for more rows, its collectives still go unit by unit), at least 2 parts when there are 2 units
    // (big batches, n > pfbn_base_: 2048-row parts, prefill-r3)
    static const int moeu_e = env_int("FLASH_MOE_U", -1);
    const int moeu = moeu_e >= 0 ? moeu_e : (n > pfbn_base_ ? 2048 : 0);
    int mb[65], nmp = 0;
    for (int u = 0; u < nu;) {
        mb[nmp++] = u;
        int v = u + 1;
        while (v < nu && moeu > 0 && ub[v + 1] - ub[u] <= moeu && (nmp > 1 || v + 1 < nu)) v++;
        u = v;
    }
    mb[nmp] = nu;
    // a layer whose MoE reads many host-backed groups zero-copy (not staged: a batch below FLASH_PF_STAGE_MIN, or past
    // the ring's capacity, e.g. 2 cards with ~15 GB host-backed) runs its MoE over the whole batch: every part would
    // read them over PCIe again (2 cards 26K: 9.8 -> 10.5 s with 2 parts)
    static const double zc_mb = env_double("FLASH_MOE_ZC_MB", 8.0);
    const int mb1[2] = {0, nu};
    auto parts_of = [&](const Layer& L, const int*& pb) {
        const int zc = pfs_use_ && &L != &mtp_ ? std::max(0, L.ncold - pfs_capn()) : L.ncold;  // (MTP: never staged)
        // only when the whole batch's slots fit the ordered slot path ([qfn-boot-det]: 3 cards 1,900 rows, whole batch
        // over slot windows 0.252 s / float atomics 0.244 s vs per-unit parts 0.237 s, same tokens)
        const bool fits = (size_t)ub[nu] * (TOPK + 1) <= (size_t)moe_slot_rows_ + (bt_taken_ ? moe_slot_rows2_ : 0);
        if (nmp > 1 && fits && (double)zc * GRP_BYTES > zc_mb * 1048576.0) { pb = mb1; return 1; }
        pb = mb;
        return nmp;
    };
    auto rows_of = [&](int u, int g) { return ub[u] + (int)((long)(ub[u + 1] - ub[u]) * g / p_.ngpu); };
    CUDA_CHECK(cudaEventRecord(evm_, st_));
    CUDA_CHECK(cudaStreamWaitEvent(cst_, evm_, 0));  // fork
    pfs_use_ = pfs_now_ && pf_;
    if (pfs_use_) {
        CUDA_CHECK(cudaEventRecord(pfs_used_[0], st_));
        CUDA_CHECK(cudaStreamWaitEvent(dst_, pfs_used_[0], 0));
        pfs_copy(0);
        pfs_copy(1);
    }
    // the collective of unit u on cst_ after event `after`: sp = sequence-parallel (R updated on own rows, then the
    // next HC read on them and the all-gather of xh), else every row updated on every card; sli: steered layer output
    // xk: byte-counter kind of the reduce-scatter (XB_RS_MIX / XB_RS_MOE; the gather after it is xk + 1)
    // ml: the layer whose MoE input `next` is (agq_on_: quantized + routed here on the owner rows)
    auto ar_unit = [&](int u, cudaEvent_t after, bool sp, const HcW* next, int sli, int xk, const Layer* ml = nullptr) {
        const int off = ub[u], mc = ub[u + 1] - off;
        CUDA_CHECK(cudaStreamWaitEvent(cst_, after, 0));
        CHECK(allreduce_add_hc(Rb + (size_t)off * RW, injb + (size_t)off * HC, partb + (size_t)off * H, mc, H, comm_, p_.rank,
                               ctr_, cst_, ovb, sp), "prefill unit: all-reduce");
        PCHK("allreduce_add_hc(unit)");
        const int o0 = rows_of(u, p_.rank), o1 = rows_of(u, p_.rank + 1);
        xb_add(xk, (size_t)(mc - (o1 - o0)) * H * 2);                                  // partial rows to their owners (bf16)
        if (!sp) xb_add(xk + 1, (size_t)(o1 - o0) * H * 2 * (p_.ngpu - 1));             // full mode: the owner's sums (bf16)
        const bool agq = sp && next && ml && agq_on_ && ml->router8.q;
        // CE: HC read + gather on the second comm stream (cst2_), the next reduce-scatter starts meanwhile
        const bool split = sp && next && cst2_ && xstage_ && comm_.xfer == kXferCE;
        cudaStream_t const ps = split ? cst2_ : cst_;
        if (sp && next) xb_add(xk + 1, (size_t)(o1 - o0) * (agq ? AGQ_ROWB : H * 2) * (p_.ngpu - 1));  // the next HC read's rows
        // (several prompts: every row with its slot's steering)
        if (!sp) steer(sli, mc, pfm_ ? rsl_d_ + off : nullptr, cst_, Rb + (size_t)off * RW, nullptr, nullptr);
        else if (sli >= 0) steer(sli, o1 - o0, pfm_ ? rsl_d_ + o0 : nullptr, cst_, Rb + (size_t)o0 * RW, nullptr, nullptr);
        PCHK("steer(unit)");
        if (split) {
            CUDA_CHECK(cudaEventRecord(evs_, cst_));
            CUDA_CHECK(cudaStreamWaitEvent(cst2_, evs_, 0));
        }
        if (sp && next && agq) {
            // MoE input (agq_on_): HC read, router (W8A8 row GEMM + top-10 from bf16(xh), as moe() does) and the
            // INT8 g64 quantization on the owner rows, compact rows (k_agq_pack) through the x arrays, unpacked into
            // XQ + scales in the XH rows and the batch routing rows (gsel_ / gw_ / gsh_ at absolute rows)
            int rr[2 * kMaxTp];
            for (int g = 0; g < p_.ngpu; g++) rr[2 * g] = rows_of(u, g), rr[2 * g + 1] = rows_of(u, g + 1);
            const int nr = o1 - o0;
            __half* const xho = xhb + (size_t)o0 * H;
            if (nr > 0) {
                hc_rows(*next, Rb + (size_t)o0 * RW, injb + (size_t)o0 * HC, agq_x_, xho, nr, ps);
                PCHK("hc_rows(agq owner)");
                k_xh_to_x<<<64, 256, 0, ps>>>(xho, agq_x_, (size_t)nr * H / 2);
                PREFILL_LAUNCH_CHECK("k_xh_to_x<<<64,256>>>", p_.ngpu);
                k_x_to_r8<<<nr, H / 16, 0, ps>>>(agq_x_, H, H, agq_r8_, agq_r8s_);
                PREFILL_LAUNCH_CHECK("k_x_to_r8<<<nr,H/16>>>", p_.ngpu);
                k_rows_q<<<dim3((nr + RQ_TB - 1) / RQ_TB, (ml->router8.n + RQ_NB - 1) / RQ_NB), 256, RQ_SMEM, ps>>>(
                    ml->router8.q, ml->router8.s, H, ml->router8.n, agq_r8_, agq_r8s_, agq_rlog_, RROWS, nr);
                PREFILL_LAUNCH_CHECK("k_rows_q<<<grid,256,RQ_SMEM>>>", p_.ngpu);
                k_topk_rows<<<nr, NE, 0, ps>>>(agq_rlog_, 1, gsel_ + (size_t)o0 * TOPK, gw_ + (size_t)o0 * TOPK, gsh_ + o0, nullptr, nr);
                PREFILL_LAUNCH_CHECK("k_topk_rows<<<nr,NE>>>", p_.ngpu);
                int8_t* const xq = reinterpret_cast<int8_t*>(xho);
                k_xh_to_q<64><<<nr, H / 16, 0, ps>>>(xho, xq, reinterpret_cast<float2*>(xq + H));
                PREFILL_LAUNCH_CHECK("k_xh_to_q<64><<<nr,H/16>>>", p_.ngpu);
                k_agq_pack<<<nr, H / 16, 0, ps>>>(xho, gsel_ + (size_t)o0 * TOPK, gw_ + (size_t)o0 * TOPK, gsh_ + o0,
                                                 reinterpret_cast<char*>(xb) + (size_t)o0 * AGQ_ROWB);
                PREFILL_LAUNCH_CHECK("k_agq_pack<<<nr,H/16>>>", p_.ngpu);
                KCHK("agq owner");
            }
            row_ag(1, o0, o1, ps, 0, rr, AGQ_ROWB);
            PCHK("row_ag(agq)");
            k_agq_unpack<<<mc, H / 16, 0, ps>>>(reinterpret_cast<const char*>(xb) + (size_t)off * AGQ_ROWB, xhb + (size_t)off * H,
                                               gsel_ + (size_t)off * TOPK, gw_ + (size_t)off * TOPK, gsh_ + off, o0 - off, o1 - off);
            PREFILL_LAUNCH_CHECK("k_agq_unpack<<<mc,H/16>>>", p_.ngpu);
            KCHK("agq unpack");
        } else if (sp && next) {
            int rr[2 * kMaxTp];
            for (int g = 0; g < p_.ngpu; g++) rr[2 * g] = rows_of(u, g), rr[2 * g + 1] = rows_of(u, g + 1);
            hc_rows(*next, Rb + (size_t)o0 * RW, injb + (size_t)o0 * HC, xb + (size_t)o0 * H, xhb + (size_t)o0 * H, o1 - o0, ps);
            PCHK("hc_rows(sp next)");
            row_ag(2, o0, o1, ps, 0, rr);
            PCHK("row_ag(sp next)");
            k_xh_to_x<<<64, 256, 0, ps>>>(xhb + (size_t)off * H, xb + (size_t)off * H, (size_t)mc * H / 2);
            PREFILL_LAUNCH_CHECK("k_xh_to_x<<<64,256>>>", p_.ngpu);
        }
        CUDA_CHECK(cudaEventRecord(evd_[u], ps));
    };
    auto at_rows = [&](int off) {  // batch row views at row off
        R_ = Rb + (size_t)off * RW;
        pler_ = plerb + (size_t)off * H;
        inj_ = injb + (size_t)off * HC;
        part_ = partb + (size_t)off * H;
        x_ = xb + (size_t)off * H;
        xh_ = xhb + (size_t)off * H;
    };
    // several prompts (pfm_): the chunk's KV region rows and attention variant; its segment's recurrent state of the
    // layer comes into the workspace before its first chunk and goes back to the slot after its last one
    auto mixer_chunk = [&](Layer& L, int li, int c, bool spx) {
        const int off = chunk_off(c, n), mc = chunk_off(c + 1, n) - off;
        posd_ = cposd_ + 2 * c;
        curpos_ = posd_;
        sel_on_ = (selmask >> c) & 1;
        const int sg = pfm_ ? pf_cseg_[c] : -1;
        if (pfm_) {
            rbcur_ = rbch_d_ + (size_t)c * PFM;
            pfdec_ = (pf_decmask_ >> c) & 1;
            if (c == pf_sfirst_[sg]) pf_swap(li < 0 ? LAYERS : li, sg, true);
        }
        at_rows(off);
        ypend_ = false;
        static const bool trc3 = env_int("FLASH_PF_TRACE", 0);
        auto tp3 = [&](const char* w) {
            if (!trc3) return;
            const cudaError_t e = cudaStreamSynchronize(st_);
            if (e != cudaSuccess) { fprintf(stderr, "[pftrace] rank %d n %d layer %d chunk %d (off %d, %d rows, full %d, sel %d): fault by %s: %s\n",
                                            p_.rank, n, li, c, off, mc, (int)L.full, (int)sel_on_, w, cudaGetErrorString(e)); exit(1); }
        };
        tp3("before chunk");
        if (!spx) {
            if (li == PLE_LAYER) ple(L, 0, mc, nullptr);
            PCHK("ple");
            tp3("ple");
            hc_read(L.hca, mc, true);
            PCHK("hc_read(hca)");
            tp3("hc_read");
        }
        if ((dfl_ || cpt_cap_) && li >= 0) dfl_tap(li, mc, off, n);  // [q35-dflash-build] (x_ = the chunk's rows here; [q35-dfl-ctx] multi-prompt batches too)
        PCHK("dfl_tap");
        if (L.full) qsa(L, li, 0, mc);
        else gdn(L, li, 0, mc);
        PCHK("qsa / gdn(chunk)");
        tp3(L.full ? "qsa" : "gdn");
        if (pfm_) {
            if (c == pf_slast_[sg]) pf_swap(li < 0 ? LAYERS : li, sg, false);
            rbcur_ = rbc0;
        }
        eager_stage_sync();
    };
    auto last_row_R = [&](cudaStream_t s, int ch) {  // the last row's residual (owned by one rank of the last unit)
        const int u = nu - 1;
        int rr[2 * kMaxTp];
        for (int g = 0; g < p_.ngpu; g++) {
            const bool has = n - 1 >= rows_of(u, g) && n - 1 < rows_of(u, g + 1);
            rr[2 * g] = has ? n - 1 : 0;
            rr[2 * g + 1] = has ? n : 0;
        }
        row_ag(4, rr[2 * p_.rank], rr[2 * p_.rank + 1], s, ch, rr);
        PCHK("row_ag(last row)");
        xb_add(XB_MISC, (size_t)(rr[2 * p_.rank + 1] - rr[2 * p_.rank]) * RW * 4 * (p_.ngpu - 1));
    };
    // several prompts: the residual of every prompt-end row gathered from its owner, copied into mhR_ row j
    auto ends_R = [&](cudaStream_t s, int ch) {
        for (int j = 0; j < (int)pf_end_.size(); j++) {
            const int row = pf_end_[j] - 1;
            int u = 0;
            while (ub[u + 1] <= row) u++;
            int rr[2 * kMaxTp];
            for (int g = 0; g < p_.ngpu; g++) {
                const bool has = row >= rows_of(u, g) && row < rows_of(u, g + 1);
                rr[2 * g] = has ? row : 0;
                rr[2 * g + 1] = has ? row + 1 : 0;
            }
            row_ag(4, rr[2 * p_.rank], rr[2 * p_.rank + 1], s, ch, rr);
            PCHK("row_ag(prompt end)");
            xb_add(XB_MISC, (size_t)(rr[2 * p_.rank + 1] - rr[2 * p_.rank]) * RW * 4 * (p_.ngpu - 1));
            k_copy_row<<<RW / 512, 512, 0, s>>>(mhR_ + (size_t)j * RW, Rb, nullptr, row);
            PCHK("k_copy_row(prompt end)");
        }
    };
    auto reset_rows = [&]() { at_rows(0); posd_ = posd0; curpos_ = posd_; };
    bool clogged = false;
    tp0("setup before the layers");
    for (int li = 0; li < LAYERS; li++) {
        Layer& L = L_[li];
        const bool spm = li >= 1;  // this layer's mixer all-reduce is sequence-parallel (the MoE input HC on own rows)
        const bool spx = li >= 2;  // this layer's mixer input was gathered by the previous layer's MoE all-reduce
        // QSA layers, P2P: chunk c's partial combine + o_proj after chunk c + 1's front half (FLASH_QSA_PIPE=1)
        static const bool qpipe = env_int("FLASH_QSA_PIPE", 0);  // opt-in: 26K -0.3 % (noise)
        // CE (FLASH_QSA_PIPE_CE, default 1): the same pipeline with the partial copies on a side stream. A peer writes
        // chunk c + 2's partials into chunk c's receive slot only after this card's combine of chunk c: with the q
        // exchange its q of c + 2 orders it, with FLASH_QX_LOCAL (no q exchange) the indexer exchange of c + 2 (batches
        // whose chunks all have block selection), else the pipeline is off. (The 1.3.1 non-finite spec steps with
        // QX_LOCAL were not this ordering but attnB_ overlapping expert-cache slots, fixed in alloc_state.)
        static const bool qpipe_ce = env_int("FLASH_QSA_PIPE_CE", 1);
        // host staging (no peer access): the same pipeline, the side stream does D2H -> flags -> wait -> H2D -> local
        // flags; a receiver pulls into its own slot on its own side stream after its combine of the slot's previous
        // chunk (stream order), and a sender rewrites its pinned rows of a slot only after the peers' flags of the next
        // exchange, which follow their copies of the previous one on their side streams
        // (the selmask condition is the CE push's slot ordering; a host-staged receiver writes its own slot itself)
        const bool pipe_ce = qpipe_ce && xstage_ && (comm_.xfer == kXferCE || comm_.xfer == kXferHost) && xcs_ &&
                             (!qx_on_ || comm_.xfer == kXferHost || selmask == (cb[nu] >= 32 ? ~0u : (1u << cb[nu]) - 1));
        static const bool clog = env_int("FLASH_PF_CHUNK_LOG", 0);  // debug: the chunk rows of every batch (rank 0)
        if (clog && L.full && !clogged && p_.rank == 0) {
            clogged = true;
            std::string rs;
            for (int c = 0; c < cb[nu]; c++) rs += " " + std::to_string(chunk_off(c + 1, n) - chunk_off(c, n));
            fprintf(stderr, "[pfchunk] n %d segs %d chunks %d pipe %d sel %08x rows%s\n", n, pfm_ ? pfm_nseg_ : 1, cb[nu],
                    (int)(projB_ && !dbgh_ && cb[nu] > 1 && ((qpipe && !xstage_ && comm_.p2p) || pipe_ce)), selmask, rs.c_str());
        }
        if (L.full && projB_ && !dbgh_ && cb[nu] > 1 && ((qpipe && !xstage_ && comm_.p2p) || pipe_ce)) {
            // a chunk that qsa() cannot defer (<= 8 rows: a prompt's tail or a 1-row resume segment of a batch) sends
            // with the immediate exchange number (seq + 1): drain the pending chunk first, else both use the same
            // number and receive slot and combine each other's partials (club-3090#1879: wrong first token / EOS).
            // ahead = 1 only when the pending chunk really deferred its combine. FLASH_QSA_PIPE_FLUSH=0: the old loop.
            static const bool pflush = env_int("FLASH_QSA_PIPE_FLUSH", 1);
            int pend = -1, pend_u = -1;
            bool pend_def = false;
            auto back = [&](int c, int uu) {
                at_rows(chunk_off(c, n));
                qsa_back(c & 1);
                PCHK("qsa_back");
                if (c == cb[uu + 1] - 1) {  // the unit's last chunk: its collective
                    CUDA_CHECK(cudaEventRecord(evp_[uu], st_));
                    ar_unit(uu, evp_[uu], spm, spm ? &L.hcm : nullptr, -1, XB_RS_MIX, &L);
                }
            };
            for (int u = 0; u < nu; u++) {
                if (li > 0) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[u], 0));  // the previous layer's MoE unit u
                for (int c = cb[u]; c < cb[u + 1]; c++) {
                    const bool dfr = qsa_defers(chunk_off(c + 1, n) - chunk_off(c, n), (selmask >> c) & 1);
                    if (pflush && !dfr && pend >= 0 && pend_def) {  // drain: the immediate exchange follows
                        back(pend, pend_u);
                        pend = -1;
                    }
                    qsa_split_ = 1;
                    qsa_buf_ = c & 1;
                    qsa_ahead_ = pend >= 0 && (pend_def || !pflush) ? 1 : 0;
                    qsa_deferred_ = false;
                    mixer_chunk(L, li, c, spx);
                    qsa_split_ = 0;
                    CHECK(!pflush || qsa_deferred_ == dfr, "flash: QSA pipeline chunk %d (%d rows): deferred %d, predicted %d",
                          c, chunk_off(c + 1, n) - chunk_off(c, n), (int)qsa_deferred_, (int)dfr);
                    if (pend >= 0) back(pend, pend_u);
                    pend = c;
                    pend_u = u;
                    pend_def = qsa_deferred_;
                }
            }
            back(pend, pend_u);
            qsa_ahead_ = 0;
            for (int q = 0; q < 2; q++)  // join the side copies (CE pipeline)
                if (xce_rec_[q]) CUDA_CHECK(cudaStreamWaitEvent(st_, xce_[q], 0));
        } else
        for (int u = 0; u < nu; u++) {
            if (li > 0) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[u], 0));  // the previous layer's MoE unit u
            uin_L_ = nullptr;  // (review4 L1: nothing of a previous unit carries over)
            uout_ = false;
            // [pfs-uin] DeltaNet layers whose input rows were gathered (spx): the unit's in-projection in one row GEMM
            // (1,024 rows instead of 2 x 512: same products per output, bit-identical; QFN 3 cards dn_in 5504 x 2560 at
            // M 512 / 2048: 140 / 169 TOPS); gdn() of each chunk reads its rows of it
            static const int pfx_u = env_int("FLASH_PFX", 0);  // (review3 L3: the debug switch off the GDN prefill path)
            if (uinp_ && spx && !L.full && L.dn_in8.q && !pfm_ && cb[u + 1] - cb[u] >= 2 && !(pfx_u & 1)) {
                const int vl = p_.v1 - p_.v0, kl = p_.k1 - p_.k0, uoff = chunk_off(cb[u], n);
                const int un = chunk_off(cb[u + 1], n) - uoff;
                // (review3 H1) only when every chunk of the unit takes the W8A8 row GEMM itself (rows8_ws: e.g. >= 64
                // rows), so a short tail chunk keeps its gemv_w8_rows path and its bits; and the unit fits the workspace
                bool all8 = un <= ARU_MAX && rows8_ws(L.dn_in8, H, un, st_) != nullptr;
                for (int c = cb[u]; c < cb[u + 1] && all8; c++)
                    all8 = rows8_ws(L.dn_in8, H, chunk_off(c + 1, n) - chunk_off(c, n), st_) != nullptr;
                if (all8) {
                    rows8(L.dn_in8, xb + (size_t)uoff * H, H, uinp_, 2 * kl * DK + 2 * vl * DV, un, st_);
                    PCHK("rows8(dn_in unit)");
                    uin_L_ = &L;
                    uin_x0_ = xb + (size_t)uoff * H;
                    uin_n_ = un;
                    // [pfs-uout] the out-projection once per unit too, when every chunk would take the W8A8 row GEMM
                    // (same products per output: bit-identical) and the out norm writes bf16 rows (FLASH_DNO8 off)
                    bool o8 = uab_ && L.dn_out8.q && rows8_ws(L.dn_out8, vl * DV, un, st_) != nullptr;
                    for (int c = cb[u]; c < cb[u + 1] && o8; c++) {
                        const int cm = chunk_off(c + 1, n) - chunk_off(c, n);
                        o8 = rows8_ws(L.dn_out8, vl * DV, cm, st_) != nullptr && gdn_pf_unit_out(cm);  // (review4 H1)
                    }
                    uout_ = o8;
                }
            }
            for (int c = cb[u]; c < cb[u + 1]; c++) mixer_chunk(L, li, c, spx);
            if (uout_) {
                const int vl = p_.v1 - p_.v0, uoff = chunk_off(cb[u], n);
                rows8(L.dn_out8, uab_, vl * DV, partb + (size_t)uoff * H, H, uin_n_, st_);
                PCHK("rows8(dn_out unit)");
                KCHK("dn pf unit out");
                uout_ = false;
            }
            uin_L_ = nullptr;
            CUDA_CHECK(cudaEventRecord(evp_[u], st_));
            ar_unit(u, evp_[u], spm, spm ? &L.hcm : nullptr, -1, XB_RS_MIX, &L);
        }
        static const bool trc2 = env_int("FLASH_PF_TRACE", 0);
        auto tpt = [&](const char* w) {
            if (!trc2) return;
            const cudaError_t e = cudaStreamSynchronize(st_);
            if (e != cudaSuccess) { fprintf(stderr, "[pftrace] rank %d n %d layer %d: fault by %s: %s\n", p_.rank, n, li, w, cudaGetErrorString(e)); exit(1); }
        };
        tpt("mixer");
        const int* pb = mb;
        const int np = parts_of(L, pb);
        for (int p = 0; p < np; p++) {  // MoE parts: units [pb[p], pb[p + 1])
            const int u0 = pb[p], u1 = pb[p + 1], off = ub[u0], mc = ub[u1] - off;
            for (int u = u0; u < u1; u++) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[u], 0));
            static const int dbg_ser = env_int("FLASH_DBG_MOESER", 0);  // debug
            if (dbg_ser && p > 0) for (int u = pb[p - 1]; u < u0; u++) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[u], 0));
            reset_rows();
            at_rows(off);
            if (!spm) hc_read(L.hcm, mc, true);
            PCHK("hc_read(hcm, MoE input)");
            if (p == 0 && pfs_use_) CUDA_CHECK(cudaStreamWaitEvent(st_, pfs_cp_[li & 1], 0));
            if (dbgh_) k_dbg_hash<<<64, 256, 0, st_>>>(reinterpret_cast<const unsigned*>(xh_), (size_t)mc * H / 2, dbgh_ + li * DBGK + 3);
            if (rowh_) k_row_hash<<<mc, 256, 0, st_>>>(reinterpret_cast<const unsigned*>(xh_), H / 2, mc, rowh_ + ((size_t)li * rowh_n_ + off) * 4, 0);
            PCHK("k_dbg_hash / k_row_hash(in)");
            // MoE input quantized + routed by the mixer collectives (agq_on_): the routing rows of this part
            const bool pre = spm && agq_on_ && L.router8.q;
            int* const gs0 = gsel_; float* const gw0 = gw_; float* const gh0 = gsh_;
            if (pre) { gsel_ = gs0 + (size_t)off * TOPK; gw_ = gw0 + (size_t)off * TOPK; gsh_ = gh0 + off; moe_pre_ = true; }
            tpt("MoE input");
            moe_last_part_ = p == np - 1;  // ([disk-tier-r45fix] review L7: dt_pfpred posts after the last part)
            moe_first_part_ = p == 0;      // ([disk-tier-r5bfix] review L4: the exact staging copies a layer's groups once, not per part)
            moe(L, mc);
            PCHK("moe(L, part)");
            moe_last_part_ = true;
            moe_first_part_ = true;
            tpt("moe()");
            if (pre) { gsel_ = gs0; gw_ = gw0; gsh_ = gh0; moe_pre_ = false; }
            if (rowh_) {
                k_row_hash<<<mc, 256, 0, st_>>>(reinterpret_cast<const unsigned*>(xh_), H / 2, mc, rowh_ + ((size_t)li * rowh_n_ + off) * 4, 1);
                k_row_hash<<<mc, 256, 0, st_>>>(reinterpret_cast<const unsigned*>(part_), H, mc, rowh_ + ((size_t)li * rowh_n_ + off) * 4, 2);
                k_row_hash<<<mc, 256, 0, st_>>>(reinterpret_cast<const unsigned*>(gsel_), TOPK, mc, rowh_ + ((size_t)li * rowh_n_ + off) * 4, 3);
                k_row_l1<<<mc, 256, 0, st_>>>(part_, H, mc, rowl1_ + (size_t)li * rowh_n_ + off);
                PCHK("k_row_hash(moe) / k_row_l1");
            }
            CUDA_CHECK(cudaEventRecord(evp_[u0], st_));
            for (int u = u0; u < u1; u++) {
                if (li == 0) ar_unit(u, evp_[u0], false, nullptr, li, XB_RS_MOE);  // layer 1's mixer input (PLE) needs every row's residual
                else ar_unit(u, evp_[u0], true, li + 1 < LAYERS ? &L_[li + 1].hca : nullptr, li, XB_RS_MOE);
            }
            eager_stage_sync();
        }
        reset_rows();
        if (pfs_use_ && li + 2 < LAYERS) {
            CUDA_CHECK(cudaEventRecord(pfs_used_[li & 1], st_));
            CUDA_CHECK(cudaStreamWaitEvent(dst_, pfs_used_[li & 1], 0));
            pfs_copy(li + 2);
        }
        // eager batch with staged transfers (FLASH_COMM=ce / host; the first use of a graph key runs eagerly): bound the
        // work enqueued ahead of the device to one layer. Every exchange issues peer copies from the host; with the device
        // queue full a cudaMemcpyAsync blocks the issuing thread while the device spins on a peer's flags whose host is
        // blocked the same way (cross-card deadlock, gdb: a worker thread inside cudaMemcpyAsync in row_ag; qfn_prefill_r4).
        // The sync waits only for work whose peer half every card has already issued. Graph replays are unaffected.
        eager_stage_sync();
        {  // debug (FLASH_PF_TRACE=1, eager: FLASH_GRAPH=0): after every layer of a prefill batch: sync, fault?, non-finite
            // residual floats and out-of-range routing ids of this rank's rows
            static const bool trc = env_int("FLASH_PF_TRACE", 0);
            static int tb = 0;
            if (trc) {
                for (int u = 0; u < nu; u++) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[u], 0));
                if (!trc_) { CUDA_CHECK(cudaHostAlloc((void**)&trc_, 64, cudaHostAllocMapped)); }
                memset(trc_, 0, 64);
                k_nancnt<<<256, 256, 0, st_>>>(Rb, (size_t)n * RW, trc_);
                PCHK("k_nancnt");
                const cudaError_t e = cudaStreamSynchronize(st_);
                if (e != cudaSuccess || trc_[0] || li == LAYERS - 1)
                    fprintf(stderr, "[pftrace] rank %d batch %d (n %d, pos %d) layer %d: %s, non-finite residual %u\n", p_.rank, tb, n,
                            cposh_[0], li, cudaGetErrorString(e), trc_[0]);
                if (e != cudaSuccess) exit(1);
                if (li == LAYERS - 1) tb++;
            }
        }
    }
    for (int u = 0; u < nu; u++) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[u], 0));  // join
    ypend_ = false;
    const int nend = (int)pf_end_.size();
    if (pfm_) {  // several prompts: the heads of the prompt ends (their residual rows gathered in mhR_)
        if (nend > 0) {
            ends_R(st_, 1);
            PCHK("ends_R");
            R_ = mhR_;
            hc_read(mixer_, nend, false);
            PCHK("hc_read(mixer, ends)");
            R_ = Rb;
            bool samp = false;
            for (int j = 0; j < nend; j++) samp = samp || sson_.at(hsl_h_[j]);
            if (samp) head_sample_b(nend, otok_, hsl_d_);
            else {
                ban_rows_ = hsl_d_;  // [tool-choice-ban] (each prompt end its slot's ban)
                head(nend, otok_);
                ban_rows_ = nullptr;
            }
            PCHK("head_sample_b / head(ends)");
        }
    } else {
    last_row_R(st_, 1);
    PCHK("last_row_R");
    x_ = xb + (size_t)(n - 1) * H;
    xh_ = xhb + (size_t)(n - 1) * H;
    R_ = Rb + (size_t)(n - 1) * RW;
    hc_read(mixer_, 1, false);
    PCHK("hc_read(mixer, last row)");
    R_ = Rb;
    if (sampling_) head_sample(1, otok_);
    else head(1, otok_);
    PCHK("head_sample / head(last row)");
    }
    x_ = xb;
    xh_ = xhb;
    if (!mtpb_) return;
    // MTP block as a 49th layer: residual rows from the trunk's own rows (in place), hca on own rows + gather on st_
    // (channel 1), its collectives on cst_ (channel 0), unit by unit as the trunk
    if (pfm_)
        for (int j = 0; j < nend; j++) k_set_last_tok<<<1, 1, 0, st_>>>(mtok_, pf_end_[j], otok_ + j);
    else if (mtpb_last_) k_set_last_tok<<<1, 1, 0, st_>>>(mtok_, n, otok_);
    PCHK("k_set_last_tok(MTP sp)");
    xb_base_ = 8;
    struct XbBase { int& b; ~XbBase() { b = 0; } } xbb{xb_base_};
    // [qfn-mtp-1row] a batch whose MTP block feeds no draft (not the prompt's last batch; several prompts: no prompt end
    // in it) writes only the MTP layer's K/V + indexer keys (FLASH_MTPB_KV=0: the whole layer as before)
    static const bool kvo_on = env_int("FLASH_MTPB_KV", 1);
    // [qfn-mtp-1row] step 2: the prompt's last batch: K/V + indexer keys for every row but the last, then the whole layer
    // for the last row alone (mtp_core, 1 row; FLASH_MTP_1ROW=0: the whole layer for every row as before)
    static const bool one_on = env_int("FLASH_MTP_1ROW", 1);
    const bool one = kvo_on && one_on && !dbgh_ && !pfm_ && mtpb_last_ && !p_.pp();  // (mtpb_: n > PFM)
    const bool kvo = (kvo_on && !dbgh_ && (pfm_ ? nend == 0 : !mtpb_last_)) || one;
    const int nk = one ? n - 1 : n;  // rows whose K/V this loop writes (the last row's: mtp_core below)
    auto rows_k = [&](int u, int g) { return std::min(rows_of(u, g), nk); };
    for (int u = 0; u < nu; u++) {
        const int off = ub[u], mc = ub[u + 1] - off;
        const int o0 = rows_k(u, p_.rank), o1 = rows_k(u, p_.rank + 1), nr = o1 - o0;
        if (nr > 0) {
            float* const Ro = Rb + (size_t)o0 * RW;
            k_mtp_prep<<<dim3(nr, HC + 1), 256, 0, st_>>>(embed_, mtok_ + o0, Ro, mtp_pre_e_, mtp_pre_h_, mtp_en_, mtp_hn_);
            rows8(mtp_fce_, mtp_en_, H, mtp_fe_, H, nr, st_);
            rows8(mtp_fch_, mtp_hn_, H, mtp_fh_, H, nr * HC, st_);
            k_mtp_comb<<<nr, 512, 0, st_>>>(mtp_fe_, mtp_fh_, Ro);
            PCHK("k_mtp_prep / rows8(mtp) / k_mtp_comb(sp)");
            KCHK("mtp prep sp");
            hc_rows(mtp_.hca, Ro, injb + (size_t)o0 * HC, xb + (size_t)o0 * H, xhb + (size_t)o0 * H, nr, st_);
            PCHK("hc_rows(mtp hca sp)");
        }
        int rr[2 * kMaxTp];
        for (int g = 0; g < p_.ngpu; g++) rr[2 * g] = rows_k(u, g), rr[2 * g + 1] = rows_k(u, g + 1);
        row_ag(2, o0, o1, st_, 1, rr);
        PCHK("row_ag(mtp mixin sp)");
        xb_add(XB_AG_MIXIN, (size_t)nr * H * 2 * (p_.ngpu - 1));
        k_xh_to_x<<<64, 256, 0, st_>>>(xhb + (size_t)off * H, xb + (size_t)off * H, (size_t)mc * H / 2);
        PCHK("k_xh_to_x(mtp sp)");
        for (int c = cb[u]; c < cb[u + 1]; c++) {
            const int coff = chunk_off(c, n), cm = std::min(chunk_off(c + 1, n), nk) - coff;
            if (cm <= 0) continue;  // (one: a last chunk of only the last row)
            posd_ = cposd_ + 2 * c;
            curpos_ = posd_;
            sel_on_ = (selmask >> c) & 1;
            const int sg = pfm_ ? pf_cseg_[c] : -1;
            if (pfm_) {
                rbcur_ = rbch_d_ + (size_t)c * PFM;
                pfdec_ = (pf_decmask_ >> c) & 1;
                if (c == pf_sfirst_[sg]) pf_swap(LAYERS, sg, true);
            }
            at_rows(coff);
            ypend_ = false;
            if (kvo) qsa_kv(mtp_, cm);
            else qsa(mtp_, -1, 0, cm);
            PCHK("qsa_kv / qsa(mtp sp)");
            if (pfm_) {
                if (c == pf_slast_[sg]) pf_swap(LAYERS, sg, false);
                rbcur_ = rbc0;
            }
        }
        if (kvo) continue;
        CUDA_CHECK(cudaEventRecord(evp_[u], st_));
        ar_unit(u, evp_[u], true, &mtp_.hcm, -1, XB_RS_MIX);
    }
    if (one) {  // the last row: the whole MTP layer for it alone (its trunk residual on every card: last_row_R above)
        reset_rows();
        ypend_ = false;
        x_ = xb;
        xh_ = xhb;
        const int cl = cb[nu] - 1, coff = chunk_off(cl, n);
        int* const mpos0 = mposd_;
        float* const rs0 = Rsave_;
        k_setpos<<<1, 1, 0, st_>>>(mpos0, cposd_ + 2 * cl, n - 1 - coff);
        PCHK("k_setpos");
        posd_ = cposd_ + 2 * cl;
        sel_on_ = (selmask >> cl) & 1;
        Rsave_ = Rb + (size_t)(n - 1) * RW;
        // (no comm_begin_unit: its collectives continue the batch unit's LL indices, the same sequence on every rank)
        mtp_core(1, false, mtok_ + n - 1, motok_, nullptr);
        PCHK("mtp_core(last row)");  // (draft -> motok_, the chain input -> Rmin_)
        mposd_ = mpos0;
        Rsave_ = rs0;
        reset_rows();
        ypend_ = false;
        x_ = xb;
        xh_ = xhb;
        return;
    }
    if (kvo) {
        CUDA_CHECK(cudaMemsetAsync(motok_, 0xff, sizeof(int), st_));  // no draft from this batch (-1, not a stale one)
        reset_rows();
        ypend_ = false;
        x_ = xb;
        xh_ = xhb;
        return;
    }
    {
        const int* pb = mb;
        const int np = parts_of(mtp_, pb);
        for (int p = 0; p < np; p++) {
            const int u0 = pb[p], u1 = pb[p + 1], off = ub[u0], mc = ub[u1] - off;
            for (int u = u0; u < u1; u++) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[u], 0));
            reset_rows();
            at_rows(off);
            moe(mtp_, mc);
            PCHK("moe(mtp, part)");
            CUDA_CHECK(cudaEventRecord(evp_[u0], st_));
            for (int u = u0; u < u1; u++) ar_unit(u, evp_[u0], true, nullptr, -1, XB_RS_MOE);
        }
    }
    reset_rows();
    for (int u = 0; u < nu; u++) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[u], 0));  // join
    ypend_ = false;
    if (pfm_) {  // several prompts: the MTP drafts of the prompt ends; their chain rows stay in mhR_ (prefill_multi)
        if (nend > 0) {
            ends_R(st_, 1);
            PCHK("ends_R(mtp ends)");
            R_ = mhR_;
            hc_read(mtp_mixer_, nend, false);
            PCHK("hc_read(mtp_mixer, ends)");
            R_ = Rb;
            head(nend, motok_, true);
            PCHK("head(mtp ends)");
        }
        x_ = xb;
        xh_ = xhb;
        return;
    }
    last_row_R(st_, 1);
    PCHK("last_row_R(mtp)");
    k_copy_row<<<RW / 512, 512, 0, st_>>>(Rmin_, Rb, nullptr, n - 1);  // the draft chain continues from the last row
    PCHK("k_copy_row(mtp chain)");
    x_ = xb + (size_t)(n - 1) * H;
    xh_ = xhb + (size_t)(n - 1) * H;
    R_ = Rb + (size_t)(n - 1) * RW;
    hc_read(mtp_mixer_, 1, false);
    PCHK("hc_read(mtp_mixer, 1)");
    R_ = Rb;
    head(1, motok_, true);
    PCHK("head(mtp draft)");
    x_ = xb;
    xh_ = xhb;
}

void Worker::trunk_batch(int n, unsigned selmask) {
    lend_audit();
    // staged prefill transfers: the QSA exchanges of this batch address their receive slots on the host (the counters
    // start even, so exchange k of the batch uses slot k & 1, also in a replayed graph)
    struct Stage {
        Worker* w;
        explicit Stage(Worker* x) : w(x) {
            if (!w->xout_) return;
            k_xpar_align<<<1, 1, 0, w->st_>>>(w->xseq_, w->xqseq_);
            if (w->xouti_) k_xpar_align<<<1, 1, 0, w->st_>>>(w->xiseq_, w->xiseq_);
            PREFILL_LAUNCH_CHECK("k_xpar_align", w->p_.ngpu);
            w->xstage_ = true;
            w->xq_k_ = w->xc_k_ = w->xi_k_ = 0;
            w->xce_rec_[0] = w->xce_rec_[1] = false;
        }
        ~Stage() { w->xstage_ = false; }
    } stage(this);
    if (pfm_ || hcsp_ok(n)) {  // (several prompts: always this path, pf_multi_ok checked its conditions)
        static bool said = false;
        if (!said && p_.rank == 0) { said = true; fprintf(stderr, "[flash] prefill: sequence-parallel HC\n"); }
        trunk_batch_sp(n, selmask);
        return;
    }
    static const bool ll = env_int("FLASH_LL", 1);
    static const bool ov = (env_int("FLASH_AROV", 1)) && !g_kchk;  // FLASH_AROV=0: same stream
    ll_idx_ = 0;
    pfs_use_ = false;  // staged cold groups only in the overlapped multi-chunk path below (it issues the copies)
    k_step_bump<<<1, 1, 0, st_>>>(stepc_);
    PCHK("k_step_bump(batch)");
    float* const Rb = R_;
    bf16* const plerb = pler_;
    int* const posd0 = posd_;
    const int nch = (n + PFM - 1) / PFM;
    if (p_.first()) {  // (later pipeline stages: the previous stage's rows, pp_in_rows before the graph or chunks below)
        k_embed<<<n, 256, 0, st_>>>(embed_, toks_, Rb);
        PCHK("k_embed(batch)");
        KCHK("k_embed");
    } else if (pp_hov_) {
        // overlapped hop: chunk c's rows land on the copy stream while earlier chunks of the first layer compute
        CUDA_CHECK(cudaEventRecord(hev_fork_, st_));
        CUDA_CHECK(cudaStreamWaitEvent(hopst_, hev_fork_, 0));
        for (int c = 0; c < nch; c++) {
            const int off = c * PFM, mc = std::min(PFM, n - off);
            hop_in(Rb + (size_t)off * RW, pp_hin_ + (size_t)off * pp_rowb(), mc, hopst_);
            PREFILL_LAUNCH_CHECK("hop_in(pp rows)", p_.ngpu);
            CUDA_CHECK(cudaEventRecord(hev_in_[c], hopst_));
        }
    }
    if (pf1r_ok(n)) {  // [q4pf-hcfuse] one card, one stage: no collectives to overlap
        trunk_batch_1r(n, selmask);
        return;
    }
    if (ov && nch > 1) {
        // all-reduces + residual updates (R_c += inj_c * y_c) on cst_, chunk by chunk: the mixer of chunk c + 1 does not
        // need chunk c's sum (KV / DeltaNet state are written before the AR), the MoE half waits for all chunks, the
        // next layer's chunk c only for MoE piece c. Rows of part_ / y_ / inj_ are per chunk (batch-sized buffers).
        float* const partb = part_;
        float* const yb = y_;
        float* const injb = inj_;
        CUDA_CHECK(cudaEventRecord(evm_, st_));
        CUDA_CHECK(cudaStreamWaitEvent(cst_, evm_, 0));  // fork (graph capture: cst_ joins here)
        // fast = the all-reduce is on the critical path (the last mixer chunk before the MoE half, the first MoE piece
        // before the next layer): 64 blocks instead of the few overlapped ones
        static const int fastn = env_int("FLASH_AROV_FAST", 2);
        auto ar_chunk = [&](int c, cudaEvent_t after, bool fast = false, int sli = -1) {
            const int off = c * PFM, mc = std::min(PFM, n - off);
            CUDA_CHECK(cudaStreamWaitEvent(cst_, after, 0));
            static const int sc = env_int("FLASH_AROV_SPINC", 0);  // debug: lag the comm stream (ns)
            if (sc) k_spin<<<1, 1, 0, cst_>>>(sc);
            PCHK("k_spin(AR lag)");
            static const bool fused = env_int("FLASH_ARHC", 1);  // residual update in the AR tail
            static const int ovb = env_int("QE_AR_OV_BLOCKS", 8);  // fused tail: 8 (sweep 4 / 8 / 12 / 16)
            if (p_.ngpu == 1) {  // 1-rank pipeline stage: the update straight from the partial (k_hc_write clears it)
                k_hc_write<<<mc, 512, 0, cst_>>>(Rb + (size_t)off * RW, injb + (size_t)off * HC, partb + (size_t)off * H);
            } else if (!(fused && allreduce_add_hc(Rb + (size_t)off * RW, injb + (size_t)off * HC, partb + (size_t)off * H, mc, H, comm_,
                                            p_.rank, ctr_, cst_, fast ? 64 : ovb))) {
                allreduce_add(yb + (size_t)off * H, partb + (size_t)off * H, mc, H, comm_, p_.rank, ctr_, cst_, nullptr, 0.f,
                              nullptr, -1, !fast);
                k_hc_write<<<mc, 512, 0, cst_>>>(Rb + (size_t)off * RW, injb + (size_t)off * HC, yb + (size_t)off * H);
            }
            PCHK("ar_chunk: allreduce_add_hc / allreduce_add / k_hc_write");
            steer(sli, mc, nullptr, cst_, Rb + (size_t)off * RW, nullptr, nullptr);  // layer output of the chunk's rows
            PCHK("steer(chunk)");
            CUDA_CHECK(cudaEventRecord(evd_[c], cst_));
        };
        // cold expert groups of layer li + 2 by copy engine while layers li + 1 / li + 2 compute (prefill staging ring)
        pfs_use_ = pfs_now_ && pf_;  // decided per batch in prefill_batch (graph key)
        if (pfs_use_) {
            CUDA_CHECK(cudaEventRecord(pfs_used_[0], st_));
            CUDA_CHECK(cudaStreamWaitEvent(dst_, pfs_used_[0], 0));  // fork (graph capture: joined by the MoE waits)
            pfs_copy(p_.l0);
            if (p_.l0 + 1 < p_.l1) pfs_copy(p_.l0 + 1);
        }
        for (int li = p_.l0; li < p_.l1; li++) {
            Layer& L = L_[li];
            for (int c = 0; c < nch; c++) {
                const int off = c * PFM, mc = std::min(PFM, n - off);
                if (li > p_.l0) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[c], 0));  // MoE piece c of the previous layer
                else if (pp_hov_ && !p_.first()) CUDA_CHECK(cudaStreamWaitEvent(st_, hev_in_[c], 0));  // its input rows
                static const int sm = env_int("FLASH_AROV_SPINM", 0);  // debug: lag compute
                if (sm && ((li * 7 + c * 3 + p_.rank) % 5 == 0)) k_spin<<<1, 1, 0, st_>>>(sm);
                PCHK("k_spin(compute lag)");
                posd_ = cposd_ + 2 * c;
                curpos_ = posd_;
                sel_on_ = (selmask >> c) & 1;
                R_ = Rb + (size_t)off * RW;
                pler_ = plerb + (size_t)off * H;
                inj_ = injb + (size_t)off * HC;
                part_ = partb + (size_t)off * H;
                ypend_ = false;
                if (li == PLE_LAYER) ple(L, 0, mc, nullptr);
                hc_read(L.hca, mc, true);
                if (dfl_ || cpt_cap_) dfl_tap(li, mc, off, n);  // [q35-dflash-build]
                if (L.full) qsa(L, li, 0, mc);
                else gdn(L, li, 0, mc);
                PCHK("ple / hc_read / dfl_tap / qsa / gdn(chunk)");
                CUDA_CHECK(cudaEventRecord(evp_[c], st_));
                ar_chunk(c, evp_[c], fastn > 0 && c == nch - 1);
            }
            R_ = Rb;
            pler_ = plerb;
            inj_ = injb;
            part_ = partb;
            posd_ = posd0;
            curpos_ = posd_;
            for (int c = 0; c < nch; c++) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[c], 0));
            if (nfl_d_) k_nf_rows<<<64, 256, 0, st_>>>(Rb, (size_t)n * RW, nfl_d_ + li);  // (after the layer's mixer)
            if (dbgh_) k_dbg_hash<<<64, 256, 0, st_>>>(reinterpret_cast<const unsigned*>(Rb), (size_t)n * RW, dbgh_ + li * DBGK);
            hc_read(L.hcm, n, true);
            if (dbgh_) k_dbg_hash<<<64, 256, 0, st_>>>(reinterpret_cast<const unsigned*>(x_), (size_t)n * H / 2, dbgh_ + li * DBGK + 3);
            PCHK("k_nf_rows / k_dbg_hash / hc_read(hcm MoE in)");
            if (pfs_use_) CUDA_CHECK(cudaStreamWaitEvent(st_, pfs_cp_[li & 1], 0));
            moe(L, n);
            PCHK("moe(L, batch)");
            if (pfs_use_ && li + 2 < p_.l1) {  // ring half li & 1 is free again: layer li + 2 goes there
                CUDA_CHECK(cudaEventRecord(pfs_used_[li & 1], st_));
                CUDA_CHECK(cudaStreamWaitEvent(dst_, pfs_used_[li & 1], 0));
                pfs_copy(li + 2);
            }
            CUDA_CHECK(cudaEventRecord(evm_, st_));
            for (int c = 0; c < nch; c++) ar_chunk(c, evm_, c < fastn, li);
        }
        if (!p_.last()) {  // pipeline stage before the last: Rb holds the rows for the next stage
            if (pp_hov_) {  // overlapped hop: chunk c leaves once its last all-reduce + update is done
                for (int c = 0; c < nch; c++) {
                    const int off = c * PFM, mc = std::min(PFM, n - off);
                    CUDA_CHECK(cudaStreamWaitEvent(hopst_, evd_[c], 0));
                    hop_out(Rb + (size_t)off * RW, (size_t)off, mc, hopst_);
                    PREFILL_LAUNCH_CHECK("hop_out(pp rows)", p_.ngpu);
                }
                CUDA_CHECK(cudaEventRecord(hev_join_, hopst_));
                CUDA_CHECK(cudaStreamWaitEvent(st_, hev_join_, 0));
            }
            for (int c = 0; c < nch; c++) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[c], 0));  // join
            ypend_ = false;
            return;
        }
        if (!mtpb_) {
            for (int c = 0; c < nch; c++) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[c], 0));  // join
            ypend_ = false;
            R_ = Rb + (size_t)(n - 1) * RW;
            hc_read(mixer_, 1, false);
            PCHK("hc_read(mixer, last row)");
            R_ = Rb;
            if (sampling_) head_sample(1, otok_);
            else head(1, otok_);
            PCHK("head_sample / head(batch head)");
            return;
        }
        // trunk head of the last row first (its token is the last row's MTP input when this is the prompt's last batch),
        // then the MTP block as a 49th layer in the same pipeline, its residual in place of the trunk rows it consumed
        for (int c = 0; c < nch; c++) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[c], 0));
        ypend_ = false;
        R_ = Rb + (size_t)(n - 1) * RW;
        hc_read(mixer_, 1, false);
        PCHK("hc_read(mixer, MTP head)");
        R_ = Rb;
        if (sampling_) head_sample(1, otok_);
        else head(1, otok_);
        PCHK("head_sample / head(MTP head)");
        if (mtpb_last_) k_set_last_tok<<<1, 1, 0, st_>>>(mtok_, n, otok_);
        PCHK("k_set_last_tok(batch MTP)");
        for (int c = 0; c < nch; c++) {
            const int off = c * PFM, mc = std::min(PFM, n - off);
            posd_ = cposd_ + 2 * c;
            curpos_ = posd_;
            sel_on_ = (selmask >> c) & 1;
            float* const Rc = Rb + (size_t)off * RW;
            k_mtp_prep<<<dim3(mc, HC + 1), 256, 0, st_>>>(embed_, mtok_ + off, Rc, mtp_pre_e_, mtp_pre_h_, mtp_en_, mtp_hn_);
            rows8(mtp_fce_, mtp_en_, H, mtp_fe_, H, mc, st_);
            rows8(mtp_fch_, mtp_hn_, H, mtp_fh_, H, mc * HC, st_);
            k_mtp_comb<<<mc, 512, 0, st_>>>(mtp_fe_, mtp_fh_, Rc);  // MTP residual rows in place
            PCHK("k_mtp_prep / rows8(mtp) / k_mtp_comb(batch)");
            KCHK("mtp prep");
            R_ = Rc;
            inj_ = injb + (size_t)off * HC;
            part_ = partb + (size_t)off * H;
            ypend_ = false;
            hc_read(mtp_.hca, mc, true);
            PCHK("hc_read(mtp hca, batch)");
            qsa(mtp_, -1, 0, mc);
            PCHK("qsa(mtp, batch)");
            CUDA_CHECK(cudaEventRecord(evp_[c], st_));
            ar_chunk(c, evp_[c], fastn > 0 && c == nch - 1);
        }
        R_ = Rb;
        inj_ = injb;
        part_ = partb;
        posd_ = posd0;
        curpos_ = posd_;
        for (int c = 0; c < nch; c++) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[c], 0));
        hc_read(mtp_.hcm, n, true);
        PCHK("hc_read(mtp hcm, batch)");
        moe(mtp_, n);
        PCHK("moe(mtp, batch)");
        CUDA_CHECK(cudaEventRecord(evm_, st_));
        for (int c = 0; c < nch; c++) ar_chunk(c, evm_, false);
        for (int c = 0; c < nch; c++) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[c], 0));  // join
        ypend_ = false;
        k_copy_row<<<RW / 512, 512, 0, st_>>>(Rmin_, Rb, nullptr, n - 1);  // the draft chain continues from the last row
        PCHK("k_copy_row(batch mtp chain)");
        R_ = Rb + (size_t)(n - 1) * RW;
        hc_read(mtp_mixer_, 1, false);
        PCHK("hc_read(mtp_mixer, 1)");
        R_ = Rb;
        head(1, motok_, true);
        PCHK("head(mtp draft)");
        return;
    }
    for (int li = p_.l0; li < p_.l1; li++) {
        Layer& L = L_[li];
        for (int c = 0; c < nch; c++) {
            const int off = c * PFM, mc = std::min(PFM, n - off);
            posd_ = cposd_ + 2 * c;
            curpos_ = posd_;
            sel_on_ = (selmask >> c) & 1;
            R_ = Rb + (size_t)off * RW;
            pler_ = plerb + (size_t)off * H;
            if (li == PLE_LAYER) ple(L, 0, mc, nullptr);
            hc_read(L.hca, mc, true);
            if (dfl_ || cpt_cap_) dfl_tap(li, mc, off, n);  // [q35-dflash-build]
            if (L.full) qsa(L, li, 0, mc);
            else gdn(L, li, 0, mc);
            if (g_kchk) pf_peek(p_.stage, p_.rank, li, L.full ? "after qsa" : "after gdn");
            hc_write(mc);
            flush_y(mc);
            PCHK("ple / hc_read / dfl_tap / qsa / gdn / hc_write / flush_y(chunk)");
        }
        R_ = Rb;
        pler_ = plerb;
        posd_ = posd0;
        curpos_ = posd_;
        hc_read(L.hcm, n, true);
        PCHK("hc_read(hcm, MoE in, layer)");
        if (g_kchk) pf_peek(p_.stage, p_.rank, li, "before moe");
        moe(L, n);
        PCHK("moe(L, layer)");
        if (p_.ngpu == 1) {  // 1-rank pipeline stage: no all-reduce, the update reads the partial (roles swapped back below)
            std::swap(y_, part_);
        } else {
            for (int off = 0; off < n; off += PFM) {
                const int mc = std::min(PFM, n - off);
                allreduce_add(y_ + (size_t)off * H, part_ + (size_t)off * H, mc, H, comm_, p_.rank, ctr_, st_, nullptr, 0.f, nullptr,
                              ll && mc <= kMaxBatchRows ? ll_idx_++ : -1);
            }
        }
        if (g_kchk) pf_peek(p_.stage, p_.rank, li, "after batch AR");
        KCHK("AR batch");
        ypend_ = true;
        flush_y(n);
        PCHK("allreduce_add / flush_y(layer)");
        if (p_.ngpu == 1) std::swap(y_, part_);
        steer(li, n, nullptr, st_, R_, nullptr, nullptr);
        PCHK("steer(layer)");
        if (g_kchk) pf_peek(p_.stage, p_.rank, li, "layer end");
    }
    if (!p_.last()) return;  // pipeline stage before the last: Rb holds the rows for the next stage
    R_ = Rb + (size_t)(n - 1) * RW;  // only the last row needs the head
    hc_read(mixer_, 1, false);
    PCHK("hc_read(mixer, batch tail)");
    R_ = Rb;
    if (sampling_) head_sample(1, otok_);
    else head(1, otok_);
    PCHK("head_sample / head(batch tail)");
}

// [q4pf-hcfuse] one-rank, single-stage prefill trunk (one card holding every layer). The overlapped path above exists to
// hide all-reduces under compute; with one rank it costs a k_hc_write per chunk and sum (656 launches per 4096-row
// batch, ~63 ms of a 514 ms pass on Qwen4-35B), 2 memsets per HC read and HC reads of 512 rows (hcd 91 us vs 328 us
// for 8x the rows). Here: each layer's mixer-side HC read once over the batch (its x / xh rows feed the mixer chunks
// at their offsets), the pending update (R_i += inj_i * y of the mixer or the MoE) applied inside the next HC down
// (k_hcd_pf1<true>), hu / ss cleared by k_hc_mid_pf1. Same per-row arithmetic in the same order: bit-identical to
// the overlapped path. Default on in the Qwen4-35B build (QFN: FLASH_PF1R=1 to opt in; its pipeline stages run the
// old path). FLASH_PF1R=0: off
const char* Worker::pf1r_env_off() {
#ifdef QE_Q35
    if (env_int("FLASH_PF1R", 1) == 0) return "FLASH_PF1R=0";
#else
    if (env_int("FLASH_PF1R", 0) == 0) return "FLASH_PF1R unset (off in this build)";
#endif
    if (env_int("FLASH_HCPF", 2) != 2) return "FLASH_HCPF";
    if (env_int("FLASH_HCD_KS", 2) == 4) return "FLASH_HCD_KS=4";
    if (g_kchk) return "FLASH_KCHK";
    if (env_int("FLASH_DETERMINISTIC", 0)) return "FLASH_DETERMINISTIC";  // (detpart_)
    if (env_int("FLASH_DBGHASH", 0)) return "FLASH_DBGHASH";              // (dbgh_)
    if (env_int("FLASH_NF_LAYERS", 0)) return "FLASH_NF_LAYERS";          // (nfl_d_)
    return nullptr;
}

bool Worker::pf1r_ok(int n) const {
#ifdef QE_Q35
    static const bool on = env_int("FLASH_PF1R", 1) != 0;
#else
    static const bool on = env_int("FLASH_PF1R", 0) != 0;
#endif
    static const int hcpf = env_int("FLASH_HCPF", 2);
    static const int hks = env_int("FLASH_HCD_KS", 2);
    // [q4pp-1r] 1-rank pipeline stages too (FLASH_PP_1R=0: their old overlapped path); their hop runs outside the graph
    static const bool stage_on = env_int("FLASH_PP_1R", 1) != 0;
    if (p_.pp() ? !stage_on : (!p_.first() || !p_.last())) return false;
    if (!on || p_.ngpu != 1 || pfm_ || detpart_ || dbgh_ || nfl_d_ || steer_w_ || hcpf != 2 || hks == 4 ||
        g_kchk || n <= DECM)
        return false;
    for (const Layer& L : L_) if (L.here && (!L.hca.uq || !L.hcm.uq)) return false;
    return true;
}

void Worker::hc_read_pf1(const HcW& w, int m, bool upd) {
    if (upd) k_hcd_pf1<true><<<dim3(HC * 2, (m + 31) / 32), 32 * (HCD_ROWS / 16), 0, st_>>>(w.fd.q, w.fd.s, R_, part_, inj_, hu_, m, hss_);
    else k_hcd_pf1<false><<<dim3(HC * 2, (m + 31) / 32), 32 * (HCD_ROWS / 16), 0, st_>>>(w.fd.q, w.fd.s, R_, part_, inj_, hu_, m, hss_);
    k_hc_mid_pf1<<<m, 352, 0, st_>>>(hu_, hss_, hh_pf_, rinv_pf_, inj_);
    // [q4pf-hcu1] FLASH_HCU1 = NT x 10 + MINB (default 22: 16-row stages, 2 blocks per SM, 2 row splits; 0: k_hcu_pf2)
    static const int hv = env_int("FLASH_HCU1", 22);
    static const int hy = env_int("FLASH_HCU_Y", hv ? hv % 10 : 1);
    const dim3 gu((HCU_TILES + 7) / 8, std::max(1, std::min(hy, (m + 31) / 32)));
    // [q4pf2-hcu3] k_hcu_pf3 (ldmatrix B, swizzled residual staging, staged 16-byte x / xh stores; bit-identical to
    // k_hcu_pf1): mb 4096 rows 584 -> 289 us. FLASH_HCU3=0: k_hcu_pf1 / pf2 as FLASH_HCU1 says
    static const bool h3 = env_int("FLASH_HCU3", 1) != 0;
    if (h3) {
        constexpr int sm3 = hcu3_smem<2, 2>();
        static_assert(sm3 <= 48 * 1024, "k_hcu_pf3: static launch without the dynamic shared-memory opt-in");
#ifdef QE_Q35
        k_hcu_pf3<2, 2, 2, true><<<dim3(HCU_TILES / 8, std::max(1, std::min(2, (m + 15) / 16))), 256, sm3, st_>>>(
            w.uq, w.us, hh_pf_, rinv_pf_, R_, w.norm, x_, xh_, m);
#else  // ([pfs-hcu3] review L1: Flash-Next's 20 k16 steps spill at 2 blocks / SM; same output)
        k_hcu_pf3<2, 2, 1, true><<<dim3(HCU_TILES / 8, std::max(1, std::min(2, (m + 15) / 16))), 256, sm3, st_>>>(
            w.uq, w.us, hh_pf_, rinv_pf_, R_, w.norm, x_, xh_, m);
#endif
    } else if (hv == 22) k_hcu_pf1<2, 2><<<gu, 256, 0, st_>>>(w.uq, w.us, hh_pf_, rinv_pf_, R_, w.norm, x_, xh_, m);
    else if (hv == 21) k_hcu_pf1<2, 1><<<gu, 256, 0, st_>>>(w.uq, w.us, hh_pf_, rinv_pf_, R_, w.norm, x_, xh_, m);
    else if (hv == 23) k_hcu_pf1<2, 3><<<gu, 256, 0, st_>>>(w.uq, w.us, hh_pf_, rinv_pf_, R_, w.norm, x_, xh_, m);
    else if (hv == 12) k_hcu_pf1<1, 2><<<gu, 256, 0, st_>>>(w.uq, w.us, hh_pf_, rinv_pf_, R_, w.norm, x_, xh_, m);
    else k_hcu_pf2<<<gu, 256, 0, st_>>>(w.uq, w.us, hh_pf_, rinv_pf_, R_, w.norm, x_, xh_, m);
    KCHK("hc pf1");
}

void Worker::trunk_batch_1r(int n, unsigned selmask) {
    static bool said = false;
    if (!said) { said = true; fprintf(stderr, "[flash] prefill: one-rank trunk (fused residual updates, whole-batch HC reads)\n"); }
    float* const Rb = R_;
    bf16* const plerb = pler_;
    float* const injb = inj_;
    float* const partb = part_;
    bf16* const xb = x_;
    __half* const xhb = xh_;
    int* const posd0 = posd_;
    const int nch = (n + PFM - 1) / PFM;
    ypend_ = false;
    // hu / ss start at zero (k_hc_mid_pf1 keeps them zero afterwards; other paths use them in between)
    CUDA_CHECK(cudaMemsetAsync(hu_, 0, (size_t)n * HC * HCD_ROWS * 4, st_));
    CUDA_CHECK(cudaMemsetAsync(hss_, 0, (size_t)n * HC * 4, st_));
    auto chunk = [&](int c) {  // per-chunk state of the mixer (positions, selection mask, row offsets)
        const int off = c * PFM;
        posd_ = cposd_ + 2 * c;
        curpos_ = posd_;
        sel_on_ = (selmask >> c) & 1;
        R_ = Rb + (size_t)off * RW;
        pler_ = plerb + (size_t)off * H;
        x_ = xb + (size_t)off * H;
        xh_ = xhb + (size_t)off * H;
        inj_ = injb + (size_t)off * HC;
        part_ = partb + (size_t)off * H;
    };
    auto whole = [&]() {
        R_ = Rb; pler_ = plerb; x_ = xb; xh_ = xhb; inj_ = injb; part_ = partb; posd_ = posd0; curpos_ = posd_;
    };
    // host-backed (cold) expert groups of layer li + 2 staged by the copy engine while li + 1 / li + 2 compute (as the
    // overlapped path)
    pfs_use_ = pfs_now_ && pf_;
    if (pfs_use_) {
        CUDA_CHECK(cudaEventRecord(pfs_used_[0], st_));
        CUDA_CHECK(cudaStreamWaitEvent(dst_, pfs_used_[0], 0));
        pfs_copy(p_.l0);
        if (p_.l0 + 1 < p_.l1) pfs_copy(p_.l0 + 1);
    }
    bool pend = false;  // part / inj hold an update not yet in R (the previous MoE)
    for (int li = p_.l0; li < p_.l1; li++) {
        Layer& L = L_[li];
        cp_wait(li);  // [q4cp] the previous batch's state / K / V of this layer (the other card)
        PCHK("cp_wait(layer)");
        if (li == PLE_LAYER) {  // the PLE gate reads and writes R: the update first
            if (pend) k_hc_write<<<n, 512, 0, st_>>>(Rb, injb, partb);
            PCHK("k_hc_write(PLE flush)");
            pend = false;
            for (int c = 0; c < nch; c++) {
                chunk(c);
                ple(L, 0, std::min(PFM, n - c * PFM), nullptr);
            }
            PCHK("ple(chunk)");
            whole();
        }
        hc_read_pf1(L.hca, n, pend);
        PCHK("hc_read_pf1(hca)");
        if (dfl_ || cpt_cap_) dfl_tap(li, n, 0, n);  // [q35-dflash-build] (x_ = the whole batch here)
        PCHK("dfl_tap(1r)");
        for (int c = 0; c < nch; c++) {
            chunk(c);
            const int mc = std::min(PFM, n - c * PFM);
            if (L.full) qsa(L, li, 0, mc);
            else gdn(L, li, 0, mc);
        }
        PCHK("qsa / gdn(1r chunk)");
        whole();
        cp_snap(li);  // [q35-d3-ckpt] this layer's state at the batch end (checkpoint batches only), before the push
        cp_push(li);  // [q4cp] this layer's state / K / V -> the other card
        PCHK("cp_snap / cp_push");
        hc_read_pf1(L.hcm, n, true);  // + the mixer's update
        PCHK("hc_read_pf1(hcm)");
        if (pfs_use_) CUDA_CHECK(cudaStreamWaitEvent(st_, pfs_cp_[li & 1], 0));
        moe(L, n);
        PCHK("moe(L, 1r)");
        if (pfs_use_ && li + 2 < p_.l1) {  // ring half li & 1 is free again: layer li + 2 goes there
            CUDA_CHECK(cudaEventRecord(pfs_used_[li & 1], st_));
            CUDA_CHECK(cudaStreamWaitEvent(dst_, pfs_used_[li & 1], 0));
            pfs_copy(li + 2);
        }
        pend = true;
    }
    if (pend) k_hc_write<<<n, 512, 0, st_>>>(Rb, injb, partb);
    PCHK("k_hc_write(1r final update)");
    KCHK("pf1 trunk");
    ypend_ = false;
    if (!mtpb_) cp_snap(LAYERS);  // [q35-d3-ckpt] no MTP block in this batch: its key tail as it is
    if (!p_.last()) return;  // pipeline stage before the last: Rb holds the rows for the next stage (pp_out_rows)
    R_ = Rb + (size_t)(n - 1) * RW;  // trunk head of the last row (as the overlapped path)
    hc_read(mixer_, 1, false);
    PCHK("hc_read(mixer, 1r head)");
    R_ = Rb;
    if (sampling_) head_sample(1, otok_);
    else head(1, otok_);
    PCHK("head_sample / head(1r head)");
    if (!mtpb_) return;
    // the MTP block as a 41st layer, as in the overlapped path (serial updates instead of the comm stream).
    // [q4pf-mtpkv] as the sequence-parallel path ([qfn-mtp-1row]): a batch that feeds no draft writes only the MTP K/V
    // + indexer keys (FLASH_MTPB_KV=0: the whole layer); the prompt's last batch does that for every row but the last
    // and runs the whole layer for the last row alone (mtp_core; FLASH_MTP_1ROW=0: the whole layer for every row)
    if (mtpb_last_) k_set_last_tok<<<1, 1, 0, st_>>>(mtok_, n, otok_);
    PCHK("k_set_last_tok(1r MTP)");
    static const bool kvo_on = env_int("FLASH_MTPB_KV", 1);
    static const bool one_on = env_int("FLASH_MTP_1ROW", 1);
    const bool one = kvo_on && one_on && mtpb_last_;
    const bool kvo = kvo_on && (!mtpb_last_ || one);
    const int nk = one ? n - 1 : n;
    cp_wait(LAYERS);  // [q4cp] the MTP layer's K / V of the previous batch
    PCHK("cp_wait(LAYERS)");
    for (int c = 0; c < nch; c++) {
        const int off = c * PFM, mc = std::min(PFM, nk - off);
        if (mc <= 0) continue;
        posd_ = cposd_ + 2 * c;
        curpos_ = posd_;
        sel_on_ = (selmask >> c) & 1;
        float* const Rc = Rb + (size_t)off * RW;
        k_mtp_prep<<<dim3(mc, HC + 1), 256, 0, st_>>>(embed_, mtok_ + off, Rc, mtp_pre_e_, mtp_pre_h_, mtp_en_, mtp_hn_);
        rows8(mtp_fce_, mtp_en_, H, mtp_fe_, H, mc, st_);
        rows8(mtp_fch_, mtp_hn_, H, mtp_fh_, H, mc * HC, st_);
        k_mtp_comb<<<mc, 512, 0, st_>>>(mtp_fe_, mtp_fh_, Rc);
        PCHK("k_mtp_prep / rows8(mtp) / k_mtp_comb(1r)");
        KCHK("mtp prep");
        R_ = Rc;
        inj_ = injb + (size_t)off * HC;
        part_ = partb + (size_t)off * H;
        ypend_ = false;
        hc_read(mtp_.hca, mc, true);
        PCHK("hc_read(mtp hca, 1r)");
        if (kvo) { qsa_kv(mtp_, mc); continue; }
        qsa(mtp_, -1, 0, mc);
        PCHK("qsa(mtp, 1r)");
        k_hc_write<<<mc, 512, 0, st_>>>(Rc, inj_, part_);
        PCHK("k_hc_write(mtp 1r)");
    }
    whole();
    if (!one) cp_snap(LAYERS);  // [q35-d3-ckpt] (before the push: the peer's next one overwrites the key tail)
    cp_push(LAYERS);  // [q4cp]
    PCHK("cp_snap / cp_push(LAYERS)");
    if (one) {  // the last row: the whole MTP layer for it alone (its trunk residual row is untouched above)
        ypend_ = false;
        const int cl = (n - 1) / PFM, coff = cl * PFM;
        int* const mpos0 = mposd_;
        float* const rs0 = Rsave_;
        k_setpos<<<1, 1, 0, st_>>>(mpos0, cposd_ + 2 * cl, n - 1 - coff);
        PCHK("k_setpos");
        posd_ = cposd_ + 2 * cl;
        sel_on_ = (selmask >> cl) & 1;
        Rsave_ = Rb + (size_t)(n - 1) * RW;
        mtp_core(1, false, mtok_ + n - 1, motok_, nullptr);
        PCHK("mtp_core(last row)");
        mposd_ = mpos0;
        Rsave_ = rs0;
        whole();
        ypend_ = false;
        cp_snap(LAYERS);  // [q35-d3-ckpt] the prompt's last batch: nobody pushes into it afterwards
        return;
    }
    if (kvo) {
        CUDA_CHECK(cudaMemsetAsync(motok_, 0xff, sizeof(int), st_));  // no draft from this batch
        ypend_ = false;
        return;
    }
    hc_read(mtp_.hcm, n, true);
    PCHK("hc_read(mtp hcm, 1r)");
    moe(mtp_, n);
    PCHK("moe(mtp, 1r)");
    k_hc_write<<<n, 512, 0, st_>>>(Rb, injb, partb);
    PCHK("k_hc_write(mtp 1r final)");
    ypend_ = false;
    k_copy_row<<<RW / 512, 512, 0, st_>>>(Rmin_, Rb, nullptr, n - 1);
    PCHK("k_copy_row(mtp 1r chain)");
    R_ = Rb + (size_t)(n - 1) * RW;
    hc_read(mtp_mixer_, 1, false);
    PCHK("hc_read(mtp_mixer, 1)");
    R_ = Rb;
    head(1, motok_, true);
    PCHK("head(mtp draft)");
}

// ---- [q4cp] context-parallel prefill: two one-card workers, batches alternating between the cards
struct CpEnt {
    const char* src;
    char* dst;
    long long unit;  // kind 0: bytes of the whole buffer; 1: bytes per position row; 2: bytes per complete IDX_R block
    int kind;
    long long cap;   // bytes of the source and the destination buffer (the push never goes past it)
};
// the layer's state after this batch -> the peer's same buffers (P2P stores), then the peer's flag = mine (dv[1])
__global__ void __launch_bounds__(512) k_cp_push(const CpEnt* __restrict__ e, int ne, const int* __restrict__ dv,
                                                 const int* __restrict__ rb, unsigned* __restrict__ ctr, unsigned* peer_flag,
                                                 unsigned* __restrict__ clip) {
    const int mine = dv[1];
    if (mine <= 0) return;  // (the prompt's last batch: nobody waits)
    const long long p0 = (long long)dv[2] + rb[0], n = dv[3];
    for (int k = 0; k < ne; k++) {
        long long off = 0, len = e[k].unit;
        if (e[k].kind == 1) { off = p0 * e[k].unit; len = n * e[k].unit; }
        else if (e[k].kind == 2) { const long long b0 = p0 / IDX_R, b1 = (p0 + n) / IDX_R; off = b0 * e[k].unit; len = (b1 - b0) * e[k].unit; }
        if (off + len > e[k].cap) {  // (a layout that does not hold these rows: counted, the host refuses the batch)
            if (blockIdx.x == 0 && threadIdx.x == 0) atomicAdd(clip, 1u);  // (review H2: its own counter)
            len = off < e[k].cap ? e[k].cap - off : 0;
        }
        const char* sp = e[k].src + off;
        char* dp = e[k].dst + off;
        if (((off | len | (long long)(uintptr_t)sp | (long long)(uintptr_t)dp) & 15) == 0) {
            const uint4* s4 = reinterpret_cast<const uint4*>(sp);
            uint4* d4 = reinterpret_cast<uint4*>(dp);
            for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < len / 16; i += (long long)gridDim.x * blockDim.x) d4[i] = __ldcg(s4 + i);
        } else {
            const unsigned* s1 = reinterpret_cast<const unsigned*>(sp);
            unsigned* d1 = reinterpret_cast<unsigned*>(dp);
            for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < len / 4; i += (long long)gridDim.x * blockDim.x) d1[i] = __ldcg(s1 + i);
        }
    }
    __threadfence_system();  // (every thread's stores ordered before the block's arrival; review L)
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        if (atomicAdd(ctr, 1u) == gridDim.x - 1) {
            *ctr = 0;
            __threadfence_system();
            qe_st_release_sys(peer_flag, (unsigned)mine);
        }
    }
}
// [q35-d3-ckpt] the layer's committed state -> this worker's state copy, when the batch asked for it (dv[5])
__global__ void __launch_bounds__(512) k_cp_snap(const CpEnt* __restrict__ e, int ne, const int* __restrict__ dv) {
    if (!dv[5]) return;
    for (int k = 0; k < ne; k++) {
        const uint4* s4 = reinterpret_cast<const uint4*>(e[k].src);
        uint4* d4 = reinterpret_cast<uint4*>(e[k].dst);
        for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < e[k].unit / 16; i += (long long)gridDim.x * blockDim.x) d4[i] = s4[i];
    }
}
__global__ void k_cp_wait(const unsigned* flag, const int* __restrict__ dv) {
    if (threadIdx.x != 0) return;
    const unsigned want = (unsigned)dv[0];
    if (!want) return;
    // (review M4: the watchdog traps a card whose peer never pushes, instead of a silent hang)
    for (unsigned ws_ = 0; (int)(qe_ld_acquire_sys(flag) - want) < 0;) { __nanosleep(100); QE_WD_POLL(ws_, kWdCpX, -1, want, qe_ld_acquire_sys(flag)); }
    __threadfence_system();
}

// [cp-host] the push without peer access: the same rows as k_cp_push, into this worker's host slots (slot start = the
// first pushed byte), their (first row, rows) into hdr, then this worker's host flag = mine (the peer waits on it)
__global__ void __launch_bounds__(512) k_cp_push_host(const CpEnt* __restrict__ e, int ne, const int* __restrict__ dv,
                                                      const int* __restrict__ rb, unsigned* __restrict__ ctr, unsigned* flag,
                                                      unsigned* __restrict__ clip, long long* hdr) {
    const int mine = dv[1];
    if (mine <= 0) return;
    const long long p0 = (long long)dv[2] + rb[0], n = dv[3];
    if (blockIdx.x == 0 && threadIdx.x == 0) { hdr[0] = p0; hdr[1] = n; }
    for (int k = 0; k < ne; k++) {
        long long off = 0, len = e[k].unit;
        if (e[k].kind == 1) { off = p0 * e[k].unit; len = n * e[k].unit; }
        else if (e[k].kind == 2) { const long long b0 = p0 / IDX_R, b1 = (p0 + n) / IDX_R; off = b0 * e[k].unit; len = (b1 - b0) * e[k].unit; }
        if (off + len > e[k].cap) {
            if (blockIdx.x == 0 && threadIdx.x == 0) atomicAdd(clip, 1u);
            len = off < e[k].cap ? e[k].cap - off : 0;
        }
        const char* sp = e[k].src + off;
        char* dp = e[k].dst;  // (the slot)
        if (((off | len | (long long)(uintptr_t)sp | (long long)(uintptr_t)dp) & 15) == 0) {
            const uint4* s4 = reinterpret_cast<const uint4*>(sp);
            uint4* d4 = reinterpret_cast<uint4*>(dp);
            for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < len / 16; i += (long long)gridDim.x * blockDim.x) d4[i] = __ldcg(s4 + i);
        } else {
            const unsigned* s1 = reinterpret_cast<const unsigned*>(sp);
            unsigned* d1 = reinterpret_cast<unsigned*>(dp);
            for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < len / 4; i += (long long)gridDim.x * blockDim.x) d1[i] = __ldcg(s1 + i);
        }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        if (atomicAdd(ctr, 1u) == gridDim.x - 1) {
            *ctr = 0;
            __threadfence_system();
            qe_st_release_sys(flag, (unsigned)mine);
        }
    }
}
// [cp-host] after k_cp_wait (same stream): the peer's slots of this layer -> this worker's buffers, at the rows the
// peer's header names (the peer pushed its batch's rows, not this worker's)
__global__ void __launch_bounds__(512) k_cp_pull(const CpEnt* __restrict__ e, int ne, const int* __restrict__ dv,
                                                 const long long* hdr) {
    if (!dv[0]) return;  // (no wait: nothing pushed for this batch)
    const long long p0 = ((volatile const long long*)hdr)[0], n = ((volatile const long long*)hdr)[1];  // (after k_cp_wait's acquire)
    for (int k = 0; k < ne; k++) {
        long long off = 0, len = e[k].unit;
        if (e[k].kind == 1) { off = p0 * e[k].unit; len = n * e[k].unit; }
        else if (e[k].kind == 2) { const long long b0 = p0 / IDX_R, b1 = (p0 + n) / IDX_R; off = b0 * e[k].unit; len = (b1 - b0) * e[k].unit; }
        if (off + len > e[k].cap) len = off < e[k].cap ? e[k].cap - off : 0;
        const char* sp = e[k].src;  // (the slot)
        char* dp = e[k].dst + off;
        if (((off | len | (long long)(uintptr_t)sp | (long long)(uintptr_t)dp) & 15) == 0) {
            const uint4* s4 = reinterpret_cast<const uint4*>(sp);
            uint4* d4 = reinterpret_cast<uint4*>(dp);
            for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < len / 16; i += (long long)gridDim.x * blockDim.x) d4[i] = __ldcv(s4 + i);
        } else {
            const unsigned* s1 = reinterpret_cast<const unsigned*>(sp);
            unsigned* d1 = reinterpret_cast<unsigned*>(dp);
            for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < len / 4; i += (long long)gridDim.x * blockDim.x) d1[i] = __ldcv(s1 + i);
        }
    }
}

void Worker::cp_link(Worker* peer) {
    CHECK(p_.ngpu == 1 && p_.first() && p_.last() && !kvs_ && peer, "flash: context-parallel prefill needs one-card workers without KV streaming");
    CUDA_CHECK(cudaSetDevice(dev_));
    if (peer->dev_ != dev_ && env_int("FLASH_CP_HOST", 1)) {  // [cp-host] no peer access: staged through host memory
        int a = 0, b = 0;
        if (cudaDeviceCanAccessPeer(&a, dev_, peer->dev_) != cudaSuccess || cudaDeviceCanAccessPeer(&b, peer->dev_, dev_) != cudaSuccess) {
            (void)cudaGetLastError();
            a = b = 0;
        }
        cph_ = !(a && b) || !env_int("QE_P2P", 1);
    }
    if (peer->dev_ != dev_ && !cph_) {
        const cudaError_t e = cudaDeviceEnablePeerAccess(peer->dev_, 0);
        if (e == cudaErrorPeerAccessAlreadyEnabled) (void)cudaGetLastError();
        else CUDA_CHECK(e);
    }
    cp_peer_ = peer;
    if (!cpflag_) {
        cpflag_ = (unsigned*)dalloc((LAYERS + 1) * 4);
        cpctr_ = (unsigned*)dalloc((LAYERS + 2) * 4);  // [LAYERS + 1]: pushes clipped at a buffer end
        CUDA_CHECK(cudaMemset(cpflag_, 0, (LAYERS + 1) * 4));
        CUDA_CHECK(cudaMemset(cpctr_, 0, (LAYERS + 2) * 4));
        cpdv_ = (int*)dalloc(8 * 4);
        CUDA_CHECK(cudaMemset(cpdv_, 0, 8 * 4));
        CUDA_CHECK(cudaHostAlloc((void**)&cpdh_, 8 * 4, cudaHostAllocDefault));
        memset(cpdh_, 0, 8 * 4);
        mkstream(&cpst_, cudaStreamNonBlocking, 0);
        qe_wd_stream(wdid_, dev_, (void*)cpst_);  // [wd-cp-id] (stream states in a crash / stall report)
        CUDA_CHECK(cudaEventCreateWithFlags(&cpev_, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&cpjn_, cudaEventDisableTiming));
    }
    if (cph_ && !cph_stage_) cp_host_stage();  // [cp-host]
}

void Worker::cp_begin(long long ctx_end) {
    CHECK(cp_peer_, "flash: cp_begin without cp_link");
    CUDA_CHECK(cudaSetDevice(dev_));
    std::vector<CpEnt> t;
    cp_table(t, cpoff_);
    if (cph_) {  // [cp-host] push into this worker's host slots; the pull table reads the peer's slots into own buffers
        CHECK(cph_slot_.size() == t.size() + 1 && cp_peer_->cph_slot_.size() == t.size() + 1 && cp_peer_->cph_stage_,
              "flash: context-parallel host staging does not match the table");
        std::vector<CpEnt> pull(t.size());
        for (size_t k = 0; k < t.size(); k++) {
            pull[k] = t[k];
            pull[k].src = cp_peer_->cph_stage_ + cp_peer_->cph_slot_[k];
            pull[k].dst = const_cast<char*>(t[k].src);
            t[k].dst = cph_stage_ + cph_slot_[k];
        }
        if (!cptab_pull_) CUDA_CHECK(cudaMalloc(&cptab_pull_, pull.size() * sizeof(CpEnt)));
        CUDA_CHECK(cudaStreamSynchronize(cpst_));
        CUDA_CHECK(cudaMemcpyAsync(cptab_pull_, pull.data(), pull.size() * sizeof(CpEnt), cudaMemcpyHostToDevice, st_));
        memset(cph_flag_, 0, (LAYERS + 1) * 4);
        CUDA_CHECK(cudaStreamSynchronize(st_));
    }
    for (const CpEnt& x : t) CHECK(x.src && x.dst, "flash: context-parallel table: a null buffer");
    // (review H1: one allocation for the worker's life: captured graphs hold its address; a later table must have the
    // same size, i.e. the same layers / buffers)
    if (!cptab_) { CUDA_CHECK(cudaMalloc(&cptab_, t.size() * sizeof(CpEnt))); cptab_n_ = t.size(); }
    CHECK(t.size() == cptab_n_, "flash: context-parallel table changed size (%zu vs %zu)", t.size(), cptab_n_);
    // (pf2c review L5: on this worker's streams, not the legacy stream / a device-wide sync: a TP rank's decode step queued
    // on the same card is not waited for)
    CUDA_CHECK(cudaStreamSynchronize(cpst_));
    if (ckst_) CUDA_CHECK(cudaStreamSynchronize(ckst_));
    CUDA_CHECK(cudaMemcpyAsync(cptab_, t.data(), t.size() * sizeof(CpEnt), cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaMemsetAsync(cpflag_, 0, (LAYERS + 1) * 4, st_));
    CUDA_CHECK(cudaMemsetAsync(cpctr_, 0, (LAYERS + 2) * 4, st_));
    // the KV rows of the whole prompt belong to the KV from now on (the peer writes rows this card has not reached)
    set_kv_top((int)((ctx_end + p_.period - 1) / p_.period));
    ec_tick((int)ctx_end, 1);
    CUDA_CHECK(cudaStreamSynchronize(st_));  // (t is host memory of this call: the copy has landed before it goes)
}

// the push table: this worker's buffers -> the peer's (same slot binding on both: slot 0 of a flash_run); off: the entry
// range of each layer ([LAYERS]: the MTP layer)
void Worker::cp_table(std::vector<CpEnt>& t, std::vector<int>& cpoff_) const {
    const int vl = p_.v1 - p_.v0, kl = p_.k1 - p_.k0;
    const int ch = 2 * kl * DK + vl * DV;
    t.clear();
    cpoff_.assign(LAYERS + 2, 0);
    auto full = [&](const Layer& a, const Layer& b) {
        const long long rk = (long long)(NKV * kv_hb()), rs = (long long)(NKV * 4 * kv_sf()), rows = std::min(rows_, cp_peer_->rows_);
        t.push_back({(const char*)a.kc, (char*)b.kc, rk, 1, rows * rk});
        t.push_back({(const char*)a.vc, (char*)b.vc, rk, 1, rows * rk});
        t.push_back({(const char*)a.ks, (char*)b.ks, rs, 1, rows * rs});
        t.push_back({(const char*)a.vs, (char*)b.vs, rs, 1, rows * rs});
        t.push_back({(const char*)a.ikb, (char*)b.ikb, (long long)IDX_HD * 2, 2, rows / IDX_R * IDX_HD * 2});
        t.push_back({(const char*)a.ik_tail, (char*)b.ik_tail, (long long)IDX_TAIL * IDX_HD * 4, 0, (long long)IDX_TAIL * IDX_HD * 4});
    };
    for (int li = 0; li < LAYERS; li++) {
        cpoff_[li] = (int)t.size();
        const Layer& a = L_[li];
        const Layer& b = cp_peer_->L_[li];
        if (a.full) full(a, b);
        else {
            t.push_back({(const char*)a.S, (char*)b.S, (long long)vl * DK * DV * 4, 0, (long long)vl * DK * DV * 4});
            t.push_back({(const char*)a.conv_hist, (char*)b.conv_hist, (long long)3 * ch * 4, 0, (long long)3 * ch * 4});
            t.push_back({(const char*)a.conv_pend, (char*)b.conv_pend, (long long)MAXP * ch * 4, 0, (long long)MAXP * ch * 4});
            t.push_back({(const char*)a.rec_pend, (char*)b.rec_pend, (long long)2 * MAXP * vl * DREC * 4, 0, (long long)2 * MAXP * vl * DREC * 4});
        }
        if (a.ple_hist) {
            t.push_back({(const char*)a.ple_hist, (char*)b.ple_hist, (long long)9 * RW * 4, 0, (long long)9 * RW * 4});
            t.push_back({(const char*)a.ple_pend, (char*)b.ple_pend, (long long)MAXP * RW * 4, 0, (long long)MAXP * RW * 4});
        }
    }
    cpoff_[LAYERS] = (int)t.size();
    if (has_mtp_ && mtp_.kc) full(mtp_, cp_peer_->mtp_);
    cpoff_[LAYERS + 1] = (int)t.size();
}

// [cp-host] the staging of this worker's pushes: one slot per table entry, as large as the entry's push of the biggest
// batch (whole buffer: kind 0; rows: kind 1; index blocks: kind 2), 256-byte aligned; pinned and mapped for both cards
void Worker::cp_host_stage() {
    std::vector<CpEnt> t;
    std::vector<int> off;
    cp_table(t, off);
    cph_rows_ = std::max(pfbn_, pfbn_base_) + PFM;
    cph_slot_.assign(t.size() + 1, 0);
    long long o = 0;
    for (size_t k = 0; k < t.size(); k++) {
        cph_slot_[k] = o;
        long long n = t[k].unit;
        if (t[k].kind == 1) n = (long long)cph_rows_ * t[k].unit;
        else if (t[k].kind == 2) n = ((long long)cph_rows_ / IDX_R + 2) * t[k].unit;
        n = std::min(n, t[k].cap);
        o += (n + 255) / 256 * 256;
    }
    cph_slot_[t.size()] = o;
    cph_bytes_ = (size_t)std::max<long long>(o, 256);
    const unsigned fl = cudaHostAllocMapped | cudaHostAllocPortable;
    CUDA_CHECK(cudaHostAlloc((void**)&cph_stage_, cph_bytes_, fl));
    CUDA_CHECK(cudaHostAlloc((void**)&cph_flag_, (LAYERS + 1) * 4, fl));
    CUDA_CHECK(cudaHostAlloc((void**)&cph_hdr_, (size_t)(LAYERS + 1) * 2 * sizeof(long long), fl));
    memset(cph_flag_, 0, (LAYERS + 1) * 4);
    memset(cph_hdr_, 0, (size_t)(LAYERS + 1) * 2 * sizeof(long long));
    if (p_.rank == 0)
        fprintf(stderr, "[flash] GPU%d D3 without peer access: pushes through %.1f MB of pinned host staging (%zu buffers, "
                "batches up to %d rows)\n", dev_, cph_bytes_ / 1e6, t.size(), cph_rows_);
}

void Worker::cp_gather(const std::vector<Worker*>& tp, int n, int base) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CHECK(p_.ngpu == 1 && !kvs_, "flash: cp_gather on a one-card worker");
    int sdev = dev_;  // [cp-host] the source card of the current TP rank (peer copies without peer access)
    auto cp2 = [&](void* d, size_t dp, const void* s, size_t sp, size_t w, size_t h) {
        if (!(w && h)) return;
        if (cph_ && sdev != dev_) {
            cudaMemcpy3DPeerParms q = {};
            q.srcPtr = make_cudaPitchedPtr(const_cast<void*>(s), sp, w, h);
            q.srcDevice = sdev;
            q.dstPtr = make_cudaPitchedPtr(d, dp, w, h);
            q.dstDevice = dev_;
            q.extent = make_cudaExtent(w, h, 1);
            CUDA_CHECK(cudaMemcpy3DPeerAsync(&q, st_));
        } else CUDA_CHECK(cudaMemcpy2DAsync(d, dp, s, sp, w, h, cudaMemcpyDefault, st_));
    };
    auto cp1 = [&](void* d, const void* s, size_t n) {
        if (cph_ && sdev != dev_) CUDA_CHECK(cudaMemcpyPeerAsync(d, dev_, s, sdev, n, st_));
        else CUDA_CHECK(cudaMemcpyAsync(d, s, n, cudaMemcpyDefault, st_));
    };
    const int chc = 2 * LNK * DK + LNV * DV;
    for (const Worker* t : tp) {
        sdev = t->dev_;
        const Plan& q = t->p_;
        const int per = q.period, own = q.own, own0 = q.own0, nper = (n + per - 1) / per;
        CHECK(!t->kvs_ && per % IDX_R == 0 && own0 % IDX_R == 0 && own % IDX_R == 0,  // (pf2c review L3: the ikb row math)
              "flash: cp_gather: TP layout not on index-block bounds / KV in RAM (period %d own0 %d own %d)", per, own0, own);
        const size_t rbase = (size_t)base * own;
        auto kv = [&](Layer& C, const Layer& T) {
            const size_t rk = (size_t)NKV * kv_hb(), rs = (size_t)NKV * 4 * kv_sf(), rb = (size_t)IDX_HD * 2;
            cp2(C.kc + own0 * rk, per * rk, T.kc + rbase * rk, own * rk, own * rk, nper);
            cp2(C.vc + own0 * rk, per * rk, T.vc + rbase * rk, own * rk, own * rk, nper);
            cp2((char*)C.ks + own0 * rs, per * rs, (const char*)T.ks + rbase * rs, own * rs, own * rs, nper);
            cp2((char*)C.vs + own0 * rs, per * rs, (const char*)T.vs + rbase * rs, own * rs, own * rs, nper);
            cp2((char*)C.ikb + own0 / IDX_R * rb, per / IDX_R * rb, (const char*)T.ikb + rbase / IDX_R * rb, own / IDX_R * rb, own / IDX_R * rb, nper);
            if (q.rank == 0) cp1(C.ik_tail, T.ik_tail, IDX_TAIL * IDX_HD * 4);
        };
        const int vl = q.v1 - q.v0, kl = q.k1 - q.k0, ch = 2 * kl * DK + vl * DV;
        for (int li = 0; li < LAYERS; li++) {
            Layer& C = L_[li];
            const Layer& T = t->L_[li];
            if (C.full) kv(C, T);
            else {
                cp1(C.S + (size_t)q.v0 * DK * DV, T.S, (size_t)vl * DK * DV * 4);
                cp2(C.conv_hist + q.k0 * DK, chc * 4, T.conv_hist, ch * 4, (size_t)kl * DK * 4, 3);
                cp2(C.conv_hist + LNK * DK + q.k0 * DK, chc * 4, T.conv_hist + kl * DK, ch * 4, (size_t)kl * DK * 4, 3);
                cp2(C.conv_hist + 2 * LNK * DK + q.v0 * DV, chc * 4, T.conv_hist + 2 * kl * DK, ch * 4, (size_t)vl * DV * 4, 3);
            }
            if (q.rank == 0 && C.ple_hist && T.ple_hist) cp1(C.ple_hist, T.ple_hist, (size_t)9 * RW * 4);
        }
        if (has_mtp_ && mtp_.kc && t->mtp_.kc) kv(mtp_, t->mtp_);
        if (q.rank == 0) cp1(stepc_, t->stepc_, 4);
    }
    CUDA_CHECK(cudaStreamSynchronize(st_));
}

// [cp-stall] (diagnostics, FLASH_CP_STALL_MS) host mode: the per-layer push flags this worker wrote (host memory, read
// without a device call) and the current batch's (want, mine, pos, rows)
void Worker::cp_stall_dump(const char* tag) {
    if (!cph_flag_ || !cpdh_) { fprintf(stderr, "[cp-stall] %s GPU%d: no host flags (peer mode)\n", tag, dev_); return; }
    std::string s;
    unsigned prev = 0xFFFFFFFFu;
    int from = 0;
    for (int l = 0; l <= LAYERS; l++) {  // runs of equal values: "layers a-b = v"
        const unsigned v = ((volatile unsigned*)cph_flag_)[l];
        if (l > 0 && v != prev) { s += " " + std::to_string(from) + "-" + std::to_string(l - 1) + "=" + std::to_string(prev); from = l; }
        prev = v;
    }
    s += " " + std::to_string(from) + "-" + std::to_string(LAYERS) + "=" + std::to_string(prev);
    fprintf(stderr, "[cp-stall] %s GPU%d: batch want %d mine %d rows [%d, +%d); host enqueued up to wait L%d / push L%d; pushed flags per layer:%s\n", tag, dev_,
            ((volatile int*)cpdh_)[0], ((volatile int*)cpdh_)[1], ((volatile int*)cpdh_)[2], ((volatile int*)cpdh_)[3], cp_hw_.load(), cp_hp_.load(), s.c_str());
}

unsigned Worker::cp_clipped() {
    CUDA_CHECK(cudaSetDevice(dev_));
    unsigned v = 0;
    CUDA_CHECK(cudaMemcpy(&v, cpctr_ + LAYERS + 1, 4, cudaMemcpyDeviceToHost));
    return v;
}

unsigned Worker::cp_step() {
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    unsigned v = 0;
    CUDA_CHECK(cudaMemcpy(&v, stepc_, 4, cudaMemcpyDeviceToHost));
    return v;
}

void Worker::cp_handover(const Worker* c, int np, int base, int from) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CHECK(c && c->p_.ngpu == 1 && !kvs_ && !c->kvs_, "flash: hand-over from a context-parallel worker");
    const int per = p_.period, own = p_.own, own0 = p_.own0;
    CHECK(per % IDX_R == 0 && own0 % IDX_R == 0 && own % IDX_R == 0,  // (pf2c review L3: the ikb row math)
          "flash: cp_handover: TP layout not on index-block bounds (period %d own0 %d own %d)", per, own0, own);
    // periods [p0, p1) cover the rows [from, np) (whole periods: the rows past np are rewritten later anyway)
    const int p0 = from / per, nper = (np + per - 1) / per - p0;
    const size_t rbase = (size_t)base * own + (size_t)p0 * own;  // the slot region's first row + the skipped periods
    // [cp-host] across cards without peer access a default copy fails under WDDM (invalid argument): peer copies,
    // which the driver stages through host memory
    const int sdev = c->dev_;
    const bool xdev = sdev != dev_ && (cph_ || c->cph_);
    auto cp2 = [&](void* d, size_t dp, const void* s, size_t sp, size_t w, size_t h) {
        if (!(w && h)) return;
        if (xdev) {
            cudaMemcpy3DPeerParms q = {};
            q.srcPtr = make_cudaPitchedPtr(const_cast<void*>(s), sp, w, h);
            q.srcDevice = sdev;
            q.dstPtr = make_cudaPitchedPtr(d, dp, w, h);
            q.dstDevice = dev_;
            q.extent = make_cudaExtent(w, h, 1);
            CUDA_CHECK(cudaMemcpy3DPeerAsync(&q, st_));
        } else CUDA_CHECK(cudaMemcpy2DAsync(d, dp, s, sp, w, h, cudaMemcpyDefault, st_));
    };
    auto cp1 = [&](void* d, const void* s, size_t n) {
        if (xdev) CUDA_CHECK(cudaMemcpyPeerAsync(d, dev_, s, sdev, n, st_));
        else CUDA_CHECK(cudaMemcpyAsync(d, s, n, cudaMemcpyDefault, st_));
    };
    auto kv = [&](Layer& T, const Layer& S) {
        const size_t rk = (size_t)NKV * kv_hb(), rs = (size_t)NKV * 4 * kv_sf();
        const size_t c0 = (size_t)p0 * per + own0;  // first source row
        cp2(T.kc + rbase * rk, own * rk, S.kc + c0 * rk, per * rk, own * rk, nper);
        cp2(T.vc + rbase * rk, own * rk, S.vc + c0 * rk, per * rk, own * rk, nper);
        cp2((char*)T.ks + rbase * rs, own * rs, (const char*)S.ks + c0 * rs, per * rs, own * rs, nper);
        cp2((char*)T.vs + rbase * rs, own * rs, (const char*)S.vs + c0 * rs, per * rs, own * rs, nper);
        const size_t rb = (size_t)IDX_HD * 2;
        cp2((char*)T.ikb + rbase / IDX_R * rb, own / IDX_R * rb, (const char*)S.ikb + c0 / IDX_R * rb, per / IDX_R * rb, own / IDX_R * rb, nper);
        cp1(T.ik_tail, S.ik_tail, IDX_TAIL * IDX_HD * 4);
    };
    const int vl = p_.v1 - p_.v0, kl = p_.k1 - p_.k0;
    const int ch = 2 * kl * DK + vl * DV, chc = 2 * LNK * DK + LNV * DV;
    for (int li = 0; li < LAYERS; li++) {
        Layer& T = L_[li];
        const Layer& S = c->L_[li];
        if (!T.here) continue;
        if (T.full) kv(T, S);
        else {
            cp1(T.S, S.S + (size_t)p_.v0 * DK * DV, (size_t)vl * DK * DV * 4);
            cp2(T.conv_hist, ch * 4, S.conv_hist + p_.k0 * DK, chc * 4, (size_t)kl * DK * 4, 3);
            cp2(T.conv_hist + kl * DK, ch * 4, S.conv_hist + LNK * DK + p_.k0 * DK, chc * 4, (size_t)kl * DK * 4, 3);
            cp2(T.conv_hist + 2 * kl * DK, ch * 4, S.conv_hist + 2 * LNK * DK + p_.v0 * DV, chc * 4, (size_t)vl * DV * 4, 3);
        }
        if (T.ple_hist && S.ple_hist) cp1(T.ple_hist, S.ple_hist, (size_t)9 * RW * 4);
    }
    if (has_mtp_ && mtp_.kc && c->mtp_.kc) kv(mtp_, c->mtp_);
    cp1(stepc_, c->stepc_, 4);
    if (Rmin_ && c->Rmin_) cp1(Rmin_, c->Rmin_, (size_t)RW * 4);
    CUDA_CHECK(cudaStreamSynchronize(st_));
}

bool Worker::cp_snap_init() {
    if (snap_) return true;
    CHECK(cp_peer_ && p_.ngpu == 1, "flash: cp_snap_init on a worker without cp_link");
    CUDA_CHECK(cudaSetDevice(dev_));
    const int chc = 2 * LNK * DK + LNV * DV;
    so_s_.assign(LAYERS + 1, -1); so_c_.assign(LAYERS + 1, -1); so_p_.assign(LAYERS + 1, -1); so_i_.assign(LAYERS + 1, -1);
    struct Ent { long long off, n; const void* src; };
    std::vector<Ent> ents;
    std::vector<int> off(LAYERS + 2, 0);
    long long tot = 0;
    auto add = [&](std::vector<long long>& so, int li, const void* src, long long n) { so[li] = tot; ents.push_back({tot, n, src}); tot += (n + 255) / 256 * 256; };
    for (int li = 0; li <= LAYERS; li++) {  // (ws_state / pieces_of order and conditions)
        off[li] = (int)ents.size();
        if (li == LAYERS && !has_mtp_) continue;
        const Layer& L = li < LAYERS ? L_[li] : mtp_;
        if (L.S) {
            add(so_s_, li, L.S, (long long)LNV * DK * DV * 4);
            add(so_c_, li, L.conv_hist, (long long)3 * chc * 4);
        }
        if (L.ple_hist) add(so_p_, li, L.ple_hist, (long long)9 * RW * 4);
        if (L.ik_tail) add(so_i_, li, L.ik_tail, (long long)IDX_TAIL * IDX_HD * 4);
    }
    off[LAYERS + 1] = (int)ents.size();
    // (review L6: through dalloc_try, so the copy counts in the worker's memory / allocation tracking)
    void* buf = dalloc_try((size_t)tot);
    if (!buf) return false;
    std::vector<CpEnt> t;
    for (const Ent& x : ents) {
        CHECK(x.src && x.n % 16 == 0, "flash: state copy entry");
        t.push_back({(const char*)x.src, (char*)buf + x.off, x.n, 0, x.n});
    }
    const size_t tabn = std::max<size_t>(1, t.size()) * sizeof(CpEnt);
    void* tab = dalloc_try(tabn);
    snap_ = (char*)buf;
    snap_n_ = (size_t)tot;
    if (!tab) { cp_snap_free(); return false; }
    // [scale-s16] (round 2 review H1) the fp16 staging of a checkpoint's S slice (cp_ck_out runs on the checkpoint
    // thread: no allocation there)
    if (state16_env()) {
        ck16_ = (__half*)dalloc_try((size_t)LNV * DK * DV * 2);
        if (!ck16_) { cp_snap_free(); return false; }
    }
    CUDA_CHECK(cudaMemcpy(tab, t.data(), t.size() * sizeof(CpEnt), cudaMemcpyHostToDevice));
    if (!ckst_) CUDA_CHECK(cudaStreamCreateWithFlags(&ckst_, cudaStreamNonBlocking));
    snapoff_ = off;
    snaptab_ = tab;
    snaptab_n_ = tabn;
    return true;
}

void Worker::cp_snap_free() {
    if (!snap_) return;
    CUDA_CHECK(cudaSetDevice(dev_));
    cp_ck_sync();
    auto fr = [&](void* p, size_t n) {  // (a dalloc_try buffer: out of the tracking too)
        if (!p) return;
        CUDA_CHECK(cudaFree(p));
        for (size_t i = 0; i < allocs_.size(); i++)
            if (allocs_[i].first == p) { allocs_.erase(allocs_.begin() + i); wbytes_ -= n; break; }
    };
    fr(snap_, snap_n_);
    fr(snaptab_, snaptab_n_);
    fr(ck16_, (size_t)LNV * DK * DV * 2);  // ([scale-s16] review r2 H1)
    ck16_ = nullptr;
    snap_ = nullptr;
    snaptab_ = nullptr;
    snap_n_ = snaptab_n_ = 0;
    if (ckst_) { CUDA_CHECK(cudaStreamDestroy(ckst_)); ckst_ = nullptr; }  // (review N3)
}

// one early-exit node per layer in every C batch graph (also in batches without a checkpoint: the copy has to come before
// each layer's push, so one kernel per batch cannot do it; review N1)
void Worker::cp_snap(int li) {
    if (!snap_ || !cp_peer_) return;
    const int e0 = snapoff_[li], e1 = snapoff_[li + 1];
    if (e1 <= e0) return;
    k_cp_snap<<<48, 512, 0, st_>>>(reinterpret_cast<const CpEnt*>(snaptab_) + e0, e1 - e0, cpdv_);
    KCHK("k_cp_snap");
}

// [scale-s16] fp32 -> fp16 (saturated, to nearest) for the D3 checkpoint blobs of fp16 slot state
__global__ void k_ck_s16(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        dst[i] = __float2half_rn(s16_sat(src[i]));
}
size_t Worker::cp_ck_out(const Worker* t, char* dst, size_t cap) {
    CHECK(snap_, "flash: cp_ck_out without a state copy");
    CUDA_CHECK(cudaSetDevice(dev_));
    const Plan& q = t->p_;
    const int vl = q.v1 - q.v0, kl = q.k1 - q.k0, ch = 2 * kl * DK + vl * DV, chc = 2 * LNK * DK + LNV * DV;
    size_t o = 0;
    auto cp = [&](const char* src, size_t n) {
        CHECK(o + n <= cap, "flash: D3 checkpoint past its blob (%zu + %zu > %zu)", o, n, cap);
        CUDA_CHECK(cudaMemcpyAsync(dst + o, src, n, cudaMemcpyDeviceToHost, ckst_));
        o += n;
    };
    for (int li = 0; li <= LAYERS; li++) {  // (TP rank t's pieces_of order, pend = false)
        if (li == LAYERS && !t->has_mtp_) break;
        const Layer& T = li < LAYERS ? t->L_[li] : t->mtp_;
        if (T.S) {
            CHECK(so_s_[li] >= 0, "flash: D3 checkpoint: layer %d has no DeltaNet state copy", li);
            if (!t->slots_.empty() && t->slots_[0].s16) {  // [scale-s16] the TP rank's slot pieces hold S as fp16
                const size_t nS = (size_t)vl * DK * DV;
                CHECK(ck16_, "flash: D3 checkpoint of fp16 slot state without its staging buffer");  // (cp_snap_init)
                CHECK(o + nS * 2 <= cap, "flash: D3 checkpoint past its blob (%zu + %zu > %zu)", o, nS * 2, cap);
                k_ck_s16<<<256, 256, 0, ckst_>>>(reinterpret_cast<const float*>(snap_ + so_s_[li]) + (size_t)q.v0 * DK * DV, ck16_, nS);
                CUDA_CHECK(cudaMemcpyAsync(dst + o, ck16_, nS * 2, cudaMemcpyDeviceToHost, ckst_));
                o += nS * 2;
            } else
            cp(snap_ + so_s_[li] + (size_t)q.v0 * DK * DV * 4, (size_t)vl * DK * DV * 4);
            CHECK(o + (size_t)3 * ch * 4 <= cap, "flash: D3 checkpoint past its blob");
            const char* c = snap_ + so_c_[li];
            auto c2 = [&](size_t doff, size_t soff, size_t w) {
                CUDA_CHECK(cudaMemcpy2DAsync(dst + o + doff, (size_t)ch * 4, c + soff, (size_t)chc * 4, w, 3, cudaMemcpyDeviceToHost, ckst_));
            };
            c2(0, (size_t)q.k0 * DK * 4, (size_t)kl * DK * 4);
            c2((size_t)kl * DK * 4, (size_t)(LNK * DK + q.k0 * DK) * 4, (size_t)kl * DK * 4);
            c2((size_t)2 * kl * DK * 4, (size_t)(2 * LNK * DK + q.v0 * DV) * 4, (size_t)vl * DV * 4);
            o += (size_t)3 * ch * 4;
        }
        if (T.ple_hist) {
            CHECK(so_p_[li] >= 0, "flash: D3 checkpoint: layer %d has no PLE history copy", li);
            cp(snap_ + so_p_[li], (size_t)9 * RW * 4);
        }
        if (T.ik_tail) {
            CHECK(so_i_[li] >= 0, "flash: D3 checkpoint: layer %d has no key tail copy", li);
            cp(snap_ + so_i_[li], (size_t)IDX_TAIL * IDX_HD * 4);
        }
    }
    return o;
}

void Worker::cp_ck_sync() {
    if (!ckst_) return;
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaStreamSynchronize(ckst_));
}

void Worker::cp_next(int want, int mine, int pos, int n, unsigned step, bool snap) {
    CHECK(cp_peer_ && (long long)pos + n <= std::min(rows_, cp_peer_->rows_),
          "flash: context-parallel batch [%d, %d) past the KV rows (%d / %d)", pos, pos + n, rows_, cp_peer_ ? cp_peer_->rows_ : 0);
    CHECK(!cph_ || n <= cph_rows_, "flash: context-parallel batch of %d rows past the host staging (%d)", n, cph_rows_);  // [cp-host]
    cpdh_[0] = want; cpdh_[1] = mine; cpdh_[2] = pos; cpdh_[3] = n;
    cpdh_[4] = (int)step;
    if (snap) {
        CHECK(snap_, "flash: a context-parallel checkpoint batch without a state copy");
        cp_ck_sync();  // (the previous checkpoint's copies out of the state copy first)
    }
    cpdh_[5] = snap ? 1 : 0;
    cp_set_ = true;
}

// [cp-pace] (see cp_wait) WDDM: work enqueued by this thread may still sit in the user-mode command buffer: submit it
// first (cudaStreamQuery flushes), else the peer waits for a push that was never sent. Bounded by the collective budget
void Worker::cp_pace_wait(int li, unsigned want) {
    volatile const unsigned* f = cp_peer_->cph_flag_ + li;
    if ((int)(*f - want) >= 0) return;
    (void)cudaStreamQuery(cpst_);
    (void)cudaStreamQuery(st_);
    if (dst_) (void)cudaStreamQuery(dst_);
    const auto t0 = std::chrono::steady_clock::now();
    const int budget = std::max(1000, qe_wd_budget_ms() > 0 ? qe_wd_budget_ms() : 20000);
    for (int i = 0; (int)(*f - want) < 0; i++) {
        std::this_thread::yield();
        if ((i & 1023) == 1023 && std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() > budget)
            CHECK(false, "flash: D3 host-paced wait: the peer's push of layer %d (want %u, seen %u) did not arrive in %d ms", li, want, *f, budget);
    }
}

void Worker::cp_wait(int li) {
    if (!cp_peer_) return;
    cp_hw_.store(li, std::memory_order_relaxed);
    if (cph_) {  // [cp-host] the peer's host flag, then its slots of this layer into own buffers
        // [cp-pace] host-paced: nothing of this layer is enqueued before the peer's push of it has landed (the host
        // reads the flag), so no queue of this card ever holds a wait on the other card (k_cp_wait stays as the check)
        const int want = cpdh_[0];
        if (want > 0 && g_cp_pace.load(std::memory_order_relaxed)) cp_pace_wait(li, (unsigned)want);
        k_cp_wait<<<1, 32, 0, st_>>>(cp_peer_->cph_flag_ + li, cpdv_);
        KCHK("k_cp_wait");
        const int e0 = cpoff_[li], e1 = cpoff_[li + 1];
        if (e1 <= e0) return;
        static const int nb = env_int("FLASH_CP_BLOCKS", 16);
        k_cp_pull<<<nb, 512, 0, st_>>>(reinterpret_cast<const CpEnt*>(cptab_pull_) + e0, e1 - e0, cpdv_, cp_peer_->cph_hdr_ + 2 * li);
        KCHK("k_cp_pull");
        return;
    }
    k_cp_wait<<<1, 32, 0, st_>>>(cpflag_ + li, cpdv_);
    KCHK("k_cp_wait");
}

void Worker::cp_push(int li) {
    if (!cp_peer_) return;
    cp_hp_.store(li, std::memory_order_relaxed);
    const int e0 = cpoff_[li], e1 = cpoff_[li + 1];
    if (e1 <= e0) return;
    static const int nb = env_int("FLASH_CP_BLOCKS", 16);
    CUDA_CHECK(cudaEventRecord(cpev_, st_));
    CUDA_CHECK(cudaStreamWaitEvent(cpst_, cpev_, 0));
    if (cph_)  // [cp-host] into own host slots, own host flag
        k_cp_push_host<<<nb, 512, 0, cpst_>>>(reinterpret_cast<const CpEnt*>(cptab_) + e0, e1 - e0, cpdv_, rbcur_, cpctr_ + li, cph_flag_ + li, cpctr_ + LAYERS + 1, cph_hdr_ + 2 * li);
    else
        k_cp_push<<<nb, 512, 0, cpst_>>>(reinterpret_cast<const CpEnt*>(cptab_) + e0, e1 - e0, cpdv_, rbcur_, cpctr_ + li, cp_peer_->cpflag_ + li, cpctr_ + LAYERS + 1);
    KCHK("k_cp_push");
}

// y (the all-reduced mixer / MoE sums before the residual update) is an accumulator: allreduce_add adds into it and its
// consumer (k_hc_write, the fused HC read) clears the rows it used, so it must be zero wherever a collective adds into
// it. Rows past pfbn_base_ are expert cache slots between big batches (bt_regs_), i.e. arbitrary bytes when a big batch
// takes them: those rows of y are cleared at the start of every big batch (inside its graph). Without this, a chunk whose
// all-reduce takes the generic path (allreduce_add into y + k_hc_write: a last chunk of < 3 x ngpu rows, or FLASH_AROV=0)
// added the sums to expert weights: NaN / garbage residual rows from that layer on (a server garble seen in testing: batches end at
// the checkpoints, e.g. [20986, 24576) = 3590 rows, last chunk 6 rows; flash_run never cut there).
static const bool g_lchk = env_int("FLASH_LEND_CHECK", 0) != 0;  // debug: lend_audit / lend_use
// FLASH_LEND_CHECK=1 (debug, once per card at the first prefill batch): every expert-cache slot (memory lent by the
// big-batch buffers' tails, the staging-ring extension, the K / V and indexer-key arrays' tails) against every buffer
// that is written while that memory is lent: all device allocations (those with lent parts reduced to their own
// part) and the sub-buffers carved out of them. Any overlap is logged with both owners. lend_use() then checks the
// run-time writes of the shared scratch (row GEMM workspace, MoE activations, pipeline slot 1) against the slots that
// hold a group at that moment.
void Worker::lend_audit() {
    if (!g_lchk || lend_done_) return;
    lend_done_ = true;
    struct Reg { uintptr_t a; size_t n; std::string what; };
    std::vector<Reg> regs;
    for (size_t i = 0; i < allocs_.size(); i++) {
        const uintptr_t a = (uintptr_t)allocs_[i].first;
        size_t n = allocs_[i].second;
        bool lend = false;
        for (auto& [la, own] : lend_own_) if (la == a) { n = std::min(n, own); lend = true; }
        if (n) regs.push_back({a, n, std::string(lend ? "own part of lending allocation #" : "allocation #") + std::to_string(i) +
                                         " (" + std::to_string(allocs_[i].second) + " B)"});
    }
    for (auto& [a, n, w] : lend_sub_) regs.push_back({a, n, w});
    lend_slots_.clear();
    long long nbt = 0, nkv = 0, nik = 0, nfx = 0, bad = 0;
    for (size_t i = 0; i < ec_slots_.size(); i++) {
        const EcSlot& sl = ec_slots_[i];
        if (sl.fx && !sl.live) continue;  // ([q4-i59] its piece given back: no memory)
        (sl.bt ? nbt : sl.fx ? nfx : sl.ik ? nik : nkv)++;
        lend_slots_.push_back({(uintptr_t)sl.addr, (int)i});
        const uintptr_t a = (uintptr_t)sl.addr, b = a + GRP_BYTES;
        for (const Reg& r : regs)
            if (a < r.a + r.n && b > r.a && bad++ < 12)
                fprintf(stderr, "[lendcheck] rank %d OVERLAP: %s slot %zu [%p, +%zu) with %s [%p, +%zu)\n", p_.rank,
                        sl.bt ? "bt" : sl.ss >= 0 ? "slot-state" : sl.fx ? "freed-VRAM" : sl.ik ? "indexer-key" : "KV-tail", i, (void*)a, (size_t)GRP_BYTES, r.what.c_str(), (void*)r.a, r.n);
    }
    // the bt regions themselves must not overlap own regions (slots are 256-aligned inside them)
    for (auto& [base, len] : bt_regs_)
        for (const Reg& r : regs)
            if ((uintptr_t)base < r.a + r.n && (uintptr_t)base + len > r.a && bad++ < 24)
                fprintf(stderr, "[lendcheck] rank %d OVERLAP: bt region [%p, +%zu) with %s [%p, +%zu)\n", p_.rank, (void*)base, len,
                        r.what.c_str(), (void*)r.a, r.n);
    std::sort(lend_slots_.begin(), lend_slots_.end());
    fprintf(stderr, "[lendcheck] rank %d: %zu slots (bt %lld, KV tail %lld, indexer keys %lld, freed VRAM %lld), %zu own regions, %zu sub-buffers: %lld overlaps\n",
            p_.rank, ec_slots_.size(), nbt, nkv, nik, nfx, regs.size(), lend_sub_.size(), bad);
}

void Worker::lend_use(const void* p, size_t bytes, const char* what) {
    if (!g_lchk || lend_slots_.empty() || !bytes) return;
    static thread_local int nrep = 0;
    const uintptr_t a = (uintptr_t)p, b = a + bytes;
    auto it = std::lower_bound(lend_slots_.begin(), lend_slots_.end(), std::make_pair(a >= GRP_BYTES ? a - GRP_BYTES + 1 : 0, -1));
    for (; it != lend_slots_.end() && it->first < b; ++it) {
        const EcSlot& sl = ec_slots_[it->second];
        if (sl.ci < 0 || (sl.bt && bt_taken_)) continue;  // empty, or taken back for this big batch
        if (it->first + GRP_BYTES > a && nrep++ < 12)
            fprintf(stderr, "[lendcheck] rank %d WRITE into a lent slot: %s [%p, +%zu) hits %s slot %d (group %d) at %p\n", p_.rank, what,
                    p, bytes, sl.bt ? "bt" : sl.ss >= 0 ? "slot-state" : sl.fx ? "freed-VRAM" : sl.ik ? "indexer-key" : "KV-tail", it->second, sl.ci, (void*)it->first);
    }
}

void Worker::bt_clear_y(int n) {
    if (n > bt_own_) CUDA_CHECK(cudaMemsetAsync(y_ + (size_t)bt_own_ * H, 0, (size_t)(n - bt_own_) * H * 4, st_));
}

// [qfn-pf-carve] prefill passes run with the context preference "prefer shared" (restored to the driver default when
// the call returns), so the pass's compute and comm kernels share one SM configuration while decode never sees it
// (device-wide it cost c=8 +1.7 %: the grouped decode MoE kernels live on L1). Eager prefill launches (the staging skip
// runs batches eagerly) take it at launch; prefill graphs also carry it per kernel node (graph_carve). FLASH_PF_CACHEPREF=0: off.
// (Not on prefill() / prefill_mtp / prefill_batch_mtp eager runs; their graphs do get the node carveout: review L3.)
struct PfCachePref {
    // review M1 / L1 / L2: counted per device (overlapping users on a card do not undo each other), restores the value it
    // replaced, skipped where another engine decodes on the same card meanwhile (pipeline stage workers of
    // FLASH_PAR=pp_prefill, several workers per card); clears only the error of its own failed call
    static std::atomic<int>* cnt() { static std::atomic<int> c[64]; return c; }
    static cudaFuncCache* prev() { static cudaFuncCache p[64]; return p; }
    static std::mutex& mu() { static std::mutex m; return m; }
    int dev = -1;
    PfCachePref(int d, bool shared_card) {
        static const bool e = env_int("FLASH_PF_CACHEPREF", 1) != 0;
        if (!e || shared_card || d < 0 || d >= 64) return;
        std::lock_guard<std::mutex> lk(mu());
        if (cnt()[d].load() == 0) {
            cudaFuncCache was = cudaFuncCachePreferNone;
            if (cudaDeviceGetCacheConfig(&was) != cudaSuccess || cudaDeviceSetCacheConfig(cudaFuncCachePreferShared) != cudaSuccess) {
                (void)cudaGetLastError();
                return;
            }
            prev()[d] = was;
        }
        cnt()[d]++;
        dev = d;
    }
    ~PfCachePref() {
        if (dev < 0) return;
        std::lock_guard<std::mutex> lk(mu());
        if (--cnt()[dev] == 0 && cudaDeviceSetCacheConfig(prev()[dev]) != cudaSuccess) (void)cudaGetLastError();
    }
};

// the position from which prefill rows attend one by one (k_qsa_dec / k_qsa_rowt) instead of k_qsa_pfsel; FLASH_PFSEL_MAX
// overrides. [q4pf-rowt-all] Qwen4 build: 0 (k_qsa_rowt from the first selection on: k_qsa_pfsel runs 4 warps per SM
// there, 10K 1.205 -> 1.156 s); Flash-Next: kPfselMax
long long Worker::pfsel_max() {
#ifdef QE_Q35
    constexpr long long d = 0;
#else
    constexpr long long d = kPfselMax;
#endif
    static const long long v = env_set("FLASH_PFSEL_MAX") ? (long long)env_double("FLASH_PFSEL_MAX", (double)d) : d;
    return v;
}

void Worker::prefill_batch(const int* tokens, int pos, int n, const bf16* ple_rows, int* out, const int* mtp_toks, bool last,
                           int* draft, bool ple_pinned) {
    tp_stamp();  // [q4cp-smres] (a TP prefill batch counts as TP work)
    qe_wd_crumb(wdid_, dev_, "prefill batch (pos, rows)", pos, n);
    CUDA_CHECK(cudaSetDevice(dev_));
    auto peek = [&](const char* boundary) {
        if (g_kchk) pf_peek(p_.stage, p_.rank, -1, boundary);
    };
    peek("prefill_batch entry");
    PfCachePref pcp(dev_, p_.pp() || card_workers_ > 1);
    CHECK(n >= 1 && n <= pfbn_, "flash prefill_batch n=%d", n);
    ht_fin_ = 0;  // (FLASH_HOSTT: the next step's GPU-idle phase would span this prefill: no sample, qfn_redund review L5)
    CHECK(pos + n <= max_ctx_, "flash: context %d > %d", pos + n, max_ctx_);
    const bool staged = pfs_ring_ && n >= pfs_min_rows() && (n + PFM - 1) / PFM > 1 && (!dt_ || dt_stage_on());
    pfs_now_ = staged;  // (before bt_want_: the staged predicate picks the borrow policy; recomputed below, same value)
    bt_want_ = prefill_borrow_tails(n, pfbn_base_, staged, pfs_ext_lent_) || lend_take(n);
    al_want_ = n > pfbn_mid_;
    CHECK(!bt_want_ || ec_on_ || !ec_n_, "flash: big batch without the expert cache");
    CHECK(!al_want_ || al_room(pos + ctx_off_ + n), "flash: batch of %d rows on the KV tails at context %lld (pf_batch())", n, (long long)(pos + ctx_off_ + n));
    static const bool pft_host = env_int("FLASH_PFT_HOST", 0);  // debug: host phases
    const double th0 = pft_host ? now_s() : 0.0;
    peek("before ec_tick");
    ec_tick(pos + n, 1);
    peek("after ec_tick");
    const double th1 = pft_host ? now_s() : 0.0;
    bt_want_ = al_want_ = false;  // (the next tick gives the tails back to the cache unless it is another big batch)
    // cold groups staged by the copy engine for batches of >= FLASH_PF_STAGE_MIN rows (default kPfStageMin; short ones
    // read only the groups they touch, zero-copy)
    pfs_now_ = pfs_ring_ && n >= pfs_min_rows() && (n + PFM - 1) / PFM > 1 && (!dt_ || dt_stage_on());
    pfs_kv_snap();
    // the ring extension: always (own memory) or while the cache has given its slots back (a big batch; the graph key
    // has n, so a replay always sees the same choice)
    pfs_full_ = pfs_ext_ ? (!pfs_ext_lent_ || bt_taken_) : true;
    if (!pfs_plan() && dt_) pfs_now_ = false;  // ([disk-tier-r5] disk mode stages only by the plan)
    xs_now_ = dt_xstage_now(n);  // [disk-tier-r5b] (after pfs_now_ and pfs_full_: the ring is free for it this batch)
    // [q4pf-pfsgraph] a staged batch whose host-backed groups all have live cache copies copies nothing: run it as a
    // normal batch (the cache table points every group to its slot: the same weights) instead of eagerly (the staged
    // batches launch eagerly; 1 card at 10K: ~350 ms of host launches per 4096-row batch, the GPU starved at batch
    // starts). Same batch split (pf_batch_rows does not look at this): bit-identical. FLASH_PFS_GRAPH=0 off
    {
#ifdef QE_Q35
        static const bool pg = env_int("FLASH_PFS_GRAPH", 1) != 0;
#else
        static const bool pg = env_int("FLASH_PFS_GRAPH", 0) != 0;
#endif
        bool none = pfs_skip_;
        for (int li = 0; li < LAYERS && none; li++) none = pfs_plan_[li].empty();
        if (pg && none) { pfs_skip_ = false; pfs_now_ = false; }
    }
    use(pfb_);
    pf_ = true;
    rd_pos_ = pos;
    const unsigned sel = batch_sel(pos, n);
    memcpy(pfh_tok_, tokens, (size_t)n * 4);
    CHECK(ple_rows || !layer_here(PLE_LAYER), "flash: n-gram rows missing for the PLE layer");
    if (ple_rows && !ple_pinned) memcpy(pfh_ple_, ple_rows, (size_t)n * H * 2);
    const bf16* ple_src = ple_rows && ple_pinned ? ple_rows : pfh_ple_;
    static const bool mtp_in = env_int("FLASH_MTPB", 1);  // MTP fill inside the batch pipeline
    mtpb_ = mtp_toks && has_mtp_ && mtp_in && (n + PFM - 1) / PFM > 1;
    mtpb_last_ = last;
    if (mtpb_) memcpy(pfh_mt_, mtp_toks, (size_t)n * 4);
    const int nch = (n + PFM - 1) / PFM;
    // long contexts: QSA prefill attention per row (k_qsa_dec) instead of the row-group kernel (k_qsa_pfsel): the union
    // of 8 rows' selected blocks grows with the context (x1.35 of one row at 2K, ~x3.2 at 60-90K), so pfsel's per-tile
    // work for 96 q rows is mostly masked there (2 GPUs 90K: 17.45 -> 16.91 s; 16K: 3.093 vs 3.114 s, pfsel kept below
    // kPfselMax positions (90K: 32768 17.09 s, 16384 17.02, 8192 16.93, 0 16.91); KL at 90K 8.7e-3 vs run-to-run noise 3.8e-2)
    // FLASH_PFSEL_MAX: the position from which prefill rows attend one by one (default kPfselMax; [q4pf-pfsel-deep])
    pfdec_ = (long long)pos >= pfsel_max();
    // pipeline hop overlapped chunk by chunk inside the graph (FLASH_PP_HOP_OV, default on; multi-chunk batches on the
    // overlapped all-reduce path): the graph holds the buffer addresses, so the key has the buffer parity
    static const bool hov = env_int("FLASH_PP_HOP_OV", 1) && env_int("FLASH_AROV", 1) && !g_kchk;
    pp_hov_ = p_.pp() && hov && nch > 1 && !pf1r_ok(n);  // (the one-rank trunk reads the whole batch at once: hop outside)
    CHECK(!pp_hov_ || ((p_.first() || pp_hin_) && (p_.last() || pp_hout_ || pp_skip_out_)), "flash: pipeline stage %d: no hop buffers (pp_io)", p_.stage);
    const long long key = ((long long)sel << 24) | ((long long)n << 3) | ((long long)sampling_ << 1) | (prev_m_ > 0 ? 1 : 0) |
                          ((long long)pp_hov_ << 57) | ((long long)(pp_hov_ ? pp_par_ : 0) << 60) |
                          ((long long)pfdec_ << 59) |
                          ((long long)con_ << 50) |
                          ((long long)mtpb_ << 61) | ((long long)(mtpb_ && last) << 62) | ((long long)pfs_now_ << 58) |
                          ((long long)(pfs_now_ && pfs_full_) << 2) |  // (the ring extension: as prefill_multi's key, qfn_p1_stage review L3)
                          // [disk-tier-r5bfix] (review L1) the exact staging (k_dt_xplan runs) and its ring extent (the extension while this
                          // batch holds it); bits 20 / 21 are free: n <= 32 x PFM = 65,536 rows ends at bit 19
                          ((long long)xs_now_ << 20) | ((long long)(xs_now_ && pfs_full_ && pfs_ext_) << 21);
    const double th2 = pft_host ? now_s() : 0.0;
    // pipeline stage: the previous stage's rows into the batch R (after ec_tick gave the big-batch tails back), this
    // stage's rows out of it after the launch; both on the stream, outside the graph
    peek("before pp_in_rows");
    if (!pp_hov_) pp_in_rows(pfb_.R, n);
    PREFILL_LAUNCH_CHECK("pp_in_rows", p_.ngpu);
    peek("after pp_in_rows");
    gprio_rows_ = n;  // (graph node priorities for big batches only, inst_graph)
    // the PLE rows outside the graph ([qfn-pf-bgap]): from the caller's pinned rows or this worker's staging buffer
    if (layer_here(PLE_LAYER)) CUDA_CHECK(cudaMemcpyAsync(pler_, ple_src, (size_t)n * H * 2, cudaMemcpyHostToDevice, st_));
    if (cp_peer_) {  // [q4cp] this batch's wait / push numbers and the one-card step count (outside the graph)
        CHECK(cp_set_ && pf1r_ok(n), "flash: context-parallel batch without cp_next / not on the one-rank trunk (n %d)", n);
        if (cpt_cap_) {  // [q35-dfl-ctx] where this batch's rows land in the TP ranks' D3 tap buffers
            const int rel = pos - cpt_lo_;
            CUDA_CHECK(cudaMemcpyAsync(cpt_rel_d_, &rel, 4, cudaMemcpyHostToDevice, st_));
        }
        CUDA_CHECK(cudaMemcpyAsync(cpdv_, cpdh_, 6 * 4, cudaMemcpyHostToDevice, st_));  // ([5]: the state copy, q35-d3-ckpt)
        CUDA_CHECK(cudaMemcpyAsync(stepc_, cpdh_ + 4, 4, cudaMemcpyHostToDevice, st_));
        cp_set_ = false;
    }
    peek("before run_cached");
    run_cached(pbgraphs_, key, [&] {
        CUDA_CHECK(cudaMemcpyAsync(cposd_, cposh_, (size_t)2 * nch * 4, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaMemcpyAsync(toks_, pfh_tok_, (size_t)n * 4, cudaMemcpyHostToDevice, st_));
        if (mtpb_) CUDA_CHECK(cudaMemcpyAsync(mtok_, pfh_mt_, (size_t)n * 4, cudaMemcpyHostToDevice, st_));
        bt_clear_y(n);
        comm_begin_unit(ctr_, st_);
        PREFILL_LAUNCH_CHECK("comm_begin_unit", p_.ngpu);
        peek("before trunk_batch");
        trunk_batch(n, sel);
        PREFILL_LAUNCH_CHECK("trunk_batch", p_.ngpu);
        peek("after trunk_batch");
        if (cp_peer_) {  // join the pushes
            CUDA_CHECK(cudaEventRecord(cpjn_, cpst_));
            CUDA_CHECK(cudaStreamWaitEvent(st_, cpjn_, 0));
        }
        CUDA_CHECK(cudaMemcpyAsync(pfh_out_, otok_, 4, cudaMemcpyDeviceToHost, st_));
        if (mtpb_) CUDA_CHECK(cudaMemcpyAsync(pfh_out_ + 1, motok_, 4, cudaMemcpyDeviceToHost, st_));
    });
    peek("after run_cached / before pp_out_rows");
    if (!pp_hov_) pp_out_rows(pfb_.R, n);
    PREFILL_LAUNCH_CHECK("pp_out_rows", p_.ngpu);
    peek("after pp_out_rows");
    pp_hov_ = false;
    pp_hin_ = nullptr;
    pp_hout_ = nullptr;
    pp_nxo_ = 0;
    pp_skip_out_ = false;
    const double th3 = pft_host ? now_s() : 0.0;
    CUDA_CHECK(cudaStreamSynchronize(st_));
    peek("after prefill stream sync");
    CUDA_CHECK(cudaGetLastError());
    if (pft_host) {
        const double te = now_s();
        fprintf(stderr, "[pft] rank %d pos %d n %d: tick %.2f ms, prep %.2f, launch %.2f, sync %.2f | at %.3f end %.3f\n", p_.rank, pos, n, (th1 - th0) * 1e3,
                (th2 - th1) * 1e3, (th3 - th2) * 1e3, (te - th3) * 1e3, th0 * 1e3, te * 1e3);
    }
    if (qnan_rec_) {
        for (int k = 0; k < qnan_n_; k++)
            if (qnan_rec_[4 * k] || qnan_rec_[4 * k + 1] || qnan_rec_[4 * k + 2]) {
                fprintf(stderr, "[qpf_nan] rank %d first non-finite at check %d (layer %d chunk pos %d, exchange %u): own q %u, received q %u, attention out %u\n",
                        p_.rank, k, qnan_meta_[k].first, qnan_meta_[k].second, qnan_rec_[4 * k + 3], qnan_rec_[4 * k], qnan_rec_[4 * k + 1], qnan_rec_[4 * k + 2]);
                break;
            }
        fprintf(stderr, "[qpf_nan] rank %d: %d checks\n", p_.rank, qnan_n_);
    }
    static const bool ecv = env_int("FLASH_EC_VERIFY", 0);
    if (ecv) { char w[48]; snprintf(w, sizeof(w), "after prefill batch pos %d", pos); ec_verify(w); }
    if (selst_) {  // per batch (reset after printing): union of R consecutive rows' selected blocks, R = 2..32
        unsigned long long h[15];
        CUDA_CHECK(cudaMemcpy(h, selst_, sizeof(h), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemset(selst_, 0, sizeof(h)));
        fprintf(stderr, "[selstat] rank %d pos %d: blocks/row %.1f; union of R rows / one row:", p_.rank, pos, h[2] ? h[0] / 2.0 / h[2] : 0.0);
        for (int gi = 0; gi < 5; gi++) fprintf(stderr, " R%d x%.2f", 2 << gi, h[3 * gi] ? (double)(2 << gi) * h[3 * gi + 1] / h[3 * gi] : 0.0);
        fprintf(stderr, "\n");
    }
    if (dfl_ && !p_.pp()) dfl_prefill_end(pos, n);  // [q35-dflash-build] the batch's last rows into the drafter's ring
    *out = pfh_out_[0];
    if (draft) *draft = mtpb_ ? pfh_out_[1] : -1;
    const bool done_mtp = mtpb_;
    mtpb_ = false;
    if (draft && !done_mtp) *draft = -2;  // not handled here: the caller runs prefill_batch_mtp
    pfs_now_ = false;
    xs_now_ = false;  // ([disk-tier-r5bfix] review N1)
    pfs_log();
    pfs_skip_ = false;
    pfdec_ = false;
    pf_ = false;
    use(dec_);
    prev_m_ = 0;  // prefill rows are committed already
}

// ---------------------------------------------------------------- several prompts in one batch (batched-prefill)
// A batch of rows of several prompts: each prompt's rows are a segment cut into PFM-row chunks from its first row, the
// mixer runs chunk by chunk with the chunk's own positions (cposd_), KV region rows (rbch_d_) and the segment's recurrent
// state (moved between its slot storage and the workspace around the segment's chunks, k_pf_swap), the HC / collective
// units and the MoE half over all rows of all prompts (each expert group read once per batch for every prompt).
struct PfSwapArg {
    float* ws[TB_N];
    int n[TB_N];        // floats of each piece (0: the layer has none)
    float** tab;        // [TB_N][LAYERS + 1][slots] slot storage
    int ns, li;
    int s16;            // [scale-s16] the slots' S is fp16 (the workspace's is fp32): converted on the way
    const int* slot;    // the segment's slot (device: one graph serves any slot assignment)
    const int* commit;  // its pending rows (cposd_ of its first chunk): the pending pieces only when > 0
    unsigned* wstep;    // the workspace step counter
    const unsigned* sstep;  // per-slot step counters
    int load;
};
__global__ void k_pf_swap(PfSwapArg a) { QE_IDLE_PROBE_SITE;
    const int s = *a.slot;
    const bool pend = a.load && a.commit && *a.commit > 0;
    if (a.load && blockIdx.x == 0 && threadIdx.x == 0) *a.wstep = a.sstep[s];
    for (int k = 0; k < TB_N; k++) {
        if (!a.n[k] || !a.ws[k]) continue;
        if ((k == TB_CP || k == TB_RP || k == TB_PP) && !pend) continue;  // pending rows: read by the commit only
        float* st = a.tab[((size_t)k * (LAYERS + 1) + a.li) * a.ns + s];
        if (!st) continue;
        if (k == TB_S && a.s16) {  // [scale-s16] fp16 slot storage <-> fp32 workspace (n % 4 == 0)
            __half* hs = reinterpret_cast<__half*>(st);
            const int q4 = a.n[k] / 4;
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < q4; i += gridDim.x * blockDim.x) {
                if (a.load) {
                    const float2 x = __half22float2(reinterpret_cast<const __half2*>(hs)[2 * i]);
                    const float2 y = __half22float2(reinterpret_cast<const __half2*>(hs)[2 * i + 1]);
                    reinterpret_cast<float4*>(a.ws[k])[i] = make_float4(x.x, x.y, y.x, y.y);
                } else {
                    const float4 v = reinterpret_cast<const float4*>(a.ws[k])[i];
                    reinterpret_cast<__half2*>(hs)[2 * i] = __floats2half2_rn(s16_sat(v.x), s16_sat(v.y));
                    reinterpret_cast<__half2*>(hs)[2 * i + 1] = __floats2half2_rn(s16_sat(v.z), s16_sat(v.w));
                }
            }
            continue;
        }
        float* dst = a.load ? a.ws[k] : st;
        const float* src = a.load ? st : a.ws[k];
        const int n4 = a.n[k] / 4;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x)
            reinterpret_cast<float4*>(dst)[i] = reinterpret_cast<const float4*>(src)[i];
        for (int i = n4 * 4 + blockIdx.x * blockDim.x + threadIdx.x; i < a.n[k]; i += gridDim.x * blockDim.x) dst[i] = src[i];
    }
}

void Worker::pf_swap(int li, int seg, bool load) {
    const Layer& L = li < LAYERS ? L_[li] : mtp_;
    const int vl = p_.v1 - p_.v0, kl = p_.k1 - p_.k0;
    const int ch = 2 * kl * DK + vl * DV;
    PfSwapArg a{};
    float* const ws[TB_N] = {L.S, L.conv_hist, L.conv_pend, L.rec_pend, L.ple_hist, L.ple_pend, L.ik_tail};
    const long long nf[TB_N] = {(long long)vl * DK * DV, 3LL * ch, (long long)MAXP * ch, 2LL * MAXP * vl * (2 * 128 + 2),
                                9LL * RW, (long long)MAXP * RW, (long long)IDX_TAIL * IDX_HD};
    bool any = false;
    for (int k = 0; k < TB_N; k++) {
        a.ws[k] = ws[k];
        a.n[k] = ws[k] ? (int)nf[k] : 0;
        any = any || (ws[k] && !(k == TB_CP || k == TB_RP || k == TB_PP));
    }
    if (!any) return;  // nothing per sequence in this layer's mixer (KV rows are addressed per chunk)
    a.tab = tab_;
    a.s16 = !slots_.empty() && slots_[0].s16 ? 1 : 0;  // [scale-s16]
    a.ns = (int)slots_.size();
    a.li = li;
    a.slot = segslot_d_ + seg;
    a.commit = cposd_ + 2 * pf_sfirst_[seg] + 1;
    a.wstep = stepc_;
    a.sstep = stepcs_;
    a.load = load ? 1 : 0;
    k_pf_swap<<<64, 256, 0, st_>>>(a);
    PCHK("k_pf_swap");
    KCHK("k_pf_swap");
}

int Worker::pf_layout(const int* segn, int nseg, std::vector<int>& co, std::vector<int>& cseg) const {
    co.clear();
    cseg.clear();
    int r = 0;
    for (int j = 0; j < nseg; j++) {
        for (int o = 0; o < segn[j]; o += PFM) {
            co.push_back(r + o);
            cseg.push_back(j);
        }
        r += segn[j];
    }
    co.push_back(r);
    return (int)co.size() - 1;
}

// collective units of a multi-prompt batch: consecutive chunks (any prompts) of at most ARU_MAX rows together
int Worker::pf_units_multi(const std::vector<int>& co, int* ub, int* cb) const {
    static const int aru = env_int("FLASH_ARU", ARU_MAX);
    const int cap = std::max(PFM, std::min(ARU_MAX, aru));
    const int nch = (int)co.size() - 1;
    int nu = 0;
    for (int c = 0; c < nch;) {
        cb[nu] = c;
        ub[nu] = co[c];
        int e = c + 1;
        while (e < nch && co[e + 1] - co[c] <= cap) e++;
        c = e;
        nu++;
    }
    cb[nu] = nch;
    ub[nu] = co[nch];
    // [qfn-pf-tailmulti] the single-prompt tail rule (pf_units): greedy packing leaves only the last unit tiny; it takes
    // the last chunk of the unit before it (2+ chunks) or joins it (1 chunk), else the whole layout failed
    // pf_multi_ok (e.g. 1024 + 5 rows) and the prompts ran in batches of their own. pf_multi_ok checks the result.
    // Repeated while the last unit stays tiny (its chunks can be tiny prompt ends: 1000 + 10 + 15 rows); a steal that
    // would leave the unit before tiny (a small FLASH_ARU) joins the two instead (review L1 / L2).
    const bool merge = pf_tail_merge();
    auto tiny = [&](int rows) { return rows <= kMaxGemvW4Tokens || rows < 3 * p_.ngpu; };
    while (merge && nu >= 2 && tiny(co[nch] - ub[nu - 1])) {
        if (cb[nu - 1] - cb[nu - 2] >= 2 && !tiny(co[cb[nu - 1] - 1] - ub[nu - 2])) {
            cb[nu - 1]--;
            ub[nu - 1] = co[cb[nu - 1]];
        } else {
            nu--;
            cb[nu] = nch;
            ub[nu] = co[nch];
            break;  // (a join: the last unit now holds the one before, at least as large)
        }
    }
    return nu;
}

bool Worker::pf_multi_ok(const int* segn, int nseg) const {
    static const bool on = env_int("FLASH_AROV", 1) &&
                           env_int("FLASH_ARHC", 1) && !g_kchk;
    if (!on || p_.ngpu < 2 || nseg < 1 || nseg > PFSEG_MAX || dbgh_ || rowh_ || !agpf_[0] || (has_mtp_ && !Rmins_)) return false;
    for (int g = 0; g < p_.ngpu; g++) if (!agpf_[g] || !agdst_[0][g]) return false;
    for (const Layer& L : L_) if (!L.hca.uq || !L.hcm.uq) return false;
    if (has_mtp_ && (!mtp_.hca.uq || !mtp_.hcm.uq)) return false;
    int n = 0;
    for (int j = 0; j < nseg; j++) {
        if (segn[j] < 1) return false;
        n += segn[j];
    }
    if (n > pfbn_) return false;
    std::vector<int> co, cseg;
    const int nch = pf_layout(segn, nseg, co, cseg);
    if (nch > 32 || nch > (int)evd_.size()) return false;  // selection / attention masks are 32 bits
    int ub[64], cb[64];
    const int nu = pf_units_multi(co, ub, cb);
    if (nu > 63) return false;
    for (int u = 0; u < nu; u++)
        if (!allreduce_hc_ok(comm_, ub[u + 1] - ub[u], H) || ub[u + 1] - ub[u] > AG_CAP * p_.ngpu) {
            static const bool lg = env_int("FLASH_PF_MULTI_LOG", 0) != 0;
            if (lg) fprintf(stderr, "[flash] prefill batch: unit %d of %d has %d rows (collective limit %d rows)\n", u, nu,
                            ub[u + 1] - ub[u], comm_.rs_rows);
            return false;
        }
    return true;
}

void Worker::rmin_save(int slot) {  // the MTP chain row of the prompt end just prefilled -> slot's storage
    CUDA_CHECK(cudaSetDevice(dev_));
    if (!Rmins_ || !Rmin_) return;
    CUDA_CHECK(cudaMemcpyAsync(Rmins_ + (size_t)slot * RW, Rmin_, (size_t)RW * 4, cudaMemcpyDeviceToDevice, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
}
void Worker::rmin_load(int slot) {
    CUDA_CHECK(cudaSetDevice(dev_));
    if (!Rmins_ || !Rmin_) return;
    CUDA_CHECK(cudaMemcpyAsync(Rmin_, Rmins_ + (size_t)slot * RW, (size_t)RW * 4, cudaMemcpyDeviceToDevice, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
}

void Worker::prefill_multi(const PfSeg* sg, int nseg, const int* tokens, const bf16* ple_rows, const int* mtp_toks, int* out,
                           int* draft) {
    tp_stamp();  // [q4cp-smres] (a TP prefill batch counts as TP work)
    CHECK(!p_.pp(), "flash: pipeline stages (FLASH_PAR=pp / pp_prefill) do not support %s yet", "several prompts in one prefill batch");
    CUDA_CHECK(cudaSetDevice(dev_));
    PfCachePref pcp(dev_, p_.pp() || card_workers_ > 1);
    std::vector<int> segn(nseg);
    int n = 0;
    long long ctx_abs = 0;
    for (int j = 0; j < nseg; j++) {
        segn[j] = sg[j].n;
        n += sg[j].n;
        CHECK(sg[j].pos + sg[j].n <= max_ctx_, "flash: context %d > %d", sg[j].pos + sg[j].n, max_ctx_);
        ctx_abs = std::max(ctx_abs, (long long)sg[j].base * p_.period + sg[j].pos + sg[j].n);
    }
    CHECK(pf_multi_ok(segn.data(), nseg), "flash prefill_multi: layout of %d prompts, %d rows", nseg, n);
    for (int j = 0; j < nseg; j++) ss_claim(sg[j].slot);  // [qfn-bdec-lend]
    // the bound slot's state and sampling parameters to its storage: every segment's state is read from its slot
    CUDA_CHECK(cudaStreamSynchronize(st_));
    ws_save();
    if (spslot_) CUDA_CHECK(cudaMemcpyAsync(spslot_ + cur_slot_, sp_, sizeof(SampleParams), cudaMemcpyDeviceToDevice, st_));
    {  // multimodal RoPE: no segment has image rows or a shift (prefill_multi callers): plain positions for every chunk
        const int c[2] = {-2, 0};
        if (mmcur_) CUDA_CHECK(cudaMemcpyAsync(mmcur_, c, 8, cudaMemcpyHostToDevice, st_));
    }
    pf_nch_ = pf_layout(segn.data(), nseg, pf_co_, pf_cseg_);
    pfm_nseg_ = nseg;
    pf_sfirst_.assign(nseg, -1);
    pf_slast_.assign(nseg, -1);
    pf_end_.clear();
    std::vector<int> segstart(nseg, 0);
    for (int j = 1; j < nseg; j++) segstart[j] = segstart[j - 1] + segn[j - 1];
    unsigned sel = 0;
    pf_decmask_ = 0;
    for (int c = 0; c < pf_nch_; c++) {
        const int j = pf_cseg_[c];
        if (pf_sfirst_[j] < 0) pf_sfirst_[j] = c;
        pf_slast_[j] = c;
        const int pc = sg[j].pos + (pf_co_[c] - segstart[j]), mc = pf_co_[c + 1] - pf_co_[c];
        cposh_[2 * c] = pc;
        cposh_[2 * c + 1] = c == pf_sfirst_[j] ? sg[j].commit : 0;
        if (pc + mc > IDX_BUDGET + IDX_R - 1) sel |= 1u << c;
        if ((long long)pc >= pfsel_max()) pf_decmask_ |= 1u << c;
        for (int r = 0; r < PFM; r++) rbch_h_[(size_t)c * PFM + r] = sg[j].base * p_.own;
    }
    bool samp = false;
    for (int j = 0; j < nseg; j++) {
        segslot_h_[j] = sg[j].slot;
        for (int r = 0; r < sg[j].n; r++) rsl_h_[segstart[j] + r] = sg[j].slot;
        if (sg[j].end) {
            hsl_h_[pf_end_.size()] = sg[j].slot;
            pf_end_.push_back(segstart[j] + sg[j].n);
            samp = samp || sson_.at(sg[j].slot);
        }
    }
    const int nend = (int)pf_end_.size();
    pfs_now_ = pfs_ring_ && n >= pfs_min_rows() && pf_nch_ > 1 && (!dt_ || dt_stage_on());
    bt_want_ = prefill_borrow_tails(n, pfbn_base_, pfs_now_, pfs_ext_lent_) || lend_take(n);  // (staged predicate before the borrow policy; recomputed after the tick, as before)
    al_want_ = n > pfbn_mid_;
    CHECK(!bt_want_ || ec_on_ || !ec_n_, "flash: big batch without the expert cache");
    CHECK(!al_want_ || al_room(ctx_abs), "flash: multi batch of %d rows on the KV tails at context %lld (pf_batch())", n, (long long)ctx_abs);
    ec_tick((int)(ctx_abs - ctx_off_), 1);  // KV in RAM: host rows up to the furthest segment end pinned
    bt_want_ = al_want_ = false;
    pfs_now_ = pfs_ring_ && n >= pfs_min_rows() && pf_nch_ > 1 && (!dt_ || dt_stage_on());
    pfs_kv_snap();
    pfs_full_ = pfs_ext_ ? (!pfs_ext_lent_ || bt_taken_) : true;
    if (!pfs_plan() && dt_) pfs_now_ = false;  // ([disk-tier-r5] disk mode stages only by the plan)
    xs_now_ = dt_xstage_now(n);  // [disk-tier-r5b] (after pfs_now_ and pfs_full_: the ring is free for it this batch)
    use(pfb_);
    pf_ = true;
    rd_pos_ = 0;
    memcpy(pfh_tok_, tokens, (size_t)n * 4);
    memcpy(pfh_ple_, ple_rows, (size_t)n * H * 2);
    static const bool mtp_in = env_int("FLASH_MTPB", 1);
    mtpb_ = mtp_toks && has_mtp_ && mtp_in;
    mtpb_last_ = false;
    if (mtpb_) memcpy(pfh_mt_, mtp_toks, (size_t)n * 4);
    const bool con0 = con_;
    con_ = false;  // constrained requests never join (callers); the bound slot's mask does not apply here
    pfm_ = true;
    // graph key: the layout (chunk rows, segments, prompt ends) and what the capture branches on
    // ([disk-tier-r5bfix] review L1: the exact staging and its ring extent too)
    std::vector<int> desc = {n, pf_nch_, nseg, (int)sel, (int)pf_decmask_, mtpb_, samp, pfs_now_, pfs_full_, xs_now_, xs_now_ && pfs_full_ && pfs_ext_};
    for (int c = 0; c <= pf_nch_; c++) desc.push_back(pf_co_[c]);
    for (int c = 0; c < pf_nch_; c++) desc.push_back(pf_cseg_[c]);
    for (int e : pf_end_) desc.push_back(e);
    auto [it, fresh] = pm_ids_.emplace(desc, (long long)pm_ids_.size() + 1);
    (void)fresh;
    const long long key = it->second;
    const int nch = pf_nch_;
    if (dfl_) dfl_multi_plan(sg, nseg, n);  // [q35-dfl-ctx] which rows of which prompt the tap hook keeps (outside the graph)
    run_cached(pmgraphs_, key, [&] {
        CUDA_CHECK(cudaMemcpyAsync(cposd_, cposh_, (size_t)2 * nch * 4, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaMemcpyAsync(toks_, pfh_tok_, (size_t)n * 4, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaMemcpyAsync(pler_, pfh_ple_, (size_t)n * H * 2, cudaMemcpyHostToDevice, st_));
        if (mtpb_) CUDA_CHECK(cudaMemcpyAsync(mtok_, pfh_mt_, (size_t)n * 4, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaMemcpyAsync(rbch_d_, rbch_h_, (size_t)nch * PFM * 4, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaMemcpyAsync(segslot_d_, segslot_h_, PFSEG_MAX * 4, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaMemcpyAsync(rsl_d_, rsl_h_, (size_t)n * 4, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaMemcpyAsync(hsl_d_, hsl_h_, PFSEG_MAX * 4, cudaMemcpyHostToDevice, st_));
        bt_clear_y(n);
        comm_begin_unit(ctr_, st_);
        PREFILL_LAUNCH_CHECK("comm_begin_unit", p_.ngpu);
        trunk_batch(n, sel);
        PREFILL_LAUNCH_CHECK("trunk_batch", p_.ngpu);
        if (nend > 0) {
            CUDA_CHECK(cudaMemcpyAsync(pfmo_h_, otok_, (size_t)nend * 4, cudaMemcpyDeviceToHost, st_));
            if (mtpb_) CUDA_CHECK(cudaMemcpyAsync(pfmo_h_ + PFSEG_MAX, motok_, (size_t)nend * 4, cudaMemcpyDeviceToHost, st_));
        }
    });
    // the MTP chain rows of the prompt ends to their slots (qe_start_finish: rmin_load before the first drafts)
    if (mtpb_)
        for (int j = 0; j < nend; j++)
            CUDA_CHECK(cudaMemcpyAsync(Rmins_ + (size_t)hsl_h_[j] * RW, mhR_ + (size_t)j * RW, (size_t)RW * 4,
                                       cudaMemcpyDeviceToDevice, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    CUDA_CHECK(cudaGetLastError());
    for (int j = 0; j < nend; j++) {
        out[j] = pfmo_h_[j];
        draft[j] = mtpb_ ? pfmo_h_[PFSEG_MAX + j] : -1;
    }
    if (dfl_) dfl_multi_end(sg, nseg);  // [q35-dfl-ctx] each prompt's kept rows into its ring
    // back to the bound slot: its parameters (sampling counter), RoPE shift, state in the workspace; nothing pending
    pfm_ = false;
    con_ = con0;
    mtpb_ = false;
    pfs_now_ = false;
    xs_now_ = false;  // ([disk-tier-r5bfix] review N1)
    pfs_log();
    pfs_skip_ = false;
    pfdec_ = false;
    pf_ = false;
    pf_end_.clear();
    use(dec_);
    if (spslot_) CUDA_CHECK(cudaMemcpyAsync(sp_, spslot_ + cur_slot_, sizeof(SampleParams), cudaMemcpyDeviceToDevice, st_));
    if (mmcur_) {
        const int c[2] = {cur_slot_, mmdel_h_.empty() ? 0 : mmdel_h_.at(cur_slot_)};
        CUDA_CHECK(cudaMemcpyAsync(mmcur_, c, 8, cudaMemcpyHostToDevice, st_));
    }
    for (int j = 0; j < nseg; j++) set_slot_prev_m(sg[j].slot, 0);  // prefill rows are committed already
    CUDA_CHECK(cudaStreamSynchronize(st_));
    ws_ensure();
}

// MTP block over the rows of the last prefill_batch (its trunk residual rows are still in the batch R), chunk by chunk
void Worker::prefill_batch_mtp(const int* mtp_toks, int pos, int n, int* draft) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CHECK(has_mtp_ && n >= 1 && n <= pfbn_, "flash prefill_batch_mtp n=%d", n);
    bt_want_ = prefill_borrow_tails(n, pfbn_base_, false, pfs_ext_lent_) || lend_take(n);
    al_want_ = n > pfbn_mid_;
    CHECK(!al_want_ || al_room(pos + ctx_off_ + n), "flash: MTP batch of %d rows on the KV tails at context %lld", n, (long long)(pos + ctx_off_ + n));
    ec_tick(pos + n, 1);
    bt_want_ = al_want_ = false;
    use(pfb_);
    pf_ = true;
    const unsigned sel = batch_sel(pos, n);
    memcpy(pfh_mt_, mtp_toks, (size_t)n * 4);
    const int nch = (n + PFM - 1) / PFM;
    const long long key = ((long long)sel << 24) | ((long long)n << 3) | (1LL << 60);
    gprio_rows_ = 0;  // (MTP batch: no node priorities)
    run_cached(pbgraphs_, key, [&] {
        CUDA_CHECK(cudaMemcpyAsync(cposd_, cposh_, (size_t)2 * nch * 4, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaMemcpyAsync(mtok_, pfh_mt_, (size_t)n * 4, cudaMemcpyHostToDevice, st_));
        bt_clear_y(n);
        comm_begin_unit(ctr_, st_);
        ll_idx_ = 0;
        int* const mpos0 = mposd_;
        float* const rs0 = Rsave_;
        for (int c = 0; c < nch; c++) {
            const int off = c * PFM, mc = std::min(PFM, n - off);
            mposd_ = cposd_ + 2 * c;
            Rsave_ = R_ + (size_t)off * RW;
            sel_on_ = (sel >> c) & 1;
            mtp_core(mc, false, mtok_ + off, motok_, nullptr);
        }
        mposd_ = mpos0;
        Rsave_ = rs0;
        CUDA_CHECK(cudaMemcpyAsync(pfh_out_ + 1, motok_, 4, cudaMemcpyDeviceToHost, st_));
    });
    CUDA_CHECK(cudaStreamSynchronize(st_));
    CUDA_CHECK(cudaGetLastError());
    *draft = pfh_out_[1];
    pf_ = false;
    use(dec_);
}

void Worker::prefill_mtp(const int* mtp_toks, int pos, int m, int* draft) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CHECK(has_mtp_ && m >= 1 && m <= PFM, "flash prefill_mtp m=%d", m);
    bt_want_ = lend_take(m);  // review M5: mtp_core writes m rows into the mixer block (its lent tails stay taken)
    ec_tick(pos + m, 1);
    bt_want_ = false;
    use(pfb_);
    pf_ = true;
    sel_on_ = pos + m > IDX_BUDGET + IDX_R - 1;
    pfh_pos_[0] = pos;
    memcpy(pfh_mt_, mtp_toks, (size_t)m * 4);
    const long long key = ((long long)m << 4) | (sel_on_ << 1) | (1LL << 40);
    run_cached(pgraphs_, key, [&] {
        CUDA_CHECK(cudaMemcpyAsync(mposd_, pfh_pos_, 4, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaMemcpyAsync(mtok_, pfh_mt_, (size_t)m * 4, cudaMemcpyHostToDevice, st_));
        comm_begin_unit(ctr_, st_);
        ll_idx_ = 0;
        mtp_core(m, false, mtok_, motok_, nullptr);
        CUDA_CHECK(cudaMemcpyAsync(pfh_out_ + 1, motok_, 4, cudaMemcpyDeviceToHost, st_));
    });
    CUDA_CHECK(cudaStreamSynchronize(st_));
    CUDA_CHECK(cudaGetLastError());
    *draft = pfh_out_[1];
    pf_ = false;
    use(dec_);
}

// One speculative step entirely on the device: verify rows vtok_ (last emitted token + k drafts) at posd_[0], accept
// the matching prefix, MTP over the k + 1 verify rows (draft 1 from the last accepted row), the draft chain, and
// the next step's inputs; emitted tokens -> em_ (host-mapped: [count, tokens...]).
void Worker::spec_body(int k, bool lookup, int kd) {
    const int m = k + 1;
    if (ahead_) {  // [q35-ahead] side branch: wait until the host has read the previous step's emitted tokens
        CUDA_CHECK(cudaEventRecord(acke_[0], st_));
        CUDA_CHECK(cudaStreamWaitEvent(ackst_, acke_[0], 0));
        k_ack_wait<<<1, 32, 0, ackst_>>>(aseq_, ackd_);
        CUDA_CHECK(cudaEventRecord(acke_[1], ackst_));
    }
    comm_begin_unit(ctr_, st_);
    if (lookup) k_vtok_lk<<<1, 32, 0, st_>>>(vtok_, lk_, k);  // drafts of the previous step's lookup
    if (ngp_.flags) {  // staged rows (table not pinned): ids -> host -> rows
        NgramDev g = ngp_;
        g.phase = 1;
        k_ngram<<<m, 256, 0, st_>>>(vtok_, hist2_, g, pler_);
        k_ngram_handoff<<<1, 32, 0, st_>>>(g, m * PLE_HEADS);
        g.phase = 2;
        k_ngram<<<m, 256, 0, st_>>>(vtok_, hist2_, g, pler_);
    } else
    k_ngram<<<m, 256, 0, st_>>>(vtok_, hist2_, ngp_, pler_);
    KCHK("k_ngram");
    vchain_ = true;  // verify rows (penalty: row i continues the sampled rows < i)
    trunk(m, vtok_);
    vchain_ = false;
    if (ahead_) CUDA_CHECK(cudaStreamWaitEvent(st_, acke_[1], 0));
    if (dfl_ref_) dfl_ref_rows(k + 1);  // [q35-dflash-build] debug: fixed-text acceptance
    k_accept<<<1, 32, 0, st_>>>(vtok_, otok_, k, posd_, mposd_, acc_, hist2_, em_);  // otok_: argmax or sampled rows
    KCHK("k_accept");
    if (sampling_) pen_commit(sp_, em_, posd_, st_);  // the emitted tokens end at the new position
    // [qfn-mtp-conf] MTP steps: the chain runs while the running product of the draft head's p(top-1) stays >= tau,
    // up to conf_kmax_ drafts (the count -> em_[MAXM + 1], the next launch's verify rows)
    if (dfl_mode_ == 1) {  // [q35-dflash-build] drafts from the DFlash2 block (MTP layer: K / V only)
        dfl_mtpkv(m);
        dfl_next(k, kd);
        return;
    }
    const bool conf = conf_last_ && !lookup && kd < 0;  // (conf_last_: set by spec_launch for this launch)
    conf_head_ = conf;
    mtp_core(m, false, otok_, motok_, acc_);
    k_draft0<<<1, 32, 0, st_>>>(motok_, acc_, dr_);
    if (conf) {
        k_conf0<<<1, 32, 0, st_>>>(dconf_, acc_, cprod_, cgo_, em_, conf_tau_, conf_kmin_, conf_kmax_);
        for (int j = 1; j < conf_kmax_; j++)
            cond_if(cgo_, [&] {
                k_setpos<<<1, 1, 0, st_>>>(mposd_, posd_, j - 1);
                mtp_core(1, true, dr_ + j - 1, dr_ + j, nullptr);
                k_conf_upd<<<1, 32, 0, st_>>>(dconf_, cprod_, cgo_, em_, conf_tau_, j, conf_kmin_, conf_kmax_);
            });
        conf_head_ = false;
        k_next_conf<<<1, 32, 0, st_>>>(vtok_, otok_, acc_, dr_, em_);
        KCHK("k_next_conf");
    } else {
    conf_head_ = false;
    // lookup steps: no MTP draft chain (the fill's draft is enough for a k=1 step); constrained: kd drafts
    const int kc = lookup ? 1 : kd >= 0 ? kd : k;
    for (int j = 1; j < kc; j++) {
        k_setpos<<<1, 1, 0, st_>>>(mposd_, posd_, j - 1);
        mtp_core(1, true, dr_ + j - 1, dr_ + j, nullptr);
    }
    k_next<<<1, 32, 0, st_>>>(vtok_, otok_, acc_, dr_, kc, em_);
    KCHK("k_next");
    }
    if (lk_on_ && kd < 0) {  // lookup drafts for the next step (history += this step's tokens)
        k_hist_add<<<1, 32, 0, st_>>>(hd_, hn_d_, em_, lkrg_);
        lk_scan_emit();
        KCHK("lookup");
        if (lookup && lk_kfull_ > 1) lk_chain();
    }
}

// [qfn-mtp-conf] body() runs only when *flag != 0 (device): a conditional IF node in a captured step graph (body
// captured into it on the side stream, as lk_chain), eager: the host reads the flag after a sync. Every rank sees the
// same flag (computed from all-gathered values), so the collectives inside stay matched.
void Worker::cond_if(const int* flag, const std::function<void()>& body) {
    cudaStreamCaptureStatus cs;
    CUDA_CHECK(cudaStreamIsCapturing(st_, &cs));
    if (cs != cudaStreamCaptureStatusActive) {
        int v = 0;
        CUDA_CHECK(cudaMemcpyAsync(&v, flag, 4, cudaMemcpyDeviceToHost, st_));
        CUDA_CHECK(cudaStreamSynchronize(st_));
        if (v) body();
        return;
    }
    cudaGraph_t g;
    const cudaGraphNode_t* deps;
    size_t nd;
    CUDA_CHECK(cudaStreamGetCaptureInfo(st_, &cs, nullptr, &g, nullptr, nullptr, nullptr));
    cudaGraphConditionalHandle h;
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&h, g, 0, 0));
    k_conf_cond<<<1, 32, 0, st_>>>(h, flag);
    CUDA_CHECK(cudaStreamGetCaptureInfo(st_, &cs, nullptr, &g, &deps, nullptr, &nd));
    cudaGraphNodeParams cp = {};
    cp.type = cudaGraphNodeTypeConditional;
    cp.conditional.handle = h;
    cp.conditional.type = cudaGraphCondTypeIf;
    cp.conditional.size = 1;
    cudaGraphNode_t node;
    CUDA_CHECK(cudaGraphAddNode(&node, g, deps, nullptr, nd, &cp));
    CUDA_CHECK(cudaStreamUpdateCaptureDependencies(st_, &node, nullptr, 1, cudaStreamSetCaptureDependencies));
    cudaGraph_t bg = cp.conditional.phGraph_out[0];
    cudaStream_t s0 = st_;
    st_ = lkst_;
    cudaStream_t ps0 = pfs_;
    if (!pfs2_) mkstream(&pfs2_, cudaStreamNonBlocking, 0);
    pfs_ = pfs2_;
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st_, bg, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
    in_cond_ = true;  // [q35-elc] no ELC side branches inside a conditional body
    body();
    CUDA_CHECK(cudaStreamEndCapture(st_, &bg));
    in_cond_ = false;
    {
        size_t nb = 0;
        if (cudaGraphGetNodes(bg, nullptr, &nb) == cudaSuccess) gextra_nodes_ += nb;
        else (void)cudaGetLastError();
    }
    st_ = s0;
    pfs_ = ps0;
}

// after a lookup step: the MTP chain (drafts 2..kfull) for the next step, only if it is an MTP step. In a captured
// step graph a conditional node decides on the device (k_lk_cond); eager: the host reads the lookup result.
void Worker::lk_chain() {
    auto chain = [&]() {
        for (int j = 1; j < lk_kfull_; j++) {
            k_setpos<<<1, 1, 0, st_>>>(mposd_, posd_, j - 1);
            mtp_core(1, true, dr_ + j - 1, dr_ + j, nullptr);
        }
        k_next<<<1, 32, 0, st_>>>(vtok_, otok_, acc_, dr_, lk_kfull_, em_);
        KCHK("lk chain");
    };
    cudaStreamCaptureStatus cs;
    CUDA_CHECK(cudaStreamIsCapturing(st_, &cs));
    if (cs != cudaStreamCaptureStatusActive) {
        CUDA_CHECK(cudaStreamSynchronize(st_));
        if (em_h_[MAXM + 2] == 0) chain();
        return;
    }
    cudaGraph_t g;
    const cudaGraphNode_t* deps;
    size_t nd;
    CUDA_CHECK(cudaStreamGetCaptureInfo(st_, &cs, nullptr, &g, nullptr, nullptr, nullptr));
    cudaGraphConditionalHandle h;
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&h, g, 0, 0));
    k_lk_cond<<<1, 32, 0, st_>>>(h, lk_);
    CUDA_CHECK(cudaStreamGetCaptureInfo(st_, &cs, nullptr, &g, &deps, nullptr, &nd));
    cudaGraphNodeParams cp = {};
    cp.type = cudaGraphNodeTypeConditional;
    cp.conditional.handle = h;
    cp.conditional.type = cudaGraphCondTypeIf;
    cp.conditional.size = 1;
    cudaGraphNode_t node;
    CUDA_CHECK(cudaGraphAddNode(&node, g, deps, nullptr, nd, &cp));
    CUDA_CHECK(cudaStreamUpdateCaptureDependencies(st_, &node, nullptr, 1, cudaStreamSetCaptureDependencies));
    cudaGraph_t body = cp.conditional.phGraph_out[0];
    cudaStream_t s0 = st_;
    st_ = lkst_;
    // the side branches (pfs_) of the outer capture stay in it until it ends: the body gets its own side stream
    // (joining pfs_ here failed with cudaErrorStreamCaptureMerge)
    cudaStream_t ps0 = pfs_;
    if (!pfs2_) mkstream(&pfs2_, cudaStreamNonBlocking, 0);
    pfs_ = pfs2_;
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st_, body, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
    in_cond_ = true;  // [q35-elc] no ELC side branches inside a conditional body
    chain();
    CUDA_CHECK(cudaStreamEndCapture(st_, &body));
    in_cond_ = false;
    {  // the body is instantiated with the outer graph but not reachable through the runtime API: counted for its
       // estimate here (review F3)
        size_t nb = 0;
        if (cudaGraphGetNodes(body, nullptr, &nb) == cudaSuccess) gextra_nodes_ += nb;
        else (void)cudaGetLastError();
    }
    st_ = s0;
    pfs_ = ps0;
}

// ---- multimodal prompts (flash_kernels.cuh: g_img, g_mm)
void Worker::mm_init(int ns) {
    CUDA_CHECK(cudaSetDevice(dev_));
    mmcur_ = (int*)dalloc(2 * 4);
    mmdel_ = (int*)dalloc((size_t)ns * 4);
    mmtab_rows_ = pfbn_ + 8;  // a prefill chunk (<= pf_batch() rows) + the 3 rows before it (pooled indexer keys)
    mmtab_ = (int*)dalloc((size_t)(3 + 3 * mmtab_rows_) * 4);
    CUDA_CHECK(cudaMemset(mmcur_, 0, 2 * 4));
    CUDA_CHECK(cudaMemset(mmdel_, 0, (size_t)ns * 4));
    const int hdr[3] = {0, 0, -1};
    CUDA_CHECK(cudaMemcpy(mmtab_, hdr, sizeof hdr, cudaMemcpyHostToDevice));
    mmdel_h_.assign(ns, 0);
    mmtab_slot_ = -1;
    MmPos m;
    m.cur = mmcur_;
    m.del = mmdel_;
    m.tab = mmtab_;
    CUDA_CHECK(cudaMemcpyToSymbol(g_mm, &m, sizeof m));
}
void Worker::set_image_table(const bf16* t) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    CUDA_CHECK(cudaMemcpyToSymbol(g_img, &t, sizeof t));
}
void Worker::set_rope_slot(int s, int delta) {
    CUDA_CHECK(cudaSetDevice(dev_));
    if (mmdel_h_.at(s) == delta) return;
    mmdel_h_[s] = delta;
    CUDA_CHECK(cudaMemcpyAsync(mmdel_ + s, &mmdel_h_[s], 4, cudaMemcpyHostToDevice, st_));
    if (s == cur_slot_) {
        const int c[2] = {s, delta};
        CUDA_CHECK(cudaMemcpyAsync(mmcur_, c, 8, cudaMemcpyHostToDevice, st_));
    }
    CUDA_CHECK(cudaStreamSynchronize(st_));
}
void Worker::set_rope_chunk(int s, int i0, int m, const int* r3) {
    CUDA_CHECK(cudaSetDevice(dev_));
    if (!r3) {
        if (mmtab_slot_ != s) return;
        const int hdr[3] = {0, 0, -1};
        CUDA_CHECK(cudaMemcpyAsync(mmtab_, hdr, sizeof hdr, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaStreamSynchronize(st_));
        mmtab_slot_ = -1;
        return;
    }
    const int a = std::max(0, i0 - 3), rows = i0 + m - a;
    CHECK(rows <= mmtab_rows_, "flash: multimodal chunk of %d rows (table %d)", rows, mmtab_rows_);
    std::vector<int> v(3 + 3 * (size_t)rows);
    v[0] = rows;
    v[1] = a;
    v[2] = s;
    std::copy(r3 + 3 * (size_t)a, r3 + 3 * (size_t)(i0 + m), v.begin() + 3);
    CUDA_CHECK(cudaMemcpyAsync(mmtab_, v.data(), v.size() * 4, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    mmtab_slot_ = s;
}

void Worker::set_history(const int* ids, int n, int kfull) {
    if (p_.pp()) return;
    CUDA_CHECK(cudaSetDevice(dev_));
    if (!lk_on_) return;
    CHECK(lk_kfull_ < 0 || lk_kfull_ == kfull, "flash lookup: MTP k changed (%d -> %d)", lk_kfull_, kfull);
    lk_kfull_ = kfull;
    std::vector<int> hv;
    if (std::any_of(ids, ids + n, [](int t) { return t >= kImgToken; })) {  // image rows: <|image_pad|> (never drafted)
        hv.assign(ids, ids + n);
        for (int& t : hv) t = dev_tok(t);
        ids = hv.data();
    }
    CUDA_CHECK(cudaMemcpy(hd_, ids, (size_t)n * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(hn_d_, &n, 4, cudaMemcpyHostToDevice));
    {
        int rg[2] = {0, 0};
        for (int i = 0; i < n; i++) lk_region_tok(ids[i], rg);
        CUDA_CHECK(cudaMemcpy(lkrg_, rg, 8, cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemsetAsync(lkbest_, 0, 8, st_));
    if (lkbestc_) CUDA_CHECK(cudaMemsetAsync(lkbestc_, 0, 8, st_));
    lk_scan_emit();
    CUDA_CHECK(cudaStreamSynchronize(st_));
}

// rank 0's lookup result (count + drafts) into lk_ on every rank; counts the calls where a rank's own result differed
__global__ void k_lk_agree(const float* __restrict__ all, int n, int ngpu, int* __restrict__ lk, unsigned* __restrict__ diff) { QE_IDLE_PROBE_SITE;
    const int i = threadIdx.x;
    bool d = false;
    if (i < n) {
        const unsigned v0 = __float_as_uint(all[i]);
        for (int g = 1; g < ngpu; g++) d |= __float_as_uint(all[(size_t)g * n + i]) != v0;
        lk[i] = (int)v0;
    }
    if (__any_sync(0xffffffffu, d) && i == 0) atomicAdd(diff, 1u);
}
void Worker::lk_scan_emit() {
    k_lk_scan<<<(max_ctx_ + 255) / 256, 256, 0, st_>>>(hd_, hn_d_, lkbest_);
    // FLASH_CORPUS_MIN: shortest corpus match used (default 12)
    static const int cmin = env_int("FLASH_CORPUS_MIN", 12);
    if (cd_) k_lk_scan_c<<<std::min(1024, (ccap_ + 255) / 256), 256, 0, st_>>>(cd_, cn_d_, hd_, hn_d_, lkbestc_);
    k_lk_emit<<<1, 32, 0, st_>>>(hd_, hn_d_, lkbest_, lk_mmin_, lk_llo_, lk_hi_, lk_lmax_, lk_, em_ + MAXM + 2, lkrg_, lkrp_,
                                 cd_, lkbestc_, cmin);
    // one lookup result on every rank (decode hang seen in testing): the step graph branches on lk_[0] on each device (k_lk_cond:
    // the MTP draft chain, whose collectives every rank must enter) and k_vtok_lk builds the next verify rows from
    // lk_[1..]; a rank whose lookup differed (e.g. a corpus update landing between ranks) skipped the chain while the
    // others spun on its exchanges. All ranks take rank 0's lk_. The em_ copy only rank 0's host reads.
    if (p_.ngpu > 1) {
        if (!lkall_) {
            lkall_ = (float*)dalloc((size_t)p_.ngpu * kLkWords * 4);
            CUDA_CHECK(cudaHostAlloc((void**)&lkdiff_, 4, cudaHostAllocMapped));
            *lkdiff_ = 0;
        }
        allgather_small(reinterpret_cast<const float*>(lk_), kLkWords, lkall_, comm_, p_.rank, ctr_, st_);
        k_lk_agree<<<1, 32, 0, st_>>>(lkall_, kLkWords, p_.ngpu, lk_, lkdiff_);
    }
}

// ring of answers: an answer that does not fit the rest of the buffer starts again at 0 (the oldest are overwritten;
// the separator after it keeps a match from running into what is left of them)
void Worker::corpus_add(const int* ids, int n) {
    if (!cd_ || n <= 0) return;
    CUDA_CHECK(cudaSetDevice(dev_));
    if (n > ccap_ - 1) ids += n - (ccap_ - 1), n = ccap_ - 1;
    lkb::Ring rg{ccap_, cpos_, cfill_, cwrapped_};
    const int wpos = rg.begin(n);
    // on the work stream (decode hang seen in testing): a plain cudaMemcpy ran unordered with a step graph in flight (the
    // lookahead keeps one queued), which reads the corpus in k_lk_scan_c; the ranks saw the answer at different moments
    // and took different branches of the device-side lookup conditional. Pageable sources: the async copy returns once
    // they are staged; the step after it sees the corpus on every rank.
    std::vector<int> v(ids, ids + n);
    v.push_back(-1);
    CUDA_CHECK(cudaMemcpyAsync(cd_ + wpos, v.data(), v.size() * 4, cudaMemcpyHostToDevice, st_));
    rg.end(n);
    cpos_ = rg.pos, cfill_ = rg.fill, cwrapped_ = rg.wrapped;
    const int cw[2] = {rg.head(), rg.size_word()};
    CUDA_CHECK(cudaMemcpyAsync(cn_d_, cw, 8, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));  // (the size words' host source is a local)
}

void Worker::spec_init(int last_tok, const int* drafts, int k, int pos, int commit, int h1, int h0) {
    CUDA_CHECK(cudaSetDevice(dev_));
    dfl_kv_ = k;  // [q35-dflash-build] (the drafts' producer is not known here: the first step is no rate sample)
    dfl_prev_mode_ = -1;
    dfl_launch_.clear();
    std::vector<int> v = {last_tok};
    v.insert(v.end(), drafts, drafts + k);
    // [q4-tc-batch] (review L7 check) on the work stream: a plain cudaMemcpy runs on the legacy stream, unordered with
    // st_ (non-blocking); after sv_load's queued stash copies (a slot whose last step was batched, qe_trim) the stash's
    // {pos, commit} landed after these writes and the next step committed the undone row again
    CUDA_CHECK(cudaMemcpyAsync(vtok_, v.data(), v.size() * 4, cudaMemcpyHostToDevice, st_));
    const int pp[2] = {pos, commit};
    CUDA_CHECK(cudaMemcpyAsync(posd_, pp, 8, cudaMemcpyHostToDevice, st_));
    spos_ = pos;
    const int hh[2] = {dev_tok(h0), dev_tok(h1)};  // [t - 2, t - 1] committed tokens before the first verify row
    CUDA_CHECK(cudaMemcpyAsync(hist2_, hh, 8, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));  // (pageable sources)
}

// [q35-ahead] may the next MTP step (k drafts, no lookup) be launched before the one in flight finishes? Only with
// graphs, no confidence chain, no lookup, and when the graph choice does not depend on the in-flight step's outcome
bool Worker::spec_ahead_ok(int k) const {
    static const bool graphs = env_int("FLASH_GRAPH", 1);
    if (!ahead_ || !graphs || conf_on_ || lk_on_ || sampling_ || evr_n_ >= kEvRing - 1 || dfl_) return false;
    const int lo = spos_ + 1 + 2 * k + 2, hi = spos_ + k + 1 + 2 * k + 2;
    return (lo > IDX_BUDGET + IDX_R - 1) == (hi > IDX_BUDGET + IDX_R - 1);
}

int Worker::spec_step(int k, int* emitted, bool lookup) {
    spec_launch(k, lookup);
    return spec_finish(emitted);
}

// a launched step that is not wanted (the reply ended before it): wait for it, keep nothing. It committed the rows
// of the step before it (deferred commit), so nothing is pending afterwards; its own rows are never committed.
void Worker::spec_discard() {
    CUDA_CHECK(cudaSetDevice(dev_));
    dfl_launch_.clear();  // [q35-dflash-build] (spec_init comes before the next step)
    if (ahead_ && evr_n_ > 0) {  // [q35-ahead] its k_ack_wait needs the ack of the step before it
        *(volatile unsigned*)ackh_ = ++acks_;
        evr_n_ = 0;
    }
    CUDA_CHECK(cudaStreamSynchronize(st_));
    CUDA_CHECK(cudaGetLastError());
    nf_check("dropped step", spos_);  // its rows' guard flags belong to this slot, not to the next launch
    prev_m_ = 0;
    ht_tl_[2] = 0;  // (FLASH_HOSTT: the dropped step is no sample, and the next one has no previous finish: review L5)
    ht_fin_ = 0;
}

void Worker::spec_launch(int k, bool lookup) {
    if (dfl_ && !lookup) {  // [q35-dflash-build] verify the drafts in vtok_, draft with the picked mode
        tp_stamp();
        dpath_use(0);
        CUDA_CHECK(cudaSetDevice(dev_));
        const int mode = dfl_pick();
        // k caps the verified drafts (reply limit / context end; fewer than the drafts present is always valid)
        const int kv = std::max(0, std::min(dfl_kv_, k)), kd = mode ? dfl_b_ - 1 : dfl_mtpk_;
        dfl_tr_step(kv + 1);  // ([q35-dfl-rev M6] the verify rows go to the tap ring in either mode)
        if (mode == 1) {
            // [q35-dfl-rev M6] the ring is bound only for a DFlash2 step (an MTP step never reads it: no store copies)
            if (cur_slot_ != dfl_slot_) dfl_bind(cur_slot_, spos_);  // (the ring held another conversation; [q35-dfl-ctx] this one's back)
            dfl_catchup();  // rows of MTP-drafted steps into the drafter's ring
            dfl_dirty();    // (the step's ring pass writes rows inside its graph)
        }
        conf_last_ = false;
        ec_tick(spos_ + kv + kd + 2, 0);
        sel_on_ = spos_ + kv + kd + 2 > IDX_BUDGET + IDX_R - 1;
        static const bool graphs = env_int("FLASH_GRAPH", 1);
        dfl_mode_ = mode;
        if (!graphs) {
            spec_body(kv, false, kd);
        } else {
            const long long key = (1LL << 40) | ((long long)sampling_ << 20) | ((long long)sel_on_ << 16) | ((long long)mode << 24) |
                                  ((long long)kv << 8) | kd;
            cudaGraphExec_t& ge = cgraph_[key];
            if (!ge && !graph_skip() && !graph_refused(&ge)) {
                cudaGraph_t g;
                CUDA_CHECK(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
                spec_body(kv, false, kd);
                CUDA_CHECK(cudaStreamEndCapture(st_, &g));
                inst_graph(&ge, g, "spec-dfl");
                CUDA_CHECK(cudaGraphDestroy(g));
            }
            // [q35-dfl-rev L9] own events when the ahead ring may have left ev0_ / ev1_ pointing into it
            if (!ev0_ || ahead_) {
                if (!dfl_ev_[0]) { CUDA_CHECK(cudaEventCreate(&dfl_ev_[0])); CUDA_CHECK(cudaEventCreate(&dfl_ev_[1])); }
                ev0_ = dfl_ev_[0];
                ev1_ = dfl_ev_[1];
            }
            CUDA_CHECK(cudaEventRecord(ev0_, st_));
            if (!(ge && launch_graph(ge))) spec_body(kv, false, kd);
            CUDA_CHECK(cudaEventRecord(ev1_, st_));
        }
        dfl_mode_ = -1;
        dfl_launch_.push_back({mode, dfl_prev_mode_});
        dfl_prev_mode_ = mode;
        dfl_lkv_ = kv;
        dfl_kv_ = kd;  // ([q4-dfl-adapt] a DFlash2 step: the block's pick replaces it at the finish, dfl_account)
        return;
    }
    tp_stamp();  // [q4cp-smres] (review M2: graph or eager)
    mtpconf_mark("S", k);
    dpath_use(0);  // (single-sequence decode path; no-op inside a batched step)
    CHECK(!p_.pp(), "flash: pipeline stages run batched steps (batch_launch) only, not %s", "the single-sequence device loop");
    CUDA_CHECK(cudaSetDevice(dev_));
    const bool ht = ht_on() && p_.rank == 0;
    if (ht) ht_tl_[0] = ht_now();
    conf_last_ = conf_on_ && !lookup && k >= conf_kmin_;  // (a requested k below kmin keeps the fixed chain)
    const int kc = conf_last_ ? std::max(k, conf_kmax_) : k;  // (the chain of a confidence step runs up to kmax drafts)
    ht_spec_ = ht;
    // [q35-ahead] launched before the previous step finished: its position is at most k + 1 rows further (spec_ahead_ok
    // checked that the graph choice below is the same for every outcome)
    const int sp = spos_ + (ahead_ && evr_n_ > 0 ? k + 1 : 0);
    ec_tick(sp + k + kc + 2, 0);
    ht_spec_ = false;
    if (ht) ht_tl_[1] = ht_now();
    static const bool graphs = env_int("FLASH_GRAPH", 1);
    if (!graphs) {
        sel_on_ = sp + k + kc + 2 > IDX_BUDGET + IDX_R - 1;  // (as the graph path; qfn_confk review L5: eager conf-off steps kept a stale value)
        spec_body(k, lookup);
    } else {
        sel_on_ = sp + k + kc + 2 > IDX_BUDGET + IDX_R - 1;  // verify rows and the draft chain of this step
        cudaGraphExec_t& ge = sgraph_[sampling_][sel_on_][lookup][k];
        if (!ge && !graph_skip() && !graph_refused(&ge)) {
            cudaGraph_t g;
            CUDA_CHECK(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
            spec_body(k, lookup);
            CUDA_CHECK(cudaStreamEndCapture(st_, &g));
            inst_graph(&ge, g, "spec");  // OOM: drops every cached graph and retries, else no graph (flash_seq.cu)
            CUDA_CHECK(cudaGraphDestroy(g));
        }
        if (!ev0_) { CUDA_CHECK(cudaEventCreate(&ev0_)); CUDA_CHECK(cudaEventCreate(&ev1_)); }
        if (ahead_) { ev0_ = evr_[evw_][0]; ev1_ = evr_[evw_][1]; evw_ = (evw_ + 1) % kEvRing; evr_n_++; }
        CUDA_CHECK(cudaEventRecord(ev0_, st_));
        if (!(ge && launch_graph(ge))) spec_body(k, lookup);  // no graph (out of memory): the same kernels eagerly
        CUDA_CHECK(cudaEventRecord(ev1_, st_));
        if (ht) {
            if (!htev_[0]) { CUDA_CHECK(cudaEventCreate(&htev_[0])); CUDA_CHECK(cudaEventCreate(&htev_[1])); }
            CUDA_CHECK(cudaEventRecord(htev_[ht_i_], st_));  // = this step's end (after ev1_)
            ht_tl_[2] = ht_now();
        }
    }
}

void Worker::spec_launch_con(int kv, int kd) {
    tp_stamp();  // [q4cp-smres] (review M2: graph or eager)
    conf_last_ = false;
    dpath_use(0);  // (single-sequence decode path; no-op inside a batched step)
    CUDA_CHECK(cudaSetDevice(dev_));
    ec_tick(spos_ + 2 * std::max(kv, kd) + 2, 0);
    static const bool graphs = env_int("FLASH_GRAPH", 1);
    sel_on_ = spos_ + 2 * std::max(kv, kd) + 2 > IDX_BUDGET + IDX_R - 1;
    if (!graphs || lp_on()) {  // (logprobs: the copy's host buffer is per slot, the graphs are not)
        spec_body(kv, false, kd);
        return;
    }
    const long long key = ((long long)sampling_ << 20) | ((long long)sel_on_ << 16) | ((long long)kv << 8) | kd;
    cudaGraphExec_t& ge = cgraph_[key];
    if (!ge && !graph_skip() && !graph_refused(&ge)) {
        cudaGraph_t g;
        CUDA_CHECK(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
        spec_body(kv, false, kd);
        CUDA_CHECK(cudaStreamEndCapture(st_, &g));
        inst_graph(&ge, g, "spec-con");
        CUDA_CHECK(cudaGraphDestroy(g));
    }
    if (!ev0_) { CUDA_CHECK(cudaEventCreate(&ev0_)); CUDA_CHECK(cudaEventCreate(&ev1_)); }
    if (ahead_) { ev0_ = evr_[evw_][0]; ev1_ = evr_[evw_][1]; evw_ = (evw_ + 1) % kEvRing; evr_n_++; }
    CUDA_CHECK(cudaEventRecord(ev0_, st_));
    if (!(ge && launch_graph(ge))) spec_body(kv, false, kd);
    CUDA_CHECK(cudaEventRecord(ev1_, st_));
}

int Worker::spec_finish(int* emitted) {
    CUDA_CHECK(cudaSetDevice(dev_));
    cudaEvent_t f0 = ev0_, f1 = ev1_;
    if (ahead_ && evr_n_ > 0) {  // [q35-ahead] the oldest unfinished launch (a later one may be queued behind it)
        const int i = ((evw_ - evr_n_) % kEvRing + kEvRing) % kEvRing;
        f0 = evr_[i][0]; f1 = evr_[i][1];
        evr_n_--;
        CUDA_CHECK(cudaEventSynchronize(f1));
    } else
    CUDA_CHECK(cudaStreamSynchronize(st_));
    CUDA_CHECK(cudaGetLastError());
    if (f0) {
        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, f0, f1));
        gpu_ms_last_ = ms;
        if (keep_gpu_ms_) gpu_ms_.push_back(ms);  // [f1-gpums] flash_run only
    }
    if (ht_on() && p_.rank == 0 && htev_[0] && ht_tl_[2] > 0) {
        // phases: [0] previous finish return -> this launch entry, [1] ec_tick, [2] graph launch, [3] launch return ->
        // sync return (GPU busy), [4] GPU idle from the previous step's end to this step's start (events)
        const double ts = ht_now();
        if (ht_fin_ > 0) {
            ht_t_[0] += ht_tl_[0] - ht_fin_;
            ht_t_[1] += ht_tl_[1] - ht_tl_[0];
            ht_t_[2] += ht_tl_[2] - ht_tl_[1];
            ht_t_[3] += ts - ht_tl_[2];
            float gi;
            CUDA_CHECK(cudaEventElapsedTime(&gi, htev_[ht_i_ ^ 1], ev0_));
            ht_t_[4] += gi * 1e3;
            if (++ht_n_ % 50 == 0)
            {
                fprintf(stderr, "[hostt] %d steps, mean us: finish->launch %.1f, ec_tick %.1f, graph launch %.1f, launch->sync %.1f, GPU idle %.1f\n",
                        ht_n_, ht_t_[0] / ht_n_, ht_t_[1] / ht_n_, ht_t_[2] / ht_n_, ht_t_[3] / ht_n_, ht_t_[4] / ht_n_);
                const double d = std::max(1, ht_en_);
                fprintf(stderr, "[hostt] ec_tick %d calls, mean us: vram/kv %.1f, collect %.1f, landed %.1f, bound %.1f, admit %.1f, table H2D %.1f (%d dirty), copies %.1f\n",
                        ht_en_, ht_e_[0] / d, ht_e_[1] / d, ht_e_[2] / d, ht_e_[3] / d, ht_e_[4] / d, ht_e_[5] / d, ht_dirty_, ht_e_[6] / d);
            }
        }
        ht_i_ ^= 1;
        ht_tl_[2] = 0;
    }
    const int n = em_h_[0];
    for (int i = 0; i < n; i++) emitted[i] = em_h_[1 + i];
    if (ahead_) {  // [q35-ahead] the tokens are read: the next step may write em_
        std::atomic_thread_fence(std::memory_order_seq_cst);
        *(volatile unsigned*)ackh_ = ++acks_;
    }
    nf_check("spec step", spos_);
    spos_ += n;
    if (dfl_ && !dfl_launch_.empty()) dfl_account(n);
    mtpconf_mark("A", n);
    if (ht_on() && p_.rank == 0) ht_fin_ = ht_now();
    return n;
}

// guard: the lm_head input of a launch had non-finite values (the logits would be garbage): log it (stderr), once per
// new count, and return the flagged rows. NaN / Inf only, finite garbage passes. FLASH_GUARD=1 (default): the caller
// fails the sequences of those rows (flash_capi.cpp: the request gets an error, its conversation is dropped, the
// server goes on), 2: log only (debugging), 3: abort the process (the old behaviour), 0: off.
__global__ void k_nf_site_poison(void* p, int kind) {  // FLASH_NF_SITES_TEST: one NaN at the site's first element
    if (kind == 0) *reinterpret_cast<float*>(p) = __int_as_float(0x7fc00000);
    else if (kind == 1) *reinterpret_cast<unsigned short*>(p) = 0x7fc0;
    else *reinterpret_cast<unsigned short*>(p) = 0x7e00;
}
void Worker::nfs(const void* p, size_t n, int kind, int site) {
    if (!nfs_d_ || !p || !n) return;
    const unsigned li = nfs_li_ < 0 ? (unsigned)LAYERS : (unsigned)nfs_li_;
    static const int test = env_int("FLASH_NF_SITES_TEST", -1);  // (test: poison layer*64+site once, to check the report)
    static bool poisoned = false;
    if (test >= 0 && !poisoned && (int)(li * 64u + (unsigned)site) == test) {
        poisoned = true;
        k_nf_site_poison<<<1, 1, 0, st_>>>(const_cast<void*>(p), kind);
    }
    k_nf_site<<<32, 256, 0, st_>>>(p, n, kind, li * 64u + (unsigned)site, nfs_d_);
}
// site names (code % 64); layer = code / 64 (LAYERS = the MTP block, LAYERS + 1 = before the first layer)
static const char* nfs_name(int s) {
    switch (s) {
        case 1: return "PLE key proj out"; case 2: return "PLE value proj out"; case 3: return "residual after PLE";
        case 4: return "mixer input x (hc_read hca)"; case 5: return "mixer out (part, before hc_write)";
        case 6: return "residual after mixer"; case 7: return "MoE input x (hc_read hcm)"; case 8: return "router logits";
        case 9: return "MoE out (part, before hc_write)"; case 10: return "residual after MoE";
        case 11: return "GDN in-proj out (proj)"; case 12: return "GDN conv out"; case 13: return "GDN a/b proj out";
        case 14: return "GDN recurrence out (o)"; case 15: return "GDN out-proj input (ab, bf16)";
        case 21: return "QSA qkv proj out (proj)"; case 22: return "QSA attention out (ab, bf16, o-proj input)";
        case 31: return "MTP fc_embedding out"; case 32: return "MTP fc_hidden out"; case 33: return "MTP combined residual";
        case 34: return "MTP input embedding (en)"; case 35: return "MTP input hidden (hn)"; case 40: return "embedding";
        default: return "?";
    }
}
void Worker::nfs_report(const char* what, int pos) {
    if (!nfs_h_) return;
    const unsigned c = ((volatile unsigned*)nfs_h_)[0], hits = ((volatile unsigned*)nfs_h_)[1];
    if (!c || c == nfs_seen_) return;
    nfs_seen_ = c;
    const int code = (int)c - 1, li = code / 64, site = code % 64;
    fprintf(stderr, "[flash] NF-SITE GPU%d: first non-finite value at %s %d, site %d (%s); seen by %s at position %d, %u hits so far "
            "(FLASH_NF_SITES)\n", dev_, li == LAYERS ? "layer (MTP block)" : li == LAYERS + 1 ? "layer (input)" : "layer", li, site,
            nfs_name(site), what, pos, hits);
    fflush(stderr);
}
void Worker::nf_layer(int li, int m) {
    if (!nfl_d_ || m <= 0) return;
    k_nf_rows<<<64, 256, 0, st_>>>(R_, (size_t)m * RW, nfl_d_ + (li < 0 ? LAYERS : li));
}
unsigned long long Worker::nf_check(const char* what, int pos) {
    if (!nf_h_) return 0;
    static const bool inject = env_int("FLASH_GUARD_TEST", 0);  // test: as if it fired
    // FLASH_GUARD_TEST_AT=a,b,...: only the a-th, b-th, ... check of each card fires (unset: every check, as before)
    static const std::vector<int> inject_at = [] {
        std::vector<int> v;
        if (const char* e = env_str("FLASH_GUARD_TEST_AT"))
            for (const char* q = e; *q;) {
                v.push_back(atoi(q));
                while (*q && *q != ',') q++;
                if (*q) q++;
            }
        return v;
    }();
    const bool inj = inject && (inject_at.empty() || std::find(inject_at.begin(), inject_at.end(), nf_calls_) != inject_at.end());
    nf_calls_++;
    nfs_report(what, pos);  // [i73-sm120]
    const unsigned real = *(volatile unsigned*)nf_h_, c = real + (inj ? 1u : 0u);
    if (c == nf_seen_) return 0;
    unsigned long long mask = 0;  // ([scale-m64] bit r: row r, up to 64 rows)
    for (int r = 0; r < MAXM; r++)
        if (((volatile unsigned*)nfr_h_)[r]) {
            mask |= 1ull << r;
            nfr_h_[r] = 0;
        }
    if (inj && !mask) mask = 1;
    char lay[96] = "";
    if (nfl_h_)
        for (int li = 0; li <= LAYERS; li++)
            if (((volatile unsigned*)nfl_h_)[li]) {
                snprintf(lay, sizeof lay, "; first non-finite residual after layer %d%s (FLASH_NF_LAYERS)", li, li == LAYERS ? " (MTP)" : "");
                break;
            }
    fprintf(stderr, "[flash] GUARD GPU%d rank %d of %d, stage %d of %d (layers %d-%d): non-finite lm_head input in %s at position %d, "
            "rows 0x%llx, check %d (%u launch blocks so far)%s\n", dev_, p_.rank, p_.ngpu, p_.stage, p_.nstage, p_.l0, p_.l1 - 1, what, pos,
            mask, nf_calls_, c, lay);
    fflush(stderr);
    nf_seen_ = real;  // (an injected fault does not shift the count)
    static const int mode = env_int("FLASH_GUARD", 1);
    if (mode == 3) {
        static std::atomic<int> once{0};
        if (once.exchange(1)) for (;;) pause();  // one card reports and aborts (one stack dump in the log)
        fprintf(stderr, "[flash] FATAL: the forward produced non-finite values (%s, position %d); exiting instead of "
                        "emitting garbage tokens (FLASH_GUARD=3)\n", what, pos);
        fflush(stderr);
        fflush(stdout);
        qe_log::drain();
        abort();
    }
    if (mode != 1) return 0;
    nf_pending_ |= mask;
    return mask;
}

void Worker::forward_mtp(const int* tokens, int pos, int m, bool chain, int* out) {
    tp_stamp();  // [q4cp-smres] (review M2: graph or eager)
    dpath_use(0);  // (single-sequence decode path; no-op inside a batched step)
    qe_wd_crumb(wdid_, dev_, "mtp (pos, rows)", pos, m);
    CUDA_CHECK(cudaSetDevice(dev_));
    sel_on_ = pos + m > IDX_BUDGET + IDX_R - 1;
    CHECK(has_mtp_ && m >= 1 && m <= MAXM && (!chain || m == 1), "flash mtp m=%d", m);
    ec_tick(pos + m, 1);
    memcpy(tok_h_, tokens, m * 4);
    pos_h_[0] = pos;
    pos_h_[1] = 0;
    static const bool graphs = env_int("FLASH_GRAPH", 1);
    if (!graphs) {
        body_mtp(m, chain);
    } else {
        cudaGraphExec_t& ge = mgraph_[sel_on_][chain][m];
        if (!ge && !graph_skip() && !graph_refused(&ge)) {
            cudaGraph_t g;
            CUDA_CHECK(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
            body_mtp(m, chain);
            CUDA_CHECK(cudaStreamEndCapture(st_, &g));
            inst_graph(&ge, g, "mtp");  // OOM: drops every cached graph and retries, else no graph (flash_seq.cu)
            CUDA_CHECK(cudaGraphDestroy(g));
        }
        if (!(ge && launch_graph(ge))) body_mtp(m, chain);
    }
    CUDA_CHECK(cudaStreamSynchronize(st_));
    CUDA_CHECK(cudaGetLastError());
    memcpy(out, out_h_, m * 4);
}

void Worker::forward(const int* tokens, int pos, int m, const bf16* ple_rows, int* out, float* logits_host, int commit) {
    tp_stamp();  // [q4cp-smres] (review M2: graph or eager)
    dpath_use(0);  // (single-sequence decode path; no-op inside a batched step)
    qe_wd_crumb(wdid_, dev_, "forward (pos, rows)", pos, m);
    CUDA_CHECK(cudaSetDevice(dev_));
    CHECK(m >= 1 && m <= MAXP, "flash forward m=%d (prompts: prefill())", m);
    CHECK(pos + m <= max_ctx_, "flash: context %d > %d", pos + m, max_ctx_);
    ec_tick(pos + m, 0);
    sel_on_ = pos + m > IDX_BUDGET + IDX_R - 1;

    memcpy(tok_h_, tokens, m * 4);
    pos_h_[0] = pos;
    pos_h_[1] = commit < 0 ? prev_m_ : commit;
    prev_m_ = m;
    CHECK(ple_rows || !layer_here(PLE_LAYER), "flash: n-gram rows missing for the PLE layer");
    if (ple_rows) memcpy(ple_h_, ple_rows, (size_t)m * H * 2);
    pp_in_rows(pp_din_, m);  // pipeline stage after the first: the previous stage's rows
    static const bool graphs = env_int("FLASH_GRAPH", 1);
    // a grammar-constrained forward (--mtp-k 0: structured output, the thinking budget's forced close) runs eagerly: the
    // graphs are keyed without the mask, so a graph captured unconstrained would replay without it
    if (!graphs || dump_ || con_) {
        body(m);
    } else {
        cudaGraphExec_t& gm = graph_[sampling_][sel_on_][m];
        if (!gm && !graph_skip() && !graph_refused(&gm)) {
            cudaGraph_t g;
            CUDA_CHECK(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
            body(m);
            CUDA_CHECK(cudaStreamEndCapture(st_, &g));
            inst_graph(&gm, g, "decode");
            CUDA_CHECK(cudaGraphDestroy(g));
        }
        if (!(gm && launch_graph(gm))) body(m);
    }
    pp_out_rows(pp_dout_, m);  // pipeline stage before the last: the rows for the next stage
    pp_hin_ = nullptr;
    pp_hout_ = nullptr;
    pp_nxo_ = 0;
    pp_skip_out_ = false;
    const int nv = p_.voc1 - p_.voc0;
    if (logits_host && p_.last())
        CUDA_CHECK(cudaMemcpyAsync(logits_host, logits_ + (size_t)(m - 1) * nv, (size_t)nv * 4, cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    CUDA_CHECK(cudaGetLastError());
    memcpy(out, out_h_, m * 4);
}

// slow-link emulation of a pipeline hop (FLASH_TEST_LINK_GBPS, test only): the stream waits until the emulated link
// carried the bytes, minus what the real copy already took at FLASH_PP_REAL_GBPS (default 24)
__global__ void k_pp_spin(unsigned long long ns) { QE_IDLE_PROBE_SITE;  // wall-clock wait (global timer), not SM clocks
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do { __nanosleep(1000); asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); } while (t - t0 < ns);
}
static void pp_link_emul(size_t bytes, cudaStream_t st) {
    static const double gbps = env_double("FLASH_TEST_LINK_GBPS", 0.0), real = env_double("FLASH_PP_REAL_GBPS", 24.0);
    if (gbps <= 0 || !bytes) return;
    const double ns = bytes / gbps - (real > 0 ? bytes / real : 0.0);
    if (ns > 1000) k_pp_spin<<<1, 1, 0, st>>>((unsigned long long)ns);
}
bool Worker::pp_hop16() {
    static const bool on = env_int("FLASH_PP_HOP16", 0) != 0;
    return on;
}
__global__ void k_pp_pack16(const float* __restrict__ x, bf16* __restrict__ y, size_t n) { QE_IDLE_PROBE_SITE;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) y[i] = __float2bfloat16(x[i]);
}
__global__ void k_pp_unpack16(const bf16* __restrict__ x, float* __restrict__ y, size_t n) { QE_IDLE_PROBE_SITE;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) y[i] = __bfloat162float(x[i]);
}
void Worker::pp_io(const void* in, void* out, int par) { pp_io(in, &out, out ? 1 : 0, par); }
void Worker::pp_io(const void* in, void* const* outs, int nout, int par) {
    CHECK(nout >= 0 && nout <= 4, "flash: pipeline stage %d: %d hop outputs (at most 4)", p_.stage, nout);
    pp_hin_ = static_cast<const char*>(in);
    pp_hout_ = nout > 0 ? static_cast<char*>(outs[0]) : nullptr;
    pp_nxo_ = std::max(0, nout - 1);
    pp_skip_out_ = nout == 0 && !p_.last() && p_.ngpu > 1;
    for (int o = 1; o < nout; o++) pp_hxo_[o - 1] = static_cast<char*>(outs[o]);
    pp_par_ = par & 1;
    // local: device memory of this card (P2P receive buffers, the driver's per-group decode buffers): the producer's peer
    // copy was the one link leg
    pp_in_local_ = false;
    cudaPointerAttributes a;
    if (in && cudaPointerGetAttributes(&a, in) == cudaSuccess) pp_in_local_ = a.type == cudaMemoryTypeDevice && a.device == dev_;
    (void)cudaGetLastError();
}
// wire rows (pinned host, or this card's receive buffer when the producer copied them peer-to-peer) -> fp32 rows; the
// link leg is emulated unless the rows are local already (the P2P producer emulated the one leg)
void Worker::hop_in(float* dst, const char* src, int rows, cudaStream_t s) {
    const size_t rb = pp_rowb(), bytes = (size_t)rows * rb;
    if (!pp_in_local_) pp_link_emul(bytes, s);
    if (pp_hop16()) {
        const bf16* w = reinterpret_cast<const bf16*>(src);
        if (!pp_in_local_) {  // into the card first (the unpack reads device memory)
            const size_t off = (size_t)(dst - (pp_hov_ ? pfb_.R : dst)) / RW;  // (the chunk's row within the batch)
            bf16* d = pp_wire_in_ + off * RW;
            CUDA_CHECK(cudaMemcpyAsync(d, src, bytes, cudaMemcpyDefault, s));
            w = d;
        }
        k_pp_unpack16<<<std::min<size_t>(1024, ((size_t)rows * RW + 255) / 256), 256, 0, s>>>(w, dst, (size_t)rows * RW);
    } else {
        CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, s));
    }
}
// fp32 rows -> wire rows (pinned host, or the next stage's receive buffer on its card: one peer copy) at row off of
// every output (PP x TP: one per receiving rank of the next stage that reads this rank's rows)
void Worker::hop_out(const float* src, size_t off, int rows, cudaStream_t s) {
    if (!pp_hout_) return;  // (PP x TP: no receiver of this rank's rows)
    const size_t rb = pp_rowb(), bytes = (size_t)rows * rb;
    const void* from = src;
    if (pp_hop16()) {
        const size_t wo = (size_t)(src - (pp_hov_ ? pfb_.R : src)) / RW;
        bf16* w = pp_wire_out_ + wo * RW;
        k_pp_pack16<<<std::min<size_t>(1024, ((size_t)rows * RW + 255) / 256), 256, 0, s>>>(src, w, (size_t)rows * RW);
        from = w;
    }
    for (int o = 0; o <= pp_nxo_; o++) {
        char* dst = (o ? pp_hxo_[o - 1] : pp_hout_) + off * rb;
        CUDA_CHECK(cudaMemcpyAsync(dst, from, bytes, cudaMemcpyDefault, s));
        pp_link_emul(bytes, s);
    }
}
void Worker::pp_in_rows(float* dst, int m) {
    if (p_.first() || !p_.pp()) return;
    CHECK(pp_hin_, "flash: pipeline stage %d: no input rows (pp_io) for this call", p_.stage);
    hop_in(dst, pp_hin_, m, st_);
}
void Worker::pp_out_rows(const float* src, int m) {
    if (p_.last() || !p_.pp() || pp_skip_out_) return;
    CHECK(pp_hout_, "flash: pipeline stage %d: no output rows (pp_io) for this call", p_.stage);
    hop_out(src, 0, m, st_);
}

Worker::KvArrays Worker::kv_arrays(int li) {
    Layer& L = li < LAYERS ? L_[li] : mtp_;
    CHECK(L.here && L.full && L.kc, "flash: layer %d has no KV on this worker", li);
    return {L.kc, L.vc, L.ks, L.vs, L.ikb, L.ik_tail};
}
Worker::DnState Worker::dn_state(int li) {
    Layer& L = L_[li];
    CHECK(L.here && !L.full && L.S, "flash: layer %d has no DeltaNet state on this worker", li);
    ws_ensure();  // the bound slot's state in the workspace
    return {L.S, L.conv_hist, p_.v0, p_.v1, p_.k0, p_.k1};
}

void Worker::dump_resid(float* host, int m) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaMemcpy(host, R_, (size_t)m * RW * 4, cudaMemcpyDeviceToHost));
}

// ---- KV streaming (FLASH_KV_STREAM, k_kv_need)
void Worker::kv_need(Layer& L, int m, const int* pos0, const int* rpos, const int* rbase, int* psel) {
    if (!kvs_ || m <= 0) return;
    // without selection a row sees at most 2051 positions: (KN_ENT + 7) / 8 blocks of 8 warps cover its blocks; the
    // rows of one sequence see nested prefixes, so the last row's blocks cover all (batched rows: every row)
    const dim3 g((KN_ENT + 7) / 8, rpos ? m : 1);
    k_kv_need<<<g, 256, 0, st_>>>(L.kvp, pos0, rpos, rbase, nullptr, insel_, srows_ / IDX_R, p_, rpos ? 0 : m - 1, rpos ? nullptr : psel);
    KCHK("k_kv_need");
}

void Worker::kvs_set_pe(int pe) {
    if (!kvs_ || pe == kvs_pe_) return;
    pe = std::max(0, std::min(pe, kvs_P_));
    for (int li = 0; li <= LAYERS; li++) {
        Layer& L = li < LAYERS ? L_[li] : mtp_;
        if (li == LAYERS && !has_mtp_) break;
        if (!L.kvp.ctl) continue;
        k_kv_trim<<<std::max(1, std::min(64, (kvs_P_ - pe + 255) / 256)), 256, 0, st_>>>(L.kvp, pe);
    }
    kvs_pe_ = pe;
    // block-cache entries in use (the rest is lent to the expert cache): logged on large changes (>= P / 8)
    static thread_local int logged = -1;
    if (logged < 0 || std::abs(pe - logged) >= std::max(1, kvs_P_ / 8) || (pe == kvs_P_ && logged != pe) || (pe < 256 && logged >= 256)) {
        logged = pe;
        if (p_.rank == 0)
            fprintf(stderr, "[flash] KV in RAM: block cache in use %d of %d blocks (%.0f of %.0f MB per card)\n", pe, kvs_P_,
                    pe * IDX_R * kv_nq_own(p_) * kv_layer_tok_bytes() / 1e6, kvs_P_ * IDX_R * kv_nq_own(p_) * kv_layer_tok_bytes() / 1e6);
    }
}

int Worker::kv_ram_periods() const {
    if (!kvs_ || !kvh_lazy_) return periods();
    size_t rowb = 0;
    for (auto& a : kvh_arr_) rowb += a.row;
    // (host memory pressure, host_pressure.h stage >= 1: no growth beyond what is pinned)
    const double grow = qe_memp::holding() ? 0.0 : 0.75 * (double)qe_hostmem::headroom() / p_.ngpu / std::max<size_t>(rowb, 1);  // rows
    const long long r = (long long)kvh_pinned_ + (long long)grow;
    return (int)std::min<long long>(periods(), r / p_.own);
}

void Worker::kvh_pin(int r0, int r1, size_t from) {  // slab by slab (a release unregisters whole slabs)
    for (int a0 = r0; a0 < r1; a0 += kvh_slab_, from = 0)
        for (size_t i = from; i < kvh_arr_.size(); i++) {
            const HArr& a = kvh_arr_[i];
            CUDA_CHECK(cudaHostRegister(a.p + (size_t)a0 * a.row, (size_t)(std::min(r1, a0 + kvh_slab_) - a0) * a.row,
                                        cudaHostRegisterMapped | cudaHostRegisterPortable));
        }
}

void Worker::kv_host_ensure(int periods, bool may_release) {
    if (!kvs_ || !kvh_lazy_) return;
    CUDA_CHECK(cudaSetDevice(dev_));
    size_t rowb = 0;
    for (auto& a : kvh_arr_) rowb += a.row;
    const int want = std::min(rows_, (int)(((long long)periods * p_.own + kvh_slab_ - 1) / kvh_slab_ * kvh_slab_));
    if (kvh_th_.joinable() && (kvh_done_.load() || want > kvh_pinned_)) {  // the slab pinned ahead
        // (inside a job the thread cannot be registering: it waits for the driver gate until the job ends; cancelled, it
        // gives up at once and the rows are pinned below, issue #32)
        if (!kvh_done_.load()) kvh_cancel_ = true;
        kvh_th_.join();
        kvh_cancel_ = false;
        kvh_part_ = kvh_bg_ > kvh_pinned_ ? 0 : kvh_bg_part_;  // (cancelled in the middle of the slab: its first arrays)
        kvs_host_ += (size_t)(kvh_bg_ - kvh_pinned_) * rowb;
        kvh_pinned_ = kvh_bg_;
    }
    static const bool lg = env_int("FLASH_KV_RAM_LOG", 1);
    if (want > kvh_pinned_) {  // not pinned ahead (a jump): now, synchronously
        const auto t0 = std::chrono::steady_clock::now();
        {
            // a slow driver call on this rank's thread inside a job: the peers' watchdogs wait instead of trapping (the
            // run() monitor still ends a real hang). Rare: update_top pins the regions' top before their steps
            QeWdSlow slow;
            kvh_pin(kvh_pinned_, want, kvh_part_);
            kvh_part_ = 0;
        }
        kvs_host_ += (size_t)(want - kvh_pinned_) * rowb;
        if (lg)
            fprintf(stderr, "[flash] GPU%d KV in RAM: pinned rows %d -> %d (%.2f GB, %.0f ms in the step)\n", dev_, kvh_pinned_, want, kvs_host_ / 1e9,
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        kvh_pinned_ = want;
        kvh_rel_due_ = false;
    } else if (!(kvh_pinned_ - std::max(want, kvh_min_) >= 2 * kvh_slab_)) {
        kvh_low_ = 0;
        kvh_rel_due_ = false;
    } else if (may_release && !kvh_th_.joinable() && ++kvh_low_ >= 256) {  // release all but one slab above the top
        // (only at a launch, after 256 launches in a row below: a region move lowers the top for a moment while
        // the rows above still hold a sequence). Done after the job (kv_host_release), not inside it
        kvh_low_ = 0;
        kvh_rel_keep_ = std::max(want, kvh_min_) + kvh_slab_;
        kvh_rel_due_ = true;
    }
    // keep one slab pinned beyond the top (background thread), while the host has room for it on every card
    if (!kvh_th_.joinable() && !kvh_rel_due_ && kvh_pinned_ < rows_ && kvh_pinned_ - want < kvh_slab_ && !qe_memp::holding() &&
        qe_hostmem::headroom() > (size_t)p_.ngpu * kvh_slab_ * rowb * 2) {
        const int r0 = kvh_pinned_, r1 = std::min(rows_, kvh_pinned_ + kvh_slab_);
        kvh_bg_ = r0;
        kvh_bg_part_ = kvh_part_;
        kvh_done_ = false;
        kvh_cancel_ = false;
        const int dev = dev_;
        kvh_th_ = std::thread([this, r0, r1, dev] {
            CUDA_CHECK(cudaSetDevice(dev));
            // array by array, one driver-gate turn each (review L5: the next job waits for one array's registration, not
            // for the slab's 443 MB); a step that needs the rows cancels between them (drv_gate.h)
            size_t i = kvh_bg_part_;
            for (; i < kvh_arr_.size(); i++) {
                qe_drv::Reg g(&kvh_cancel_);
                if (!g.ok()) break;
                const HArr& a = kvh_arr_[i];
                CUDA_CHECK(cudaHostRegister(a.p + (size_t)r0 * a.row, (size_t)(r1 - r0) * a.row, cudaHostRegisterMapped | cudaHostRegisterPortable));
            }
            kvh_bg_part_ = i;
            if (i == kvh_arr_.size()) kvh_bg_ = r1;
            kvh_done_ = true;
        });
    }
}

void Worker::kv_host_release() {
    if (!kvh_rel_due_) return;
    kvh_rel_due_ = false;
    const int keep = kvh_rel_keep_;
    if (!kvs_ || !kvh_lazy_ || kvh_th_.joinable() || kvh_pinned_ <= keep) return;
    int cur = 0;
    CUDA_CHECK(cudaGetDevice(&cur));
    CUDA_CHECK(cudaSetDevice(dev_));
    size_t rowb = 0;
    for (auto& a : kvh_arr_) rowb += a.row;
    CUDA_CHECK(cudaStreamSynchronize(st_));  // (a single-step lookahead may still read the rows)
    if (kvh_pinned_ < rows_)  // the arrays a cancelled pin-ahead registered of the slab above (kvh_part_)
        for (size_t i = 0; i < kvh_part_; i++) {
            const HArr& a = kvh_arr_[i];
            CUDA_CHECK(cudaHostUnregister(a.p + (size_t)kvh_pinned_ * a.row));
            madvise(a.p + (size_t)kvh_pinned_ * a.row, (size_t)(std::min(rows_, kvh_pinned_ + kvh_slab_) - kvh_pinned_) * a.row, MADV_DONTNEED);
        }
    kvh_part_ = 0;
    for (int r0 = (kvh_pinned_ - 1) / kvh_slab_ * kvh_slab_; r0 >= keep; r0 -= kvh_slab_) {
        const int n = std::min(kvh_slab_, rows_ - r0);
        for (auto& a : kvh_arr_) {
            CUDA_CHECK(cudaHostUnregister(a.p + (size_t)r0 * a.row));
            madvise(a.p + (size_t)r0 * a.row, (size_t)n * a.row, MADV_DONTNEED);
        }
        kvs_host_ -= (size_t)n * rowb;
    }
    fprintf(stderr, "[flash] GPU%d KV in RAM: released rows %d -> %d (%.2f GB pinned)\n", dev_, kvh_pinned_, keep, kvs_host_ / 1e9);
    kvh_pinned_ = keep;
    CUDA_CHECK(cudaSetDevice(cur));
}

void Worker::kv_inval(int base, int t0, int t1) {
    if (!kvs_) return;
    CUDA_CHECK(cudaSetDevice(dev_));
    const long long rb = (long long)base * p_.own;
    const int r0 = kv_rows(t0), r1 = kv_rows(t1);
    if (r1 <= r0) return;
    const int b0 = (int)((rb + r0) / IDX_R), b1 = (int)((rb + r1 + IDX_R - 1) / IDX_R);
    for (int li = 0; li <= LAYERS; li++) {
        Layer& L = li < LAYERS ? L_[li] : mtp_;
        if (li == LAYERS && !has_mtp_) break;
        if (!L.kvp.ctl) continue;
        k_kv_inval<<<std::min(256, (b1 - b0 + 255) / 256), 256, 0, st_>>>(L.kvp, b0, b1);
    }
}

void Worker::kvs_report() {
    if (!kvs_) return;
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    unsigned long long miss = 0, fb = 0, hit = 0;
    for (int li = 0; li <= LAYERS; li++) {
        Layer& L = li < LAYERS ? L_[li] : mtp_;
        if (li == LAYERS && !has_mtp_) break;
        if (!L.kvp.ctl) continue;
        unsigned c[8];
        CUDA_CHECK(cudaMemcpy(c, L.kvp.ctl, 32, cudaMemcpyDeviceToHost));
        miss += c[3]; fb += c[4]; hit += c[5];
    }
    fprintf(stderr, "[kvstream] rank %d: block cache %d x 4 rows per layer (usable %d), hits %llu, misses %llu (%.1f MB from host), host fallbacks %llu; host rows %.2f GB\n",
            p_.rank, kvs_P_, kvs_pe_, hit, miss, miss * 4160.0 / 1e6, fb, kvs_host_ / 1e9);
}

void Worker::selwin_report() {
    if (!sw_c_) return;
    CUDA_CHECK(cudaSetDevice(dev_));
    unsigned long long h[32];
    CUDA_CHECK(cudaMemcpy(h, sw_c_, sizeof(h), cudaMemcpyDeviceToHost));
    for (int k = 0; k < 2; k++) {
        const unsigned long long* c = h + 16 * k;
        if (!c[0]) continue;
        const double r = (double)c[0], ca = (double)c[12];
        fprintf(stderr, "[selwin] rank %d %s: %llu rows in %llu layer calls, visible blocks/row %.0f, selected/row %.1f; outside 8K %.1f%% 16K %.1f%% 32K %.1f%%; "
                "union/call %.1f (out16K %.1f, out32K %.1f); misses/call out16K: H1 %.2f H8 %.2f H64 %.2f never-used %.2f; out32K H8 %.2f\n",
                p_.rank, k ? "prefill" : "decode", c[0], c[12], c[13] / r, c[1] / r, 100.0 * c[2] / c[1], 100.0 * c[3] / c[1], 100.0 * c[4] / c[1],
                c[5] / ca, c[6] / ca, c[7] / ca, c[8] / ca, c[9] / ca, c[10] / ca, c[14] / ca, c[11] / ca);
    }
}

#include "flash_dfl.cuh"  // [q35-dflash-build] DFlash2 block drafter (Worker::dfl_*)

}  // namespace flash

#include "flash_batch.cuh"  // batched steps over several sequence slots

// FLASH_XBYTES=1: the bytes this card sent to its peers in the prefill forwards so far, per exchange kind, per prompt
// (prefill only: xb_add counts while pf_; decode's allreduce_ll16 / batched steps are not counted, issue #80)
// token and per token and layer of that kind (QSA kinds: per QSA layer)
void flash::Worker::xb_report(size_t ntok) const {
    static const char* kn[8] = {"mixer RS (bf16 partials)", "MoE-input AG (xh fp16)", "MoE RS (bf16 partials)",
                                "mixer-input AG (xh fp16)", "QSA q (fp16)", "QSA partials (fp16 + m, l)",
                                "QSA indexer keys", "last-row residual"};
    int nq = 0;
    for (const Layer& L : L_) nq += L.full;
    double tot = 0, trunk_pl = 0;
    for (int k = 0; k < XB_N; k++) tot += xb_[k];
    fprintf(stderr, "[xbytes] rank %d (prefill only; decode exchanges are not counted): %.1f MB sent to peers for %zu prompt tokens = %.1f KB/token (%d layers, %d QSA)\n", p_.rank,
            tot / 1e6, ntok, ntok ? tot / ntok / 1e3 : 0.0, LAYERS, nq);
    for (int k = 0; k < XB_N; k++) {
        if (!xb_[k]) continue;
        const bool q = (k & 7) >= XB_Q && (k & 7) <= XB_IDX;
        const int nl = k >= 8 ? 1 : q ? nq : LAYERS;
        const double pl = ntok ? (double)xb_[k] / ntok / nl : 0.0;
        if (k < 8) trunk_pl += ntok ? (double)xb_[k] / ntok / LAYERS : 0.0;
        fprintf(stderr, "[xbytes] rank %d %s%-28s %9.1f MB  %8.0f B/token/%s\n", p_.rank, k >= 8 ? "MTP " : "", kn[k & 7],
                xb_[k] / 1e6, pl, k >= 8 ? "block" : q ? "QSA layer" : "layer");
    }
    fprintf(stderr, "[xbytes] rank %d trunk average %.0f B/token/layer\n", p_.rank, trunk_pl);
}
